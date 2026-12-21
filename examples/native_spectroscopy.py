"""Recover a narrow optical line through detector extraction and the native LSF.

Fit a dispersion solution, extract a masked detector image, and solve for line
and continuum amplitudes by applying the measured response to the templates.
Export a conservative binned spectrum while retaining its line-integral noise.
"""

from __future__ import annotations

import argparse

import torch

from torchsky.spectral import SpectralAxis, Spectrum1D
from torchsky.spectral_fit import (
    extract_aperture,
    fit_gaussian_line,
    fit_spectral_polynomial,
    fit_spectral_templates,
    gaussian_line_profile,
)
from torchsky.spectral_response import plan_spectral_lsf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--refine-line", action="store_true", help="Requires the spectral_fit extra"
    )
    args = parser.parse_args()
    device = args.device
    dtype = torch.float32 if torch.device(device).type == "mps" else torch.float64
    pixel = torch.arange(48, device=device, dtype=dtype)
    dispersion = fit_spectral_polynomial(pixel, 6552.0 + 0.5 * pixel, degree=1)
    edges = dispersion(torch.arange(49, device=device, dtype=dtype) - 0.5)
    centers = edges[:-1] + 0.5 * edges.diff()
    model_templates = torch.stack(
        (
            torch.ones_like(pixel),
            gaussian_line_profile(edges, 6562.8, 0.6, bin_edges=True) / edges.diff(),
        )
    )
    coefficients = pixel.new_tensor([2.0, 7.0])
    lsf = plan_spectral_lsf(pixel.new_tensor([0.1, 0.8, 0.1]), n_bins=pixel.numel())
    profile = pixel.new_tensor([0.1, 0.25, 0.3, 0.25, 0.1])[:, None]
    detector = 3.0 + profile * lsf.apply(coefficients @ model_templates)
    mask = torch.ones_like(detector, dtype=torch.bool)
    mask[2, 20:24] = False
    extraction = extract_aperture(
        detector, torch.ones_like(detector), profile=profile, background=3.0, mask=mask
    )
    fit = fit_spectral_templates(
        extraction.flux,
        model_templates,
        response=lsf.apply,
        variance=extraction.variance,
        mask=extraction.valid,
    )
    torch.testing.assert_close(fit.coefficients, coefficients, atol=3e-4, rtol=3e-4)
    if args.refine_line:
        line = fit_gaussian_line(
            edges - 6562.8,
            extraction.flux - fit.coefficients[0] * lsf.apply(model_templates[0]),
            initial_center=0.15,
            initial_sigma=0.72,
            center_bounds=(-1.0, 1.0),
            sigma_bounds=(0.2, 1.5),
            bin_edges=True,
            variance=extraction.variance,
            mask=extraction.valid,
            response=lambda integrated: lsf.apply(integrated / edges.diff()),
            tol=1e-5,
        )
        assert line.converged
        torch.testing.assert_close(
            line.center, pixel.new_tensor(0.0), atol=1e-4, rtol=0
        )
        torch.testing.assert_close(line.sigma, pixel.new_tensor(0.6), atol=1e-4, rtol=0)
        print(
            f"Refined center {6562.8 + line.center:.4f} Angstrom, width {line.sigma:.4f} Angstrom"
        )

    spectrum = Spectrum1D(
        extraction.flux,
        SpectralAxis(centers, "Angstrom", "WAVE", bin_edges=edges),
        ivar=extraction.variance.reciprocal(),
        mask=extraction.valid,
    )
    coarser = edges[::2]
    result = spectrum.rebin(
        SpectralAxis(
            coarser[:-1] + 0.5 * coarser.diff(), "Angstrom", "WAVE", bin_edges=coarser
        )
    )
    integral = result.moments().integral
    torch.testing.assert_close(integral.value, spectrum.moments().integral.value)
    torch.testing.assert_close(integral.variance, spectrum.moments().integral.variance)
    print(
        f"Continuum amplitude {fit.coefficients[0]:.3f}, line amplitude {fit.coefficients[1]:.3f}"
    )
    print(f"Coarse product line-window integral {integral.value:.3f}")


if __name__ == "__main__":
    main()
