"""Reduce survey blocks with a bounded device buffer and shared response.

Run a standalone survey-size execution pattern on small synthetic input, or
also inspect a local SPHEREx spectral image and its calibration with TorchFITS.
"""

from __future__ import annotations

import argparse

import torch

from torchsky.spectral_batch import SpectralBatch, iter_spectral_batches
from torchsky.spectral_fit import fit_spectral_templates
from torchsky.spectral_response import plan_spectral_rebin
from torchsky.spectral_survey import SpherexExposure, read_spherex_exposure


def _source(edges: torch.Tensor):
    for start in range(0, 257, 64):
        identifiers = torch.arange(start, min(start + 64, 257))
        values = torch.ones((len(identifiers), edges.numel() - 1))
        yield SpectralBatch(values, edges, source_ids=identifiers)


def _inject_point_sources(exposure: SpherexExposure) -> None:
    """Recover artificial sources on the native pixels of an archive cutout."""
    assert exposure.wavelength_um is not None and exposure.bandwidth_um is not None
    height, width = exposure.image.shape
    dtype = torch.float32 if exposure.image.device.type == "mps" else torch.float64
    science_wave = exposure.wavelength_um[exposure.valid].to(dtype) * 10_000
    science_band = exposure.bandwidth_um[exposure.valid].to(dtype) * 10_000
    positions = science_wave.new_tensor(
        [[width / 2 - 1.35, height / 2 - 0.20], [width / 2 + 0.27, height / 2 + 0.48]]
    )
    # The triangular bandpasses are a control for the injection. A science
    # fit supplies the calibrated transmission and radiometric normalization.
    lower, upper = (
        (science_wave - science_band).min(),
        (science_wave + science_band).max(),
    )
    fraction = torch.arange(257, dtype=dtype, device=positions.device) / 256
    edges = lower + (upper - lower) * fraction
    measure = edges.diff()
    nodes = edges[:-1] + measure / 2

    def triangular(wave, center, half_width):
        return (1 - ((wave - center) / half_width).abs()).clamp_min(0) / half_width

    operator = exposure.source_operator(
        positions, nodes, measure, triangular, clip_negative_epsf=True
    )
    spectra = torch.stack((torch.ones_like(nodes), nodes / nodes.mean()))
    source_only = (
        torch.eye(2, dtype=dtype, device=positions.device)[..., None] * spectra
    )
    models = operator.forward(source_only)
    design = torch.cat((models, torch.ones_like(models[:1])))
    data = exposure.image.flatten().to(dtype)
    weights = {
        "variance": exposure.variance.flatten().to(dtype),
        "mask": exposure.valid.flatten(),
    }
    truth = data.new_tensor([9.0, 4.5, 0.0])
    measured = fit_spectral_templates(data, design, **weights)
    injected = fit_spectral_templates(data + truth @ design, design, **weights)
    assert measured.solved and injected.solved
    torch.testing.assert_close(injected.coefficients - measured.coefficients, truth)
    print(
        "Recovered two injected sources with the native spectral observation operator"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--spherex")
    parser.add_argument("--calibration")
    parser.add_argument("--window", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--inject-sources", action="store_true")
    args = parser.parse_args()
    if args.inject_sources and not (args.spherex and args.calibration):
        parser.error("--inject-sources requires --spherex and --calibration")
    edges = torch.arange(65, dtype=torch.float32)
    plan = plan_spectral_rebin(
        edges.to(args.device), edges[::4].to(args.device), output_kind="integral"
    )
    rows = 0
    for batch in iter_spectral_batches(
        _source(edges), max_bytes=4096, workspace_bytes_per_row=256, device=args.device
    ):
        data = plan.apply(batch.values)
        torch.testing.assert_close(data.sum(-1), torch.full_like(data[:, 0], 64.0))
        rows += data.shape[0]
    assert rows == 257
    print(f"Processed {rows} spectra with a 4096-byte block budget")

    if args.spherex:
        observation = read_spherex_exposure(
            args.spherex,
            calibration_path=args.calibration,
            include_epsf=args.inject_sources,
            window=tuple(args.window) if args.window else None,
            device=args.device,
        )
        if args.inject_sources:
            _inject_point_sources(observation)
        print(
            f"SPHEREx detector {observation.detector}, usable pixels {int(observation.valid.sum())}"
        )


if __name__ == "__main__":
    main()
