"""Extraction and masked fitting on detector and native spectral grids."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from torchsky.spectral_fit import (
    extract_aperture,
    fit_gaussian_line,
    fit_spectral_polynomial,
    fit_spectral_templates,
    gaussian_line_profile,
    search_spectral_templates,
)

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="MPS unavailable"
        ),
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
def test_boxcar_uses_fractional_area_and_propagates_fixed_response(device: str) -> None:
    image = torch.tensor(
        [
            [[3.0, 4.0, 8.0], [5.0, float("nan"), 7.0], [9.0, 6.0, 5.0]],
            [[3.0, 4.0, 8.0], [5.0, float("nan"), 7.0], [9.0, 6.0, 5.0]],
        ],
        device=device,
        requires_grad=True,
    )
    noise = torch.tensor([[4.0], [9.0], [16.0]], device=device)
    area = torch.tensor([[0.5], [1.0], [0.25]], device=device)
    usable = torch.tensor(
        [[True, True, False], [True, True, False], [False, True, False]], device=device
    )
    result = extract_aperture(image, noise, aperture=area, background=1.0, mask=usable)
    torch.testing.assert_close(
        result.flux, torch.tensor([5.0, 2.75, 0.0], device=device).expand(2, 3)
    )
    torch.testing.assert_close(
        result.variance,
        torch.tensor([10.0, 2.0, float("inf")], device=device).expand(2, 3),
    )
    torch.testing.assert_close(
        result.valid, (torch.arange(3, device=device) < 2).expand(2, 3)
    )
    result.flux.sum().backward()
    assert image.grad is not None
    torch.testing.assert_close(image.grad, result.weights)


@pytest.mark.parametrize("device", _DEVICES)
def test_horne_preserves_full_profile_amplitude_with_missing_peak(device: str) -> None:
    profile = torch.tensor([[1.0], [4.0], [2.0], [5.0]], device=device)
    aperture = torch.tensor([[True], [True], [True], [False]], device=device)
    variance = torch.tensor([[0.3], [1.5], [3.0], [2.0]], device=device)
    mask = torch.tensor(
        [
            [True, True, False],
            [False, True, False],
            [True, True, False],
            [True, True, True],
        ],
        device=device,
    )
    flux = torch.tensor([4.0, -2.0, 3.0], device=device)
    ground_profile = torch.where(aperture, profile / 7.0, 0.0)
    background = torch.tensor([[1.0], [2.0], [3.0], [4.0]], device=device)
    image = background + ground_profile * flux
    result = extract_aperture(
        image,
        variance,
        aperture=aperture,
        profile=profile,
        background=background,
        mask=mask,
    )
    torch.testing.assert_close(
        result.flux, torch.tensor([4.0, -2.0, 0.0], device=device)
    )
    information = ((mask & aperture) * ground_profile.square() / variance).sum(dim=0)
    torch.testing.assert_close(result.variance, information.reciprocal())
    torch.testing.assert_close(result.valid, information > 0)
    torch.testing.assert_close(
        (result.weights * ground_profile).sum(dim=-2), result.valid.to(flux.dtype)
    )


def test_aperture_rejects_invalid_calibration_and_handles_zero_profile() -> None:
    image = torch.ones(2, 3)
    with pytest.raises(ValueError, match="binary aperture"):
        extract_aperture(image, 1.0, aperture=0.5, profile=image)
    with pytest.raises(ValueError, match="nonnegative"):
        extract_aperture(image, 1.0, profile=-image)
    with pytest.raises(TypeError, match="Boolean"):
        extract_aperture(image, 1.0, mask=image)
    result = extract_aperture(image, 1.0, profile=torch.zeros_like(image))
    assert not result.valid.any()
    assert result.variance.isinf().all()
    assert not result.weights.any()


def test_polynomial_calibration_uses_only_valid_coordinates() -> None:
    pixel = torch.tensor(
        [-1e9, 2e9, 2e9 + 1, 2e9 + 2, 2e9 + 4, 1e10, torch.nan], dtype=torch.float64
    )
    pixel.requires_grad_()
    scaled = pixel.detach() - 2e9
    wavelength = 5890.0 + 0.2 * scaled + 0.005 * scaled.square()
    mask = torch.tensor([False, True, True, True, True, True, True])
    variance = torch.tensor([1.0, 0.5, 1.0, 2.0, 0.25, torch.inf, 1.0])
    fit = fit_spectral_polynomial(
        pixel, wavelength, degree=2, variance=variance, mask=mask
    )

    torch.testing.assert_close(fit.domain, pixel.detach()[[1, 4]])
    centers = torch.tensor([2e9 + 0.5, 2e9 + 1.5, 2e9 + 3.5], dtype=pixel.dtype)
    dx = centers - 2e9
    torch.testing.assert_close(
        fit(centers), 5890.0 + 0.2 * dx + 0.005 * dx.square(), atol=2e-11, rtol=0
    )
    assert torch.isnan(fit.fit.residuals[~fit.fit.valid]).all()
    fit(centers).sum().backward()
    assert pixel.grad is not None
    assert torch.isfinite(pixel.grad).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_native_fit_matches_weighted_reference_with_response_gradients(
    device: str,
) -> None:
    dtype = torch.float32 if device == "mps" else torch.float64
    coord = torch.linspace(-2, 2, 13, dtype=dtype, device=device)
    center = torch.tensor(0.4, dtype=dtype, device=device, requires_grad=True)
    templates = torch.stack(
        (torch.ones_like(coord), coord, torch.exp(-((coord - center) / 0.3).square()))
    )
    response = torch.eye(coord.numel(), dtype=dtype, device=device).unfold(0, 3, 2)
    native = response.sum(dim=-1) / 3.0
    coeff_true = torch.tensor([0.25, -0.1, 3.0], dtype=dtype, device=device)
    datum = (native @ (coeff_true @ templates.detach())).requires_grad_()
    variance = torch.tensor([1.0, 4.0, 2.0, 1.0, 7.0, 2.0], dtype=dtype, device=device)
    weight = torch.tensor([0.5, 2.0, 7.0, 1.0, 3.0, 8.0], dtype=dtype, device=device)
    mask = torch.tensor([True, True, False, True, True, True], device=device)
    fit = fit_spectral_templates(
        datum,
        templates,
        variance=variance,
        weights=weight,
        mask=mask,
        response=lambda s: s @ native.mT,
    )
    design = native @ templates.detach().mT
    selected = design[mask]
    precision = weight[mask] / variance[mask]
    gram = selected.mT @ (precision[:, None] * selected)
    influence = torch.linalg.solve(gram.cpu(), (selected.mT * precision).cpu()).to(
        device
    )
    cov = (influence * variance[mask]) @ influence.mT
    torch.testing.assert_close(fit.coefficients, coeff_true)
    torch.testing.assert_close(fit.covariance, cov)
    torch.testing.assert_close(fit.model, datum)
    fit.coefficients[-1].backward()
    assert datum.grad is not None
    torch.testing.assert_close(datum.grad[mask], influence[-1])
    assert torch.count_nonzero(datum.grad[~mask]) == 0
    assert center.grad is not None
    assert torch.isfinite(center.grad)


def test_tiny_gaussian_noise_and_component_scaling_preserve_rank() -> None:
    coordinate = torch.linspace(-1, 1, 12)
    templates = torch.stack((torch.ones_like(coordinate), 1e-12 * coordinate))
    flux = 2.0 + coordinate
    fit = fit_spectral_templates(flux, templates, variance=1e-42)
    torch.testing.assert_close(fit.coefficients, torch.tensor([2.0, 1e12]))
    assert fit.covariance is not None
    assert torch.isfinite(fit.covariance).all()
    with pytest.raises(ValueError, match="rank deficient"):
        fit_spectral_templates(flux, torch.stack((coordinate, coordinate)))
    with pytest.raises(ValueError, match="no usable samples"):
        fit_spectral_templates(flux, templates, weights=0.0)


def test_huber_requires_optional_torchregress() -> None:
    if importlib.util.find_spec("torchregress") is not None:
        pytest.skip("TorchRegress is installed")
    with pytest.raises(ImportError, match=r"torchregress>=0\.3\.0"):
        fit_spectral_templates(torch.ones(3), torch.ones(1, 3), huber_delta=1.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_huber_uses_standardized_noise_and_implicit_gradient(
    dtype: torch.dtype,
) -> None:
    pytest.importorskip("torchregress")
    data = torch.tensor(
        [0.0, 0.0, 100.0, float("nan"), -200.0], dtype=dtype, requires_grad=True
    )
    scale = torch.tensor([2.0, 1.0, 2.0, 1.0, 1.0], dtype=dtype)
    weights = torch.tensor([4.0, 1.0, 1.0, 1.0, 0.0], dtype=dtype)
    fit = fit_spectral_templates(
        data,
        torch.ones(1, 5, dtype=dtype),
        variance=scale.square(),
        weights=weights,
        huber_delta=1.0,
    )
    # Two inliers with unit effective precision balance the outlier score of 1/2.
    torch.testing.assert_close(fit.coefficients, torch.tensor([0.25], dtype=dtype))
    assert fit.covariance is None
    fit.coefficients.sum().backward()
    assert data.grad is not None
    torch.testing.assert_close(
        data.grad, torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0], dtype=dtype)
    )


def test_detector_injection_recovers_line_flux_after_trace_and_dispersion_fit() -> None:
    x = torch.arange(33, dtype=torch.float64)
    y = torch.arange(11, dtype=x.dtype)[:, None]
    arc_pixels = x[::4]
    trace_samples = 5.0 + 0.02 * arc_pixels + 0.0005 * arc_pixels.square()
    wave_samples = 6559.0 + 0.24 * arc_pixels + 0.0003 * arc_pixels.square()
    trace = fit_spectral_polynomial(arc_pixels, trace_samples, degree=2)
    dispersion = fit_spectral_polynomial(arc_pixels, wave_samples, degree=2)

    # Integrate one signed continuum and one Gaussian line using subpixels
    # of a curved wavelength solution before constructing the detector image.
    subpixel_edges = torch.linspace(
        -0.5, x[-1].item() + 0.5, 4 * x.numel() + 1, dtype=x.dtype
    )
    true_wavelength = 6559.0 + 0.24 * subpixel_edges + 0.0003 * subpixel_edges.square()
    rest = 6562.8
    velocity_km_s = 93.5
    line_center = rest * (1 + velocity_km_s / 299792.458)
    line_sigma = 0.34

    def templates(wavelength: torch.Tensor, center: float) -> torch.Tensor:
        line_cdf = 0.5 * (1 + torch.erf((wavelength - center) / (2**0.5 * line_sigma)))
        return torch.stack((wavelength.diff(), line_cdf.diff()))

    def response(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(-1, x.numel(), 4).sum(-1)

    truth_coefficients = torch.tensor([-0.12, 12.5], dtype=x.dtype)
    signal = truth_coefficients @ response(templates(true_wavelength, line_center))
    true_offset = y - (5.0 + 0.02 * x + 0.0005 * x.square())
    true_profile = torch.exp(-0.5 * (true_offset / 0.85).square())
    true_profile = torch.where(true_offset.abs() <= 3.01, true_profile, 0.0)
    true_profile = true_profile / true_profile.sum(0)

    # Fit a sky slope from off-trace rows, then use it on the source aperture.
    background = (2.0 + 0.06 * y).expand(y.numel(), x.numel())
    image = background + true_profile * signal
    sky_rows = torch.tensor([0, 1, 10])
    sky = fit_spectral_polynomial(
        y.flatten()[sky_rows], image[sky_rows].mean(-1), degree=1
    )
    mask = torch.ones_like(image, dtype=torch.bool)
    mask[5, 21] = False
    mask[:, 5] = False
    offset = y - trace(x)
    extracted = extract_aperture(
        image,
        0.2 + 0.03 * y,
        aperture=offset.abs() <= 3.01,
        profile=torch.exp(-0.5 * (offset / 0.85).square()),
        background=sky(y),
        mask=mask,
    )
    observed_wavelength = dispersion(subpixel_edges)
    fit = fit_spectral_templates(
        extracted.flux,
        templates(observed_wavelength, line_center),
        variance=extracted.variance,
        mask=extracted.valid,
        response=response,
    )
    torch.testing.assert_close(
        fit.coefficients, truth_coefficients, rtol=1e-11, atol=2e-11
    )
    assert fit.residuals[fit.valid].abs().max() < 5e-11
    candidates = [
        fit_spectral_templates(
            extracted.flux,
            templates(observed_wavelength, center),
            variance=extracted.variance,
            mask=extracted.valid,
            response=response,
        )
        for center in (line_center - 0.2, line_center + 0.2)
    ]
    assert all(
        result.residuals[result.valid].square().sum() > 0.01 for result in candidates
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_batched_wls_covariance_gradients_and_rank_per_spectrum(device: str) -> None:
    dtype = torch.float32 if device == "mps" else torch.float64
    x = torch.linspace(-2, 2, 9, dtype=dtype, device=device)
    templates = torch.stack((torch.ones_like(x), x))
    true = torch.tensor(
        [[-1.0, 4.0], [1.0, 2.0], [2.0, 3.0]], dtype=dtype, device=device
    )
    indices = torch.tensor(
        [[0, 1, 2, 4, 7], [1, 2, 4, 5, 8], [2, 2, 2, 2, 2]], device=device
    )
    samples = (true[:, :1] + true[:, 1:] * x[indices]).requires_grad_()
    variance = torch.tensor([1.0, 2.0, 4.0, 0.8, 3.0], dtype=dtype, device=device)
    weight = torch.tensor([1.0, 2.0, 0.5, 0.1, 4.0], dtype=dtype, device=device)
    mask = torch.ones_like(samples, dtype=torch.bool)
    mask[1, 2] = False

    def response(component_major: torch.Tensor) -> torch.Tensor:
        assert component_major.shape == (2, 3, 9)
        return component_major.gather(-1, indices.unsqueeze(0).expand(2, 3, 5))

    result = fit_spectral_templates(
        samples,
        templates,
        variance=variance,
        weights=weight,
        mask=mask,
        response=response,
    )
    assert result.solved.tolist() == [True, True, False]
    assert not result.valid[2].any()
    assert torch.isnan(result.model[2]).all()
    assert torch.isnan(result.coefficients[2]).all()
    torch.testing.assert_close(result.coefficients[:2], true[:2])
    for row in range(2):
        scalar = fit_spectral_templates(
            samples[row],
            templates[:, indices[row]],
            variance=variance,
            weights=weight,
            mask=mask[row],
        )
        assert result.covariance is not None and scalar.covariance is not None
        torch.testing.assert_close(result.covariance[row], scalar.covariance)
    result.coefficients[result.solved, 1].sum().backward()
    assert samples.grad is not None
    assert torch.isfinite(samples.grad).all()
    assert samples.grad[1, 2] == 0.0
    assert not samples.grad[2].any()


def test_batched_distinct_templates_broadcast_over_shared_data() -> None:
    x = torch.linspace(-1, 1, 9)
    data = 1.5 + 2 * x
    templates = torch.stack(
        (
            torch.stack((torch.ones_like(x), x)),
            torch.stack((torch.ones_like(x), 2 * x)),
        )
    )
    out = fit_spectral_templates(data, templates)
    torch.testing.assert_close(out.coefficients, torch.tensor([[1.5, 2.0], [1.5, 1.0]]))
    assert out.solved.all()
    with pytest.raises(ValueError, match="single spectrum"):
        fit_spectral_templates(data, templates, huber_delta=1.5)


def test_gaussian_profile_integrates_bins_and_retains_tails() -> None:
    ends = torch.tensor([-12.0, -8.0, -1.0, 0.0, 1.0, 8.0, 12.0], dtype=torch.float64)
    width = torch.tensor([1.0, 0.7], dtype=ends.dtype, requires_grad=True)
    center = torch.tensor([0.0, 0.4], dtype=ends.dtype, requires_grad=True)
    profile = gaussian_line_profile(ends, center, width, bin_edges=True)
    torch.testing.assert_close(profile.sum(-1), torch.ones_like(width))
    assert (profile[:, -1] > 0).all()
    torch.testing.assert_close(
        profile,
        gaussian_line_profile(ends.flip(-1), center, width, bin_edges=True).flip(-1),
    )
    torch.testing.assert_close(
        profile[0, 2:4], torch.full((2,), 0.3413447460685429, dtype=ends.dtype)
    )
    profile[:, 2].sum().backward()
    assert width.grad is not None and torch.isfinite(width.grad).all()
    assert center.grad is not None and torch.isfinite(center.grad).all()
    value_at_center = gaussian_line_profile(
        center.detach()[:, None], center.detach(), width.detach()
    )
    torch.testing.assert_close(
        value_at_center.squeeze(-1), 0.3989422804014327 / width.detach()
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_matched_filter_uses_fixed_support_and_exact_fit_diagnostics(
    device: str,
) -> None:
    dtype = torch.float32 if device == "mps" else torch.float64
    data = torch.tensor(
        [[0.4, -6.0, -2.5, 0.1], [0.0, torch.nan, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    templates = data.new_tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 2.0, 1.0, 0.0],
            [torch.nan, 2.0, 1.0, 0.0],
            [0.0, torch.nan, 1.0, 2.0],
        ],
        requires_grad=True,
    )
    noise = data.new_tensor([0.7, 4.0, 9.0, 1.4])
    weights = data.new_tensor(
        [[2.0, 3.0, 1.0, 1.0], [1.0, 2.0, 2.0, 0.8], [1.0, 1.0, 1.0, 1.0]]
    )
    mask = torch.tensor([[True] * 4, [True] * 4, [False] * 4], device=device)
    result = search_spectral_templates(
        data,
        templates,
        variance=noise,
        weights=weights,
        mask=mask,
        template_chunk_size=2,
    )
    assert result.index.tolist() == [1, 5, -1]
    assert result.valid.tolist() == [True, True, False]
    assert result.amplitude[0] < 0 < result.amplitude[1]
    assert result.amplitude[2] == result.delta_chi2[2] == 0
    assert result.variance[2].isinf()

    expected_gradient = torch.zeros_like(data)
    for row, candidate in enumerate((1, 5)):
        valid = torch.isfinite(data[row])
        y = data[row, valid]
        t = templates[candidate, valid]
        p = weights[row, valid] / noise[valid]
        influence = p * t / (p * t.square()).sum()
        amplitude = (influence * y).sum()
        variance = (noise[valid] * influence.square()).sum()
        delta = (p * (y.square() - (y - amplitude * t).square())).sum()
        torch.testing.assert_close(result.amplitude[row], amplitude)
        torch.testing.assert_close(result.variance[row], variance)
        torch.testing.assert_close(result.delta_chi2[row], delta)
        expected_gradient[row, valid] = influence.detach()
    result.amplitude.sum().backward()
    assert data.grad is not None and templates.grad is not None
    torch.testing.assert_close(data.grad, expected_gradient)
    assert torch.isfinite(templates.grad).all()
    assert not templates.grad[[0, 2, 3, 4]].any()


def test_matched_filter_accepts_batched_banks_and_matches_scalar_searches() -> None:
    data = torch.tensor([[0.0, 3.0, 1.0], [3.0, 0.0, 0.5]])
    first = torch.eye(3)
    bank = torch.stack((first, first.flip(0)))
    result = search_spectral_templates(data, bank, template_chunk_size=1)
    assert result.index.tolist() == [1, 2]
    for row in range(2):
        scalar = search_spectral_templates(data[row], bank[row])
        torch.testing.assert_close(result.index[row], scalar.index)
        torch.testing.assert_close(result.amplitude[row], scalar.amplitude)
        torch.testing.assert_close(result.delta_chi2[row], scalar.delta_chi2)


def test_native_gaussian_refinement_profiles_amplitude_and_keeps_response_gradients() -> (
    None
):
    pytest.importorskip("torchregress")
    edges = torch.linspace(6495.0, 6505.0, 101, dtype=torch.float64)
    center, width, flux = 6500.23, 0.51, -4.2
    gain = torch.linspace(0.8, 1.2, 25, dtype=edges.dtype, requires_grad=True)

    def response(profile: torch.Tensor) -> torch.Tensor:
        return gain * profile.reshape(-1, 4).sum(dim=-1)

    with torch.no_grad():
        data = flux * response(
            gaussian_line_profile(edges, center, width, bin_edges=True)
        )
        data[8] = torch.nan
    variance = torch.linspace(0.05, 0.1, data.numel(), dtype=data.dtype)
    weight = torch.ones_like(data)
    weight[9] = 0.5
    mask = torch.ones_like(data, dtype=torch.bool)
    mask[10] = False
    fit = fit_gaussian_line(
        edges,
        data,
        initial_center=6500.0,
        initial_sigma=0.65,
        center_bounds=(6499.5, 6501.0),
        sigma_bounds=(0.3, 1.0),
        bin_edges=True,
        variance=variance,
        weights=weight,
        mask=mask,
        response=response,
        tol=1e-7,
    )
    assert fit.converged
    assert abs(float(fit.center) - center) < 3e-5
    assert abs(float(fit.sigma) - width) < 3e-5
    torch.testing.assert_close(fit.amplitude, data.new_tensor(flux), rtol=1e-5, atol=0)
    assert not fit.center.requires_grad and not fit.sigma.requires_grad
    assert gain.grad is None
    assert not fit.valid[8] and not fit.valid[10]
    assert torch.isnan(fit.residuals[~fit.valid]).all()
    template = response(
        gaussian_line_profile(edges, fit.center, fit.sigma, bin_edges=True)
    )
    p = weight[fit.valid] / variance[fit.valid]
    t = template[fit.valid]
    influence = p * t / (p * t.square()).sum()
    torch.testing.assert_close(
        fit.amplitude_variance, (variance[fit.valid] * influence.square()).sum()
    )
    fit.model.sum().backward()
    assert gain.grad is not None and torch.isfinite(gain.grad).all()
    assert gain.grad.abs().sum() > 0


def test_native_gaussian_refinement_huber_uses_noise_scale_and_masks() -> None:
    pytest.importorskip("torchregress")
    x = torch.linspace(-3.0, 3.0, 91, dtype=torch.float64)
    center, sigma, area = 0.2, 0.65, 3.5
    y = area * gaussian_line_profile(x, center, sigma)
    y[55] += 5.0
    y[25] = torch.nan
    noise = torch.linspace(0.0004, 0.0016, x.numel(), dtype=x.dtype)
    options = {
        "initial_center": 0.0,
        "initial_sigma": 0.7,
        "center_bounds": (-0.5, 0.8),
        "sigma_bounds": (0.3, 1.2),
        "variance": noise,
    }
    robust = fit_gaussian_line(x, y, **options, huber_delta=1.4, max_iter=100)
    ordinary = fit_gaussian_line(x, y, **options)
    robust_error = (robust.center - center).abs() + (robust.sigma - sigma).abs()
    ordinary_error = (ordinary.center - center).abs() + (ordinary.sigma - sigma).abs()
    assert robust_error < 0.015
    assert robust_error < ordinary_error
    assert robust.amplitude_variance is None
    assert not robust.valid[25] and torch.isnan(robust.residuals[25])
    residual = (y[robust.valid] - robust.model[robust.valid]) / noise[
        robust.valid
    ].sqrt()
    expected = torch.nn.functional.huber_loss(
        residual,
        torch.zeros_like(residual),
        reduction="sum",
        delta=1.4,
    )
    torch.testing.assert_close(robust.objective, expected)


def test_native_gaussian_refinement_rejects_initialization_outside_bounds() -> None:
    x = torch.linspace(-1.0, 1.0, 11)
    with pytest.raises(ValueError, match="initial parameters"):
        fit_gaussian_line(
            x,
            x,
            initial_center=2.0,
            initial_sigma=0.2,
            center_bounds=(-1.0, 1.0),
            sigma_bounds=(0.1, 0.5),
        )


@pytest.mark.parametrize("device", _DEVICES[:2])
def test_tied_gaussian_multiplet_recovers_velocity_and_signed_total_flux(
    device: str,
) -> None:
    pytest.importorskip("torchregress")
    # A velocity grid in km/s. The detector bins contain groups of four
    # irregular source sub-bins and have a distinct response per detector bin.
    fine = torch.linspace(5.0, -5.0, 121, dtype=torch.float64, device=device)
    edges = fine + 0.03 * torch.sin(fine)
    offsets = edges.new_tensor([-1.3, 0.0, 1.05], requires_grad=True)
    ratios = edges.new_tensor([1.0, 3.0, 2.0], requires_grad=True)
    velocity, sigma, total_flux = 0.28, 0.46, -5.75
    throughput = torch.linspace(0.8, 1.2, 30, dtype=edges.dtype, device=device)

    def response(bins: torch.Tensor) -> torch.Tensor:
        return bins.reshape(-1, 4).sum(-1) * throughput

    standard_normal = torch.distributions.Normal(
        edges.new_zeros(()), edges.new_ones(())
    )
    with torch.no_grad():
        cdf = standard_normal.cdf((edges - velocity - offsets[:, None]) / sigma)
        areas = cdf[:, :-1] - cdf[:, 1:]
        injected = response(total_flux * (ratios / 6.0) @ areas)
        data = injected.clone()
        data[13] = torch.nan
    mask = torch.ones_like(data, dtype=torch.bool)
    mask[20] = False
    variance = torch.linspace(
        0.02, 0.05, data.numel(), dtype=edges.dtype, device=device
    )
    fit = fit_gaussian_line(
        edges,
        data,
        initial_center=0.1,
        initial_sigma=0.62,
        center_bounds=(-0.6, 0.9),
        sigma_bounds=(0.22, 0.95),
        component_offsets=offsets,
        component_strengths=ratios,
        bin_edges=True,
        variance=variance,
        mask=mask,
        response=response,
        tol=1e-7,
    )
    assert fit.converged
    torch.testing.assert_close(
        fit.center, edges.new_tensor(velocity), rtol=0, atol=3e-5
    )
    torch.testing.assert_close(fit.sigma, edges.new_tensor(sigma), rtol=0, atol=3e-5)
    torch.testing.assert_close(
        fit.amplitude, edges.new_tensor(total_flux), rtol=1e-5, atol=0
    )
    torch.testing.assert_close(fit.model, injected, rtol=1e-4, atol=3e-6)
    assert not fit.valid[13] and not fit.valid[20]
    fit.model[11].backward()
    assert offsets.grad is not None and ratios.grad is not None
    assert bool(torch.isfinite(offsets.grad).all() & torch.isfinite(ratios.grad).all())
    assert bool((offsets.grad != 0).any() & (ratios.grad != 0).any())
    torch.testing.assert_close(
        ratios.grad @ ratios, edges.new_zeros(()), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    ("offsets", "strengths", "error"),
    [
        ((0.0,), None, "supplied together"),
        ((0.0, 1.0), (1.0,), "matching nonempty vectors"),
        ((0.0, float("inf")), (1.0, 1.0), "centers must be finite"),
        ((0.0, 1.0), (1.0, -1.0), "nonnegative"),
        ((0.0, 1.0), (0.0, 0.0), "positive sum"),
    ],
)
def test_tied_gaussian_multiplet_validates_component_parameters(
    offsets: tuple[float, ...], strengths: tuple[float, ...] | None, error: str
) -> None:
    x = torch.linspace(-1.0, 1.0, 11)
    with pytest.raises(ValueError, match=error):
        fit_gaussian_line(
            x,
            x,
            initial_center=0.0,
            initial_sigma=0.2,
            center_bounds=(-1.0, 1.0),
            sigma_bounds=(0.1, 0.5),
            component_offsets=offsets,
            component_strengths=strengths,
        )
