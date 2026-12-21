"""Calibrated detector extraction and fitting on native spectral samples."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module

import torch
from torch import Tensor

from .device import resolve_device

__all__ = [
    "SpectralExtraction",
    "SpectralGaussianFit",
    "SpectralLinearFit",
    "SpectralPolynomialFit",
    "SpectralTemplateSearch",
    "extract_aperture",
    "fit_gaussian_line",
    "fit_spectral_polynomial",
    "fit_spectral_templates",
    "gaussian_line_profile",
    "search_spectral_templates",
]


@dataclass(frozen=True)
class SpectralExtraction:
    """Aperture flux, diagonal variance, usability, and detector-space weights.

    The first three tensors have shape ``(..., dispersion)``. The detector
    weights have the original image shape. For fixed geometry, variance, and
    usability, they are the linear extraction response.
    """

    flux: Tensor
    variance: Tensor
    valid: Tensor
    weights: Tensor


@dataclass(frozen=True)
class SpectralLinearFit:
    """Coefficients and model diagnostics on the observed grid.

    Gaussian fits return the sampling covariance under the supplied independent
    variances. Robust fits return ``None`` for covariance. The model is defined
    wherever the templates are finite, even for masked observations, and the
    residuals are data minus model on usable rows and NaN elsewhere.
    ``solved`` marks each fitted spectrum. In a batch, an underdetermined or
    rank-deficient spectrum has NaN coefficients, covariance and model.
    """

    coefficients: Tensor
    covariance: Tensor | None
    model: Tensor
    residuals: Tensor
    valid: Tensor
    solved: Tensor


@dataclass(frozen=True)
class SpectralPolynomialFit:
    """Chebyshev fit in the coordinate ``(x - origin) / scale``.

    ``domain`` stores the two endpoints of the usable calibration samples.
    The fit diagnostics and coefficient covariance are available in ``fit``.
    """

    origin: Tensor
    scale: Tensor
    domain: Tensor
    fit: SpectralLinearFit

    def __call__(self, coordinate: Tensor) -> Tensor:
        """Evaluate on supplied coordinates, with extrapolation outside the domain."""
        resolve_device(None, self.origin, coordinate)
        if coordinate.is_complex():
            raise TypeError("coordinate must be real")
        normalized = (coordinate - self.origin) / self.scale
        basis = _chebyshev(normalized, self.fit.coefficients.numel() - 1)
        return (self.fit.coefficients.to(basis.dtype) * basis).sum(dim=-1)


@dataclass(frozen=True)
class SpectralTemplateSearch:
    """Best native template and its signed amplitude for each spectrum.

    The statistic is the decrease in weighted chi-square from zero signal.
    Variance propagates the supplied diagonal measurement noise through the
    chosen template fit. Unsupported spectra use index -1, zero amplitude
    and delta chi-square, and infinite variance.
    """

    index: Tensor
    amplitude: Tensor
    variance: Tensor
    delta_chi2: Tensor
    valid: Tensor


@dataclass(frozen=True)
class SpectralGaussianFit:
    """Bounded Gaussian line or multiplet fit with observed-grid diagnostics.

    The objective is the weighted sum of half-squared or Huber penalties on
    standardized residuals. Gaussian amplitude variance conditions on the
    fitted center and width. Robust amplitude variance is unspecified.
    ``converged`` reports local projected stationarity within the bounds.
    For a multiplet, ``center`` is the common coordinate origin for the
    supplied offsets and ``amplitude`` is the signed total line flux.
    """

    center: Tensor
    sigma: Tensor
    amplitude: Tensor
    amplitude_variance: Tensor | None
    model: Tensor
    residuals: Tensor
    valid: Tensor
    objective: Tensor
    converged: bool


def _working_dtype(*values: Tensor | float | None) -> torch.dtype:
    dtype = torch.float32
    for value in values:
        if isinstance(value, Tensor):
            if value.is_complex():
                raise TypeError("spectral fitting and extraction require real inputs")
            dtype = torch.promote_types(dtype, value.dtype)
    return dtype


def _broadcast(
    value: Tensor | float | None,
    like: Tensor,
    name: str,
    *,
    default: float = 1.0,
) -> Tensor:
    tensor = torch.as_tensor(
        default if value is None else value, dtype=like.dtype, device=like.device
    )
    try:
        return torch.broadcast_to(tensor, like.shape)
    except RuntimeError as error:
        raise ValueError(f"{name} must broadcast to {tuple(like.shape)}") from error


def _valid_mask(mask: Tensor | None, like: Tensor) -> Tensor:
    if mask is None:
        return torch.ones_like(like, dtype=torch.bool)
    if mask.dtype != torch.bool:
        raise TypeError("mask must be Boolean, with True for usable samples")
    try:
        return torch.broadcast_to(mask, like.shape)
    except RuntimeError as error:
        raise ValueError(f"mask must broadcast to {tuple(like.shape)}") from error


def extract_aperture(
    data: Tensor,
    variance: Tensor | float,
    *,
    aperture: Tensor | float | None = None,
    profile: Tensor | None = None,
    background: Tensor | float | None = None,
    mask: Tensor | None = None,
) -> SpectralExtraction:
    """Extract independent columns from ``(..., cross_dispersion, dispersion)``.

    Auxiliary arrays broadcast to the detector image. Variance is the diagonal
    variance of the background-subtracted pixels. A Boolean mask marks usable
    pixels with True. Pixels with nonfinite data, background, or variance, or
    nonpositive variance, are excluded.

    With a boxcar, aperture coefficients in [0, 1] multiply the pixels before
    summation. The default is the whole supplied image. Missing pixels reduce
    the summed flux, with no correction for lost aperture area.

    With a fixed Horne profile, the aperture defines binary geometric support
    and the nonnegative profile is normalized over that support before applying
    the usability mask. The fitted flux is the amplitude of the full
    normalized profile within that aperture. The profile and variance are
    supplied by the caller and are held fixed in the noise calculation. Empty
    columns return zero flux and infinite variance with ``valid=False``.
    """
    if data.ndim < 2 or data.shape[-2] == 0:
        raise ValueError("data must have a nonempty cross-dispersion axis")
    resolve_device(None, data, variance, aperture, profile, background, mask)
    dtype = _working_dtype(data, variance, aperture, profile, background)
    image = data.to(dtype)
    noise = _broadcast(variance, image, "variance")
    sky = _broadcast(background, image, "background", default=0.0)
    area = _broadcast(aperture, image, "aperture")
    if not bool(((area >= 0) & (area <= 1)).all()):
        raise ValueError("aperture fractions must lie in [0, 1]")
    usable = (
        (area > 0)
        & _valid_mask(mask, image)
        & torch.isfinite(image)
        & torch.isfinite(sky)
        & torch.isfinite(noise)
        & (noise > 0)
    )
    signal = torch.where(usable, image, 0.0) - torch.where(usable, sky, 0.0)
    if profile is None:
        coefficients = torch.where(usable, area, 0.0)
        valid = usable.any(dim=-2)
        flux_variance = (coefficients.square() * torch.where(usable, noise, 0.0)).sum(
            dim=-2
        )
    else:
        if not bool(((area == 0) | (area == 1)).all()):
            raise ValueError("a Horne profile requires a binary aperture")
        spatial = torch.where(area > 0, _broadcast(profile, image, "profile"), 0.0)
        if not bool((torch.isfinite(spatial) & (spatial >= 0)).all()):
            raise ValueError(
                "profile must be finite and nonnegative inside the aperture"
            )
        # Scale before normalizing so a finite profile cannot overflow its sum.
        peak = spatial.amax(dim=-2, keepdim=True)
        spatial = spatial / torch.where(peak > 0, peak, 1.0)
        mass = spatial.sum(dim=-2, keepdim=True)
        spatial = spatial / torch.where(mass > 0, mass, 1.0)
        use_profile = usable & (spatial > 0)
        reference = torch.where(use_profile, noise, torch.inf).amin(
            dim=-2, keepdim=True
        )
        reference = torch.where(use_profile.any(dim=-2, keepdim=True), reference, 1.0)
        precision = reference / torch.where(use_profile, noise, reference)
        numerator = torch.where(use_profile, spatial * precision, 0.0)
        information = (numerator * spatial).sum(dim=-2, keepdim=True)
        valid = information.squeeze(-2) > 0
        denominator = torch.where(information > 0, information, 1.0)
        coefficients = numerator / denominator
        flux_variance = (reference / denominator).squeeze(-2)

    flux = (coefficients * signal).sum(dim=-2)
    return SpectralExtraction(
        flux, torch.where(valid, flux_variance, torch.inf), valid, coefficients
    )


def _noise(
    data: Tensor,
    variance: Tensor | float | None,
    weights: Tensor | float | None,
    mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    noise = _broadcast(variance, data, "variance")
    weight = _broadcast(weights, data, "weights")
    if not bool((torch.isfinite(weight) & (weight >= 0)).all()):
        raise ValueError("weights must be finite and nonnegative")
    valid = _valid_mask(mask, data) & torch.isfinite(data)
    return noise, weight, valid & torch.isfinite(noise) & (noise > 0) & (weight > 0)


def _chebyshev(x: Tensor, degree: int) -> Tensor:
    columns = [torch.ones_like(x)]
    if degree > 0:
        columns.append(x)
    for _ in range(2, degree + 1):
        columns.append(2 * x * columns[-1] - columns[-2])
    return torch.stack(columns, dim=-1)


def _factor(design: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    if design.shape[0] < design.shape[1]:
        raise ValueError("spectral fit has fewer usable samples than coefficients")
    if not bool(torch.isfinite(design).all()):
        raise ValueError("weighted spectral design must be finite")
    # Equilibrate columns before judging rank: template units and normalization
    # are chosen by the caller and must not decide which model terms survive.
    scale = design.abs().amax(dim=0)
    if bool((scale == 0).any()):
        raise ValueError("spectral design is rank deficient")
    q, r = torch.linalg.qr(design / scale, mode="reduced")
    values = torch.linalg.svdvals(r.detach())
    tolerance = max(design.shape) * torch.finfo(design.dtype).eps * values[0]
    if bool(values[-1] <= tolerance):
        raise ValueError("spectral design is rank deficient")
    return q, r, scale


def _upper_solve(upper: Tensor, rhs: Tensor) -> Tensor:
    return torch.linalg.solve_triangular(upper, rhs.unsqueeze(-1), upper=True).squeeze(
        -1
    )


def _gaussian_solution(
    q: Tensor, r: Tensor, scale: Tensor, weighted_data: Tensor, weighted_sigma: Tensor
) -> tuple[Tensor, Tensor]:
    rhs = (q.mT @ weighted_data.unsqueeze(-1)).squeeze(-1)
    coefficients = _upper_solve(r, rhs) / scale
    # Objective weights modify the estimator's covariance L diag(variance) Lᵀ.
    covariance_root = torch.linalg.solve_triangular(
        r, q.mT * weighted_sigma.unsqueeze(-2), upper=True
    ) / scale.unsqueeze(-1)
    return coefficients, covariance_root @ covariance_root.mT


def _huber_fit(
    design: Tensor,
    data: Tensor,
    weights: Tensor,
    reference_sigma: Tensor,
    initial: Tensor,
    delta: float,
) -> Tensor:
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("huber_delta must be finite and positive")
    try:
        backend = import_module("torchregress.algorithms.irls_fit")
    except ModuleNotFoundError as error:
        if error.name not in {"torchregress", "torchregress.algorithms.irls_fit"}:
            raise
        raise ImportError(
            "Huber spectral fitting requires torchregress>=0.3.0. Install torchsky[spectral_fit]."
        ) from error

    def residuals(coefficients: Tensor) -> Tensor:
        return (data - design @ coefficients) / reference_sigma

    def refit(_coefficients: Tensor, precision: Tensor) -> Tensor:
        root = precision.sqrt()
        q, r, scale = _factor(design * root[:, None])
        return _upper_solve(r, q.mT @ (root * data)) / scale

    with torch.no_grad():
        result = backend.iteratively_reweighted_fit(
            backend.IRLSCallbacks(residuals, refit),
            initial,
            backend.IRLSFitConfig(
                base_precision=weights,
                scale="none",
                weight_params={"delta": delta},
                objective_tol=max(1e-8, torch.finfo(data.dtype).eps),
                min_effective_samples=0.0,
            ),
        )
        if not result.converged:
            raise RuntimeError(f"Huber spectral fit did not converge: {result.message}")
        standardized = residuals(result.state)
        inner = standardized.abs() <= delta

    # Within a fixed Huber active set, inliers supply quadratic curvature and
    # outliers contribute a constant signed score. Solve that system to give
    # the fitted coefficients their derivative rather than freezing IRLS weights.
    root = weights[inner].sqrt()
    q, r, scale = _factor(design[inner] * root[:, None])
    outer_design = design[~inner] / scale
    outer_score = (weights[~inner] * standardized[~inner].sign()) * (
        delta * reference_sigma
    )
    correction = torch.linalg.solve_triangular(
        r.mT, (outer_design.mT @ outer_score).unsqueeze(-1), upper=False
    ).squeeze(-1)
    coefficients = _upper_solve(r, q.mT @ (root * data[inner]) + correction) / scale
    if not bool((inner == (residuals(coefficients).abs() <= delta)).all()):
        raise RuntimeError("Huber spectral fit did not settle on a stable active set")
    return coefficients


def _fit(
    design: Tensor,
    data: Tensor,
    noise: Tensor,
    weights: Tensor,
    valid: Tensor,
    huber_delta: float | None,
) -> SpectralLinearFit:
    finite_design = torch.isfinite(design).all(dim=-1)
    valid = valid & finite_design
    if not bool(valid.any()):
        raise ValueError("spectral fit has no usable samples")
    sigma = noise[valid].sqrt()
    reference_sigma = sigma.amin()
    whitener = reference_sigma / sigma
    base_design = design[valid] * whitener[:, None]
    base_data = data[valid] * whitener
    weight = weights[valid]
    root = weight.sqrt()
    if huber_delta is None:
        q, r, scale = _factor(base_design * root[:, None])
        coefficients, covariance = _gaussian_solution(
            q, r, scale, root * base_data, root * reference_sigma
        )
    else:
        with torch.no_grad():
            q, r, scale = _factor(base_design * root[:, None])
            initial = _upper_solve(r, q.mT @ (root * base_data)) / scale
        coefficients = _huber_fit(
            base_design, base_data, weight, reference_sigma, initial, huber_delta
        )
        covariance = None
    safe_design = torch.where(finite_design[:, None], design, 0.0)
    model = safe_design @ coefficients
    residuals = torch.where(valid, data - model, torch.nan)
    return SpectralLinearFit(
        coefficients,
        covariance,
        torch.where(finite_design, model, torch.nan),
        residuals,
        valid,
        data.new_ones((), dtype=torch.bool),
    )


def _fit_batched(
    design: Tensor, data: Tensor, noise: Tensor, weights: Tensor, valid: Tensor
) -> SpectralLinearFit:
    samples, components = design.shape[-2:]
    batch = data.shape[:-1]
    if samples < components:
        missing = torch.full_like(data, torch.nan)
        return SpectralLinearFit(
            data.new_full((*batch, components), torch.nan),
            data.new_full((*batch, components, components), torch.nan),
            missing,
            missing,
            torch.zeros_like(valid),
            data.new_zeros(batch, dtype=torch.bool),
        )

    finite_design = torch.isfinite(design).all(dim=-1)
    valid = valid & finite_design
    sigma = torch.where(valid, noise, 1.0).sqrt()
    reference = torch.where(valid, sigma, torch.inf).amin(dim=-1, keepdim=True)
    reference = torch.where(valid.any(dim=-1, keepdim=True), reference, 1.0)
    root_weight = torch.where(valid, torch.where(valid, weights, 1.0).sqrt(), 0.0)
    transform = root_weight * (reference / torch.where(valid, sigma, reference))
    safe_design = torch.where(finite_design[..., None], design, 0.0)
    weighted_design = (
        torch.where(valid[..., None], safe_design, 0.0) * transform[..., None]
    )
    weighted_data = torch.where(valid, data, 0.0) * transform
    finite = torch.isfinite(weighted_design).all(dim=(-2, -1)) & torch.isfinite(
        weighted_data
    ).all(dim=-1)
    weighted_design = torch.where(finite[..., None, None], weighted_design, 0.0)
    scale = weighted_design.abs().amax(dim=-2)
    scale = torch.where(scale > 0, scale, 1.0)
    scaled = weighted_design / scale.unsqueeze(-2)
    q, r = torch.linalg.qr(scaled, mode="reduced")
    values = torch.linalg.svdvals(r.detach())
    count = valid.sum(dim=-1)
    tolerance = count * torch.finfo(design.dtype).eps * values[..., 0]
    solved = finite & (count >= components) & (values[..., -1] > tolerance)
    if not bool(solved.all()):
        # Give invalid rows a full-rank dummy before differentiating QR.
        identity = torch.eye(samples, components, dtype=data.dtype, device=data.device)
        scaled = torch.where(solved[..., None, None], scaled, identity)
        q, r = torch.linalg.qr(scaled, mode="reduced")
    weighted_data = torch.where(solved[..., None], weighted_data, 0.0)
    scale = torch.where(solved[..., None], scale, 1.0)
    weighted_sigma = torch.where(solved[..., None], root_weight * reference, 0.0)
    coefficients, covariance = _gaussian_solution(
        q, r, scale, weighted_data, weighted_sigma
    )
    usable_data = valid & solved[..., None]
    model = (safe_design @ coefficients.unsqueeze(-1)).squeeze(-1)
    return SpectralLinearFit(
        torch.where(solved[..., None], coefficients, torch.nan),
        torch.where(solved[..., None, None], covariance, torch.nan),
        torch.where(solved[..., None] & finite_design, model, torch.nan),
        torch.where(usable_data, data - model, torch.nan),
        usable_data,
        solved,
    )


def fit_spectral_templates(
    data: Tensor,
    templates: Tensor,
    *,
    variance: Tensor | float | None = None,
    weights: Tensor | float | None = None,
    mask: Tensor | None = None,
    response: Callable[[Tensor], Tensor] | None = None,
    huber_delta: float | None = None,
) -> SpectralLinearFit:
    """Fit spectra as linear combinations of continuum and line templates.

    Data and templates end in ``(observed_samples,)`` and
    ``(components, source_samples)`` respectively. Broadcast leading axes
    over a batch. A linear response folds each component to the observed grid.
    The callable receives ``(components, *batch, source_samples)`` and
    preserves all leading axes. A single spectrum uses the same contract
    with no batch axes. Without a response, templates live on the observed
    grid. Coefficient units follow the normalization of each template.

    Variance declares independent measurement noise, with unit variance by
    default. Dimensionless weights multiply the objective, and zero weights,
    false mask entries, nonfinite data/template rows, and nonpositive or
    nonfinite variances exclude observations. Weights must be nonnegative
    and finite. For one spectrum, TorchRegress fits the weighted Huber
    objective on residuals divided by their standard deviations. Omit the
    threshold for an exact Gaussian weighted least-squares objective.
    """
    if data.ndim < 1 or templates.ndim < 2 or min(templates.shape[-2:]) == 0:
        raise ValueError(
            "expected (..., components, samples) templates and (..., samples) data"
        )
    resolve_device(None, data, templates, variance, weights, mask)
    if templates.is_complex():
        raise TypeError("templates must be real")
    batch = torch.broadcast_shapes(data.shape[:-1], templates.shape[:-2])
    if batch and huber_delta is not None:
        raise ValueError("Huber spectral fitting requires a single spectrum")
    data = data.expand(*batch, data.shape[-1])
    components, source_samples = templates.shape[-2:]
    templates = templates.expand(*batch, components, source_samples)
    folded = (
        templates
        if response is None
        else response(templates.movedim(-2, 0)).movedim(0, -2)
    )
    if folded.shape != (*batch, components, data.shape[-1]):
        raise ValueError(
            "folded templates must preserve batch and component dimensions and match data samples"
        )
    resolve_device(None, data, folded)
    dtype = _working_dtype(data, folded, variance, weights)
    data = data.to(dtype)
    noise, weight, valid = _noise(data, variance, weights, mask)
    design = folded.to(dtype).mT
    if batch:
        return _fit_batched(design, data, noise, weight, valid)
    return _fit(design, data, noise, weight, valid, huber_delta)


def fit_spectral_polynomial(
    coordinate: Tensor,
    data: Tensor,
    *,
    degree: int,
    variance: Tensor | float | None = None,
    weights: Tensor | float | None = None,
    mask: Tensor | None = None,
    huber_delta: float | None = None,
) -> SpectralPolynomialFit:
    """Fit a trace, dispersion solution, or continuum in normalized coordinates.

    Supply matched one-dimensional coordinate and value vectors. The degree
    determines the number of Chebyshev coefficients. Variance, weights, mask,
    and robust objective have the same meanings as in
    :func:`fit_spectral_templates`. Nonfinite coordinates are also excluded.
    """
    if type(degree) is not int or degree < 0:
        raise ValueError("degree must be a nonnegative integer")
    if coordinate.ndim != 1 or coordinate.shape != data.shape:
        raise ValueError("coordinate and data must be matching 1D tensors")
    resolve_device(None, coordinate, data, variance, weights, mask)
    dtype = _working_dtype(coordinate, data, variance, weights)
    coordinate, data = coordinate.to(dtype), data.to(dtype)
    noise, weight, valid = _noise(data, variance, weights, mask)
    finite = torch.isfinite(coordinate)
    valid = valid & finite
    if int(valid.sum()) <= degree:
        raise ValueError("spectral fit has fewer usable samples than coefficients")
    selected = coordinate[valid]
    lower, upper = selected.amin(), selected.amax()
    origin = 0.5 * lower + 0.5 * upper
    half_width = 0.5 * upper - 0.5 * lower
    scale = torch.where(half_width == 0, 1.0, half_width)
    normalized = (torch.where(finite, coordinate, origin) - origin) / scale
    basis = torch.where(finite[:, None], _chebyshev(normalized, degree), torch.nan)
    fit = _fit(basis, data, noise, weight, valid, huber_delta)
    return SpectralPolynomialFit(origin, scale, torch.stack((lower, upper)), fit)


def gaussian_line_profile(
    coordinate: Tensor,
    center: Tensor | float,
    sigma: Tensor | float,
    *,
    bin_edges: bool = False,
) -> Tensor:
    """Evaluate a unit-area Gaussian on native coordinates.

    With point coordinates, the profile has inverse-coordinate units. With
    ``bin_edges=True``, it returns the fraction of the full line in each bin
    using ascending or descending edges. A fitted amplitude is integrated
    line flux in both conventions. Center and positive sigma are in the
    coordinate unit and broadcast with the leading grid dimensions. Sum
    profiles with fixed ratios to construct a tied-component template.
    """
    resolve_device(None, coordinate, center, sigma)
    dtype = _working_dtype(coordinate, center, sigma)
    if coordinate.ndim < 1 or coordinate.shape[-1] < 1 + int(bin_edges):
        raise ValueError("Gaussian profiles require a trailing coordinate grid")
    coordinate = coordinate.to(dtype)
    center = torch.as_tensor(center, dtype=dtype, device=coordinate.device)
    sigma = torch.as_tensor(sigma, dtype=dtype, device=coordinate.device)
    if not bool(torch.isfinite(coordinate).all() and torch.isfinite(center).all()):
        raise ValueError("Gaussian coordinates and center must be finite")
    if not bool((torch.isfinite(sigma) & (sigma > 0)).all()):
        raise ValueError("Gaussian sigma must be finite and positive")
    z = (coordinate - center.unsqueeze(-1)) / sigma.unsqueeze(-1)
    if not bin_edges:
        return torch.exp(-0.5 * z.square()) / (
            math.sqrt(2 * math.pi) * sigma.unsqueeze(-1)
        )

    delta = coordinate.diff(dim=-1)
    if not bool(((delta > 0).all(-1) | (delta < 0).all(-1)).all()):
        raise ValueError("Gaussian bin edges must be strictly monotonic")
    z = z / math.sqrt(2)
    left, right = z[..., :-1], z[..., 1:]
    low, high = torch.minimum(left, right), torch.maximum(left, right)
    # Each tail uses differences of survival probabilities to avoid
    # subtracting two CDF values that have already rounded to one.
    middle = torch.erf(high) - torch.erf(low)
    upper = torch.erfc(low) - torch.erfc(high)
    lower = torch.erfc(-high) - torch.erfc(-low)
    return 0.5 * torch.where(low >= 0, upper, torch.where(high <= 0, lower, middle))


def search_spectral_templates(
    data: Tensor,
    templates: Tensor,
    *,
    variance: Tensor | float | None = None,
    weights: Tensor | float | None = None,
    mask: Tensor | None = None,
    template_chunk_size: int = 256,
) -> SpectralTemplateSearch:
    """Find the template with the largest single-amplitude fit improvement.

    Data end in ``(samples,)``. Templates end in ``(candidates, samples)``
    and may be shared or broadcast over the data batch. Apply any response
    before searching, and provide continuum-subtracted data when needed.
    Variance, objective weights and masks have the same meanings as in
    :func:`fit_spectral_templates`. Templates must be finite on every usable
    sample and have positive weighted norm. Equal scores select the earliest
    candidate. Amplitudes are unconstrained, so negative values can identify
    absorption or anticorrelated templates.

    Shared banks use matrix products with at most ``template_chunk_size``
    candidates at once. Fit diagnostics retain gradients for the selected
    template and data within regions of fixed selection and usability.
    """
    if (
        data.ndim < 1
        or templates.ndim < 2
        or min(templates.shape[-2:]) < 1
        or data.shape[-1] != templates.shape[-1]
    ):
        raise ValueError(
            "data and templates must have a matching, nonempty native sample axis"
        )
    if type(template_chunk_size) is not int or template_chunk_size < 1:
        raise ValueError("template_chunk_size must be a positive integer")
    resolve_device(None, data, templates, variance, weights, mask)
    dtype = _working_dtype(data, templates, variance, weights)
    batch = torch.broadcast_shapes(data.shape[:-1], templates.shape[:-2])
    sample_count = data.shape[-1]
    data = data.to(dtype).expand(*batch, sample_count)
    noise, weight, usable = _noise(data, variance, weights, mask)
    safe_data = torch.where(usable, data, 0.0)
    sigma = torch.where(usable, noise, 1.0).sqrt()
    reference = torch.where(usable, sigma, torch.inf).amin(dim=-1, keepdim=True)
    reference = torch.where(usable.any(dim=-1, keepdim=True), reference, 1.0)
    weight = torch.where(usable, weight, 0.0)
    peak_weight = weight.amax(dim=-1, keepdim=True)
    weight = weight / torch.where(peak_weight > 0, peak_weight, 1.0)
    precision = weight * (reference / torch.where(usable, sigma, reference)).square()

    def product(rows: Tensor, bank: Tensor) -> Tensor:
        if bank.ndim == 2:
            return rows @ bank.mT
        return (rows.unsqueeze(-2) @ bank.mT).squeeze(-2)

    with torch.no_grad():
        index = data.new_full(batch, -1, dtype=torch.int64)
        best = data.new_full(batch, -torch.inf)
        weighted_data = safe_data * precision
        usable_float = usable.to(dtype)
        for start in range(0, templates.shape[-2], template_chunk_size):
            bank = templates[..., start : start + template_chunk_size, :].to(dtype)
            finite = torch.isfinite(bank)
            bank = torch.where(finite, bank, 0.0)
            scale = bank.abs().amax(dim=-1, keepdim=True)
            bank = bank / torch.where(scale > 0, scale, 1.0)
            numerator = product(weighted_data, bank)
            info = product(precision, bank.square())
            coverage = product(usable_float, (~finite).to(dtype)) == 0
            supported = coverage & (info > 0) & torch.isfinite(numerator)
            safe_info = torch.where(info > 0, info, 1.0)
            score = torch.where(
                supported, numerator.abs() / safe_info.sqrt(), -torch.inf
            )
            score, local = score.max(dim=-1)
            better = score > best
            best = torch.where(better, score, best)
            index = torch.where(better, local + start, index)

    safe_index = index.clamp_min(0)
    if templates.ndim == 2:
        chosen = templates[safe_index]
    else:
        gather = safe_index[..., None, None].expand(*batch, 1, sample_count)
        chosen = (
            templates.expand(*batch, *templates.shape[-2:])
            .gather(-2, gather)
            .squeeze(-2)
        )
    solved = index >= 0
    chosen = torch.where(usable & solved[..., None], chosen.to(dtype), 0.0)
    scale = chosen.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(scale > 0, scale, 1.0)
    chosen = chosen / scale
    numerator = (safe_data * precision * chosen).sum(dim=-1)
    info = (precision * chosen.square()).sum(dim=-1)
    normalized_info = torch.where(solved, info, 1.0)
    amplitude = (numerator / normalized_info) / scale.squeeze(-1)
    influence = ((precision * chosen) / normalized_info.unsqueeze(-1)) / scale
    amplitude_variance = (influence * sigma).square().sum(dim=-1)
    significance = (numerator / normalized_info.sqrt()) / reference.squeeze(-1)
    weight_scale = torch.where(solved, peak_weight.squeeze(-1), 1.0).sqrt()
    delta_chi2 = (significance * weight_scale).square()
    return SpectralTemplateSearch(
        index,
        amplitude,
        torch.where(solved, amplitude_variance, torch.inf),
        delta_chi2,
        solved,
    )


def fit_gaussian_line(
    coordinate: Tensor,
    data: Tensor,
    *,
    initial_center: float,
    initial_sigma: float,
    center_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
    component_offsets: Tensor | Sequence[float] | None = None,
    component_strengths: Tensor | Sequence[float] | None = None,
    bin_edges: bool = False,
    variance: Tensor | float | None = None,
    weights: Tensor | float | None = None,
    mask: Tensor | None = None,
    response: Callable[[Tensor], Tensor] | None = None,
    huber_delta: float | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> SpectralGaussianFit:
    """Refine a Gaussian line or tied multiplet on native spectral samples.

    Supply continuum-subtracted 1D data, finite bounds and an initial center
    and width strictly inside those bounds. A fixed linear response can map
    the 1D source profile to the observed grid before evaluating the loss.
    The signed amplitude is integrated line flux. At least three usable
    observed samples are required.

    For a multiplet, provide matching vectors of ``component_offsets`` and
    nonnegative ``component_strengths``. Every component has center equal to
    the fitted center plus its offset and the same fitted standard deviation.
    Offsets and width are in the coordinate unit. Supply a velocity grid for
    ties specified in velocity. Strengths are normalized to unit sum so each
    component's integrated flux is the total amplitude times its normalized
    strength. For bin-integrated data, Gaussian mass is integrated over the
    supplied edges for each component before summation and response folding.

    TorchRegress supplies the weighted Gaussian or Huber objective. PyTorch
    L-BFGS solves the bounded local problem using normalized center and
    log-width. Gaussian fits eliminate the amplitude by exact weighted
    projection. Huber fits optimize amplitude jointly. Nonlinear estimates
    are detached from the optimization history. The returned model remains
    differentiable through the supplied coordinates, component parameters,
    response and Gaussian amplitude refit at the estimated center and width.
    """
    if data.ndim != 1 or coordinate.ndim != 1:
        raise ValueError("Gaussian line refinement requires 1D coordinates and data")
    if type(max_iter) is not int or max_iter < 1 or not math.isfinite(tol) or tol <= 0:
        raise ValueError("max_iter and tol must be positive")
    if huber_delta is not None and (not math.isfinite(huber_delta) or huber_delta <= 0):
        raise ValueError("huber_delta must be finite and positive")
    if not all(math.isfinite(x) for x in (*center_bounds, *sigma_bounds)):
        raise ValueError("Gaussian line bounds must be finite")
    if not (center_bounds[0] < initial_center < center_bounds[1]) or not (
        0 < sigma_bounds[0] < initial_sigma < sigma_bounds[1]
    ):
        raise ValueError(
            "Gaussian initial parameters must be inside ordered center and positive width bounds"
        )
    resolve_device(
        None,
        data,
        coordinate,
        variance,
        weights,
        mask,
        component_offsets,
        component_strengths,
    )
    dtype = _working_dtype(
        data,
        coordinate,
        variance,
        weights,
        component_offsets if isinstance(component_offsets, Tensor) else None,
        component_strengths if isinstance(component_strengths, Tensor) else None,
    )
    data, coordinate = data.to(dtype), coordinate.to(dtype)
    components = None
    if component_offsets is not None or component_strengths is not None:
        if component_offsets is None or component_strengths is None:
            raise ValueError(
                "component_offsets and component_strengths must be supplied together"
            )
        offsets = torch.as_tensor(component_offsets, device=data.device, dtype=dtype)
        relative = torch.as_tensor(component_strengths, device=data.device, dtype=dtype)
        if offsets.ndim != 1 or offsets.shape != relative.shape or offsets.numel() == 0:
            raise ValueError(
                "component offsets and strengths must be matching nonempty vectors"
            )
        limits = data.new_tensor(center_bounds)
        if not bool(torch.isfinite(offsets[:, None] + limits).all()):
            raise ValueError(
                "component centers must be finite throughout the fitting interval"
            )
        if not bool(
            (torch.isfinite(relative) & (relative >= 0)).all() & (relative > 0).any()
        ):
            raise ValueError(
                "component strengths must be finite, nonnegative and have a positive sum"
            )
        scaled = relative / relative.amax()
        components = (offsets, scaled / scaled.sum())
    fixed_components = (
        None if components is None else (components[0].detach(), components[1].detach())
    )
    noise, weight, valid = _noise(data, variance, weights, mask)
    if int(valid.sum()) < 3:
        raise ValueError(
            "Gaussian line refinement requires at least three usable samples"
        )
    try:
        losses = import_module("torchregress.losses")
    except ModuleNotFoundError as error:
        if error.name != "torchregress":
            raise
        raise ImportError(
            "Gaussian line refinement requires torchregress>=0.3.0. Install torchsky[spectral_fit]."
        ) from error

    def folded(
        grid: Tensor, center: Tensor, sigma: Tensor, group: tuple[Tensor, Tensor] | None
    ) -> Tensor:
        if group is None:
            profile = gaussian_line_profile(grid, center, sigma, bin_edges=bin_edges)
        else:
            offsets, strengths = group
            profile = gaussian_line_profile(
                grid, center + offsets, sigma, bin_edges=bin_edges
            )
            profile = strengths @ profile
        model = profile if response is None else response(profile)
        if (
            model.shape != data.shape
            or model.device != data.device
            or model.is_complex()
        ):
            raise ValueError(
                "Gaussian line response must return real values on the observed grid and device"
            )
        return model.to(dtype)

    def physical(unit: Tensor) -> tuple[Tensor, Tensor]:
        value = low + span * unit[:2]
        return value[0], value[1].exp()

    low = data.new_tensor([center_bounds[0], math.log(sigma_bounds[0])])
    high = data.new_tensor([center_bounds[1], math.log(sigma_bounds[1])])
    span = high - low
    initial = data.new_tensor([initial_center, math.log(initial_sigma)])
    fraction = (initial - low) / span
    if not bool((torch.isfinite(span) & (fraction > 0) & (fraction < 1)).all()):
        raise ValueError(
            "Gaussian line bounds and initialization need higher coordinate precision"
        )

    observed = data[valid].detach()
    observed_sigma = noise[valid].detach().sqrt()
    objective_weight = weight[valid].detach()
    objective_weight = objective_weight / objective_weight.amax()
    precision = objective_weight * (observed_sigma.amin() / observed_sigma).square()
    data_scale = observed.abs().amax()
    if not bool(data_scale > 0):
        raise ValueError("Gaussian line refinement needs nonzero observed signal")
    normalized = observed / data_scale
    gaussian = huber_delta is None
    if gaussian:
        loss_fn = losses.WeightedMSELoss(reduction="mean")
        target, loss_weights = normalized, precision
    else:
        loss_fn = losses.WeightedHuberLoss(reduction="mean", delta=huber_delta)
        target, loss_weights = observed / observed_sigma, objective_weight

    def projection(profile: Tensor) -> tuple[Tensor, Tensor]:
        scale = profile.abs().amax()
        unit = profile / torch.where(scale > 0, scale, 1.0)
        information = (precision * unit.square()).sum()
        gain = (precision * unit * normalized).sum() / torch.where(
            information > 0, information, 1.0
        )
        return unit * gain, gain

    initial_profile = folded(
        coordinate.detach(), initial[0], initial[1].exp(), fixed_components
    )[valid].detach()
    initial_peak = initial_profile.abs().amax()
    if not bool(torch.isfinite(initial_profile).all() & (initial_peak > 0)):
        raise ValueError(
            "the initial Gaussian line has no finite response on usable samples"
        )

    def objective(unit: Tensor) -> Tensor:
        center, sigma = physical(unit)
        profile = folded(coordinate.detach(), center, sigma, fixed_components)[valid]
        if not profile.requires_grad:
            raise ValueError(
                "Gaussian line response must be differentiable with respect to the profile"
            )
        if gaussian:
            prediction, _ = projection(profile)
        else:
            prediction = (
                (profile / initial_peak) * unit[2] * (data_scale / observed_sigma)
            )
        penalty = loss_fn(prediction, target, weights=loss_weights)
        return 0.5 * penalty if gaussian else penalty

    starting = fraction.logit()
    if not gaussian:
        _, initial_gain = projection(initial_profile)
        starting = torch.cat((starting, initial_gain.reshape(1)))
    with torch.enable_grad():
        parameters = starting.detach().requires_grad_(True)
        optimizer = torch.optim.LBFGS(
            [parameters],
            max_iter=max_iter,
            tolerance_grad=tol**2,
            tolerance_change=tol**2,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            unit = torch.cat((parameters[:2].sigmoid(), parameters[2:]))
            loss = objective(unit)
            (parameters.grad,) = torch.autograd.grad(loss, parameters)
            return loss

        optimizer.step(closure)
        unit = (
            torch.cat((parameters[:2].sigmoid(), parameters[2:]))
            .detach()
            .requires_grad_(True)
        )
        (gradient,) = torch.autograd.grad(objective(unit), unit)
        next_fraction = (unit[:2] - gradient[:2]).clamp(0.0, 1.0)
        stationarity = torch.cat((unit[:2] - next_fraction, gradient[2:])).abs().amax()
        converged = bool(torch.isfinite(stationarity) & (stationarity <= tol))

    center, sigma = physical(unit.detach())
    profile = folded(coordinate, center, sigma, components)
    selected = profile[valid]
    if not bool(torch.isfinite(selected).all() & (selected.abs().amax() > 0)):
        raise RuntimeError(
            "the refined Gaussian line has no finite response on usable samples"
        )
    amplitude_variance = None
    if gaussian:
        linear = _fit(profile[:, None], data, noise, weight, valid, None)
        amplitude = linear.coefficients[0]
        assert linear.covariance is not None
        amplitude_variance = linear.covariance[0, 0]
        final_loss = losses.WeightedMSELoss(reduction="sum")
    else:
        amplitude = unit[2].detach() * (data_scale / initial_peak)
        final_loss = losses.WeightedHuberLoss(reduction="sum", delta=huber_delta)
    model = amplitude * profile
    residuals = torch.where(valid, data - model, torch.nan)
    scaled = (model[valid] - data[valid]) / noise[valid].sqrt()
    value = final_loss(scaled, torch.zeros_like(scaled), weights=weight[valid])
    if gaussian:
        value = 0.5 * value
    if not bool(torch.isfinite(value)):
        raise RuntimeError("Gaussian line refinement produced a nonfinite objective")
    return SpectralGaussianFit(
        center,
        sigma,
        amplitude,
        amplitude_variance,
        model,
        residuals,
        valid,
        value,
        converged and bool(amplitude != 0),
    )
