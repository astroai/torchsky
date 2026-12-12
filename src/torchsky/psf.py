"""Point-spread-function entry points built on the native ePSF code.

Two levels, both on detector pixels with explicit units in every name:

* :func:`fit_star` is the simple path: one isolated star, a pixel-integrated
  Gaussian, a constant background and fixed, known per-pixel variances.
* :mod:`torchsky.map.operators.epsf` and
  :mod:`torchsky.map.operators.continuous_response` hold the full observation
  model (native stamps, any pixel-integrated response, detector position,
  sub-pixel phase, wavelength and throughput). Nothing here replaces them.

Conventions: pixel coordinates are zero-based detector pixel centres ``(x, y)``;
``mask=True`` keeps a pixel (as in :class:`NativePixelStamp`); fluxes are in
the image's data units summed over the infinite plane (the response has unit
integral), backgrounds in data units per pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from .map.operators.epsf import (
    GaussianPixelResponse,
    NativePixelStamp,
    NativeStarFit,
    PixelIntegratedResponse,
    native_pixel_stamp,
    profile_native_star,
)


@dataclass(frozen=True)
class StarFit:
    """Result of :func:`fit_star`.

    ``flux_err``, ``x_err_pix``, ``y_err_pix`` and ``sigma_err_pix`` are
    marginal 1-sigma uncertainties from the inverse Hessian of chi-square over
    every fitted parameter (flux, background, centroid and, if fitted, width),
    assuming the supplied variances are correct and the Gaussian response is the
    true PSF. ``cov`` is that covariance in the order of ``param_names``.
    ``reduced_chi2`` far from one means the model or the variances are wrong,
    and the uncertainties should not be trusted.
    """

    flux: Tensor
    flux_err: Tensor
    x_pix: Tensor
    y_pix: Tensor
    x_err_pix: Tensor
    y_err_pix: Tensor
    sigma_pix: Tensor
    sigma_err_pix: Tensor
    background: Tensor
    chi2: Tensor
    dof: int
    reduced_chi2: Tensor
    cov: Tensor
    param_names: tuple[str, ...]
    converged: bool
    model: Tensor
    stamp: NativePixelStamp


def _stamp_slices(
    x_pix: float, y_pix: float, half_width_pix: int, shape: torch.Size
) -> tuple[slice, slice]:
    cx, cy = int(math.floor(x_pix + 0.5)), int(math.floor(y_pix + 0.5))
    height, width = int(shape[0]), int(shape[1])
    x0, x1 = max(cx - half_width_pix, 0), min(cx + half_width_pix + 1, width)
    y0, y1 = max(cy - half_width_pix, 0), min(cy + half_width_pix + 1, height)
    if x1 - x0 < 3 or y1 - y0 < 3:
        raise ValueError("star stamp falls outside the image")
    return slice(x0, x1), slice(y0, y1)


def fit_star(
    image: Tensor,
    variance: Tensor,
    x_pix: float,
    y_pix: float,
    *,
    sigma_pix: float,
    fit_sigma: bool = False,
    half_width_pix: int = 7,
    mask: Tensor | None = None,
    max_iter: int = 100,
) -> StarFit:
    """Fit one isolated star with a pixel-integrated Gaussian.

    Cuts a native ``(2 * half_width_pix + 1)``-pixel stamp around the initial
    position ``(x_pix, y_pix)``, then maximises the Gaussian likelihood over the
    centroid (and the width with ``fit_sigma=True``) while flux and constant
    background are profiled exactly by :func:`profile_native_star`. Stamps are
    clipped at the image edge, never padded.

    This is the simple path. It does not find sources, deblend neighbours, or
    model colour, detector position or charge effects: crowded fields and the
    full observation model need the lower-level operators.

    Args:
        image: 2D float32/float64 exposure in data units.
        variance: per-pixel variance of ``image`` (same shape, data units**2).
        x_pix, y_pix: initial centroid, zero-based detector pixel centres.
        sigma_pix: Gaussian width in pixels (initial value with ``fit_sigma``).
        fit_sigma: also fit the width.
        half_width_pix: stamp half-width in pixels.
        mask: optional bool image, ``True`` keeps a pixel.
        max_iter: L-BFGS iterations for the nonlinear parameters.

    Returns:
        :class:`StarFit` with marginal uncertainties.
    """
    if image.ndim != 2:
        raise ValueError("image must be a 2D exposure")
    if not (math.isfinite(sigma_pix) and sigma_pix > 0):
        raise ValueError("sigma_pix must be finite and positive")
    x_slice, y_slice = _stamp_slices(
        float(x_pix), float(y_pix), half_width_pix, image.shape
    )
    stamp = native_pixel_stamp(
        image, variance, x_slice=x_slice, y_slice=y_slice, mask=mask
    )
    dtype, device = image.dtype, image.device
    centroid = torch.tensor(
        [float(x_pix), float(y_pix)], dtype=dtype, device=device, requires_grad=True
    )
    log_sigma = torch.tensor(
        math.log(sigma_pix), dtype=dtype, device=device, requires_grad=fit_sigma
    )
    params = [centroid, log_sigma] if fit_sigma else [centroid]
    optimizer = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=1e-10,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        response = GaussianPixelResponse(log_sigma.exp())
        loss = profile_native_star(stamp, response, centroid).chi2
        loss.backward()
        return loss

    optimizer.step(closure)
    state = optimizer.state[optimizer._params[0]]
    converged = int(state.get("n_iter", 0)) < max_iter

    with torch.no_grad():
        best = profile_native_star(
            stamp, GaussianPixelResponse(log_sigma.exp()), centroid
        )
    names = ["flux", "background", "x_pix", "y_pix"] + (
        ["log_sigma_pix"] if fit_sigma else []
    )
    theta0 = torch.cat(
        [
            best.flux.reshape(1),
            best.background_coefficients.reshape(1),
            centroid.detach(),
        ]
        + ([log_sigma.detach().reshape(1)] if fit_sigma else [])
    )
    valid = stamp.valid_mask
    data = torch.where(valid, stamp.data, torch.zeros_like(stamp.data))
    inverse_variance = torch.where(
        valid, stamp.variance.reciprocal(), torch.zeros_like(stamp.variance)
    )

    def chi2_of(theta: Tensor) -> Tensor:
        sigma = theta[4].exp() if fit_sigma else log_sigma.detach().exp()
        model = (
            theta[0] * GaussianPixelResponse(sigma)(stamp.pixel_xy - theta[2:4])
            + theta[1]
        )
        return ((data - model).square() * inverse_variance).sum()

    hessian = cast(Tensor, torch.autograd.functional.hessian(chi2_of, theta0))
    cov = torch.linalg.inv(0.5 * hessian)
    err = cov.diagonal().clamp_min(0).sqrt()
    sigma_value = log_sigma.detach().exp()
    sigma_err = (
        err[4] * sigma_value
        if fit_sigma
        else torch.zeros((), dtype=dtype, device=device)
    )
    return StarFit(
        flux=best.flux.detach(),
        flux_err=err[0],
        x_pix=centroid.detach()[0],
        y_pix=centroid.detach()[1],
        x_err_pix=err[2],
        y_err_pix=err[3],
        sigma_pix=sigma_value,
        sigma_err_pix=sigma_err,
        background=best.background_coefficients.detach()[0],
        chi2=best.chi2.detach(),
        dof=best.degrees_of_freedom - (3 if fit_sigma else 2),
        reduced_chi2=best.chi2.detach()
        / max(best.degrees_of_freedom - (3 if fit_sigma else 2), 1),
        cov=cov,
        param_names=tuple(names),
        converged=converged,
        model=best.prediction.detach(),
        stamp=stamp,
    )


__all__ = [
    "GaussianPixelResponse",
    "NativePixelStamp",
    "NativeStarFit",
    "PixelIntegratedResponse",
    "StarFit",
    "fit_star",
    "native_pixel_stamp",
    "profile_native_star",
]
