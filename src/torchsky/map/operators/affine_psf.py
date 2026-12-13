"""Native-pixel integrals for continuously deformed Gaussian PSF templates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import torch
from torch import Tensor

from .epsf import _floating_tensor, _same_tensor_type


@lru_cache(maxsize=8)
def _legendre_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    if type(order) is not int or order < 4:
        raise ValueError("quadrature_order must be an integer of at least four")
    return np.polynomial.legendre.leggauss(order)


def _normal_probability(lower: Tensor, upper: Tensor) -> Tensor:
    reflect = lower + upper > 0
    a = torch.where(reflect, -upper, lower)
    b = torch.where(reflect, -lower, upper)
    return 0.5 * (torch.erfc(-b / math.sqrt(2)) - torch.erfc(-a / math.sqrt(2)))


def _integrate_interval(
    lower: Tensor,
    upper: Tensor,
    y_lower: Tensor,
    y_upper: Tensor,
    slope: Tensor,
    conditional_sigma: Tensor,
    nodes: Tensor,
    weights: Tensor,
) -> Tensor:
    half = (upper - lower) / 2
    z = (upper + lower)[..., None] / 2 + half[..., None] * nodes
    shift = slope[..., None] * z
    conditional = _normal_probability(
        (y_lower[..., None] - shift) / conditional_sigma[..., None],
        (y_upper[..., None] - shift) / conditional_sigma[..., None],
    )
    density = torch.exp(-0.5 * z.square()) / math.sqrt(2 * math.pi)
    return half * ((density * conditional) * weights).sum(-1)


def elliptical_gaussian_pixel_integral(
    offset_xy: Tensor,
    covariance_xy: Tensor,
    *,
    quadrature_order: int = 16,
) -> Tensor:
    """Integrate a unit-flux elliptical Gaussian over native square pixels.

    Offsets are pixel centre minus profile centre in (x,y) pixel units.
    Covariances are positive definite in pixel units squared, with shape
    ``[..., 2, 2]``. Prefix dimensions broadcast. The conditional normal's
    probability along y is analytic. Gauss–Legendre quadrature along x
    approximates the remaining one-dimensional integral, omitting only
    marginal x outside ±12 standard deviations. Wide or sharply varying
    intervals are split at marginal and conditional transition points.
    Increase the order to check convergence at extreme aspect ratios.

    All tensors share float32 or float64 precision and device. Gradients
    propagate through the profile and pixel offsets. Cropping or masking
    preserves the lost energy.
    """
    _floating_tensor(offset_xy, "offset_xy")
    _same_tensor_type(covariance_xy, offset_xy, "covariance_xy")
    if offset_xy.shape[-1:] != (2,) or covariance_xy.shape[-2:] != (2, 2):
        raise ValueError("expected (x, y) offsets and 2 by 2 covariances")
    if not bool(torch.isfinite(offset_xy).all() & torch.isfinite(covariance_xy).all()):
        raise ValueError("offsets and covariances must be finite")
    xx, yy = covariance_xy.diagonal(dim1=-2, dim2=-1).unbind(-1)
    x_sigma, y_sigma = xx.sqrt(), yy.sqrt()
    xy, yx = covariance_xy[..., 0, 1], covariance_xy[..., 1, 0]
    symmetry_scale = 8 * torch.finfo(offset_xy.dtype).eps * x_sigma * y_sigma
    slope = (xy + yx) * 0.5 / x_sigma
    conditional_variance = yy - slope.square()
    if not bool(
        (
            (xx > 0) & (conditional_variance > 0) & ((xy - yx).abs() <= symmetry_scale)
        ).all()
    ):
        raise ValueError("each covariance must be symmetric positive definite")
    sigma = conditional_variance.sqrt()
    x, y = offset_xy.unbind(-1)
    lower = ((x - 0.5) / x_sigma).clamp(-12.0, 12.0)
    upper = ((x + 0.5) / x_sigma).clamp(-12.0, 12.0)
    y_lower, y_upper = y - 0.5, y + 0.5
    node_values, weight_values = _legendre_rule(quadrature_order)
    nodes, weights = (
        offset_xy.new_tensor(node_values),
        offset_xy.new_tensor(weight_values),
    )
    width = upper - lower
    if bool(((width <= 3) & (slope.abs() * width <= 3 * sigma)).all()):
        return _integrate_interval(
            lower, upper, y_lower, y_upper, slope, sigma, nodes, weights
        )

    lower, upper, y_lower, y_upper, slope, sigma = torch.broadcast_tensors(
        lower, upper, y_lower, y_upper, slope, sigma
    )
    # Fixed cuts bound the useful Gaussian support of the marginal. Extra
    # cuts track the moving edges of the conditional response near |rho|=1.
    cuts = offset_xy.new_tensor([-8, -4, 0, 4, 8]).expand((*lower.shape, 5))
    shifts = sigma[..., None] * offset_xy.new_tensor([-8, -4, 0, 4, 8])
    divisor = torch.where(slope != 0, slope, 1)[..., None]
    transitions = torch.cat(
        (
            (y_lower[..., None] + shifts) / divisor,
            (y_upper[..., None] + shifts) / divisor,
        ),
        dim=-1,
    )
    transitions = torch.where((slope != 0)[..., None], transitions, lower[..., None])
    interior = torch.cat((cuts, transitions), dim=-1).clamp(
        lower[..., None], upper[..., None]
    )
    edges = torch.cat(
        (lower[..., None], interior.sort(dim=-1).values, upper[..., None]), dim=-1
    )
    return _integrate_interval(
        edges[..., :-1],
        edges[..., 1:],
        y_lower[..., None],
        y_upper[..., None],
        slope[..., None],
        sigma[..., None],
        nodes,
        weights,
    ).sum(-1)


def affine_gaussian_mixture_pixel_integral(
    offset_xy: Tensor,
    transform_xy: Tensor,
    weights: Tensor,
    means_xy: Tensor,
    covariance_xy: Tensor,
    *,
    quadrature_order: int = 16,
    component_chunk_size: int = 8,
) -> Tensor:
    """Render a shared Gaussian mixture after a per-source affine deformation.

    ``means_xy[K,2]`` and ``covariance_xy[K,2,2]`` describe the template in
    its own coordinates. The square matrix ``transform_xy[...,2,2]`` maps
    those coordinates to native detector pixels. The shared translation
    is already removed in ``offset_xy``. Each component transforms as
    ``mean -> A @ mean`` and ``covariance -> A @ covariance @ A.T``.
    Each keeps its specified nonnegative mass ``weights[K]``, including
    for asymmetric templates or a lossy response. The result broadcasts
    over the offset and transform prefixes; the internal component axis
    is summed in bounded chunks. No stamp normalization is performed.
    """
    _floating_tensor(offset_xy, "offset_xy")
    for name, value in (
        ("transform_xy", transform_xy),
        ("weights", weights),
        ("means_xy", means_xy),
        ("covariance_xy", covariance_xy),
    ):
        _same_tensor_type(value, offset_xy, name)
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must be finite")
    if weights.ndim != 1 or weights.numel() == 0 or bool((weights < 0).any()):
        raise ValueError("weights must be a nonempty nonnegative component vector")
    count = weights.numel()
    if means_xy.shape != (count, 2) or covariance_xy.shape != (count, 2, 2):
        raise ValueError("expected one (x,y) mean and 2 by 2 covariance per component")
    if transform_xy.shape[-2:] != (2, 2) or offset_xy.shape[-1:] != (2,):
        raise ValueError("expected 2 by 2 transformations and (x,y) offsets")
    if type(component_chunk_size) is not int or component_chunk_size < 1:
        raise ValueError("component_chunk_size must be a positive integer")
    result = offset_xy.new_zeros(
        torch.broadcast_shapes(offset_xy.shape[:-1], transform_xy.shape[:-2])
    )
    affine = transform_xy[..., None, :, :]
    for start in range(0, count, component_chunk_size):
        selection = slice(start, start + component_chunk_size)
        centers = (affine @ means_xy[selection, :, None]).squeeze(-1)
        covariances = affine @ covariance_xy[selection] @ affine.mT
        response = elliptical_gaussian_pixel_integral(
            offset_xy[..., None, :] - centers,
            covariances,
            quadrature_order=quadrature_order,
        )
        result = result + (response * weights[selection]).sum(-1)
    return result


@dataclass
class AffineGaussianMixtureResponse:
    """Bind a shared template and source-to-warp map to native rendering.

    ``deformation`` maps source pixel centres ``[...,2]`` to matrices
    ``[...,2,2]``. Include field or exposure state in this mapping. The
    spectral call evaluates one calibration independently of wavelength.
    Use separately calibrated monochromatic responses for spectral
    interpolation. The parameters and mapping retain their gradients.
    """

    weights: Tensor
    means_xy: Tensor
    covariance_xy: Tensor
    deformation: Callable[[Tensor], Tensor]
    quadrature_order: int = 16
    component_chunk_size: int = 8

    def pixel_fractions(self, detector_xy: Tensor, source_xy: Tensor) -> Tensor:
        _same_tensor_type(source_xy, detector_xy, "source_xy")
        if source_xy.shape[-1:] != (2,) or detector_xy.shape[-1:] != (2,):
            raise ValueError("positions must have trailing shape (2,)")
        return affine_gaussian_mixture_pixel_integral(
            detector_xy - source_xy,
            self.deformation(source_xy),
            self.weights,
            self.means_xy,
            self.covariance_xy,
            quadrature_order=self.quadrature_order,
            component_chunk_size=self.component_chunk_size,
        )

    def __call__(
        self,
        detector_xy: Tensor,
        source_xy: Tensor,
        wavelength_angstrom: Tensor,
        *,
        detector_footprint: Tensor | None,
    ) -> Tensor:
        if detector_footprint is not None:
            raise ValueError("affine response requires native unit-square pixels")
        fractions = self.pixel_fractions(detector_xy, source_xy)
        return fractions.expand(
            torch.broadcast_shapes(fractions.shape, wavelength_angstrom.shape)
        )


__all__ = [
    "AffineGaussianMixtureResponse",
    "affine_gaussian_mixture_pixel_integral",
    "elliptical_gaussian_pixel_integral",
]
