"""Continuous detector PSF deformation and native pixel integration."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
import torch

from torchsky.catalogs import CrowdedFieldExposure, profile_crowded_field
from torchsky.map.operators.affine_psf import (
    AffineGaussianMixtureResponse,
    affine_gaussian_mixture_pixel_integral,
    elliptical_gaussian_pixel_integral,
)
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp


def _adaptive_integral(offset, covariance):
    sigma = np.sqrt(covariance[0, 0])
    slope = covariance[0, 1] / sigma
    conditional = np.sqrt(covariance[1, 1] - slope**2)
    a, b = np.clip((offset[0] + np.array([-0.5, 0.5])) / sigma, -14, 14)
    lower, upper = offset[1] + np.array([-0.5, 0.5])

    def integrand(x):
        lo, hi = (np.array([lower, upper]) - x * slope) / conditional
        fraction = ndtr(-lo) - ndtr(-hi) if lo > 0 else ndtr(hi) - ndtr(lo)
        return np.exp(-x * x / 2) / np.sqrt(2 * np.pi) * fraction

    points = [0, lower / slope, upper / slope]
    return quad(integrand, a, b, points=points, epsabs=1e-14, epsrel=1e-12)[0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_elliptical_gaussian_agrees_with_axis_aligned_exact_pixels(dtype):
    offsets = torch.tensor([[-1.0, 0.9], [0.17, 0.31], [2.0, -2.2]], dtype=dtype)
    sigma = offsets.new_tensor([0.64, 0.93])
    predicted = elliptical_gaussian_pixel_integral(offsets, sigma.square().diag())
    torch.testing.assert_close(predicted, GaussianPixelResponse(sigma)(offsets))


def test_correlated_tilted_and_narrow_psfs_match_adaptive_quadrature():
    offsets = torch.tensor(
        [[0.32, 0.67], [0.67, -0.85], [0.16, -0.49]], dtype=torch.float64
    )
    sigma = torch.tensor(
        [[0.51, 1.76], [0.34, 0.3], [0.021, 0.57]], dtype=torch.float64
    )
    rho = sigma.new_tensor([-0.68, 0.99999, 0.94])
    corr = torch.diag_embed(torch.ones_like(sigma))
    corr[:, 0, 1] = corr[:, 1, 0] = rho
    covariance = sigma[..., :, None] * sigma[..., None, :] * corr
    predicted = elliptical_gaussian_pixel_integral(offsets[:, None], covariance[None])
    expected = [
        [_adaptive_integral(x.numpy(), c.numpy()) for c in covariance] for x in offsets
    ]
    torch.testing.assert_close(
        predicted, offsets.new_tensor(expected), atol=2e-12, rtol=2e-10
    )


def test_affine_mixture_normalization_cropping_and_chunk_invariance():
    dt = torch.float64
    weights = torch.tensor([0.73, 0.14, 0.07], dtype=dt)
    means = weights.new_tensor([[0.1, -0.3], [-1.3, 0.26], [3.5, 0.62]])
    cov = (
        torch.eye(2, dtype=dt).repeat(3, 1, 1)
        * weights.new_tensor([0.6, 1.1, 0.28])[:, None, None]
    )
    transforms = weights.new_tensor(
        [[[0.9, -0.28], [0.4, 0.7]], [[1.4, 0.17], [0.05, 0.91]]]
    )
    x = torch.arange(-20, 21, dtype=dt)
    offsets = torch.cartesian_prod(x, x)[:, None] - weights.new_tensor([0.19, -0.41])

    def render(pixels, chunk):
        return affine_gaussian_mixture_pixel_integral(
            pixels, transforms[None], weights, means, cov, component_chunk_size=chunk
        )

    all_pixels = render(offsets, 3)
    torch.testing.assert_close(render(offsets, 1), all_pixels)
    torch.testing.assert_close(
        all_pixels.sum(0), weights.sum().expand(2), atol=1e-12, rtol=0
    )
    cropped = render(offsets[(offsets[:, 0, 0] < 0.5)], 3)
    assert bool((cropped.sum(0) < all_pixels.sum(0)).all())


def test_warp_and_centroid_parameters_have_native_pixel_gradients():
    offset = torch.tensor([0.11, -0.28], dtype=torch.float64, requires_grad=True)
    transform = offset.new_tensor([[0.67, 0.29], [0.06, 0.82]]).requires_grad_()
    weights = offset.new_tensor([0.54, 0.46])
    means = offset.new_tensor([[-0.30, 0.2], [0.25, -0.4]])
    cov = torch.eye(2, dtype=offset.dtype).repeat(2, 1, 1)

    def render(delta, warp):
        return affine_gaussian_mixture_pixel_integral(delta, warp, weights, means, cov)

    assert torch.autograd.gradcheck(render, (offset, transform))
    singular = transform.detach().clone()
    singular[1] = singular[0]
    with pytest.raises(ValueError, match="symmetric positive definite"):
        render(offset, singular)


def test_profiled_crowded_fluxes_use_source_dependent_affine_response():
    dtype = torch.float64
    positions = torch.tensor([[3.10, 3.04], [4.38, 3.25]], dtype=dtype)
    fluxes = positions.new_tensor([20, 8])
    axis = torch.arange(8, dtype=dtype)
    pixels = torch.cartesian_prod(axis, axis).reshape(8, 8, 2).transpose(0, 1)

    def deformation(sources):
        x, y = sources.unbind(-1)
        off = 0.13 + 0.01 * y
        return torch.stack((0.6 + 0.05 * x, off, off, 1.04 - 0.02 * y), -1).unflatten(
            -1, (2, 2)
        )

    affine = deformation(positions).numpy()
    covariances = affine @ affine.transpose(0, 2, 1)
    columns = np.stack(
        [
            [
                _adaptive_integral(delta, covariance)
                for delta in (pixels.numpy() - p).reshape(-1, 2)
            ]
            for p, covariance in zip(positions.numpy(), covariances, strict=True)
        ],
        axis=-1,
    )
    data = positions.new_tensor(columns @ fluxes.numpy()).reshape(8, 8) + 5
    response = AffineGaussianMixtureResponse(
        positions.new_ones(1),
        positions.new_zeros((1, 2)),
        torch.eye(2, dtype=dtype)[None],
        deformation,
    )
    stamp = NativePixelStamp(data, torch.ones_like(data), pixels)
    fit = profile_crowded_field([CrowdedFieldExposure(stamp, response)], positions)
    torch.testing.assert_close(fit.flux, fluxes, rtol=0, atol=1e-11)
    torch.testing.assert_close(
        fit.background, positions.new_tensor([5]), rtol=0, atol=1e-12
    )
