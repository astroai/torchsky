"""Native pixel integrals, source motion, and photon weighting."""

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.special import ndtr

from torchsky.map.operators.epsf import (
    GaussianPixelResponse,
    IntegratedPixelResponse,
    SplinePixelResponse,
)


def _tent_integral(offset, centre, sampling):
    bounds = np.clip(
        centre + np.array([-1, 0, 1]) / sampling, offset - 0.5, offset + 0.5
    )
    x = np.r_[offset - 0.5, bounds, offset + 0.5]
    density = sampling * np.maximum(1 - sampling * np.abs(x - centre), 0)
    return np.sum((density[:-1] + density[1:]) * np.diff(x) / 2)


@pytest.mark.parametrize("sampling,shape", [(1, (4, 7)), (2, (5, 8)), (5, (3, 2))])
def test_exact_spline_pixel_integral_against_piecewise_linear_density(sampling, shape):
    mass = torch.arange(1, np.prod(shape) + 1, dtype=torch.float64).reshape(shape)
    mass = 0.81 * mass / mass.sum()
    query = torch.tensor(
        [[0.18, -0.37], [-0.63, 0.93], [1.52, -0.28], [1e15, 0]], dtype=mass.dtype
    )
    response = SplinePixelResponse(mass, sampling)
    reference = []
    for x, y in query.tolist():
        wx = [
            _tent_integral(x, (j - (shape[1] - 1) / 2) / sampling, sampling)
            for j in range(shape[1])
        ]
        wy = [
            _tent_integral(y, (i - (shape[0] - 1) / 2) / sampling, sampling)
            for i in range(shape[0])
        ]
        reference.append(np.array(wy) @ mass.numpy() @ np.array(wx))
    torch.testing.assert_close(
        response(query), mass.new_tensor(reference), atol=2e-15, rtol=2e-14
    )
    y, x = torch.meshgrid(
        torch.arange(-8, 9, dtype=mass.dtype),
        torch.arange(-8, 9, dtype=mass.dtype),
        indexing="ij",
    )
    stamp = response(torch.stack((x - 0.37, y + 0.29), dim=-1))
    torch.testing.assert_close(stamp.sum(), mass.sum())
    assert 0 < stamp[8:, 8:].sum() < mass.sum()
    assert response(query[:0]).shape == (0,)


def test_spline_gradients_and_asymmetric_orientation():
    logits = torch.linspace(-2, 1, 35, dtype=torch.float64).requires_grad_()
    offsets = torch.tensor(
        [[0.32, -0.41], [0.68, 0.77]], dtype=logits.dtype, requires_grad=True
    )

    def render(values, xy):
        return SplinePixelResponse(values.softmax(0).reshape(5, 7), 3)(xy)

    assert torch.autograd.gradcheck(render, (logits, offsets))
    mass = logits.new_zeros((1, 5))
    mass[0, -1] = 1
    torch.testing.assert_close(
        SplinePixelResponse(mass, 2)(mass.new_tensor([[1.0, 0.0], [-1.0, 0.0]])),
        mass.new_tensor([1.0, 0.0]),
    )


def test_uniform_shutter_trail_against_independent_line_integral():
    sigma = torch.tensor([0.61, 0.92], dtype=torch.float64)
    psf = GaussianPixelResponse(sigma)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    duration, length = 7.0, 3.2
    shifts = sigma.new_tensor(np.column_stack((length * nodes / 2, nodes * 0)))
    trail = IntegratedPixelResponse(
        (psf,) * len(nodes), shifts, sigma.new_tensor(weights * duration / 2)
    )
    offsets = sigma.new_tensor([[1.7, 0.45], [-0.27, -0.8], [0.31, 0.1], [3.2, 1.2]])
    ref = []
    for x, y in offsets.tolist():
        gy = ndtr((y + 0.5) / 0.92) - ndtr((y - 0.5) / 0.92)

        def column(t):
            return ndtr((x - t + 0.5) / 0.61) - ndtr((x - t - 0.5) / 0.61)

        ref.append(duration * gy * quad(column, -length / 2, length / 2)[0] / length)
    torch.testing.assert_close(
        trail(offsets), sigma.new_tensor(ref), atol=2e-14, rtol=1e-12
    )
    assert torch.equal(
        IntegratedPixelResponse((psf,), shifts[:1], sigma.new_zeros(1))(offsets),
        torch.zeros(4, dtype=sigma.dtype),
    )


def test_nodes_use_source_weights_and_signed_shifts():
    sigma = torch.tensor(0.6, dtype=torch.float64)
    core, halo = GaussianPixelResponse(sigma), GaussianPixelResponse(sigma * 2)
    shifts = sigma.new_tensor([[0.0, 0.0], [1.2, 0.0]]).requires_grad_()
    offsets = sigma.new_tensor([[0.0, 0.0], [1.2, 0.0]])
    weights = sigma.new_tensor([0.22, 0.78]).requires_grad_()

    def render(w, s):
        return IntegratedPixelResponse((core, halo), s, w)(offsets)

    assert torch.autograd.gradcheck(render, (weights, shifts))
    torch.testing.assert_close(
        render(weights, shifts),
        weights[0] * core(offsets) + weights[1] * halo(offsets - shifts[1]),
    )
    torch.testing.assert_close(
        IntegratedPixelResponse((core,), shifts[:1], sigma.new_ones(1))(offsets),
        core(offsets),
    )


def test_moving_source_updates_field_condition_and_broadcasts_native_pixels():
    dtype = torch.float64
    stationary = GaussianPixelResponse(torch.tensor([0.81, 0.65], dtype=dtype))

    class VignettedResponse:
        def pixel_fractions(self, detector_xy, source_xy):
            throughput = torch.sigmoid(source_xy[..., 0])
            return throughput * stationary(detector_xy - source_xy)

    detector = torch.tensor([[0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=dtype)
    source = torch.tensor([[0.2, 1.1], [-0.5, 0.8]], dtype=dtype).requires_grad_()
    shifts = torch.tensor([[0.4, -0.1], [-0.2, 0.5]], dtype=dtype).requires_grad_()
    weights = torch.tensor([0.6, 0.8], dtype=dtype).requires_grad_()

    def render(weights, shifts, source):
        response = IntegratedPixelResponse(
            (stationary, VignettedResponse()), shifts, weights
        )
        return response.pixel_fractions(detector[:, None], source)

    pixels = detector.numpy()[:, None, None, :]
    centers = source.detach().numpy()[None, :, None, :] + shifts.detach().numpy()
    offsets = pixels - centers
    sigma = stationary.sigma_xy.numpy()
    fractions = (ndtr((offsets + 0.5) / sigma) - ndtr((offsets - 0.5) / sigma)).prod(-1)
    fractions[..., 1] /= 1 + np.exp(-centers[..., 1, 0])
    np.testing.assert_allclose(
        render(weights, shifts, source).detach().numpy(),
        fractions @ weights.detach().numpy(),
        rtol=2e-14,
    )
    assert torch.autograd.gradcheck(render, (weights, shifts, source))
    assert render(weights, shifts, source[:0]).shape == (3, 0)
    offset_response = IntegratedPixelResponse((stationary, stationary), shifts, weights)
    torch.testing.assert_close(
        offset_response.pixel_fractions(detector[:, None], source),
        offset_response(detector[:, None] - source),
    )
    with pytest.raises(ValueError, match="require pixel_fractions"):
        IntegratedPixelResponse((VignettedResponse(),), shifts[:1], weights[:1])(
            detector
        )


def test_negative_mass_weights_and_invalid_sampling_fail():
    mass = torch.ones((2, 2))
    with pytest.raises(ValueError, match="nonnegative"):
        SplinePixelResponse(-mass, 2)
    with pytest.raises(ValueError, match="positive integer"):
        SplinePixelResponse(mass, 0)
    with pytest.raises(ValueError, match="positive finite total"):
        SplinePixelResponse(mass * 0.0, 1, center_on_mass=True)
    with pytest.raises(ValueError, match="nonnegative"):
        IntegratedPixelResponse(
            (GaussianPixelResponse(mass[0, 0]),), mass[:1], -mass[0, :1]
        )
