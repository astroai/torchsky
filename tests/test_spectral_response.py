"""Small independent numerical references for tensor spectral responses."""

from __future__ import annotations

import pytest
import torch

from torchsky.spectral_response import (
    SpectralCovariance,
    plan_spectral_interpolation,
    plan_spectral_lsf,
    plan_spectral_rebin,
)


def test_unnormalized_resolution_can_have_missing_channels() -> None:
    weights = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [1.0, 3.0, 0.0]])
    values = torch.tensor([2.0, 3.0, 5.0])
    plan = plan_spectral_lsf(weights, n_bins=3, varying=True, normalize=False)
    projected = plan.project(values, ivar=torch.ones_like(values))
    torch.testing.assert_close(projected.values, torch.tensor([4.0, 0.0, 18.0]))
    torch.testing.assert_close(projected.coverage, torch.tensor([1.0, 0.0, 1.0]))
    assert projected.mask.tolist() == [True, False, True]
    assert projected.ivar is not None
    torch.testing.assert_close(projected.ivar, torch.tensor([0.25, 0.0, 0.1]))
    with pytest.raises(ValueError, match="nonzero row sums"):
        plan_spectral_lsf(weights, n_bins=3, varying=True)


def _reference(
    input_edges, query, output_edges, *, input_integral=False, output_integral=False
):
    left = torch.maximum(input_edges[:-1], query[:-1, None])
    right = torch.minimum(input_edges[1:], query[1:, None])
    overlap = (right - left).clamp_min(0)
    if input_integral:
        overlap = overlap / input_edges.diff()
    if not output_integral:
        overlap = overlap / output_edges.diff().abs()[:, None]
    return overlap


@pytest.mark.parametrize("input_kind", ["density", "integral"])
@pytest.mark.parametrize("output_kind", ["density", "integral"])
def test_rebin_reversals_and_finite_coordinate_transform(input_kind, output_kind):
    source = torch.tensor([1.0, 2.0, 3.0, 5.0], dtype=torch.float64)
    query = torch.tensor([1.0, 1.75, 2.5, 4.0, 5.0], dtype=source.dtype)
    frequency = 299_792_458.0 / query
    flux = torch.tensor([1.0, -10.0, 3.0], dtype=source.dtype)
    expected = (
        _reference(
            source,
            query,
            frequency,
            input_integral=input_kind == "integral",
            output_integral=output_kind == "integral",
        )
        @ flux
    )
    plan = plan_spectral_rebin(
        torch.stack((source, source.flip(-1))),
        torch.stack((frequency, frequency.flip(-1))),
        output_edges_in_input=torch.stack((query, query.flip(-1))),
        input_kind=input_kind,
        output_kind=output_kind,
    )
    projection = plan.project(torch.stack((flux, flux.flip(-1))))
    torch.testing.assert_close(
        projection.values, torch.stack((expected, expected.flip(-1)))
    )
    assert projection.mask.all()
    bin_input = flux if input_kind == "integral" else flux * source.diff()
    bin_output = (
        expected if output_kind == "integral" else expected * frequency.diff().abs()
    )
    torch.testing.assert_close(bin_input.sum(), bin_output.sum())


def test_covariance_retains_shared_contributions_and_mixed_flags():
    src = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    dst = torch.tensor([0.0, 0.5, 1.5, 2.0], dtype=torch.float64)
    plan = plan_spectral_rebin(src, dst)
    values = torch.tensor([2.0, 6.0], dtype=src.dtype)
    ivar = torch.tensor([1.0, 0.25], dtype=src.dtype)
    output = plan.project(values, ivar=ivar, dq=torch.tensor([1, 8], dtype=torch.uint8))
    assert output.dq is not None
    assert output.dq.tolist() == [1, 9, 8]
    assert output.covariance is not None
    dense = _reference(src, dst, dst)
    cov = dense @ torch.diag(ivar.reciprocal()) @ dense.T
    torch.testing.assert_close(output.covariance.diagonal(), cov.diagonal())
    delta = dst.diff()
    torch.testing.assert_close(output.covariance.apply_covariance(delta), cov @ delta)
    assert delta @ cov @ delta == 5
    assert delta.square() @ cov.diagonal() == 2.5


def test_rebin_partial_and_empty_support():
    plan = plan_spectral_rebin(
        torch.tensor([0.0, 1.0, 2.0]), torch.tensor([-3.0, -1.0, 0.5, 2.0])
    )
    values = torch.tensor([3.0, torch.nan])
    ivar = torch.tensor([2.0, 1.0])
    strict = plan.project(values, ivar=ivar)
    partial = plan.project(values, ivar=ivar, coverage="partial")
    torch.testing.assert_close(strict.values, torch.tensor([0.0, 1.0, 1.0]))
    torch.testing.assert_close(strict.coverage, torch.tensor([0.0, 1 / 3, 1 / 3]))
    assert strict.mask.tolist() == [False, False, False]
    assert partial.mask.tolist() == [False, True, True]
    assert partial.ivar is not None
    torch.testing.assert_close(partial.ivar, torch.tensor([0.0, 18.0, 18.0]))
    empty = plan_spectral_rebin(torch.tensor([0.0, 1.0]), torch.tensor([10.0, 11.0]))
    assert empty.apply(torch.ones(1)).item() == 0
    assert empty.project(torch.ones(1)).coverage.item() == 0
    with pytest.raises(ValueError, match="max_entries"):
        plan_spectral_rebin(torch.arange(4.0), torch.arange(4.0), max_entries=2)


def test_interpolation_and_edge_support():
    source = torch.tensor([2.0, 1.0, 0.0])
    target = torch.tensor([0.5, -1.0, 1.0, 4.0])
    values = torch.tensor([4.0, 2.0, -2.0])
    edge = plan_spectral_interpolation(source, target, extrapolation="edge").project(
        values
    )
    default = plan_spectral_interpolation(source, target).project(
        values, mask=torch.tensor([True, True, False])
    )
    torch.testing.assert_close(edge.values, torch.tensor([0.0, -2.0, 2.0, 4.0]))
    assert edge.mask.tolist() == [True, False, True, False]
    assert default.mask.tolist() == [False, False, True, False]
    assert default.coverage.tolist() == [0.5, 0.0, 1.0, 0.0]
    one = plan_spectral_interpolation(torch.tensor([5.0]), torch.tensor([5.0, 6.0]))
    torch.testing.assert_close(one.apply(torch.tensor([2.0])), torch.tensor([2.0, 0.0]))


def test_varying_lsf_exact_adjoint_and_covariance():
    weights = torch.tensor(
        [[0.1, 0.3, 0.6], [0.2, 0.3, 0.5], [0.3, 0.3, 0.4]], dtype=torch.float64
    )
    dense = torch.tensor(
        [[0.3, 0.6, 0.0], [0.2, 0.3, 0.5], [0.0, 0.3, 0.3]], dtype=weights.dtype
    )
    plan = plan_spectral_lsf(weights, n_bins=3, varying=True)
    real = torch.tensor([2.0, 3.0, -5.0], dtype=weights.dtype)
    values = torch.complex(real, real.flip(-1))
    output = plan.project(values, coverage="partial")
    torch.testing.assert_close(output.values, dense.to(values.dtype) @ values)
    torch.testing.assert_close(
        output.coverage, torch.tensor([0.9, 1.0, 0.6], dtype=real.dtype)
    )
    torch.testing.assert_close(
        torch.vdot(plan.apply(values), values), torch.vdot(values, plan.adjoint(values))
    )

    class Covariance:
        def apply_covariance(self, values):
            return torch.ones_like(values) * values.sum()

    covariance = SpectralCovariance(plan, Covariance())
    torch.testing.assert_close(
        covariance.apply_covariance(real),
        dense @ torch.ones((3, 3), dtype=weights.dtype) @ dense.T @ real,
    )


@pytest.mark.parametrize("name", ["cpu", "cuda", "mps"])
def test_spectral_response_device_gradient(name):
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    src = torch.tensor([0.0, 0.3, 2.0, 5.0], dtype=torch.float32, device=name)
    dst = torch.tensor([0.1, 1.5, 4.0], dtype=src.dtype, device=name)
    values = torch.tensor(
        [[1.0, 3.0, -2.0], [7.0, 8.0, 2.0]], device=name, requires_grad=True
    )
    plan = plan_spectral_rebin(src, dst)
    projection = plan.project(
        values,
        ivar=torch.ones_like(values),
        dq=torch.full_like(values, 16, dtype=torch.int16),
    )
    expected = _reference(src.cpu(), dst.cpu(), dst.cpu())
    torch.testing.assert_close(
        projection.values.cpu(), values.detach().cpu() @ expected.T
    )
    assert projection.mask.all()
    assert projection.dq is not None and (projection.dq == 16).all()
    projection.values.square().sum().backward()
    assert values.grad is not None
    torch.testing.assert_close(values.grad, plan.adjoint(2 * projection.values))
