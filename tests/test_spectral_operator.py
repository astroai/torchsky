"""Independent numerical references for the native spectral operator."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.spectral_operator import (
    apply_response,
    band_width_bound,
    bspline_basis,
    evaluate_spline,
    kernel_quadrature,
    native_model,
    native_operator,
    pixel_response,
    sigma_u_from_wdisp,
)

F64 = torch.float64
DEGREE = 3
U0, U1 = math.log(4000.0), math.log(4100.0)
#: SDSS-like pixels: 1e-4 in log10 λ.
DU = 1.0e-4 * math.log(10.0)


def _knots(n_breakpoints: int = 40) -> torch.Tensor:
    inner = torch.linspace(U0, U1, n_breakpoints, dtype=F64)
    return torch.cat([inner[:1].repeat(DEGREE), inner, inner[-1:].repeat(DEGREE)])


def _coefficients(knots: torch.Tensor, seed: int = 0) -> torch.Tensor:
    n = knots.numel() - DEGREE - 1
    g = torch.Generator().manual_seed(seed)
    return 1.0 + 0.3 * torch.randn(n, generator=g, dtype=F64)


def _pixels(zeta: float, n_pixels: int = 48):
    """Observed pixels whose truncated support stays inside the knot domain."""
    start = U0 + zeta + 20 * DU
    edges = start + DU * torch.arange(n_pixels + 1, dtype=F64)
    sigma = DU * (0.8 + 0.6 * torch.linspace(0.0, 1.0, n_pixels, dtype=F64))
    return edges, sigma


def _simpson(f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    h = x[..., 1:2] - x[..., :1]
    return (
        h[..., 0]
        / 3.0
        * (
            f[..., 0]
            + f[..., -1]
            + 4.0 * f[..., 1:-1:2].sum(-1)
            + 2.0 * f[..., 2:-1:2].sum(-1)
        )
    )


def _dense_model(coefficients, knots, edges, sigma, zeta, n_sigma=6.0):
    """``∫ K_p(u) S(u − ζ) du`` by Simpson's rule on the truncated support."""
    a, b = edges[:-1], edges[1:]
    lo, hi = a - n_sigma * sigma, b + n_sigma * sigma
    t = torch.linspace(0.0, 1.0, 40001, dtype=F64)
    u = lo[:, None] + (hi - lo)[:, None] * t
    phi = torch.special.ndtr
    kernel = (
        phi((b[:, None] - u) / sigma[:, None]) - phi((a[:, None] - u) / sigma[:, None])
    ) / (b - a)[:, None]
    spline = evaluate_spline(coefficients, (u - zeta).reshape(-1), knots).reshape(
        u.shape
    )
    return _simpson(kernel * spline, u) / _simpson(kernel, u)


def test_bspline_basis_is_a_nonnegative_partition_of_unity() -> None:
    knots = _knots()
    u = U0 + (U1 - U0) * torch.rand(
        500, generator=torch.Generator().manual_seed(1), dtype=F64
    )
    index, value = bspline_basis(u, knots)
    assert index.shape == value.shape == (500, DEGREE + 1)
    assert bool((value >= 0).all())
    torch.testing.assert_close(value.sum(-1), torch.ones(500, dtype=F64))
    _, slope = bspline_basis(u, knots, derivative=1)
    torch.testing.assert_close(
        slope.sum(-1), torch.zeros(500, dtype=F64), atol=1e-6, rtol=0
    )


def test_spline_derivative_matches_a_central_difference() -> None:
    knots = _knots()
    c = _coefficients(knots)
    u = torch.linspace(U0 + 1e-3, U1 - 1e-3, 200, dtype=F64)
    h = 1e-7
    numeric = (evaluate_spline(c, u + h, knots) - evaluate_spline(c, u - h, knots)) / (
        2 * h
    )
    exact = evaluate_spline(c, u, knots, derivative=1)
    torch.testing.assert_close(
        exact, numeric, rtol=1e-6, atol=1e-6 * float(exact.abs().max())
    )


def test_bspline_basis_fails_closed_outside_its_domain() -> None:
    knots = _knots()
    outside = torch.tensor([U0 - 1e-3, U1 + 1e-3], dtype=F64)
    with pytest.raises(ValueError, match="outside the spline domain"):
        bspline_basis(outside, knots)
    _, value = bspline_basis(outside, knots, outside="zero")
    assert bool((value == 0).all())
    with pytest.raises(ValueError, match="NaN"):
        bspline_basis(torch.tensor([math.nan], dtype=F64), knots, outside="zero")


def test_sigma_u_from_wdisp_is_the_sdss_conversion() -> None:
    wdisp = torch.tensor([0.9, 1.1, 1.6], dtype=F64)
    torch.testing.assert_close(
        sigma_u_from_wdisp(wdisp), wdisp * 1.0e-4 * math.log(10.0)
    )


@pytest.mark.parametrize("n_breakpoints", [12, 40, 160])
def test_native_model_matches_dense_quadrature(n_breakpoints: int) -> None:
    # Knot spacing from many pixels down to a fraction of the LSF width covers
    # both the closed-form and the short-span Gauss–Legendre branches.
    knots = _knots(n_breakpoints)
    c = _coefficients(knots, seed=n_breakpoints)
    zeta = 3.0e-4
    edges, sigma = _pixels(zeta)
    response = pixel_response(edges, sigma)
    model = native_model(c, knots, response, zeta)
    reference = _dense_model(c, knots, edges, sigma, zeta)
    torch.testing.assert_close(model, reference, rtol=0, atol=1e-10)
    op = native_operator(knots, response, zeta)
    torch.testing.assert_close(op.apply(c), model, rtol=0, atol=1e-12)
    band = native_operator(knots, response, zeta, layout="band")
    torch.testing.assert_close(band.apply(c), model, rtol=0, atol=1e-12)
    assert band.band_width <= int(band_width_bound(knots, response).max())


def test_zeta_derivative_matches_a_central_difference_and_autograd() -> None:
    knots = _knots()
    c = _coefficients(knots)
    zeta = 2.0e-4
    edges, sigma = _pixels(zeta)
    response = pixel_response(edges, sigma)
    op = native_operator(knots, response, zeta, return_derivative=True)
    h = 1e-7
    numeric = (
        native_model(c, knots, response, zeta + h)
        - native_model(c, knots, response, zeta - h)
    ) / (2 * h)
    exact = op.apply_zeta_derivative(c)
    scale = float(exact.abs().max())
    torch.testing.assert_close(exact, numeric, rtol=0, atol=1e-6 * scale)
    z = torch.tensor(zeta, dtype=F64, requires_grad=True)
    total = native_model(c, knots, response, z).sum()
    (grad,) = torch.autograd.grad(total, z)
    torch.testing.assert_close(grad, exact.sum(), rtol=1e-9, atol=0)


def test_adjoint_is_the_transpose_in_both_layouts() -> None:
    knots = _knots()
    zeta = 1.0e-4
    edges, sigma = _pixels(zeta)
    response = pixel_response(edges, sigma)
    g = torch.Generator().manual_seed(3)
    c = torch.randn(4, knots.numel() - DEGREE - 1, generator=g, dtype=F64)
    y = torch.randn(4, edges.numel() - 1, generator=g, dtype=F64)
    for layout in ("coo", "band"):
        op = native_operator(knots, response, zeta, layout=layout)
        lhs = (op.apply(c) * y).sum(-1)
        rhs = (c * op.adjoint(y)).sum(-1)
        torch.testing.assert_close(lhs, rhs, rtol=1e-12, atol=1e-12)


def test_masked_pixels_are_not_modelled() -> None:
    knots = _knots()
    c = _coefficients(knots)
    zeta = 1.0e-4
    edges, sigma = _pixels(zeta)
    mask = torch.ones(edges.numel() - 1, dtype=torch.bool)
    mask[5:9] = False
    full = native_model(c, knots, pixel_response(edges, sigma), zeta)
    masked = native_model(c, knots, pixel_response(edges, sigma, mask=mask), zeta)
    assert bool((masked[~mask] == 0).all())
    torch.testing.assert_close(masked[mask], full[mask], rtol=0, atol=1e-13)


def test_kernel_quadrature_reproduces_the_kernel_moments() -> None:
    edges, sigma = _pixels(0.0)
    response = pixel_response(edges, sigma)
    quad = kernel_quadrature(response, nodes_per_panel=6)
    a, b = edges[:-1], edges[1:]
    centre = 0.5 * (a + b)
    ones = torch.ones_like(quad.node_u)
    torch.testing.assert_close(apply_response(ones, quad), torch.ones_like(a))
    torch.testing.assert_close(
        apply_response(quad.node_u, quad),
        centre,
        rtol=0,
        atol=1e-12 * float(centre.max()),
    )
    # Boxcar ⊛ Gaussian: variance Δ²/12 + σ² (truncation at 6σ is negligible).
    second = apply_response((quad.node_u - centre[:, None]).square(), quad)
    torch.testing.assert_close(
        second, (b - a).square() / 12 + sigma.square(), rtol=1e-6, atol=0
    )
