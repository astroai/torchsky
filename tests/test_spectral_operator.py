"""Native spectral operator: knots, B-spline basis, LSF ⊗ pixel quadrature."""

from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest
import torch
from scipy.integrate import dblquad, quad
from scipy.interpolate import BSpline, make_lsq_spline
from scipy.special import erf

import torchsky
from torchsky.redshift import C_KM_S
from torchsky.spectral_operator import (
    PixelResponse,
    apply_response,
    bspline_basis,
    evaluate_spline,
    knot_aligned_response,
    knot_breakpoints,
    knot_vector,
    native_model,
    pixel_response,
    sigma_u_from_wdisp,
)

F64 = torch.float64
# SDSS coadd pixel: 1e-4 in log10(lambda).
DU_PIX = 1.0e-4 * math.log(10.0)


def _phi(x: np.ndarray | float) -> np.ndarray | float:
    return 0.5 * (1.0 + erf(np.asarray(x) / math.sqrt(2.0)))


def _kernel(u: float, a: float, b: float, sigma: float) -> float:
    """``K_p(u)`` evaluated with SciPy's erf."""
    return float((_phi((b - u) / sigma) - _phi((a - u) / sigma)) / (b - a))


def _dense_basis(knots: torch.Tensor, u: torch.Tensor, derivative: int) -> np.ndarray:
    idx, val = bspline_basis(u, knots, derivative=derivative)
    n_basis = knots.numel() - 4
    dense = np.zeros((u.numel(), n_basis))
    np.put_along_axis(dense, idx.reshape(-1, 4).numpy(), val.reshape(-1, 4).numpy(), 1)
    return dense


def _scipy_basis(knots: torch.Tensor, u: torch.Tensor, derivative: int) -> np.ndarray:
    kn = knots.numpy()
    spline = BSpline(kn, np.eye(kn.size - 4), 3)
    if derivative:
        spline = spline.derivative(derivative)
    return spline(u.numpy())


def _pixel_grid(n_pix: int, u0: float = 8.6) -> torch.Tensor:
    return u0 + torch.arange(n_pix + 1, dtype=F64) * DU_PIX


# ----------------------------------------------------------------------- knots


def test_namespace_is_public() -> None:
    assert torchsky.spectral_operator.knot_vector is knot_vector


def test_knot_vector_single_window_is_uniform_and_clamped() -> None:
    lo, hi, spacing = 4000.0, 4100.0, 20.0
    knots = knot_vector(
        [(lo, hi, spacing)], u_min=math.log(lo), u_max=math.log(hi), degree=3
    )
    assert knots.dtype == F64
    assert torch.all(knots[:4] == math.log(lo))
    assert torch.all(knots[-4:] == math.log(hi))
    steps = torch.diff(knot_breakpoints(knots))
    n = steps.numel()
    target = spacing / C_KM_S
    assert n == math.ceil((math.log(hi) - math.log(lo)) / target)
    torch.testing.assert_close(steps, torch.full_like(steps, float(steps.mean())))
    assert float(steps.max()) <= target
    assert float(steps.min()) >= target * (1.0 - 1.0 / n)


@pytest.mark.parametrize("max_ratio", [2.0, 1.5])
def test_knot_vector_grading_ratio_and_window_targets(max_ratio: float) -> None:
    windows = [
        (3600.0, 10400.0, 20.0),
        (8450.0, 8720.0, 7.0),
        (15100.0, 17000.0, 3.7),
    ]
    u_min, u_max = math.log(3600.0), math.log(17000.0)
    knots = knot_vector(windows, u_min=u_min, u_max=u_max, max_ratio=max_ratio)
    breaks = knot_breakpoints(knots)
    steps = torch.diff(breaks)
    assert breaks[0].item() == u_min and breaks[-1].item() == u_max
    assert bool((steps > 0).all())
    ratios = torch.maximum(steps[1:] / steps[:-1], steps[:-1] / steps[1:])
    assert float(ratios.max()) <= max_ratio
    left, right = breaks[:-1], breaks[1:]
    n = steps.numel()
    for lam_lo, lam_hi, spacing in windows:
        target = spacing / C_KM_S
        a, b = math.log(lam_lo), math.log(lam_hi)
        inside = (left >= a) & (right <= b)
        assert float(steps[inside].max()) <= target
        # An interval straddling a window edge exceeds it by at most 1/(1 - L).
        touching = (right > a) & (left < b)
        slope = (max_ratio - 1.0) / (max_ratio + 1.0)
        assert float(steps[touching].max()) <= target / (1.0 - slope)
    # Far from finer windows, the spacing is the target up to the global α.
    for lam_lo, lam_hi, spacing in [(4000.0, 7000.0, 20.0), (15500.0, 16500.0, 3.7)]:
        target = spacing / C_KM_S
        inner = (left > math.log(lam_lo)) & (right < math.log(lam_hi))
        assert float(steps[inner].min()) >= target * (1.0 - 1.0 / n)
    # Between windows the spacing grows to the coarsest window spacing.
    gap = (left > math.log(10400.0)) & (right < math.log(15100.0))
    assert float(steps[gap].max()) == pytest.approx(20.0 / C_KM_S, rel=1e-3)


def test_knot_vector_overlap_finest_wins() -> None:
    knots = knot_vector(
        [(5000.0, 6000.0, 20.0), (5500.0, 5600.0, 5.0)],
        u_min=math.log(5000.0),
        u_max=math.log(6000.0),
    )
    breaks = knot_breakpoints(knots)
    left, right, steps = breaks[:-1], breaks[1:], torch.diff(breaks)
    inside = (left >= math.log(5500.0)) & (right <= math.log(5600.0))
    assert float(steps[inside].max()) <= 5.0 / C_KM_S
    assert float(steps[inside].min()) >= 0.99 * 5.0 / C_KM_S


def test_knot_vector_without_windows_needs_explicit_spacing() -> None:
    with pytest.raises(ValueError, match="max_spacing_kms"):
        knot_vector([], u_min=8.0, u_max=8.1)
    knots = knot_vector([], u_min=8.0, u_max=8.1, max_spacing_kms=30.0)
    steps = torch.diff(knot_breakpoints(knots))
    assert float(steps.max()) <= 30.0 / C_KM_S
    torch.testing.assert_close(steps, torch.full_like(steps, float(steps.mean())))


@pytest.mark.parametrize(
    ("windows", "kwargs"),
    [
        ([(5000.0, 4000.0, 20.0)], {}),
        ([(0.0, 4000.0, 20.0)], {}),
        ([(4000.0, 5000.0, 0.0)], {}),
        ([(4000.0, 5000.0, -1.0)], {}),
        ([(4000.0, 5000.0, float("nan"))], {}),
        ([(3000.0, 5000.0, 20.0)], {}),
        ([(4000.0, 7000.0, 20.0)], {}),
        ([(4000.0, 5000.0)], {}),
        ([(4000.0, 5000.0, 20.0)], {"max_ratio": 1.0}),
        ([(4000.0, 5000.0, 20.0)], {"degree": 0}),
        ([(4000.0, 5000.0, 20.0)], {"max_spacing_kms": -5.0}),
    ],
)
def test_knot_vector_rejects_invalid_input(windows: list, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        knot_vector(windows, u_min=math.log(3500.0), u_max=math.log(6000.0), **kwargs)
    with pytest.raises(ValueError):
        knot_vector(
            [(4000.0, 5000.0, 20.0)], u_min=math.log(6000.0), u_max=math.log(3500.0)
        )


# ----------------------------------------------------------------------- basis


def _test_knots() -> torch.Tensor:
    """Non-uniform clamped knots with a double interior knot."""
    breaks = [0.0, 0.1, 0.25, 0.25, 0.3, 0.55, 0.6, 0.9, 1.0]
    return torch.tensor([0.0] * 3 + breaks + [1.0] * 3, dtype=F64)


@pytest.mark.parametrize("derivative", [0, 1, 2, 3])
def test_bspline_basis_matches_scipy(derivative: int) -> None:
    # SciPy refuses third derivatives across a double knot.
    simple = () if derivative == 3 else (_test_knots(),)
    for knots in (
        *simple,
        knot_vector(
            [(5000.0, 5200.0, 20.0), (5080.0, 5100.0, 5.0)],
            u_min=math.log(5000.0),
            u_max=math.log(5200.0),
        ),
    ):
        lo, hi = float(knots[3]), float(knots[-4])
        u = torch.cat(
            [
                torch.linspace(lo, hi, 2001, dtype=F64),
                knot_breakpoints(knots),
            ]
        )
        dense = _dense_basis(knots, u, derivative)
        ref = _scipy_basis(knots, u, derivative)
        scale = max(1.0, float(np.abs(ref).max()))
        # Third derivatives jump at knots; compare away from them.
        rows = slice(None) if derivative < 3 else slice(1, 2000)
        np.testing.assert_allclose(dense[rows], ref[rows], rtol=0, atol=1e-11 * scale)


def test_bspline_basis_partition_of_unity_and_batching() -> None:
    knots = _test_knots()
    u = torch.rand(2, 3, 50, dtype=F64)
    idx, val = bspline_basis(u, knots)
    assert idx.shape == (2, 3, 50, 4) and val.shape == (2, 3, 50, 4)
    assert idx.dtype == torch.int64 and val.dtype == F64
    torch.testing.assert_close(val.sum(-1), torch.ones(2, 3, 50, dtype=F64))
    _, d1 = bspline_basis(u, knots, derivative=1)
    torch.testing.assert_close(d1.sum(-1), torch.zeros(2, 3, 50, dtype=F64))
    assert int(idx.min()) >= 0 and int(idx.max()) <= knots.numel() - 5


def test_bspline_basis_domain_policy() -> None:
    knots = _test_knots()
    idx, val = bspline_basis(torch.tensor([0.0, 1.0], dtype=F64), knots)
    torch.testing.assert_close(val.sum(-1), torch.ones(2, dtype=F64))
    assert int(idx[1, -1]) == knots.numel() - 5
    for bad in (-1e-12, 1.0 + 1e-12, float("nan")):
        with pytest.raises(ValueError, match="outside the spline domain"):
            bspline_basis(torch.tensor([0.5, bad], dtype=F64), knots)
    u = torch.tensor([0.5, -0.1, 1.2, float("nan")], dtype=F64)
    idx, val = bspline_basis(u, knots, outside="zero")
    assert torch.all(val[1:] == 0) and torch.isfinite(val).all()
    assert int(idx.min()) >= 0
    torch.testing.assert_close(val[0].sum(), torch.tensor(1.0, dtype=F64))


def test_bspline_basis_rejects_bad_arguments() -> None:
    knots = _test_knots()
    u = torch.tensor([0.5], dtype=F64)
    with pytest.raises(TypeError, match="u must be float64"):
        bspline_basis(u.float(), knots)
    with pytest.raises(TypeError, match="knots must be float64"):
        bspline_basis(u, knots.float())
    with pytest.raises(ValueError, match="derivative"):
        bspline_basis(u, knots, derivative=4)
    with pytest.raises(ValueError, match="outside"):
        bspline_basis(u, knots, outside="clip")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-decreasing"):
        bspline_basis(u, knots.flip(0))


@pytest.mark.parametrize(
    "knots",
    [
        # End knot of multiplicity 5 > degree + 1: the last span is empty.
        [0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0, 1.0],
        # Interior multiplicity 5.
        [0.0] * 4 + [0.5] * 5 + [1.0] * 4,
        # Clamped ends but an empty first span.
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
    ],
)
def test_bspline_basis_rejects_excess_knot_multiplicity(knots: list[float]) -> None:
    with pytest.raises(ValueError, match="multiplicity|nonempty"):
        bspline_basis(
            torch.tensor([0.5, 1.0], dtype=F64), torch.tensor(knots, dtype=F64)
        )


# ------------------------------------------------------------------ evaluation


@pytest.mark.parametrize("derivative", [0, 1, 2])
def test_evaluate_spline_matches_scipy_batched(derivative: int) -> None:
    knots = _test_knots()
    gen = torch.Generator().manual_seed(0)
    coeffs = torch.randn(3, knots.numel() - 4, generator=gen, dtype=F64)
    u = torch.rand(3, 40, generator=gen, dtype=F64)
    out = evaluate_spline(coeffs, u, knots, derivative=derivative)
    shared = evaluate_spline(coeffs, u[0], knots, derivative=derivative)
    assert out.shape == (3, 40) and shared.shape == (3, 40)
    for row in range(3):
        spline = BSpline(knots.numpy(), coeffs[row].numpy(), 3)
        if derivative:
            spline = spline.derivative(derivative)
        np.testing.assert_allclose(out[row].numpy(), spline(u[row].numpy()), atol=1e-11)
        np.testing.assert_allclose(
            shared[row].numpy(), spline(u[0].numpy()), atol=1e-11
        )


def test_evaluate_spline_gradients() -> None:
    knots = _test_knots()
    gen = torch.Generator().manual_seed(1)
    coeffs = torch.randn(knots.numel() - 4, generator=gen, dtype=F64)
    # Points strictly inside knot spans: the basis is polynomial there.
    u = torch.tensor([0.05, 0.17, 0.27, 0.42, 0.58, 0.75, 0.95], dtype=F64)

    def fn(c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return evaluate_spline(c, x, knots)

    assert torch.autograd.gradcheck(
        fn, (coeffs.clone().requires_grad_(), u.clone().requires_grad_())
    )
    assert torch.autograd.gradgradcheck(
        fn, (coeffs.clone().requires_grad_(), u.clone().requires_grad_())
    )
    x = u.clone().requires_grad_()
    (grad_u,) = torch.autograd.grad(evaluate_spline(coeffs, x, knots).sum(), x)
    torch.testing.assert_close(grad_u, evaluate_spline(coeffs, u, knots, derivative=1))
    ref = BSpline(knots.numpy(), coeffs.numpy(), 3).derivative(1)(u.numpy())
    np.testing.assert_allclose(grad_u.numpy(), ref, atol=1e-11)


def test_evaluate_spline_dtype_and_shape_contract() -> None:
    knots = _test_knots()
    coeffs = torch.ones(knots.numel() - 4, dtype=torch.float32)
    out = evaluate_spline(coeffs, torch.tensor([0.3, 0.7], dtype=F64), knots)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.ones(2))
    with pytest.raises(ValueError, match="knot vector needs"):
        evaluate_spline(torch.ones(3, dtype=F64), torch.tensor([0.3], dtype=F64), knots)


# -------------------------------------------------------------- pixel response


def test_pixel_response_constant_input_is_exact_mixed_widths() -> None:
    edges = torch.stack([_pixel_grid(30), _pixel_grid(30, u0=8.7)])
    sigma = torch.rand(2, 30, dtype=F64) * 2.0 * DU_PIX
    sigma[:, ::7] = 0.0
    resp = pixel_response(edges, sigma)
    assert isinstance(resp, PixelResponse)
    assert resp.node_u.dtype == F64 and resp.weight.dtype == F64
    torch.testing.assert_close(
        apply_response(torch.full_like(resp.node_u, 3.25), resp),
        torch.full((2, 30), 3.25, dtype=F64),
        rtol=1e-15,
        atol=0,
    )
    assert bool((resp.weight >= 0).all())


def test_pixel_response_panel_layout_is_bounded_in_sigma() -> None:
    edges = _pixel_grid(5)
    sigma = torch.tensor([0.0, 0.5, 1.0, 2.0, 0.0], dtype=F64) * DU_PIX
    resp = pixel_response(edges, sigma, nodes_per_panel=4)
    # 9 splits per edge over [−4σ, 4σ] → 17 panels of 4 nodes for every σ.
    assert resp.node_u.shape == (5, 17 * 4)
    assert torch.all(resp.weight[~resp.valid] == 0)
    for p in range(5):
        a, b, s = float(edges[p]), float(edges[p + 1]), float(sigma[p])
        nodes = resp.node_u[p, resp.valid[p]]
        assert float(nodes.min()) > a - 4.0 * s - 1e-15
        assert float(nodes.max()) < b + 4.0 * s + 1e-15
        if s == 0.0:
            # The boxcar: only the [a, b] panel has nonzero width.
            assert int(resp.valid[p].sum()) == 4
        else:
            gaps = torch.diff(torch.sort(nodes).values)
            assert float(gaps.max()) <= s
    # All-boxcar calls need no edge-transition panels.
    assert pixel_response(edges, 0.0).node_u.shape == (5, 4)


@pytest.mark.parametrize("tiny", [1e-3, 1e-4, 1e-8, 1e-300])
def test_pixel_response_tiny_sigma_is_bounded_and_continuous(tiny: float) -> None:
    edges = _pixel_grid(4)
    sigma = torch.tensor([tiny, 1.0, 0.0, tiny], dtype=F64) * DU_PIX
    resp = pixel_response(edges, sigma)
    assert resp.node_u.shape[-1] == 17 * 4
    boxcar = pixel_response(edges, 0.0)
    c = float(edges[0])

    def poly(x: torch.Tensor) -> torch.Tensor:
        t = (x - c) / DU_PIX
        return 1.0 + t - 0.3 * t**3

    tiny_out = apply_response(poly(resp.node_u), resp)
    box_out = apply_response(poly(boxcar.node_u), boxcar)
    # σ → 0 tends to the boxcar; the O(σ²) term is below 1e-6 here.
    torch.testing.assert_close(
        tiny_out[[0, 2, 3]], box_out[[0, 2, 3]], rtol=1e-6, atol=0
    )


def test_pixel_response_mask_supports_ragged_batches() -> None:
    long, short = _pixel_grid(30), _pixel_grid(20, u0=8.7)
    edges = torch.stack([long, torch.cat([short, torch.full((10,), float("nan"))])])
    sigma = torch.full((2, 30), DU_PIX, dtype=F64)
    sigma[1, 20:] = float("nan")
    mask = torch.ones(2, 30, dtype=torch.bool)
    mask[1, 20:] = False
    resp = pixel_response(edges, sigma, mask=mask)
    assert torch.isfinite(resp.node_u).all() and torch.isfinite(resp.weight).all()
    assert torch.all(resp.weight[1, 20:] == 0) and not bool(resp.valid[1, 20:].any())
    # Padded nodes stay on the spectrum's own pixels: no out-of-domain points.
    assert float(resp.node_u[1].max()) < float(short[-1]) + 5.0 * DU_PIX
    knots = knot_vector(
        [(5300.0, 6600.0, 20.0)], u_min=math.log(5300.0), u_max=math.log(6600.0)
    )
    coeffs = 1.0 + torch.rand(knots.numel() - 4, dtype=F64)
    out = native_model(coeffs, knots, resp, 0.0)
    assert out.shape == (2, 30) and torch.all(out[1, 20:] == 0)
    torch.testing.assert_close(
        out[1, :20], native_model(coeffs, knots, pixel_response(short, DU_PIX), 0.0)
    )
    torch.testing.assert_close(
        out[0], native_model(coeffs, knots, pixel_response(long, DU_PIX), 0.0)
    )
    with pytest.raises(ValueError, match="unmasked pixel"):
        pixel_response(edges, sigma, mask=torch.zeros(2, 30, dtype=torch.bool))
    with pytest.raises(ValueError, match="finite edges"):
        pixel_response(edges, DU_PIX)
    with pytest.raises(TypeError, match="mask must be bool"):
        pixel_response(long, DU_PIX, mask=torch.ones(30))
    with pytest.raises(ValueError, match="does not broadcast"):
        pixel_response(long, DU_PIX, mask=torch.ones(29, dtype=torch.bool))


@pytest.mark.parametrize("sigma_pix", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("width_pix", [0.4, 1.5, 4.0])
def test_pixel_response_gaussian_line_matches_analytic(
    sigma_pix: float, width_pix: float
) -> None:
    n_pix = 60
    edges = _pixel_grid(n_pix)
    sigma, width = sigma_pix * DU_PIX, width_pix * DU_PIX
    mu = float(edges[0]) + 30.37 * DU_PIX
    resp = pixel_response(edges, sigma, nodes_per_panel=4)
    line = torch.exp(-0.5 * ((resp.node_u - mu) / width) ** 2)
    m = apply_response(line, resp).numpy()
    a, b = edges[:-1].numpy(), edges[1:].numpy()
    total = math.hypot(width, sigma)
    ref = (
        width
        * math.sqrt(2.0 * math.pi)
        / (b - a)
        * (_phi((b - mu) / total) - _phi((a - mu) / total))
    )
    assert np.abs(m - ref).max() / ref.max() < 1e-4
    # Absorption line on a unit continuum: per-pixel relative error.
    absorbed = apply_response(1.0 - 0.6 * line, resp).numpy()
    np.testing.assert_allclose(absorbed, 1.0 - 0.6 * ref, rtol=1e-4, atol=0)


def test_pixel_response_matches_dense_double_integral() -> None:
    edges = _pixel_grid(8)
    sigma = torch.tensor([0.7, 1.0, 1.3, 0.9, 1.1, 2.0, 0.6, 1.0], dtype=F64) * DU_PIX
    u0 = float(edges[0])
    centre, width = u0 + 4.2 * DU_PIX, 1.1 * DU_PIX

    def f(v: float | np.ndarray) -> float | np.ndarray:
        x = (np.asarray(v) - u0) / DU_PIX
        return (
            1.0
            + 0.3 * np.sin(2.0 * np.pi * x / 5.0)
            - 0.5 * np.exp(-0.5 * ((np.asarray(v) - centre) / width) ** 2)
        )

    resp = pixel_response(edges, sigma)
    m = apply_response(torch.as_tensor(f(resp.node_u.numpy())), resp).numpy()
    for p in (1, 3, 4, 5):
        a, b, s = float(edges[p]), float(edges[p + 1]), float(sigma[p])
        reach = 12.0 * s

        def integrand(v: float, x: float, s: float = s) -> float:
            g = math.exp(-0.5 * ((x - v) / s) ** 2) / (s * math.sqrt(2.0 * math.pi))
            return float(g * f(v))

        value, _ = dblquad(
            integrand,
            a,
            b,
            lambda x, r=reach: x - r,
            lambda x, r=reach: x + r,
            epsabs=1e-13,
            epsrel=1e-11,
        )
        ref = value / (b - a)
        assert abs(m[p] - ref) / abs(ref) < 1e-4
        # The single-integral kernel form agrees with the double integral.
        single, _ = quad(
            lambda v, a=a, b=b, s=s: _kernel(v, a, b, s) * float(f(v)),
            a - reach,
            b + reach,
            limit=400,
            epsabs=1e-13,
        )
        assert abs(single - ref) / abs(ref) < 1e-8


def test_pixel_response_zero_sigma_is_exact_boxcar() -> None:
    edges = _pixel_grid(6)
    resp = pixel_response(edges, 0.0, nodes_per_panel=4)
    assert resp.node_u.shape == (6, 4)
    a, b = edges[:-1, None], edges[1:, None]
    assert bool(((resp.node_u > a) & (resp.node_u < b)).all())
    # Gauss–Legendre with 4 nodes integrates degree-7 polynomials exactly.
    c = float(edges[0])

    def poly(x: torch.Tensor) -> torch.Tensor:
        t = (x - c) / DU_PIX
        return 1.0 + t - 0.3 * t**3 + 0.01 * t**7

    def antiderivative(x: torch.Tensor) -> torch.Tensor:
        t = (x - c) / DU_PIX
        return DU_PIX * (t + t**2 / 2 - 0.3 * t**4 / 4 + 0.01 * t**8 / 8)

    ref = (antiderivative(edges[1:]) - antiderivative(edges[:-1])) / torch.diff(edges)
    out = apply_response(poly(resp.node_u), resp)
    torch.testing.assert_close(out, ref, rtol=1e-10, atol=0)
    # max_panel_width splits [a, b] every 0.3 Δ: four Gauss–Legendre panels.
    panels = pixel_response(edges, 0.0, nodes_per_panel=4, max_panel_width=0.3 * DU_PIX)
    assert panels.node_u.shape == (6, 16)
    assert bool(((panels.node_u > a) & (panels.node_u < b)).all())
    torch.testing.assert_close(
        apply_response(poly(panels.node_u), panels), ref, rtol=1e-10, atol=0
    )


@pytest.mark.parametrize("sigma_pix", [0.0, 1.0])
def test_pixel_response_phase_centroid_and_translation(sigma_pix: float) -> None:
    n_pix = 80
    edges = _pixel_grid(n_pix)
    centres = 0.5 * (edges[:-1] + edges[1:])
    sigma = sigma_pix * DU_PIX
    width = 2.0 * DU_PIX
    resp = pixel_response(edges, sigma, nodes_per_panel=8)
    biases = []
    for phase in np.linspace(0.0, 1.0, 11):
        mu = float(edges[40]) + phase * DU_PIX
        line = torch.exp(-0.5 * ((resp.node_u - mu) / width) ** 2)
        m = apply_response(line, resp)
        centroid = float((m * centres).sum() / m.sum())
        biases.append((centroid - mu) / DU_PIX)
    assert max(abs(b) for b in biases) < 1e-3
    # Shifting the input and the pixels together leaves the response unchanged.
    shift = 0.37 * DU_PIX
    mu = float(edges[40])
    moved = pixel_response(edges + shift, sigma, nodes_per_panel=8)
    base = apply_response(torch.exp(-0.5 * ((resp.node_u - mu) / width) ** 2), resp)
    out = apply_response(
        torch.exp(-0.5 * ((moved.node_u - mu - shift) / width) ** 2), moved
    )
    torch.testing.assert_close(out, base, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    ("edges", "sigma", "kwargs", "error"),
    [
        (torch.tensor([1.0, 1.0, 2.0], dtype=F64), 0.1, {}, ValueError),
        (torch.tensor([1.0, 0.5, 2.0], dtype=F64), 0.1, {}, ValueError),
        (torch.tensor([1.0, 2.0, float("nan")], dtype=F64), 0.1, {}, ValueError),
        (torch.tensor([1.0, 2.0, 3.0], dtype=F64), -0.1, {}, ValueError),
        (torch.tensor([1.0, 2.0, 3.0], dtype=F64), float("nan"), {}, ValueError),
        (
            torch.tensor([1.0, 2.0, 3.0], dtype=F64),
            torch.ones(3, dtype=F64),
            {},
            ValueError,
        ),
        (torch.tensor([1.0, 2.0, 3.0]), 0.1, {}, TypeError),
        (
            torch.tensor([1.0, 2.0, 3.0], dtype=F64),
            torch.tensor(0.1, dtype=torch.float32),
            {},
            TypeError,
        ),
        (
            torch.tensor([1.0, 2.0, 3.0], dtype=F64),
            0.1,
            {"nodes_per_panel": 0},
            ValueError,
        ),
        (torch.tensor([1.0, 2.0, 3.0], dtype=F64), 0.1, {"n_sigma": 0.0}, ValueError),
        (
            torch.tensor([1.0, 2.0, 3.0], dtype=F64),
            0.1,
            {"max_panel_width": 0.0},
            ValueError,
        ),
    ],
)
def test_pixel_response_rejects_invalid_input(
    edges: torch.Tensor, sigma: object, kwargs: dict, error: type[Exception]
) -> None:
    with pytest.raises(error):
        pixel_response(edges, sigma, **kwargs)  # type: ignore[arg-type]


def test_sigma_u_from_wdisp() -> None:
    wdisp = torch.tensor([0.0, 0.8, 1.2], dtype=F64)
    torch.testing.assert_close(sigma_u_from_wdisp(wdisp), wdisp * 1e-4 * math.log(10.0))
    torch.testing.assert_close(
        sigma_u_from_wdisp(1.0, dloglam=2e-4),
        torch.tensor(2e-4 * math.log(10.0), dtype=F64),
    )
    with pytest.raises(ValueError, match="wdisp"):
        sigma_u_from_wdisp(torch.tensor([1.0, -0.1], dtype=F64))
    with pytest.raises(ValueError, match="dloglam"):
        sigma_u_from_wdisp(1.0, dloglam=0.0)


# ---------------------------------------------------------------- native model


def _line_spline(knots: torch.Tensor, mu: float, width: float) -> torch.Tensor:
    """Least-squares spline coefficients for ``1 − 0.5 N(mu, width)``."""
    lo, hi = float(knots[3]), float(knots[-4])
    x = np.linspace(lo, hi, 20 * (knots.numel() - 4))
    y = 1.0 - 0.5 * np.exp(-0.5 * ((x - mu) / width) ** 2)
    spline = make_lsq_spline(x, y, knots.numpy(), k=3)
    return torch.as_tensor(spline.c, dtype=F64)


def test_native_model_matches_dense_integral_of_shifted_spline() -> None:
    edges = _pixel_grid(40, u0=math.log(5000.0))
    zeta = 3.0e-4
    knots = knot_vector(
        [(4990.0, 5110.0, 20.0)], u_min=math.log(4990.0), u_max=math.log(5110.0)
    )
    gen = torch.Generator().manual_seed(2)
    coeffs = 1.0 + torch.rand(knots.numel() - 4, generator=gen, dtype=F64)
    sigma = torch.linspace(0.6, 1.4, 40, dtype=F64) * DU_PIX
    resp = pixel_response(edges, sigma)
    m = native_model(coeffs, knots, resp, zeta).numpy()
    spline = BSpline(knots.numpy(), coeffs.numpy(), 3)
    for p in range(0, 40, 7):
        a, b, s = float(edges[p]), float(edges[p + 1]), float(sigma[p])
        breaks = [
            x + zeta
            for x in knot_breakpoints(knots).tolist()
            if a - 9 * s < x + zeta < b + 9 * s
        ]
        ref, _ = quad(
            lambda v, a=a, b=b, s=s: _kernel(v, a, b, s) * float(spline(v - zeta)),
            a - 9.0 * s,
            b + 9.0 * s,
            points=breaks,
            limit=500,
            epsabs=1e-13,
        )
        assert abs(m[p] - ref) / abs(ref) < 1e-4


def _simpson(
    spline: BSpline, a: np.ndarray, b: np.ndarray, sigma: float, reach: float
) -> np.ndarray:
    """Dense composite Simpson of ``K_p · S`` over ``[a − reach, b + reach]``."""
    out = np.empty(a.size)
    for p, (lo, hi) in enumerate(zip(a - reach, b + reach, strict=True)):
        u = np.linspace(lo, hi, 40_001)
        w = np.ones_like(u)
        w[1:-1:2], w[2:-1:2] = 4.0, 2.0
        kernel = (_phi((b[p] - u) / sigma) - _phi((a[p] - u) / sigma)) / (b[p] - a[p])
        # Normalised like the quadrature: the truncated kernel has unit mass.
        out[p] = np.sum(w * kernel * spline(u)) / np.sum(w * kernel)
    return out


@pytest.mark.parametrize("spacing_kms", [20.0, 7.0, 3.7])
@pytest.mark.parametrize("sigma_pix", [0.0, 0.3, 1.0])
def test_native_model_resolves_knots_finer_than_pixels(
    spacing_kms: float, sigma_pix: float
) -> None:
    """BOSS pixels (69 km/s) on finer knots, default settings, random coefficients."""
    knots = knot_vector(
        [(8400.0, 8800.0, spacing_kms)],
        u_min=math.log(8400.0),
        u_max=math.log(8800.0),
    )
    rng = np.random.default_rng(0)
    coeffs = rng.standard_normal(knots.numel() - 4)
    spline = BSpline(knots.numpy(), coeffs, 3)
    edges = _pixel_grid(24, u0=math.log(8500.0))
    a, b = edges[:-1].numpy(), edges[1:].numpy()
    sigma = sigma_pix * DU_PIX
    resp = pixel_response(edges, sigma)
    m = native_model(torch.as_tensor(coeffs), knots, resp, 0.0).numpy()
    if sigma == 0.0:
        anti = spline.antiderivative()
        ref = (anti(b) - anti(a)) / (b - a)
        tol = 1e-10
    else:
        ref = _simpson(spline, a, b, sigma, 4.0 * sigma)
        tol = 1e-6
        # Against the untruncated kernel the 4σ truncation dominates.
        full = _simpson(spline, a, b, sigma, 7.0 * sigma)
        assert np.abs(m - full).max() / full.std() < 5e-4
    scale = ref.std()
    assert np.abs(m - ref).max() / scale < tol
    # Kernel-only panels (one pixel, or one σ, per 4 nodes) coarser than the
    # knots alias the same spline; knot alignment removes that.
    aliased = apply_response(torch.as_tensor(spline(resp.node_u.numpy())), resp).numpy()
    if spacing_kms < 20.0 and sigma_pix in (0.0, 1.0):
        assert np.abs(aliased - ref).max() / scale > 1e-2


def test_knot_aligned_response_carries_observed_frame_factors() -> None:
    edges = _pixel_grid(30, u0=math.log(5000.0))
    knots = knot_vector(
        [(4990.0, 5110.0, 7.0)], u_min=math.log(4990.0), u_max=math.log(5110.0)
    )
    gen = torch.Generator().manual_seed(4)
    coeffs = 1.0 + torch.rand(knots.numel() - 4, generator=gen, dtype=F64)
    zeta = torch.tensor(1.7e-4, dtype=F64)
    resp = pixel_response(edges, 0.8 * DU_PIX)
    aligned = knot_aligned_response(resp, knots, zeta)
    assert aligned.node_u.dtype == F64 and aligned.lower is resp.lower
    torch.testing.assert_close(aligned.weight.sum(-1), torch.ones(30, dtype=F64))
    values = evaluate_spline(coeffs, aligned.node_u - zeta, knots)
    torch.testing.assert_close(
        apply_response(values, aligned), native_model(coeffs, knots, resp, zeta)
    )
    # Every shifted breakpoint inside a support is a panel boundary: no node
    # pair of a panel straddles one.
    nodes = (aligned.node_u - zeta).reshape(30, -1, 4)
    breaks = knot_breakpoints(knots)
    inside = (nodes[..., :1, None] < breaks) & (breaks < nodes[..., -1:, None])
    assert not bool(inside.any())


def test_native_model_shift_consistency_and_gradients() -> None:
    edges = _pixel_grid(50, u0=math.log(5000.0))
    knots = knot_vector(
        [(4990.0, 5110.0, 20.0)], u_min=math.log(4990.0), u_max=math.log(5110.0)
    )
    mu = float(edges[25])
    coeffs = _line_spline(knots, mu, 2.0 * DU_PIX)
    zeta = torch.tensor(0.4 * DU_PIX, dtype=F64)
    probe = torch.linspace(-1.0, 1.0, 50, dtype=F64)
    for sigma in (DU_PIX, 0.0):
        resp = pixel_response(edges, sigma)
        shifted = native_model(coeffs, knots, resp, zeta)
        rest = native_model(coeffs, knots, pixel_response(edges - zeta, sigma), 0.0)
        torch.testing.assert_close(shifted, rest, rtol=1e-11, atol=1e-12)

        z = zeta.clone().requires_grad_()
        (grad,) = torch.autograd.grad(
            (native_model(coeffs, knots, resp, z) * probe).sum(), z
        )
        eps = 1e-7
        fd = (
            (native_model(coeffs, knots, resp, zeta + eps) * probe).sum()
            - (native_model(coeffs, knots, resp, zeta - eps) * probe).sum()
        ) / (2 * eps)
        torch.testing.assert_close(grad, fd, rtol=1e-6, atol=0)

    resp = pixel_response(edges, DU_PIX)
    c = coeffs.clone().requires_grad_()
    model = native_model(c, knots, resp, zeta)
    jac = torch.autograd.functional.jacobian(
        lambda x: native_model(x, knots, resp, zeta), coeffs
    )
    torch.testing.assert_close(jac @ coeffs, model.detach())


def test_native_model_recovers_rapidity_shift_without_phase_bias() -> None:
    edges = _pixel_grid(60, u0=math.log(5000.0))
    centres = 0.5 * (edges[:-1] + edges[1:])
    knots = knot_vector(
        [(4990.0, 5110.0, 10.0)], u_min=math.log(4990.0), u_max=math.log(5110.0)
    )
    mu = float(edges[30])
    coeffs = _line_spline(knots, mu, 2.5 * DU_PIX)
    resp = pixel_response(edges, DU_PIX)

    def centroid(zeta: float) -> float:
        depth = 1.0 - native_model(coeffs, knots, resp, zeta)
        return float((depth * centres).sum() / depth.sum())

    base = centroid(0.0)
    for phase in np.linspace(0.05, 0.95, 7):
        zeta = phase * DU_PIX
        assert abs(centroid(zeta) - base - zeta) / DU_PIX < 1e-3


@pytest.mark.parametrize("spacing_kms", [20.0, 7.0])
def test_fitted_rapidity_has_no_pixel_phase_bias(spacing_kms: float) -> None:
    """Gauss–Newton ζ at default settings against a higher-order reference."""
    knots = knot_vector(
        [(5000.0, 5200.0, spacing_kms)],
        u_min=math.log(4990.0),
        u_max=math.log(5210.0),
    )
    # A 30 km/s absorption line, unresolved by the 69 km/s pixels.
    coeffs = _line_spline(knots, math.log(5100.0), 30.0 / C_KM_S)
    edges = _pixel_grid(80, u0=math.log(5050.0))
    reference = pixel_response(edges, DU_PIX, nodes_per_panel=8)
    resp = pixel_response(edges, DU_PIX)
    biases = []
    for phase in np.linspace(0.0, 1.0, 5):
        truth = float(phase * DU_PIX)
        data = native_model(coeffs, knots, reference, truth)
        zeta = torch.tensor(truth + 1.0e-6, dtype=F64)
        for _ in range(4):
            model, jac = (
                cast(torch.Tensor, t)
                for t in torch.autograd.functional.jvp(
                    lambda z: native_model(coeffs, knots, resp, z),
                    zeta,
                    torch.ones((), dtype=F64),
                )
            )
            zeta = zeta - (jac * (model - data)).sum() / (jac * jac).sum()
        biases.append((float(zeta) - truth) * C_KM_S * 1e3)
    # m/s; the default rule reproduced ±14 m/s here before knot alignment.
    assert max(abs(x) for x in biases) < 1e-3


def test_native_model_batched_rapidities_and_failures() -> None:
    edges = _pixel_grid(20, u0=math.log(5000.0))
    knots = knot_vector(
        [(4990.0, 5030.0, 20.0)], u_min=math.log(4990.0), u_max=math.log(5030.0)
    )
    coeffs = torch.rand(3, knots.numel() - 4, dtype=F64) + 0.5
    single = pixel_response(edges, DU_PIX)
    resp = pixel_response(edges.expand(3, -1), DU_PIX)
    zetas = torch.tensor([0.0, 1e-4, -1e-4], dtype=F64)
    out = native_model(coeffs, knots, resp, zetas)
    assert out.shape == (3, 20)
    for i in range(3):
        torch.testing.assert_close(
            out[i], native_model(coeffs[i], knots, single, zetas[i])
        )
    # Templates share one spectrum's response and rapidity.
    assert native_model(coeffs, knots, single, 1e-4).shape == (3, 20)
    for bad in (zetas[:, None], zetas, torch.zeros(2, dtype=F64)):
        target = resp if bad.ndim == 2 or bad.numel() == 2 else single
        with pytest.raises(ValueError, match="without adding dimensions"):
            native_model(coeffs, knots, target, bad)
    with pytest.raises(ValueError, match="finite"):
        native_model(coeffs, knots, single, float("nan"))
    with pytest.raises(TypeError, match="zeta_total must be float64"):
        native_model(coeffs, knots, resp, torch.tensor(0.0, dtype=torch.float32))
    with pytest.raises(ValueError, match="outside the spline domain"):
        native_model(coeffs, knots, resp, 0.05)
    masked = native_model(coeffs, knots, resp, 0.05, outside="zero")
    assert torch.all(masked == 0)
    coeffs32 = coeffs.float()
    assert native_model(coeffs32, knots, resp, zetas).dtype == torch.float32
