"""Native spectral operator: knots, B-spline basis, LSF ⊗ pixel quadrature."""

from __future__ import annotations

import math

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
    torch.testing.assert_close(steps, torch.full_like(steps, steps.mean()))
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
    torch.testing.assert_close(steps, torch.full_like(steps, steps.mean()))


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


def test_pixel_response_padding_contract() -> None:
    edges = _pixel_grid(5)
    sigma = torch.tensor([0.0, 0.5, 1.0, 2.0, 0.0], dtype=F64) * DU_PIX
    resp = pixel_response(edges, sigma, nodes_per_sigma=4)
    counts = resp.valid.sum(-1)
    assert int(counts[0]) == 4 and int(counts[-1]) == 4
    assert int(counts.max()) == resp.node_u.shape[-1]
    assert torch.all(resp.weight[~resp.valid] == 0)
    for p in range(5):
        n = int(counts[p])
        assert torch.all(resp.node_u[p, n:] == resp.node_u[p, n - 1])
        spacing = torch.diff(resp.node_u[p, :n])
        if sigma[p] > 0:
            delta = float(edges[p + 1] - edges[p])
            bound = min(float(sigma[p]), delta) / 4
            assert float(spacing.max()) <= bound * (1 + 1e-9)
            assert float(resp.node_u[p, 0]) == pytest.approx(
                float(edges[p]) - 4.0 * float(sigma[p]), abs=1e-14
            )


@pytest.mark.parametrize("sigma_pix", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("width_pix", [0.4, 1.5, 4.0])
def test_pixel_response_gaussian_line_matches_analytic(
    sigma_pix: float, width_pix: float
) -> None:
    n_pix = 60
    edges = _pixel_grid(n_pix)
    sigma, width = sigma_pix * DU_PIX, width_pix * DU_PIX
    mu = float(edges[0]) + 30.37 * DU_PIX
    resp = pixel_response(edges, sigma, nodes_per_sigma=4)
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
    resp = pixel_response(edges, 0.0, nodes_per_sigma=4)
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
    # Panels: ceil(Δ / max_node_spacing) composite Gauss–Legendre blocks.
    panels = pixel_response(
        edges, 0.0, nodes_per_sigma=4, max_node_spacing=0.3 * DU_PIX
    )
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
    resp = pixel_response(edges, sigma, nodes_per_sigma=8)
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
    moved = pixel_response(edges + shift, sigma, nodes_per_sigma=8)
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
            {"nodes_per_sigma": 0},
            ValueError,
        ),
        (torch.tensor([1.0, 2.0, 3.0], dtype=F64), 0.1, {"n_sigma": 0.0}, ValueError),
        (
            torch.tensor([1.0, 2.0, 3.0], dtype=F64),
            0.1,
            {"max_node_spacing": 0.0},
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
    knot_step = float(torch.diff(knot_breakpoints(knots)).min())
    resp = pixel_response(edges, sigma, max_node_spacing=knot_step / 4)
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


def test_max_node_spacing_resolves_fine_knots() -> None:
    """Nodes coarser than the knots alias source structure; the cap removes it."""
    edges = _pixel_grid(40, u0=math.log(5000.0))
    knots = knot_vector(
        [(4990.0, 5110.0, 10.0)], u_min=math.log(4990.0), u_max=math.log(5110.0)
    )
    gen = torch.Generator().manual_seed(3)
    coeffs = 1.0 + torch.rand(knots.numel() - 4, generator=gen, dtype=F64)
    spline = BSpline(knots.numpy(), coeffs.numpy(), 3)
    knot_step = float(torch.diff(knot_breakpoints(knots)).min())
    coarse = native_model(coeffs, knots, pixel_response(edges, DU_PIX), 0.0)
    capped = native_model(
        coeffs,
        knots,
        pixel_response(edges, DU_PIX, max_node_spacing=knot_step / 4),
        0.0,
    )
    errors = {"coarse": 0.0, "capped": 0.0}
    for p in range(0, 40, 5):
        a, b, s = float(edges[p]), float(edges[p + 1]), DU_PIX
        points = [
            x for x in knot_breakpoints(knots).tolist() if a - 9 * s < x < b + 9 * s
        ]
        ref, _ = quad(
            lambda v, a=a, b=b, s=s: _kernel(v, a, b, s) * float(spline(v)),
            a - 9.0 * s,
            b + 9.0 * s,
            points=points,
            limit=500,
            epsabs=1e-14,
        )
        errors["coarse"] = max(errors["coarse"], abs(float(coarse[p]) / ref - 1.0))
        errors["capped"] = max(errors["capped"], abs(float(capped[p]) / ref - 1.0))
    assert errors["coarse"] > 1e-3
    assert errors["capped"] < 1e-4


def test_native_model_shift_consistency_and_gradients() -> None:
    edges = _pixel_grid(50, u0=math.log(5000.0))
    knots = knot_vector(
        [(4990.0, 5110.0, 20.0)], u_min=math.log(4990.0), u_max=math.log(5110.0)
    )
    mu = float(edges[25])
    coeffs = _line_spline(knots, mu, 2.0 * DU_PIX)
    resp = pixel_response(edges, DU_PIX)
    zeta = torch.tensor(0.4 * DU_PIX, dtype=F64)
    shifted = native_model(coeffs, knots, resp, zeta)
    rest = native_model(coeffs, knots, pixel_response(edges - zeta, DU_PIX), 0.0)
    torch.testing.assert_close(shifted, rest, rtol=1e-11, atol=1e-12)

    probe = torch.linspace(-1.0, 1.0, 50, dtype=F64)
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
    resp = pixel_response(edges, DU_PIX, nodes_per_sigma=8)

    def centroid(zeta: float) -> float:
        depth = 1.0 - native_model(coeffs, knots, resp, zeta)
        return float((depth * centres).sum() / depth.sum())

    base = centroid(0.0)
    for phase in np.linspace(0.05, 0.95, 7):
        zeta = phase * DU_PIX
        assert abs(centroid(zeta) - base - zeta) / DU_PIX < 1e-3


def test_native_model_batched_rapidities_and_failures() -> None:
    edges = _pixel_grid(20, u0=math.log(5000.0))
    knots = knot_vector(
        [(4990.0, 5030.0, 20.0)], u_min=math.log(4990.0), u_max=math.log(5030.0)
    )
    coeffs = torch.rand(3, knots.numel() - 4, dtype=F64) + 0.5
    resp = pixel_response(edges, DU_PIX)
    zetas = torch.tensor([0.0, 1e-4, -1e-4], dtype=F64)
    out = native_model(coeffs, knots, resp, zetas)
    assert out.shape == (3, 20)
    for i in range(3):
        torch.testing.assert_close(
            out[i], native_model(coeffs[i], knots, resp, zetas[i])
        )
    with pytest.raises(TypeError, match="zeta_total must be float64"):
        native_model(coeffs, knots, resp, torch.tensor(0.0, dtype=torch.float32))
    with pytest.raises(ValueError, match="outside the spline domain"):
        native_model(coeffs, knots, resp, 0.05)
    masked = native_model(coeffs, knots, resp, 0.05, outside="zero")
    assert torch.all(masked == 0)
    coeffs32 = coeffs.float()
    assert native_model(coeffs32, knots, resp, zetas).dtype == torch.float32
