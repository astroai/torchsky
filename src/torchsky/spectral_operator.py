"""Native per-pixel spectral operator on a cubic B-spline in ``u = ln(λ/Å)``.

A rest-frame spectrum is a B-spline ``S(u) = Σ_j c_j B_j(u)`` on a clamped,
non-uniform knot vector. An observed pixel ``p`` with edges ``[a_p, b_p]`` and a
Gaussian line-spread function of width ``σ_p`` (in ``u``) records

``m_p = (1/Δ_p) ∫_{a_p}^{b_p} (G_{σ_p} ⊛ S)(u' − ζ) du' = ∫ K_p(u) S(u − ζ) du``

with ``K_p(u) = [Φ((b_p − u)/σ_p) − Φ((a_p − u)/σ_p)] / Δ_p``. The integral is
a fixed quadrature over observed-frame nodes, so the source is evaluated exactly
at the shifted nodes and nothing is resampled.

Coordinates (``u``, knots, edges, ``σ_u``, rapidities ``ζ``) are float64: the
float32 spacing at ``u ≈ 9.7`` is about 286 m/s. Values follow the coefficient
dtype. Everything is batched torch; there are no Python loops over pixels.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from .redshift import C_KM_S

OutsidePolicy = Literal["raise", "zero"]


def _require_float64(name: str, value: Tensor) -> None:
    if value.dtype != torch.float64:
        raise TypeError(f"{name} must be float64, got {value.dtype}")


def _as_coordinate(name: str, value: Tensor | float) -> Tensor:
    """Python numbers become float64; tensors must already be float64."""
    if not isinstance(value, Tensor):
        return torch.as_tensor(value, dtype=torch.float64)
    _require_float64(name, value)
    return value


def _require_degree(degree: int) -> int:
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise ValueError(f"degree must be an integer >= 1, got {degree!r}")
    return degree


# --------------------------------------------------------------------------- knots


def knot_vector(
    windows: Sequence[tuple[float, float, float]],
    *,
    u_min: float,
    u_max: float,
    max_ratio: float = 2.0,
    degree: int = 3,
    max_spacing_kms: float | None = None,
) -> Tensor:
    """Clamped, graded B-spline knot vector in ``u = ln(λ/Å)``.

    Args:
        windows: ``(lambda_lo, lambda_hi, spacing_kms)`` triples in Å and km/s.
            Inside a window the target spacing is ``Δu = spacing_kms / c``.
            Windows may overlap; the finest spacing wins.
        u_min, u_max: knot-vector domain in ``u``. Every window lies inside it.
        max_ratio: bound on the ratio of neighbouring interval lengths (> 1).
        degree: spline degree; ``degree`` copies of each end knot are added.
        max_spacing_kms: target spacing outside every window. Defaults to the
            coarsest window spacing; required when ``windows`` is empty.

    Returns:
        float64 knots of length ``n_intervals + 1 + 2 * degree``.

    The spacing field is ``H(u) = min(h_cap, min_w [h_w + L · dist(u, w)])`` with
    ``L = (r − 1)/(r + 1)``. Breakpoints are equal-mass points of ``∫ du / G``
    for the piecewise-linear interpolant ``G ≤ H`` (window edges are grid
    nodes), with the interval count rounded up. Each interval is
    ``Δ_k = α G(ξ_k)`` with ``α ≤ 1``; the ``L``-Lipschitz bound then gives
    ``Δ_{k+1}/Δ_k ≤ (1 + L)/(1 − L) = r``. No interval inside a window exceeds
    the window target; one straddling a window edge is at most
    ``target / (1 − L)``.
    Away from finer neighbours the spacing equals ``α`` times the target, with
    ``α ≥ 1 − 1/n_intervals``.
    """
    degree = _require_degree(degree)
    u_lo, u_hi = float(u_min), float(u_max)
    if not (math.isfinite(u_lo) and math.isfinite(u_hi) and u_lo < u_hi):
        raise ValueError("u_min and u_max must be finite with u_min < u_max")
    ratio = float(max_ratio)
    if not (math.isfinite(ratio) and ratio > 1.0):
        raise ValueError("max_ratio must be finite and > 1")

    starts: list[float] = []
    stops: list[float] = []
    spacings: list[float] = []
    for window in windows:
        if len(window) != 3:
            raise ValueError(
                f"each window is (lambda_lo, lambda_hi, spacing_kms), got {window!r}"
            )
        lam_lo, lam_hi, spacing = (float(item) for item in window)
        if not all(math.isfinite(v) for v in (lam_lo, lam_hi, spacing)):
            raise ValueError(f"window values must be finite, got {window!r}")
        if lam_lo <= 0.0 or not lam_lo < lam_hi:
            raise ValueError(f"window needs 0 < lambda_lo < lambda_hi, got {window!r}")
        if spacing <= 0.0:
            raise ValueError(f"window spacing_kms must be > 0, got {window!r}")
        a, b = math.log(lam_lo), math.log(lam_hi)
        if a < u_lo or b > u_hi:
            raise ValueError(
                f"window {window!r} spans u in [{a}, {b}], outside "
                f"[u_min, u_max] = [{u_lo}, {u_hi}]"
            )
        starts.append(a)
        stops.append(b)
        spacings.append(spacing / C_KM_S)

    if max_spacing_kms is None:
        if not spacings:
            raise ValueError("max_spacing_kms is required when windows is empty")
        cap = max(spacings)
    else:
        cap_kms = float(max_spacing_kms)
        if not (math.isfinite(cap_kms) and cap_kms > 0.0):
            raise ValueError("max_spacing_kms must be finite and > 0")
        cap = cap_kms / C_KM_S
    h_min = min([cap, *spacings])
    slope = (ratio - 1.0) / (ratio + 1.0)

    # Window edges are grid nodes, so the interpolant G never exceeds H.
    n_grid = max(1, math.ceil((u_hi - u_lo) / h_min))
    grid = torch.linspace(u_lo, u_hi, n_grid + 1, dtype=torch.float64)
    edges = torch.tensor(starts + stops, dtype=torch.float64)
    grid = torch.unique(torch.cat([grid, edges]))
    size = torch.full_like(grid, cap)
    if spacings:
        a_w = torch.tensor(starts, dtype=torch.float64)
        b_w = torch.tensor(stops, dtype=torch.float64)
        h_w = torch.tensor(spacings, dtype=torch.float64)
        dist = (a_w - grid[:, None]).clamp_min(0.0) + (grid[:, None] - b_w).clamp_min(
            0.0
        )
        size = torch.minimum(size, (h_w + slope * dist).amin(dim=1))

    # Exact ∫ du / G on each linear segment, and its inverse.
    seg = grid[1:] - grid[:-1]
    g0, g1 = size[:-1], size[1:]
    seg_slope = (g1 - g0) / seg
    flat = seg_slope == 0.0
    safe_slope = torch.where(flat, torch.ones_like(seg_slope), seg_slope)
    mass = torch.where(flat, seg / g0, torch.log(g1 / g0) / safe_slope)
    cumulative = torch.cat([torch.zeros(1, dtype=torch.float64), mass.cumsum(0)])
    total = float(cumulative[-1])
    n_intervals = max(1, math.ceil(total))
    targets = torch.arange(1, n_intervals, dtype=torch.float64) * (total / n_intervals)
    index = (torch.searchsorted(cumulative, targets, right=True) - 1).clamp(
        0, seg.numel() - 1
    )
    nu = targets - cumulative[index]
    s_i = seg_slope[index]
    flat_i = flat[index]
    safe_i = torch.where(flat_i, torch.ones_like(s_i), s_i)
    offset = torch.where(
        flat_i, g0[index] * nu, g0[index] * torch.expm1(s_i * nu) / safe_i
    )
    interior = grid[index] + offset
    breaks = torch.cat(
        [
            torch.tensor([u_lo], dtype=torch.float64),
            interior,
            torch.tensor([u_hi], dtype=torch.float64),
        ]
    )
    steps = breaks[1:] - breaks[:-1]
    if not bool((steps > 0.0).all()):
        raise RuntimeError("knot construction produced non-increasing breakpoints")
    if steps.numel() > 1:
        worst = float(
            torch.maximum(steps[1:] / steps[:-1], steps[:-1] / steps[1:]).max()
        )
        # The bound is exact; the slack only absorbs float64 rounding of u.
        if worst > ratio * (1.0 + 1e-9):
            raise RuntimeError(
                f"knot construction violated max_ratio={ratio} (got {worst})"
            )
    return torch.cat(
        [
            torch.full((degree,), u_lo, dtype=torch.float64),
            breaks,
            torch.full((degree,), u_hi, dtype=torch.float64),
        ]
    )


def knot_breakpoints(knots: Tensor, *, degree: int = 3) -> Tensor:
    """Breakpoints ``knots[degree:-degree]`` (domain ends included) of clamped knots."""
    degree = _require_degree(degree)
    knots_t = _validate_knots(knots, degree)
    return knots_t[degree : knots_t.numel() - degree]


# --------------------------------------------------------------------------- basis


def _validate_knots(knots: Tensor, degree: int) -> Tensor:
    knots_t = torch.as_tensor(knots)
    _require_float64("knots", knots_t)
    if knots_t.ndim != 1 or knots_t.numel() < 2 * (degree + 1):
        raise ValueError(
            f"knots must be 1-D with at least {2 * (degree + 1)} entries for "
            f"degree {degree}"
        )
    if not bool(torch.isfinite(knots_t).all()):
        raise ValueError("knots must be finite")
    if not bool((knots_t[1:] >= knots_t[:-1]).all()):
        raise ValueError("knots must be non-decreasing")
    n_basis = knots_t.numel() - degree - 1
    if not bool(knots_t[degree] < knots_t[n_basis]):
        raise ValueError("knots define an empty spline domain")
    return knots_t


def _safe_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    """``numerator / denominator`` with 0 where the denominator is 0.

    A zero knot span only occurs for B-splines that vanish identically.
    """
    positive = denominator > 0.0
    safe = torch.where(positive, denominator, torch.ones_like(denominator))
    return torch.where(positive, numerator / safe, torch.zeros_like(numerator))


def bspline_basis(
    u: Tensor,
    knots: Tensor,
    *,
    degree: int = 3,
    derivative: int = 0,
    outside: OutsidePolicy = "raise",
) -> tuple[Tensor, Tensor]:
    """Sparse local B-spline basis (or derivative) by Cox–de Boor recursion.

    Args:
        u: float64 coordinates of any shape ``[...]``.
        knots: non-decreasing float64 knot vector.
        degree: spline degree ``p``.
        derivative: derivative order, ``0 <= derivative <= p``; exact.
        outside: ``"raise"`` fails on ``u`` outside
            ``[knots[p], knots[-p-1]]`` or NaN; ``"zero"`` returns zero values
            there (the caller's explicit mask).

    Returns:
        ``(index, value)``: int64 basis indices ``[..., p + 1]`` and float64
        values ``[..., p + 1]``; ``Σ value · c[index]`` is the spline.
        Differentiable with respect to ``u`` inside each knot span.
    """
    degree = _require_degree(degree)
    if (
        isinstance(derivative, bool)
        or not isinstance(derivative, int)
        or not 0 <= derivative <= degree
    ):
        raise ValueError(f"derivative must be an integer in [0, {degree}]")
    if outside not in ("raise", "zero"):
        raise ValueError(f"outside must be 'raise' or 'zero', got {outside!r}")
    u_t = torch.as_tensor(u)
    _require_float64("u", u_t)
    knots_t = _validate_knots(knots, degree).to(u_t.device)
    n_basis = knots_t.numel() - degree - 1
    lo, hi = knots_t[degree], knots_t[n_basis]
    inside = (u_t >= lo) & (u_t <= hi)
    if outside == "raise":
        if not bool(inside.all()):
            bad = u_t[~inside]
            raise ValueError(
                f"{bad.numel()} coordinate(s) outside the spline domain "
                f"[{float(lo)}, {float(hi)}] or NaN (first: {float(bad[0])}); "
                "pass outside='zero' to mask them explicitly"
            )
        u_eval = u_t
    else:
        u_eval = torch.where(inside, u_t, lo.expand_as(u_t))

    # The last nonempty span also owns the right domain end.
    span = torch.searchsorted(knots_t, u_eval.detach().contiguous(), right=True) - 1
    span = span.clamp(degree, n_basis - 1)

    # Triangle of nonzero basis values for degrees 0..p on the span.
    levels: list[Tensor] = [torch.ones_like(u_eval).unsqueeze(-1)]
    left: list[Tensor] = [torch.zeros_like(u_eval)]
    right: list[Tensor] = [torch.zeros_like(u_eval)]
    for j in range(1, degree + 1):
        left.append(u_eval - knots_t[span + 1 - j])
        right.append(knots_t[span + j] - u_eval)
        prev = levels[-1]
        saved = torch.zeros_like(u_eval)
        cols: list[Tensor] = []
        for r in range(j):
            temp = prev[..., r] / (right[r + 1] + left[j - r])
            cols.append(saved + right[r + 1] * temp)
            saved = left[j - r] * temp
        cols.append(saved)
        levels.append(torch.stack(cols, dim=-1))

    # d/du N_{i,d} = d [N_{i,d-1}/(t_{i+d}-t_i) - N_{i+1,d-1}/(t_{i+d+1}-t_{i+1})].
    values = levels[degree - derivative]
    for d in range(degree - derivative + 1, degree + 1):
        j = span.unsqueeze(-1) - d + torch.arange(d + 1, device=u_t.device)
        zero = torch.zeros_like(values[..., :1])
        from_left = torch.cat([zero, values], dim=-1)
        from_right = torch.cat([values, zero], dim=-1)
        values = d * (
            _safe_divide(from_left, knots_t[j + d] - knots_t[j])
            - _safe_divide(from_right, knots_t[j + d + 1] - knots_t[j + 1])
        )

    index = span.unsqueeze(-1) - degree + torch.arange(degree + 1, device=u_t.device)
    if outside == "zero":
        values = torch.where(inside.unsqueeze(-1), values, torch.zeros_like(values))
    return index, values


def evaluate_spline(
    coefficients: Tensor,
    u: Tensor,
    knots: Tensor,
    *,
    degree: int = 3,
    derivative: int = 0,
    outside: OutsidePolicy = "raise",
) -> Tensor:
    """Evaluate ``Σ_j c_j B_j^{(derivative)}(u)``; ``[..., N_c] × [..., P] → [..., P]``.

    Leading dimensions broadcast. Coordinates are float64; the result has the
    coefficient dtype. Differentiable with respect to ``coefficients`` and,
    through the recursion, with respect to ``u``.
    """
    coeffs = torch.as_tensor(coefficients)
    if not coeffs.is_floating_point():
        raise TypeError("coefficients must be a floating-point tensor")
    u_t = torch.as_tensor(u)
    if coeffs.ndim < 1 or u_t.ndim < 1:
        raise ValueError("coefficients and u need a trailing axis")
    degree = _require_degree(degree)
    n_coeff = torch.as_tensor(knots).numel() - degree - 1
    if coeffs.shape[-1] != n_coeff:
        raise ValueError(
            f"coefficients have {coeffs.shape[-1]} entries; the knot vector "
            f"needs {n_coeff}"
        )
    index, basis = bspline_basis(
        u_t, knots, degree=degree, derivative=derivative, outside=outside
    )
    batch = torch.broadcast_shapes(coeffs.shape[:-1], u_t.shape[:-1])
    n_points = u_t.shape[-1]
    coeff_b = coeffs.expand(*batch, n_coeff)
    index_b = index.expand(*batch, n_points, degree + 1).reshape(*batch, -1)
    picked = torch.gather(coeff_b, -1, index_b).reshape(*batch, n_points, degree + 1)
    return (picked * basis.to(coeffs.dtype)).sum(dim=-1)


# ----------------------------------------------------------------- pixel response


@dataclass(frozen=True)
class PixelResponse:
    """Quadrature of the LSF ⊗ pixel kernel: ``m_p = Σ_q weight · f(node_u)``.

    Attributes:
        node_u: float64 observed-frame nodes ``[..., P, Q]``.
        weight: float64 weights ``[..., P, Q]``; each pixel sums to one.
        valid: bool ``[..., P, Q]``; padding nodes repeat a valid node with
            zero weight.
    """

    node_u: Tensor
    weight: Tensor
    valid: Tensor


def sigma_u_from_wdisp(wdisp: Tensor | float, *, dloglam: float = 1.0e-4) -> Tensor:
    """Gaussian LSF width in ``u`` from SDSS ``WDISP``: ``wdisp · dloglam · ln 10``.

    SDSS/BOSS ``WDISP`` is the LSF σ in pixels of the coadd grid, whose spacing
    is ``dloglam = 1e-4`` in ``log10 λ``. Negative or non-finite values raise.
    """
    w = _as_coordinate("wdisp", wdisp)
    step = float(dloglam)
    if not (math.isfinite(step) and step > 0.0):
        raise ValueError("dloglam must be finite and > 0")
    if not bool((torch.isfinite(w) & (w >= 0.0)).all()):
        raise ValueError("wdisp must be finite and >= 0")
    return w * (step * math.log(10.0))


def pixel_response(
    u_edges: Tensor,
    sigma_u: Tensor | float,
    *,
    nodes_per_sigma: int = 4,
    n_sigma: float = 4.0,
    max_node_spacing: float | None = None,
) -> PixelResponse:
    """Quadrature nodes and weights for ``K_p(u) = [Φ((b−u)/σ) − Φ((a−u)/σ)]/Δ``.

    Args:
        u_edges: strictly increasing float64 pixel edges ``[..., P + 1]`` in ``u``.
        sigma_u: float64 Gaussian LSF widths in ``u``, broadcastable to
            ``[..., P]``; ``0`` is a pure pixel boxcar.
        nodes_per_sigma: for ``σ > 0``, node spacing is at most
            ``min(σ, Δ) / nodes_per_sigma``; for ``σ = 0``, the number of
            Gauss–Legendre nodes across the pixel.
        n_sigma: half-width of the truncated Gaussian support in units of σ.
        max_node_spacing: optional upper bound on the node spacing in ``u``.
            The rule above resolves the kernel, not the input. For a cubic
            spline the trapezoid error scales as ``(h / h_knot)**4`` through the
            third-derivative jumps at the knots, so structure on the knot scale
            needs ``h ≲ h_knot / 4`` (about 1e-5 relative in the tests).

    For ``σ > 0`` the nodes are uniform on ``[a − n_sigma σ, b + n_sigma σ]`` with
    trapezoid weights ``K_p(u_n) h``. For ``σ = 0`` the kernel is exactly the
    boxcar: ``ceil(Δ / max_node_spacing)`` equal panels (one without a bound),
    each with ``nodes_per_sigma`` Gauss–Legendre nodes, exact for polynomials
    of degree ``2 · nodes_per_sigma − 1`` per panel. Weights are normalised so
    each pixel sums to one; a constant input is reproduced exactly. ``Q`` is
    the largest node count of any pixel in the call. Truncating the Gaussian
    at ``n_sigma = 4`` leaves an error of order ``2 Φ(−4) ≈ 6e−5`` of the
    input's variation across the support.
    """
    if (
        isinstance(nodes_per_sigma, bool)
        or not isinstance(nodes_per_sigma, int)
        or nodes_per_sigma < 1
    ):
        raise ValueError("nodes_per_sigma must be an integer >= 1")
    width = float(n_sigma)
    if not (math.isfinite(width) and width > 0.0):
        raise ValueError("n_sigma must be finite and > 0")
    if max_node_spacing is not None:
        node_cap = float(max_node_spacing)
        if not (math.isfinite(node_cap) and node_cap > 0.0):
            raise ValueError("max_node_spacing must be finite and > 0")
    edges = torch.as_tensor(u_edges)
    _require_float64("u_edges", edges)
    if edges.ndim < 1 or edges.shape[-1] < 2:
        raise ValueError("u_edges needs at least two edges on its last axis")
    if not bool(torch.isfinite(edges).all()):
        raise ValueError("u_edges must be finite")
    a, b = edges[..., :-1], edges[..., 1:]
    delta = b - a
    if not bool((delta > 0.0).all()):
        raise ValueError("u_edges must be strictly increasing")
    sigma = _as_coordinate("sigma_u", sigma_u).to(edges.device)
    try:
        sigma = torch.broadcast_to(sigma, delta.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"sigma_u shape {tuple(sigma.shape)} does not broadcast to pixels "
            f"{tuple(delta.shape)}"
        ) from exc
    if not bool((torch.isfinite(sigma) & (sigma >= 0.0)).all()):
        raise ValueError("sigma_u must be finite and >= 0")

    gaussian = sigma > 0.0
    sigma_safe = torch.where(gaussian, sigma, torch.ones_like(sigma))
    lo = a - width * sigma_safe
    hi = b + width * sigma_safe
    step_target = torch.minimum(sigma_safe, delta) / nodes_per_sigma
    panels = torch.ones_like(delta, dtype=torch.int64)
    if max_node_spacing is not None:
        step_target = step_target.clamp_max(node_cap)
        panels = torch.ceil(delta / node_cap).to(torch.int64).clamp_min(1)
    n_intervals = torch.ceil((hi - lo) / step_target).to(torch.int64).clamp_min(1)
    last = torch.where(gaussian, n_intervals, panels * nodes_per_sigma - 1)
    n_nodes = int(last.max()) + 1 if last.numel() else 1

    q = torch.arange(n_nodes, device=edges.device)
    valid = q <= last.unsqueeze(-1)

    # Gaussian ⊗ boxcar: uniform trapezoid nodes; padding repeats the last node.
    h = ((hi - lo) / n_intervals).unsqueeze(-1)
    q_eff = torch.minimum(q, n_intervals.unsqueeze(-1)).to(torch.float64)
    g_nodes = lo.unsqueeze(-1) + q_eff * h
    a_, b_, s_ = a.unsqueeze(-1), b.unsqueeze(-1), sigma_safe.unsqueeze(-1)
    centre = 0.5 * (a_ + b_)
    # Evaluate Φ differences on the side where both terms are small.
    kernel = torch.where(
        g_nodes < centre,
        torch.special.ndtr((g_nodes - a_) / s_)
        - torch.special.ndtr((g_nodes - b_) / s_),
        torch.special.ndtr((b_ - g_nodes) / s_)
        - torch.special.ndtr((a_ - g_nodes) / s_),
    ) / delta.unsqueeze(-1)
    end = (q == 0) | (q == n_intervals.unsqueeze(-1))
    trapezoid = torch.where(end, 0.5, 1.0).to(torch.float64)
    g_weight = torch.where(valid, kernel * h * trapezoid, torch.zeros_like(kernel))

    # Pure boxcar: composite Gauss–Legendre on [a, b]; padding repeats the last node.
    x_gl, w_gl = np.polynomial.legendre.leggauss(nodes_per_sigma)
    x_t = torch.as_tensor(x_gl, dtype=torch.float64, device=edges.device)
    w_t = torch.as_tensor(w_gl, dtype=torch.float64, device=edges.device)
    n_panel = panels.unsqueeze(-1)
    q_box = torch.minimum(q, n_panel * nodes_per_sigma - 1)
    panel, inner = q_box // nodes_per_sigma, q_box % nodes_per_sigma
    panel_width = delta.unsqueeze(-1) / n_panel
    b_nodes = a_ + (panel + 0.5 * (x_t[inner] + 1.0)) * panel_width
    b_weight = torch.where(valid, 0.5 * w_t[inner] / n_panel, 0.0)

    mask = gaussian.unsqueeze(-1)
    node_u = torch.where(mask, g_nodes, b_nodes)
    weight = torch.where(mask, g_weight, b_weight)
    weight = weight / weight.sum(dim=-1, keepdim=True)
    return PixelResponse(node_u=node_u, weight=weight, valid=valid.expand_as(node_u))


def apply_response(values_at_nodes: Tensor, response: PixelResponse) -> Tensor:
    """Contract node values ``[..., P, Q]`` with the response weights → ``[..., P]``."""
    values = torch.as_tensor(values_at_nodes)
    if values.shape[-2:] != response.weight.shape[-2:]:
        raise ValueError(
            f"values trailing shape {tuple(values.shape[-2:])} does not match "
            f"the response {tuple(response.weight.shape[-2:])}"
        )
    return (values * response.weight.to(values.dtype)).sum(dim=-1)


def native_model(
    coefficients: Tensor,
    knots: Tensor,
    response: PixelResponse,
    zeta_total: Tensor | float,
    *,
    degree: int = 3,
    outside: OutsidePolicy = "raise",
) -> Tensor:
    """Pixel model ``m_p = Σ_q w_pq S(node_pq − ζ)`` for a rest-frame spline ``S``.

    Args:
        coefficients: spline coefficients ``[..., N_c]``.
        knots: float64 knot vector of ``S`` in rest-frame ``u``.
        response: observed-frame quadrature from :func:`pixel_response`.
        zeta_total: float64 total rapidity ``ζ`` (scalar or one per spectrum,
            broadcastable to the response batch); observed ``u = u_rest + ζ``.
        degree: spline degree.
        outside: out-of-domain policy for the shifted nodes (see
            :func:`bspline_basis`).

    Returns:
        ``[..., P]`` in the coefficient dtype. Differentiable with respect to
        ``coefficients`` and ``zeta_total``.
    """
    zeta = _as_coordinate("zeta_total", zeta_total).to(response.node_u.device)
    shifted = response.node_u - zeta.unsqueeze(-1).unsqueeze(-1)
    n_pix, n_nodes = shifted.shape[-2:]
    values = evaluate_spline(
        coefficients,
        shifted.reshape(*shifted.shape[:-2], n_pix * n_nodes),
        knots,
        degree=degree,
        outside=outside,
    )
    values = values.reshape(*values.shape[:-1], n_pix, n_nodes)
    return apply_response(values, response)


__all__ = [
    "PixelResponse",
    "apply_response",
    "bspline_basis",
    "evaluate_spline",
    "knot_breakpoints",
    "knot_vector",
    "native_model",
    "pixel_response",
    "sigma_u_from_wdisp",
]
