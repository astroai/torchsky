"""Native per-pixel spectral operator on a cubic B-spline in ``u = ln(λ/Å)``.

A rest-frame spectrum is a B-spline ``S(u) = Σ_j c_j B_j(u)`` on a clamped,
non-uniform knot vector. An observed pixel ``p`` with edges ``[a_p, b_p]`` and a
Gaussian line-spread function of width ``σ_p`` (in ``u``) records

``m_p = (1/Δ_p) ∫_{a_p}^{b_p} (G_{σ_p} ⊛ S)(u' − ζ) du' = ∫ K_p(u) S(u − ζ) du``

with ``K_p(u) = [Φ((b_p − u)/σ_p) − Φ((a_p − u)/σ_p)] / Δ_p``. The integral is
Gauss–Legendre quadrature on panels that split the kernel support at the
σ-scale edge transitions and at every knot breakpoint shifted by ``ζ``. Each
panel then holds one cubic piece of ``S``, so the source is evaluated exactly at
the shifted nodes, nothing is resampled, and knot-scale structure does not
alias. The node count per pixel grows with the number of knots in the support.

Coordinates (``u``, knots, edges, ``σ_u``, rapidities ``ζ``) are float64: the
float32 spacing at ``u ≈ 9.7`` is about 286 m/s. Values follow the coefficient
dtype. Everything is batched torch; there are no Python loops over pixels.
MPS has no float64, so it is unsupported until coordinates are split into an
int64 knot index and a float32 fraction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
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
    # Multiplicity <= degree + 1 everywhere, and the first and last spans of
    # the domain are nonempty, so every u in the domain has a nonempty span.
    if not bool((knots_t[degree + 1 :] > knots_t[: -degree - 1]).all()):
        raise ValueError(f"knot multiplicity must not exceed degree + 1 = {degree + 1}")
    if not (
        bool(knots_t[degree] < knots_t[degree + 1])
        and bool(knots_t[n_basis - 1] < knots_t[n_basis])
    ):
        raise ValueError(
            "knots need nonempty first and last spans: "
            "knots[degree] < knots[degree + 1] and knots[-degree - 2] < knots[-degree - 1]"
        )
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

# Edge-transition panels of the kernel are at most this many σ wide.
_KERNEL_PANEL_SIGMA = 1.0


@dataclass(frozen=True)
class PixelResponse:
    """LSF ⊗ pixel kernel and a quadrature for it: ``m_p = Σ_q weight · f(node_u)``.

    Attributes:
        node_u: float64 observed-frame nodes ``[..., P, Q]``.
        weight: float64 weights ``[..., P, Q]``; each unmasked pixel sums to
            one and masked pixels are zero.
        valid: bool ``[..., P, Q]``; False on nodes of zero-width panels and of
            masked pixels, which carry zero weight.
        lower, upper: float64 pixel edges ``[..., P]`` in the observed frame.
        sigma: float64 Gaussian LSF widths ``[..., P]``.
        mask: bool ``[..., P]``; True where the pixel is modelled. Masked pixels
            carry the edges and width of their spectrum's first unmasked pixel,
            so their nodes stay where unmasked nodes are.
        n_sigma: half-width of the truncated Gaussian, in σ.
        nodes_per_panel: Gauss–Legendre order of every panel.
    """

    node_u: Tensor
    weight: Tensor
    valid: Tensor
    lower: Tensor
    upper: Tensor
    sigma: Tensor
    mask: Tensor
    n_sigma: float
    nodes_per_panel: int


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


def _panel_quadrature(
    lower: Tensor,
    upper: Tensor,
    sigma: Tensor,
    keep: Tensor,
    splits: Tensor,
    n_sigma: float,
    order: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Gauss–Legendre on the panels between kernel breaks and ``splits``.

    ``lower``, ``upper``, ``sigma``, ``keep`` are ``[..., P]``; ``splits`` is
    ``[..., P, M]`` inside each support ``[lower − n σ, upper + n σ]``. Kernel
    breaks are ``e + σ k`` for each edge ``e`` with ``k`` spaced at most
    ``_KERNEL_PANEL_SIGMA`` over ``[−n, n]``; at ``σ = 0`` they collapse onto
    the edges, so the boxcar is the continuous limit. Returns
    ``(node, weight, valid)``, each ``[..., P, Q]``.
    """
    gaussian = sigma > 0.0
    device = lower.device
    if bool(gaussian.any()):
        n_panels = math.ceil(2.0 * n_sigma / _KERNEL_PANEL_SIGMA)
        offsets = torch.linspace(
            -n_sigma, n_sigma, n_panels + 1, dtype=torch.float64, device=device
        )
    else:
        offsets = torch.zeros(1, dtype=torch.float64, device=device)
    a_, b_, s_ = lower.unsqueeze(-1), upper.unsqueeze(-1), sigma.unsqueeze(-1)
    bounds = torch.cat(
        [
            (a_ + s_ * offsets).expand(*splits.shape[:-1], -1),
            (b_ + s_ * offsets).expand(*splits.shape[:-1], -1),
            splits,
        ],
        dim=-1,
    )
    bounds = torch.sort(bounds, dim=-1).values
    left = bounds[..., :-1]
    width = bounds[..., 1:] - left

    x_gl, w_gl = np.polynomial.legendre.leggauss(order)
    x_t = torch.as_tensor(x_gl, dtype=torch.float64, device=device)
    w_t = torch.as_tensor(w_gl, dtype=torch.float64, device=device)
    node = (left.unsqueeze(-1) + 0.5 * (x_t + 1.0) * width.unsqueeze(-1)).flatten(-2)
    base = (0.5 * w_t * width.unsqueeze(-1)).flatten(-2)

    safe = torch.where(gaussian, sigma, torch.ones_like(sigma)).unsqueeze(-1)
    centre = 0.5 * (a_ + b_)
    # Φ differences are evaluated on the side where both terms are small.
    smooth = torch.where(
        node < centre,
        torch.special.ndtr((node - a_) / safe) - torch.special.ndtr((node - b_) / safe),
        torch.special.ndtr((b_ - node) / safe) - torch.special.ndtr((a_ - node) / safe),
    )
    # σ = 0: every panel lies inside [a, b], where the boxcar is 1.
    kernel = torch.where(gaussian.unsqueeze(-1), smooth, torch.ones_like(smooth))
    weight = base * kernel / (b_ - a_)
    keep_ = keep.unsqueeze(-1)
    total = torch.where(keep_, weight.sum(dim=-1, keepdim=True), 1.0)
    weight = torch.where(keep_, weight / total, torch.zeros_like(weight))
    valid = (width > 0.0).unsqueeze(-1).expand(*width.shape, order).flatten(-2) & keep_
    return node, weight, valid


def pixel_response(
    u_edges: Tensor,
    sigma_u: Tensor | float,
    *,
    mask: Tensor | None = None,
    nodes_per_panel: int = 4,
    n_sigma: float = 4.0,
    max_panel_width: float | None = None,
) -> PixelResponse:
    """LSF ⊗ pixel kernel ``K_p(u) = [Φ((b−u)/σ) − Φ((a−u)/σ)]/Δ`` and its quadrature.

    Args:
        u_edges: float64 pixel edges ``[..., P + 1]`` in ``u``; pixel ``p``
            spans ``[u_edges[p], u_edges[p + 1]]``.
        sigma_u: float64 Gaussian LSF widths in ``u``, broadcastable to
            ``[..., P]``; ``0`` is the pure pixel boxcar.
        mask: optional bool ``[..., P]``, True for modelled pixels. Masked
            pixels may carry any edges and widths (padding of ragged batches);
            their weights are zero. Each spectrum needs one unmasked pixel.
        nodes_per_panel: Gauss–Legendre nodes per panel (exact for polynomials
            of degree ``2 · nodes_per_panel − 1`` times the kernel).
        n_sigma: half-width of the truncated Gaussian support in σ.
        max_panel_width: optional bound on the panel width of ``node_u``, for
            inputs with structure finer than the kernel panels.

    The support ``[a − n_sigma σ, b + n_sigma σ]`` is split at
    ``a + σ k`` and ``b + σ k`` for ``k`` spaced at most one over
    ``[−n_sigma, n_sigma]``, so each edge transition is resolved and ``Q`` is
    independent of σ. At ``σ = 0`` the splits collapse onto the edges and the
    rule is Gauss–Legendre on ``[a, b]``. Weights are normalised so each pixel
    sums to one; a constant input is reproduced exactly. Truncation leaves an
    error of order ``2 Φ(−n_sigma)`` (6e−5 at 4) of the input's variation.

    ``node_u`` and ``weight`` integrate inputs that are smooth on the panel
    scale. A spline with knots finer than that aliases; :func:`native_model`
    and :func:`knot_aligned_response` split the panels at every shifted knot.
    """
    if (
        isinstance(nodes_per_panel, bool)
        or not isinstance(nodes_per_panel, int)
        or nodes_per_panel < 1
    ):
        raise ValueError("nodes_per_panel must be an integer >= 1")
    width = float(n_sigma)
    if not (math.isfinite(width) and width > 0.0):
        raise ValueError("n_sigma must be finite and > 0")
    if max_panel_width is not None:
        panel_cap = float(max_panel_width)
        if not (math.isfinite(panel_cap) and panel_cap > 0.0):
            raise ValueError("max_panel_width must be finite and > 0")
    edges = torch.as_tensor(u_edges)
    _require_float64("u_edges", edges)
    if edges.ndim < 1 or edges.shape[-1] < 2:
        raise ValueError("u_edges needs at least two edges on its last axis")
    a, b = edges[..., :-1], edges[..., 1:]
    if mask is None:
        keep = torch.ones(a.shape, dtype=torch.bool, device=edges.device)
    else:
        keep_in = torch.as_tensor(mask, device=edges.device)
        if keep_in.dtype != torch.bool:
            raise TypeError(f"mask must be bool, got {keep_in.dtype}")
        try:
            keep = torch.broadcast_to(keep_in, a.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"mask shape {tuple(keep_in.shape)} does not broadcast to pixels "
                f"{tuple(a.shape)}"
            ) from exc
    if not bool(keep.any(dim=-1).all()):
        raise ValueError("every spectrum needs at least one unmasked pixel")
    good_edges = torch.isfinite(a) & torch.isfinite(b) & (b > a)
    if not bool((good_edges | ~keep).all()):
        raise ValueError(
            "unmasked pixels need finite edges with u_edges[p+1] > u_edges[p]"
        )
    sigma = _as_coordinate("sigma_u", sigma_u).to(edges.device)
    try:
        sigma = torch.broadcast_to(sigma, a.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"sigma_u shape {tuple(sigma.shape)} does not broadcast to pixels "
            f"{tuple(a.shape)}"
        ) from exc
    if not bool(((torch.isfinite(sigma) & (sigma >= 0.0)) | ~keep).all()):
        raise ValueError("sigma_u must be finite and >= 0 on unmasked pixels")

    # Masked pixels borrow the first unmasked pixel of their spectrum.
    first = keep.to(torch.int32).argmax(dim=-1, keepdim=True)
    lower = torch.where(keep, a, a.gather(-1, first))
    upper = torch.where(keep, b, b.gather(-1, first))
    sigma = torch.where(keep, sigma, sigma.gather(-1, first))

    reach = width * sigma
    lo, hi = lower - reach, upper + reach
    if max_panel_width is None:
        splits = lo.new_empty(*lo.shape, 0)
    else:
        count = (torch.ceil((hi - lo) / panel_cap).to(torch.int64) - 1).clamp_min(0)
        k = torch.arange(1, int(count.max()) + 1, device=edges.device)
        points = lo.unsqueeze(-1) + k * panel_cap
        splits = torch.where(k <= count.unsqueeze(-1), points, hi.unsqueeze(-1))
    node, weight, valid = _panel_quadrature(
        lower, upper, sigma, keep, splits, width, nodes_per_panel
    )
    return PixelResponse(
        node_u=node,
        weight=weight,
        valid=valid,
        lower=lower,
        upper=upper,
        sigma=sigma,
        mask=keep,
        n_sigma=width,
        nodes_per_panel=nodes_per_panel,
    )


def apply_response(values_at_nodes: Tensor, response: PixelResponse) -> Tensor:
    """Contract node values ``[..., P, Q]`` with the response weights → ``[..., P]``."""
    values = torch.as_tensor(values_at_nodes)
    if values.shape[-2:] != response.weight.shape[-2:]:
        raise ValueError(
            f"values trailing shape {tuple(values.shape[-2:])} does not match "
            f"the response {tuple(response.weight.shape[-2:])}"
        )
    return (values * response.weight.to(values.dtype)).sum(dim=-1)


def _knot_aligned(
    response: PixelResponse, knots: Tensor, zeta_total: Tensor | float, degree: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Rest-frame quadrature split at every breakpoint: ``(v, weight, valid, ζ)``.

    ``v = u − ζ`` are rest-frame nodes ``[..., P, Q]``; ``ζ`` is returned as
    ``[..., 1]``. Within each panel the spline is one cubic, so the rule is
    exact at σ = 0 for ``nodes_per_panel >= 2``.
    """
    degree = _require_degree(degree)
    lower = response.lower
    device = lower.device
    knots_t = _validate_knots(knots, degree).to(device)
    zeta = _as_coordinate("zeta_total", zeta_total).to(device)
    batch = lower.shape[:-1]
    try:
        shape = torch.broadcast_shapes(zeta.shape, batch)
    except RuntimeError:
        shape = None
    if zeta.ndim > len(batch) or shape != batch:
        raise ValueError(
            f"zeta_total shape {tuple(zeta.shape)} must broadcast to the response "
            f"batch shape {tuple(batch)} without adding dimensions"
        )
    if not bool(torch.isfinite(zeta).all()):
        raise ValueError("zeta_total must be finite")
    z = zeta.unsqueeze(-1)
    lower_r, upper_r = lower - z, response.upper - z
    reach = response.n_sigma * response.sigma
    lo, hi = lower_r - reach, upper_r + reach

    n_basis = knots_t.numel() - degree - 1
    breaks = torch.unique_consecutive(knots_t[degree : n_basis + 1])
    first = torch.searchsorted(breaks, lo.detach().contiguous(), right=True)
    stop = torch.searchsorted(breaks, hi.detach().contiguous(), right=False)
    count = (stop - first).clamp_min(0)
    k = torch.arange(int(count.max()), device=device)
    index = (first.unsqueeze(-1) + k).clamp_max(breaks.numel() - 1)
    splits = torch.where(
        k < count.unsqueeze(-1),
        breaks[index],
        hi.unsqueeze(-1).expand(*hi.shape, k.numel()),
    )
    node, weight, valid = _panel_quadrature(
        lower_r,
        upper_r,
        response.sigma,
        response.mask,
        splits,
        response.n_sigma,
        response.nodes_per_panel,
    )
    return node, weight, valid, z


def knot_aligned_response(
    response: PixelResponse,
    knots: Tensor,
    zeta_total: Tensor | float,
    *,
    degree: int = 3,
) -> PixelResponse:
    """Quadrature of ``response`` split at every knot breakpoint shifted by ``ζ``.

    Each panel then holds one cubic piece of the rest-frame spline, so any
    function on ``knots`` is integrated without aliasing: exactly at σ = 0,
    and to the kernel's Gauss–Legendre accuracy for σ > 0. Use it to multiply
    other observed-frame factors at ``node_u`` before :func:`apply_response`;
    the spline is evaluated at ``node_u − ζ``. The result is valid only for
    this ``ζ``. ``zeta_total`` must broadcast to the response batch shape
    without adding dimensions. ``Q`` depends on the data (one host sync).
    """
    node, weight, valid, z = _knot_aligned(response, knots, zeta_total, degree)
    return replace(response, node_u=node + z.unsqueeze(-1), weight=weight, valid=valid)


def native_model(
    coefficients: Tensor,
    knots: Tensor,
    response: PixelResponse,
    zeta_total: Tensor | float,
    *,
    degree: int = 3,
    outside: OutsidePolicy = "raise",
) -> Tensor:
    """Pixel model ``m_p = ∫ K_p(u) S(u − ζ) du`` for a rest-frame spline ``S``.

    Args:
        coefficients: spline coefficients ``[..., N_c]``.
        knots: float64 knot vector of ``S`` in rest-frame ``u``.
        response: observed-frame kernel from :func:`pixel_response`; only its
            edges, widths, mask and quadrature order are used.
        zeta_total: float64 total rapidity ``ζ``, broadcastable to the response
            batch shape without adding dimensions (scalar, or one per spectrum
            of a batched response); observed ``u = u_rest + ζ``.
        degree: spline degree.
        outside: out-of-domain policy for the shifted nodes (see
            :func:`bspline_basis`).

    The quadrature is :func:`knot_aligned_response`, built in the rest frame so
    the spline is evaluated without a round trip through ``u``.

    Returns:
        ``[..., P]`` in the coefficient dtype; masked pixels are zero.
        Differentiable with respect to ``coefficients`` and ``zeta_total``.
    """
    node, weight, _, _ = _knot_aligned(response, knots, zeta_total, degree)
    n_pix, n_nodes = node.shape[-2:]
    values = evaluate_spline(
        coefficients,
        node.reshape(*node.shape[:-2], n_pix * n_nodes),
        knots,
        degree=degree,
        outside=outside,
    )
    values = values.reshape(*values.shape[:-1], n_pix, n_nodes)
    return (values * weight.to(values.dtype)).sum(dim=-1)


__all__ = [
    "PixelResponse",
    "apply_response",
    "bspline_basis",
    "evaluate_spline",
    "knot_aligned_response",
    "knot_breakpoints",
    "knot_vector",
    "native_model",
    "pixel_response",
    "sigma_u_from_wdisp",
]
