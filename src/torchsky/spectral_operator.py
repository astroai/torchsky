"""Native per-pixel spectral operator on a B-spline in ``u = ln(λ/Å)``.

A rest-frame spectrum is a B-spline ``S(u) = Σ_j c_j B_j(u)`` on a clamped,
non-uniform knot vector. An observed pixel ``p`` with edges ``[a_p, b_p]`` and a
Gaussian line-spread function of width ``σ_p`` (in ``u``) records

``m_p = (1/Δ_p) ∫_{a_p}^{b_p} (G_{σ_p} ⊛ S)(u' − ζ) du' = ∫ K_p(u) S(u − ζ) du``

with ``K_p(u) = [Φ((b_p − u)/σ_p) − Φ((a_p − u)/σ_p)] / Δ_p``. On each knot span
``S`` is one polynomial, and ``K_p`` is a boxcar plus two Gaussian edge tails
whose repeated integrals are closed-form, so :func:`native_operator` integrates
``K_p · B_j`` span by span: by parts on spans at least σ/4 long, and by
Gauss–Legendre on shorter spans, where the kernel is smooth. The result is a
sparse ``P × N_c`` operator with one entry per pixel and basis function under
the pixel's support; nothing is resampled and knot-scale structure does not
alias.

Coordinates (``u``, knots, edges, ``σ_u``, rapidities ``ζ``) are float64: the
float32 spacing at ``u ≈ 9.7`` is about 286 m/s. Values follow the coefficient
dtype. Everything is batched torch; there are no Python loops over pixels.
MPS has no float64, so it is unsupported until coordinates are split into an
int64 knot index and a float32 fraction.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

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


def _require_outside(outside: str) -> None:
    if outside not in ("raise", "zero"):
        raise ValueError(f"outside must be 'raise' or 'zero', got {outside!r}")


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
        max_spacing_kms: global upper bound on the spacing, inside windows too:
            a window coarser than it is refined to it. Defaults to the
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


def _basis_levels(x: Tensor, span: Tensor, knots: Tensor, degree: int) -> list[Tensor]:
    """Nonzero basis values of degrees ``0..p`` on ``span`` at ``x``: ``[..., d + 1]``.

    ``span`` must be nonempty; ``x`` may lie on either end of it, where the
    span's own polynomial piece is evaluated (one-sided limits).
    """
    levels: list[Tensor] = [torch.ones_like(x).unsqueeze(-1)]
    left: list[Tensor] = [torch.zeros_like(x)]
    right: list[Tensor] = [torch.zeros_like(x)]
    for j in range(1, degree + 1):
        left.append(x - knots[span + 1 - j])
        right.append(knots[span + j] - x)
        prev = levels[-1]
        saved = torch.zeros_like(x)
        cols: list[Tensor] = []
        for r in range(j):
            temp = prev[..., r] / (right[r + 1] + left[j - r])
            cols.append(saved + right[r + 1] * temp)
            saved = left[j - r] * temp
        cols.append(saved)
        levels.append(torch.stack(cols, dim=-1))
    return levels


def _raise_derivative(
    values: Tensor, span: Tensor, knots: Tensor, start: int, degree: int
) -> Tensor:
    """Lift degree-``start`` values to degree-``degree`` derivatives of order ``degree − start``.

    ``d/du N_{i,d} = d [N_{i,d−1}/(t_{i+d} − t_i) − N_{i+1,d−1}/(t_{i+d+1} − t_{i+1})]``.
    """
    for d in range(start + 1, degree + 1):
        j = span.unsqueeze(-1) - d + torch.arange(d + 1, device=span.device)
        zero = torch.zeros_like(values[..., :1])
        from_left = torch.cat([zero, values], dim=-1)
        from_right = torch.cat([values, zero], dim=-1)
        values = d * (
            _safe_divide(from_left, knots[j + d] - knots[j])
            - _safe_divide(from_right, knots[j + d + 1] - knots[j + 1])
        )
    return values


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
        outside: ``"raise"`` fails on finite ``u`` outside
            ``[knots[p], knots[-p-1]]``; ``"zero"`` returns zero values there
            (the caller's explicit mask). NaN raises under both policies.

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
    _require_outside(outside)
    u_t = torch.as_tensor(u)
    _require_float64("u", u_t)
    knots_t = _validate_knots(knots, degree).to(u_t.device)
    n_basis = knots_t.numel() - degree - 1
    lo, hi = knots_t[degree], knots_t[n_basis]
    if bool(torch.isnan(u_t).any()):
        raise ValueError("u contains NaN")
    inside = (u_t >= lo) & (u_t <= hi)
    if outside == "raise":
        if not bool(inside.all()):
            bad = u_t[~inside]
            raise ValueError(
                f"{bad.numel()} coordinate(s) outside the spline domain "
                f"[{float(lo)}, {float(hi)}] (first: {float(bad[0])}); "
                "pass outside='zero' to mask them explicitly"
            )
        u_eval = u_t
    else:
        u_eval = torch.where(inside, u_t, lo.expand_as(u_t))

    # The last nonempty span also owns the right domain end.
    span = torch.searchsorted(knots_t, u_eval.detach().contiguous(), right=True) - 1
    span = span.clamp(degree, n_basis - 1)
    levels = _basis_levels(u_eval, span, knots_t, degree)
    values = _raise_derivative(
        levels[degree - derivative], span, knots_t, degree - derivative, degree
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
    """LSF ⊗ pixel kernel ``K_p(u) = [Φ((b−u)/σ) − Φ((a−u)/σ)]/Δ`` per pixel.

    Attributes:
        lower, upper: float64 pixel edges ``[..., P]`` in the observed frame.
        sigma: float64 Gaussian LSF widths ``[..., P]``; 0 is the boxcar.
        mask: bool ``[..., P]``; True where the pixel is modelled. Masked pixels
            carry the edges and width of their spectrum's first unmasked pixel.
        n_sigma: the kernel is truncated to ``[a − n_sigma σ, b + n_sigma σ]``
            and renormalised to unit mass there.
    """

    lower: Tensor
    upper: Tensor
    sigma: Tensor
    mask: Tensor
    n_sigma: float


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
    mask: Tensor | None = None,
    n_sigma: float = 6.0,
) -> PixelResponse:
    """Describe the LSF ⊗ pixel kernel of each pixel; no quadrature is built.

    Args:
        u_edges: float64 pixel edges ``[..., P + 1]`` in ``u``; pixel ``p``
            spans ``[u_edges[p], u_edges[p + 1]]``.
        sigma_u: float64 Gaussian LSF widths in ``u``, broadcastable to
            ``[..., P]``; ``0`` is the pure pixel boxcar.
        mask: optional bool ``[..., P]``, True for modelled pixels. Masked
            pixels may carry any edges and widths (padding of ragged batches);
            they are not modelled. Each spectrum needs one unmasked pixel.
        n_sigma: half-width of the truncated Gaussian in σ. The truncated
            kernel is renormalised to unit mass, which leaves a model error of
            at most ``2 j_1(n_sigma) σ/Δ`` of the input's range, with
            ``j_1(n) = φ(n) − n Φ(−n)``: 3.1e−10 σ/Δ at 6, 1.4e−5 σ/Δ at 4.

    Splines on a knot vector go through :func:`native_operator` or
    :func:`native_model`, which integrate the kernel in closed form.
    :func:`kernel_quadrature` gives nodes for other inputs.
    """
    width = float(n_sigma)
    if not (math.isfinite(width) and width > 0.0):
        raise ValueError("n_sigma must be finite and > 0")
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

    # Masked pixels borrow the first unmasked pixel of their spectrum, so
    # every stored edge and width is finite.
    first = keep.to(torch.int32).argmax(dim=-1, keepdim=True)
    return PixelResponse(
        lower=torch.where(keep, a, a.gather(-1, first)),
        upper=torch.where(keep, b, b.gather(-1, first)),
        sigma=torch.where(keep, sigma, sigma.gather(-1, first)),
        mask=keep,
        n_sigma=width,
    )


# ----------------------------------------------------------- kernel quadrature

# Edge-transition panels of the kernel are at most this many σ wide.
_KERNEL_PANEL_SIGMA = 1.0


@dataclass(frozen=True)
class KernelQuadrature:
    """Nodes and weights for ``m_p ≈ Σ_q weight · f(node_u)`` (kernel panels only).

    Attributes:
        node_u: float64 observed-frame nodes ``[..., P, Q]``.
        weight: float64 weights ``[..., P, Q]``; each unmasked pixel sums to
            one and masked pixels are zero.
        valid: bool ``[..., P, Q]``; False on nodes of zero-width panels and of
            masked pixels, which carry zero weight.
        nodes_per_panel: Gauss–Legendre order of every panel.
    """

    node_u: Tensor
    weight: Tensor
    valid: Tensor
    nodes_per_panel: int


def kernel_quadrature(
    response: PixelResponse,
    *,
    nodes_per_panel: int = 4,
    max_panel_width: float | None = None,
) -> KernelQuadrature:
    """Gauss–Legendre quadrature of the kernel for inputs smooth on its panels.

    Args:
        response: the kernel, from :func:`pixel_response`.
        nodes_per_panel: Gauss–Legendre nodes per panel.
        max_panel_width: optional bound on the panel width, in ``u``.

    The support ``[a − nσ, b + nσ]`` is split at ``a + σ k`` and ``b + σ k``
    for ``k`` spaced at most one over ``[−n, n]`` (``n = response.n_sigma``),
    so each edge transition is resolved and ``Q`` does not depend on σ. At
    ``σ = 0`` the splits collapse onto the edges. Weights are normalised so
    each pixel sums to one, so a constant input is reproduced exactly.
    Gauss–Legendre with ``n`` nodes is exact for polynomial integrands of
    degree ``2n − 1``; the kernel is such a polynomial only at ``σ = 0``
    (constant on ``[a, b]``), so the boxcar of a polynomial of that degree is
    exact and ``σ > 0`` carries a quadrature error.

    An input with structure finer than the panels aliases. A B-spline with
    knots finer than the panels is such an input: use :func:`native_model`.
    """
    if not isinstance(response, PixelResponse):
        raise TypeError("response must be a PixelResponse")
    if (
        isinstance(nodes_per_panel, bool)
        or not isinstance(nodes_per_panel, int)
        or nodes_per_panel < 1
    ):
        raise ValueError("nodes_per_panel must be an integer >= 1")
    lower, upper, sigma, keep = (
        response.lower,
        response.upper,
        response.sigma,
        response.mask,
    )
    n_sigma = response.n_sigma
    device = lower.device
    if max_panel_width is None:
        splits = lower.new_empty(*lower.shape, 0)
    else:
        panel_cap = float(max_panel_width)
        if not (math.isfinite(panel_cap) and panel_cap > 0.0):
            raise ValueError("max_panel_width must be finite and > 0")
        lo, hi = lower - n_sigma * sigma, upper + n_sigma * sigma
        count = (torch.ceil((hi - lo) / panel_cap).to(torch.int64) - 1).clamp_min(0)
        k = torch.arange(1, int(count.max()) + 1, device=device)
        points = lo.unsqueeze(-1) + k * panel_cap
        splits = torch.where(k <= count.unsqueeze(-1), points, hi.unsqueeze(-1))

    gaussian = sigma > 0.0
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

    x_gl, w_gl = np.polynomial.legendre.leggauss(nodes_per_panel)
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
    valid = (width > 0.0).unsqueeze(-1).expand(*width.shape, nodes_per_panel).flatten(
        -2
    ) & keep_
    return KernelQuadrature(
        node_u=node, weight=weight, valid=valid, nodes_per_panel=nodes_per_panel
    )


def apply_response(values_at_nodes: Tensor, quadrature: KernelQuadrature) -> Tensor:
    """Contract node values ``[..., P, Q]`` with quadrature weights → ``[..., P]``."""
    if not isinstance(quadrature, KernelQuadrature):
        raise TypeError("quadrature must be a KernelQuadrature")
    values = torch.as_tensor(values_at_nodes)
    if values.shape[-2:] != quadrature.weight.shape[-2:]:
        raise ValueError(
            f"values trailing shape {tuple(values.shape[-2:])} does not match "
            f"the quadrature {tuple(quadrature.weight.shape[-2:])}"
        )
    return (values * quadrature.weight.to(values.dtype)).sum(dim=-1)


# ------------------------------------------------------- closed-form operator

# j_k(y) underflows to zero for y beyond about 38.6; the clamp keeps y and its
# gradient finite when σ is subnormal.
_TAIL_Y_MAX = 40.0
# Pieces per chunk of the operator build; bounds peak memory, not the result.
_PIECE_CHUNK = 1 << 16
# Spans shorter than this many σ use Gauss–Legendre with _GAUSS_NODES nodes:
# by-parts cancellation grows as (σ/h)^p, about 1e−12 at h = σ/4, while six
# nodes are converged below it. test_native_operator_rules_agree checks both.
_BY_PARTS_SPAN_SIGMA = 0.25
_GAUSS_NODES = 6


def _tail_integrals(y: Tensor, order: int) -> list[Tensor]:
    """``[j_1(y), ..., j_order(y)]`` for ``y >= 0``.

    ``j_k(y) = ∫_y^∞ (t − y)^{k−1}/(k−1)! Φ(−t) dt`` (repeated integrals of the
    normal tail), from ``j_{−1} = φ``, ``j_0 = Φ(−y)`` and
    ``k j_k = j_{k−2} − y j_{k−1}`` (Abramowitz & Stegun 7.2.5 for ``i^k erfc``).
    """
    y = y.clamp(max=_TAIL_Y_MAX)
    prev2 = torch.exp(-0.5 * y * y) / math.sqrt(2.0 * math.pi)
    prev1 = torch.special.ndtr(-y)
    out: list[Tensor] = []
    for k in range(1, order + 1):
        prev2, prev1 = prev1, torch.addcmul(prev2, y, prev1, value=-1.0) * (1.0 / k)
        out.append(prev1)
    return out


def _span_power_basis(knots: Tensor, span: Tensor, degree: int) -> list[Tensor]:
    """``C[m][i, b]``: ``B_{s−p+b}(v) = Σ_m C[m][i, b] x^m`` on ``s = span[i]``.

    ``x = (v − t_s)/h_s`` and the spans are nonempty. The coefficients are
    scaled one-sided derivatives at the span start,
    ``C[m][i, b] = B^{(m)}(t_s^+) h_s^m / m!``, so ``x ∈ [0, 1]`` keeps them O(1).
    """
    p = degree
    start = knots[span]
    levels = _basis_levels(start, span, knots, p)
    h = knots[span + 1] - start
    return [
        _raise_derivative(levels[p - m], span, knots, p - m, p)
        * (h**m / math.factorial(m)).unsqueeze(-1)
        for m in range(p + 1)
    ]


def _powers(x: Tensor, p: int) -> list[Tensor]:
    """``[x^0, x^1, ..., x^p]`` by repeated multiplication."""
    out = [torch.ones_like(x)]
    for _ in range(p):
        out.append(out[-1] * x)
    return out


def _moments_by_parts(
    x0: Tensor,
    x1: Tensor,
    h: Tensor,
    v0: Tensor,
    v1: Tensor,
    e_a: Tensor,
    e_b: Tensor,
    s: Tensor,
    p: int,
) -> Tensor:
    """``μ_m = ∫_{v0}^{v1} Δ K(v) x^m dv`` in closed form, ``m = 0..p``.

    The piece lies on one side of each edge, so ``Δ K`` is the boxcar plus
    ``Σ_e s_e sgn(e − v) Φ(−|e − v|/σ)`` (``s_a = 1``, ``s_b = −1``). With
    ``P = x^m`` the tails integrate by parts to
    ``Σ_k (∓1)^k [P^{(k)} σ^{k+1} j_{k+1}(|e − v|/σ)]_{v0}^{v1}``. The terms are
    ``σ (σ/h)^k`` large and cancel, so this rule serves spans with ``h >= σ/4``.

    The side of each edge is decided by the piece's start ``v0``: pieces are
    cut at the edges and a tie puts the edge before a breakpoint, so a piece
    lies right of an edge iff it starts at or after it. That also holds for
    the zero-width piece ``[e, t]`` left when an edge falls exactly on a
    breakpoint ``t``, whose value is 0 but whose derivative in ``v0`` is
    ``−ΔK(e⁺)``: a midpoint test would put it right of the edge for the tails
    and outside the boxcar at once, and autograd would miss the boxcar.
    """
    dtype = v0.dtype
    safe = torch.where(s > 0.0, s, torch.ones_like(s))
    ratio = s / h
    ends = torch.stack([v0, v1], dim=-1)  # [M, end]
    xs = torch.stack([x0, x1], dim=-1)
    # c_k(end) = Σ_e s_e (−side_e)^k σ (σ/h)^k j_{k+1}(y_e(end)), side +1 left of e.
    coef = [torch.zeros_like(ends) for _ in range(p + 1)]
    for edge, edge_sign in ((e_a, 1.0), (e_b, -1.0)):
        side = torch.where(v0 < edge, 1.0, -1.0).to(dtype)
        y = side.unsqueeze(-1) * (edge.unsqueeze(-1) - ends) / safe.unsqueeze(-1)
        tails = _tail_integrals(y, p + 1)
        factor = (edge_sign * s).unsqueeze(-1)  # σ = 0 removes the tails
        step = (-side * ratio).unsqueeze(-1)
        for k in range(p + 1):
            coef[k] = torch.addcmul(coef[k], factor, tails[k])
            factor = factor * step
    powers = _powers(xs, p)
    inside = ((v0 >= e_a) & (v0 < e_b)).to(dtype) * h
    out = []
    for m in range(p + 1):
        # d^k/dx^k x^m = m!/(m−k)! x^{m−k}.
        term = torch.zeros_like(ends)
        for k in range(m + 1):
            fall = math.factorial(m) / math.factorial(m - k)
            term = torch.addcmul(term, coef[k], powers[m - k], value=fall)
        box = inside * (powers[m][:, 1] * x1 - powers[m][:, 0] * x0) / (m + 1)
        out.append(term[:, 1] - term[:, 0] + box)
    return torch.stack(out, dim=-1)


def _moments_by_quadrature(
    x0: Tensor,
    x1: Tensor,
    h: Tensor,
    v0: Tensor,
    v1: Tensor,
    e_a: Tensor,
    e_b: Tensor,
    s: Tensor,
    p: int,
) -> Tensor:
    """Gauss–Legendre twin of :func:`_moments_by_parts` for spans with ``h < σ/4``.

    ``Δ K`` is analytic on the piece and varies on the scale ``σ > 4 L``, where
    _GAUSS_NODES nodes agree with 12 to 1e−13
    (test_native_operator_default_gauss_nodes_are_converged).
    """
    del h
    dtype = v0.dtype
    x_gl, w_gl = np.polynomial.legendre.leggauss(_GAUSS_NODES)
    t = torch.as_tensor(0.5 * (x_gl + 1.0), dtype=dtype, device=v0.device)
    w = torch.as_tensor(0.5 * w_gl, dtype=dtype, device=v0.device)
    node = v0.unsqueeze(-1) + t * (v1 - v0).unsqueeze(-1)  # [M, n]
    a_, b_, s_ = e_a.unsqueeze(-1), e_b.unsqueeze(-1), s.unsqueeze(-1)
    # Φ((v−a)/σ) − Φ((v−b)/σ), mirrored past the centre so both terms are small.
    mirror = torch.where(node < 0.5 * (a_ + b_), 1.0, -1.0).to(dtype)
    kernel = mirror * (
        torch.special.ndtr(mirror * (node - a_) / s_)
        - torch.special.ndtr(mirror * (node - b_) / s_)
    )
    weighted = w * (v1 - v0).unsqueeze(-1) * kernel
    x = x0.unsqueeze(-1) + t * (x1 - x0).unsqueeze(-1)
    return torch.stack([(weighted * xm).sum(-1) for xm in _powers(x, p)], dim=-1)


@dataclass(frozen=True)
class NativeOperator:
    """Sparse ``m = W c`` from spline coefficients to pixels, for one ``ζ``.

    Attributes:
        row: int64 ``[nnz]`` flat pixel index into ``(*batch_shape, n_pixels)``,
            non-decreasing.
        column: int64 ``[nnz]`` coefficient index; contiguous within a row.
        weight: float64 ``[nnz]``; each covered pixel's row sums to one.
        covered: bool ``[*batch_shape, n_pixels]``; True where the pixel is
            modelled and its truncated support lies inside the knot domain.
            Under ``outside="zero"`` an uncovered pixel is attenuated.
        batch_shape: response batch shape.
        n_pixels: pixels per spectrum.
        n_coefficients: spline coefficients ``N_c``.
        zeta_derivative: float64 ``[nnz]`` ``∂weight/∂ζ`` on the same entries
            (``native_operator(..., return_derivative=True)``), else None.
    """

    row: Tensor
    column: Tensor
    weight: Tensor
    covered: Tensor
    batch_shape: torch.Size
    n_pixels: int
    n_coefficients: int
    zeta_derivative: Tensor | None = None

    def _grouping(self, other_batch: torch.Size) -> tuple[torch.Size, Tensor, int]:
        """Output batch, the permutation grouping it by response, copies per response."""
        try:
            batch = torch.broadcast_shapes(other_batch, self.batch_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"batch shape {tuple(other_batch)} does not broadcast with the "
                f"operator batch shape {tuple(self.batch_shape)}"
            ) from exc
        n_resp = math.prod(self.batch_shape)
        rid = torch.arange(n_resp, device=self.row.device).reshape(self.batch_shape)
        rid = rid.expand(batch).reshape(-1)
        order = torch.argsort(rid, stable=True)
        return batch, order, rid.numel() // max(n_resp, 1)

    def apply(self, coefficients: Tensor) -> Tensor:
        """``[..., N_c] → [..., P]``; batch dimensions broadcast with the operator's."""
        return self._apply(coefficients, self.weight)

    def apply_zeta_derivative(self, coefficients: Tensor) -> Tensor:
        """``∂(W c)/∂ζ`` ``[..., P]`` (needs ``return_derivative=True``)."""
        if self.zeta_derivative is None:
            raise ValueError("build the operator with return_derivative=True")
        return self._apply(coefficients, self.zeta_derivative)

    def _apply(self, coefficients: Tensor, weight: Tensor) -> Tensor:
        coeffs = torch.as_tensor(coefficients)
        if not coeffs.is_floating_point():
            raise TypeError("coefficients must be a floating-point tensor")
        if coeffs.ndim < 1 or coeffs.shape[-1] != self.n_coefficients:
            raise ValueError(
                f"coefficients need a trailing axis of {self.n_coefficients}, "
                f"got shape {tuple(coeffs.shape)}"
            )
        batch, order, copies = self._grouping(coeffs.shape[:-1])
        n_resp, n_pix = math.prod(self.batch_shape), self.n_pixels
        grouped = coeffs.expand(*batch, self.n_coefficients).reshape(
            -1, self.n_coefficients
        )[order]
        grouped = grouped.reshape(n_resp, copies, self.n_coefficients)
        picked = grouped[self.row // n_pix, :, self.column]  # [nnz, copies]
        terms = picked * weight.to(coeffs.dtype).unsqueeze(-1)
        out = terms.new_zeros(n_resp * n_pix, copies).index_add(0, self.row, terms)
        out = out.reshape(n_resp, n_pix, copies).transpose(1, 2).reshape(-1, n_pix)
        result = torch.empty_like(out)
        result[order] = out
        return result.reshape(*batch, n_pix)

    def adjoint(self, values: Tensor) -> Tensor:
        """Transpose: ``[..., P] → [..., N_c]``; ``<W c, y> = <c, Wᵀ y>``."""
        vals = torch.as_tensor(values)
        if not vals.is_floating_point():
            raise TypeError("values must be a floating-point tensor")
        if vals.ndim < 1 or vals.shape[-1] != self.n_pixels:
            raise ValueError(
                f"values need a trailing axis of {self.n_pixels}, "
                f"got shape {tuple(vals.shape)}"
            )
        batch, order, copies = self._grouping(vals.shape[:-1])
        n_resp, n_pix, n_c = (
            math.prod(self.batch_shape),
            self.n_pixels,
            self.n_coefficients,
        )
        grouped = vals.expand(*batch, n_pix).reshape(-1, n_pix)[order]
        grouped = grouped.reshape(n_resp, copies, n_pix)
        resp = self.row // n_pix
        picked = grouped[resp, :, self.row % n_pix]
        terms = picked * self.weight.to(vals.dtype).unsqueeze(-1)
        target = resp * n_c + self.column
        out = terms.new_zeros(n_resp * n_c, copies).index_add(0, target, terms)
        out = out.reshape(n_resp, n_c, copies).transpose(1, 2).reshape(-1, n_c)
        result = torch.empty_like(out)
        result[order] = out
        return result.reshape(*batch, n_c)


def _operator_rows(
    a: Tensor,
    b: Tensor,
    sigma: Tensor,
    keep: Tensor,
    n_sigma: float,
    knots: Tensor,
    breaks: Tensor,
    break_span: Tensor,
    power_basis: list[Tensor],
    power_offset: int,
    degree: int,
    derivative: bool = False,
) -> tuple[Tensor, ...]:
    """Coalesced ``(row, column, weight)`` for flat rows; ``a, b`` in the rest frame.

    With ``derivative`` a fourth tensor holds ``∂weight/∂ζ`` on the same
    entries (see :func:`native_operator`).

    Each row's support ``[a − nσ, b + nσ]``, clipped to the domain, is cut at
    ``a``, ``b`` and every breakpoint into pieces that each lie in one knot
    span and on one side of each edge. A piece's kernel moments
    ``∫ Δ K x^m`` (``x`` local to the span) times the span's power basis give
    its ``p + 1`` entries; entries of one row are summed per column.
    """
    device = a.device
    n_rows = a.numel()
    p = degree
    d_lo, d_hi = breaks[0], breaks[-1]
    reach = n_sigma * sigma
    lo_c = (a - reach).clamp(d_lo, d_hi)
    hi_c = (b + reach).clamp(d_lo, d_hi)
    a_c, b_c = a.clamp(d_lo, d_hi), b.clamp(d_lo, d_hi)
    # Rows whose support lies wholly outside the domain have no pieces.
    keep = keep & (hi_c > lo_c)
    first = torch.searchsorted(breaks, lo_c.detach().contiguous(), right=True)
    stop = torch.searchsorted(breaks, hi_c.detach().contiguous(), right=False)
    count = torch.where(keep, (stop - first).clamp_min(0), 0)
    n_bounds = torch.where(keep, count + 4, 0)
    n_knot_total, n_bound_total = (
        int(v) for v in torch.stack([count.sum(), n_bounds.sum()]).tolist()
    )
    empty_i = torch.empty(0, dtype=torch.int64, device=device)
    if n_bound_total == 0:
        empty = (empty_i, empty_i, a.new_empty(0))
        return (*empty, a.new_empty(0)) if derivative else empty
    rows = torch.arange(n_rows, device=device)
    offset = n_bounds.cumsum(0) - n_bounds

    # Merge the sorted run of breakpoints in (lo, hi) with [lo, a, b, hi]. A
    # tie places the edge before the breakpoint; ranks stay unique.
    kept = rows[keep]
    extras = torch.stack([lo_c, a_c, b_c, hi_c], dim=-1)[kept]
    below = torch.searchsorted(breaks, extras.detach().contiguous(), right=False)
    ext_rank = torch.arange(4, device=device) + (
        below - first[kept].unsqueeze(-1)
    ).clamp(min=torch.zeros_like(below), max=count[kept].unsqueeze(-1))
    ext_pos = offset[kept].unsqueeze(-1) + ext_rank
    knot_row = torch.repeat_interleave(rows, count, output_size=n_knot_total)
    within = (
        torch.arange(n_knot_total, device=device) - (count.cumsum(0) - count)[knot_row]
    )
    knot_val = breaks[first[knot_row] + within]
    knot_rank = (
        within
        + 1
        + (a_c[knot_row] <= knot_val).to(torch.int64)
        + (b_c[knot_row] <= knot_val).to(torch.int64)
    )
    knot_pos = offset[knot_row] + knot_rank
    bounds = a.new_zeros(n_bound_total).index_copy(
        0,
        torch.cat([ext_pos.reshape(-1), knot_pos]),
        torch.cat([extras.reshape(-1), knot_val]),
    )
    is_knot = torch.zeros(n_bound_total, dtype=torch.int64, device=device)
    is_knot[knot_pos] = 1
    knots_seen = is_knot.cumsum(0)

    # Piece q runs from bound q to bound q + 1 of the same row.
    starts_piece = torch.ones(n_bound_total, dtype=torch.bool, device=device)
    starts_piece[offset[kept] + n_bounds[kept] - 1] = False
    q = starts_piece.nonzero().squeeze(-1)
    row = torch.repeat_interleave(rows, n_bounds, output_size=n_bound_total)[q]
    v0, v1 = bounds[q], bounds[q + 1]
    # Breakpoints at or left of v0 in this row's run fix the span directly.
    seen = knots_seen[q] - knots_seen[offset[row]]
    brk = (first[row] - 1 + seen).clamp(0, breaks.numel() - 1)
    span = break_span[brk]

    e_a, e_b, s = a[row], b[row], sigma[row]
    t0 = knots[span]
    h = knots[span + 1] - t0
    x0, x1 = (v0 - t0) / h, (v1 - t0) / h
    # By parts where h >= σ/4, Gauss–Legendre on shorter spans, where the
    # by-parts terms grow as (σ/h)^k and cancel.
    narrow = h < _BY_PARTS_SPAN_SIGMA * s
    moments = a.new_zeros(v0.numel(), p + 1)
    for rule, pick in (
        (_moments_by_parts, (~narrow).nonzero().squeeze(-1)),
        (_moments_by_quadrature, narrow.nonzero().squeeze(-1)),
    ):
        part = rule(
            x0[pick],
            x1[pick],
            h[pick],
            v0[pick],
            v1[pick],
            e_a[pick],
            e_b[pick],
            s[pick],
            p,
        )
        moments = moments.index_put((pick,), part)
    weight = moments.new_zeros(moments.shape)
    d_weight = moments.new_zeros(moments.shape) if derivative else None
    for j in range(p + 1):
        table = power_basis[j][brk - power_offset]
        weight = torch.addcmul(weight, moments[:, j : j + 1], table)
        if d_weight is not None and j >= 1:
            # B' = Σ_j (j/h) C[j] x^{j−1}, so ∫ ΔK B' = Σ_j (j/h) C[j] μ_{j−1}.
            scale = (moments[:, j - 1] * (j / h)).unsqueeze(-1)
            d_weight = torch.addcmul(d_weight, scale, table)
    # Mass of the truncated kernel: Δ − 2σ (j_1(n) − j_1(n + Δ/σ)).
    delta = b - a
    n_t = torch.as_tensor(n_sigma, dtype=a.dtype, device=device)
    (j_n,) = _tail_integrals(n_t.expand_as(delta), 1)
    (j_far,) = _tail_integrals(n_t + delta / torch.where(sigma > 0.0, sigma, 1.0), 1)
    mass = delta - 2.0 * sigma * (j_n - j_far)
    weight = weight / mass[row].unsqueeze(-1)
    if d_weight is not None:
        # m = ∫ ΔK S(v) dv / M with v = u − ζ: ∂m/∂ζ = −∫ ΔK S'(v) dv / M.
        d_weight = -d_weight / mass[row].unsqueeze(-1)

    # Coalesce: each row's columns form one contiguous band.
    col0 = span - p
    big = torch.iinfo(torch.int64).max
    band_lo = torch.full((n_rows,), big, dtype=torch.int64, device=device)
    band_lo = band_lo.scatter_reduce(0, row, col0, reduce="amin")
    band_hi = torch.full((n_rows,), -1, dtype=torch.int64, device=device)
    band_hi = band_hi.scatter_reduce(0, row, span, reduce="amax")
    has_pieces = band_hi >= 0
    band = torch.where(has_pieces, band_hi - torch.where(has_pieces, band_lo, 0) + 1, 0)
    nnz = int(band.sum())
    band_off = band.cumsum(0) - band
    target = (
        (band_off[row] + col0 - band_lo[row]).unsqueeze(-1)
        + torch.arange(p + 1, device=device)
    ).reshape(-1)
    values = weight.new_zeros(nnz).index_add(0, target, weight.reshape(-1))
    out_row = torch.repeat_interleave(rows, band, output_size=nnz)
    out_col = band_lo[out_row] + torch.arange(nnz, device=device) - band_off[out_row]
    if d_weight is None:
        return out_row, out_col, values
    d_values = d_weight.new_zeros(nnz).index_add(0, target, d_weight.reshape(-1))
    return out_row, out_col, values, d_values


def native_operator(
    knots: Tensor,
    response: PixelResponse,
    zeta_total: Tensor | float,
    *,
    degree: int = 3,
    outside: OutsidePolicy = "raise",
    return_derivative: bool = False,
) -> NativeOperator:
    """Exact sparse operator ``m_p = ∫ K_p(u) S(u − ζ) du = Σ_j W_pj c_j``.

    Args:
        knots: float64 knot vector of ``S`` in rest-frame ``u``.
        response: observed-frame kernel from :func:`pixel_response`.
        zeta_total: float64 total rapidity ``ζ``, broadcastable to the response
            batch shape without adding dimensions (scalar, or one per spectrum
            of a batched response); observed ``u = u_rest + ζ``.
        degree: spline degree.
        outside: ``"raise"`` fails when an unmasked pixel's truncated support
            ``[a − nσ, b + nσ] − ζ`` leaves the knot domain; ``"zero"`` takes
            ``S = 0`` there and reports the pixel in ``covered``.
        return_derivative: also return ``∂W/∂ζ`` on the same entries
            (``NativeOperator.zeta_derivative``), from the same kernel moments:
            on a span ``B = Σ_m C_m x^m`` gives ``B' = Σ_m (m/h) C_m x^{m−1}``,
            so ``∂m/∂ζ = −∫ K S'`` costs one more product per piece instead of
            a second build on the derivative spline. Exact for covered pixels;
            an attenuated (uncovered) pixel's domain clipping is not
            differentiated.

    Each entry integrates the truncated, renormalised kernel against one
    B-spline span by span: in closed form (erf and exp terms) on spans at
    least σ/4 long, and with six-node Gauss–Legendre on shorter spans, where
    the closed form cancels as ``(σ/h)^p`` and the kernel is smooth. Both
    agree with dense quadrature to about 1e−11 of the coefficient scale for
    any σ ≥ 0 and knot spacing. Each pixel costs one piece per knot span
    under its support, so finely knotted windows only cost the pixels that
    see them; the result is coalesced to one entry per (pixel, basis
    function). Building is differentiable with respect to ``ζ``, the edges and
    σ; with gradients enabled each chunk is rebuilt in backward
    (checkpointing), so memory stays proportional to the entries. Validation
    and the ragged index arrays sync with the host several times per call and
    per chunk of ``2^16`` pieces.
    """
    degree = _require_degree(degree)
    _require_outside(outside)
    if not isinstance(response, PixelResponse):
        raise TypeError("response must be a PixelResponse")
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
    a, b = lower - z, response.upper - z
    sigma, keep = response.sigma, response.mask
    n_basis = knots_t.numel() - degree - 1
    d_lo, d_hi = knots_t[degree], knots_t[n_basis]
    reach = response.n_sigma * sigma
    covered = keep & (a - reach >= d_lo) & (b + reach <= d_hi)
    if outside == "raise" and not bool((covered | ~keep).all()):
        n_bad = int((keep & ~covered).sum())
        raise ValueError(
            f"{n_bad} pixel support(s) outside the spline domain "
            f"[{float(d_lo)}, {float(d_hi)}] at this zeta; pass outside='zero' "
            "to model them with S = 0 there and mask them via covered"
        )

    breaks = torch.unique_consecutive(knots_t[degree : n_basis + 1])
    # Knot index of the span that starts at each breakpoint (last copy of a
    # repeated knot); the domain end has none and is clamped to the last span.
    break_span = (torch.searchsorted(knots_t, breaks, right=True) - 1).clamp(
        degree, n_basis - 1
    )
    n_pix = lower.shape[-1]
    flat = [t.reshape(-1) for t in (a, b, sigma.expand_as(a), keep.expand_as(a))]
    kept = flat[3]
    lo_c = (flat[0] - reach.reshape(-1)).detach().clamp(d_lo, d_hi).contiguous()
    hi_c = (flat[1] + reach.reshape(-1)).detach().clamp(d_lo, d_hi).contiguous()
    # Power-basis tables only for the breakpoint range the supports touch.
    last = breaks.numel() - 1
    lo_min = torch.where(kept, lo_c, d_hi).amin().reshape(1)
    hi_max = torch.where(kept, hi_c, d_lo).amax().reshape(1)
    brk_range = torch.cat(
        [
            torch.searchsorted(breaks, lo_min, right=True) - 1,
            torch.searchsorted(breaks, hi_max, right=True) - 1,
        ]
    ).clamp(0, last)
    # Rows chunked by piece count bound the build's peak memory.
    pieces = torch.where(
        kept,
        torch.searchsorted(breaks, hi_c) - torch.searchsorted(breaks, lo_c) + 4,
        0,
    )
    cum = pieces.cumsum(0)
    brk_lo, brk_hi, n_total = (
        int(v) for v in torch.cat([brk_range, cum[-1:]]).tolist()
    )
    power_basis = _span_power_basis(knots_t, break_span[brk_lo : brk_hi + 1], degree)
    n_chunks = max(1, -(-n_total // _PIECE_CHUNK))
    budget = torch.arange(1, n_chunks, device=device) * _PIECE_CHUNK
    cuts = (torch.searchsorted(cum, budget) + 1).tolist()
    edges_list = sorted({0, *cuts, cum.numel()})
    differentiable = torch.is_grad_enabled() and any(
        t.requires_grad for t in (*flat[:3], *power_basis)
    )
    rows_out, cols_out, vals_out, d_out = [], [], [], []
    for r0, r1 in itertools.pairwise(edges_list):
        if r1 <= r0:
            continue
        args = (
            flat[0][r0:r1],
            flat[1][r0:r1],
            flat[2][r0:r1],
            flat[3][r0:r1],
            response.n_sigma,
            knots_t,
            breaks,
            break_span,
            power_basis,
            brk_lo,
            degree,
            return_derivative,
        )
        if differentiable:
            # Recompute each chunk in backward instead of keeping its graph:
            # memory stays O(entries) at the cost of a second build.
            built = checkpoint(_operator_rows, *args, use_reentrant=False)
        else:
            built = _operator_rows(*args)
        row, col, val = built[:3]
        rows_out.append(row + r0)
        cols_out.append(col)
        vals_out.append(val)
        if return_derivative:
            d_out.append(built[3])
    return NativeOperator(
        row=torch.cat(rows_out),
        column=torch.cat(cols_out),
        weight=torch.cat(vals_out),
        covered=covered,
        batch_shape=torch.Size(batch),
        n_pixels=n_pix,
        n_coefficients=n_basis,
        zeta_derivative=torch.cat(d_out) if return_derivative else None,
    )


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
        coefficients: spline coefficients ``[..., N_c]``; leading dimensions
            broadcast with the response batch shape.
        knots, response, zeta_total, degree, outside: as in
            :func:`native_operator`.

    Returns:
        ``[..., P]`` in the coefficient dtype; masked pixels are zero.
        Differentiable with respect to ``coefficients`` and ``zeta_total``.
        Under ``outside="zero"``, pixels whose support crosses a domain end are
        attenuated; build :func:`native_operator` and mask ``~covered``.
        To reuse ``W`` at fixed ``ζ`` (and for ``Wᵀ``), build the operator once.
    """
    operator = native_operator(
        knots, response, zeta_total, degree=degree, outside=outside
    )
    return operator.apply(coefficients)


__all__ = [
    "KernelQuadrature",
    "NativeOperator",
    "PixelResponse",
    "apply_response",
    "bspline_basis",
    "evaluate_spline",
    "kernel_quadrature",
    "knot_breakpoints",
    "knot_vector",
    "native_model",
    "native_operator",
    "pixel_response",
    "sigma_u_from_wdisp",
]
