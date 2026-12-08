"""Mutual best matches under the astrometric Mahalanobis gate.

:func:`match_reciprocal_astrometric` is the deterministic companion of
:func:`~torchsky.catalogs.associate`. It has the same epochs, candidate search
and pair metric, but fits nothing (no completeness, background density or
error calibration) and keeps the pairs that are each other's nearest in
Mahalanobis distance. Every decision depends only on pair metrics and row
indices, which suits tiled survey-scale runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from ..device import _as_tensor, _scatter_reduce_int
from ._zones import DEFAULT_MAX_PAIRS, unit_vectors
from .association import (
    _ARCSEC_PER_RAD,
    _lambda_max,
    _resolve_epochs,
    _sound_candidates,
    gate_k2,
    mahalanobis2,
    pair_frame,
)
from .astrometry import MotionPrior
from .catalog import Catalog

_F64 = torch.float64


@dataclass(frozen=True)
class ReciprocalMatchResult:
    """Mutual best matches of :func:`match_reciprocal_astrometric`.

    Per match (``M`` of them, by ascending left index): ``left_index`` and
    ``right_index`` (int64), ``separation_arcsec`` (great circle, atan2 form, at
    the pair's epoch), ``mahalanobis2`` (the pair's ``d^2``) and
    ``left_second_d2`` (the next smallest ``d^2`` among the left row's admitted
    pairs, ``inf`` when it has no other). Per row, ``left_n_within``
    ``[N_left]`` and ``right_n_within`` ``[N_right]`` (int32) count the
    admitted pairs; above 1, the match was contested.
    """

    left_index: Tensor
    right_index: Tensor
    separation_arcsec: Tensor
    mahalanobis2: Tensor
    left_n_within: Tensor
    right_n_within: Tensor
    left_second_d2: Tensor


def match_reciprocal_astrometric(
    left: Catalog,
    right: Catalog,
    *,
    epoch: float | Tensor | Literal["left", "right"] | None = "right",
    max_radius_arcsec: float,
    gate_pvalue: float = 1e-4,
    motion_prior: MotionPrior
    | tuple[MotionPrior | None, MotionPrior | None]
    | None = None,
    right_scale: float = 1.0,
    floor_mas2: Tensor | None = None,
    max_pairs: int = DEFAULT_MAX_PAIRS,
) -> ReciprocalMatchResult:
    """Pairs that are each other's nearest in Mahalanobis distance, within the gate.

    Both catalogues need ``astrometry`` (position covariance at least). Epochs
    are those of :func:`~torchsky.catalogs.associate`: ``epoch="right"``
    compares each pair at its right row's epoch, so per-row right epochs (2MASS
    ``jdate``, Pan-STARRS ``epochMean``) propagate each left row, with its
    covariance, to the epoch of each of its candidates; ``"left"`` uses the
    left catalogue's single epoch, a number that epoch, and ``None`` the
    stored positions. ``motion_prior`` serves rows without proper motion (one
    prior, or one per side).

    A pair ``(i, j)`` is admitted when, at its epoch, ``sep <= max_radius_arcsec``
    (a ceiling against corrupt errors), ``det Sigma > 0`` and
    ``d^2 = delta^T Sigma^-1 delta <= k^2``, ``k^2 = -2 ln(gate_pvalue)`` (the
    chi^2 quantile for 2 dof: a true pair fails with probability
    ``gate_pvalue``). ``delta`` is the offset in the tangent plane at the pair's
    midpoint, scaled to the exact arc, and
    ``Sigma = T_l C_l T_l^T + s^2 T_r C_r T_r^T + F`` with both covariances
    parallel transported to the midpoint, ``s = right_scale`` and
    ``F = floor_mas2`` (mas^2). The candidate search finds every admitted pair
    (recall 1): a left row searches ``min(max_radius, k (sqrt(lmax C_l) +
    sqrt(lmax F)))``, plus its motion over the span of right epochs, and a
    right row ``min(max_radius, k s sqrt(lmax C_r))``.

    An admitted ``(i, j)`` is kept when ``j`` is the best right row of ``i`` and
    ``i`` the best left row of ``j``: smallest ``d^2``, ties to the lowest index.
    So the matches do not depend on how the sky is tiled when every tile
    orders its rows the same way (by source ID, say). ``max_pairs`` bounds the
    candidate pairs held at once.
    """
    if left.astrometry is None or right.astrometry is None:
        raise ValueError(
            "match_reciprocal_astrometric needs Catalog.astrometry on both catalogues"
        )
    radius = float(max_radius_arcsec)
    if not (math.isfinite(radius) and radius > 0.0):
        raise ValueError("max_radius_arcsec must be finite and positive")
    k2 = gate_k2(gate_pvalue)
    scale = float(right_scale)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError("right_scale must be finite and positive")
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, int) or max_pairs < 1:
        raise ValueError("max_pairs must be a positive int")
    floor = torch.zeros(2, 2, dtype=_F64)
    if floor_mas2 is not None:
        floor = _as_tensor(floor_mas2, dtype=_F64, device="cpu")
        if floor.shape != (2, 2) or not bool(torch.isfinite(floor).all()):
            raise ValueError("floor_mas2 must be a finite (2, 2) covariance")
        floor = 0.5 * (floor + floor.mT)
        if bool((torch.linalg.eigvalsh(floor) < 0).any()):
            raise ValueError("floor_mas2 must be positive semi-definite")
    if left.frame != right.frame:
        right = right.to_frame(left.frame)
    priors = (
        motion_prior
        if isinstance(motion_prior, tuple)
        else (motion_prior, motion_prior)
    )
    epochs = _resolve_epochs(left, right, epoch, priors)
    dev = epochs.llon.device
    floor = floor.to(dev)
    n_left, n_right = int(epochs.llon.numel()), int(epochs.rlon.numel())
    k = math.sqrt(k2)
    # sqrt(lmax(A + s^2 B + F)) <= sqrt(lmax A) + s sqrt(lmax B) + sqrt(lmax F)
    gate_l = (
        k * (torch.sqrt(epochs.lam_l) + math.sqrt(float(_lambda_max(floor)))) / 1000.0
    )
    rl = epochs.left_radius(gate_l, radius)
    rr = (k * scale * torch.sqrt(_lambda_max(epochs.rcov)) / 1000.0).clamp(max=radius)
    if n_left and n_right:
        li, rj = _sound_candidates(
            epochs.llon,
            epochs.llat,
            epochs.rlon,
            epochs.rlat,
            rl,
            rr,
            max_pairs=max_pairs,
        )
    else:
        li = rj = torch.empty(0, dtype=torch.int64, device=dev)

    rx = unit_vectors(epochs.rlon, epochs.rlat)
    out_l, out_r, out_d2, out_sep = [], [], [], []
    for start in range(0, int(li.numel()), max_pairs):
        lc, rc = li[start : start + max_pairs], rj[start : start + max_pairs]
        xl, cl = epochs.left_at(lc, rc)
        delta, tl, tr, psi = pair_frame(xl, rx[rc])
        sig = tl @ cl @ tl.mT + (scale * scale) * (tr @ epochs.rcov[rc] @ tr.mT) + floor
        d2, _ = mahalanobis2(delta, sig)
        det = sig[:, 0, 0] * sig[:, 1, 1] - sig[:, 0, 1] * sig[:, 0, 1]
        sep = psi * _ARCSEC_PER_RAD
        ok = (sep <= radius) & (det > 0) & (d2 <= k2)
        out_l.append(lc[ok])
        out_r.append(rc[ok])
        out_d2.append(d2[ok])
        out_sep.append(sep[ok])
    if out_l:
        li, rj = torch.cat(out_l), torch.cat(out_r)
        d2, sep = torch.cat(out_d2), torch.cat(out_sep)
    else:
        d2 = sep = torch.empty(0, dtype=_F64, device=dev)

    left_n = torch.bincount(li, minlength=n_left).to(torch.int32)
    right_n = torch.bincount(rj, minlength=n_right).to(torch.int32)
    best_r = _best(li, rj, d2, n_left, n_right)
    best_l = _best(rj, li, d2, n_right, n_left)
    first = rj == best_r[li]  # each left row's best pair
    mutual = first & (best_l[rj] == li)
    others = torch.where(first, math.inf, d2)
    second = torch.full((n_left,), math.inf, dtype=_F64, device=dev).scatter_reduce(
        0, li, others, "amin", include_self=True
    )
    order = torch.argsort(li[mutual], stable=True)
    ml, mr = li[mutual][order], rj[mutual][order]
    return ReciprocalMatchResult(
        left_index=ml,
        right_index=mr,
        separation_arcsec=sep[mutual][order],
        mahalanobis2=d2[mutual][order],
        left_n_within=left_n,
        right_n_within=right_n,
        left_second_d2=second[ml],
    )


def _best(own: Tensor, other: Tensor, d2: Tensor, n_own: int, n_other: int) -> Tensor:
    """Per ``own`` row, its partner with the smallest ``d2`` (ties: lowest index);
    ``n_other`` where it has none."""
    dev = d2.device
    low = torch.full((n_own,), math.inf, dtype=_F64, device=dev).scatter_reduce(
        0, own, d2, "amin", include_self=True
    )
    cand = torch.where(d2 == low[own], other, n_other)
    return _scatter_reduce_int(
        torch.full((n_own,), n_other, dtype=torch.int64, device=dev),
        0,
        own,
        cand,
        "amin",
    )


__all__ = ["ReciprocalMatchResult", "match_reciprocal_astrometric"]
