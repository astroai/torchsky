"""Angular pair counts, two-point correlations and clustering redshifts.

Weighted pair counts in angular annuli come from the exact zone index of
:class:`~torchsky.catalogs.SkyIndex`: great-circle separations in float64, no
approximate step, memory bounded by chunking the left sample. Counts are linear
in the weights and keep the autograd graph, so a weighted sample (pixel centres
weighted by a model's mass in a redshift bin, for example) can be differentiated
through.

Region labels (``region_of``) give exact leave-one-region-out jackknife
estimates: counts are kept per (left region, right region) pair and every pair
that touches the left-out region is removed.

Estimators: Davis & Peebles (1983) for cross-correlations with randoms of the
second sample, Landy & Szalay (1993) for autocorrelations, and the clustering
redshift ratio of Newman (2008), Menard et al. (2013) and Schmidt et al. (2013).
Equivalents: TreeCorr ``NNCorrelation`` (weighted counts, ``calculateXi``) and
Corrfunc ``DDtheta_mocks``. Only angular scales enter, so no fiducial cosmology
is assumed anywhere.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .sky_index import SkyIndex, _coords

RegionOf = Callable[[Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class AngularCorrelation:
    """An angular two-point correlation in annuli, with jackknife errors.

    ``w`` ``[n_bins]``; with regions, ``jackknife`` ``[n_regions, n_bins]`` holds
    the leave-one-region-out estimates and ``covariance`` ``[n_bins, n_bins]``
    their jackknife covariance ``(R - 1) / R * sum_k (w_k - mean)(w_k - mean)^T``.
    """

    edges_arcsec: Tensor
    w: Tensor
    jackknife: Tensor | None = None
    covariance: Tensor | None = None


@dataclass(frozen=True)
class ClusteringRedshift:
    """Clustering redshift of an unknown sample on reference redshift slices.

    ``w_ur`` and ``w_rr`` ``[n_z]`` are the annulus-averaged cross- and reference
    autocorrelations; ``amplitude`` is ``w_ur / sqrt(dz * w_rr)`` (``w_ur`` when no
    reference randoms were given), proportional to ``n_u(z) b_u(z)`` times a smooth
    factor set by matter clustering in the annulus (see
    :func:`clustering_redshift`). ``jackknife`` and ``covariance`` refer to
    ``amplitude``.
    """

    z_edges: Tensor
    w_ur: Tensor
    w_rr: Tensor | None
    amplitude: Tensor
    jackknife: Tensor | None = None
    covariance: Tensor | None = None


def _edges(edges_arcsec, device: torch.device) -> Tensor:
    e = torch.as_tensor(edges_arcsec, dtype=torch.float64).reshape(-1).to(device)
    if e.numel() < 2 or not bool(torch.isfinite(e).all()) or bool((e[0] < 0).item()):
        raise ValueError("edges_arcsec must hold at least two finite values >= 0")
    if not bool((e[1:] > e[:-1]).all()):
        raise ValueError("edges_arcsec must be strictly increasing")
    return e


def _weights(w, n: int, device: torch.device, name: str) -> Tensor:
    if w is None:
        return torch.ones(n, dtype=torch.float64, device=device)
    t = torch.as_tensor(w).reshape(-1)
    if int(t.numel()) != n:
        raise ValueError(f"{name} must have one entry per row")
    t = t.to(device=device, dtype=torch.float64)
    if n and not bool(torch.isfinite(t.detach()).all()):
        raise ValueError(f"{name} must be finite")
    return t


def _labels(
    region_of: RegionOf | None,
    n_regions: int | None,
    lon: Tensor,
    lat: Tensor,
) -> Tensor | None:
    if region_of is None:
        if n_regions is not None:
            raise ValueError("n_regions needs region_of")
        return None
    if n_regions is None or int(n_regions) < 2:
        raise ValueError("region_of needs n_regions >= 2")
    r = torch.as_tensor(region_of(lon, lat)).reshape(-1).to(lon.device)
    if r.numel() != lon.numel() or r.is_floating_point():
        raise ValueError("region_of must return one integer label per row")
    r = r.long()
    if r.numel() and bool(((r < 0) | (r >= int(n_regions))).any()):
        raise ValueError("region labels must lie in [0, n_regions)")
    return r


def angular_pair_counts(
    left_lon_deg: Tensor,
    left_lat_deg: Tensor,
    right_lon_deg: Tensor,
    right_lat_deg: Tensor,
    edges_arcsec,
    *,
    left_weight: Tensor | None = None,
    right_weight: Tensor | None = None,
    region_of: RegionOf | None = None,
    n_regions: int | None = None,
    same: bool = False,
    separation_power: float = 0.0,
    index: SkyIndex | None = None,
    chunk_size: int = 16384,
) -> Tensor:
    """Weighted pair counts ``sum w_left[i] w_right[j] (theta_ij / e_0)^-p`` in annuli.

    Bin ``k`` holds pairs with ``edges[k] <= theta < edges[k + 1]``. Returns float64
    ``[n_bins]``, or ``[n_regions, n_regions, n_bins]`` (left region, right region)
    with ``region_of``. ``same=True`` declares the right sample to be the left one:
    ``i == j`` is dropped and each unordered pair counts twice (ordered pairs).
    ``separation_power`` ``p`` weights pairs by ``(theta / edges[0])^-p`` (Menard
    et al. 2013 use ``p ~ 1`` to raise the signal to noise); it needs
    ``edges[0] > 0``. ``index`` is a prebuilt :class:`SkyIndex` of the right
    sample. Weights may require gradients; counts stay on their graph.
    MPS inputs are counted on the CPU in float64.
    """
    lon, lat = _coords(left_lon_deg, left_lat_deg, None)
    rlon, rlat = _coords(right_lon_deg, right_lat_deg, lon.device)
    dev = lon.device
    e = _edges(edges_arcsec, dev)
    p = float(separation_power)
    if not math.isfinite(p) or (p != 0.0 and float(e[0]) <= 0.0):
        raise ValueError("separation_power needs finite p and edges[0] > 0")
    if int(chunk_size) < 1:
        raise ValueError("chunk_size must be >= 1")
    if same and not (
        lon.shape == rlon.shape and torch.equal(lon, rlon) and torch.equal(lat, rlat)
    ):
        raise ValueError("same=True needs identical left and right positions")
    n, m = int(lon.numel()), int(rlon.numel())
    wl = _weights(left_weight, n, dev, "left_weight")
    wr = _weights(right_weight, m, dev, "right_weight")
    rl = _labels(region_of, n_regions, lon, lat)
    rr = None if rl is None else _labels(region_of, n_regions, rlon, rlat)
    nb = int(e.numel()) - 1
    nr = 1 if rl is None else int(n_regions)
    out = torch.zeros(nr * nr * nb, dtype=torch.float64, device=dev)
    if n == 0 or m == 0:
        return out.reshape((nr, nr, nb) if rl is not None else (nb,))
    if index is None:
        index = SkyIndex.build(rlon, rlat, zone_height_deg=float(e[-1]) / 3600.0)
    elif len(index) != m:
        raise ValueError("index was built for a different right sample")
    top = float(e[-1])
    for s in range(0, n, int(chunk_size)):
        res = index.query_within(lon[s : s + chunk_size], lat[s : s + chunk_size], top)
        li = res.left_index.to(dev) + s
        rj = res.right_index.to(dev)
        sep = res.separation_arcsec.to(device=dev, dtype=torch.float64)
        keep = (sep >= e[0]) & (sep < e[-1])
        if same:
            keep &= li != rj
        li, rj, sep = li[keep], rj[keep], sep[keep]
        if li.numel() == 0:
            continue
        b = torch.bucketize(sep, e, right=True) - 1
        pw = wl[li] * wr[rj]
        if p != 0.0:
            pw = pw * (sep / e[0]).pow(-p)
        if rl is not None:
            b = (rl[li] * nr + rr[rj]) * nb + b
        out = out.index_add(0, b, pw)
    return out.reshape((nr, nr, nb) if rl is not None else (nb,))


def _leave_one_out(counts: Tensor) -> Tensor:
    """``[R, R, B]`` region-pair counts -> ``[R, B]`` totals without region ``k``."""
    total = counts.sum((0, 1))
    row, col = counts.sum(1), counts.sum(0)
    diag = torch.diagonal(counts, dim1=0, dim2=1).transpose(0, 1)
    return total - row - col + diag


def _sums(w: Tensor, r: Tensor | None, n_regions: int | None):
    """Total weight and weight squared, and their leave-one-region-out values."""
    tot, sq = w.sum(), (w * w).sum()
    if r is None:
        return tot, sq, None, None
    per = torch.zeros(int(n_regions), dtype=w.dtype, device=w.device)
    per_sq = torch.zeros_like(per)
    per = per.index_add(0, r, w)
    per_sq = per_sq.index_add(0, r, w * w)
    return tot, sq, tot - per, sq - per_sq


def _jackknife(est: Tensor | None) -> Tensor | None:
    if est is None:
        return None
    r = est.shape[0]
    d = est - est.mean(0, keepdim=True)
    return (r - 1) / r * d.transpose(0, 1) @ d


def _sample(lon, lat, weight, region_of, n_regions, device, name):
    lo, la = _coords(lon, lat, device)
    w = _weights(weight, int(lo.numel()), lo.device, f"{name} weight")
    return lo, la, w, _labels(region_of, n_regions, lo, la)


def angular_cross_correlation(
    data_lon_deg: Tensor,
    data_lat_deg: Tensor,
    other_lon_deg: Tensor,
    other_lat_deg: Tensor,
    randoms_lon_deg: Tensor,
    randoms_lat_deg: Tensor,
    edges_arcsec,
    *,
    data_weight: Tensor | None = None,
    other_weight: Tensor | None = None,
    randoms_weight: Tensor | None = None,
    region_of: RegionOf | None = None,
    n_regions: int | None = None,
    separation_power: float = 0.0,
    other_index: SkyIndex | None = None,
    randoms_index: SkyIndex | None = None,
) -> AngularCorrelation:
    """Davis-Peebles cross-correlation ``w = (D1 D2 / W1 W2) / (D1 R2 / W1 W_R) - 1``.

    The randoms sample the footprint and selection of the *other* sample, so the
    data sample's own selection never needs randoms (useful when it is a
    spectroscopic reference with a complex selection). Weights and regions as in
    :func:`angular_pair_counts`; with ``region_of`` the jackknife removes the
    region from all three samples. ``other_index`` and ``randoms_index`` are
    prebuilt :class:`SkyIndex` objects of the other sample and its randoms, for
    repeated calls against many data samples.
    """
    dev = _coords(data_lon_deg, data_lat_deg, None)[0].device
    d1 = _sample(
        data_lon_deg, data_lat_deg, data_weight, region_of, n_regions, dev, "data"
    )
    d2 = _sample(
        other_lon_deg, other_lat_deg, other_weight, region_of, n_regions, dev, "other"
    )
    r2 = _sample(
        randoms_lon_deg,
        randoms_lat_deg,
        randoms_weight,
        region_of,
        n_regions,
        dev,
        "randoms",
    )
    kw = {
        "region_of": region_of,
        "n_regions": n_regions,
        "separation_power": separation_power,
    }
    dd = angular_pair_counts(d1[0], d1[1], d2[0], d2[1], edges_arcsec, left_weight=d1[2],
                             right_weight=d2[2], index=other_index, **kw)  # fmt: skip
    dr = angular_pair_counts(d1[0], d1[1], r2[0], r2[1], edges_arcsec, left_weight=d1[2],
                             right_weight=r2[2], index=randoms_index, **kw)  # fmt: skip
    w2, _, w2_k, _ = _sums(d2[2], d2[3], n_regions)
    wr, _, wr_k, _ = _sums(r2[2], r2[3], n_regions)
    e = _edges(edges_arcsec, dev)
    if region_of is None:
        return AngularCorrelation(e, dd * wr / (dr * w2) - 1.0)
    w = dd.sum((0, 1)) * wr / (dr.sum((0, 1)) * w2) - 1.0
    jk = _leave_one_out(dd) * wr_k[:, None] / (_leave_one_out(dr) * w2_k[:, None]) - 1.0
    return AngularCorrelation(e, w, jk, _jackknife(jk))


def _landy_szalay(dd, dr, rr, d, r, n_regions, edges) -> AngularCorrelation:
    """Landy-Szalay from counts (``[B]`` or ``[R, R, B]``) and samples ``d``, ``r``."""
    wd, sd, wd_k, sd_k = _sums(d[2], d[3], n_regions)
    wr, sr, wr_k, sr_k = _sums(r[2], r[3], n_regions)

    def ls(dd_, dr_, rr_, wd_, sd_, wr_, sr_):
        rrn = rr_ / (wr_ * wr_ - sr_)
        return (dd_ / (wd_ * wd_ - sd_) - 2.0 * dr_ / (wd_ * wr_) + rrn) / rrn

    if d[3] is None:
        return AngularCorrelation(edges, ls(dd, dr, rr, wd, sd, wr, sr))
    w = ls(dd.sum((0, 1)), dr.sum((0, 1)), rr.sum((0, 1)), wd, sd, wr, sr)
    jk = ls(_leave_one_out(dd), _leave_one_out(dr), _leave_one_out(rr),
            wd_k[:, None], sd_k[:, None], wr_k[:, None], sr_k[:, None])  # fmt: skip
    return AngularCorrelation(edges, w, jk, _jackknife(jk))


def angular_auto_correlation(
    data_lon_deg: Tensor,
    data_lat_deg: Tensor,
    randoms_lon_deg: Tensor,
    randoms_lat_deg: Tensor,
    edges_arcsec,
    *,
    data_weight: Tensor | None = None,
    randoms_weight: Tensor | None = None,
    region_of: RegionOf | None = None,
    n_regions: int | None = None,
    separation_power: float = 0.0,
) -> AngularCorrelation:
    """Landy-Szalay autocorrelation ``w = (DD - 2 DR + RR) / RR`` (normalised counts).

    ``DD`` and ``RR`` are ordered pairs without self pairs, normalised by
    ``W^2 - sum w^2``; ``DR`` by ``W W_R``. Weights and regions as in
    :func:`angular_pair_counts`.
    """
    dev = _coords(data_lon_deg, data_lat_deg, None)[0].device
    d = _sample(
        data_lon_deg, data_lat_deg, data_weight, region_of, n_regions, dev, "data"
    )
    r = _sample(randoms_lon_deg, randoms_lat_deg, randoms_weight, region_of, n_regions,
                dev, "randoms")  # fmt: skip
    kw = {"region_of": region_of, "n_regions": n_regions,
          "separation_power": separation_power}  # fmt: skip
    dd = angular_pair_counts(d[0], d[1], d[0], d[1], edges_arcsec, left_weight=d[2],
                             right_weight=d[2], same=True, **kw)  # fmt: skip
    dr = angular_pair_counts(d[0], d[1], r[0], r[1], edges_arcsec, left_weight=d[2],
                             right_weight=r[2], **kw)  # fmt: skip
    rr = angular_pair_counts(r[0], r[1], r[0], r[1], edges_arcsec, left_weight=r[2],
                             right_weight=r[2], same=True, **kw)  # fmt: skip
    return _landy_szalay(dd, dr, rr, d, r, n_regions, _edges(edges_arcsec, dev))


def _ratio(w_ur: Tensor, w_rr: Tensor, dz: Tensor) -> Tensor:
    """``w_ur / sqrt(dz w_rr)``, NaN where ``w_rr <= 0``."""
    safe = (dz * w_rr).clamp_min(1e-300)
    return torch.where(w_rr > 0, w_ur / torch.sqrt(safe), torch.nan)


def clustering_redshift(
    unknown_lon_deg: Tensor,
    unknown_lat_deg: Tensor,
    unknown_randoms_lon_deg: Tensor,
    unknown_randoms_lat_deg: Tensor,
    reference_lon_deg: Tensor,
    reference_lat_deg: Tensor,
    reference_z: Tensor,
    z_edges,
    theta_arcsec: tuple[float, float] = (30.0, 180.0),
    *,
    reference_randoms_lon_deg: Tensor | None = None,
    reference_randoms_lat_deg: Tensor | None = None,
    unknown_weight: Tensor | None = None,
    unknown_randoms_weight: Tensor | None = None,
    reference_weight: Tensor | None = None,
    reference_randoms_weight: Tensor | None = None,
    region_of: RegionOf | None = None,
    n_regions: int | None = None,
    separation_power: float = 1.0,
) -> ClusteringRedshift:
    """Redshift distribution of an unknown sample from its clustering with a reference.

    For every reference slice ``z_edges[k] <= z < z_edges[k + 1]``: ``w_ur`` is the
    Davis-Peebles cross-correlation of the slice with the unknown sample (randoms
    of the unknown sample), averaged over one annulus ``theta_arcsec`` with pair
    weights ``theta^-separation_power``; ``w_rr`` is the slice's Landy-Szalay
    autocorrelation over the same annulus (needs reference randoms, which sample
    the reference footprint and selection).

    In the Limber approximation, for top-hat slices of width ``dz``,
    ``w_ur = n_u(z) b_u b_r A(z)`` and ``w_rr = b_r^2 A(z) / dz``, where ``A(z)`` is
    the matter clustering projected onto the annulus. So
    ``amplitude = w_ur / sqrt(dz w_rr) = n_u(z) b_u(z) sqrt(A(z))``: the reference
    bias cancels and slice widths may differ. ``b_u(z) sqrt(A(z))`` is smooth and
    is left to a nuisance (e.g. a power law in ``1 + z``); no fiducial cosmology is
    assumed because only angular scales enter. A slice with ``w_rr <= 0`` gets NaN.
    Without reference randoms ``amplitude`` is ``w_ur`` (reference bias and
    ``A(z)`` left in). The unknown sample's weights may carry gradients.
    """
    lo, hi = (float(t) for t in theta_arcsec)
    if not 0.0 < lo < hi:
        raise ValueError("theta_arcsec must be (min, max) with 0 < min < max")
    edges = (lo, hi)
    ze = torch.as_tensor(z_edges, dtype=torch.float64).reshape(-1)
    if ze.numel() < 2 or not bool((ze[1:] > ze[:-1]).all()):
        raise ValueError("z_edges must be strictly increasing with at least two values")
    has_rr = reference_randoms_lon_deg is not None
    if has_rr != (reference_randoms_lat_deg is not None):
        raise ValueError("pass both reference randoms coordinates or neither")
    rlon, rlat = _coords(reference_lon_deg, reference_lat_deg, None)
    dev = rlon.device
    z = torch.as_tensor(reference_z).reshape(-1).to(device=dev, dtype=torch.float64)
    if z.numel() != rlon.numel():
        raise ValueError("reference_z must have one entry per reference row")
    wref = _weights(reference_weight, int(rlon.numel()), dev, "reference_weight")
    ze = ze.to(dev)
    kw = {"region_of": region_of, "n_regions": n_regions,
          "separation_power": separation_power}  # fmt: skip
    ulon, ulat = _coords(unknown_lon_deg, unknown_lat_deg, dev)
    ralon, ralat = _coords(unknown_randoms_lon_deg, unknown_randoms_lat_deg, dev)
    h = hi / 3600.0
    if ulon.numel() == 0 or ralon.numel() == 0:
        raise ValueError("the unknown sample and its randoms must not be empty")
    u_index = SkyIndex.build(ulon, ulat, zone_height_deg=h)
    r_index = SkyIndex.build(ralon, ralat, zone_height_deg=h)
    if has_rr:  # the reference randoms' pairs do not depend on the slice
        rr_s = _sample(reference_randoms_lon_deg, reference_randoms_lat_deg,
                       reference_randoms_weight, region_of, n_regions, dev, "randoms")  # fmt: skip
        if rr_s[0].numel() == 0:
            raise ValueError("reference randoms must not be empty")
        rr_index = SkyIndex.build(rr_s[0], rr_s[1], zone_height_deg=h)
        rr_counts = angular_pair_counts(rr_s[0], rr_s[1], rr_s[0], rr_s[1], edges,
                                        left_weight=rr_s[2], right_weight=rr_s[2],
                                        same=True, index=rr_index, **kw)  # fmt: skip
    e = _edges(edges, dev)
    w_ur, w_rr, amp, jk = [], [], [], []
    for k in range(int(ze.numel()) - 1):
        sel = (z >= ze[k]) & (z < ze[k + 1])
        if not bool(sel.any()):
            raise ValueError(
                f"reference slice {k} ({float(ze[k]):g}-{float(ze[k + 1]):g}) is empty"
            )
        ur = angular_cross_correlation(
            rlon[sel], rlat[sel], ulon, ulat, ralon, ralat, edges,
            data_weight=wref[sel], other_weight=unknown_weight,
            randoms_weight=unknown_randoms_weight, other_index=u_index,
            randoms_index=r_index, **kw,
        )  # fmt: skip
        w_ur.append(ur.w[0])
        if not has_rr:
            amp.append(ur.w[0])
            jk.append(None if ur.jackknife is None else ur.jackknife[:, 0])
            continue
        ds = (rlon[sel], rlat[sel], wref[sel],
              None if region_of is None else _labels(region_of, n_regions, rlon[sel], rlat[sel]))  # fmt: skip
        dd = angular_pair_counts(ds[0], ds[1], ds[0], ds[1], edges, left_weight=ds[2],
                                 right_weight=ds[2], same=True, **kw)  # fmt: skip
        dr = angular_pair_counts(ds[0], ds[1], rr_s[0], rr_s[1], edges, left_weight=ds[2],
                                 right_weight=rr_s[2], index=rr_index, **kw)  # fmt: skip
        rr = _landy_szalay(dd, dr, rr_counts, ds, rr_s, n_regions, e)
        dz = ze[k + 1] - ze[k]
        w_rr.append(rr.w[0])

        amp.append(_ratio(ur.w[0], rr.w[0], dz))
        jk.append(
            None
            if ur.jackknife is None
            else _ratio(ur.jackknife[:, 0], rr.jackknife[:, 0], dz)
        )
    jk_t = None if jk[0] is None else torch.stack(jk, 1)
    return ClusteringRedshift(
        z_edges=ze,
        w_ur=torch.stack(w_ur),
        w_rr=torch.stack(w_rr) if has_rr else None,
        amplitude=torch.stack(amp),
        jackknife=jk_t,
        covariance=_jackknife(jk_t),
    )


__all__ = [
    "AngularCorrelation",
    "ClusteringRedshift",
    "angular_auto_correlation",
    "angular_cross_correlation",
    "angular_pair_counts",
    "clustering_redshift",
]
