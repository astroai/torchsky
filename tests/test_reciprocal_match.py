"""Mutual best matches under the astrometric gate: match_reciprocal_astrometric."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.catalogs import (
    Astrometry,
    Catalog,
    MotionPrior,
    ReciprocalMatchResult,
    match_reciprocal_astrometric,
    propagate_astrometry,
)
from torchsky.catalogs._zones import unit_vectors
from torchsky.catalogs.association import gate_k2, mahalanobis2, pair_frame
from torchsky.wcs.catalog_state import CatalogState

D = torch.float64
MAS = math.radians(1.0 / 3.6e6)
ARCSEC_PER_RAD = 180.0 * 3600.0 / math.pi
FLOOR = torch.tensor([[900.0, 200.0], [200.0, 400.0]], dtype=D)  # mas^2


def _offset(lon, lat, de_mas, dn_mas):
    """Exact tangent offsets (pole-safe) of unit vectors, returned in degrees."""
    v = unit_vectors(lon, lat)
    lam, phi = torch.deg2rad(lon), torch.deg2rad(lat)
    e = torch.stack((-torch.sin(lam), torch.cos(lam), torch.zeros_like(lam)), -1)
    n = torch.stack(
        (
            -torch.sin(phi) * torch.cos(lam),
            -torch.sin(phi) * torch.sin(lam),
            torch.cos(phi),
        ),
        -1,
    )
    w = v + MAS * (de_mas[:, None] * e + dn_mas[:, None] * n)
    w = w / w.norm(dim=-1, keepdim=True)
    return (
        torch.rad2deg(torch.atan2(w[:, 1], w[:, 0])) % 360.0,
        torch.rad2deg(torch.asin(w[:, 2].clamp(-1, 1))),
    )


def _ellipses(n: int, g: torch.Generator, lo: float, hi: float) -> torch.Tensor:
    """Random ``(n, 2, 2)`` position covariances, semi-major axes in ``[lo, hi]`` mas."""
    a = lo * (hi / lo) ** torch.rand(n, generator=g, dtype=D)
    b = a * (0.3 + 0.7 * torch.rand(n, generator=g, dtype=D))
    pa = 180.0 * torch.rand(n, generator=g, dtype=D)
    return Astrometry.from_ellipse(a, b, pa).cov[:, :2, :2]


def _draw(lon, lat, cov, g):
    z = torch.randn(len(lon), 2, generator=g, dtype=D)
    off = (torch.linalg.cholesky(cov) @ z[:, :, None])[:, :, 0]
    return _offset(lon, lat, off[:, 0], off[:, 1])


def _patch(region: str, n: int, g: torch.Generator):
    u = torch.rand(n, generator=g, dtype=D)
    v = torch.rand(n, generator=g, dtype=D)
    if region == "field":
        return 150.0 + 0.02 * u, 2.0 + 0.02 * v
    if region == "wrap":  # straddles RA = 0 / 360
        return (0.02 * (u - 0.5)) % 360.0, 0.02 * (v - 0.5)
    sign = 1.0 if region == "north" else -1.0  # within 36" of a pole
    return 360.0 * u, sign * (89.99 + 0.0099 * v)


def _scene(seed: int, region: str, *, n: int = 120, n_bg: int = 40, n_crowd: int = 12):
    """A Gaia-like left catalogue (2016.0) and a 2MASS-like right one.

    Left: five-parameter rows (15% move at 300 mas/yr) and two-parameter rows.
    Right: detections of 80% of the left rows at per-row epochs 1997.5-2001,
    a close neighbour for ``n_crowd`` of them, background rows; shuffled.
    """
    g = torch.Generator().manual_seed(seed)
    lon, lat = _patch(region, n, g)
    pm = 30.0 * torch.randn(n, 2, generator=g, dtype=D)
    fast = torch.rand(n, generator=g, dtype=D) < 0.15
    angle = 2.0 * math.pi * torch.rand(n, generator=g, dtype=D)
    pm[fast] = 300.0 * torch.stack((torch.cos(angle), torch.sin(angle)), -1)[fast]
    two = (torch.rand(n, generator=g, dtype=D) < 0.1) & ~fast
    cov = torch.zeros(n, 6, 6, dtype=D)
    cov[:, :2, :2] = _ellipses(n, g, 0.05, 0.5)
    cov[:, 2, 2] = cov[:, 3, 3] = cov[:, 4, 4] = 0.1**2
    cov[:, 5, :] = cov[:, :, 5] = math.nan
    cov[two, 2:, :] = math.nan
    cov[two, :, 2:] = math.nan
    nan = torch.full((n,), math.nan, dtype=D)
    left = Catalog(
        lon=lon,
        lat=lat,
        epoch=2016.0,
        pm_lon_coslat_mas_yr=torch.where(two, nan, pm[:, 0]),
        pm_lat_mas_yr=torch.where(two, nan, pm[:, 1]),
        astrometry=Astrometry(cov),
    )
    src = torch.nonzero(torch.rand(n, generator=g, dtype=D) < 0.8, as_tuple=True)[0]
    crowd = src[torch.randperm(len(src), generator=g)[:n_crowd]]
    rows = torch.cat((src, crowd))
    t_det = 1997.5 + 3.5 * torch.rand(len(rows), generator=g, dtype=D)
    truth = CatalogState(
        lon=lon[rows],
        lat=lat[rows],
        epoch=2016.0,
        pm_lon_coslat_mas_yr=pm[rows, 0],
        pm_lat_mas_yr=pm[rows, 1],
    ).propagate(t_det)
    tlon, tlat = truth.lon, truth.lat
    k = len(src)
    shift = torch.full((n_crowd,), 150.0, dtype=D)
    tlon[k:], tlat[k:] = _offset(tlon[k:], tlat[k:], shift, -0.6 * shift)
    blon, blat = _patch(region, n_bg, g)
    t_bg = 1997.5 + 3.5 * torch.rand(n_bg, generator=g, dtype=D)
    rcov = _ellipses(len(rows) + n_bg, g, 60.0, 150.0)
    rlon, rlat = _draw(torch.cat((tlon, blon)), torch.cat((tlat, blat)), rcov, g)
    full = torch.full((len(rcov), 6, 6), math.nan, dtype=D)
    full[:, :2, :2] = rcov
    perm = torch.randperm(len(rcov), generator=g)
    right = Catalog(
        lon=rlon[perm],
        lat=rlat[perm],
        epoch=torch.cat((t_det, t_bg))[perm],
        astrometry=Astrometry(full[perm]),
    )
    measured = ~two
    prior = MotionPrior.from_reference(
        lon[measured], lat[measured], pm[measured, 0], pm[measured, 1], order=0,
        min_count=8,
    )  # fmt: skip
    return left, right, prior


def _dense(left, right, *, epoch, radius, pvalue, prior, scale=1.0, floor=None):
    """Every pair at its epoch: admitted mask, d^2 and separation, ``[N_l, N_r]``."""
    nl, nr = len(left), len(right)
    li = torch.arange(nl).repeat_interleave(nr)
    rj = torch.arange(nr).repeat(nl)
    lg, rg = left.take(li), right.take(rj)
    if epoch == "right":
        t = torch.broadcast_to(torch.as_tensor(right.epoch, dtype=D), (nr,))[rj]
        lm, lc = propagate_astrometry(
            lg.to_state(), lg.astrometry, t, motion_prior=prior
        )
        rlon, rlat, rc = rg.lon, rg.lat, rg.astrometry.position_cov()
    else:
        t = left.epoch if epoch == "left" else epoch
        if t is None:
            lm, lc = lg, lg.astrometry.position_cov()
            rlon, rlat, rc = rg.lon, rg.lat, rg.astrometry.position_cov()
        else:
            lm, lc = propagate_astrometry(
                lg.to_state(), lg.astrometry, t, motion_prior=prior
            )
            rm, rc = propagate_astrometry(
                rg.to_state(), rg.astrometry, t, motion_prior=prior
            )
            rlon, rlat = rm.lon, rm.lat
    delta, tl, tr, psi = pair_frame(
        unit_vectors(lm.lon, lm.lat), unit_vectors(rlon, rlat)
    )
    sig = tl @ lc @ tl.mT + scale**2 * (tr @ rc @ tr.mT)
    if floor is not None:
        sig = sig + floor
    d2, _ = mahalanobis2(delta, sig)
    det = sig[:, 0, 0] * sig[:, 1, 1] - sig[:, 0, 1] ** 2
    sep = psi * ARCSEC_PER_RAD
    ok = (sep <= radius) & (det > 0) & (d2 <= gate_k2(pvalue))
    return ok.reshape(nl, nr), d2.reshape(nl, nr), sep.reshape(nl, nr)


def _lowest_argmin(x: torch.Tensor, dim: int) -> torch.Tensor:
    low = x.amin(dim, keepdim=True)
    idx = torch.arange(x.shape[dim]).reshape((-1, 1) if dim == 0 else (1, -1))
    return torch.where(x == low, idx, x.shape[dim]).amin(dim)


def _expected(ok, d2, sep):
    """Strict mutual best of the dense pair matrices, ties to the lowest index."""
    big = torch.where(ok, d2, math.inf)
    best_r, best_l = _lowest_argmin(big, 1), _lowest_argmin(big, 0)
    rows = torch.arange(ok.shape[0])
    mutual = ok.any(1) & (best_l[best_r] == rows)
    li = rows[mutual]
    rj = best_r[mutual]
    second = torch.full((ok.shape[0],), math.inf, dtype=D)
    if ok.shape[1] > 1:
        second = big.sort(1).values[:, 1]
    return {
        "left_index": li,
        "right_index": rj,
        "mahalanobis2": d2[li, rj],
        "separation_arcsec": sep[li, rj],
        "left_n_within": ok.sum(1).to(torch.int32),
        "right_n_within": ok.sum(0).to(torch.int32),
        "left_second_d2": second[li],
    }


_FIELDS = tuple(ReciprocalMatchResult.__dataclass_fields__)


def _assert_result(res: ReciprocalMatchResult, want: dict) -> None:
    for name in ("left_index", "right_index", "left_n_within", "right_n_within"):
        got = getattr(res, name)
        assert got.dtype == want[name].dtype, name
        assert torch.equal(got, want[name]), name
    for name in ("mahalanobis2", "separation_arcsec", "left_second_d2"):
        torch.testing.assert_close(
            getattr(res, name), want[name], rtol=1e-12, atol=1e-15, msg=name
        )


@pytest.mark.parametrize("region", ["field", "north", "south", "wrap"])
@pytest.mark.parametrize("epoch", ["right", 2000.0, None, "left"])
def test_matches_equal_a_dense_oracle(region: str, epoch) -> None:
    left, right, prior = _scene(5, region)
    kw = dict(epoch=epoch, max_radius_arcsec=2.0, gate_pvalue=1e-4)
    res = match_reciprocal_astrometric(
        left, right, motion_prior=prior, right_scale=1.2, floor_mas2=FLOOR, **kw
    )
    ok, d2, sep = _dense(
        left, right, radius=2.0, pvalue=1e-4, prior=prior, scale=1.2, floor=FLOOR,
        epoch=epoch,
    )  # fmt: skip
    want = _expected(ok, d2, sep)
    _assert_result(res, want)
    # The scene exercises what it is meant to: contested rows, and pairs across
    # RA = 0 or with longitudes far apart next to a pole.
    assert int(ok.sum()) > 20 and bool((ok.sum(1) > 1).any())
    if epoch is None:
        return
    li, rj = torch.nonzero(ok, as_tuple=True)
    dlon = (left.lon[li] - right.lon[rj]).abs()
    if region == "wrap":
        assert bool((dlon > 180.0).any())
    if region in ("north", "south"):
        assert bool((torch.minimum(dlon, 360.0 - dlon) > 0.5).any())
    # Rows without proper motion moved by the prior: max_radius_arcsec binds.
    assert bool(((d2 <= gate_k2(1e-4)) & (sep > 2.0)).any())


def _five_parameter(n: int, pos_mas: float, pm_mas_yr: float) -> Astrometry:
    cov = torch.full((n, 6, 6), math.nan, dtype=D)
    cov[:, :5, :5] = 0.0
    cov[:, 0, 0] = cov[:, 1, 1] = pos_mas**2
    cov[:, 2, 2] = cov[:, 3, 3] = cov[:, 4, 4] = pm_mas_yr**2
    return Astrometry(cov)


def _two_parameter(sigma_mas: torch.Tensor) -> Astrometry:
    cov = torch.full((len(sigma_mas), 6, 6), math.nan, dtype=D)
    cov[:, :2, :2] = torch.diag_embed(torch.stack((sigma_mas, sigma_mas), -1) ** 2)
    return Astrometry(cov)


def test_high_proper_motion_found_at_the_right_epochs_not_by_a_static_cap() -> None:
    # Gaia (2016.0) against 2MASS (per-row epochs, 1997.5 +- 0.5 yr): 300 mas/yr
    # over 18.5 yr is 5.55", beyond a 2" cap on the stored positions.
    g = torch.Generator().manual_seed(11)
    n_fast, n_slow = 60, 60
    n = n_fast + n_slow
    grid = torch.arange(n)
    lon = 210.0 + (grid % 11).to(D) * (30.0 / 3600.0)  # 30" apart: no confusion
    lat = -30.0 + (grid // 11).to(D) * (30.0 / 3600.0)
    speed = torch.cat((torch.full((n_fast,), 300.0), torch.full((n_slow,), 1.0))).to(D)
    angle = 2.0 * math.pi * torch.rand(n, generator=g, dtype=D)
    pm_e, pm_n = speed * torch.cos(angle), speed * torch.sin(angle)
    left = Catalog(
        lon=lon,
        lat=lat,
        epoch=2016.0,
        pm_lon_coslat_mas_yr=pm_e,
        pm_lat_mas_yr=pm_n,
        astrometry=_five_parameter(n, 0.05, 0.05),
    )
    t_det = 1997.5 + (torch.rand(n, generator=g, dtype=D) - 0.5)
    truth = CatalogState(
        lon=lon, lat=lat, epoch=2016.0, pm_lon_coslat_mas_yr=pm_e, pm_lat_mas_yr=pm_n
    ).propagate(t_det)
    sigma = torch.full((n,), 70.0, dtype=D)
    rlon, rlat = _draw(
        truth.lon, truth.lat, torch.diag_embed(torch.stack((sigma, sigma), -1) ** 2), g
    )
    perm = torch.randperm(n, generator=g)  # right row j detects left row perm[j]
    right = Catalog(
        lon=rlon[perm],
        lat=rlat[perm],
        epoch=t_det[perm],
        astrometry=_two_parameter(sigma),
    )

    res = match_reciprocal_astrometric(left, right, max_radius_arcsec=2.0)
    assert torch.equal(res.left_index, torch.arange(n))
    assert torch.equal(perm[res.right_index], res.left_index)
    assert float(res.separation_arcsec.max()) < 0.4
    # d^2 of true pairs is chi^2 with 2 dof: mean 2 (standard error 0.18 here).
    assert 1.4 < float(res.mahalanobis2.mean()) < 2.6
    assert bool((res.left_n_within == 1).all() and (res.right_n_within == 1).all())

    static = match_reciprocal_astrometric(
        left, right, epoch=None, max_radius_arcsec=2.0
    )
    assert torch.equal(static.left_index, torch.arange(n_fast, n))  # the slow ones only
    assert int(static.left_n_within[:n_fast].sum()) == 0


def _haversine_arcsec(lon1, lat1, lon2, lat2) -> torch.Tensor:
    p1, p2 = torch.deg2rad(lat1), torch.deg2rad(lat2)
    dl = torch.deg2rad(lon2 - lon1)
    h = (
        torch.sin(0.5 * (p2 - p1)) ** 2
        + torch.cos(p1) * torch.cos(p2) * torch.sin(0.5 * dl) ** 2
    )
    return 2.0 * torch.asin(torch.sqrt(h)) * ARCSEC_PER_RAD


def test_pairs_across_a_pole_and_across_ra_zero() -> None:
    # Left: across the north pole, across the south pole, across RA = 0, and
    # 36" from the pole (|lat| = 89.99) with longitudes 1 degree apart.
    llon = torch.tensor([10.0, 10.0, 359.99999, 0.0, 200.0], dtype=D)
    llat = torch.tensor([89.9999, -89.9999, 0.0, 89.99, -89.99], dtype=D)
    rlon = torch.tensor([0.00001, 190.0, 1.0, 190.0, 201.0], dtype=D)
    rlat = torch.tensor([0.0, 89.9999, 89.99, -89.9999, -89.99], dtype=D)
    left = Catalog(
        lon=llon,
        lat=llat,
        epoch=2016.0,
        astrometry=_two_parameter(torch.full((5,), 10.0, dtype=D)),
    )
    right = Catalog(
        lon=rlon,
        lat=rlat,
        epoch=2016.0,
        astrometry=_two_parameter(torch.full((5,), 300.0, dtype=D)),
    )
    res = match_reciprocal_astrometric(left, right, max_radius_arcsec=2.0)
    want_r = torch.tensor([1, 3, 0, 2, 4])
    assert torch.equal(res.left_index, torch.arange(5))
    assert torch.equal(res.right_index, want_r)
    sep = _haversine_arcsec(llon, llat, rlon[want_r], rlat[want_r])
    assert float(sep.min()) > 0.07 and float(sep.max()) < 1.0
    # 359.99999 deg is stored to ~3e-14 deg (1e-10 arcsec), hence the atol.
    torch.testing.assert_close(res.separation_arcsec, sep, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(
        res.mahalanobis2,
        (sep * 1000.0) ** 2 / (300.0**2 + 10.0**2),
        rtol=1e-6,
        atol=0.0,
    )


def _cluster(lon0: float, lat0: float, offsets_mas: list[tuple[float, float]]):
    off = torch.tensor(offsets_mas, dtype=D)
    n = len(off)
    return _offset(
        torch.full((n,), lon0, dtype=D),
        torch.full((n,), lat0, dtype=D),
        off[:, 0],
        off[:, 1],
    )


def _pairs(left_xy, right_xy, left_sigma: float, right_sigma: float):
    """Catalogues from per-cluster (lon0, lat0, offsets) lists, at one epoch."""

    def cat(groups, sigma):
        lon, lat = zip(*(_cluster(*grp) for grp in groups))
        lon, lat = torch.cat(lon), torch.cat(lat)
        return Catalog(
            lon=lon,
            lat=lat,
            epoch=2016.0,
            astrometry=_two_parameter(torch.full(lon.shape, sigma, dtype=D)),
        )

    return cat(left_xy, left_sigma), cat(right_xy, right_sigma)


def test_contested_rows_report_counts_and_the_second_best() -> None:
    # Circular errors, 50 mas left and 100 mas right: d^2 = (sep / mas)^2 / 12500.
    left, right = _pairs(
        [
            (150.00, 2.0, [(0.0, 0.0)]),  # L0
            (150.01, 2.0, [(0.0, 0.0), (0.0, 300.0)]),  # L1, L2
            (150.02, 2.0, [(0.0, 0.0), (0.0, 120.0)]),  # L3, L4
        ],
        [
            (150.00, 2.0, [(100.0, 0.0), (0.0, 250.0)]),  # R0, R1
            (150.01, 2.0, [(0.0, 100.0)]),  # R2
            (150.02, 2.0, [(0.0, 100.0), (0.0, -300.0)]),  # R3, R4
        ],
        50.0,
        100.0,
    )
    res = match_reciprocal_astrometric(left, right, max_radius_arcsec=2.0)
    # L0 has two admitted pairs and takes the nearer. R2 has two and takes L1;
    # L2 is left without a match. L4 and R3 are each other's best, so L3 and R4
    # stay unmatched although they would pair: no second round.
    assert res.left_index.tolist() == [0, 1, 4]
    assert res.right_index.tolist() == [0, 2, 3]
    assert res.left_n_within.tolist() == [2, 1, 1, 2, 2]
    assert res.right_n_within.tolist() == [1, 1, 2, 2, 2]
    s = 50.0**2 + 100.0**2
    torch.testing.assert_close(
        res.mahalanobis2,
        torch.tensor([100.0**2, 100.0**2, 20.0**2], dtype=D) / s,
        rtol=1e-6,
        atol=0.0,
    )
    torch.testing.assert_close(
        res.left_second_d2,
        torch.tensor([250.0**2, math.inf, 420.0**2], dtype=D) / s,
        rtol=1e-6,
        atol=0.0,
    )


def test_exact_ties_go_to_the_lowest_index() -> None:
    # Duplicated rows give bitwise equal d^2.
    # A: left 0 against identical right rows 1 and 3.
    # B: identical left rows 1 and 3 against right row 4.
    # C: identical left rows 2 and 4 against identical right rows 0 and 2.
    a, b, c = (150.00, 2.0), (150.01, 2.0), (150.02, 2.0)
    left, right = _pairs(
        [
            (*a, [(0.0, 0.0)]),
            (*b, [(0.0, 0.0)]),
            (*c, [(0.0, 0.0)]),
            (*b, [(0.0, 0.0)]),
            (*c, [(0.0, 0.0)]),
        ],
        [
            (*c, [(80.0, 0.0)]),
            (*a, [(0.0, 90.0)]),
            (*c, [(80.0, 0.0)]),
            (*a, [(0.0, 90.0)]),
            (*b, [(60.0, 60.0)]),
        ],
        50.0,
        100.0,
    )
    res = match_reciprocal_astrometric(left, right, max_radius_arcsec=2.0)
    assert res.left_index.tolist() == [0, 1, 2]
    assert res.right_index.tolist() == [1, 4, 0]
    assert res.left_n_within.tolist() == [2, 1, 2, 1, 2]
    assert res.right_n_within.tolist() == [2, 1, 2, 1, 2]
    # The runner-up of a tie is as near as the match.
    assert torch.equal(res.left_second_d2[[0, 2]], res.mahalanobis2[[0, 2]])
    assert res.left_second_d2[1] == math.inf


def test_results_do_not_depend_on_batching_or_row_order() -> None:
    # Decisions are identical; values agree to rounding (vectorised kernels may
    # round the last bit differently with an element's place in a batch).
    left, right, prior = _scene(9, "field")
    kw = dict(max_radius_arcsec=2.0, motion_prior=prior)
    ref = match_reciprocal_astrometric(left, right, **kw)
    for max_pairs in (3, 64):
        res = match_reciprocal_astrometric(left, right, max_pairs=max_pairs, **kw)
        _assert_result(res, {name: getattr(ref, name) for name in _FIELDS})
    g = torch.Generator().manual_seed(4)
    pl, pr = (
        torch.randperm(len(left), generator=g),
        torch.randperm(len(right), generator=g),
    )
    res = match_reciprocal_astrometric(left.take(pl), right.take(pr), **kw)
    back = torch.argsort(pl[res.left_index])
    assert torch.equal(pl[res.left_index][back], ref.left_index)
    assert torch.equal(pr[res.right_index][back], ref.right_index)
    for name in ("mahalanobis2", "separation_arcsec", "left_second_d2"):
        got = getattr(res, name)[back]
        torch.testing.assert_close(got, getattr(ref, name), rtol=1e-12, atol=1e-15)
    assert torch.equal(res.left_n_within, ref.left_n_within[pl])
    assert torch.equal(res.right_n_within, ref.right_n_within[pr])


def test_empty_catalogues_give_empty_results() -> None:
    def cat(n: int, epoch) -> Catalog:
        lon = torch.full((n,), 10.0, dtype=D)
        return Catalog(
            lon=lon,
            lat=torch.zeros(n, dtype=D),
            epoch=epoch,
            astrometry=_two_parameter(torch.full((n,), 100.0, dtype=D)),
        )

    for nl, nr, epoch in (
        (0, 3, 2016.0),
        (3, 0, 2016.0),
        (0, 0, 2016.0),
        (3, 0, torch.empty(0, dtype=D)),
    ):
        res = match_reciprocal_astrometric(
            cat(nl, 2016.0), cat(nr, epoch), max_radius_arcsec=1.0
        )
        assert res.left_index.shape == res.right_index.shape == (0,)
        assert res.left_index.dtype == res.right_index.dtype == torch.int64
        assert (
            res.mahalanobis2.dtype
            == res.separation_arcsec.dtype
            == res.left_second_d2.dtype
            == D
        )
        assert torch.equal(res.left_n_within, torch.zeros(nl, dtype=torch.int32))
        assert torch.equal(res.right_n_within, torch.zeros(nr, dtype=torch.int32))


def test_fails_closed_and_validates_arguments() -> None:
    left, right, _ = _scene(2, "field", n=20, n_bg=5, n_crowd=2)
    bare = Catalog(lon=left.lon, lat=left.lat, epoch=2016.0)
    for a, b in (
        (bare, right),
        (left, Catalog(lon=right.lon, lat=right.lat, epoch=2000.0)),
    ):
        with pytest.raises(ValueError, match="astrometry"):
            match_reciprocal_astrometric(a, b, max_radius_arcsec=2.0)
    cases = [
        *({"max_radius_arcsec": bad} for bad in (0.0, -1.0, math.inf, math.nan)),
        *({"gate_pvalue": bad} for bad in (0.0, 1.0, math.nan)),
        *({"right_scale": bad} for bad in (0.0, -1.0, math.inf, math.nan)),
        *({"max_pairs": bad} for bad in (0, -3, True, 2.5)),
        *(
            {"floor_mas2": bad}
            for bad in (
                torch.eye(3, dtype=D),
                torch.full((2, 2), math.nan, dtype=D),
                torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=D),
            )
        ),
    ]
    for case in cases:
        kw = {"max_radius_arcsec": 2.0, **case}
        name = next(iter(case))
        with pytest.raises(ValueError, match=name):
            match_reciprocal_astrometric(left, right, **kw)
    # Rows without proper motion do not change epoch without a motion prior:
    # the left catalogue's two-parameter rows, the right catalogue's rows.
    for epoch in ("right", 2000.0):
        with pytest.raises(ValueError, match="without proper motion"):
            match_reciprocal_astrometric(
                left, right, epoch=epoch, max_radius_arcsec=2.0
            )
    with pytest.raises(ValueError, match="per-row epochs"):
        match_reciprocal_astrometric(right, left, epoch="left", max_radius_arcsec=2.0)
