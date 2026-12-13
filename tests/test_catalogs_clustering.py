"""Angular pair counts, correlations and clustering redshifts (torchsky.catalogs.clustering).

Pair counts are checked against a brute-force all-pairs oracle on unit vectors;
estimators against their closed forms on those counts; the clustering redshift
on a toy sky where the unknown sample's slice fractions are known.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from torchsky.catalogs import (
    angular_auto_correlation,
    angular_cross_correlation,
    angular_pair_counts,
    clustering_redshift,
)


def _sky(n, rng, ra0=150.0, dec0=2.0, size=0.5):
    ra = ra0 + rng.uniform(0, size, n) / math.cos(math.radians(dec0))
    dec = dec0 + rng.uniform(0, size, n)
    return torch.tensor(ra), torch.tensor(dec)


def _sep_arcsec(ra1, dec1, ra2, dec2):
    def unit(ra, dec):
        ra, dec = np.radians(ra), np.radians(dec)
        return np.stack(
            [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1
        )

    a, b = unit(ra1.numpy(), dec1.numpy()), unit(ra2.numpy(), dec2.numpy())
    cross = np.linalg.norm(np.cross(a[:, None], b[None]), axis=-1)
    dot = a @ b.T
    return np.degrees(np.arctan2(cross, dot)) * 3600.0


def _brute(
    ra1, dec1, ra2, dec2, edges, w1, w2, r1=None, r2=None, nr=1, same=False, p=0.0
):
    sep = _sep_arcsec(ra1, dec1, ra2, dec2)
    out = np.zeros((nr, nr, len(edges) - 1))
    for i in range(sep.shape[0]):
        for j in range(sep.shape[1]):
            if same and i == j:
                continue
            s = sep[i, j]
            if not edges[0] <= s < edges[-1]:
                continue
            k = np.searchsorted(edges, s, side="right") - 1
            pw = w1[i] * w2[j] * ((s / edges[0]) ** -p if p else 1.0)
            out[0 if r1 is None else r1[i], 0 if r2 is None else r2[j], k] += pw
    return out if r1 is not None else out[0, 0]


def _region(ra, dec):
    """Four quadrants of the test square."""
    return ((ra > ra.median()).long() * 2 + (dec > dec.median()).long()).reshape(-1)


def _quad(ra0=150.0, dec0=2.0, size=0.5):
    cut_ra = ra0 + 0.5 * size / math.cos(math.radians(dec0))

    def f(ra, dec):
        return (ra > cut_ra).long() * 2 + (dec > dec0 + 0.5 * size).long()

    return f


def test_pair_counts_match_the_brute_force_oracle():
    rng = np.random.default_rng(0)
    ra1, dec1 = _sky(120, rng)
    ra2, dec2 = _sky(150, rng)
    w1, w2 = rng.uniform(0.2, 2, 120), rng.uniform(0.2, 2, 150)
    edges = np.array([5.0, 60.0, 200.0, 600.0])
    got = angular_pair_counts(ra1, dec1, ra2, dec2, edges, left_weight=torch.tensor(w1),
                              right_weight=torch.tensor(w2), chunk_size=17)  # fmt: skip
    np.testing.assert_allclose(
        got.numpy(), _brute(ra1, dec1, ra2, dec2, edges, w1, w2), rtol=1e-12
    )
    # separation weighting and the self sample (ordered pairs, no i == j)
    got = angular_pair_counts(ra1, dec1, ra1, dec1, edges, left_weight=torch.tensor(w1),
                              right_weight=torch.tensor(w1), same=True, separation_power=1.0)  # fmt: skip
    ref = _brute(ra1, dec1, ra1, dec1, edges, w1, w1, same=True, p=1.0)
    np.testing.assert_allclose(got.numpy(), ref, rtol=1e-12)
    # regions: counts per (left region, right region)
    f = _quad()
    got = angular_pair_counts(ra1, dec1, ra2, dec2, edges, region_of=f, n_regions=4)
    ref = _brute(ra1, dec1, ra2, dec2, edges, np.ones(120), np.ones(150),
                 f(ra1, dec1).numpy(), f(ra2, dec2).numpy(), nr=4)  # fmt: skip
    assert got.shape == (4, 4, 3)
    np.testing.assert_allclose(got.numpy(), ref)


def test_pair_counts_carry_gradients_to_the_weights_and_fail_closed():
    rng = np.random.default_rng(1)
    ra, dec = _sky(80, rng)
    w = torch.ones(80, dtype=torch.float64, requires_grad=True)
    c = angular_pair_counts(ra, dec, ra, dec, [10.0, 300.0], left_weight=w, right_weight=w.detach(),
                            same=True)  # fmt: skip
    c.sum().backward()
    # d/dw_i of sum_j w_i w_j over neighbours = number of neighbours of i
    n_nb = (
        angular_pair_counts(ra, dec, ra, dec, [10.0, 300.0], same=True, region_of=None)
        .sum()
        .item()
    )
    assert w.grad.sum().item() == pytest.approx(n_nb)
    with pytest.raises(ValueError, match="increasing"):
        angular_pair_counts(ra, dec, ra, dec, [10.0, 5.0])
    with pytest.raises(ValueError, match="identical"):
        angular_pair_counts(ra, dec, ra + 0.1, dec, [1.0, 5.0], same=True)
    with pytest.raises(ValueError, match="edges\\[0\\] > 0"):
        angular_pair_counts(ra, dec, ra, dec, [0.0, 5.0], separation_power=1.0)
    with pytest.raises(ValueError, match="n_regions"):
        angular_pair_counts(ra, dec, ra, dec, [1.0, 5.0], region_of=_quad())
    with pytest.raises(ValueError, match="one entry per row"):
        angular_pair_counts(ra, dec, ra, dec, [1.0, 5.0], left_weight=torch.ones(3))


def test_estimators_follow_their_closed_forms_and_jackknife_drops_whole_regions():
    rng = np.random.default_rng(2)
    d1 = _sky(150, rng)
    d2 = _sky(200, rng)
    r2 = _sky(600, rng)
    edges = [20.0, 120.0, 400.0]
    ones = lambda n: np.ones(n)  # noqa: E731
    dd = _brute(*d1, *d2, np.array(edges), ones(150), ones(200))
    dr = _brute(*d1, *r2, np.array(edges), ones(150), ones(600))
    x = angular_cross_correlation(*d1, *d2, *r2, edges)
    np.testing.assert_allclose(x.w.numpy(), dd / dr * 600 / 200 - 1, rtol=1e-12)
    a = angular_auto_correlation(*d2, *r2, edges)
    dd2 = _brute(*d2, *d2, np.array(edges), ones(200), ones(200), same=True)
    dr2 = _brute(*d2, *r2, np.array(edges), ones(200), ones(600))
    rr2 = _brute(*r2, *r2, np.array(edges), ones(600), ones(600), same=True)
    rrn = rr2 / (600 * 599)
    ls = (dd2 / (200 * 199) - 2 * dr2 / (200 * 600) + rrn) / rrn
    np.testing.assert_allclose(a.w.numpy(), ls, rtol=1e-12)
    # leave-one-region-out: identical to recomputing without the region's points
    f = _quad()
    xj = angular_cross_correlation(*d1, *d2, *r2, edges, region_of=f, n_regions=4)
    np.testing.assert_allclose(xj.w.numpy(), x.w.numpy(), rtol=1e-12)
    for k in range(4):
        keep = [f(*s) != k for s in (d1, d2, r2)]
        sub = [(s[0][m], s[1][m]) for s, m in zip((d1, d2, r2), keep)]
        ref = angular_cross_correlation(*sub[0], *sub[1], *sub[2], edges)
        np.testing.assert_allclose(xj.jackknife[k].numpy(), ref.w.numpy(), rtol=1e-10)
    aj = angular_auto_correlation(*d2, *r2, edges, region_of=f, n_regions=4)
    k = 2
    sub = [(s[0][f(*s) != k], s[1][f(*s) != k]) for s in (d2, r2)]
    ref = angular_auto_correlation(*sub[0], *sub[1], edges)
    np.testing.assert_allclose(aj.jackknife[k].numpy(), ref.w.numpy(), rtol=1e-10)
    assert aj.covariance.shape == (2, 2)


def _toy_sky(rng, fractions, n_unknown=6000, n_ref=400, n_centres=40, sigma=40.0):
    """Independent clustered slices on a 1 deg square: each slice has its own
    cluster centres; half of every sample sits in its slice's clusters."""
    size, ra0, dec0 = 1.0, 150.0, 2.0
    cosd = math.cos(math.radians(dec0))

    def draw(n, centres):
        ra = ra0 + rng.uniform(0, size, n) / cosd
        dec = dec0 + rng.uniform(0, size, n)
        c = rng.random(n) < 0.5
        pick = centres[rng.integers(0, len(centres), int(c.sum()))]
        ra[c] = pick[:, 0] + rng.normal(0, sigma / 3600, int(c.sum())) / cosd
        dec[c] = pick[:, 1] + rng.normal(0, sigma / 3600, int(c.sum()))
        inside = (
            (ra > ra0) & (ra < ra0 + size / cosd) & (dec > dec0) & (dec < dec0 + size)
        )
        return ra[inside], dec[inside]

    slices = [
        np.c_[
            ra0 + rng.uniform(0, size, n_centres) / cosd,
            dec0 + rng.uniform(0, size, n_centres),
        ]
        for _ in fractions
    ]
    ref, unk = [], []
    for k, centres in enumerate(slices):
        ra, dec = draw(n_ref, centres)
        ref.append((ra, dec, np.full(ra.size, 0.25 + 0.5 * k)))
        ra, dec = draw(int(n_unknown * fractions[k]), centres)
        unk.append((ra, dec))
    rr = np.concatenate([r[0] for r in ref]), np.concatenate([r[1] for r in ref])
    rz = np.concatenate([r[2] for r in ref])
    ur = np.concatenate([u[0] for u in unk]), np.concatenate([u[1] for u in unk])
    rand = (
        ra0 + rng.uniform(0, size, 30000) / cosd,
        dec0 + rng.uniform(0, size, 30000),
    )
    t = lambda a: torch.tensor(a)  # noqa: E731
    return (t(ur[0]), t(ur[1])), (t(rand[0]), t(rand[1])), (t(rr[0]), t(rr[1]), t(rz))


def test_clustering_redshift_recovers_the_slice_fractions_of_a_toy_sky():
    rng = np.random.default_rng(3)
    fractions = np.array([0.15, 0.6, 0.25])
    unk, rand, ref = _toy_sky(rng, fractions)
    res = clustering_redshift(
        *unk, *rand, *ref, [0.0, 0.5, 1.0, 1.5], (10.0, 200.0),
        reference_randoms_lon_deg=rand[0], reference_randoms_lat_deg=rand[1],
        region_of=_quad(150.0, 2.0, 1.0), n_regions=4,
    )  # fmt: skip
    est = (res.amplitude / res.amplitude.sum()).numpy()
    np.testing.assert_allclose(est, fractions, atol=0.06)
    assert res.w_rr is not None and bool((res.w_rr > 0).all())
    assert res.jackknife.shape == (4, 3) and res.covariance.shape == (3, 3)
    # without reference randoms the amplitude is w_ur
    raw = clustering_redshift(*unk, *rand, *ref, [0.0, 0.5, 1.0, 1.5], (10.0, 200.0))
    assert raw.w_rr is None
    torch.testing.assert_close(raw.amplitude, raw.w_ur)
    torch.testing.assert_close(raw.w_ur, res.w_ur)
    with pytest.raises(ValueError, match="empty"):
        clustering_redshift(*unk, *rand, *ref, [0.0, 0.5, 1.0, 1.5, 9.0], (10.0, 200.0))
    with pytest.raises(ValueError, match="0 < min < max"):
        clustering_redshift(*unk, *rand, *ref, [0.0, 1.5], (200.0, 10.0))


def test_labelled_pair_counts_split_the_unlabelled_counts_by_sample():
    rng = np.random.default_rng(4)
    ra1, dec1 = _sky(90, rng)
    ra2, dec2 = _sky(110, rng)
    edges = [5.0, 80.0, 400.0]
    a, b = torch.tensor(rng.integers(0, 3, 90)), torch.tensor(rng.integers(0, 2, 110))
    f = _quad()
    got = angular_pair_counts(ra1, dec1, ra2, dec2, edges, region_of=f, n_regions=4,
                              left_label=a, n_left_labels=3, right_label=b,
                              n_right_labels=2, chunk_size=7)  # fmt: skip
    assert got.shape == (3, 2, 4, 4, 2)
    for i in range(3):
        for j in range(2):
            ref = angular_pair_counts(ra1[a == i], dec1[a == i], ra2[b == j], dec2[b == j],
                                      edges, region_of=f, n_regions=4)  # fmt: skip
            torch.testing.assert_close(got[i, j], ref, rtol=1e-12, atol=0)
    one = angular_pair_counts(
        ra1, dec1, ra2, dec2, edges, right_label=b, n_right_labels=2
    )
    assert one.shape == (2, 2)
    torch.testing.assert_close(
        one.sum(0), angular_pair_counts(ra1, dec1, ra2, dec2, edges)
    )
    with pytest.raises(ValueError, match="n_right_labels"):
        angular_pair_counts(ra1, dec1, ra2, dec2, edges, right_label=b)
    with pytest.raises(ValueError, match="lie in"):
        angular_pair_counts(
            ra1, dec1, ra2, dec2, edges, right_label=b, n_right_labels=1
        )
    with pytest.raises(ValueError, match="one integer per row"):
        angular_pair_counts(ra1, dec1, ra2, dec2, edges, left_label=b, n_left_labels=2)


def test_clustering_redshift_bins_match_separate_calls_on_each_bin():
    rng = np.random.default_rng(5)
    unk, rand, ref = _toy_sky(rng, np.array([0.3, 0.4, 0.3]), n_unknown=3000)
    lab = torch.tensor(rng.integers(0, 2, unk[0].numel()))
    w = torch.tensor(rng.uniform(0.5, 1.5, unk[0].numel()), requires_grad=True)
    kw = {"region_of": _quad(150.0, 2.0, 1.0), "n_regions": 4,
          "reference_randoms_lon_deg": rand[0], "reference_randoms_lat_deg": rand[1]}  # fmt: skip
    z_edges = [0.0, 0.5, 1.0, 1.5]
    both = clustering_redshift(*unk, *rand, *ref, z_edges, (10.0, 200.0), unknown_weight=w,
                               unknown_label=lab, n_unknown_labels=2, chunk_size=64, **kw)  # fmt: skip
    assert both.amplitude.shape == (2, 3) and both.jackknife.shape == (4, 2, 3)
    assert both.covariance.shape == (6, 6)
    for s in range(2):
        m = lab == s
        one = clustering_redshift(unk[0][m], unk[1][m], *rand, *ref, z_edges, (10.0, 200.0),
                                  unknown_weight=w.detach()[m], **kw)  # fmt: skip
        torch.testing.assert_close(
            both.w_ur[s].detach(), one.w_ur, rtol=1e-10, atol=1e-12
        )
        torch.testing.assert_close(
            both.amplitude[s].detach(), one.amplitude, rtol=1e-10, atol=1e-12
        )
        torch.testing.assert_close(
            both.jackknife[:, s].detach(), one.jackknife, rtol=1e-10, atol=1e-12
        )
    both.amplitude.sum().backward()
    assert w.grad is not None and bool(torch.isfinite(w.grad).all())
    with pytest.raises(ValueError, match="nonzero total weight"):
        clustering_redshift(*unk, *rand, *ref, z_edges, (10.0, 200.0),
                            unknown_label=torch.zeros_like(lab), n_unknown_labels=2)  # fmt: skip
    # reference rows outside z_edges are ignored
    far = (torch.cat([ref[0], ref[0][:5]]), torch.cat([ref[1], ref[1][:5]]),
           torch.cat([ref[2], torch.full((5,), 7.0, dtype=torch.float64)]))  # fmt: skip
    a = clustering_redshift(*unk, *rand, *ref, z_edges, (10.0, 200.0))
    b = clustering_redshift(*unk, *rand, *far, z_edges, (10.0, 200.0))
    torch.testing.assert_close(a.w_ur, b.w_ur)
