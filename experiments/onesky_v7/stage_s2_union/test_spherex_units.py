"""Fit units cut from whole SPHEREx frames (spherex_units.py): the ePSF renderer, the per-atom pixel cells
and the exact marginalisation of the neighbours, on synthetic frames."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pair_system as ps  # noqa: E402
import spherex_units as su  # noqa: E402
from psf_models import enforce_subpixel_flux_conservation  # noqa: E402

OV = 5
SIG_PSF = 0.8  # native pixels


def _zones(sig=SIG_PSF, M=61, n=(2, 2), size=(60, 60)):
    """Gaussian ePSF tables (sampled at pitch 1/O, centre sample at the middle) on a grid of zones."""
    ax = (np.arange(M) - (M - 1) / 2) / OV
    g = np.exp(-0.5 * (ax[:, None] ** 2 + ax[None, :] ** 2) / sig**2)
    t = enforce_subpixel_flux_conservation(g, OV, 1.0)
    xs = (np.arange(n[0]) + 0.5) * size[1] / n[0]
    ys = (np.arange(n[1]) + 0.5) * size[0] / n[1]
    X, Y = np.meshgrid(xs, ys)
    return su.EPSFZones(
        x=X.ravel(), y=Y.ravel(), table=np.repeat(t[None], X.size, 0), osamp=OV
    )


def _gauss_stamp(px, py, x0, y0, S, var):
    """A unit-flux 2-D Gaussian of covariance `var` sampled at pixel centres (the pixel-integrated ePSF is
    the sampled function)."""
    yy, xx = np.mgrid[0:S, 0:S]
    d = np.stack([xx + x0 - px, yy + y0 - py], -1)
    iv = np.linalg.inv(var)
    q = np.einsum("...i,ij,...j->...", d, iv, d)
    return np.exp(-0.5 * q) / (2 * math.pi * math.sqrt(np.linalg.det(var)))


def test_renderer_is_exact_for_points_and_gaussians():
    rend = su.StampRenderer(_zones(), max_sigma_pix=1.5)
    rng = np.random.default_rng(0)
    n, S = 12, 13
    px = rng.uniform(20, 21, n)
    py = rng.uniform(30, 31, n)
    A = rng.normal(0, 0.3, (n, 2, 2))
    cov = np.einsum("nij,nkj->nik", A, A)
    cov[:4] = 0.0  # points
    x0 = np.full(n, 14)
    y0 = np.full(n, 24)
    st = rend.render(np.zeros(n, int), px, py, cov, x0, y0, S).numpy()
    for i in range(n):
        ref = _gauss_stamp(
            px[i], py[i], x0[i], y0[i], S, SIG_PSF**2 * np.eye(2) + cov[i]
        )
        assert np.abs(st[i] - ref).max() < 2e-5 * ref.max(), i
    # flux conservation at every sub-pixel position (to the support cut)
    assert np.allclose(st[:4].sum((1, 2)), 1.0, atol=1e-9)
    # the size buckets give the same stamps as one renderer large enough for all
    sized = su.SizedRenderer(_zones(), (0.1, 0.5, 1.5))
    st2 = sized.render(np.zeros(n, int), px, py, cov, x0, y0, S).numpy()
    assert np.abs(st2 - st).max() < 1e-6 * st.max()
    # each source rendered once on its own grid and cut for any window gives the same stamp
    own = sized.own_stamps(np.zeros(n, int), px, py, cov)
    for ox, oy in ((14, 24), (17, 22), (25, 33), (5, 40)):
        direct = sized.render(
            np.zeros(n, int), px, py, cov, np.full(n, ox), np.full(n, oy), S
        )
        cut = own.gather(np.arange(n), np.full(n, ox), np.full(n, oy), S)
        assert torch.equal(cut, direct) or float((cut - direct).abs().max()) < 1e-15
    with pytest.raises(ValueError, match="max_sigma_pix"):
        rend.render(
            np.zeros(1, int), px[:1], py[:1], 9.0 * np.eye(2)[None], x0[:1], y0[:1], S
        )


def test_cells_partition_the_pixels():
    """Every pixel within h of an atom (Chebyshev, from its nearest pixel) belongs to exactly one cell: the
    nearest atom whose box holds it, ties to the lower index; pixels off the frame belong to none."""
    rng = np.random.default_rng(3)
    H, W, h = 50, 70, 4
    rx, ry = rng.uniform(-3, W + 2, 80), rng.uniform(-3, H + 2, 80)
    far = (np.abs(rx - 21) > 12) | (np.abs(ry - 30) > 10)  # leave the pair below alone
    rx, ry = rx[far][:40], ry[far][:40]
    px = np.concatenate([rx, [20.0, 22.0]])
    py = np.concatenate([ry, [30.0, 30.0]])
    x0, y0, own = su.assign_cells(px, py, h, (H, W))
    S = 2 * h + 1
    count = np.zeros((H, W), int)
    for i in range(px.size):
        yy, xx = np.nonzero(own[i])
        count[yy + y0[i], xx + x0[i]] += 1
        assert np.all(
            (yy + y0[i] >= 0) & (yy + y0[i] < H) & (xx + x0[i] >= 0) & (xx + x0[i] < W)
        )
    cx, cy = np.rint(px).astype(int), np.rint(py).astype(int)
    for y in range(H):
        for x in range(W):
            inbox = np.flatnonzero((np.abs(cx - x) <= h) & (np.abs(cy - y) <= h))
            if inbox.size == 0:
                assert count[y, x] == 0
                continue
            assert count[y, x] == 1
            d2 = (px[inbox] - x) ** 2 + (py[inbox] - y) ** 2
            best = inbox[np.flatnonzero(d2 == d2.min())[0]]
            assert own[best, y - y0[best], x - x0[best]]
    # two atoms 2 px apart split the pixels between them at the bisector (x = 21 is a tie: the lower index)
    a, b = 40, 41
    assert own[a, :, : 21 - x0[a] + 1].sum() == own[a].sum() == S * (21 - x0[a] + 1)
    assert own[b].sum() == S * (x0[b] + S - 1 - 21)


class _AffineWCS:
    """Pixels = p0 + J r (r in arcsec east, north)."""

    def __init__(self, p0, J):
        self.p0, self.J = np.asarray(p0, float), np.asarray(J, float)

    def sky_to_pixel_and_jacobian(self, r):
        r = np.asarray(r, float)
        return self.p0 + r @ self.J.T, np.repeat(self.J[None], r.shape[0], 0)


def _scene_frame(seed=0, noise=1.0, H=60, W=60):
    """A synthetic frame: kept atoms (two blended, one alone, one extended), neighbours with priors (one
    unconstrained), a constant background; pixels in MJy/sr with flux units as the fit's."""
    rng = np.random.default_rng(seed)
    J = np.array([[1 / 6.15, 0.0], [0.0, 1 / 6.15]])  # px per arcsec (6.15"/px)
    wcs = _AffineWCS([30.0, 30.0], J)
    pos_px = np.array(
        [[20.2, 20.7], [22.6, 21.1], [40.3, 35.8], [12.4, 44.9],  # kept
         [23.9, 18.2], [26.1, 24.0], [38.0, 38.6], [17.0, 21.5], [41.7, 33.2], [14.9, 46.8]]  # neighbours
    )  # fmt: skip
    pos = (pos_px - 30.0) * 6.15
    cov = np.zeros((10, 2, 2))
    cov[3] = np.diag([4.0, 9.0])  # arcsec^2: 0.33 x 0.49 px sigma
    is_point = np.ones(10, bool)
    is_point[3] = False
    kept = np.array([0, 1, 2, 3])
    true = rng.uniform(200, 600, 10) * 6.15**2  # MJy/sr arcsec^2
    zones = _zones(size=(H, W))
    rend = su.StampRenderer(zones, max_sigma_pix=2.0)
    fac = 1 / 6.15**2
    img = np.full((H, W), 3.0)
    C_det = np.einsum("ij,njk,lk->nil", J, cov, J)
    st = rend.render(zones.nearest(pos_px[:, 0], pos_px[:, 1]), pos_px[:, 0], pos_px[:, 1], C_det,
                     np.zeros(10, int), np.zeros(10, int), max(H, W)).numpy()[:, :H, :W]  # fmt: skip
    img += np.einsum("n,nyx->yx", true * fac, st)
    img += rng.normal(0, noise, (H, W))
    mask = np.ones((H, W), bool)
    mask[21, 19] = False  # a flagged pixel in the blend
    prior_mean = true * rng.normal(1.0, 0.05, 10)
    prior_sd = 0.1 * true
    prior_sd[8] = np.inf  # no photometry: free

    def prior(idx, lam):
        return prior_mean[idx], prior_sd[idx] ** 2

    frame = su.FrameData(
        name="synthetic", y=img, mask=mask, var0=noise**2, wcs=wcs,
        lam_um=lambda x, y: (1.0 + 0.01 * np.asarray(x), 0.025 + 0.0 * np.asarray(y)), zones=zones,
    )  # fmt: skip
    return dict(frame=frame, pos=pos, cov=cov, is_point=is_point, kept=kept, prior=prior, true=true,
                prior_mean=prior_mean, prior_var=prior_sd**2, rend=rend, J=J)  # fmt: skip


@pytest.mark.parametrize(
    "kappa, n_eff, atoms",
    [
        (0.0, 1.0, [[0, 1], [0, 1], [2], [3]]),
        (0.3, 1.0, None),
        (0.3, 400.0, None),
        (math.inf, 1.0, [[0], [1], [2], [3]]),
    ],
)
def test_units_are_the_exact_marginal_likelihood(kappa, n_eff, atoms):
    """Each unit's ||L f - y||^2 plus its cell's share of chi2_free equals the generalised least-squares chi2
    of the cell's pixels with the other sources marginalised (Sigma = s2 I + A_d V A_d^T), the background and
    the free neighbour profiled. Another fitted atom is fitted jointly where its prior error would bias the
    owner beyond kappa of its full-depth error (n_eff visits), else marginalised with its prior; a source
    that is not fitted but fails that test is reported for promotion."""
    sc = _scene_frame()
    units, stats = su.frame_units(
        sc["frame"], 0, sc["pos"], sc["cov"], sc["is_point"], sc["kept"], sc["prior"],
        kappa=kappa, n_eff=n_eff,
    )  # fmt: skip
    assert [u["cell"] for u in units] == [0, 1, 2, 3]
    if atoms is not None:
        assert [sorted(u["atoms"].tolist()) for u in units] == atoms
    fr, rend = sc["frame"], sc["rend"]
    pp = (sc["pos"] / 6.15) + 30.0
    kept = sc["kept"]
    x0, y0, own = su.assign_cells(pp[kept, 0], pp[kept, 1], 4, fr.y.shape)
    C_det = np.einsum("ij,njk,lk->nil", sc["J"], sc["cov"], sc["J"])
    src = np.arange(10)  # every source: the ones that miss a cell render to zero there
    pv, pm = sc["prior_var"], sc["prior_mean"]
    rng = np.random.default_rng(1)
    chi2_free, promote, n_joint = 0.0, set(), 0
    for c, u in enumerate(units):
        S = own.shape[1]
        yy, xx = np.mgrid[y0[c] : y0[c] + S, x0[c] : x0[c] + S]
        ok = own[c] & fr.mask[np.clip(yy, 0, 59), np.clip(xx, 0, 59)]
        st = rend.render(fr.zones.nearest(pp[src, 0], pp[src, 1]), pp[:, 0], pp[:, 1], C_det,
                         np.full(10, x0[c]), np.full(10, y0[c]), S).numpy()  # fmt: skip
        A = st.reshape(10, -1).T[ok.ravel()] / 6.15**2
        y = fr.y[yy[ok], xx[ok]]
        a_o = A[:, kept[c]]
        tol = kappa * math.sqrt(fr.var0) * np.linalg.norm(a_o)
        bias = np.sqrt(np.where(np.isfinite(pv), pv, 0.0) * n_eff) * np.abs(a_o @ A)
        fit = [k for k in kept if k == kept[c] or (np.any(A[:, k]) and bias[k] > tol)]
        oth = np.array([i for i in src if i not in fit])
        promote |= {
            int(i)
            for i in oth
            if i not in kept and np.isfinite(pv[i]) and bias[i] > tol
        }
        assert sorted(fit) == sorted(kept[u["atoms"]].tolist())
        n_joint += len(fit) - 1
        Ak, Ad = A[:, fit], A[:, oth]
        v = pv[oth]
        fin = np.isfinite(v)
        Si = np.linalg.inv(
            fr.var0 * np.eye(ok.sum()) + (Ad[:, fin] * v[fin]) @ Ad[:, fin].T
        )
        yr = y - Ad[:, fin] @ pm[oth][fin]
        F = np.concatenate([np.ones((ok.sum(), 1)), Ad[:, ~fin]], 1)
        cf = _window_chi2_free(yr, Ak, F, Si)
        chi2_free += cf
        # each unit keeps its cell's residual chi2 and degrees of freedom
        assert u["chi2"] == pytest.approx(cf, rel=1e-9), c
        assert u["dof"] == ok.sum() - np.linalg.matrix_rank(F) - len(fit), c
        order = [fit.index(k) for k in kept[u["atoms"]]]
        for _ in range(3):
            fk = sc["true"][fit] * rng.uniform(0.7, 1.3, len(fit))
            r = yr - Ak @ fk
            # a free neighbour may miss the cell: pinv
            beta = np.linalg.pinv(F.T @ Si @ F) @ (F.T @ Si @ r)
            chi2_ref = float((r - F @ beta) @ Si @ (r - F @ beta))
            chi2_u = float(np.sum((u["L"] @ fk[order] - u["y"]) ** 2))
            assert chi2_u + cf == pytest.approx(chi2_ref, rel=1e-9), c
        # the fitted fluxes come back within their errors
        f_hat = np.linalg.lstsq(u["L"], u["y"], rcond=None)[0]
        cov_f = np.linalg.inv(u["L"].T @ u["L"])
        pull = (f_hat - sc["true"][kept[u["atoms"]]]) / np.sqrt(np.diag(cov_f))
        assert np.all(np.abs(pull) < 5), pull
    assert stats["chi2_free"] == pytest.approx(chi2_free, rel=1e-9)
    assert set(stats["promote"].tolist()) == promote
    if (kappa, n_eff) == (
        0.3,
        400.0,
    ):  # at depth the whole blend is fitted and the neighbours are wanted
        assert n_joint == 2 and len(promote) >= 2
    # two boxes share 6 columns, one pixel is flagged
    assert stats["n_pix"] == 4 * 81 - 6 * 9 - 1 and stats["dof_free"] > 0


def _window_chi2_free(yr, Ak, F, Si):
    """chi2 at the kept atoms' free optimum, background and free neighbours profiled."""
    X = np.concatenate([Ak, F], 1)
    coef = np.linalg.pinv(X.T @ Si @ X) @ (X.T @ Si @ yr)
    r = yr - X @ coef
    return float(r @ Si @ r)


def test_units_feed_the_pair_system(tmp_path):
    sc = _scene_frame(seed=4)
    units, stats = su.frame_units(
        sc["frame"], 0, sc["pos"], sc["cov"], sc["is_point"], sc["kept"], sc["prior"]
    )
    sysP = ps.build_pair_system(units, ["synthetic"], len(sc["kept"]), chi2_free=np.array([stats["chi2_free"]]),
                                n_pix=np.array([stats["n_pix"]]))  # fmt: skip
    assert sysP.n_pairs == 6 and sysP.n_units == 4
    assert np.allclose(
        np.exp(sysP.c.numpy()), np.concatenate([u["lam_um"] for u in units])
    )
    # the blended pair sits in both cells
    assert sorted(sysP.atom.tolist()) == [0, 0, 1, 1, 2, 3]
    # stored and read back: the same units and statistics
    path = str(tmp_path / "frame.npz")
    su.save_units(path, "synthetic", units, stats)
    name, back, st2 = su.load_units(path, exp_index=3)
    assert name == "synthetic" and len(back) == len(units)
    for u, v in zip(units, back):
        assert v["exp"] == 3 and v["cell"] == u["cell"] and v["n_nb"] == u["n_nb"]
        for k in ("atoms", "src", "lam_um", "bw_um", "L", "y"):
            assert np.array_equal(np.asarray(u[k]), v[k]), k
        assert v["chi2"] == u["chi2"] and v["dof"] == u["dof"]
    assert all(st2[k] == stats[k] for k in su._STAT_KEYS)
    assert np.array_equal(st2["promote"], stats["promote"])


def test_flat_sky_variance_ignores_the_masked_pixels():
    """The loader fills masked pixels with a sentinel (1.0); a frame whose corner pixel is masked must still get
    its sky variance (NEP run 1 read the corner and whitened half its detectors with variance 1)."""
    mask = np.ones((5, 6), bool)
    mask[0, 0] = mask[3, 4] = False
    v = np.where(mask, 2.3e-4, 1.0)
    assert su.flat_sky_variance(v, mask) == pytest.approx(2.3e-4, rel=1e-12)
    with pytest.raises(ValueError, match="not flat"):
        su.flat_sky_variance(
            np.where(mask, v * np.linspace(1, 2, 30).reshape(5, 6), 1.0), mask
        )
    with pytest.raises(ValueError, match="no valid pixel"):
        su.flat_sky_variance(v, np.zeros_like(mask))


def test_faint_neighbours_change_the_units_by_less_than_their_bound():
    """A field at Euclid-deep density (3 sources per pixel, most far below the noise): with the faint ones
    rendered as a subtracted mean image instead of columns, the kept atoms' fluxes move by < 0.05 sigma and
    the chi2 per pixel by < 1e-2, with > 10x fewer columns."""
    sc = _scene_frame(seed=2)
    fr = sc["frame"]
    rng = np.random.default_rng(5)
    nf = 3 * 60 * 60
    pos_f = rng.uniform(-28 * 6.15, 28 * 6.15, (nf, 2))
    # MJy/sr arcsec^2: the noise is ~38 per pixel in these units, the faint cut ~4.5; most sources fall below
    flux_f = 10 ** rng.uniform(-2.0, 0.7, nf)
    rend = sc["rend"]
    pp = pos_f / 6.15 + 30.0
    st = rend.render(fr.zones.nearest(pp[:, 0], pp[:, 1]), pp[:, 0], pp[:, 1], np.zeros((nf, 2, 2)),
                     np.zeros(nf, int), np.zeros(nf, int), 60).numpy()  # fmt: skip
    img = fr.y + np.einsum("n,nyx->yx", flux_f / 6.15**2, st)
    frame = su.FrameData(
        name="dense",
        y=img,
        mask=fr.mask,
        var0=fr.var0,
        wcs=fr.wcs,
        lam_um=fr.lam_um,
        zones=fr.zones,
    )
    pos = np.concatenate([sc["pos"], pos_f])
    cov = np.concatenate([sc["cov"], np.zeros((nf, 2, 2))])
    is_point = np.concatenate([sc["is_point"], np.ones(nf, bool)])
    pm = np.concatenate([sc["prior_mean"], flux_f])
    pv = np.concatenate([sc["prior_var"], (0.1 * flux_f) ** 2])

    def prior(idx, lam):
        return pm[idx], pv[idx]

    out = {}
    for eps in (0.0, 0.03):
        units, stats = su.frame_units(
            frame, 0, pos, cov, is_point, sc["kept"], prior, faint_eps=eps
        )
        f = {}
        for u in units:
            fh = np.linalg.lstsq(u["L"], u["y"], rcond=None)[0]
            sd = np.sqrt(np.diag(np.linalg.inv(u["L"].T @ u["L"])))
            for a, v, e in zip(u["atoms"], fh, sd):
                f[(u["cell"], int(a))] = (v, e)
        out[eps] = (f, stats, sum(u["n_nb"] for u in units))
    (f0, s0, n0), (f1, s1, n1) = out[0.0], out[0.03]
    assert s1["n_faint"] > 10 * n1 and n0 > 10 * n1
    assert f1.keys() == f0.keys()
    for a in f0:
        assert abs(f1[a][0] - f0[a][0]) < 0.05 * f0[a][1], a
    assert abs(s1["chi2_free"] - s0["chi2_free"]) / s0["n_pix"] < 1e-2
