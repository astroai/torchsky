"""Tests of `spherex_sources` (which atoms SPHEREx measures, and their normal equations alone), of
`learned_rest_frame.redshift_profiles`, and of the track A run A2 runner end to end on synthetic inputs."""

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

from learned_rest_frame import WhitenedSystem, redshift_profiles  # noqa: E402
from psf_models import make_gaussian_optical_psf  # noqa: E402
from run_stage_s2_spherex_learned import build_normal_eqs, save_stage1  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402
from space_loaders import SpherexExposureBundle  # noqa: E402
from specz_xmatch import redshift_interval_scores  # noqa: E402
from spherex_joint_operator import (  # noqa: E402
    ExposureNormalEq,
    make_shared_ln_lambda_grid,
    predict_exposure_from_spectral_fit,
)
from spherex_sources import (  # noqa: E402
    interpolation_error_fraction,
    mean_ln_lambda,
    measured_snr,
    moderated_variance_scales,
    pixel_chi2,
    predicted_fluxes_and_variance,
    predicted_spherex_fluxes,
    reduce_to_atoms,
    reduce_with_priors,
    select_measurable,
)
from stage1_solver import ExposureSpec, LinearTangentWCS, SkyAtoms  # noqa: E402


def _eq_from_columns(M, y, w, name="e", trans=None):
    """Background-profiled normal equations of pixel columns M (P, N), data y and weights w, built as
    `normal_eq_torch` builds them."""
    P, N = M.shape
    ws = w.sum()
    mw = M.T @ w
    G = M.T @ (w[:, None] * M) - np.outer(mw, mw) / ws
    G = 0.5 * (G + G.T)
    b = M.T @ (w * y) - mw * (w @ y) / ws
    yWy = float((w * y * y).sum() - (w @ y) ** 2 / ws)
    ev, U = np.linalg.eigh(G)
    ok = ev > 1e-12 * ev.max()
    sq = np.sqrt(ev[ok])
    L = sq[:, None] * U[:, ok].T
    yt = (U[:, ok].T @ b) / sq
    return ExposureNormalEq(
        name=name,
        kind="spherex_lvf",
        G=G,
        b=b,
        trans_nl=torch.zeros(N, 3, dtype=torch.float64) if trans is None else trans,
        L_factor=L,
        y_target=yt,
        chi2_free=yWy - float(yt @ yt),
        dof_free=P - 1 - L.shape[0],
        group="spherex_lvf",
        n_pix=P,
    )


def _min_chi2(y, w, design):
    """min over the columns' amplitudes of sum w (y - design a)^2 (design includes the constant)."""
    sw = np.sqrt(w)
    a = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)[0]
    r = y - design @ a
    return float((w * r * r).sum())


@pytest.mark.parametrize("faint", [False, True])
def test_reduce_to_atoms_profiles_the_other_atoms_exactly(faint):
    rng = np.random.default_rng(3)
    P, N = 50, 6
    M = rng.normal(size=(P, N))
    w = rng.uniform(0.5, 2.0, P)
    y = M @ rng.uniform(1, 3, N) + 3.0 + rng.normal(0, 0.3, P)
    eq = _eq_from_columns(M, y, w)
    keep = np.array([0, 2, 5])
    drop = np.array([1, 3, 4])
    p = np.array([0.0, 1.0, 0.0, 0.7, 2.0, 0.0])
    red = reduce_to_atoms(eq, keep, p if faint else None)
    one = np.ones((P, 1))
    nuis = (M[:, drop] @ p[drop])[:, None] if faint else M[:, drop]
    for _ in range(3):
        fk = rng.normal(size=keep.size)
        got = red.chi2_free + float(np.sum((red.L_factor @ fk - red.y_target) ** 2))
        want = _min_chi2(y - M[:, keep] @ fk, w, np.hstack([nuis, one]))
        assert got == pytest.approx(want, rel=1e-9)
    # the free-flux fit of the kept atoms with the nuisances profiled, and its degrees of freedom
    assert red.chi2_free == pytest.approx(
        _min_chi2(y, w, np.hstack([M[:, keep], nuis, one])), rel=1e-9
    )
    assert red.dof_free == P - 1 - keep.size - nuis.shape[1]
    assert red.n_pix == P and red.trans_nl.shape[0] == keep.size


def test_predicted_fluxes_interpolate_in_ln_lambda_and_stay_flat_beyond_the_filters():
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.5, lam_max_um=8.0, n_grid=801, dtype=torch.float64
    )

    def narrow(centres):
        c = torch.as_tensor(np.log(centres), dtype=torch.float64)[:, None]
        return torch.exp(-0.5 * ((ln_lam[None, :] - c) / 0.01) ** 2)

    lam_f = np.array([1.0, 2.0, 4.0])
    free = {
        f"F{i}": {"flux": np.array([1.0 + i, 5.0, -1.0]), "ln_lam": float(np.log(lam))}
        for i, lam in enumerate(lam_f)
    }
    cen = np.array(
        [np.sqrt(2.0), 0.7, 6.0]
    )  # halfway in ln(lambda); below; above the filters
    lnl = mean_ln_lambda(narrow(cen), ln_lam, d_ln)
    assert np.allclose(lnl, np.log(cen), atol=1e-6)
    eq = _eq_from_columns(np.eye(3), np.zeros(3), np.ones(3), trans=narrow(cen))
    pred = predicted_spherex_fluxes([eq], free, ln_lam, d_ln)[:, 0]
    assert pred[0] == pytest.approx(
        1.5, abs=1e-5
    )  # atom 0 at sqrt(2): halfway between 1 and 2
    assert pred[1] == pytest.approx(5.0)  # flat below the bluest filter
    assert pred[2] == pytest.approx(0.0)  # negative free fluxes predict nothing


def test_selection_keeps_what_the_exposures_can_measure():
    """A pair at one position cannot be split: the brighter is kept. A faint atom is not a candidate. A
    moderately bright, separate atom is kept."""
    P, E = 40, 5
    x = np.arange(P, dtype=np.float64)

    def col(x0):
        g = np.exp(-0.5 * (x - x0) ** 2)
        return g / g.sum()

    pos = [10.0, 10.0, 25.0, 17.0]
    M = np.stack([col(c) for c in pos], 1)
    eqs = [_eq_from_columns(M, np.zeros(P), np.ones(P)) for _ in range(E)]
    pred = np.tile(np.array([[10.0], [6.0], [8.0], [2.0]]), (1, E))
    sel = select_measurable([eq.G for eq in eqs], pred, min_snr=5.0)
    assert sel["n_candidates"] == 3  # the faint atom (index 3) never qualifies
    assert sel["keep"].tolist() == [0, 2]
    assert np.all(sel["snr"] >= 5.0) and sel["iso_snr"][1] >= 5.0


def _scene(faint: bool):
    """Synthetic SMACS-like scene: four atoms with known spectra (two cluster members, a z = 1.2 galaxy and
    a star), plus two faint atoms beside them when `faint`; builders of broadband and SPHEREx exposures."""
    rng = np.random.default_rng(11)
    pos = [[-3.0, 1.0], [2.5, -1.5], [0.5, 4.0], [4.0, 3.0]]
    z_t = [0.39, 0.39, 1.2, 0.0]
    w_t = [[30.0, 1, 1, 1], [20, 2, 1, 1], [3, 15, 5, 1], [0, 0, 0, 40]]
    if faint:
        pos += [[-1.0, -3.0], [3.0, 0.5]]
        z_t += [0.8, 1.5]
        w_t += [[0.02, 0.02, 0, 0], [0, 0.02, 0.02, 0]]
    n = len(pos)
    atoms = SkyAtoms(
        pos_sky=np.array(pos),
        vel_sky=np.zeros((n, 2)),
        cov_sky=np.zeros((n, 2, 2)),
        is_point=np.ones(n, bool),
        weights=np.ones((n, 1)),
        birth_order=np.zeros(n, np.int64),
    )
    z_t, w_t, tau_t = np.array(z_t), np.array(w_t), np.zeros(n)
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.72, lam_max_um=11.5, n_grid=512
    )
    ref_rest = torch.linspace(
        math.log(0.72) - math.log(3.6), math.log(11.5), 64, dtype=torch.float64
    )
    truth = make_smacs_four_latent_spectral_model()
    pk = dict(
        ln_lam=ln_lam,
        d_ln_lam=d_ln,
        ref_rest_ln_grid=ref_rest,
        profile_background=False,
    )

    def bb(fname: str, i: int) -> ExposureSpec:
        e = ExposureSpec(
            name=f"{fname}_{i}",
            y=np.zeros((40, 40)),
            mask=np.ones((40, 40), bool),
            var0=np.full((40, 40), 2.5e-5),  # JWST far deeper than SPHEREx, as on SMACS
            basis=make_gaussian_optical_psf(sigma_pix=1.0, oversample=4, half_native=5),
            wcs=LinearTangentWCS(H=40, W=40, pix_scale_arcsec=0.3),
            surface_brightness=False,
        )
        mu, _ = predict_exposure_from_spectral_fit(
            truth, atoms, z_t, tau_t, w_t, e, filter_name=fname, **pk
        )
        e.y = mu + 0.7 + rng.normal(0, 0.005, mu.shape)
        return e

    def spx(i: int, shift=(0.0, 0.0), sigma: float = 0.5) -> SpherexExposureBundle:
        """A SPHEREx exposure whose pixels are made with the scene shifted by `shift` [pixels] and a PSF of
        `sigma` [pixels]; it carries the nominal WCS and PSF (no shift, sigma 0.5)."""
        e = ExposureSpec(
            name=f"spx_{i}",
            y=np.zeros((6, 6)),
            mask=np.ones((6, 6), bool),
            var0=np.full((6, 6), 0.01),
            basis=make_gaussian_optical_psf(
                sigma_pix=sigma, oversample=4, half_native=3
            ),
            wcs=LinearTangentWCS(
                H=6, W=6, pix_scale_arcsec=6.2, shift_pix=tuple(shift)
            ),
            surface_brightness=False,
        )
        lam = (
            np.full((6, 6), 0.8 + 0.2 * (i % 18)) * (1 + 0.004 * np.arange(6))[None, :]
        )
        b = SpherexExposureBundle(
            exposure=e,
            detector=f"D{1 + i % 6}",
            lam_map_um=lam,
            bw_map_um=lam / 41.0,
            zodi_map_mjysr=np.zeros_like(lam),
            psf_format="gaussian",
            fatal_bitmask=0,
        )
        mu, _ = predict_exposure_from_spectral_fit(
            truth, atoms, z_t, tau_t, w_t, b, **pk
        )
        e.y = mu + 0.2 + rng.normal(0, 0.1, mu.shape)
        e.wcs = LinearTangentWCS(H=6, W=6, pix_scale_arcsec=6.2)
        e.basis = make_gaussian_optical_psf(sigma_pix=0.5, oversample=4, half_native=3)
        e.f6_op = None
        return b

    return atoms, (z_t, tau_t, w_t), ln_lam, d_ln, ref_rest, bb, spx


def test_redshift_profiles_hold_the_true_redshift_of_bright_atoms():
    atoms, (z_t, tau_t, w_t), ln_lam, d_ln, ref_rest, _, spx = _scene(faint=False)
    sys_ = WhitenedSystem.from_normal_eqs(
        build_normal_eqs(atoms, [], [spx(i) for i in range(18)], ln_lam, d_ln, "cpu"),
        d_ln,
    )
    model = make_smacs_four_latent_spectral_model()
    fit = {
        "z": torch.as_tensor(z_t),
        "tau": torch.as_tensor(tau_t),
        "w": torch.as_tensor(w_t),
    }
    zg = np.linspace(0.0, 2.0, 101)
    prof = redshift_profiles(
        model,
        sys_,
        fit,
        ln_lam=ln_lam,
        d_ln_lam=d_ln,
        ref_rest=ref_rest,
        z_grid=zg,
        tau_grid=np.array([0.0, 0.3]),
    )
    q = prof["quantiles"]
    assert q.shape == (4, 5) and np.all(np.diff(q, axis=1) >= 0)
    assert np.all(prof["dchi2"].min(1) == 0)
    for n in range(
        3
    ):  # the galaxies; the star's templates do not move with z the same way
        assert q[n, 0] - 0.02 <= z_t[n] <= q[n, 4] + 0.02
        assert abs(zg[np.argmin(prof["dchi2"][n])] - z_t[n]) <= 0.04
    sc = redshift_interval_scores(
        {n: tuple(q[n]) for n in range(4)}, {n: {"z_spec": z_t[n]} for n in range(3)}
    )
    assert sc["galaxies"]["n"] == 3 and sc["cluster"]["n"] == 2
    assert sc["galaxies"]["coverage_95"] == 1.0


def test_pixel_chi2_from_normal_equations_matches_the_pixels():
    """With every atom kept and no nuisance, the per-pixel chi2 from the normal equations is the pixel chi2
    of the background-profiled model."""
    rng = np.random.default_rng(5)
    P, N = 30, 3
    M = rng.normal(size=(P, N))
    w = np.full(P, 4.0)
    f = np.array([1.0, 2.0, 0.5])
    y = M @ f + 1.0 + rng.normal(0, 0.5, P)
    eq = _eq_from_columns(M, y, w, name="s0")
    d_ln = torch.ones(3, dtype=torch.float64)

    class _Flat:  # one template whose band flux is 1 in every exposure: f_ne = w_n
        K = 1

        def normalized_observed_spectra(
            self, bp, z, tau_atom=None, ref_rest_ln_grid=None
        ):
            return torch.ones(z.shape[0], 1, 3, dtype=torch.float64) / 3.0, None

    eq.trans_nl = torch.ones(N, 3, dtype=torch.float64)
    sys_ = WhitenedSystem.from_normal_eqs([eq], d_ln)
    fit = {"z": torch.zeros(N), "tau": torch.zeros(N), "w": torch.as_tensor(f)[:, None]}
    out = pixel_chi2(
        _Flat(), sys_, [eq], fit, ln_lam=torch.zeros(3), d_ln_lam=d_ln, ref_rest=None
    )
    r = y - M @ f
    c = float((w * r).sum() / w.sum())
    want = float((w * (r - c) ** 2).sum()) / P
    yc = y - float((w * y).sum() / w.sum())
    assert out["exposures"][0]["chi2_model"] == pytest.approx(want, rel=1e-9)
    assert out["exposures"][0]["chi2_null"] == pytest.approx(
        float((w * yc * yc).sum()) / P, rel=1e-9
    )
    assert out["spherex_median_chi2"] == pytest.approx(want, rel=1e-9)


def test_moderated_variance_scales_recover_the_prior_and_down_weigh_a_corrupt_exposure():
    rng = np.random.default_rng(7)
    n, d0, s0 = 4000, 6.0, 2.0
    dof = rng.integers(2, 10, n).astype(float)
    sigma2 = s0 * d0 / rng.chisquare(d0, n)  # scaled inverse chi2 prior
    chi2 = sigma2 * rng.chisquare(dof)
    sc, (d0_hat, s0_hat) = moderated_variance_scales(chi2, dof, floor=0.0)
    assert d0_hat == pytest.approx(d0, rel=0.25)
    assert s0_hat == pytest.approx(s0, rel=0.07)
    assert np.allclose(sc, (d0_hat * s0_hat + chi2) / (d0_hat + dof))
    # shrinkage brings each scale closer to its exposure's true factor than its own reduced chi2
    assert np.mean(np.log(sc / sigma2) ** 2) < 0.6 * np.mean(
        np.log(chi2 / dof / sigma2) ** 2
    )
    # one corrupt exposure (A2: reduced chi2 184,000 with 7 dof) and one without residual dof
    chi2_c = np.concatenate([chi2[:400], [1.288e6, 0.0]])
    dof_c = np.concatenate([dof[:400], [7.0, 0.0]])
    sc_c, (d0_c, s0_c) = moderated_variance_scales(chi2_c, dof_c)
    assert sc_c[-2] > 1e5 and sc_c[-2] > 1e4 * np.median(sc_c)
    assert sc_c[-1] == pytest.approx(max(1.0, s0_c))
    assert np.all(sc_c >= 1.0)
    # held-out exposures take the training prior
    sc_h, pr = moderated_variance_scales([30.0, 3.0], [6.0, 0.0], prior=(d0_c, s0_c))
    assert pr == (d0_c, s0_c)
    assert sc_h[0] == pytest.approx(max(1.0, (d0_c * s0_c + 30.0) / (d0_c + 6.0)))
    assert sc_h[1] == pytest.approx(max(1.0, s0_c))
    # no excess scatter over chi2 sampling noise: every exposure takes the common scale
    dof_e = np.full(3000, 8.0)
    sc_e, (d0_e, s0_e) = moderated_variance_scales(
        3.0 * rng.chisquare(dof_e), dof_e, floor=0.0
    )
    assert d0_e > 50 and s0_e == pytest.approx(3.0, rel=0.05)


def test_exposure_free_fluxes_and_binned_spectra():
    from spherex_diag import binned_spectrum, exposure_free_fluxes

    rng = np.random.default_rng(4)
    P, N = 40, 3
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.5, lam_max_um=8.0, n_grid=401, dtype=torch.float64
    )
    eqs = []
    for i in range(4):
        M = rng.normal(size=(P, N))
        c = torch.as_tensor(np.log([1.0 + i, 2.0 + i, 3.0 + i]), dtype=torch.float64)
        tr = torch.exp(-0.5 * ((ln_lam[None, :] - c[:, None]) / 0.01) ** 2)
        eqs.append(
            _eq_from_columns(
                M,
                M @ np.array([1.0, 2.0, 3.0]) + 0.5 + rng.normal(0, 0.1, P),
                np.full(P, 100.0),
                name=f"s{i}",
                trans=tr,
            )
        )
    ff = exposure_free_fluxes(eqs, ln_lam, d_ln)
    for e, eq in enumerate(eqs):
        want = np.linalg.solve(eq.G, eq.b)
        assert np.allclose(ff["flux"][e], want, rtol=1e-8)
        assert np.allclose(ff["sigma"][e], np.sqrt(np.diag(np.linalg.inv(eq.G))))
    assert np.allclose(ff["ln_lam"][:, 0], np.log([1, 2, 3, 4]), atol=1e-6)
    # binning: inverse-variance means, the scale down-weights, empty bins are NaN
    x = np.log(np.array([1.0, 1.1, 2.0, 2.2]))
    f = np.array([1.0, 3.0, 5.0, 100.0])
    s_ = np.array([1.0, 1.0, 1.0, 1.0])
    sp = binned_spectrum(
        x,
        f,
        s_,
        np.log([0.9, 1.5, 3.0, 5.0]),
        scale=np.array([1, 1, 1, 1e6]),
        models={"m": 2 * f},
    )
    assert sp["flux"][0] == pytest.approx(2.0) and sp["sigma"][0] == pytest.approx(
        1 / math.sqrt(2)
    )
    assert sp["flux"][1] == pytest.approx((5.0 + 100.0 * 1e-6) / (1 + 1e-6))
    assert sp["m"][0] == pytest.approx(4.0)
    assert np.isnan(sp["flux"][2]) and sp["n"].tolist() == [2, 2, 0]


def test_selection_with_faint_light_matches_the_reduced_equations():
    """With `faint`, the selection's S/N is the S/N of the fit's own equations (`reduce_to_atoms` with the
    faint light), and it is lower than without it for an atom the faint light overlaps."""
    rng = np.random.default_rng(12)
    P, E = 30, 6
    x = np.arange(P, dtype=np.float64)

    def col(x0, s=1.5):
        g = np.exp(-0.5 * ((x - x0) / s) ** 2)
        return g / g.sum()

    pos = [5.0, 15.0, 15.6, 16.4, 24.0, 14.5]
    M = np.stack([col(c) for c in pos], 1)
    eqs = [_eq_from_columns(M, rng.normal(size=P), np.full(P, 400.0)) for _ in range(E)]
    pred = np.tile(np.array([[6.0], [4.0], [1.2], [1.0], [5.0], [0.9]]), (1, E))
    pred *= rng.uniform(0.8, 1.2, pred.shape)
    s0 = select_measurable([eq.G for eq in eqs], pred, min_snr=5.0)
    s1 = select_measurable([eq.G for eq in eqs], pred, min_snr=5.0, faint=True)
    keep = s1["keep"]
    red = [reduce_to_atoms(eq, keep, pred[:, e]) for e, eq in enumerate(eqs)]
    want = np.sqrt(
        sum(
            pred[keep, e] ** 2 / np.diag(np.linalg.pinv(r.G)) for e, r in enumerate(red)
        )
    )
    assert np.allclose(s1["snr"], want, rtol=1e-8)
    j = list(s0["keep"]).index(1)
    k = list(keep).index(1) if 1 in keep else None
    assert k is None or s1["snr"][k] < s0["snr"][j]
    # excluded atoms are never kept
    s2 = select_measurable(
        [eq.G for eq in eqs], pred, min_snr=5.0, faint=True, exclude=np.array([0])
    )
    assert 0 not in s2["keep"]


def test_reduce_with_priors_is_the_exact_marginal_likelihood():
    """Kept fluxes free, other atoms with Gaussian flux priors (finite), free (inf) or fixed (0): the reduced
    equations give min over the background and the other fluxes of pixel chi2 + prior chi2, and reach
    `reduce_to_atoms`'s limits."""
    rng = np.random.default_rng(31)
    P, N = 40, 7
    M = rng.normal(size=(P, N))
    w = rng.uniform(0.5, 2.0, P)
    y = M @ rng.uniform(1, 3, N) + 2.0 + rng.normal(0, 0.3, P)
    eq = _eq_from_columns(M, y, w)
    keep = np.array([1, 4])
    mean = rng.uniform(0.5, 3.0, N)
    var = np.array([0.3, 0.0, 2.0, np.inf, 0.0, 0.05, 0.0])  # atom 3 free, atom 6 fixed
    red = reduce_with_priors(eq, keep, mean, var)
    drop = np.setdiff1d(np.arange(N), keep)
    fin = drop[np.isfinite(var[drop]) & (var[drop] > 0)]
    fixed = drop[var[drop] == 0]
    unc = drop[~np.isfinite(var[drop])]
    sw = np.sqrt(w)

    def brute(fk):
        # unknowns: background, the prior atoms, the free atoms; prior rows (f_d - m_d) / sqrt(v_d)
        t = y - M[:, keep] @ fk - M[:, fixed] @ mean[fixed]
        cols = np.hstack([np.ones((P, 1)), M[:, fin], M[:, unc]])
        A = np.vstack(
            [
                cols * sw[:, None],
                np.hstack(
                    [
                        np.zeros((fin.size, 1)),
                        np.diag(1 / np.sqrt(var[fin])),
                        np.zeros((fin.size, unc.size)),
                    ]
                ),
            ]
        )
        bb = np.concatenate([t * sw, mean[fin] / np.sqrt(var[fin])])
        a = np.linalg.lstsq(A, bb, rcond=None)[0]
        return float(np.sum((A @ a - bb) ** 2))

    for _ in range(3):
        fk = rng.normal(size=keep.size)
        got = red.chi2_free + float(np.sum((red.L_factor @ fk - red.y_target) ** 2))
        assert got == pytest.approx(brute(fk), rel=1e-9)
    assert red.dof_free == P - 1 - keep.size - unc.size
    # limits: every other atom free; every other atom fixed at its mean
    free_all = reduce_with_priors(eq, keep, mean, np.full(N, np.inf))
    ref = reduce_to_atoms(eq, keep)
    assert np.allclose(free_all.G, ref.G, atol=1e-8 * np.abs(ref.G).max())
    assert free_all.chi2_free == pytest.approx(ref.chi2_free, rel=1e-8)
    fixed_all = reduce_with_priors(eq, keep, mean, np.zeros(N))
    fk = rng.normal(size=keep.size)
    got = fixed_all.chi2_free + float(
        np.sum((fixed_all.L_factor @ fk - fixed_all.y_target) ** 2)
    )
    want = _min_chi2(y - M[:, keep] @ fk - M[:, drop] @ mean[drop], w, np.ones((P, 1)))
    assert got == pytest.approx(want, rel=1e-9)


def test_selection_with_priors_matches_the_reduced_equations():
    """With flux priors, the selection's S/N is that of `reduce_with_priors`' equations, and lies between
    the faint-light and all-free selections' S/N for a blended atom."""
    rng = np.random.default_rng(12)
    P, E = 30, 6
    x = np.arange(P, dtype=np.float64)

    def col(x0, s=1.5):
        g = np.exp(-0.5 * ((x - x0) / s) ** 2)
        return g / g.sum()

    pos = [5.0, 15.0, 15.6, 16.4, 24.0, 14.5]
    M = np.stack([col(c) for c in pos], 1)
    eqs = [_eq_from_columns(M, rng.normal(size=P), np.full(P, 400.0)) for _ in range(E)]
    pred = np.tile(np.array([[6.0], [4.0], [1.2], [1.0], [5.0], [0.9]]), (1, E))
    pred *= rng.uniform(0.8, 1.2, pred.shape)
    var = (0.3 * pred) ** 2
    var[5] = np.inf  # one atom no filter sees: free
    G = [eq.G for eq in eqs]
    L = [eq.L_factor for eq in eqs]
    s = select_measurable(G, pred, min_snr=5.0, L_list=L, prior_var=var)
    keep = s["keep"]
    red = [
        reduce_with_priors(eq, keep, pred[:, e], var[:, e]) for e, eq in enumerate(eqs)
    ]
    want = np.sqrt(
        sum(
            pred[keep, e] ** 2 / np.diag(np.linalg.pinv(r.G)) for e, r in enumerate(red)
        )
    )
    assert np.allclose(s["snr"], want, rtol=1e-8)
    with pytest.raises(ValueError):
        select_measurable(G, pred, L_list=L, prior_var=var, faint=True)
    s2 = select_measurable(
        G, pred, min_snr=5.0, L_list=L, prior_var=var, exclude=np.array([0])
    )
    assert 0 not in s2["keep"]


def test_flux_priors_use_only_the_filters_that_see_each_atom():
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.5, lam_max_um=8.0, n_grid=801, dtype=torch.float64
    )

    def narrow(centres):
        c = torch.as_tensor(np.log(centres), dtype=torch.float64)[:, None]
        return torch.exp(-0.5 * ((ln_lam[None, :] - c) / 0.01) ** 2)

    lam_f = np.array([1.0, 2.0, 4.0])
    flux = np.array(
        [[1.0, 2.0, 4.0], [3.0, 0.0, 5.0], [7.0, 7.0, 7.0]]
    )  # atom 1 unseen by F1
    sig = np.array(
        [[0.1, 0.2, 0.4], [0.3, 0.0, 0.5], [0.0, 0.0, 0.0]]
    )  # atom 2 seen nowhere
    free = {
        f"F{i}": {
            "flux": flux[:, i],
            "sigma": sig[:, i],
            "ln_lam": float(np.log(lam)),
            "seen": sig[:, i] > 0,
        }
        for i, lam in enumerate(lam_f)
    }
    cen = np.full(3, np.sqrt(2.0))  # halfway between F0 and F1 in ln(lambda)
    eq = _eq_from_columns(np.eye(3), np.zeros(3), np.ones(3), trans=narrow(cen))
    pred, var = predicted_fluxes_and_variance([eq], free, ln_lam, d_ln, frac=0.1)
    assert pred[0, 0] == pytest.approx(1.5, rel=1e-4)
    assert var[0, 0] == pytest.approx(0.25 * 0.01 + 0.25 * 0.04 + (0.15) ** 2, rel=1e-3)
    # atom 1: F1 does not see it, so it is interpolated between F0 (1 um) and F2 (4 um), a quarter of the way
    assert pred[1, 0] == pytest.approx(3.0 + 0.25 * 2.0, rel=1e-3)
    assert np.isinf(var[2, 0]) and pred[2, 0] == 0.0


def test_interpolation_error_fraction_from_leave_one_filter_out():
    rng = np.random.default_rng(5)
    x = np.log(np.array([0.9, 1.5, 2.0, 2.8, 4.4]))
    N = 400
    smooth = np.exp(
        rng.normal(0, 0.5, (N, 1))
        + rng.normal(0, 0.3, (N, 1)) * (x[None, :] - x.mean())
    )

    def table(scatter):
        F = smooth * (1 + scatter * rng.normal(size=smooth.shape))
        S = 0.01 * smooth
        F = F + S * rng.normal(size=F.shape)
        return {
            f"F{i}": {
                "flux": F[:, i],
                "sigma": S[:, i],
                "ln_lam": float(x[i]),
                "seen": np.ones(N, bool),
            }
            for i in range(x.size)
        }

    d0 = interpolation_error_fraction(table(0.0))["delta"]
    d1 = interpolation_error_fraction(table(0.15))
    assert d0 < 0.03
    # a filter's residual carries its own scatter and its two neighbours': delta ~ 0.15 sqrt(1 + ~0.5)
    assert 0.15 < d1["delta"] < 0.3 and d1["n"] == 3 * N


def test_measured_snr_is_the_predicted_snr_on_noise_free_data_and_zero_without_the_source():
    rng = np.random.default_rng(13)
    P, N, E = 40, 3, 8
    Ms = [rng.normal(size=(P, N)) for _ in range(E)]
    pred = rng.uniform(0.5, 2.0, (N, E))
    w = np.full(P, 25.0)
    eqs = [
        _eq_from_columns(Ms[e], Ms[e] @ pred[:, e] + 1.0, w, name=f"s{e}")
        for e in range(E)
    ]
    t = measured_snr(eqs, pred)
    want = np.sqrt(
        sum(pred[:, e] ** 2 / np.diag(np.linalg.inv(eqs[e].G)) for e in range(E))
    )
    assert np.allclose(t, want, rtol=1e-8)
    eqs0 = [_eq_from_columns(Ms[e], np.full(P, 1.0), w, name=f"s{e}") for e in range(E)]
    assert np.allclose(measured_snr(eqs0, pred), 0.0, atol=1e-8)
    # a scale divides the S/N by its square root
    t2 = measured_snr(eqs, pred, scales={f"s{e}": 4.0 for e in range(E)})
    assert np.allclose(t2, 0.5 * t)


@pytest.mark.parametrize(
    "shift,sigma", [((0.0, 0.0), 0.5), ((0.3, -0.2), 0.5), ((0.0, 0.0), 0.6)]
)
def test_geometry_check_finds_a_shift_and_a_broader_psf(shift, sigma):
    from spherex_geometry import geometry_check

    atoms, _, ln_lam, d_ln, _, _, spx = _scene(faint=False)
    bundles = [spx(i, shift=shift, sigma=sigma) for i in range(18)]
    keep = np.arange(atoms.n_atoms)
    g = geometry_check(atoms, bundles, keep, np.zeros((atoms.n_atoms, len(bundles))))
    rows, sm = g["exposures"], g["summary"]["all"]
    assert len(rows) == 18 and sm["n"] == 18
    d = np.array([[r["dx_pix"] - shift[0], r["dy_pix"] - shift[1]] for r in rows])
    cov = np.array(
        [
            [[r["sx_pix"] ** 2, r["cxy_pix2"]], [r["cxy_pix2"], r["sy_pix"] ** 2]]
            for r in rows
        ]
    )
    assert np.all(np.sqrt(cov[:, 0, 0]) < 0.3)
    if shift == (0.0, 0.0):
        # no shift to find (also under a PSF mismatch): shifts scatter about zero within their errors
        pull2 = float(np.einsum("ei,eij,ej->", d, np.linalg.inv(cov), d))
        assert pull2 < 2 * 18 + 5 * math.sqrt(4 * 18), pull2
    else:
        # a shift of 0.6 PSF sigma: recovered to a few hundredths of a pixel (Gauss-Newton about a nonlinear
        # model; the mean over exposures to 0.03)
        a = 6.2
        mean = np.asarray(sm["mean_shift_arcsec"]) / a
        assert np.all(np.abs(mean - np.asarray(shift)) < 0.03), mean
        assert np.median(np.hypot(d[:, 0], d[:, 1])) < 0.04
    eps = np.array([r["eps_pix2"] for r in rows])
    se = np.array([r["s_eps_pix2"] for r in rows])
    e_mean = float(np.sum(eps / se**2) / np.sum(1 / se**2))
    e_sig = float(1 / math.sqrt(np.sum(1 / se**2)))
    true_eps = sigma**2 - 0.25
    # the broadening is a one-sided linear estimate: within 4 sigma plus 25 % of the truth
    assert abs(e_mean - true_eps) < 4 * e_sig + 0.25 * true_eps, (
        e_mean,
        e_sig,
        true_eps,
    )
    if shift == (0.0, 0.0) and sigma == 0.5:
        # nothing to find: chi2 gained ~ chi2 with 3 dof per exposure
        assert sm["dchi2_scaled_sum"] < 3 * 18 + 5 * math.sqrt(6 * 18)
    else:
        assert sm["dchi2_scaled_sum"] > 3 * 18 + 10 * math.sqrt(6 * 18)


def test_geometry_summary_is_robust_to_exposures_with_underestimated_errors():
    """A2d's per-detector numbers were inverse-variance means that two exposures with tiny quoted errors
    carried. The medians and the random-effects means must stay near the bulk; the inverse-variance mean
    is kept for reference and follows the outliers."""
    from spherex_geometry import _random_effects, summarise_geometry

    rng = np.random.default_rng(17)
    n, a = 60, 6.2
    rows = []
    for i in range(n):
        dx, dy = rng.normal(0.02, 0.1, 2)
        rows.append(
            {
                "detector": "D6",
                "pix_arcsec": a,
                "dx_pix": float(dx),
                "dy_pix": float(dy),
                "sx_pix": 0.1,
                "sy_pix": 0.1,
                "cxy_pix2": 0.0,
                "eps_pix2": float(rng.normal(-0.02, 0.05)),
                "s_eps_pix2": 0.05,
                "dchi2_scaled": 3.0,
            }
        )
    for r, (dx, eps) in zip(rows[:2], [(0.25, 0.4), (0.2, 1.5)]):
        r.update(dx_pix=dx, eps_pix2=eps, sx_pix=0.005, s_eps_pix2=0.003)
    sm = summarise_geometry(rows)["D6"]
    a2 = a**2
    assert sm["n"] == n
    # the inverse-variance mean follows the two outliers ...
    assert sm["mean_eps_arcsec2"] > 0.3 * a2 and sm["mean_shift_arcsec"][0] > 0.15 * a
    # ... the median and the random-effects mean do not
    assert (
        abs(sm["median_eps_arcsec2"] + 0.02 * a2)
        < 3 * sm["median_eps_err_arcsec2"] + 0.01 * a2
    )
    assert (
        abs(sm["median_shift_arcsec"][0] - 0.02 * a)
        < 4 * sm["median_shift_err_arcsec"][0]
    )
    assert sm["re_eps_tau2"] > 0 and sm["re_eps_arcsec2"] < 0.1 * a2
    # random effects: with homogeneous estimates tau^2 = 0 and it is the inverse-variance mean
    v = rng.normal(1.0, 0.1, 200)
    s = np.full(200, 0.1)
    m, sig, tau2 = _random_effects(v, s)
    assert (
        tau2 < 0.002
        and abs(m - v.mean()) < 0.03
        and abs(sig - 0.1 / math.sqrt(200)) < 1e-3
    )
    m, sig, tau2 = _random_effects(rng.normal(1.0, 1.0, 400), np.full(400, 0.1))
    assert abs(math.sqrt(tau2) - 1.0) < 0.15 and abs(m - 1.0) < 0.2


def test_whitened_system_takes_explicit_exposure_scales():
    rng = np.random.default_rng(9)
    P, N = 30, 3
    eqs = []
    for i in range(3):
        M = rng.normal(size=(P, N))
        eqs.append(
            _eq_from_columns(
                M, M @ np.ones(N) + rng.normal(0, 1 + i, P), np.ones(P), name=f"s{i}"
            )
        )
    eqs[0].group, eqs[1].group, eqs[2].group = "a", "b", "c"
    d_ln = torch.ones(3, dtype=torch.float64)
    from learned_rest_frame import discrepancy_scales

    want = discrepancy_scales(eqs)
    a = WhitenedSystem.from_normal_eqs(eqs, d_ln, var_scale=want)
    b = WhitenedSystem.from_normal_eqs(eqs, d_ln, discrepancy=True)
    assert torch.allclose(a.L, b.L) and torch.allclose(a.y, b.y)
    assert torch.allclose(a.var_scale, b.var_scale)
    with pytest.raises(ValueError):
        WhitenedSystem.from_normal_eqs(eqs, d_ln, var_scale=want[:2])
    with pytest.raises(ValueError):
        WhitenedSystem.from_normal_eqs(eqs, d_ln, var_scale=want, discrepancy=True)


@pytest.mark.parametrize("mode", ["a2", "a2b", "a3"])
def test_a2_runner_end_to_end_on_synthetic_inputs(tmp_path, monkeypatch, mode):
    """The A2 runner's main() on synthetic inputs (loaders stubbed, Stage One from a cache): the faint atoms
    are not fitted, every arm is scored, and the scoreboard carries the interval scores. A2b's options on a
    training set with one corrupt exposure (a hot pixel, as in A2): its moderated scale puts it out of the
    fit, tau stays on the grid, and the fitted redshifts lie inside their own intervals. A3: the same with
    every neighbour marginalised with its JWST flux prior."""
    import json

    a2b = mode in ("a2b", "a3")

    import run_stage_s2_spherex_sources as runner
    from audit_headers_s2 import SMACS_DEC0_DEG, SMACS_RA0_DEG

    atoms, _, ln_lam, d_ln, ref_rest, bb, spx = _scene(faint=True)
    bb_train = [(bb(f, 0), f) for f in ("F090W", "F150W", "F277W", "F444W")]
    stage1_exps = [e for e, _ in bb_train]
    f200 = [bb("F200W", 1)]
    spx_train = [spx(i) for i in range(18)]
    spx_tune = [spx(i) for i in (3, 9, 15)]
    if a2b:
        spx_train[5].exposure.y[2, 3] += 300.0  # a 3,000 sigma hot pixel near the atoms

    monkeypatch.setattr(
        runner,
        "load_s2_spherex_inputs",
        lambda *_a, **_k: (bb_train, stage1_exps, f200, spx_train, spx_tune),
    )
    monkeypatch.setattr(
        runner,
        "match_atoms_to_specz",
        lambda *_a, **_k: {
            i: {"z_spec": z} for i, z in enumerate((0.39, 0.39, 1.2, 0.0))
        },
    )
    splits = tmp_path / "splits.json"
    splits.write_text("{}")
    truth = tmp_path / "truth.json"
    truth.write_text("[]")
    cache = tmp_path / "s1.npz"
    key = {
        "splits": str(splits),
        "ra0": SMACS_RA0_DEG,
        "dec0": SMACS_DEC0_DEG,
        "half_arcsec": 16.0,
        "max_bb_per_filter": 3,
        "bb_margin_arcsec": 8.0,
        "max_atoms": 0,
        "s1_rounds": 12,
        "s1_births": 64,
    }
    save_stage1(
        str(cache),
        atoms,
        stage1_exps + f200,
        [],
        {"converged": False, "rounds": 12},
        6,
        key,
    )
    out = tmp_path / "a2.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--splits",
            str(splits),
            "--truth",
            str(truth),
            "--psflib-dir",
            str(tmp_path / "none"),
            "--stage1-cache",
            str(cache),
            "--device",
            "cpu",
            "--rounds",
            "1",
            "--steps",
            "10",
            "--out",
            str(out),
        ]
        + (
            [
                "--exposure-weights",
                "moderated",
                "--bound-tau",
                "--profile-dz",
                "0.005",
                "--diag",
                "--selection",
                "a2d",
                "--geometry-check",
            ]
            if a2b
            else []
        )
        + (["--neighbours", "prior"] if mode == "a3" else []),
    )
    runner.main()
    res = json.loads(out.read_text())
    assert res["selection"]["keep"] == [
        0,
        1,
        2,
        3,
    ]  # the two faint atoms are light, not sources
    assert set(res["scoreboard"]) == {"frozen", "learned", "learned_anchored"}
    for arm, row in res["scoreboard"].items():
        assert set(row["jwst_ln_ratio"]) == {
            "F090W",
            "F150W",
            "F200W",
            "F277W",
            "F444W",
        }
        assert row["specz_interval"]["galaxies"]["n"] == 3
        assert row["spherex_heldout_chi2"] < row["spherex_heldout_null"]
    assert all(n.startswith("spx_") for n in res["train_exposures"])
    lines = runner.scoreboard_lines(res["scoreboard"])
    assert lines[0].startswith("frozen: SPHEREx held-out chi2")
    assert "summed dchi2 vs null" in lines[0]
    for row in res["scoreboard"].values():
        assert row["spherex_heldout_dchi2"] < 0 and row["n_zero_flux"] >= 0
    if not a2b:
        assert res["exposure_weights"] == {"mode": "none"} and res["tau_max"] is None
        return
    # A2d: SPHEREx detects the four bright atoms; the geometry needs no shift
    assert res["selection"]["mode"] == "a2d" and res["selection"]["excluded"] == []
    assert res["selection"]["neighbours"] == ("prior" if mode == "a3" else "faint")
    if mode == "a3":
        # one truth made JWST and SPHEREx, so linear interpolation in ln(lambda) is nearly exact
        assert 0.0 <= res["selection"]["interpolation_error"]["delta"] < 0.3
    assert min(res["selection"]["measured_snr"]) > 20
    gs = res["geometry"]["summary"]["all"]
    assert gs["n"] == 21 and np.hypot(*gs["mean_shift_arcsec"]) < 0.5
    sc = {r["name"]: r["var_scale"] for r in res["free_flux_fit"]}
    others = [v for k, v in sc.items() if k != "spx_5"]
    assert sc["spx_5"] > 100 * max(others)
    assert res["tau_max"] == pytest.approx(1.2)
    assert res["profile_z_grid"][:2] == [-0.05, 2.5] and res["profile_z_grid"][2] == 511
    # A2c diagnostics: every kept atom, every arm; SPHEREx free fluxes agree with JWST's prediction (one
    # truth made both) and the fit at z_hat is as good as the best fit at the true redshift
    diag = json.loads((tmp_path / "a2.json.diag.json").read_text())
    assert set(diag) == set(res["arms"])
    for arm, dg in diag.items():
        assert (tmp_path / f"a2.json.diag_{arm}.png").exists()
        assert len(res["arms"][arm]["z_profile_dchi2"]) == 4
        assert sorted(int(k) for k in dg) == [0, 1, 2, 3]
        for k in ("0", "1", "2"):  # the galaxies
            d = dg[k]
            assert 0.8 < d["spherex_vs_jwst"]["ratio_weighted"] < 1.25, (arm, k, d)
            assert d["spherex_vs_jwst"]["snr_total"] > 20
            assert abs(d["dchi2_specz"]) < 25, (arm, k, d["dchi2_specz"])
            assert set(d["jwst"]) == {"F090W", "F150W", "F200W", "F277W", "F444W"}
    for arm, rec in res["arms"].items():
        for at in rec["atoms"]:
            assert 0.0 <= at["tau_hat"] <= 1.2 + 1e-12
            if (
                arm != "learned_anchored"
            ):  # anchored intervals come from the other fold's fit
                assert at["z_q"][0] - 0.005 <= at["z_hat"] <= at["z_q"][4] + 0.005, (
                    arm,
                    at,
                )
