"""Tests of the learned continuous rest-frame spectra and the population fit (learned_rest_frame.py)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from learned_rest_frame import (  # noqa: E402
    LearnedRestFrameSpectra,
    PopulationFitConfig,
    ShiftGauge,
    WhitenedSystem,
    atom_responses,
    batched_nnls_quadratic,
    cross_fit_anchored,
    dust_colour_change,
    fit_population,
    grid_sweep,
    system_chi2,
)
from rest_frame_spectra import BandpassSet  # noqa: E402
from sim_rest_frame import make_sim_field  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402


def test_batched_nnls_matches_scipy():
    from scipy.optimize import nnls

    rng = np.random.default_rng(1)
    B, K = 200, 4
    A = rng.normal(size=(B, 12, K))
    y = rng.normal(size=(B, 12)) + 0.5
    Q = torch.as_tensor(np.einsum("brk,brj->bkj", A, A))
    b = torch.as_tensor(np.einsum("brk,br->bk", A, y))
    w, q = batched_nnls_quadratic(Q, b)
    for i in range(B):
        ws, rn = nnls(A[i], y[i])
        assert np.allclose(w[i].numpy(), ws, atol=1e-8)
        assert math.isclose(
            float(q[i]) + float(y[i] @ y[i]), rn * rn, rel_tol=1e-8, abs_tol=1e-9
        )


@pytest.mark.parametrize("param", ["direct", "field"])
def test_from_templates_keeps_band_fluxes(param):
    """The learnable copy of the hand-typed templates gives the same broadband colours (to < 2 %)."""
    hand = make_smacs_four_latent_spectral_model()
    model = LearnedRestFrameSpectra.from_templates(hand, parameterization=param)
    lo, hi = math.log(0.72), math.log(11.5)
    ln_lam = torch.linspace(lo, hi, 1024, dtype=torch.float64)
    d = torch.full_like(ln_lam, (hi - lo) / 1023)
    edges = [
        (0.795, 1.005),
        (1.331, 1.668),
        (1.755, 2.227),
        (2.423, 3.132),
        (3.881, 4.982),
        (9.02, 10.89),
    ]
    rows = []
    for a, b in edges:
        t = torch.sigmoid((ln_lam - math.log(a)) / 0.004) * torch.sigmoid(
            (math.log(b) - ln_lam) / 0.004
        )
        rows.append(t / (t * d).sum())
    bp = BandpassSet(
        ln_lam=ln_lam,
        d_ln_lam=d,
        trans=torch.stack(rows),
        names=[str(e) for e in edges],
    )
    z = torch.linspace(0.0, 2.0, 21, dtype=torch.float64)
    with torch.no_grad():
        S_h = hand.channel_response(bp, z)
        S_m = model.channel_response(bp, z)
    rel = (S_m - S_h).abs() / S_h.abs().amax(-1, keepdim=True)
    assert float(rel.max()) < 0.02, float(rel.max())
    assert float(model.roughness()) < 1e-2


def test_shift_gauge_measures_a_shift():
    model = LearnedRestFrameSpectra.from_templates(
        make_smacs_four_latent_spectral_model()
    )
    gauge = ShiftGauge.from_model(model)
    assert np.allclose(gauge.shift_equivalent(model), 0.0, atol=1e-12)
    with torch.no_grad():
        nc = model.n_cont
        lg = model.latent_logits[:, :nc].clone()
        # shift every continuum by two kernel spacings (u -> u + 2 du)
        model.latent_logits[:, 2:nc] = lg[:, : nc - 2]
    sh = gauge.shift_equivalent(model)
    assert np.allclose(sh, 2 * model.spacing_ln, rtol=0.1)


@pytest.fixture(scope="module")
def small_sim():
    return make_sim_field(
        n_atoms=14,
        n_cluster=6,
        n_star=2,
        n_spx_train=24,
        n_spx_held=6,
        seed=3,
        n_grid=512,
    )


def test_grid_sweep_never_increases_chi2(small_sim):
    sim = small_sim
    sys_tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    model = make_smacs_four_latent_spectral_model()
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    N = sys_tr.n_atoms
    z = torch.zeros(N, dtype=torch.float64)
    tau = torch.zeros(N, dtype=torch.float64)
    w = torch.zeros((N, 4), dtype=torch.float64)
    last = float(system_chi2(model, sys_tr, z, tau, w, **kw).sum())
    for _ in range(2):
        z, tau, w, _moved = grid_sweep(
            model,
            sys_tr,
            z,
            tau,
            w,
            z_grid=np.linspace(0, 2.5, 51),
            tau_grid=np.array([0.0, 0.5]),
            **kw,
        )
        now = float(system_chi2(model, sys_tr, z, tau, w, **kw).sum())
        assert now <= last * (1 + 1e-10)
        last = now
    assert (w >= 0).all()


def test_system_matches_direct_residual(small_sim):
    """Whitened loss differences equal pixel chi2 differences (same algebra as the joint operator)."""
    sim = small_sim
    sys_tr = WhitenedSystem.from_normal_eqs(sim.train[:3], sim.d_ln_lam)
    model = sim.truth
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    z = torch.as_tensor(sim.z)
    tau = torch.as_tensor(sim.tau)
    w = torch.as_tensor(sim.w)
    with torch.no_grad():
        S = atom_responses(model, sys_tr, z, tau, **kw)
        f = sys_tr.fluxes(S, w).numpy()
    for e, eq in enumerate(sim.train[:3]):
        fe, fe2 = f[:, e], 1.1 * f[:, e]
        lw = lambda v: float(np.sum((eq.L_factor @ v - eq.y_target) ** 2))  # noqa: E731
        quad = lambda v: float(v @ eq.G @ v - 2 * eq.b @ v)  # noqa: E731
        assert lw(fe2) - lw(fe) == pytest.approx(quad(fe2) - quad(fe), rel=1e-6)


def test_polish_returns_its_best_state(small_sim):
    """A too-large template rate makes Adam overshoot; the polish still never ends above where it started."""
    from learned_rest_frame import ShiftGauge, polish

    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    model = LearnedRestFrameSpectra.from_templates(
        make_smacs_four_latent_spectral_model()
    )
    N = tr.n_atoms
    z = torch.as_tensor(sim.z)
    tau = torch.as_tensor(sim.tau)
    w = torch.full((N, 4), float(np.median(sim.w.sum(1))) / 4, dtype=torch.float64)
    cfg = PopulationFitConfig(polish_steps=40, lr_template=0.5, lr_atoms=0.2)
    zp, tp, wp, rec = polish(
        model,
        tr,
        z,
        tau,
        w,
        cfg=cfg,
        learn_templates=True,
        gauge=ShiftGauge.from_model(model),
        **kw,
    )
    assert rec["objective_end"] == pytest.approx(rec["objective_best"], rel=1e-9)
    assert rec["objective_end"] <= rec["objective_start"]


def test_neighbour_field_keeps_the_scored_sources():
    a = make_sim_field(
        n_atoms=8,
        n_cluster=3,
        n_star=1,
        n_spx_train=4,
        n_spx_held=2,
        seed=5,
        n_grid=256,
    )
    b = make_sim_field(
        n_atoms=8,
        n_cluster=3,
        n_star=1,
        n_spx_train=4,
        n_spx_held=2,
        seed=5,
        n_grid=256,
        n_hidden=20,
    )
    c = make_sim_field(
        n_atoms=8,
        n_cluster=3,
        n_star=1,
        n_spx_train=4,
        n_spx_held=2,
        seed=5,
        n_grid=256,
        n_hidden=20,
        fit_hidden=True,
    )
    assert np.allclose(a.z, b.z) and np.allclose(a.w, b.w) and len(b.z) == 8
    assert len(c.z) == 28 and c.is_primary.sum() == 8 and np.allclose(c.z[:8], a.z)
    assert b.train[0].G.shape == (8, 8) and c.train[0].G.shape == (28, 28)
    # the neighbours' light is in the data: the same pixels, a different target
    assert not np.allclose(a.train[0].b, b.train[0].b)


def test_anchored_learning_removes_the_template_bias(small_sim):
    """Frozen hand-typed templates bias the z = 0.39 cluster high (bump too blue); learning the templates with
    cross-fitted anchors removes most of it on members it never saw, and lowers the held-out chi2."""
    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    ho = WhitenedSystem.from_normal_eqs(sim.heldout, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    common = dict(
        rounds=3, polish_steps=150, verbose=False, z_grid=np.linspace(-0.02, 2.5, 64)
    )
    frozen = fit_population(
        make_smacs_four_latent_spectral_model(),
        tr,
        cfg=PopulationFitConfig(learn_templates=False, **common),
        **kw,
    )
    gal = np.flatnonzero(~sim.is_star)
    known = {int(i): float(sim.z[i]) for i in gal}
    cf = cross_fit_anchored(
        lambda: LearnedRestFrameSpectra.from_templates(
            make_smacs_four_latent_spectral_model()
        ),
        tr,
        known,
        cfg=PopulationFitConfig(learn_templates=True, gauge=0.0, **common),
        log=lambda *_: None,
        **kw,
    )
    cl = sim.is_cluster
    dz_f = np.median((frozen["z"].numpy()[cl] - sim.z[cl]) / (1 + sim.z[cl]))
    dz_l = np.median((cf["z"].numpy()[cl] - sim.z[cl]) / (1 + sim.z[cl]))
    assert abs(dz_l) < abs(dz_f)
    f0 = cf["fits"][0]
    ho_f = float(
        system_chi2(
            make_smacs_four_latent_spectral_model(),
            ho,
            frozen["z"],
            frozen["tau"],
            frozen["w"],
            **kw,
        ).sum()
    )
    ho_l = float(system_chi2(f0["model"], ho, f0["z"], f0["tau"], f0["w"], **kw).sum())
    assert ho_l < ho_f


def test_atom_responses_of_a_subset(small_sim):
    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    z = torch.as_tensor(sim.z)
    tau = torch.as_tensor(sim.tau)
    idx = torch.tensor([5, 0, 3])
    with torch.no_grad():
        full = atom_responses(sim.truth, tr, z, tau, **kw)
        part = atom_responses(sim.truth, tr, z, tau, **kw, idx=idx)
    assert torch.allclose(part, full[idx], rtol=1e-12, atol=0)


def test_polish_revives_a_zero_weight_atom_and_keeps_z_in_bounds(small_sim):
    """An atom entering the polish at zero weight comes back (projected steps on a Fisher flux scale); z stays
    inside its bounds."""
    from learned_rest_frame import polish

    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    model = make_smacs_four_latent_spectral_model()
    z = torch.as_tensor(sim.z).clone()
    tau = torch.as_tensor(sim.tau).clone()
    w = torch.as_tensor(sim.w).clone()
    n = int(np.argmax(sim.w.sum(1)))
    w[n] = 0.0
    z[0] = 0.0  # on the lower bound below: the descent must not push it outside
    cfg = PopulationFitConfig(polish_steps=150, z_bounds=(0.0, 6.0), lr_atoms=0.05)
    zp, tp, wp, rec = polish(
        model, tr, z, tau, w, cfg=cfg, learn_templates=False, gauge=None, **kw
    )
    # steps are a fraction of the atom's 1-sigma flux: it climbs many sigma (the grid sweep makes large moves)
    from learned_rest_frame import flux_scale

    with torch.no_grad():
        sig = flux_scale(tr, atom_responses(model, tr, z, tau, **kw))
    assert float(wp[n].sum()) > 10 * float(sig[n])
    assert float(zp.min()) >= 0.0 and float(zp.max()) <= 6.0
    assert (tp >= 0).all() and (wp >= 0).all()
    assert rec["objective_end"] <= rec["objective_start"]


def test_discrepancy_scales_weigh_exposures_by_their_misfit():
    """With a scene model that misses the galaxies' colour gradients, the broadband free-flux fits sit far
    above the noise; the pooled maximum-likelihood scale divides those rows, SPHEREx (unresolved) keeps 1, and
    a clean field keeps every scale at 1."""
    from learned_rest_frame import discrepancy_scales

    kw = dict(n_atoms=10, n_cluster=3, n_star=1, n_spx_train=6, n_spx_held=2, seed=4)
    clean = make_sim_field(n_grid=256, **kw)
    assert np.allclose(discrepancy_scales(clean.train), 1.0, atol=0.25)
    sim = make_sim_field(n_grid=256, bb_shape_error=0.6, bb_snr=600, **kw)
    sc = discrepancy_scales(sim.train)
    bb = np.array([eq.kind == "broadband" for eq in sim.train])
    assert sc[bb].min() > 5.0 and np.allclose(sc[~bb], 1.0, atol=0.25)
    plain = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    scaled = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam, discrepancy=True)
    f = torch.rand(plain.n_atoms, plain.n_exp, dtype=torch.float64)
    ratio = scaled.per_exposure_loss(f) / plain.per_exposure_loss(f)
    assert torch.allclose(ratio, torch.as_tensor(1.0 / sc), rtol=1e-10)
    assert torch.allclose(scaled.gdiag * scaled.var_scale[:, None], plain.gdiag)


def _pixel_eq(A, y, name, group, kind="broadband"):
    """Whitened normal equation of unit-variance pixels y ~ A f."""
    from sim_rest_frame import SimNormalEq

    G = A.T @ A
    b = A.T @ y
    ev, U = np.linalg.eigh(G)
    sq = np.sqrt(ev)
    return SimNormalEq(
        name=name,
        kind=kind,
        G=G,
        b=b,
        trans_nl=torch.ones(A.shape[1], 3),
        L_factor=sq[:, None] * U.T,
        y_target=(U.T @ b) / sq,
        group=group,
    )


def test_flux_floor_is_the_exact_marginal():
    """The floor is one flux error per atom shared by the exposures of a filter: the merged, marginalised
    equation equals (G^-1 + D)^-1 of the summed information, and its -2 ln likelihood changes with eps
    exactly as the pixel-space Gaussian with covariance I + A D A^T does."""
    import dataclasses

    from learned_rest_frame import (
        flux_floor_nll,
        flux_floor_reference,
        marginalise_flux_floor,
    )

    rng = np.random.default_rng(2)
    N = 6
    A1, A2 = rng.normal(size=(40, N)), rng.normal(size=(30, N))
    f = rng.uniform(1, 5, N)
    y1, y2 = A1 @ f + rng.normal(size=40), A2 @ f + rng.normal(size=30)
    e1 = _pixel_eq(A1, y1, "F150W_0", "F150W")
    e2 = _pixel_eq(A2, y2, "F150W_1", "F150W")
    spx = dataclasses.replace(e1, kind="spherex_lvf", name="spx", group="spherex_lvf")
    out = marginalise_flux_floor([e1, spx, e2], 0.1)
    assert [o.name for o in out] == ["F150W", "spx"] and out[1] is spx
    Gs, bs = e1.G + e2.G, e1.b + e2.b
    d = 0.1 * np.abs(np.linalg.solve(Gs, bs))
    assert np.allclose(flux_floor_reference(out[0]), d / 0.1)
    G_ref = np.linalg.inv(np.linalg.inv(Gs) + np.diag(d**2))
    assert np.allclose(out[0].G, G_ref, rtol=1e-8, atol=1e-10)
    assert np.allclose(out[0].b, G_ref @ np.linalg.solve(Gs, bs), rtol=1e-8)

    A = np.concatenate([A1, A2])
    y = np.concatenate([y1, y2])
    fm = f * rng.uniform(0.9, 1.1, N)

    def pixel_nll(eps):
        D = np.diag((eps / 0.1 * d) ** 2)
        C = np.eye(A.shape[0]) + A @ D @ A.T
        r = y - A @ fm
        return r @ np.linalg.solve(C, r) + np.linalg.slogdet(C)[1]

    from learned_rest_frame import merge_broadband_groups

    merged = merge_broadband_groups([e1, e2])[0]
    for ea, eb in [(0.01, 0.1), (0.05, 0.3)]:
        assert np.isclose(
            flux_floor_nll(merged, fm, eb) - flux_floor_nll(merged, fm, ea),
            pixel_nll(eb) - pixel_nll(ea),
            rtol=1e-7,
        )


def test_fit_flux_floor_recovers_the_injected_error():
    """Fluxes biased by a shared fractional error of 5 % in one filter and none in another, at S/N ~ 1000:
    maximum likelihood finds ~0.05 and a floor at its lower bound."""
    from learned_rest_frame import fit_flux_floor

    rng = np.random.default_rng(5)
    N = 200
    f = rng.uniform(300, 3000, N)
    eqs = []
    for g, eps in [("F090W", 0.05), ("F444W", 0.0)]:
        fb = f * (1 + eps * rng.normal(size=N))
        for k in range(2):
            A = np.diag(rng.uniform(0.5, 1.5, N))
            eqs.append(_pixel_eq(A, A @ fb + rng.normal(size=N), f"{g}_{k}", g))
    got = fit_flux_floor(eqs, {"F090W": f, "F444W": f})
    assert 0.04 < got["F090W"] < 0.06
    assert got["F444W"] < 2e-3


def test_robust_flux_errors_flag_the_outliers():
    """Fluxes with a 3 % shared error, and 10 % of the atoms off by a factor 2-4: the Student-t EM keeps eps
    near 0.03 and gives the outliers small weights, where one Gaussian scale per filter is pulled up by them
    (the v4 failure)."""
    from learned_rest_frame import fit_flux_floor, fit_robust_flux_errors

    rng = np.random.default_rng(11)
    N = 300
    f = rng.uniform(300, 3000, N)
    fb = f * (1 + 0.03 * rng.normal(size=N))
    bad = rng.choice(N, 30, replace=False)
    fb[bad] *= rng.choice([0.25, 0.5, 2.0, 4.0], bad.size)
    eqs = []
    for k in range(2):
        A = np.diag(rng.uniform(0.5, 1.5, N))
        eqs.append(_pixel_eq(A, A @ fb + rng.normal(size=N), f"F150W_{k}", "F150W"))
    gauss = fit_flux_floor(eqs, {"F150W": f})["F150W"]
    rob = fit_robust_flux_errors(eqs, {"F150W": f}, nu=4.0)
    assert gauss > 0.2
    assert 0.02 < rob.eps["F150W"] < 0.045
    u = rob.u["F150W"]
    good = np.setdiff1d(np.arange(N), bad)
    assert np.median(u[good]) > 0.8 and np.max(u[bad]) < 0.05
    # nu = inf: Gaussian EM on the model-flux scale, every weight 1
    g_inf = fit_robust_flux_errors(eqs, {"F150W": f}, nu=float("inf"))
    assert np.all(g_inf.u["F150W"] == 1.0) and g_inf.eps["F150W"] > 0.2


def test_sub_system_and_roughness_cv():
    """sub_system keeps the chi2 of its exposures; select_roughness returns a grid value and one row per
    value, scored on every SPHEREx-like exposure once."""
    from learned_rest_frame import (
        LearnedRestFrameSpectra,
        PopulationFitConfig,
        WhitenedSystem,
        select_roughness,
        sub_system,
        system_chi2,
    )
    from sim_rest_frame import make_sim_field
    from smacs_templates import make_smacs_four_latent_spectral_model

    sim = make_sim_field(n_atoms=8, n_cluster=3, n_spx_train=8, seed=3)
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    fit = {
        "z": torch.as_tensor(sim.z),
        "tau": torch.as_tensor(sim.tau),
        "w": torch.as_tensor(sim.w),
    }
    full = system_chi2(sim.truth, tr, **fit, **kw)
    keep = np.arange(tr.n_exp) % 3 == 0
    part = system_chi2(sim.truth, sub_system(tr, keep), **fit, **kw)
    assert torch.allclose(part, full[torch.as_tensor(keep)])
    cfg = PopulationFitConfig(rounds=1, polish_steps=5, verbose=False)
    best, table = select_roughness(
        lambda: LearnedRestFrameSpectra.from_templates(
            make_smacs_four_latent_spectral_model()
        ),
        tr,
        [0.1, 10.0],
        cfg=cfg,
        log=lambda *a: None,
        **kw,
    )
    n_spx_rows = sum(
        int((tr.row_e == e).sum()) for e, k in enumerate(tr.kinds) if k != "broadband"
    )
    assert best in (0.1, 10.0) and len(table) == 2
    assert all(t["held_rows"] == n_spx_rows for t in table)


def test_profile_nuisance_is_the_exact_shared_fit():
    """Shape-mode nuisance columns shared by a group's exposures and profiled out leave the flux block of the
    joint least-squares fit: the profiled free flux equals the stacked fit's flux coefficients, its inverse
    G equals the flux block of the joint covariance, and the free-fit chi2 and dof match."""
    from sim_rest_frame import whitened_normal_eq

    from learned_rest_frame import profile_nuisance

    rng = np.random.default_rng(3)
    N, K, P = 4, 3, 60
    trans = torch.ones(N, 5, dtype=torch.float64)
    exps, Ms, Ds, ys = [], [], [], []
    for e in range(2):
        M = rng.normal(size=(P, N))
        D = rng.normal(size=(P, K))
        y = (
            M @ np.array([1.0, 2.0, 0.5, 3.0])
            + D @ np.array([0.3, -0.2, 0.1])
            + rng.normal(size=P)
        )
        exps.append(
            whitened_normal_eq(
                M,
                y,
                np.ones(P),
                trans,
                name=f"F1_{e}",
                kind="broadband",
                bg_free=False,
                group="F1",
                D=D,
            )
        )
        Ms.append(M)
        Ds.append(D)
        ys.append(y)
    (merged,) = profile_nuisance(exps)
    A = np.hstack([np.vstack(Ms), np.vstack(Ds)])
    y = np.concatenate(ys)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    f_free = np.linalg.solve(merged.G, merged.b)
    np.testing.assert_allclose(f_free, coef[:N], rtol=1e-10)
    np.testing.assert_allclose(
        np.linalg.inv(merged.G), np.linalg.inv(A.T @ A)[:N, :N], rtol=1e-10
    )
    resid = y - A @ coef
    assert merged.chi2_free == pytest.approx(float(resid @ resid), rel=1e-9)
    assert merged.dof_free == 2 * P - N - K
    assert merged.name == "F1" and merged.group == "F1"
    # per exposure, each profiles its own amplitudes
    c0, *_ = np.linalg.lstsq(np.hstack([Ms[0], Ds[0]]), ys[0], rcond=None)
    np.testing.assert_allclose(
        np.linalg.solve(exps[0].G, exps[0].b), c0[:N], rtol=1e-10
    )


def test_size_modes_remove_the_size_bias():
    """A galaxy whose true size differs from the fitted one: its free flux is biased by 10-40 % without shape
    modes; size modes (zero-flux derivatives in ln size) cut the bias at every order, and second order
    recovers it to < 0.5 % for |d ln sigma^2| ~ 0.2 (5 % at 0.7: large mismatches need a refit of the size)."""
    from sim_rest_frame import _gauss_cols, _gauss_size_modes, whitened_normal_eq

    c = np.arange(-4.0, 4.0 + 1e-9, 0.1)
    xx, yy = np.meshgrid(c, c, indexing="xy")
    px = np.stack([xx.ravel(), yy.ravel()], -1)
    pos = np.zeros((1, 2))
    s_fit = np.array([0.45])
    trans = torch.ones(1, 5, dtype=torch.float64)
    for s_true, tol in ((0.4, 0.005), (0.5, 0.005), (0.65, 0.06), (0.33, 0.04)):
        y = 100.0 * _gauss_cols(px, pos, s_true, 0.1)[:, 0]
        M = _gauss_cols(px, pos, s_fit, 0.1)
        f = {}
        for order in (0, 1, 2):
            D = _gauss_size_modes(px, pos, s_fit, 0.1, order) if order else None
            eq = whitened_normal_eq(
                M,
                y,
                np.full(y.size, 1e-4),
                trans,
                name="x_0",
                kind="broadband",
                group="x",
                D=D,
            )
            f[order] = float(np.linalg.solve(eq.G, eq.b)[0])
        bias = [abs(f[k] / 100.0 - 1.0) for k in (0, 1, 2)]
        assert bias[0] > 0.1
        assert bias[2] < bias[1] < bias[0]
        assert bias[2] < tol
    # every mode carries zero flux (pixel-summed, on a grid that holds the profile)
    D = _gauss_size_modes(px, pos, s_fit, 0.1, 2)
    np.testing.assert_allclose(D.sum(0), 0.0, atol=1e-6)


def _toy_system(blocks: list[tuple[np.ndarray, np.ndarray]]) -> WhitenedSystem:
    """A WhitenedSystem straight from per-exposure whitened factors (L_e, y_e) (no spectra involved)."""
    N = blocks[0][0].shape[1]
    L = torch.as_tensor(np.concatenate([b[0] for b in blocks]))
    y = torch.as_tensor(np.concatenate([b[1] for b in blocks]))
    row_e = torch.as_tensor(
        np.concatenate([np.full(len(b[1]), e) for e, b in enumerate(blocks)])
    )
    E = len(blocks)
    gd = torch.stack([torch.as_tensor(np.sum(b[0] ** 2, 0)) for b in blocks])
    return WhitenedSystem(
        L=L,
        y=y,
        row_e=row_e,
        wtrans=torch.ones((E, N, 3), dtype=torch.float64),
        gdiag=gd,
        names=[f"e{e}" for e in range(E)],
        kinds=["broadband"] * E,
        const=torch.zeros(E, dtype=torch.float64),
    )


def test_marginal_free_fluxes_is_the_exact_profile():
    """fhat and p are the minimiser and curvature of each atom's chi2 with every other atom's flux profiled
    (brute-force projection); an atom an exposure does not see, or cannot tell from a neighbour, has p = 0."""
    from learned_rest_frame import marginal_free_fluxes

    rng = np.random.default_rng(0)
    L0 = rng.normal(size=(7, 4))
    y0 = rng.normal(size=7)
    L1 = rng.normal(size=(6, 4))
    L1[:, 1] = L1[:, 0]  # atoms 0 and 1 identical in exposure 1
    L1[:, 3] = 0.0  # atom 3 unseen by exposure 1
    y1 = rng.normal(size=6)
    fhat, p = marginal_free_fluxes(_toy_system([(L0, y0), (L1, y1)]))
    for e, (Le, ye) in enumerate([(L0, y0), (L1, y1)]):
        for n in range(4):
            c = Le[:, n]
            others = np.delete(Le, n, axis=1)
            Q, _ = np.linalg.qr(others)
            rank = np.linalg.matrix_rank(others)
            Q = Q[:, :rank]
            c_perp = c - Q @ (Q.T @ c)
            y_perp = ye - Q @ (Q.T @ ye)
            p_ref = float(c_perp @ c_perp)
            if p_ref < 1e-12 * float(c @ c + 1.0):
                assert float(p[n, e]) == 0.0
                continue
            assert float(p[n, e]) == pytest.approx(p_ref, rel=1e-9)
            assert float(fhat[n, e]) == pytest.approx(
                float(c_perp @ y_perp) / p_ref, rel=1e-8
            )
    assert float(p[0, 1]) == 0.0 and float(p[1, 1]) == 0.0 and float(p[3, 1]) == 0.0
    assert float(p[2, 1]) > 0.0


def test_deblended_start_beats_the_zero_start_in_blends():
    """A dense field (24 sources in 8"), true spectra: from the deblended start two rounds reach a chi2 several
    times lower, with no more redshift outliers, than from zero, where the first atom of each blend visited
    takes the blend's light (seed 1: 3.1e3 vs 6.0e4, 9 % vs 32 % outliers)."""
    sim = make_sim_field(
        n_atoms=24,
        n_cluster=8,
        n_star=2,
        n_spx_train=16,
        n_spx_held=4,
        seed=1,
        n_grid=512,
        half_arcsec=4.0,
        bb_snr=300.0,
    )
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    gal = ~sim.is_star
    out = {}
    for start in ("zero", "deblended"):
        cfg = PopulationFitConfig(
            learn_templates=False,
            rounds=2,
            polish_steps=40,
            z_grid=np.linspace(0, 2.5, 51),
            tau_grid=np.array([0.0, 0.5]),
            start=start,
            verbose=False,
        )
        fit = fit_population(sim.truth, tr, cfg=cfg, **kw)
        d = (fit["z"].numpy() - sim.z) / (1 + sim.z)
        out[start] = (fit["chi2_train_total"], float(np.mean(np.abs(d[gal]) > 0.15)))
    assert out["deblended"][0] < 0.25 * out["zero"][0]
    assert out["deblended"][1] <= out["zero"][1]
    with pytest.raises(ValueError):
        fit_population(
            sim.truth, tr, cfg=PopulationFitConfig(start="nope", verbose=False), **kw
        )


def test_anchor_gauge_holds_the_features_the_anchors_registered(small_sim):
    """After the warmup, a shift gauge registered on the warmed-up templates keeps atoms with free redshifts
    from shifting the continuum features again; without it nothing is recorded or penalised."""
    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    gal = np.flatnonzero(~sim.is_star)
    anchors = {int(i): float(sim.z[i]) for i in gal[::2]}
    common = dict(
        rounds=3,
        polish_steps=80,
        verbose=False,
        z_grid=np.linspace(-0.02, 2.5, 64),
        learn_templates=True,
        gauge=0.0,
        anchor_warmup=1,
    )
    shifts = {}
    for weight in (0.0, 1e4):
        model = LearnedRestFrameSpectra.from_templates(
            make_smacs_four_latent_spectral_model()
        )
        fit = fit_population(
            model,
            tr,
            cfg=PopulationFitConfig(anchor_gauge=weight, **common),
            anchors=anchors,
            **kw,
        )
        rounds = [h for h in fit["history"] if h["round"] != "final"]
        shifts[weight] = [h.get("shift_equivalent_ln") for h in rounds]
    assert all(s is None for s in shifts[0.0])
    # warmup round: anchored atoms only, nothing registered yet
    assert shifts[1e4][0] is None
    held = np.abs(np.array(shifts[1e4][1:]))
    assert held.max() < 2e-3  # ln-wavelength, i.e. under 0.2 % in (1 + z)


def test_known_dust_is_held_by_every_step(small_sim):
    """Known dust depths (`dust`) are held exactly by the deblended start, every sweep and every polish step,
    alone (redshift free) or with a known redshift, at a value off the tau grid; other atoms stay free."""
    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    gal = np.flatnonzero(~sim.is_star)
    both, dust_only, z_only = int(gal[0]), int(gal[1]), int(gal[2])
    anchors = {both: float(sim.z[both]), z_only: float(sim.z[z_only])}
    dust = {both: 0.45, dust_only: 0.45}
    z_grid = np.linspace(-0.02, 2.5, 64)
    fit = fit_population(
        make_smacs_four_latent_spectral_model(),
        tr,
        cfg=PopulationFitConfig(
            rounds=2,
            polish_steps=30,
            verbose=False,
            z_grid=z_grid,
            learn_templates=False,
            start="deblended",
        ),
        anchors=anchors,
        dust=dust,
        **kw,
    )
    for n, t in dust.items():
        assert float(fit["tau"][n]) == t
    for n, z in anchors.items():
        assert float(fit["z"][n]) == z
    free = [i for i in range(tr.n_atoms) if i not in dust]
    assert (fit["tau"][free] != 0.45).all()
    # a sweep alone: the dust-only atom searches the redshift grid at its known depth
    z, tau, w, _ = grid_sweep(
        make_smacs_four_latent_spectral_model(),
        tr,
        torch.zeros(tr.n_atoms, dtype=torch.float64),
        torch.zeros(tr.n_atoms, dtype=torch.float64),
        torch.zeros((tr.n_atoms, 4), dtype=torch.float64),
        z_grid=z_grid,
        tau_grid=np.array([0.0, 0.3, 0.7]),
        anchors=anchors,
        dust=dust,
        **kw,
    )
    assert float(tau[dust_only]) == 0.45 and float(tau[both]) == 0.45
    assert np.isclose(z_grid, float(z[dust_only])).any()
    assert float(z[both]) == anchors[both]


def test_dust_colour_change_measures_a_reddening():
    """A template reddened by exp(-delta a(lambda_rest)) on its components reads delta; the other templates 0."""
    ref = LearnedRestFrameSpectra.from_templates(
        make_smacs_four_latent_spectral_model()
    )
    red = LearnedRestFrameSpectra.from_templates(
        make_smacs_four_latent_spectral_model()
    )
    with torch.no_grad():
        a = red.eval_attenuation_curve(red.comb_centers)
        red.latent_logits[0] -= 0.4 * a
    got = dust_colour_change(red, ref)
    assert abs(got[0] - 0.4) < 1e-9
    assert np.abs(got[1:]).max() < 1e-12
