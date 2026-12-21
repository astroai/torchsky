"""Smoke test of the learned rest-frame Stage S2 runner's pieces on synthetic exposures, and of the spec-z
matching (tangent-plane round trip; xmatcher when installed)."""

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

from learned_rest_frame import (  # noqa: E402
    LearnedRestFrameSpectra,
    PopulationFitConfig,
    WhitenedSystem,
    fit_population,
)
from psf_models import make_gaussian_optical_psf  # noqa: E402
from run_stage_s2_spherex_learned import (  # noqa: E402
    build_normal_eqs,
    heldout_pixel_chi2,
    load_stage1,
    normal_eq_torch,
    save_stage1,
    scoreboard_lines,
    scoreboard_row,
)
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402
from space_loaders import SpherexExposureBundle, TorchskyTangentWCS  # noqa: E402
from specz_xmatch import redshift_scores, tangent_to_radec  # noqa: E402
from spherex_joint_operator import (  # noqa: E402
    build_exposure_normal_eq,
    make_shared_ln_lambda_grid,
    predict_exposure_from_spectral_fit,
)
from stage1_solver import ExposureSpec, LinearTangentWCS, SkyAtoms  # noqa: E402


def _atoms() -> SkyAtoms:
    pos = np.array([[-3.0, 1.0], [2.5, -1.5], [0.5, 4.0], [4.0, 3.0]])
    n = len(pos)
    return SkyAtoms(
        pos_sky=pos,
        vel_sky=np.zeros((n, 2)),
        cov_sky=np.zeros((n, 2, 2)),
        is_point=np.ones(n, bool),
        weights=np.ones((n, 1)),
        birth_order=np.zeros(n, np.int64),
    )


def _scene():
    """Four atoms with known spectra, and builders of synthetic broadband and SPHEREx exposures of them."""
    rng = np.random.default_rng(7)
    atoms = _atoms()
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.72, lam_max_um=11.5, n_grid=512
    )
    ref_rest = torch.linspace(
        math.log(0.72) - math.log(3.6), math.log(11.5), 64, dtype=torch.float64
    )
    truth = make_smacs_four_latent_spectral_model()
    z_t = np.array([0.39, 0.39, 1.2, 0.0])
    tau_t = np.zeros(4)
    w_t = np.array([[30.0, 1, 1, 1], [20, 2, 1, 1], [3, 15, 5, 1], [0, 0, 0, 40]])

    def bb(fname: str, i: int) -> ExposureSpec:
        e = ExposureSpec(
            name=f"{fname}_{i}",
            y=np.zeros((40, 40)),
            mask=np.ones((40, 40), bool),
            var0=np.full((40, 40), 0.04),
            basis=make_gaussian_optical_psf(sigma_pix=1.0, oversample=4, half_native=5),
            wcs=LinearTangentWCS(H=40, W=40, pix_scale_arcsec=0.3),
            surface_brightness=False,
        )
        mu, _ = predict_exposure_from_spectral_fit(
            truth,
            atoms,
            z_t,
            tau_t,
            w_t,
            e,
            filter_name=fname,
            ln_lam=ln_lam,
            d_ln_lam=d_ln,
            ref_rest_ln_grid=ref_rest,
            profile_background=False,
        )
        e.y = mu + 0.7 + rng.normal(0, 0.2, mu.shape)
        return e

    def spx(i: int) -> SpherexExposureBundle:
        e = ExposureSpec(
            name=f"spx_{i}",
            y=np.zeros((6, 6)),
            mask=np.ones((6, 6), bool),
            var0=np.full((6, 6), 0.01),
            basis=make_gaussian_optical_psf(sigma_pix=0.5, oversample=4, half_native=3),
            wcs=LinearTangentWCS(H=6, W=6, pix_scale_arcsec=6.2),
            surface_brightness=False,
        )
        lam = np.full((6, 6), 0.8 + 0.25 * i) * (1 + 0.004 * np.arange(6))[None, :]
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
            truth,
            atoms,
            z_t,
            tau_t,
            w_t,
            b,
            ln_lam=ln_lam,
            d_ln_lam=d_ln,
            ref_rest_ln_grid=ref_rest,
            profile_background=False,
        )
        e.y = mu + 0.2 + rng.normal(0, 0.1, mu.shape)
        return b

    return atoms, ln_lam, d_ln, ref_rest, bb, spx


def test_runner_pieces_on_synthetic_exposures():
    atoms, ln_lam, d_ln, ref_rest, bb, spx = _scene()

    bb_train = [(bb(f, 0), f) for f in ("F090W", "F150W", "F277W", "F444W")]
    spx_train = [spx(i) for i in range(10)]
    spx_tune = [spx(i) for i in (10, 11)]
    f200 = [bb("F200W", 1)]
    tr = WhitenedSystem.from_normal_eqs(
        build_normal_eqs(atoms, bb_train, spx_train, ln_lam, d_ln, "cpu"), d_ln
    )
    assert tr.n_exp == 14 and tr.n_atoms == 4
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref_rest)
    cfg = PopulationFitConfig(
        rounds=1, polish_steps=20, verbose=False, z_grid=np.linspace(0, 2, 41)
    )
    model = LearnedRestFrameSpectra.from_templates(
        make_smacs_four_latent_spectral_model()
    )
    fit = fit_population(model, tr, cfg=cfg, **kw)
    assert torch.isfinite(fit["z"]).all()
    hp = heldout_pixel_chi2(
        model,
        atoms,
        fit,
        [(b, None) for b in spx_tune] + [(e, "F200W") for e in f200],
        ln_lam,
        d_ln,
        ref_rest,
        "cpu",
    )
    assert hp["spherex_median_chi2"] is not None and np.isfinite(
        hp["f200w_median_chi2"]
    )
    assert hp["f200w_median_chi2"] < hp["f200w_median_null"]

    # flux floor on the real normal equations: two exposures per filter merge into one, the ML floor is
    # bounded, and the unseen filter's flux ratios are scored on its merged exposures
    from learned_rest_frame import estimate_flux_floor, heldout_flux_ratios

    filters = ("F090W", "F150W", "F277W", "F444W")
    eqs = build_normal_eqs(
        atoms,
        bb_train + [(bb(f, 2), f) for f in filters],
        spx_train,
        ln_lam,
        d_ln,
        "cpu",
    )
    hand = make_smacs_four_latent_spectral_model()
    floor, trace = estimate_flux_floor(
        eqs,
        lambda s: fit_population(hand, s, cfg=cfg, **kw),
        hand,
        iters=1,
        **kw,
    )
    assert set(floor) == set(filters) and len(trace) == 1
    assert all(1e-4 <= v <= 1.0 for v in floor.values())
    floored = WhitenedSystem.from_normal_eqs(eqs, d_ln, flux_floor=floor)
    assert floored.n_exp == 4 + 10 and floored.names[:4] == sorted(filters)
    ho_eqs = build_normal_eqs(
        atoms,
        [(e, "F200W") for e in f200 + [bb("F200W", 3)]],
        spx_tune,
        ln_lam,
        d_ln,
        "cpu",
    )
    ho = WhitenedSystem.from_normal_eqs(ho_eqs, d_ln)
    ratio = heldout_flux_ratios(model, ho, ho_eqs, fit, **kw)
    assert ratio["F200W"]["n"] >= 1 and np.isfinite(ratio["F200W"]["median_ln_ratio"])

    # shape modes (--shape-modes): broadband exposures carry them, SPHEREx none; per filter they merge into
    # one equation, which the floor and the held-out scores take as they take the merged floor equations
    from learned_rest_frame import profile_nuisance

    modes = ("shift", "cov", "size2")
    eqs_m = build_normal_eqs(
        atoms,
        bb_train + [(bb(f, 2), f) for f in filters],
        spx_train,
        ln_lam,
        d_ln,
        "cpu",
        shape_modes=modes,
    )
    assert all((eq.nuisance is not None) == (eq.kind == "broadband") for eq in eqs_m)
    merged = profile_nuisance(eqs_m)
    assert [eq.name for eq in merged if eq.kind == "broadband"] == list(filters)
    floor_m, _ = estimate_flux_floor(
        merged,
        lambda s: fit_population(hand, s, cfg=cfg, **kw),
        hand,
        iters=1,
        **kw,
    )
    assert set(floor_m) == set(filters)
    ho_m = profile_nuisance(
        build_normal_eqs(
            atoms,
            [(e, "F200W") for e in f200 + [bb("F200W", 3)]],
            spx_tune,
            ln_lam,
            d_ln,
            "cpu",
            shape_modes=modes,
        )
    )
    ho_sys_m = WhitenedSystem.from_normal_eqs(ho_m, d_ln)
    assert ho_sys_m.n_exp == 1 + len(spx_tune)
    ratio_m = heldout_flux_ratios(model, ho_sys_m, ho_m, fit, **kw)
    assert np.isfinite(ratio_m["F200W"]["median_ln_ratio"])

    # --start deblended on the runner's own systems (background profiled; shape modes merged per filter):
    # every atom starts from its exact marginal fluxes, and the fit ends finite
    from dataclasses import replace

    for sys_d in (tr, WhitenedSystem.from_normal_eqs(merged, d_ln)):
        fit_d = fit_population(model, sys_d, cfg=replace(cfg, start="deblended"), **kw)
        assert torch.isfinite(fit_d["z"]).all() and torch.isfinite(fit_d["w"]).all()
        assert np.isfinite(fit_d["chi2_train_total"])

    # --shape-iters: each filter's shapes refitted first; still one equation per filter, and the refit can
    # only lower the merged free-flux chi2 (the data were drawn from these shapes, so it stays close)
    with pytest.raises(ValueError):
        build_normal_eqs(atoms, bb_train, spx_train, ln_lam, d_ln, "cpu", shape_iters=1)
    pairs = bb_train + [(bb(f, 3), f) for f in filters]
    ref_eqs = profile_nuisance(
        build_normal_eqs(atoms, pairs, [], ln_lam, d_ln, "cpu", shape_modes=modes)
    )
    eqs_g = profile_nuisance(
        build_normal_eqs(
            atoms, pairs, [], ln_lam, d_ln, "cpu", shape_modes=modes, shape_iters=2
        )
    )
    assert [eq.name for eq in eqs_g] == list(filters)
    by_name = {eq.name: eq for eq in ref_eqs}
    for eq in eqs_g:
        if eq.kind == "broadband":
            ref = by_name[eq.name]
            assert eq.dof_free == ref.dof_free
            assert eq.chi2_free <= ref.chi2_free * (1 + 1e-9)


def test_chunked_normal_equations_match_the_reference():
    """The chunked builder (exact background-profiling identity) gives the reference builder's G and b."""
    rng = np.random.default_rng(3)
    atoms = _atoms()
    e = ExposureSpec(
        name="bb",
        y=rng.normal(0.5, 0.3, (40, 40)),
        mask=rng.uniform(size=(40, 40)) > 0.1,
        var0=rng.uniform(0.02, 0.08, (40, 40)),
        basis=make_gaussian_optical_psf(sigma_pix=1.0, oversample=4, half_native=5),
        wcs=LinearTangentWCS(H=40, W=40, pix_scale_arcsec=0.3),
        surface_brightness=False,
    )
    t = torch.ones((atoms.n_atoms, 8), dtype=torch.float64)
    ref = build_exposure_normal_eq(atoms, e, t)
    new = normal_eq_torch(atoms, e, t, kind="broadband", device="cpu", chunk=333)
    # a tiny work budget forces the smallest chunks: same result
    tiny = normal_eq_torch(atoms, e, t, kind="broadband", device="cpu", work_bytes=1.0)
    assert np.allclose(tiny.G, ref.G, rtol=1e-9, atol=1e-9 * np.abs(ref.G).max())
    assert np.allclose(new.G, ref.G, rtol=1e-9, atol=1e-9 * np.abs(ref.G).max())
    assert np.allclose(new.b, ref.b, rtol=1e-9, atol=1e-9 * np.abs(ref.b).max())
    f = rng.uniform(0, 3, atoms.n_atoms)
    lw = lambda q: float(np.sum((q.L_factor @ f - q.y_target) ** 2))  # noqa: E731
    assert lw(new) == pytest.approx(lw(ref), rel=1e-8)


def test_tangent_round_trip_and_scores():
    ra0, dec0 = 110.8375, -73.4547
    xy = np.array([[0.0, 0.0], [10.0, -5.0], [-30.0, 22.0]])
    ra, dec = tangent_to_radec(xy, ra0, dec0)
    xi, eta = TorchskyTangentWCS._world_to_gnomonic_rad(
        np.radians(ra), np.radians(dec), math.radians(ra0), math.radians(dec0)
    )
    back = np.stack([xi, eta], -1) * (180 * 3600 / math.pi)
    assert np.allclose(back, xy, atol=1e-6)
    sc = redshift_scores(
        {0: 0.40, 1: 0.70, 2: 0.0},
        {
            0: {"z_spec": 0.39, "sep_arcsec": 0.1, "obj": 3},
            1: {"z_spec": 0.80, "sep_arcsec": 0.2, "obj": 4},
        },
    )
    assert sc["galaxies"]["n"] == 2 and sc["cluster"]["n"] == 1


def test_xmatcher_matching():
    pytest.importorskip("xmatcher")
    pytest.importorskip("polars")
    from specz_xmatch import match_atoms_to_specz

    ra0, dec0 = 110.8375, -73.4547
    atoms_xy = np.array([[0.0, 0.0], [10.0, -5.0], [10.3, -5.0], [40.0, 40.0]])
    truth = {
        "objects": [
            {"x_arcsec": 0.2, "y_arcsec": 0.1, "z": 0.39},
            {"x_arcsec": 10.2, "y_arcsec": -5.0, "z": 1.1},
        ]
    }
    m = match_atoms_to_specz(
        atoms_xy, truth, ra0_deg=ra0, dec0_deg=dec0, radius_arcsec=0.8
    )
    assert set(m) == {0, 2}  # atom 2 is nearer object 1 than atom 1; atom 3 has none
    assert m[0]["z_spec"] == pytest.approx(0.39)


def test_measured_filter_curves():
    """Measured JWST throughputs: unit-normalised in d ln(lambda), centred where the filters are, and a missing
    curve fails closed instead of falling back to a top-hat."""
    from spherex_joint_operator import FILTER_CURVE_DIR, build_broadband_bandpass_set

    pytest.importorskip("torchsky.filter_profiles")
    ln, d = make_shared_ln_lambda_grid(lam_min_um=0.72, lam_max_um=11.5, n_grid=1024)
    names = ["F090W", "F150W", "F200W", "F277W", "F444W", "F1000W"]
    bp = build_broadband_bandpass_set(
        names, ln_lam=ln, d_ln_lam=d, curve_dir=FILTER_CURVE_DIR
    )
    centre_um = {
        "F090W": 0.90,
        "F150W": 1.49,
        "F200W": 1.98,
        "F277W": 2.76,
        "F444W": 4.38,
        "F1000W": 9.92,
    }
    for i, n in enumerate(names):
        t = bp.trans[i]
        assert float((t * d).sum()) == pytest.approx(1.0, rel=1e-12)
        assert (t >= 0).all()
        assert math.exp(float((t * d * ln).sum())) == pytest.approx(
            centre_um[n], rel=0.01
        )
    with pytest.raises(FileNotFoundError):
        build_broadband_bandpass_set(
            ["F182M"], ln_lam=ln, d_ln_lam=d, curve_dir=FILTER_CURVE_DIR
        )


def test_spherex_only_fit_scores_every_broadband_filter_as_held_out():
    """--fit-data spherex: the arms train on SPHEREx alone and every JWST exposure is held out; the held-out
    scores and the scoreboard come per filter."""
    from learned_rest_frame import heldout_flux_ratios

    atoms, ln_lam, d_ln, ref_rest, bb, spx = _scene()
    filters = ("F090W", "F150W", "F200W", "F444W")
    bb_held = [(bb(f, 0), f) for f in filters]
    spx_train = [spx(i) for i in range(10)]
    spx_tune = [spx(i) for i in (10, 11)]
    tr_eqs = build_normal_eqs(atoms, [], spx_train, ln_lam, d_ln, "cpu")
    assert {eq.kind for eq in tr_eqs} == {"spherex_lvf"}
    tr = WhitenedSystem.from_normal_eqs(tr_eqs, d_ln)
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref_rest)
    cfg = PopulationFitConfig(
        rounds=1,
        polish_steps=20,
        verbose=False,
        z_grid=np.linspace(0, 2, 41),
        start="deblended",
    )
    model = make_smacs_four_latent_spectral_model()
    fit = fit_population(model, tr, cfg=cfg, **kw)
    assert torch.isfinite(fit["z"]).all()
    ho_eqs = build_normal_eqs(atoms, bb_held, spx_tune, ln_lam, d_ln, "cpu")
    ho = WhitenedSystem.from_normal_eqs(ho_eqs, d_ln)
    hp = heldout_pixel_chi2(
        model,
        atoms,
        fit,
        [(b, None) for b in spx_tune] + bb_held,
        ln_lam,
        d_ln,
        ref_rest,
        "cpu",
    )
    assert sorted(hp["broadband_by_filter"]) == sorted(filters)
    assert hp["f200w_median_chi2"] == hp["broadband_by_filter"]["F200W"]["median_chi2"]
    ratio = heldout_flux_ratios(model, ho, ho_eqs, fit, **kw)
    assert set(ratio) == set(filters)
    rec = {
        "heldout_pixels": hp,
        "heldout_flux_ratio": ratio,
        "train_chi2_whitened": fit["chi2_train_total"],
        "specz": redshift_scores(
            {i: float(fit["z"][i]) for i in range(atoms.n_atoms)},
            {0: {"z_spec": 0.39}, 1: {"z_spec": 0.39}, 2: {"z_spec": 1.2}},
        ),
    }
    row = scoreboard_row(rec)
    assert row["specz"]["galaxies"]["n"] == 3 and row["specz"]["cluster"]["n"] == 2
    lines = scoreboard_lines({"frozen": row})
    assert len(lines) == 1 + len(filters) and lines[0].startswith("frozen: SPHEREx")


def test_stage1_cache_round_trip(tmp_path):
    """--stage1-cache: the atoms and every exposure's sky shift come back; other arguments or exposures fail."""
    atoms = _atoms()
    atoms.cov_sky[1] = np.diag([0.04, 0.02])

    class _E:
        def __init__(self, name, shift):
            self.name = name
            self.wcs = LinearTangentWCS(H=4, W=4, pix_scale_arcsec=0.3)
            self.wcs.extra_shift_sky = shift

    exps = [_E("a", (0.01, -0.02)), _E("b", (0.0, 0.03))]
    key = {"splits": "s.json", "half_arcsec": 16.0, "s1_rounds": 12}
    path = str(tmp_path / "s1.npz")
    s1 = {
        "converged": False,
        "rounds": 12,
        "exposures": [{"name": "a", "chi2_model": 3.0}],
    }
    save_stage1(path, atoms, exps, [{"name": "a", "ok": True}], s1, 653, key)
    fresh = [_E("a", (0.0, 0.0)), _E("b", (0.0, 0.0))]
    got, reg, s1_got, n = load_stage1(path, fresh, key)
    assert n == 653 and s1_got == s1 and reg == [{"name": "a", "ok": True}]
    assert np.array_equal(got.pos_sky, atoms.pos_sky) and np.array_equal(
        got.cov_sky, atoms.cov_sky
    )
    assert [e.wcs.extra_shift_sky for e in fresh] == [(0.01, -0.02), (0.0, 0.03)]
    with pytest.raises(SystemExit):
        load_stage1(path, fresh, {**key, "s1_rounds": 3})
    with pytest.raises(SystemExit):
        load_stage1(path, fresh[:1], key)


@pytest.mark.parametrize("fit_data", ["spherex", "all"])
def test_main_end_to_end_on_synthetic_inputs(tmp_path, monkeypatch, fit_data):
    """The runner's whole main() on synthetic inputs (Stage One and the loaders stubbed): every arm, the
    scoreboard, and a second run that reloads Stage One from its cache."""
    import json
    import types

    import run_stage_s2_spherex_learned as runner

    atoms, ln_lam, d_ln, ref_rest, bb, spx = _scene()
    bb_train = [(bb(f, 0), f) for f in ("F090W", "F150W", "F277W", "F444W")]
    stage1_exps = [e for e, _ in bb_train]
    f200 = [bb("F200W", 1)]
    spx_train = [spx(i) for i in range(10)]
    spx_tune = [spx(i) for i in (10, 11)]
    calls = {"stage1": 0}

    def fake_inputs(*_a, **_k):
        return bb_train, stage1_exps, f200, spx_train, spx_tune

    def fake_stage1(exps, held, **_k):
        calls["stage1"] += 1
        for e in exps + held:
            e.wcs.extra_shift_sky = (0.001, -0.002)
        res = types.SimpleNamespace(
            stopping_certificate={"stop_reason": "max_rounds"},
            converged=False,
            rounds=2,
            wall_s=1.0,
            models=[np.zeros_like(e.y) for e in exps],
            atoms=atoms,
        )
        return [{"name": e.name, "ok": True} for e in exps + held], res, atoms.copy()

    def fake_matches(*_a, **_k):
        return {i: {"z_spec": z} for i, z in enumerate((0.39, 0.39, 1.2, 0.8))}

    monkeypatch.setattr(runner, "load_s2_spherex_inputs", fake_inputs)
    monkeypatch.setattr(runner, "register_and_pin", fake_stage1)
    monkeypatch.setattr(runner, "match_atoms_to_specz", fake_matches)
    splits = tmp_path / "splits.json"
    splits.write_text("{}")
    truth = tmp_path / "truth.json"
    truth.write_text("[]")
    cache = tmp_path / "s1.npz"
    for run in range(2):
        out = tmp_path / f"out{run}.json"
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
                "--device",
                "cpu",
                "--rounds",
                "1",
                "--steps",
                "10",
                "--start",
                "deblended",
                "--fit-data",
                fit_data,
                "--stage1-cache",
                str(cache),
                "--out",
                str(out),
            ],
        )
        runner.main()
        res = json.loads(out.read_text())
        assert set(res["scoreboard"]) == {"frozen", "learned", "learned_anchored"}
        held = set(res["arms"]["frozen"]["heldout_flux_ratio"])
        if fit_data == "spherex":
            assert held == {"F090W", "F150W", "F200W", "F277W", "F444W"}
            assert all("F" not in n for n in res["train_exposures"])
        else:
            assert held == {"F200W"}
        assert "specz_refit" in res["scoreboard"]["learned_anchored"]
    assert calls["stage1"] == 1 and cache.exists()
