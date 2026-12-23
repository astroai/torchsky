"""The track B imaging runner (JWST + HST, no SPHEREx) end to end on synthetic exposures: loaders, Stage One,
registration and spec-z matching stubbed; every arm, the scoreboard, the Stage One cache, and the HST
throughput curves it relies on."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_stage_s2_imaging_learned as runner  # noqa: E402
from psf_models import make_gaussian_optical_psf  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402
from spherex_joint_operator import (  # noqa: E402
    FILTER_CURVE_DIR,
    build_broadband_bandpass_set,
    find_filter_curve,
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


def _builder():
    """Synthetic broadband exposures of four atoms with known spectra, in any filter with a measured curve."""
    rng = np.random.default_rng(3)
    atoms = _atoms()
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.35, lam_max_um=11.5, n_grid=768
    )
    ref_rest = torch.linspace(
        math.log(0.35) - math.log(3.6), math.log(11.5), 64, dtype=torch.float64
    )
    truth = make_smacs_four_latent_spectral_model()
    z_t = np.array([0.39, 0.39, 1.2, 0.0])
    w_t = np.array([[30.0, 1, 1, 1], [20, 2, 1, 1], [3, 15, 5, 1], [0, 0, 0, 40]])

    def bb(group: str, i: int) -> ExposureSpec:
        e = ExposureSpec(
            name=f"{group}_{i}",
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
            np.zeros(4),
            w_t,
            e,
            filter_name=group,
            ln_lam=ln_lam,
            d_ln_lam=d_ln,
            ref_rest_ln_grid=ref_rest,
            profile_background=False,
            curve_dir=FILTER_CURVE_DIR,
        )
        e.y = mu + 0.7 + rng.normal(0, 0.2, mu.shape)
        return e

    return atoms, bb


def test_hst_curves_are_found_by_qualified_name():
    for g in (
        "ACS_WFC_F435W",
        "ACS_WFC_F606W",
        "ACS_WFC_F814W",
        "WFC3_IR_F105W",
        "WFC3_IR_F125W",
        "WFC3_IR_F140W",
        "WFC3_IR_F160W",
        "WFC3_UVIS_F606W",
    ):
        assert find_filter_curve(g, FILTER_CURVE_DIR).name == f"{g.lower()}.par"
    assert find_filter_curve("F200W", FILTER_CURVE_DIR).name == "jwst_f200w.par"
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.35, lam_max_um=11.5, n_grid=1024
    )
    bp = build_broadband_bandpass_set(
        ["ACS_WFC_F606W", "WFC3_UVIS_F606W", "WFC3_IR_F125W"],
        ln_lam=ln_lam,
        d_ln_lam=d_ln,
        curve_dir=FILTER_CURVE_DIR,
    )
    lam = torch.exp(ln_lam)
    pivot = [
        (float((t * lam * d_ln).sum())) for t in bp.trans
    ]  # mean wavelength in d ln(lambda)
    assert 0.55 < pivot[0] < 0.65 and 0.55 < pivot[1] < 0.65 and 1.2 < pivot[2] < 1.3
    assert (
        float((bp.trans[0] - bp.trans[1]).abs().max()) > 0
    )  # ACS and UVIS F606W stay distinct


def test_band_names():
    assert runner.parse_band("acs_wfc:f606w") == ("ACS_WFC", "F606W")
    assert runner.band_group("NIRCAM", "F200W") == "F200W"
    assert runner.band_group("WFC3_IR", "F125W") == "WFC3_IR_F125W"
    with pytest.raises(SystemExit):
        runner.parse_band("F606W")


def test_robust_variance_bounds_unmodelled_pixels():
    """A star with no atom and a cosmic ray: under the sky variance they dominate the free-flux chi2; the
    variance law plus frozen Huber weights bound them, leave the rest at ~1, and down-weight few pixels."""
    atoms, bb = _builder()
    e = bb("F150W", 0)
    e.gain_inv = 0.0
    yy, xx = np.mgrid[:40, :40]
    e.y = e.y + 400.0 * np.exp(
        -((xx - 33) ** 2 + (yy - 6) ** 2) / 2.0
    )  # unmodelled star
    e.y[20, 5] += 50.0  # cosmic ray
    r = runner.robust_variance(atoms, e, "cpu", 1.345)
    assert r["rchi2_sky_var"] > 100.0
    assert r["rchi2_robust"] < 0.05 * r["rchi2_sky_var"]
    assert r["frac_downweighted"] < 0.2
    v = np.asarray(e.var0)
    assert v[20, 5] > 100 * 0.04 and np.median(v) == pytest.approx(0.04, rel=0.05)


@pytest.mark.parametrize("huber_k", [0.0, 1.345])
def test_main_end_to_end_on_synthetic_inputs(tmp_path, monkeypatch, huber_k):
    atoms, bb = _builder()
    bb_train = [(bb(f, 0), f) for f in ("F090W", "F150W", "F277W", "F444W")]
    stage1_exps = [e for e, _ in bb_train]
    f200 = [bb("F200W", 1)]
    hst = {
        ("WFC3_IR", "F105W"): [bb("WFC3_IR_F105W", 0)],
        ("WFC3_IR", "F160W"): [bb("WFC3_IR_F160W", 0), bb("WFC3_IR_F160W", 1)],
        ("ACS_WFC", "F814W"): [bb("ACS_WFC_F814W", 0)],
        ("ACS_WFC", "F606W"): [bb("ACS_WFC_F606W", 0)],
        ("WFC3_IR", "F125W"): [bb("WFC3_IR_F125W", 0)],
    }
    calls = {"stage1": 0, "spx": None}

    def fake_inputs(*_a, **k):
        calls["spx"] = (k["max_spx_per_det"], k["max_spx_tune_per_det"])
        return bb_train, stage1_exps, f200, [], []

    def fake_load_band(_sp, inst, filt, splits, limit, **_k):
        got = hst.get((inst, filt), [])[:limit]
        return [(e, splits[0]) for e in got], [] if got else [
            {"rootname": "x", "reason": "none"}
        ]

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

    def fake_register(exps, **_k):
        # the second F160W exposure fails to register and must be dropped
        return [{"name": e.name, "ok": e.name != "WFC3_IR_F160W_1"} for e in exps]

    def fake_matches(*_a, **_k):
        return {i: {"z_spec": z} for i, z in enumerate((0.39, 0.39, 1.2, 0.8))}

    monkeypatch.setattr(runner, "load_s2_spherex_inputs", fake_inputs)
    monkeypatch.setattr(runner, "load_band", fake_load_band)
    monkeypatch.setattr(runner, "register_and_pin", fake_stage1)
    monkeypatch.setattr(runner, "register_exposures_xcorr", fake_register)
    monkeypatch.setattr(runner, "match_atoms_to_specz", fake_matches)
    splits = tmp_path / "splits.json"
    splits.write_text("{}")
    truth = tmp_path / "truth.json"
    truth.write_text("[]")
    cache = tmp_path / "s1.npz"
    for run in range(2):
        out = tmp_path / f"out{run}.json"
        argv = [
            "runner", "--splits", str(splits), "--truth", str(truth), "--psflib-dir", str(tmp_path / "none"),
            "--device", "cpu", "--rounds", "1", "--steps", "10", "--stage1-cache", str(cache),
            "--train-bands", "WFC3_IR:F105W", "WFC3_IR:F160W", "ACS_WFC:F814W", "ACS_WFC:F435W",
            "--heldout-bands", "ACS_WFC:F606W", "WFC3_IR:F125W", "--out", str(out),
            "--huber-k", str(huber_k),
        ]  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        runner.main()
        res = json.loads(out.read_text())
        assert calls["spx"] == (0, 0)  # no SPHEREx is ever loaded
        assert set(res["scoreboard"]) == {"frozen", "learned", "learned_anchored"}
        for arm in res["scoreboard"].values():
            assert set(arm["heldout"]) == {"F200W", "ACS_WFC_F606W", "WFC3_IR_F125W"}
            for v in arm["heldout"].values():
                assert v["pixel_chi2"] is not None and np.isfinite(v["pixel_chi2"])
            assert arm["specz"]["galaxies"]["n"] is not None
        assert res["dropped_registration"] == ["WFC3_IR_F160W_1"]
        assert "ACS_WFC_F435W" in res["inputs"]["skipped"]
        names = res["train_exposures"]
        assert not any("F606W" in n or "F125W" in n or "F200W" in n for n in names)
        assert res["heldout_exposures"]
        assert bool(res["robust_variance"]) == (huber_k > 0)
    assert calls["stage1"] == 1 and cache.exists()


def test_a_band_both_trained_and_held_out_fails_closed(tmp_path, monkeypatch):
    splits = tmp_path / "splits.json"
    splits.write_text("{}")
    monkeypatch.setattr(
        runner, "load_s2_spherex_inputs", lambda *_a, **_k: ([], [object()], [], [], [])
    )
    argv = [
        "runner", "--splits", str(splits), "--device", "cpu", "--out", str(tmp_path / "o.json"),
        "--train-bands", "WFC3_IR:F125W", "--heldout-bands", "WFC3_IR:F125W",
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="both trained and held out"):
        runner.main()
