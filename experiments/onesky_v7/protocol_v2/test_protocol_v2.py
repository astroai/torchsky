"""Self-tests for Protocol v2 (audit_headers, make_splits_v2, score_v2).

Run:
    PYTHONNOUSERSITE=1 pixi run -e test -- pytest campaigns/continuous_sky/protocol_v2/test_protocol_v2.py -q
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import audit_headers  # noqa: E402
import make_splits_v2  # noqa: E402
import score_v2  # noqa: E402


def test_gaussian_pure_noise_recovers_exact_lpd_and_chi2() -> None:
    rng = np.random.default_rng(1)
    data = []
    preds_true = {}
    preds_bad = {}
    sigma = 2.0
    for u in range(6):
        s = 10.0 ** rng.uniform(-0.5, 2.5, size=(64, 64)) * sigma
        y = s + rng.normal(0.0, sigma, size=(64, 64))
        d = score_v2.ExposureDatum(
            name=f"exp_{u}",
            unit_id=f"visit_{u}",
            unit_kind="visit",
            instrument="NIRCAM",
            band="F200W",
            data_kind="gaussian_image",
            data=y,
            valid=np.ones((64, 64), dtype=bool),
            ref_model=s,
            ref_sigma=np.full((64, 64), sigma),
            readout_mode="BRIGHT1/g5",
            has_rare_tail=False,
        )
        data.append(d)
        preds_true[d.name] = score_v2.MethodPrediction(
            mean=s, var=np.full((64, 64), sigma**2)
        )
        preds_bad[d.name] = score_v2.MethodPrediction(
            mean=1.05 * s, var=np.full((64, 64), sigma**2)
        )

    res = score_v2.score_exposures(
        data,
        {"true": preds_true, "flux_off_5pct": preds_bad},
        reference_method="true",
        n_boot=200,
        seed=0,
    )
    analytic_lpd = -0.5 * (math.log(2.0 * math.pi * sigma**2) + 1.0)
    for bname, bin_res in res["classes_rare_quarantined"].items():
        if bin_res["n_data"] < 200:
            continue
        mt = bin_res["methods"]["true"]
        c2 = mt["reduced_chi2_per_dof"]["value"]
        exp_mean = mt["expected_reduced_chi2_under_model"]["mean"]
        exp_sd = mt["expected_reduced_chi2_under_model"]["sd"]
        assert abs(c2 - exp_mean) < 4.5 * exp_sd, (bname, c2, exp_mean, exp_sd)
        assert abs(mt["mean_lpd_nats_per_datum"]["value"] - analytic_lpd) < 0.05, bname
        assert abs(mt["pull_nmad"] - 1.0) < 0.08, bname
        assert abs(mt["median_sq_pull"] - 0.455) < 0.06, bname

    # 5% flux error must degrade headline mean_lpd (delta_lpd < 0) and raise chi2/N
    hl = res["classes_rare_quarantined"]["headline >=5"]["methods"]["flux_off_5pct"]
    assert hl["delta_lpd_minus_ref"]["hi"] < 0.0
    assert hl["delta_reduced_chi2_minus_ref"]["lo"] > 0.0


def test_poisson_low_count_xray_no_false_rare_cuts_and_exact_variance() -> None:
    """Low-count X-ray Poisson data: single photons at mu=0.01 must NOT be cut as rare events,
    and expected chi2/N spread must reflect Poisson kurtosis (2 + 1/mu), not Gaussian 2."""
    rng = np.random.default_rng(2)
    data = []
    preds_true = {}
    preds_half = {}
    for u in range(5):
        mu = np.full((64, 64), 0.01)
        mu[:16, :16] = 2.0
        y = rng.poisson(mu).astype(np.float64)
        d = score_v2.ExposureDatum(
            name=f"xray_{u}",
            unit_id=f"obs_{u}",
            unit_kind="visit",
            instrument="XRAY",
            band="0.5-2keV",
            data_kind="poisson_counts",
            data=y,
            valid=np.ones_like(y, dtype=bool),
            ref_model=mu,
            ref_sigma=np.sqrt(mu),
            readout_mode="EVENT",
            has_rare_tail=True,  # even if set True, poisson_counts must never apply Gaussian sigma cut
        )
        data.append(d)
        preds_true[d.name] = score_v2.MethodPrediction(mean=mu)
        preds_half[d.name] = score_v2.MethodPrediction(mean=0.5 * mu)

    res = score_v2.score_exposures(
        data,
        {"true": preds_true, "half": preds_half},
        reference_method="true",
        n_boot=100,
    )
    assert res["rare_events_stratum"]["n_data"] == 0, (
        "Single X-ray photons must not be quarantined!"
    )
    low_bin = res["classes_rare_quarantined"]["<1"]
    mt = low_bin["methods"]["true"]
    # For mu=0.01, Poisson chi2/N SD is sqrt(102 / N) >> Gaussian sqrt(2 / N)
    gauss_sd = math.sqrt(2.0 / low_bin["n_data"])
    assert mt["expected_reduced_chi2_under_model"]["sd"] > 5.0 * gauss_sd
    assert (
        abs(mt["reduced_chi2_per_dof"]["value"] - 1.0)
        < 4.0 * mt["expected_reduced_chi2_under_model"]["sd"]
    )
    assert low_bin["methods"]["half"]["delta_lpd_minus_ref"]["value"] < 0.0


def test_complex_visibility_noncircular_wick_covariance() -> None:
    """High-SNR visibilities obey non-circular Wick covariance; exact 2x2 block gives chi2/dof = 1
    and strictly higher log-density than the circular approximation."""
    rng = np.random.default_rng(3)
    p_sig, p_rx, m_modes, psi = 1.0, 0.25, 10, 0.4
    p1 = p2 = p_sig + p_rx
    mu_val = p_sig * np.exp(1j * psi)
    vrr = (p1 * p2 + (mu_val**2).real) / (2.0 * m_modes)
    vii = (p1 * p2 - (mu_val**2).real) / (2.0 * m_modes)
    vri = (mu_val**2).imag / (2.0 * m_modes)
    v_circ = p1 * p2 / m_modes

    data, preds_exact, preds_circ = [], {}, {}
    n_vis = 4000
    for u in range(5):
        s = np.sqrt(p_sig / 2) * (
            rng.normal(size=(n_vis, m_modes)) + 1j * rng.normal(size=(n_vis, m_modes))
        )
        v1 = s + np.sqrt(p_rx / 2) * (
            rng.normal(size=(n_vis, m_modes)) + 1j * rng.normal(size=(n_vis, m_modes))
        )
        v2 = s * np.exp(-1j * psi) + np.sqrt(p_rx / 2) * (
            rng.normal(size=(n_vis, m_modes)) + 1j * rng.normal(size=(n_vis, m_modes))
        )
        vis = np.mean(v1 * np.conj(v2), axis=1)
        mu_arr = np.full(n_vis, mu_val, dtype=np.complex128)
        d = score_v2.ExposureDatum(
            name=f"track_{u}",
            unit_id=f"track_{u}",
            unit_kind="visit",
            instrument="ALMA",
            band="B6",
            data_kind="complex_visibility",
            data=vis,
            valid=np.ones(n_vis, dtype=bool),
            ref_model=mu_arr,
            ref_sigma=np.full(n_vis, math.sqrt(v_circ)),
            readout_mode="CORR",
            has_rare_tail=False,
        )
        data.append(d)
        cov = np.broadcast_to(np.array([[vrr, vri], [vri, vii]]), (n_vis, 2, 2)).copy()
        preds_exact[d.name] = score_v2.MethodPrediction(mean=mu_arr, var=cov)
        preds_circ[d.name] = score_v2.MethodPrediction(
            mean=mu_arr, var=np.full(n_vis, v_circ)
        )

    res = score_v2.score_exposures(
        data,
        {"exact_wick": preds_exact, "circular_v6": preds_circ},
        reference_method="exact_wick",
        n_boot=100,
    )
    all_bin = res["classes_rare_quarantined"]["1-5"]["methods"]
    # Exact 2x2 block has chi2/dof ~ 1 and strictly higher lpd than circular
    assert abs(all_bin["exact_wick"]["reduced_chi2_per_dof"]["value"] - 1.0) < 0.05
    assert all_bin["circular_v6"]["delta_lpd_minus_ref"]["hi"] < 0.0


def test_planted_cosmic_ray_hits_quarantined_cleanly() -> None:
    """Reproduces Check 0a behavior: 2-read exposures with planted hits have inflated unquarantined
    chi2/N, while quarantined headline chi2/N returns to 1.00 and hits land in rare_events."""
    rng = np.random.default_rng(4)
    data, preds = [], {}
    n_planted = 0
    for u in range(4):
        s = np.zeros((64, 64))
        s[:24, :] = (
            10.0  # 37.5% headline (SNR=10 above blank median=0), 62.5% blank sky
        )
        y = s + rng.normal(0.0, 1.0, size=(64, 64))
        is_short = u < 2
        if is_short:
            # Plant 20 cosmic rays of +200 sigma in the SNR=10 region (rr=10 < 0.1*210)
            pts = rng.choice(24 * 64, size=20, replace=False)
            y[:24, :].ravel()[pts] += 200.0
            n_planted += 20
        d = score_v2.ExposureDatum(
            name=f"lmc_{u}",
            unit_id=f"vis_{u}",
            unit_kind="visit",
            instrument="NIRCAM",
            band="F277W",
            data_kind="gaussian_image",
            data=y,
            valid=np.ones((64, 64), dtype=bool),
            ref_model=s,
            ref_sigma=np.ones((64, 64)),
            readout_mode="RAPID/g2" if is_short else "BRIGHT1/g5",
            has_rare_tail=True,
        )
        data.append(d)
        preds[d.name] = score_v2.MethodPrediction(mean=s, var=np.ones((64, 64)))

    res = score_v2.score_exposures(
        data, {"model": preds}, reference_method="model", n_boot=100
    )
    assert res["rare_events_stratum"]["n_data"] == n_planted
    assert res["rare_by_readout_mode"]["RAPID/g2"]["n_rare"] == n_planted
    assert res["rare_by_readout_mode"]["BRIGHT1/g5"]["n_rare"] == 0
    assert res["rare_by_readout_mode"]["RAPID/g2"]["rare_chi2_share"]["model"] > 0.98
    c2_unq = res["classes_unquarantined"]["headline >=5"]["methods"]["model"][
        "reduced_chi2_per_dof"
    ]["value"]
    c2_cln = res["classes_rare_quarantined"]["headline >=5"]["methods"]["model"][
        "reduced_chi2_per_dof"
    ]["value"]
    assert c2_unq > 50.0
    assert abs(c2_cln - 1.0) < 0.05


def test_radial_cross_power_and_seed_guard() -> None:
    rng = np.random.default_rng(5)
    m = np.ones((64, 64), dtype=bool)
    # Correlated signal across two folds -> positive cross power at low k
    yy, xx = np.mgrid[:64, :64]
    sig = np.sin(2.0 * np.pi * xx / 32.0)
    cp_sig = score_v2.radial_cross_power(
        sig + 0.1 * rng.normal(size=(64, 64)), sig + 0.1 * rng.normal(size=(64, 64)), m
    )
    cp_noise = score_v2.radial_cross_power(
        rng.normal(size=(64, 64)), rng.normal(size=(64, 64)), m
    )
    assert cp_sig["bins"][0]["cross_power_mean"] > 50.0 * abs(
        cp_noise["bins"][0]["cross_power_mean"]
    )

    # Seed range guard
    ss = score_v2.summarize_seeds(
        [
            {"ctrl": 1.338, "tiny_gain": 1.310, "real_gain": 1.223},
            {"ctrl": 1.293, "tiny_gain": 1.300, "real_gain": 1.226},
        ],
        baseline="ctrl",
        higher_is_better=False,
    )
    assert ss["methods"]["tiny_gain"]["verdict"] == "within_seed_range"
    assert ss["methods"]["real_gain"]["verdict"] == "better_above_seed_range"


def test_audit_headers_via_torchfits_roundtrip() -> None:
    import torch
    import torchfits

    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "exp_short_cal.fits")
        p2 = os.path.join(td, "exp_deep_cal.fits")
        img = torch.zeros((16, 16), dtype=torch.float32)
        torchfits.write(
            p1,
            img,
            header={
                "INSTRUME": "NIRCAM",
                "DETECTOR": "NRCBLONG",
                "FILTER": "F277W",
                "READPATT": "RAPID",
                "NGROUPS": 2,
                "NINTS": 1,
                "EFFEXPTM": 21.474,
                "BUNIT": "MJy/sr",
                "PIXAR_SR": 9.3e-14,
                "VISIT_ID": "01476001001",
            },
            overwrite=True,
        )
        torchfits.write(
            p2,
            img,
            header={
                "INSTRUME": "NIRCAM",
                "DETECTOR": "NRCBLONG",
                "FILTER": "F277W",
                "READPATT": "BRIGHT1",
                "NGROUPS": 5,
                "NINTS": 1,
                "EFFEXPTM": 96.63,
                "BUNIT": "MJy/sr",
                "PIXAR_SR": 9.3e-14,
                "VISIT_ID": "01476003001",
            },
            overwrite=True,
        )
        summary = audit_headers.summarize_audit(
            [
                audit_headers.audit_file(p1, check_data=True),
                audit_headers.audit_file(p2, check_data=True),
            ]
        )
        assert summary["n_exposures"] == 2
        assert len(summary["strata"]) == 2
        assert any("RAPID/g2" in w for w in summary["warnings"])
        assert any("mixes multiple readout modes" in w for w in summary["warnings"])
        md = audit_headers.format_markdown(summary)
        assert "| NIRCAM | F277W | RAPID/g2 |" in md


def test_make_splits_v2_on_real_smacs_and_lmc_manifests() -> None:
    """Verify Protocol v2 splitting on the actual local SMACS (JWST+HST) and LMC manifests."""
    smacs_path = os.path.join(
        HERE, "..", "scripts", "joint", "splits_SMACS_jwst_wfc3ir.json"
    )
    lmc_path = os.path.join(HERE, "..", "protocol", "out_splits_LMC.json")
    check0a_path = os.path.expanduser(
        "~/src/astroai/torchsky/notes/onesky_latent_sky/work/check0/a/check0a.json"
    )
    if os.path.exists(smacs_path):
        sm = json.load(open(smacs_path))
        res_sm = make_splits_v2.build_splits_v2(
            sm["exposures"], field="SMACS", seed=20261127
        )
        # SMACS NIRCam has 1 visit -> MUST flag fallback to dither_position
        assert res_sm["strata"]["NIRCAM|F090W"]["unit_kind"] == "dither_position"
        assert res_sm["strata"]["NIRCAM|F090W"]["n_train_units"] >= 4
        assert res_sm["strata"]["NIRCAM|F090W"]["n_tune_units"] >= 1
        assert res_sm["strata"]["NIRCAM|F090W"]["n_untouched_units"] >= 1
        # SMACS WFC3_IR F105W has 7 visits -> MUST use visit
        assert res_sm["strata"]["WFC3_IR|F105W"]["unit_kind"] == "visit"
        assert any(
            "NIRCAM/F090W" in w and "dither_position" in w for w in res_sm["warnings"]
        )

    if os.path.exists(lmc_path):
        lmc = json.load(open(lmc_path))
        hdr = json.load(open(check0a_path)) if os.path.exists(check0a_path) else None
        res_lmc = make_splits_v2.build_splits_v2(
            lmc["exposures"], field="LMC", header_audit=hdr, seed=20261127
        )
        # LMC F277W has 20 visits -> MUST use visit, and stratify RAPID/g2 vs BRIGHT1/g5
        assert res_lmc["strata"]["NIRCAM|F277W"]["unit_kind"] == "visit"
        assert (
            res_lmc["strata"]["NIRCAM|F090W"]["unit_kind"] == "dither_position"
        )  # only 3 visits
        if hdr is not None:
            rm = res_lmc["strata"]["NIRCAM|F277W"]["by_readout_mode"]
            assert "RAPID/g2" in rm and "BRIGHT1/g5" in rm
            # Both readout modes appear in train and untouched (not 18/20 skewed!)
            assert rm["BRIGHT1/g5"]["n_untouched_units"] >= 1
            assert rm["BRIGHT1/g5"]["n_train_units"] >= 2
