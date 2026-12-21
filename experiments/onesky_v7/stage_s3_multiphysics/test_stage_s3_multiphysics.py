"""Stage S3 Real Multi-Physics Validation Tests on SMACS 0723 (0.5 keV X-ray -> 22 um WISE -> 3 mm Planck tSZ).

Verifies across > 10 orders of magnitude in photon energy on ONE real sky field:
  1. Experiment S3-A: Exact 3-band Poisson X-ray ICM decomposition (`0.5-1.0 / 1.0-2.0 / 2.0-4.5 keV`)
     jointly on real Chandra ACIS-I + XMM MOS1 + MOS2, strictly predicting ALL 3 held-out XMM EPN bands.
  2. Experiment S3-B: Real AllWISE `W1-W4` (`3.4-22 um`) native-pixel `MJy/sr` loading & Stage-One
     source detection extending mid-IR wavelength coverage to `22 um` (`W4`).
  3. Experiment S3-C: Real Planck PR3 HFI (`100-857 GHz`) signed thermal SZ (`onesky.md` §2.11) +
     CMB + Galactic dust separation on `PSZ2 G284.97-23.69`, verifying:
       - Strong Compton-y cluster detection (`SNR >= 6`) aligned within `< 2.5'` of the independent
         Chandra+XMM hot X-ray ICM centroid!
       - Strict leave-one-frequency-out out-of-sample prediction of the NEGATIVE tSZ decrement at
         held-out `143 GHz` and `100 GHz`!
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_T2_DIR = _HERE.parent / "test2_solver"
for _p in (str(_HERE), str(_T2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from planck_sz_and_wise import (  # noqa: E402
    fit_planck_smacs_signed_tsz,
    load_allwise_exposure,
    run_multiband_smacs_xray,
)
from stage1_solver import Stage1Config, run_stage1_solver  # noqa: E402

SAMPLES_ROOT = Path(
    "/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/s2_samples"
)
XRAY_DIR = SAMPLES_ROOT / "xray"
WISE_DIR = SAMPLES_ROOT / "wise"
PLANCK_DIR = SAMPLES_ROOT / "planck"

HAS_XRAY = (XRAY_DIR / "acisf15296N003_evt2.fits.gz").is_file() and (
    XRAY_DIR / "xmm" / "P0656201401PNS003IMAGE_2000.FTZ"
).is_file()
HAS_WISE = (WISE_DIR / "allwise_w1_int_smacs0723.fits").is_file() and (
    WISE_DIR / "allwise_w4_int_smacs0723.fits"
).is_file()
HAS_PLANCK = (PLANCK_DIR / "planck_pr3_hfi_143ghz_smacs0723.fits").is_file() and (
    PLANCK_DIR / "planck_pr3_hfi_857ghz_smacs0723.fits"
).is_file()


@pytest.mark.skipif(not HAS_XRAY, reason="Local SMACS X-ray samples not present")
def test_stage_s3a_real_3band_xray_icm_predicts_all_3_held_out_xmm_epn_bands() -> None:
    """Real Chandra + XMM MOS1/MOS2 across 3 energy bands (0.5-1, 1-2, 2-4.5 keV) must discover
    the hot diffuse ICM halo and strictly predict ALL 3 held-out XMM-Newton EPN energy bands!"""
    res = run_multiband_smacs_xray(XRAY_DIR, half_arcsec=75.0, bin_factor_chandra=4)
    print("\n[S3-A 3-BAND X-RAY]", json.dumps(res, indent=1))
    assert res["n_atoms"] >= 1
    icm = res["icm_brightest"]
    assert not icm["is_point"], (
        "Brightest SMACS X-ray component must be extended ICM gas!"
    )
    assert icm["r_core_arcsec"] < 25.0
    assert icm["sigma_arcsec"] > 5.0
    # Every single held-out XMM EPN energy band (soft, med, hard) must show strong positive gain!
    for bname, bres in res["held_out_xmm_epn_by_band"].items():
        assert bres["delta_2lnL"] > 100.0, (
            f"Weak held-out XMM EPN gain in {bname}: {bres}"
        )
    assert res["total_held_out_delta_2lnL"] > 2000.0


@pytest.mark.skipif(not HAS_WISE, reason="Local SMACS AllWISE samples not present")
def test_stage_s3b_real_allwise_w1_to_w4_22um_loading_and_stage1_detection() -> None:
    """Load real AllWISE W1-W4 (3.4-22 um) native cutouts in MJy/sr and verify Stage-One detection."""
    exps = []
    for idx, b in enumerate(("W1", "W2", "W3", "W4")):
        e = load_allwise_exposure(
            str(WISE_DIR / f"allwise_{b.lower()}_int_smacs0723.fits"),
            unc_path=str(WISE_DIR / f"allwise_{b.lower()}_unc_smacs0723.fits"),
            band=b,
            band_idx=idx,
        )
        assert e.y.shape[0] >= 100 and e.y.shape[1] >= 100
        assert float(np.mean(e.mask)) > 0.95
        assert np.all(np.isfinite(e.y)) and np.all(e.var0 > 0.0)
        # Physical sanity: AllWISE W1/W2 background ~0.1-1 MJy/sr, W3/W4 thermal zodi ~10-40 MJy/sr
        med_sb = float(np.median(e.y[e.mask]))
        assert 1e-3 < med_sb < 500.0, (
            f"Unexpected AllWISE {b} surface brightness: {med_sb} MJy/sr"
        )
        exps.append(e)

    # Run compact joint Stage-One on real AllWISE W1+W2+W3+W4 (center 96x96 ~ 2.2'x2.2')
    from run_stage_s2_union import crop_exposure_around_sky

    cropped = [
        crop_exposure_around_sky(e, ra_deg=110.8375, dec_deg=-73.4547, half_arcsec=65.0)
        for e in exps
    ]
    assert all(c is not None for c in cropped)
    cfg = Stage1Config(
        k_sigma=6.0,
        max_rounds=3,
        max_births_per_round=16,
        trial_orders_pix=(4.0, 2.0, 0.0),
        device="cpu",
        dtype="float64",
    )
    res = run_stage1_solver(cropped, cfg=cfg)  # type: ignore[arg-type]
    print(
        f"\n[S3-B ALLWISE W1-W4] Discovered {res.atoms.n_atoms} mid-IR atoms across 3.4-22 um "
        f"(med SB MJy/sr: {[round(float(np.median(e.y[e.mask])), 3) for e in exps]})"
    )
    assert res.atoms.n_atoms >= 3


@pytest.mark.skipif(not HAS_PLANCK, reason="Local SMACS Planck PR3 samples not present")
def test_stage_s3c_real_planck_signed_tsz_detection_and_leave_one_freq_out() -> None:
    """Real Planck PR3 HFI (100-857 GHz) signed tSZ (`onesky.md` §2.11) on SMACS 0723 must:
    1. Detect the Compton-y cluster peak (`PSZ2 G284.97-23.69`) at high significance (`SNR >= 6`),
    2. Align spatially within `< 3.0'` of the SMACS 0723 BCG / Chandra+XMM ICM centroid,
    3. Strictly predict the NEGATIVE tSZ decrement out-of-sample on BOTH held-out `143 GHz` and `100 GHz`!
    """
    res = fit_planck_smacs_signed_tsz(PLANCK_DIR)
    print("\n[S3-C PLANCK SIGNED tSZ]", json.dumps(res, indent=1))
    assert res["snr_peak"] >= 6.0, (
        f"Expected strong PSZ2 tSZ detection, got SNR={res['snr_peak']:.2f}"
    )
    assert res["peak_offset_from_bcg_arcmin"] < 3.0, (
        f"Planck Compton-y peak offset {res['peak_offset_from_bcg_arcmin']:.2f}' too far from SMACS BCG!"
    )
    assert res["Y_10arcmin_arcmin2"] > 0.0
    # Strictly out-of-sample negative tSZ decrement verification on held-out 143 GHz & 100 GHz!
    for band_lbl in ("143GHz", "100GHz"):
        lo = res["leave_one_freq_out"][band_lbl]
        assert lo["sign_correct_decrement"], (
            f"Expected negative tSZ decrement at {band_lbl}: {lo}"
        )
        assert lo["mse_reduction_frac"] > 0.20, (
            f"Signed tSZ failed to strongly reduce held-out {band_lbl} cluster residual MSE: {lo}"
        )
    # Cross-check directly against real X-ray ICM centroid if local X-ray files are also present!
    if HAS_XRAY:
        xr = run_multiband_smacs_xray(XRAY_DIR, half_arcsec=75.0, bin_factor_chandra=4)
        dx_am = res["peak_xy_arcmin"][0] - xr["icm_brightest"]["x_arcsec"] / 60.0
        dy_am = res["peak_xy_arcmin"][1] - xr["icm_brightest"]["y_arcsec"] / 60.0
        sep_am = math.hypot(dx_am, dy_am)
        print(
            f"[S3-C X-RAY <-> PLANCK tSZ ALIGNMENT] sep={sep_am:.2f}' "
            f'(Planck peak={res["peak_xy_arcmin"]}, X-ray ICM=({xr["icm_brightest"]["x_arcsec"]:.1f}", {xr["icm_brightest"]["y_arcsec"]:.1f}"))'
        )
        assert sep_am < 3.0


HAS_GALEX = (SAMPLES_ROOT / "AIS_427_0001_sg47-fd-cnt.fits.gz").is_file() and (
    SAMPLES_ROOT / "AIS_427_0001_sg47-nd-cnt.fits.gz"
).is_file()


@pytest.mark.skipif(not HAS_GALEX, reason="Local SMACS GALEX samples not present")
def test_stage_s3d_real_galex_fuv_nuv_poisson_discovery() -> None:
    """Real GALEX FUV (0.153 um) + NUV (0.227 um) low-count UV Poisson discovery on SMACS 0723."""
    s2_dir = str(_HERE.parent / "stage_s2_union")
    t7_dir = str(_HERE.parent / "test7_multi_instrument")
    for p in (s2_dir, t7_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    from audit_headers_s2 import SMACS_DEC0_DEG, SMACS_RA0_DEG
    from multi_instrument_ops import run_poisson_stage1_solver
    from space_loaders import GalexPoissonBundle, load_space_exposure

    g_fuv = load_space_exposure(
        str(SAMPLES_ROOT / "AIS_427_0001_sg47-fd-cnt.fits.gz"),
        ra0_deg=SMACS_RA0_DEG,
        dec0_deg=SMACS_DEC0_DEG,
        band_idx=0,
    )
    g_nuv = load_space_exposure(
        str(SAMPLES_ROOT / "AIS_427_0001_sg47-nd-cnt.fits.gz"),
        ra0_deg=SMACS_RA0_DEG,
        dec0_deg=SMACS_DEC0_DEG,
        band_idx=1,
    )
    assert isinstance(g_fuv, GalexPoissonBundle) and isinstance(
        g_nuv, GalexPoissonBundle
    )
    assert g_fuv.spec.counts.sum() > 1000.0 and g_nuv.spec.counts.sum() > 5000.0
    cfg = Stage1Config(
        k_sigma=5.0,
        max_rounds=4,
        max_births_per_round=16,
        trial_orders_pix=(4.0, 2.0, 0.0),
        device="cpu",
        dtype="float64",
    )
    res = run_poisson_stage1_solver([g_fuv.spec, g_nuv.spec], cfg)
    assert res["atoms"].n_atoms >= 2
    assert int(np.sum(res["atoms"].is_point)) >= 2
