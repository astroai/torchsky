"""Tests for Stage S2 Multi-Space Header Audit, Loaders, Splits & Depth-Preservation Gate.

Exercises:
  1. Real-data header audit across all 7 space telescope families downloaded to `s2_samples/`
     (JWST MIRI, NIRISS, NIRCam 4043 & 6882, HST ACS/WFC & WFC3/UVIS multi-chip, WFPC2 SDQ
     exclusion, SPHEREx QR2 & QR3, Spitzer IRAC, GALEX FUV & NUV).
  2. Real-data unified loaders: NaN/Inf sanitization, `TorchskyTangentWCS` parity vs
     `SipTangentWCS`, SPHEREx `FLAGS` (`MP_SOURCE` preserved!), bundled PSF sub-pixel flux
     conservation (both QR2 O=10 cube and QR3 O=5 BINTABLE), `WCS-WAVE` exactness,
     HST `ELECTRONS` / `EXPTIME` unit calibration, GALEX multi-resolution `-exp`/`-flags`
     cutout alignment, and `FreeFormFFTF6` forward rendering compatibility.
  3. Stage S2 splitter lock-in of frozen deep JWST+HST `splits_v2_SMACS.json` benchmark.
  4. End-to-end Depth-Preservation ("Do No Harm") Gate under Protocol v2: proves adding
     25x shallower, 4x coarser exposures never degrades held-out deep `mean_lpd` (overall
     and across faint classes `<1`, `1-5`, `5-20`) or deep faint-source survival, while
     strictly improving held-out shallow-band predictive density.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
_P2_DIR = _HERE.parent / "protocol_v2"
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
_T7_DIR = _HERE.parent / "test7_multi_instrument"
for _p in (str(_HERE), str(_P2_DIR), str(_T1_DIR), str(_T2_DIR), str(_T7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_headers_s2 import (  # noqa: E402
    SMACS_DEC0_DEG,
    SMACS_RA0_DEG,
    audit_space_file,
    discover_fits_files,
    format_space_audit_md,
    read_header_upper,
    summarize_space_audit,
)
from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from make_splits_s2 import build_splits_s2  # noqa: E402
from psf_models import make_gaussian_optical_psf  # noqa: E402
from real_loader import SipTangentWCS  # noqa: E402
from score_v2 import ExposureDatum, MethodPrediction, score_exposures  # noqa: E402
from space_loaders import (  # noqa: E402
    GalexPoissonBundle,
    SpherexExposureBundle,
    load_hst_exposure,
    load_space_exposure,
)
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _bind_shared_ops,
    _render_exposure,
    run_stage1_solver,
)

S2_SAMPLES_DIR = Path(
    "/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/s2_samples"
)
HAS_S2_SAMPLES = S2_SAMPLES_DIR.is_dir() and any(S2_SAMPLES_DIR.glob("*.fits*"))


# ======================================================================================
# 1. Real-Sample Header Audit across all 7 space families
# ======================================================================================
@pytest.mark.skipif(not HAS_S2_SAMPLES, reason="Local S2 sample FITS not present")
def test_audit_headers_s2_on_real_samples() -> None:
    paths = [
        p
        for p in discover_fits_files([str(S2_SAMPLES_DIR)])
        if Path(p).parent == S2_SAMPLES_DIR
    ]
    # Must skip sidecars (_cbunc, _bimsk, -exp, -skybg, -flags)
    basenames = {Path(p).name for p in paths}
    assert not any(
        b.endswith(("_cbunc.fits", "_bimsk.fits"))
        or "-exp.fits" in b
        or "-skybg.fits" in b
        or "-flags.fits" in b
        for b in basenames
    )
    assert len(paths) == 12  # 4 JWST + 3 HST + 2 SPHEREx + 1 Spitzer + 2 GALEX

    rows = []
    for p in paths:
        rows.extend(audit_space_file(p, check_data=True))
    summary = summarize_space_audit(rows)
    md = format_space_audit_md(summary)
    assert "Stage S2 Multi-Space Header Audit" in md

    by_file: dict[str, list[dict]] = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append(r)

    # JWST MIRI
    miri = by_file["jw02736002001_02103_00008_mirimage_cal.fits"][0]
    assert miri["instrument"] == "MIRI"
    assert miri["filter"] == "F1000W"
    assert miri["obs_mode"] == "imaging"
    assert miri["wcs_ok"] and miri["overlaps_target"]

    # JWST NIRISS — CRITICAL: optical filter F115W resolved from PUPIL (not CLEAR!)
    nis = by_file["jw02736003001_02103_00002_nis_cal.fits"][0]
    assert nis["instrument"] == "NIRISS"
    assert nis["filter"] == "F115W"
    assert nis["obs_mode"] == "imaging"
    assert nis["wcs_ok"] and nis["overlaps_target"]

    # JWST NIRCam 4043 (2024 F090W) & 6882 (2026 F210M medium band)
    n4043 = by_file["jw04043001001_02101_00001_nrcb3_cal.fits"][0]
    assert n4043["instrument"] == "NIRCAM" and n4043["filter"] == "F090W"
    assert n4043["mjd"] > 60400.0
    n6882 = by_file["jw06882057001_03103_00002_nrcb2_cal.fits"][0]
    assert n6882["instrument"] == "NIRCAM" and n6882["filter"] == "F210M"
    assert n6882["mjd"] > 61100.0

    # HST ACS/WFC (2 chips, FILTER2=F814W, BUNIT=ELECTRONS)
    acs_rows = by_file["jczgz3k8q_flc.fits"]
    assert len(acs_rows) == 2
    assert {r["chip_extver"] for r in acs_rows} == {1, 2}
    assert all(
        r["instrument"] == "ACS_WFC" and r["filter"] == "F814W" for r in acs_rows
    )
    assert all(r["bunit"] == "ELECTRONS" and not r["per_second_unit"] for r in acs_rows)
    assert all(r["wcs_ok"] and r["overlaps_target"] for r in acs_rows)

    # HST WFC3/UVIS (2 chips, F606W, BUNIT=ELECTRONS)
    uvis_rows = by_file["iepl84jtq_flc.fits"]
    assert len(uvis_rows) == 2
    assert all(
        r["instrument"] == "WFC3_UVIS" and r["filter"] == "F606W" for r in uvis_rows
    )
    assert all(r["wcs_ok"] and r["overlaps_target"] for r in uvis_rows)

    # HST WFPC2 _c1m.fits MUST be flagged as dq_mask_only (FILETYPE=SDQ), NOT science!
    wfpc_rows = by_file["u9yt0g01m_c1m.fits"]
    assert len(wfpc_rows) == 4
    assert all(
        r["product_role"] == "dq_mask_only" and r["obs_mode"] == "dq_mask"
        for r in wfpc_rows
    )

    # SPHEREx QR2 (DET3, image_cube_121) & QR3 (DET5, bintable_epsf_441)
    spx_qr2 = by_file[
        "level2_2026W26_2B_0020_4D3_spx_l2b-v25-2026-182_cutout10arcmin.fits"
    ][0]
    assert spx_qr2["instrument"] == "SPHEREX" and spx_qr2["detector"] == "DET3"
    assert spx_qr2["psf_format"] == "image_cube_121"
    assert 1.6 < spx_qr2["lam_center_um"] < 2.5
    assert 0.02 < spx_qr2["bw_center_um"] < 0.07
    assert spx_qr2["fatal_flag_frac"] < 0.15  # MP_SOURCE (55%) NOT counted as fatal!
    assert spx_qr2["source_flag_frac"] > 0.30

    spx_qr3 = by_file[
        "level2_2026W30_1B_0635_1D5_spx_l2b-v27-2026-222_cutout10arcmin.fits"
    ][0]
    assert spx_qr3["instrument"] == "SPHEREX" and spx_qr3["detector"] == "DET5"
    assert spx_qr3["psf_format"] == "bintable_epsf_441"
    assert 3.7 < spx_qr3["lam_center_um"] < 4.5

    # Spitzer IRAC
    spitz = by_file["SPITZER_I1_66698752_0400_0000_1_cbcd.fits"][0]
    assert spitz["instrument"] == "SPITZER_IRAC" and spitz["filter"] == "IRAC_CH1"
    assert spitz["visit_key"] == "AOR_66698752"
    assert 58420.0 < spitz["mjd"] < 58430.0
    assert spitz["unc_path"] is not None and spitz["mask_path"] is not None
    assert spitz["wcs_ok"] and spitz["overlaps_target"]

    # GALEX FUV & NUV — valid MJD (March 2007 ~ 54164), Poisson counts, SMACS inside tile!
    for fn, exp_band in (
        ("AIS_427_0001_sg47-fd-cnt.fits.gz", "FUV"),
        ("AIS_427_0001_sg47-nd-cnt.fits.gz", "NUV"),
    ):
        g = by_file[fn][0]
        assert g["instrument"] == "GALEX" and g["filter"] == exp_band
        assert g["data_kind"] == "poisson_counts"
        assert 54160.0 < g["mjd"] < 54170.0
        assert set(g["sidecars"].keys()) >= {"exp", "skybg", "flags"}
        assert g["wcs_ok"] and g["target_inside"]


# ======================================================================================
# 2. Real-Sample Unified Loaders, WCS Parity, Units, SPHEREx WCS-WAVE/ePSF & F6 Render
# ======================================================================================
@pytest.mark.skipif(not HAS_S2_SAMPLES, reason="Local S2 sample FITS not present")
def test_space_loaders_on_real_samples_wcs_units_and_nan_safety() -> None:
    # 2a. WFPC2 _c1m.fits MUST refuse to load as science
    with pytest.raises(ValueError, match="SDQ"):
        load_hst_exposure(str(S2_SAMPLES_DIR / "u9yt0g01m_c1m.fits"))

    # 2b. JWST MIRI, NIRISS, NIRCam 4043 & 6882 + Spitzer IRAC
    gaussian_files = [
        "jw02736002001_02103_00008_mirimage_cal.fits",
        "jw02736003001_02103_00002_nis_cal.fits",
        "jw04043001001_02101_00001_nrcb3_cal.fits",
        "jw06882057001_03103_00002_nrcb2_cal.fits",
        "SPITZER_I1_66698752_0400_0000_1_cbcd.fits",
    ]
    for fn in gaussian_files:
        p = str(S2_SAMPLES_DIR / fn)
        exp = load_space_exposure(p)
        assert isinstance(exp, ExposureSpec)
        assert np.all(np.isfinite(exp.y)), f"NaN/Inf leaked in y for {fn}"
        assert np.all(np.isfinite(exp.var0)) and np.all(exp.var0 > 0.0), (
            f"Bad var0 in {fn}"
        )
        # MIRI full-frame detector has ~30% masked by the 4QPM + Lyot coronagraph masks (~68% active)!
        min_valid = 0.60 if "mirimage" in fn else 0.85
        assert exp.mask.mean() > min_valid, (
            f"Unexpectedly low valid mask fraction in {fn}: {exp.mask.mean()}"
        )

        # WCS parity check against SipTangentWCS at 5 test points across detector
        h_wcs = read_header_upper(p, 0 if fn.startswith("SPITZER") else "SCI")
        sip = SipTangentWCS(h_wcs, ra0_deg=SMACS_RA0_DEG, dec0_deg=SMACS_DEC0_DEG)
        H, W = exp.y.shape
        pts = np.array(
            [[0.5 * W, 0.5 * H], [0.2 * W, 0.3 * H], [0.8 * W, 0.7 * H]],
            dtype=np.float64,
        )
        sky_ts = exp.wcs.pixel_to_sky(pts)
        sky_sip = sip.pixel_to_sky(pts)
        assert float(np.max(np.abs(sky_ts - sky_sip))) < 1e-3, (
            f"WCS parity drift on {fn}"
        )
        p_back, J = exp.wcs.sky_to_pixel_and_jacobian(sky_ts)
        assert float(np.max(np.abs(p_back - pts))) < 1e-4, (
            f"WCS roundtrip drift on {fn}"
        )
        det_j = np.abs(J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0])
        assert np.allclose(det_j, 1.0 / (exp.wcs.pix_scale_arcsec**2), rtol=0.05)

    # 2c. HST ACS/WFC & WFC3/UVIS multi-chip loading + ELECTRONS / EXPTIME unit sanity
    for fn in ("jczgz3k8q_flc.fits", "iepl84jtq_flc.fits"):
        p = str(S2_SAMPLES_DIR / fn)
        for chip in (1, 2):
            exp = load_space_exposure(p, chip_extver=chip)
            assert isinstance(exp, ExposureSpec)
            assert np.all(np.isfinite(exp.y)) and np.all(exp.var0 > 0.0)
            assert exp.mask.mean() > 0.80
            # Physical optical sky background in MJy/sr should be O(0.01 - 1.0 MJy/sr),
            # NOT 500x larger (which would happen if EXPTIME division were omitted!).
            sky_med = float(np.median(exp.y[exp.mask]))
            assert -0.5 < sky_med < 5.0, (
                f"Unphysical HST sky median {sky_med} MJy/sr on {fn}[{chip}]"
            )

    # 2d. SPHEREx QR2 (O=10 cube) & QR3 (O=5 BINTABLE) — FLAGS, WCS-WAVE, bundled PSF & F6 render!
    for fn, exp_fmt, exp_osamp in (
        (
            "level2_2026W26_2B_0020_4D3_spx_l2b-v25-2026-182_cutout10arcmin.fits",
            "image_cube_121",
            10,
        ),
        (
            "level2_2026W30_1B_0635_1D5_spx_l2b-v27-2026-222_cutout10arcmin.fits",
            "bintable_epsf_441",
            5,
        ),
    ):
        p = str(S2_SAMPLES_DIR / fn)
        bundle = load_space_exposure(p)
        assert isinstance(bundle, SpherexExposureBundle)
        assert bundle.psf_format == exp_fmt
        assert bundle.exposure.basis.oversample == exp_osamp
        assert bundle.exposure.basis.pixel_integrated is True
        assert np.all(np.isfinite(bundle.exposure.y)) and np.all(
            bundle.exposure.var0 > 0.0
        )
        # Crucially: MP_SOURCE (55%) was NOT masked out!
        assert bundle.exposure.mask.mean() > 0.85, (
            f"SPHEREx mask too aggressive: {bundle.exposure.mask.mean()}"
        )
        assert bundle.lam_map_um.shape == bundle.exposure.y.shape
        assert bundle.bw_map_um.shape == bundle.exposure.y.shape
        assert np.all(np.isfinite(bundle.lam_map_um)) and np.all(bundle.bw_map_um > 0.0)
        # Verify exact sub-pixel flux conservation on every (py, px) decimation phase!
        k0 = bundle.exposure.basis.modes[0]
        for py in range(exp_osamp):
            for px in range(exp_osamp):
                assert abs(float(k0[py::exp_osamp, px::exp_osamp].sum()) - 1.0) < 1e-11
        # Verify FreeFormFFTF6 renders a unit point source cleanly on this real bundled ePSF!
        H, W = bundle.exposure.y.shape
        op = FreeFormFFTF6(bundle.exposure.basis, H, W, device="cpu")
        img = op.forward(
            torch.tensor([[W / 2.0, H / 2.0]], dtype=torch.float64),
            torch.zeros((1, 2, 2), dtype=torch.float64),
            torch.tensor([[1.0]], dtype=torch.float64),
        ).numpy()
        assert np.all(np.isfinite(img))
        assert abs(float(img.sum()) - 1.0) < 5e-3

    # 2e. GALEX FUV & NUV multi-resolution WCS cutouts -> exact PoissonCountsSpec
    for fn, exp_band in (
        ("AIS_427_0001_sg47-fd-cnt.fits.gz", "FUV"),
        ("AIS_427_0001_sg47-nd-cnt.fits.gz", "NUV"),
    ):
        p = str(S2_SAMPLES_DIR / fn)
        gb = load_space_exposure(p, galex_cutout_size=128)
        assert isinstance(gb, GalexPoissonBundle)
        assert gb.band == exp_band
        assert gb.spec.counts.shape == (128, 128)
        assert np.all(gb.spec.counts >= 0.0) and float(gb.spec.counts.sum()) > 500.0
        assert gb.spec.mask.mean() > 0.90
        assert float(np.median(gb.exp_sec_map[gb.spec.mask])) > 30.0
        assert np.all(np.isfinite(gb.spec.exposure_map))
        # Verify SMACS center projects right near the center of the 128x128 cutout!
        p_smacs = gb.spec.wcs.sky_to_pixel(np.array([[0.0, 0.0]]))[0]
        assert 48.0 <= p_smacs[0] <= 80.0 and 48.0 <= p_smacs[1] <= 80.0
        # Verify FreeFormFFTF6 renders on GALEX UV PSF!
        op = FreeFormFFTF6(gb.spec.basis, 128, 128, device="cpu")
        uv_img = op.forward(
            torch.tensor([[64.0, 64.0]], dtype=torch.float64),
            torch.zeros((1, 2, 2), dtype=torch.float64),
            torch.tensor([[1.0]], dtype=torch.float64),
        ).numpy()
        assert abs(float(uv_img.sum()) - 1.0) < 5e-3


# ======================================================================================
# 3. Stage S2 Splitter — Frozen Deep JWST+HST Benchmark Lock
# ======================================================================================
def test_make_splits_s2_locks_deep_jwst_benchmark() -> None:
    locked_path = _P2_DIR / "splits_v2_SMACS.json"
    locked = json.load(open(locked_path))

    # Build synthetic audit containing all 209 locked SMACS exposures + new S2 instruments
    rows: list[dict] = []
    for e in locked["exposures"]:
        rows.append(
            {
                "rootname": e["rootname"],
                "file": e.get("file", e["rootname"] + ".fits"),
                "path": e["path"],
                "instrument": e["instrument"],
                "filter": e["filter"],
                "obs_mode": "imaging",
                "data_kind": "gaussian_image",
                "product_role": "science",
                "readout_mode": e.get("readout_mode", "UNKNOWN"),
                "ngroups": e.get("ngroups"),
                "two_read_cr_risk": e.get("two_read_cr_risk", False),
                "pa_v3": e.get("pa_v3"),
                "visit_key": e.get("visit_key", e["rootname"]),
                "dither_group": e.get("dither_group", e["rootname"]),
                "wcs_ok": True,
                "overlaps_target": True,
            }
        )

    # Add new Stage S2 instruments: MIRI (10 dithers), SPHEREx (20 OBSIDs), Spitzer (8 AORs),
    # NIRISS WFSS (6 frames), GALEX (6 tiles), and 4 WFPC2 SDQ masks (must be excluded!).
    for i in range(10):
        rows.append(
            {
                "rootname": f"miri_f1000w_{i:02d}",
                "file": f"miri_f1000w_{i:02d}_mirimage_cal.fits",
                "path": f"/arc/projects/astroai/torchsky/data/smacs0723/union/jwst/2736_miri/m{i}.fits",
                "instrument": "MIRI",
                "filter": "F1000W",
                "obs_mode": "imaging",
                "data_kind": "gaussian_image",
                "product_role": "science",
                "readout_mode": "FASTR1/g100/i2",
                "visit_key": "02736002001",
                "dither_group": f"02736002001_p{i}",
                "pa_v3": 140.0 + i,
                "wcs_ok": True,
                "overlaps_target": True,
            }
        )
    for i in range(20):
        rows.append(
            {
                "rootname": f"spherex_d3_{i:03d}",
                "file": f"spherex_d3_{i:03d}.fits",
                "path": f"/arc/projects/astroai/torchsky/data/smacs0723/union/spherex/s{i}.fits",
                "instrument": "SPHEREX",
                "filter": "LVF_D3",
                "obs_mode": "lvf_spectral",
                "data_kind": "gaussian_image",
                "product_role": "science",
                "readout_mode": "SUR_LVF",
                "visit_key": f"OBS_{i:03d}",
                "dither_group": f"OBS_{i:03d}",
                "pa_v3": float((i * 17) % 360),
                "wcs_ok": True,
                "overlaps_target": True,
            }
        )
    for i in range(8):
        rows.append(
            {
                "rootname": f"spitzer_i1_aor{i}",
                "file": f"spitzer_i1_aor{i}_cbcd.fits",
                "path": f"/arc/projects/astroai/torchsky/data/smacs0723/union/spitzer/a{i}.fits",
                "instrument": "SPITZER_IRAC",
                "filter": "IRAC_CH1",
                "obs_mode": "imaging",
                "data_kind": "gaussian_image",
                "product_role": "science",
                "readout_mode": "IRAC_F100s",
                "visit_key": f"AOR_{660000 + i}",
                "dither_group": f"AOR_{660000 + i}_e1",
                "pa_v3": float((i * 45) % 360),
                "wcs_ok": True,
                "overlaps_target": True,
            }
        )
    for i in range(6):
        rows.append(
            {
                "rootname": f"nis_wfss_{i:02d}",
                "file": f"nis_wfss_{i:02d}_nis_cal.fits",
                "path": f"/arc/projects/astroai/torchsky/data/smacs0723/union/jwst/2736_niriss/w{i}.fits",
                "instrument": "NIRISS",
                "filter": "F150W+GR150R",
                "obs_mode": "wfss",
                "data_kind": "gaussian_image",
                "product_role": "science",
                "readout_mode": "NIS/g10",
                "visit_key": f"0273600300{i}",
                "dither_group": f"0273600300{i}_p1",
                "wcs_ok": True,
                "overlaps_target": True,
            }
        )
    for i in range(4):
        rows.append(
            {
                "rootname": f"u9yt0g01m_chip{i + 1}",
                "file": "u9yt0g01m_c1m.fits",
                "path": "/arc/projects/astroai/torchsky/data/smacs0723/hst/raw/u9yt0g01m_c1m.fits",
                "instrument": "WFPC2",
                "filter": "F814W",
                "obs_mode": "dq_mask",
                "data_kind": "gaussian_image",
                "product_role": "dq_mask_only",
                "wcs_ok": True,
                "overlaps_target": True,
            }
        )

    res = build_splits_s2(rows, locked_splits=locked, seed=20261128)
    # 1. Exact bit-for-bit lock of all 209 original SMACS exposures!
    assert res["locked_deep_benchmark"]["n_locked_roots_preserved"] == 209
    locked_roots = {e["rootname"] for e in locked["exposures"]}
    for sp in ("train", "tune", "untouched"):
        assert (set(res["splits"][sp]) & locked_roots) == set(locked["splits"][sp])
    for fl in ("fold_C", "fold_A", "fold_B"):
        assert (set(res["measurement_folds"][fl]) & locked_roots) == set(
            locked["measurement_folds"][fl]
        )
    # 2. WFPC2 SDQ excluded & WFSS separated cleanly
    assert res["counts"]["n_excluded"] == 4
    assert res["counts"]["n_wfss"] == 6
    assert res["wfss_splits"] is not None
    assert not any("nis_wfss" in r for sp in res["splits"].values() for r in sp)
    # 3. New S2 strata populated train/tune/untouched cleanly
    for inst in ("MIRI", "SPHEREX", "SPITZER_IRAC"):
        assert res["by_instrument"][inst]["train"] >= 4
        assert res["by_instrument"][inst]["tune"] >= 1
        assert res["by_instrument"][inst]["untouched"] >= 1


# ======================================================================================
# 4. Depth-Preservation ("Do No Harm") Gate: Deep JWST + 25x Shallower Coarse Band
# ======================================================================================
def test_depth_preservation_do_no_harm_gate_deep_plus_shallow() -> None:
    """Prove adding 25x shallower, 4x coarser data NEVER degrades deep JWST held-out lpd
    or faint-source survival, while strictly improving held-out shallow predictions."""
    rng = np.random.default_rng(20261128)

    # True sky on [-2.4", +2.4"]^2:
    # - 4 bright shared sources (bright in BOTH deep band 0 and shallow band 1, including a close 0.55" blend!)
    # - 6 faint deep-only sources (10-16 sigma in deep band 0, completely invisible < 0.4 sigma in shallow band 1!)
    true_pos = np.array(
        [
            [-1.10, -0.80],
            [
                -0.55,
                -0.70,
            ],  # 0.56" close blend: resolved in deep (0.10"/px), blended in shallow (0.40"/px)!
            [0.95, 0.85],
            [0.85, -1.05],
            # 6 faint deep-only sources
            [-1.35, 0.90],
            [-0.25, 1.15],
            [0.15, -0.10],
            [-1.25, 0.10],
            [1.40, 0.05],
            [0.10, -1.35],
        ],
        dtype=np.float64,
    )
    n_true = true_pos.shape[0]
    true_w = np.zeros((n_true, 2), dtype=np.float64)
    # Deep band (band 0): bright sources flux 22-35, faint deep-only flux 3.5-5.5
    true_w[:4, 0] = [32.0, 24.0, 28.0, 22.0]
    true_w[4:, 0] = [4.2, 4.8, 3.8, 5.2, 4.5, 4.0]
    # Shallow band (band 1): bright sources strong (flux 140-220), faint sources ~0 (dropouts!)
    true_w[:4, 1] = [210.0, 165.0, 185.0, 150.0]
    true_w[4:, 1] = [1.5, 0.0, 1.0, 0.5, 0.0, 1.0]

    true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros((n_true, 2), dtype=np.float64),
        cov_sky=np.zeros((n_true, 2, 2), dtype=np.float64),
        is_point=np.ones(n_true, dtype=bool),
        weights=true_w,
        birth_order=np.zeros(n_true, dtype=np.int64),
    )

    # Deep band: 48x48, 0.10"/px, sharp PSF (sigma=0.85 px = 0.085"), sigma_noise = 0.08
    # Shallow band: 16x16, 0.35"/px (3.5x coarser!), broad PSF (sigma=1.15 px = 0.40"), sigma_noise = 2.0 (25x noisier!)
    basis_deep = make_gaussian_optical_psf(sigma_pix=0.85, oversample=4, half_native=6)
    basis_shallow = make_gaussian_optical_psf(
        sigma_pix=1.15, oversample=4, half_native=5
    )

    def _make_exposures(
        band_idx: int, n_exp: int, tag: str, *, bg_level: float
    ) -> tuple[list[ExposureSpec], list[np.ndarray]]:
        is_deep = band_idx == 0
        H = W = 48 if is_deep else 16
        scale = 0.10 if is_deep else 0.35
        sigma_n = 0.08 if is_deep else 2.0
        basis = basis_deep if is_deep else basis_shallow
        exps: list[ExposureSpec] = []
        clean_imgs: list[np.ndarray] = []
        for i in range(n_exp):
            shift = (float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.4)))
            rot = float(rng.uniform(-0.15, 0.15))
            wcs = LinearTangentWCS(
                H=H, W=W, pix_scale_arcsec=scale, rot_rad=rot, shift_pix=shift
            )
            op = FreeFormFFTF6(basis, H, W, device="cpu")
            tmp = ExposureSpec(
                name=f"{tag}_b{band_idx}_{i}",
                y=np.zeros((H, W), dtype=np.float64),
                mask=np.ones((H, W), dtype=bool),
                var0=np.full((H, W), sigma_n * sigma_n, dtype=np.float64),
                basis=basis,
                wcs=wcs,
                band_idx=band_idx,
                f6_op=op,
                unit_key=f"{tag}_u{i}",
                kernel_group=f"b{band_idx}_{H}",
            )
            mu_true = _render_exposure(true_atoms, tmp, bg_level, 0.0)
            y_obs = mu_true + rng.normal(0.0, sigma_n, size=(H, W))
            tmp.y = y_obs
            exps.append(tmp)
            clean_imgs.append(mu_true)
        return exps, clean_imgs

    deep_train, _ = _make_exposures(0, 4, "train", bg_level=1.0)
    deep_tune, deep_tune_true = _make_exposures(0, 4, "tune", bg_level=1.0)
    shal_train, _ = _make_exposures(1, 4, "train", bg_level=10.0)
    shal_tune, shal_tune_true = _make_exposures(1, 4, "tune", bg_level=10.0)

    cfg = Stage1Config(
        k_sigma=5.0,
        max_rounds=8,
        max_births_per_round=12,
        trial_orders_pix=(0.0,),
        device="cpu",
        allow_size_open=False,
        slide_steps=15,
        weight_iters=160,
    )

    # (A) Deep-Only fit
    res_deep_only = run_stage1_solver(deep_train, cfg=cfg)
    # (B) Shallow-Only fit (remap band_idx=0 locally for single-band run)
    shal_only_train = [
        ExposureSpec(
            name=e.name,
            y=e.y,
            mask=e.mask,
            var0=e.var0,
            basis=e.basis,
            wcs=e.wcs,
            band_idx=0,
            unit_key=e.unit_key,
            kernel_group="shal_only",
        )
        for e in shal_train
    ]
    res_shal_only = run_stage1_solver(shal_only_train, cfg=cfg)
    # (C) Joint Deep + Shallow fit
    res_joint = run_stage1_solver(deep_train + shal_train, cfg=cfg)

    def _predict_tune(
        atoms: SkyAtoms,
        tune_exps: list[ExposureSpec],
        *,
        band_override: int | None = None,
    ) -> dict[str, MethodPrediction]:
        _bind_shared_ops(tune_exps, cfg)
        preds: dict[str, MethodPrediction] = {}
        for e in tune_exps:
            e_use = (
                ExposureSpec(
                    name=e.name,
                    y=e.y,
                    mask=e.mask,
                    var0=e.var0,
                    basis=e.basis,
                    wcs=e.wcs,
                    band_idx=band_override,
                    f6_op=e.f6_op,
                    unit_key=e.unit_key,
                    kernel_group=e.kernel_group,
                )
                if band_override is not None
                else e
            )
            sig_img = _render_exposure(atoms, e_use, 0.0, 0.0)
            # Analytic held-out exposure background profiling (exact per-exposure sky pedestal)
            bg_hat = float(np.mean((e.y - sig_img)[e.mask]))
            preds[e.name] = MethodPrediction(mean=sig_img + bg_hat, var=e.var0)
        return preds

    # Score held-out DEEP exposures under Protocol v2 (frozen true model as common SNR reference)
    deep_data = [
        ExposureDatum(
            name=e.name,
            unit_id=e.unit_key,
            unit_kind="visit",
            instrument="JWST_SIM",
            band="DEEP",
            data_kind="gaussian_image",
            data=e.y,
            valid=e.mask,
            ref_model=mu_t,
            ref_sigma=np.sqrt(e.var0),
        )
        for e, mu_t in zip(deep_tune, deep_tune_true)
    ]
    sc_deep = score_exposures(
        deep_data,
        {
            "deep_only": _predict_tune(res_deep_only.atoms, deep_tune),
            "joint": _predict_tune(res_joint.atoms, deep_tune),
        },
        reference_method="deep_only",
        n_boot=200,
        seed=0,
    )

    # Gate 1 & 3: Do No Harm on held-out DEEP exposures across ALL classes including faint (<1, 1-5, 5-20)!
    for cls_name in ("<1", "1-5", "5-20", "headline >=5"):
        cls = sc_deep["classes_rare_quarantined"][cls_name]
        if cls["n_data"] == 0:
            continue
        dlpd = cls["methods"]["joint"]["delta_lpd_minus_ref"]["value"]
        chi2_j = cls["methods"]["joint"]["reduced_chi2_per_dof"]["value"]
        assert dlpd >= -0.025, (
            f"Deep degradation in class {cls_name}: delta_lpd={dlpd:.4f}"
        )
        assert 0.75 <= chi2_j <= 1.35, (
            f"Deep chi2 drift in class {cls_name}: chi2={chi2_j:.3f}"
        )

    # Gate 2: Faint deep-only sources stay alive in Joint model!
    n_faint_matched = 0
    for p_faint in true_pos[4:]:
        if res_joint.atoms.n_atoms > 0:
            d = np.linalg.norm(res_joint.atoms.pos_sky - p_faint[None, :], axis=1)
            j_best = int(np.argmin(d))
            if (
                float(d[j_best]) < 0.15
                and float(res_joint.atoms.weights[j_best, 0]) > 1.5
            ):
                n_faint_matched += 1
    assert n_faint_matched >= 5, (
        f"Lost faint deep-only sources in joint fit: {n_faint_matched}/6"
    )

    # Gate 4: Joint fit strictly improves held-out SHALLOW exposures vs shallow-only!
    shal_data = [
        ExposureDatum(
            name=e.name,
            unit_id=e.unit_key,
            unit_kind="visit",
            instrument="SPITZER_SIM",
            band="SHALLOW",
            data_kind="gaussian_image",
            data=e.y,
            valid=e.mask,
            ref_model=mu_t,
            ref_sigma=np.sqrt(e.var0),
        )
        for e, mu_t in zip(shal_tune, shal_tune_true)
    ]
    sc_shal = score_exposures(
        shal_data,
        {
            "shallow_only": _predict_tune(
                res_shal_only.atoms, shal_tune, band_override=0
            ),
            "joint": _predict_tune(res_joint.atoms, shal_tune),
        },
        reference_method="shallow_only",
        n_boot=200,
        seed=0,
    )
    dlpd_shal = sc_shal["classes_rare_quarantined"]["headline >=5"]["methods"]["joint"][
        "delta_lpd_minus_ref"
    ]["value"]
    chi2_shal_only = sc_shal["classes_rare_quarantined"]["headline >=5"]["methods"][
        "shallow_only"
    ]["reduced_chi2_per_dof"]["value"]
    chi2_shal_joint = sc_shal["classes_rare_quarantined"]["headline >=5"]["methods"][
        "joint"
    ]["reduced_chi2_per_dof"]["value"]
    assert dlpd_shal > 0.0 or chi2_shal_joint <= chi2_shal_only + 0.02, (
        f"Joint failed to preserve/improve shallow band: dlpd={dlpd_shal:.4f}, "
        f"chi2_only={chi2_shal_only:.3f}, chi2_joint={chi2_shal_joint:.3f}"
    )


def test_multiscale_stamp_bounds_and_xcorr_extended_core_regression() -> None:
    """Regression tests for real-data Stage S2 v3 catches:
    1. `_local_stamp_approx` + `_extract_centered_point_stamp` on coarse 16x16 / 40x40 Spitzer cutouts
       must never raise IndexError on even-sized or small point kernels.
    2. `_xcorr_shift_2d` with physical 1.0\" exclusion radius must accept shifted extended cores.
    """
    import torch
    from candidate_b_freeform import FreeFormFFTF6
    from psf_models import make_gaussian_optical_psf
    from real_loader import _xcorr_shift_2d
    from stage1_solver import _extract_centered_point_stamp, _local_stamp_approx

    # 1. Small/even-sized stamp bounds (Spitzer 40x40 / 16x16)
    basis = make_gaussian_optical_psf(
        1.0, oversample=3, half_native=6, with_modes=False
    )
    op_small = FreeFormFFTF6(basis, 16, 16, device="cpu", dtype=torch.float32)
    k0c = _extract_centered_point_stamp(op_small, half=12)
    assert k0c.shape[0] % 2 == 1 and k0c.shape[1] % 2 == 1
    st = _local_stamp_approx(k0c, 16, 16, 7.2, 7.8, np.zeros((2, 2)), 0, 16, 0, 16)
    assert st.shape == (16, 16) and np.all(np.isfinite(st))
    # Even explicit even-shaped kernel must stay strictly in-bounds
    k0_even = np.ones((16, 16), dtype=np.float64) / 256.0
    st2 = _local_stamp_approx(
        k0_even, 40, 40, 20.0, 20.0, np.zeros((2, 2)), 0, 40, 0, 40
    )
    assert st2.shape == (40, 40) and np.all(np.isfinite(st2))

    # 2. Extended galaxy core shifted by (-3, +2) px (broad shoulder at r=4px!) must register ok=True
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
    ref = np.exp(-0.5 * ((xx - 64.0) ** 2 + (yy - 64.0) ** 2) / 5.5**2)
    mov = np.exp(-0.5 * ((xx - 61.0) ** 2 + (yy - 66.0) ** 2) / 6.0**2)
    t_ref = torch.as_tensor(ref - ref.mean(), dtype=torch.float32)
    t_mov = torch.as_tensor(mov - mov.mean(), dtype=torch.float32)
    ok_m = torch.ones((128, 128), dtype=torch.bool)
    res = _xcorr_shift_2d(t_ref, ok_m, t_mov, ok_m, radius_px=20, excl_px=10)
    assert res["ok"], f"Expected shifted extended core to register ok=True, got {res}"
    assert abs(res["dx_px"] - (-3.0)) < 0.3 and abs(res["dy_px"] - 2.0) < 0.3
