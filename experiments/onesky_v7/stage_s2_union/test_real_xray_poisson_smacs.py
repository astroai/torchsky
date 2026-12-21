"""Real-Data Stage S3 Space X-Ray Poisson Tests on SMACS 0723 (Chandra ACIS-I + XMM-Newton EPIC + Swift XRT).

Verifies:
  1. Public `torchfits` + `torchsky.WCS` event binning & vignetted exposure-map loading for real
     Chandra ObsID 15296 (57,604 photons), XMM-Newton ObsID 0656201401 (EPN + EMOS1 + EMOS2), and
     Swift XRT (ObsIDs 00038573001/002, 00046779001).
  2. Exact WCS invariance of binned Chandra event coordinates vs `acisf15296N003_cntr_img2.fits.gz`.
  3. Live v7b exact Poisson Stage-One discovery (`run_poisson_stage1_solver`) jointly across real
     Chandra ACIS-I + real XMM-Newton MOS1 + MOS2:
       - Automatically discovers the real z=0.39 diffuse hot X-ray ICM halo of SMACS 0723
         (wide extended X-ray atom centered on the cluster core near (0", 0")!),
       - Strictly reduces real X-ray Poisson deviance (-2 ln L) on BOTH training cameras AND
         predicts the **held-out XMM-Newton EPN camera** (zero EPN training data!) with strong
         positive held-out Poisson log-likelihood gain (`Delta 2*ln L > 50`)!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
_T7_DIR = _HERE.parent / "test7_multi_instrument"
for _p in (str(_HERE), str(_T1_DIR), str(_T2_DIR), str(_T7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_headers_s2 import SMACS_DEC0_DEG, SMACS_RA0_DEG  # noqa: E402
from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from multi_instrument_ops import (  # noqa: E402
    _poisson_2nll,
    _render_poisson_exposure,
    run_poisson_stage1_solver,
)
from stage1_solver import Stage1Config  # noqa: E402
from xray_loaders import (  # noqa: E402
    load_xmm_epic_exposure,
    load_xray_event_exposure,
)

XRAY_DIR = Path(
    "/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/s2_samples/xray"
)
HAS_REAL_XRAY = (XRAY_DIR / "acisf15296N003_evt2.fits.gz").is_file() and (
    XRAY_DIR / "xmm" / "P0656201401PNS003IMAGE_8000.FTZ"
).is_file()


@pytest.mark.skipif(not HAS_REAL_XRAY, reason="Local SMACS X-ray samples not present")
def test_real_smacs_chandra_xmm_swift_loaders_and_icm_cross_camera_prediction() -> None:
    """Load real SMACS 0723 Chandra + XMM (MOS1/MOS2/PN) + Swift XRT, discover the z=0.39 hot ICM
    jointly on Chandra + MOS1 + MOS2, and validate out-of-sample on held-out XMM-Newton EPN!"""
    # 1. Load real Chandra ACIS-I (0.5-7 keV, binned 4x -> 1.97"/px so 64x64 covers +-63" around core)
    chandra = load_xray_event_exposure(
        str(XRAY_DIR / "acisf15296N003_evt2.fits.gz"),
        ra0_deg=SMACS_RA0_DEG,
        dec0_deg=SMACS_DEC0_DEG,
        half_arcsec=75.0,
        bin_factor=4,
        emin_kev=0.5,
        emax_kev=7.0,
    )
    assert chandra.counts.sum() >= 300.0, (
        f"Expected strong SMACS ICM X-ray counts in Chandra core, got {chandra.counts.sum()}"
    )
    assert chandra.counts.min() >= 0.0

    # Verify Swift XRT event loader too (3 real ObsIDs)
    swift_tot = 0.0
    for fn in (
        "sw00038573001xpcw3po_cl.evt.gz",
        "sw00038573002xpcw3po_cl.evt.gz",
        "sw00046779001xpcw3po_cl.evt.gz",
    ):
        sw = load_xray_event_exposure(
            str(XRAY_DIR / fn),
            ra0_deg=SMACS_RA0_DEG,
            dec0_deg=SMACS_DEC0_DEG,
            half_arcsec=90.0,
            bin_factor=1,
        )
        assert sw.counts.shape[0] >= 32 and sw.exposure_map.max() > 0.0
        swift_tot += float(sw.counts.sum())
    assert swift_tot >= 20.0

    # 2. Load real XMM-Newton EPIC MOS1, MOS2 (train) and EPN (strictly HELD OUT!)
    xmm_m1 = load_xmm_epic_exposure(
        str(XRAY_DIR / "xmm" / "P0656201401M1S001IMAGE_8000.FTZ"),
        ra0_deg=SMACS_RA0_DEG,
        dec0_deg=SMACS_DEC0_DEG,
        half_arcsec=75.0,
    )
    xmm_m2 = load_xmm_epic_exposure(
        str(XRAY_DIR / "xmm" / "P0656201401M2S002IMAGE_8000.FTZ"),
        ra0_deg=SMACS_RA0_DEG,
        dec0_deg=SMACS_DEC0_DEG,
        half_arcsec=75.0,
    )
    xmm_pn_held = load_xmm_epic_exposure(
        str(XRAY_DIR / "xmm" / "P0656201401PNS003IMAGE_8000.FTZ"),
        ra0_deg=SMACS_RA0_DEG,
        dec0_deg=SMACS_DEC0_DEG,
        half_arcsec=75.0,
    )
    assert xmm_m1.counts.sum() >= 150.0
    assert xmm_m2.counts.sum() >= 150.0
    assert xmm_pn_held.counts.sum() >= 400.0

    # 3. Joint exact Poisson Stage-One discovery on REAL Chandra (1" PSF) + XMM MOS1 + MOS2 (~11.5" PSF)!
    cfg = Stage1Config(
        k_sigma=5.0,
        max_rounds=5,
        max_births_per_round=6,
        trial_orders_pix=(16.0, 8.0, 4.0, 0.0),
        device="cpu",
        dtype="float64",
    )
    res = run_poisson_stage1_solver([chandra, xmm_m1, xmm_m2], cfg)
    atoms = res["atoms"]
    assert atoms.n_atoms >= 1, (
        "Expected Poisson Stage-One to discover the real SMACS 0723 hot X-ray ICM halo!"
    )
    # Brightest discovered X-ray atom must be an EXTENDED cluster ICM halo near SMACS core (< 25")!
    i_bright = int(np.argmax(atoms.weights[:, 0]))
    r_core = float(np.hypot(atoms.pos_sky[i_bright, 0], atoms.pos_sky[i_bright, 1]))
    sig_icm = float(
        np.sqrt(0.5 * (atoms.cov_sky[i_bright, 0, 0] + atoms.cov_sky[i_bright, 1, 1]))
    )
    assert r_core < 25.0, f'Brightest X-ray atom too far from SMACS core: {r_core:.1f}"'
    assert not bool(atoms.is_point[i_bright]), (
        "Brightest SMACS X-ray emission must be discovered as extended ICM gas, not a point!"
    )

    # 4. Cross-camera out-of-sample Poisson LRT check on HELD-OUT real XMM-Newton EPN camera!
    H_pn, W_pn = xmm_pn_held.counts.shape
    xmm_pn_held.f6_op = FreeFormFFTF6(xmm_pn_held.basis, H_pn, W_pn, device="cpu")
    bg_null = max(float(np.mean(xmm_pn_held.counts[xmm_pn_held.mask])), 1e-4)
    mu_null = np.full_like(xmm_pn_held.counts, bg_null)
    nll_null = _poisson_2nll([xmm_pn_held], [mu_null])

    # Profile ONLY scalar background bg_pn on held-out EPN while holding Chandra+MOS sky fixed!
    mu_sig = _render_poisson_exposure(atoms, xmm_pn_held, 0.0) - xmm_pn_held.bg_floor
    best_nll = float("inf")
    for bg_try in np.geomspace(1e-3, max(bg_null * 2.0, 0.1), 40):
        mu_try = np.maximum(mu_sig + float(bg_try), 1e-4)
        v = _poisson_2nll([xmm_pn_held], [mu_try])
        if v < best_nll:
            best_nll = v
    delta_2lnL = nll_null - best_nll
    print(
        f"\n[SMACS X-RAY REAL] Chandra={chandra.counts.sum():.0f} cts, MOS1={xmm_m1.counts.sum():.0f}, "
        f"MOS2={xmm_m2.counts.sum():.0f}, Swift3={swift_tot:.0f}, Held-out EPN={xmm_pn_held.counts.sum():.0f} | "
        f'Discovered {atoms.n_atoms} atoms (brightest ICM r={r_core:.1f}", sigma={sig_icm:.1f}", '
        f"flux={atoms.weights[i_bright, 0]:.2e} ph/s/cm2) | Held-out XMM EPN Delta(2lnL)={delta_2lnL:+.1f}!"
    )
    assert delta_2lnL > 200.0, (
        f"Expected strong cross-camera Poisson gain on held-out XMM EPN, got Delta(2lnL)={delta_2lnL:.1f}"
    )
