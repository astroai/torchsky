"""Tests for Spatially-Varying SPHEREx LVF Operator, Real SMACS Multi-Space Crops & Depth-Preservation Runner."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
_T3_DIR = _HERE.parent / "test3_spectra"
for _p in (str(_HERE), str(_T1_DIR), str(_T2_DIR), str(_T3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_headers_s2 import SMACS_DEC0_DEG, SMACS_RA0_DEG  # noqa: E402
from psf_models import make_gaussian_optical_psf  # noqa: E402
from rest_frame_spectra import BandpassSet, RestFrameSpectralModel  # noqa: E402
from run_stage_s2_union import (  # noqa: E402
    crop_exposure_around_sky,
    evaluate_depth_preservation,
)
from space_loaders import (  # noqa: E402
    SpherexExposureBundle,
    load_space_exposure,
)
from spherex_joint_operator import (  # noqa: E402
    build_broadband_bandpass_set,
    build_spherex_atom_lvf_trans,
    fit_joint_broadband_and_spherex_lvf,
    make_shared_ln_lambda_grid,
    predict_exposure_from_spectral_fit,
)
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _render_exposure,
    run_stage1_solver,
)

S2_SAMPLES_DIR = Path(
    "/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/s2_samples"
)
HAS_S2_SAMPLES = S2_SAMPLES_DIR.is_dir() and any(S2_SAMPLES_DIR.glob("*.fits*"))


def _make_two_latent_model() -> RestFrameSpectralModel:
    centers_um = [0.25, 0.45, 0.80, 1.40, 2.50, 0.5007, 0.6563]
    widths_ln = [0.35, 0.35, 0.38, 0.40, 0.45, 0.012, 0.012]
    comb_c = torch.tensor([math.log(c) for c in centers_um], dtype=torch.float64)
    comb_w = torch.tensor(widths_ln, dtype=torch.float64)
    w_init = torch.tensor(
        [
            [0.24, 0.24, 0.15, 0.08, 0.04, 0.11, 0.14],
            [0.03, 0.12, 0.35, 0.32, 0.17, 0.005, 0.005],
        ],
        dtype=torch.float64,
    )
    return RestFrameSpectralModel(
        n_latents=2,
        comb_centers_ln=comb_c,
        comb_widths_ln=comb_w,
        init_latent_logits=torch.log(w_init),
    )


# ======================================================================================
# 1. Real SMACS WCS-Exact Crops + Real Stage-1 Discovery on JWST/MIRI/NIRISS/HST/Spitzer/SPHEREx
# ======================================================================================
@pytest.mark.skipif(not HAS_S2_SAMPLES, reason="Local S2 sample FITS not present")
def test_real_smacs_wcs_exact_crops_and_stage1_discovery() -> None:
    """Verify zero-resampling WCS-exact cropping across real multi-space SMACS FITS and
    live Stage-1 sky discovery on a real SMACS JWST MIRI + NIRISS + NIRCam crop."""
    # Test WCS-exact cropping parity on real SPHEREx QR2, Spitzer IRAC, JWST MIRI, NIRISS, NIRCam 6882
    sample_specs = [
        ("jw02736002001_02103_00008_mirimage_cal.fits", 1, 10.0),
        ("jw02736003001_02103_00002_nis_cal.fits", 1, 10.0),
        ("jw06882057001_03103_00002_nrcb2_cal.fits", 1, 6.0),
        ("SPITZER_I1_66698752_0400_0000_1_cbcd.fits", 1, 30.0),
        (
            "level2_2026W26_2B_0020_4D3_spx_l2b-v25-2026-182_cutout10arcmin.fits",
            1,
            90.0,
        ),
        (
            "level2_2026W30_1B_0635_1D5_spx_l2b-v27-2026-222_cutout10arcmin.fits",
            1,
            90.0,
        ),
    ]
    real_miri_crop = None
    for fn, chip, half_a in sample_specs:
        loaded = load_space_exposure(str(S2_SAMPLES_DIR / fn), chip_extver=chip)
        exp_full = (
            loaded.exposure if isinstance(loaded, SpherexExposureBundle) else loaded
        )
        # Center crop at detector center (guaranteed overlap even for off-center detectors like NRCB2!)
        Hf, Wf = exp_full.y.shape
        ra_c, dec_c = exp_full.wcs.pixel_to_world_deg(
            np.array([[0.5 * Wf, 0.5 * Hf]], dtype=np.float64)
        )
        cropped = crop_exposure_around_sky(
            loaded, ra_deg=float(ra_c[0]), dec_deg=float(dec_c[0]), half_arcsec=half_a
        )
        assert cropped is not None, f"Crop unexpectedly None for {fn}"
        exp_c = (
            cropped.exposure if isinstance(cropped, SpherexExposureBundle) else cropped
        )
        assert np.all(np.isfinite(exp_c.y)) and np.all(exp_c.var0 > 0.0)
        # Exact coordinate invariance between cropped WCS and full-frame WCS!
        x0, y0 = (
            exp_c.wcs.x_offset - exp_full.wcs.x_offset,
            exp_c.wcs.y_offset - exp_full.wcs.y_offset,
        )
        test_pts = np.array([[5.25, 7.75], [10.5, 9.25]], dtype=np.float64)
        sky_c = exp_c.wcs.pixel_to_sky(test_pts)
        sky_f = exp_full.wcs.pixel_to_sky(test_pts + np.array([[x0, y0]]))
        assert float(np.max(np.abs(sky_c - sky_f))) < 1e-9, f"Crop WCS drift on {fn}"
        if "mirimage" in fn:
            real_miri_crop = exp_c

    # Run Stage-1 solver live on a real SMACS JWST MIRI F1000W 96x96 crop around the bright cluster core!
    assert real_miri_crop is not None
    miri_full = load_space_exposure(
        str(S2_SAMPLES_DIR / "jw02736002001_02103_00008_mirimage_cal.fits")
    )
    assert isinstance(miri_full, ExposureSpec)
    miri_core = crop_exposure_around_sky(
        miri_full, ra_deg=SMACS_RA0_DEG, dec_deg=SMACS_DEC0_DEG, half_arcsec=6.0
    )
    assert isinstance(miri_core, ExposureSpec)
    cfg = Stage1Config(
        k_sigma=6.0,
        max_rounds=3,
        max_births_per_round=16,
        trial_orders_pix=(2.0, 0.0),
        device="cpu",
        slide_steps=4,
        weight_iters=100,
    )
    res = run_stage1_solver([miri_core], cfg=cfg)
    assert res.atoms.n_atoms >= 1, (
        "Expected Stage-1 to detect real SMACS MIRI F1000W sources!"
    )
    assert np.all(np.isfinite(res.models[0]))


# ======================================================================================
# 2. Spatially-Varying SPHEREx LVF Joint Deblending using Real QR2 & QR3 WCS-WAVE + ePSFs!
# ======================================================================================
@pytest.mark.skipif(not HAS_S2_SAMPLES, reason="Local S2 sample FITS not present")
def test_spherex_lvf_spatially_varying_deblending_on_real_qr2_qr3_geometry() -> None:
    """Test spatially-varying SPHEREx LVF operator using REAL QR2/QR3 WCS-WAVE wavelength
    gradients & official bundled ePSFs paired with multi-band JWST/MIRI broadband exposures."""
    rng = np.random.default_rng(20261128)
    qr2_real = load_space_exposure(
        str(
            S2_SAMPLES_DIR
            / "level2_2026W26_2B_0020_4D3_spx_l2b-v25-2026-182_cutout10arcmin.fits"
        )
    )
    qr3_real = load_space_exposure(
        str(
            S2_SAMPLES_DIR
            / "level2_2026W30_1B_0635_1D5_spx_l2b-v27-2026-222_cutout10arcmin.fits"
        )
    )
    assert isinstance(qr2_real, SpherexExposureBundle) and isinstance(
        qr3_real, SpherexExposureBundle
    )

    # Crop to 36x36 (~3.7' x 3.7') centered on SMACS — fast on CPU while preserving real WCS-WAVE gradient!
    qr2_crop = crop_exposure_around_sky(
        qr2_real, ra_deg=SMACS_RA0_DEG, dec_deg=SMACS_DEC0_DEG, half_arcsec=110.0
    )
    qr3_crop = crop_exposure_around_sky(
        qr3_real, ra_deg=SMACS_RA0_DEG, dec_deg=SMACS_DEC0_DEG, half_arcsec=110.0
    )
    assert isinstance(qr2_crop, SpherexExposureBundle) and isinstance(
        qr3_crop, SpherexExposureBundle
    )

    # Verify real spatial wavelength variation across our 3-atom sky layout:
    # - Atom 0: Galaxy A at (-1.4", -0.8"), z = 0.85, tau = 0.0 (blended with Atom 1 inside ONE 6.15" SPHEREx px!)
    # - Atom 1: Galaxy B at (+1.2", +0.8"), z = 1.90, tau = 0.8 (3.05" from A = 0.50 SPHEREx px!)
    # - Atom 2: Star C   at (+60.0", -55.0"), z = 0.00, tau = 0.0 (far corner -> different LVF wavelength!)
    true_pos = np.array([[-1.4, -0.8], [1.2, 0.8], [60.0, -55.0]], dtype=np.float64)
    atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros((3, 2), dtype=np.float64),
        cov_sky=np.zeros((3, 2, 2), dtype=np.float64),
        is_point=np.ones(3, dtype=bool),
        weights=np.ones((3, 1), dtype=np.float64),
        birth_order=np.zeros(3, dtype=np.int64),
    )
    ln_lam, d_ln_lam = make_shared_ln_lambda_grid(
        lam_min_um=0.72, lam_max_um=11.5, n_grid=1024
    )
    # Fixed dataset-wide §2.10 rest-wavelength normalization grid spanning observed domain D
    ref_rest = torch.linspace(
        math.log(0.72) - math.log(3.4), math.log(11.5), 64, dtype=torch.float64
    )
    _, lam_a_qr2, _ = build_spherex_atom_lvf_trans(qr2_crop, true_pos, ln_lam, d_ln_lam)
    # Real SPHEREx DET3 WCS-WAVE dispersion is ~4.03e-4 um/px -> ~0.004 um over ~10 px separation!
    assert abs(float(lam_a_qr2[2] - lam_a_qr2[0])) > 0.003

    model = _make_two_latent_model()
    true_z = np.array([0.85, 1.90, 0.00], dtype=np.float64)
    true_tau = np.array([0.0, 0.8, 0.0], dtype=np.float64)
    true_w = np.array([[90.0, 15.0], [85.0, 12.0], [5.0, 120.0]], dtype=np.float64)

    # Synthesize 5 broadband JWST/MIRI exposures (F090W, F150W, F277W, F444W, F1000W) + 1 held-out F200W
    obs_filters = ["F090W", "F150W", "F277W", "F444W", "F1000W"]
    held_filter = "F200W"
    bb_basis = make_gaussian_optical_psf(sigma_pix=0.85, oversample=4, half_native=5)
    broadband_exps: list[tuple[ExposureSpec, str]] = []
    for fi, fname in enumerate(obs_filters):
        # 48x48 wide-enough frame around the blend (Atoms 0,1) + separate small frame on Atom 2
        for tag, shift_sky in (("blend", (0.0, 0.0)), ("corner", (-60.0, 55.0))):
            wcs = LinearTangentWCS(
                H=36, W=36, pix_scale_arcsec=0.35, extra_shift_sky=shift_sky
            )
            sig_n = 0.25
            exp = ExposureSpec(
                name=f"jwst_{fname}_{tag}",
                y=np.zeros((36, 36), dtype=np.float64),
                mask=np.ones((36, 36), dtype=bool),
                var0=np.full((36, 36), sig_n * sig_n, dtype=np.float64),
                basis=bb_basis,
                wcs=wcs,
                band_idx=fi,
                surface_brightness=False,
            )
            mu_clean, _ = predict_exposure_from_spectral_fit(
                model,
                atoms,
                true_z,
                true_tau,
                true_w,
                exp,
                filter_name=fname,
                ln_lam=ln_lam,
                d_ln_lam=d_ln_lam,
                ref_rest_ln_grid=ref_rest,
                profile_background=False,
            )
            exp.y = mu_clean + 1.5 + rng.normal(0.0, sig_n, size=exp.y.shape)
            broadband_exps.append((exp, fname))

    # Synthesize 24 SPHEREx LVF exposures stepping across 0.85-4.5 um using REAL QR2 & QR3 bundled ePSFs
    # and real WCS-WAVE spatial gradients (shifted across LVF steps to mimic real multi-pass SEP scans)!
    spx_train: list[SpherexExposureBundle] = []
    spx_held: list[SpherexExposureBundle] = []
    lam_shifts = np.linspace(-0.90, 2.10, 26)
    for si, dlam in enumerate(lam_shifts):
        base_b = qr2_crop if (si % 2 == 0) else qr3_crop
        # Preserve exact real spatial gradient d(lam)/dx, d(lam)/dy while stepping central passband
        lam_shifted = np.clip(
            base_b.lam_map_um
            - float(np.median(base_b.lam_map_um))
            + (1.75 + float(dlam)),
            0.78,
            4.85,
        )
        bw_shifted = lam_shifted / 41.0
        wcs_s = copy.copy(base_b.exposure.wcs)
        wcs_s.extra_shift_sky = (
            float(rng.uniform(-2.0, 2.0)),
            float(rng.uniform(-2.0, 2.0)),
        )
        sig_s = 0.08
        H_s, W_s = base_b.exposure.y.shape
        exp_s = ExposureSpec(
            name=f"spx_lvf_{si:02d}",
            y=np.zeros((H_s, W_s), dtype=np.float64),
            mask=np.ones((H_s, W_s), dtype=bool),
            var0=np.full((H_s, W_s), sig_s * sig_s, dtype=np.float64),
            basis=base_b.exposure.basis,
            wcs=wcs_s,
            band_idx=0,
            surface_brightness=False,
        )
        b_syn = SpherexExposureBundle(
            exposure=exp_s,
            detector=base_b.detector,
            lam_map_um=lam_shifted,
            bw_map_um=bw_shifted,
            zodi_map_mjysr=np.zeros_like(lam_shifted),
            psf_format=base_b.psf_format,
            fatal_bitmask=base_b.fatal_bitmask,
        )
        mu_s, _ = predict_exposure_from_spectral_fit(
            model,
            atoms,
            true_z,
            true_tau,
            true_w,
            b_syn,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest_ln_grid=ref_rest,
            profile_background=False,
        )
        exp_s.y = mu_s + 0.5 + rng.normal(0.0, sig_s, size=(H_s, W_s))
        if si in (7, 18):
            spx_held.append(b_syn)
        else:
            spx_train.append(b_syn)

    # Joint spatially-varying SPHEREx LVF + JWST/MIRI broadband fit!
    fit = fit_joint_broadband_and_spherex_lvf(
        model,
        atoms,
        broadband_exps,
        spx_train,
        ln_lam=ln_lam,
        d_ln_lam=d_ln_lam,
        ref_rest_ln_grid=ref_rest,
        z_grid=np.linspace(-0.02, 2.4, 85),
        tau_grid=np.array([0.0, 0.4, 0.8, 1.4]),
        n_sweeps=3,
        n_polish=15,
    )

    z_hat = fit["z_hat"]
    tau_hat = fit["tau_hat"]
    w_hat = fit["w_hat"]
    # 1. Both sub-SPHEREx-pixel blended galaxies + corner star recover exact redshifts!
    for n in range(3):
        dz_rel = abs(float(z_hat[n] - true_z[n])) / (1.0 + float(true_z[n]))
        assert dz_rel < 0.025, (
            f"Atom {n} redshift miss: z_hat={z_hat[n]:.4f} vs true={true_z[n]:.4f}"
        )
    # Dusty Galaxy B cleanly separated from dust-free Galaxy A!
    assert float(tau_hat[1]) > float(tau_hat[0]) + 0.35

    # 2. Held-out SPHEREx LVF exposures achieve chi2/N ~ 1.0!
    for b_h in spx_held:
        pred_h, _ = predict_exposure_from_spectral_fit(
            model,
            atoms,
            z_hat,
            tau_hat,
            w_hat,
            b_h,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest_ln_grid=fit["ref_rest_ln_grid"],
            profile_background=True,
        )
        chi2 = float(np.mean(((b_h.exposure.y - pred_h) ** 2) / b_h.exposure.var0))
        assert 0.80 <= chi2 <= 1.25, (
            f"Held-out SPHEREx chi2/N out of calibration: {chi2:.3f}"
        )

    # 3. Unseen intermediate JWST filter (F200W) predicted accurately (< 10% flux error on blend)!
    bp_held = build_broadband_bandpass_set(
        [held_filter], ln_lam=ln_lam, d_ln_lam=d_ln_lam
    )
    grid_bp = BandpassSet(
        ln_lam=ln_lam,
        d_ln_lam=d_ln_lam,
        trans=bp_held.trans,
        names=[held_filter],
    )
    with torch.no_grad():
        S_tr = model.channel_response(
            grid_bp,
            torch.as_tensor(true_z),
            tau_atom=torch.as_tensor(true_tau),
            ref_rest_ln_grid=ref_rest,
        ).numpy()[:, :, 0]
        S_ht = model.channel_response(
            grid_bp,
            torch.as_tensor(z_hat),
            tau_atom=torch.as_tensor(tau_hat),
            ref_rest_ln_grid=fit["ref_rest_ln_grid"],
        ).numpy()[:, :, 0]
    f_true_200 = np.sum(true_w * S_tr, axis=1)
    f_hat_200 = np.sum(w_hat * S_ht, axis=1)
    rel_err = np.abs(f_hat_200 - f_true_200) / np.maximum(f_true_200, 1e-6)
    assert float(np.max(rel_err)) < 0.10, (
        f"Unseen F200W prediction error too large: {rel_err}"
    )


# ======================================================================================
# 3. Depth-Preservation Runner Wrapper Sanity Check
# ======================================================================================
def test_evaluate_depth_preservation_runner_verdict() -> None:
    rng = np.random.default_rng(99)
    true_pos = np.array(
        [[-0.8, -0.5], [0.7, 0.6], [-0.9, 0.8], [0.8, -0.8]], dtype=np.float64
    )
    true_w = np.array(
        [[28.0, 180.0], [22.0, 150.0], [4.5, 0.5], [4.0, 0.0]], dtype=np.float64
    )
    true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros((4, 2)),
        cov_sky=np.zeros((4, 2, 2)),
        is_point=np.ones(4, dtype=bool),
        weights=true_w,
        birth_order=np.zeros(4, dtype=np.int64),
    )
    b_d = make_gaussian_optical_psf(0.85, oversample=4, half_native=5)
    b_s = make_gaussian_optical_psf(1.10, oversample=4, half_native=4)

    def _mk(bidx: int, n: int, tag: str) -> tuple[list[ExposureSpec], list[np.ndarray]]:
        H = 36 if bidx == 0 else 16
        sc = 0.10 if bidx == 0 else 0.30
        sn = 0.08 if bidx == 0 else 1.8
        bas = b_d if bidx == 0 else b_s
        exps, refs = [], []
        for i in range(n):
            wcs = LinearTangentWCS(
                H=H, W=H, pix_scale_arcsec=sc, shift_pix=(0.2 * i - 0.3, -0.15 * i)
            )
            e = ExposureSpec(
                name=f"{tag}_b{bidx}_{i}",
                y=np.zeros((H, H)),
                mask=np.ones((H, H), dtype=bool),
                var0=np.full((H, H), sn * sn),
                basis=bas,
                wcs=wcs,
                band_idx=bidx,
                unit_key=f"u{i}",
                kernel_group=f"k{bidx}",
            )
            from candidate_b_freeform import FreeFormFFTF6

            e.f6_op = FreeFormFFTF6(bas, H, H, device="cpu")
            mu = _render_exposure(true_atoms, e, 1.0 if bidx == 0 else 8.0, 0.0)
            e.y = mu + rng.normal(0.0, sn, size=(H, H))
            exps.append(e)
            refs.append(mu)
        return exps, refs

    d_tr, _ = _mk(0, 3, "tr")
    d_tu, d_ref = _mk(0, 3, "tu")
    s_tr, _ = _mk(1, 3, "tr")
    s_tu, s_ref = _mk(1, 3, "tu")

    cfg = Stage1Config(
        k_sigma=5.0,
        max_rounds=6,
        max_births_per_round=8,
        trial_orders_pix=(0.0,),
        allow_size_open=False,
        slide_steps=10,
        weight_iters=120,
    )
    out = evaluate_depth_preservation(
        d_tr,
        d_tu,
        s_tr,
        s_tu,
        cfg=cfg,
        deep_ref_models=d_ref,
        shallow_ref_models=s_ref,
        n_boot=100,
    )
    assert out["verdict"] == "PASS"
    assert out["n_atoms_joint"] >= 4


def test_smacs_four_latent_model_and_spherex_box_helpers() -> None:
    """Verify the 4-latent SMACS spectral model, sky-box masking, and top-flux atom selection."""
    from run_stage_s2_spherex_real import (
        make_smacs_four_latent_spectral_model,
        mask_exposure_to_sky_box,
        select_top_flux_atoms,
    )

    m = make_smacs_four_latent_spectral_model()
    assert m.K == 4
    ln_lam, d_ln = make_shared_ln_lambda_grid(lam_min_um=0.72, lam_max_um=11.5)
    bp = BandpassSet(
        ln_lam=ln_lam,
        d_ln_lam=d_ln,
        trans=torch.ones((1, ln_lam.numel()), dtype=torch.float64),
        names=["_g"],
    )
    z = torch.tensor([0.0, 0.39, 1.4], dtype=torch.float64)
    s_nk, _ = m.normalized_observed_spectra(bp, z)
    integrals = (s_nk * d_ln[None, None, :]).sum(dim=-1)
    assert float(torch.max(torch.abs(integrals - 1.0)).item()) < 1e-12

    wcs = LinearTangentWCS(H=16, W=16, pix_scale_arcsec=6.15)
    exp = ExposureSpec(
        name="spx_box",
        y=np.zeros((16, 16)),
        mask=np.ones((16, 16), dtype=bool),
        var0=np.ones((16, 16)),
        basis=make_gaussian_optical_psf(0.6, oversample=4, half_native=4),
        wcs=wcs,
    )
    mask_exposure_to_sky_box(exp, half_arcsec=18.0)
    n_in = int(np.sum(exp.mask))
    assert 16 <= n_in <= 49

    atoms = SkyAtoms(
        pos_sky=np.zeros((5, 2)),
        vel_sky=np.zeros((5, 2)),
        cov_sky=np.zeros((5, 2, 2)),
        is_point=np.ones(5, dtype=bool),
        weights=np.array([[1.0], [50.0], [3.0], [20.0], [10.0]]),
        birth_order=np.zeros(5, dtype=np.int64),
    )
    top2 = select_top_flux_atoms(atoms, 2)
    assert top2.n_atoms == 2
    assert np.allclose(top2.weights[:, 0], [50.0, 20.0])
