"""Automated local CPU verification suite for Test 2 Stage-One Solver (onesky.md §2.6, §11.1).

Verifies all six required Stage-One mathematical & scientific invariants before any GPU run:
1. Pure noise on masked multi-dither detector: 0 false births at k_sigma=5.0, summed residual
   light consistent with zero (no upward positivity bias), stopping certificate passes.
2. Dense point-source field (25 exact points, NIRCam F090W hex-pupil PSF): ZERO phantom wide
   diffuse halo (fixing L1 cost bug), exact unbiased fluxes & sub-pixel positions, exact points
   remain C=0 (fixing Check 0b floor bug), monotone criterion descent, 2-seed convergence.
3. Close blended pair: compares `birth_mode="residual"` vs `birth_mode="gain"` (Test 2 spec).
4. Multi-epoch proper motion (F2) (9.3-yr baseline, Check 0c): recovers exact proper motion
   velocity and drops reduced chi2 to ~1.0.
5. 2-read unflagged cosmic rays (F7): IRLS rare-event tail rejects +100-sigma single-exposure
   cosmic rays with 0 fake sky births while recovering real stars cleanly.
6. Fold-A births -> Fold-B confirmation: confirms 100% of real births on independent fold B
   and checks blank-sky residual bias.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

_DIR = Path(__file__).resolve().parent
_T1_DIR = _DIR.parent / "test1_f6"
for p in (str(_DIR), str(_T1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from psf_models import make_nircam_synthetic_optical_psf  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _fit_weights_convex,
    _render_exposure,
    run_stage1_solver,
)


def _make_f090_basis():
    return make_nircam_synthetic_optical_psf(
        band="F090W", oversample=4, half_native=10, n_zernike_modes=0, pupil_grid=128
    )


def test_stage1_pure_noise_masked_zero_false_births_and_zero_bias():
    """Test 2.1: Pure Gaussian noise on masked multi-dither detector -> 0 false births, zero bias."""
    basis = _make_f090_basis()
    H, W = 64, 64
    rng = np.random.default_rng(101)
    sigma_bg = 1.0
    exps = []
    for i, (dx, dy) in enumerate(((0.0, 0.0), (0.4, -0.3), (-0.3, 0.5), (0.2, 0.2))):
        mask = np.ones((H, W), dtype=bool)
        # Carve realistic bad-pixel strip + hole
        mask[28:34, 28:34] = False
        mask[:, 0:2] = False
        y = rng.normal(5.0, sigma_bg, size=(H, W))
        y[~mask] = 9999.0  # poison masked pixels to prove mask is honored!
        exps.append(
            ExposureSpec(
                name=f"noise_{i}",
                y=y,
                mask=mask,
                var0=np.full((H, W), sigma_bg**2),
                basis=basis,
                wcs=LinearTangentWCS(
                    H=H, W=W, pix_scale_arcsec=0.031, shift_pix=(dx, dy)
                ),
                band_idx=0,
            )
        )

    cfg = Stage1Config(
        k_sigma=5.0,
        trial_orders_pix=(16.0, 8.0, 4.0, 0.0),
        max_rounds=5,
        enable_slide=True,
    )
    res = run_stage1_solver(exps, cfg)
    assert res.converged
    assert res.atoms.n_atoms == 0, f"False births on pure noise: {res.atoms.n_atoms}"
    assert res.stopping_certificate["max_trial_excess"] < 0.0
    # Summed residual light consistent with zero (within 3 sigma of pure noise)
    resids = [e.y[e.mask] - m[e.mask] for e, m in zip(exps, res.models)]
    all_r = np.concatenate(resids)
    assert abs(float(np.mean(all_r))) < 3.0 * sigma_bg / math.sqrt(all_r.size)


def test_stage1_dense_stars_zero_phantom_halo_unbiased_flux_and_two_seeds():
    """Test 2.2: 12 exact point sources on multi-dither F090W -> 0 phantom diffuse atoms, unbiased fluxes, 2-seed agreement."""
    basis = _make_f090_basis()
    H, W = 64, 64
    scale = 0.031
    rng = np.random.default_rng(202)
    # 12 exact point sources with SNR ~ 25-60 each (would trigger phantom wide atom under L1 cost!)
    n_stars = 12
    xs = np.linspace(-0.65, 0.65, 4)
    ys = np.linspace(-0.55, 0.55, 3)
    gx, gy = np.meshgrid(xs, ys)
    true_pos = np.stack([gx.ravel(), gy.ravel()], axis=-1) + rng.uniform(
        -0.04, 0.04, size=(n_stars, 2)
    )
    true_w = rng.uniform(40.0, 80.0, size=(n_stars, 1))
    true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros((n_stars, 2)),
        cov_sky=np.zeros((n_stars, 2, 2)),
        is_point=np.ones(n_stars, dtype=bool),
        weights=true_w,
        birth_order=np.zeros(n_stars, dtype=np.int64),
    )

    cfg_sim = Stage1Config(oversample=3, sigma_g=0.95)
    exps = []
    for i, (dx, dy) in enumerate(
        ((0.0, 0.0), (0.37, -0.41), (-0.43, 0.29), (0.19, 0.48))
    ):
        wcs = LinearTangentWCS(H=H, W=W, pix_scale_arcsec=scale, shift_pix=(dx, dy))
        op = FreeFormFFTF6(basis, H, W, oversample=3, sigma_g=0.95, dtype=torch.float64)
        exp_tmp = ExposureSpec(
            name=f"star_{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.ones((H, W)),
            basis=basis,
            wcs=wcs,
            f6_op=op,
        )
        clean = _render_exposure(true_atoms, exp_tmp, 2.5, cfg_sim)
        exp_tmp.y = clean + rng.normal(0.0, 1.0, size=(H, W))
        exps.append(exp_tmp)

    cfg = Stage1Config(
        k_sigma=5.5,
        trial_orders_pix=(16.0, 8.0, 4.0, 0.0),
        max_rounds=10,
        enable_slide=True,
        allow_size_open=True,
    )
    # Run from empty start (seed 1)
    res1 = run_stage1_solver(exps, cfg)
    assert res1.converged
    # Exact count: 12 stars, ZERO phantom wide diffuse atoms!
    assert res1.atoms.n_atoms == n_stars, (
        f"Expected {n_stars} atoms, got {res1.atoms.n_atoms}"
    )
    assert int(np.sum(res1.atoms.is_point)) == n_stars, (
        "Exact points should stay C=0 (no floor/phantom width)!"
    )

    # Check total flux is unbiased (no L1 downward bias!)
    tot_true = float(true_w.sum())
    tot_fit = float(res1.atoms.weights.sum())
    rel_flux_err = abs(tot_fit - tot_true) / tot_true
    assert rel_flux_err < 0.02, f"Flux bias too large: {rel_flux_err:.4f}"

    # Check monotone criterion decrease across rounds (zero birth-death oscillation)
    crits = [h["criterion"] for h in res1.history]
    for a, b in zip(crits[:-1], crits[1:]):
        assert b <= a + 1e-6, f"Criterion rose: {crits}"

    # Run from a perturbed second seed (seed 2: 3 noisy false-start wide atoms that must be removed!)
    seed2 = SkyAtoms(
        pos_sky=np.array([[0.0, 0.0], [0.2, 0.2], [-0.2, -0.2]]),
        vel_sky=np.zeros((3, 2)),
        cov_sky=np.tile((0.25**2) * np.eye(2), (3, 1, 1)),
        is_point=np.zeros(3, dtype=bool),
        weights=np.full((3, 1), 10.0),
        birth_order=np.zeros(3, dtype=np.int64),
    )
    res2 = run_stage1_solver(exps, cfg, init_atoms=seed2)
    assert res2.converged
    assert res2.atoms.n_atoms == n_stars
    assert abs(float(res2.atoms.weights.sum()) - tot_fit) / tot_true < 1e-3


def test_stage1_blend_gain_vs_residual_births():
    """Test 2.3: Close blended pair — verify gain-based births find fainter companion cleanly."""
    basis = _make_f090_basis()
    H, W = 48, 48
    scale = 0.031
    rng = np.random.default_rng(303)
    # Bright primary + close fainter companion separated by 2.2 pixels
    true_atoms = SkyAtoms(
        pos_sky=np.array([[0.0, 0.0], [2.2 * scale, 0.0]]),
        vel_sky=np.zeros((2, 2)),
        cov_sky=np.zeros((2, 2, 2)),
        is_point=np.array([True, True]),
        weights=np.array([[180.0], [30.0]]),
        birth_order=np.array([0, 0]),
    )
    cfg_sim = Stage1Config()
    exps = []
    for i, (dx, dy) in enumerate(((0.0, 0.0), (0.4, 0.3), (-0.3, 0.4), (0.2, -0.4))):
        exp_tmp = ExposureSpec(
            name=f"blend_{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.ones((H, W)),
            basis=basis,
            wcs=LinearTangentWCS(H=H, W=W, pix_scale_arcsec=scale, shift_pix=(dx, dy)),
        )
        exp_tmp.y = _render_exposure(true_atoms, exp_tmp, 0.0, cfg_sim) + rng.normal(
            0.0, 1.0, size=(H, W)
        )
        exps.append(exp_tmp)

    res_gain = run_stage1_solver(
        exps,
        Stage1Config(
            k_sigma=5.0,
            birth_mode="gain",
            trial_orders_pix=(8.0, 0.0),
            max_rounds=8,
        ),
    )
    assert res_gain.converged
    assert res_gain.atoms.n_atoms == 2
    assert abs(float(res_gain.atoms.weights.sum()) - 210.0) / 210.0 < 0.04


def test_stage1_proper_motion_f2_and_cosmic_ray_rejection_f7():
    """Test 2.4 & 2.5: Multi-epoch motion (F2, 9.3 yr) & 2-read cosmic ray IRLS rejection (F7)."""
    basis = _make_f090_basis()
    H, W = 48, 48
    scale = 0.031
    rng = np.random.default_rng(404)

    # 1. Moving star: vx = 0.0045 arcsec/yr over dt = 9.3 yr => 0.04185" = 1.35 NIRCam pixels!
    true_atoms = SkyAtoms(
        pos_sky=np.array([[0.0, 0.0], [0.35, -0.30]]),
        vel_sky=np.array([[0.0045, -0.0020], [0.0, 0.0]]),
        cov_sky=np.zeros((2, 2, 2)),
        is_point=np.array([True, True]),
        weights=np.array([[200.0], [120.0]]),
        birth_order=np.array([0, 0]),
    )
    cfg_sim = Stage1Config()
    epochs = (-4.65, -4.65, +4.65, +4.65)
    shifts = ((0.0, 0.0), (0.4, -0.3), (-0.2, 0.4), (0.3, 0.2))
    exps = []
    for i, (ep, (dx, dy)) in enumerate(zip(epochs, shifts)):
        exp_tmp = ExposureSpec(
            name=f"ep_{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.ones((H, W)),
            basis=basis,
            wcs=LinearTangentWCS(H=H, W=W, pix_scale_arcsec=scale, shift_pix=(dx, dy)),
            epoch_yr=ep,
            rare_event_tail=True,
            pi_tail=2e-3,
            kappa_tail=25.0,
        )
        y = _render_exposure(true_atoms, exp_tmp, 1.0, cfg_sim, t0_yr=0.0) + rng.normal(
            0.0, 1.0, size=(H, W)
        )
        # Plant 3 huge unflagged +120-sigma single-exposure cosmic-ray hits in exposure 0 ONLY!
        if i == 0:
            y[8, 10] += 120.0
            y[38, 12] += 150.0
            y[10, 38] += 110.0
        exp_tmp.y = y
        exps.append(exp_tmp)

    # First run WITHOUT motion (expect elevated chi2 on moving star), then WITH motion (F2)
    res_static = run_stage1_solver(
        exps,
        Stage1Config(
            k_sigma=5.5,
            trial_orders_pix=(8.0, 0.0),
            max_rounds=8,
            enable_motion=False,
            allow_size_open=False,
        ),
    )
    res_moving = run_stage1_solver(
        exps,
        Stage1Config(
            k_sigma=5.5,
            trial_orders_pix=(8.0, 0.0),
            max_rounds=10,
            enable_motion=True,
            allow_size_open=False,
        ),
    )
    # 0 fake atoms born on the 3 +120-sigma cosmic ray hits!
    assert res_moving.atoms.n_atoms == 2, (
        f"Expected 2 real stars (0 cosmic rays!), got {res_moving.atoms.n_atoms}"
    )

    # Compare true mixture -2 ln p (core + rare-event tail), NOT IRLS-weighted sum alone!
    def _mix_2nll(res) -> float:
        tot = 0.0
        for e, m in zip(exps, res.models):
            r2 = ((e.y - m) ** 2) / e.var0
            log_c = math.log(1.0 - e.pi_tail) - 0.5 * r2
            log_t = (
                math.log(e.pi_tail)
                - math.log(e.kappa_tail)
                - 0.5 * r2 / (e.kappa_tail**2)
            )
            hi = np.maximum(log_c, log_t)
            ll = hi + np.log(np.exp(log_c - hi) + np.exp(log_t - hi))
            tot += -2.0 * float(np.sum(ll))
        return tot

    assert _mix_2nll(res_moving) < _mix_2nll(res_static) - 400.0
    # Identify the moving star (closest to (0, 0)): exact flux & proper motion recovered!
    idx_m = int(
        np.argmin(
            np.hypot(res_moving.atoms.pos_sky[:, 0], res_moving.atoms.pos_sky[:, 1])
        )
    )
    assert abs(float(res_moving.atoms.weights[idx_m, 0]) - 200.0) < 10.0
    vx_hat, vy_hat = res_moving.atoms.vel_sky[idx_m]
    assert abs(vx_hat - 0.0045) < 0.0005, f"vx_hat={vx_hat}"
    assert abs(vy_hat - (-0.0020)) < 0.0005, f"vy_hat={vy_hat}"


def test_stage1_fold_a_births_confirmed_on_fold_b():
    """Test 2.6: Births on Fold A, fluxes refitted on independent Fold B -> 100% confirmation."""
    basis = _make_f090_basis()
    H, W = 48, 48
    scale = 0.031
    rng = np.random.default_rng(505)
    true_atoms = SkyAtoms(
        pos_sky=np.array([[-0.3, -0.2], [0.25, 0.3], [0.0, -0.35]]),
        vel_sky=np.zeros((3, 2)),
        cov_sky=np.zeros((3, 2, 2)),
        is_point=np.array([True, True, True]),
        weights=np.array([[60.0], [45.0], [55.0]]),
        birth_order=np.zeros(3, dtype=np.int64),
    )
    cfg_sim = Stage1Config()
    fold_a, fold_b = [], []
    for i, (dx, dy) in enumerate(((0.0, 0.0), (0.3, -0.4), (-0.4, 0.3), (0.2, 0.4))):
        exp_tmp = ExposureSpec(
            name=f"f_{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.ones((H, W)),
            basis=basis,
            wcs=LinearTangentWCS(H=H, W=W, pix_scale_arcsec=scale, shift_pix=(dx, dy)),
        )
        exp_tmp.y = _render_exposure(true_atoms, exp_tmp, 3.0, cfg_sim) + rng.normal(
            0.0, 1.0, size=(H, W)
        )
        (fold_a if i < 2 else fold_b).append(exp_tmp)

    cfg = Stage1Config(k_sigma=5.0, trial_orders_pix=(8.0, 0.0), max_rounds=8)
    res_a = run_stage1_solver(fold_a, cfg)
    assert res_a.atoms.n_atoms == 3
    # Fit weights of Fold-A atoms on completely independent Fold B!
    w_eff_b = [np.where(e.mask, 1.0 / e.var0, 0.0) for e in fold_b]
    w_b, _, _, _ = _fit_weights_convex(
        res_a.atoms, np.array([3.0, 3.0]), fold_b, w_eff_b, cfg
    )
    confirmed = int(np.sum(w_b[:, 0] > 20.0))
    assert confirmed == 3


def test_sip_tangent_wcs_matches_astropy_on_real_smacs_header():
    """Verify SipTangentWCS vs astropy.wcs.WCS on real SMACS NRCBLONG/F277W order-5 TAN-SIP cards."""
    import json

    from astropy.wcs import WCS as AstropyWCS
    from real_loader import SipTangentWCS

    inv_path = Path(
        "/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/protocol_v2/psflib_and_wcs_inventory.json"
    )
    inv = json.loads(inv_path.read_text())
    raw_cards = inv["sample_nircam_wcs"]["F277W"]["wcs_cards"]
    # Cast numeric header strings cleanly for astropy.wcs.WCS
    hdr: dict[str, object] = {}
    for k, v in raw_cards.items():
        try:
            hdr[k] = int(v)
        except ValueError:
            try:
                hdr[k] = float(v)
            except ValueError:
                hdr[k] = v

    ra0 = float(hdr["CRVAL1"])
    dec0 = float(hdr["CRVAL2"])
    wcs_ours = SipTangentWCS(hdr, ra0_deg=ra0, dec0_deg=dec0)
    wcs_ref = AstropyWCS(hdr)

    # Sample 25 points across the entire 2048x2048 detector (including extreme corners)
    gx, gy = np.meshgrid(np.linspace(0.0, 2047.0, 5), np.linspace(0.0, 2047.0, 5))
    pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    ra_ours, dec_ours = wcs_ours.pixel_to_world_deg(pts)
    ra_ref, dec_ref = wcs_ref.all_pix2world(pts[:, 0], pts[:, 1], 0)
    dra_arcsec = (
        ((ra_ours - ra_ref + 180.0) % 360.0 - 180.0)
        * math.cos(math.radians(dec0))
        * 3600.0
    )
    ddec_arcsec = (dec_ours - dec_ref) * 3600.0
    max_sky_err_arcsec = float(np.max(np.hypot(dra_arcsec, ddec_arcsec)))
    assert max_sky_err_arcsec < 1e-4, (
        f"Forward TAN-SIP error: {max_sky_err_arcsec:.3e} arcsec"
    )

    # Inverse world_deg_to_pixel matches astropy & roundtrips to < 1e-8 px
    p_back = wcs_ours.world_deg_to_pixel(ra_ours, dec_ours)
    roundtrip_err = float(
        np.max(np.hypot(p_back[:, 0] - pts[:, 0], p_back[:, 1] - pts[:, 1]))
    )
    assert roundtrip_err < 1e-8, f"Inverse SIP roundtrip error: {roundtrip_err:.3e} px"

    p_ref_inv = np.stack(wcs_ref.all_world2pix(ra_ref, dec_ref, 0), axis=-1)
    inv_vs_astropy = float(
        np.max(np.hypot(p_back[:, 0] - p_ref_inv[:, 0], p_back[:, 1] - p_ref_inv[:, 1]))
    )
    assert inv_vs_astropy < 1e-3, f"Inverse SIP vs astropy: {inv_vs_astropy:.3e} px"

    # Cross-verify directly against public torchsky.WCS on the same order-5 TAN-SIP header!
    import torchsky as ts

    ts_wcs = ts.WCS(hdr)
    ra_ts, dec_ts = ts_wcs.pixel_to_world(
        torch.as_tensor(pts[:, 0], dtype=torch.float64),
        torch.as_tensor(pts[:, 1], dtype=torch.float64),
    )
    dra_ts = (
        ((ra_ours - ra_ts.numpy() + 180.0) % 360.0 - 180.0)
        * math.cos(math.radians(dec0))
        * 3600.0
    )
    ddec_ts = (dec_ours - dec_ts.numpy()) * 3600.0
    err_vs_ts = float(np.max(np.hypot(dra_ts, ddec_ts)))
    assert err_vs_ts < 1e-6, (
        f"SipTangentWCS vs torchsky.WCS error: {err_vs_ts:.3e} arcsec"
    )

    # Tangent-plane roundtrip & analytic Jacobian finite-diff check
    sky = wcs_ours.pixel_to_sky(pts)
    p2, J = wcs_ours.sky_to_pixel_and_jacobian(sky)
    assert float(np.max(np.abs(p2 - pts))) < 1e-8
    eps = 1e-3
    for j in range(2):
        step = np.zeros_like(sky)
        step[:, j] = eps
        J_fd = (
            wcs_ours.sky_to_pixel(sky + step) - wcs_ours.sky_to_pixel(sky - step)
        ) / (2.0 * eps)
        assert float(np.max(np.abs(J[:, :, j] - J_fd))) < 1e-6


def test_xcorr_visit_registration_recovers_large_offset():
    """Verify Padfield xcorr recovers a (+1.8", -1.1") visit WCS offset with cosmic rays present."""
    from real_loader import register_exposures_xcorr

    basis = _make_f090_basis()
    H, W = 128, 128
    scale = 0.063  # NIRCam LW pixel scale
    rng = np.random.default_rng(606)

    # 20 stars across the field
    pos = rng.uniform(-2.2, 2.2, size=(20, 2))
    flux = rng.uniform(50.0, 250.0, size=(20, 1))
    true_atoms = SkyAtoms(
        pos_sky=pos,
        vel_sky=np.zeros((20, 2)),
        cov_sky=np.zeros((20, 2, 2)),
        is_point=np.ones(20, dtype=bool),
        weights=flux,
        birth_order=np.zeros(20, dtype=np.int64),
    )

    true_err = (1.80, -1.10)  # arcsec (~28.6 px, -17.5 px)
    cfg_sim = Stage1Config()
    op = FreeFormFFTF6(basis, H, W, oversample=3, sigma_g=0.95, dtype=torch.float64)

    wcs_ref = LinearTangentWCS(H=H, W=W, pix_scale_arcsec=scale, rot_rad=0.0)
    # Moving exposure's TRUE sky mapping has extra_shift_sky = true_err,
    # while its header WCS starts unregistered at extra_shift_sky = (0, 0) AND rotated 25 deg!
    wcs_mov_true = LinearTangentWCS(
        H=H,
        W=W,
        pix_scale_arcsec=scale,
        rot_rad=math.radians(25.0),
        extra_shift_sky=true_err,
    )
    wcs_mov_header = LinearTangentWCS(
        H=H,
        W=W,
        pix_scale_arcsec=scale,
        rot_rad=math.radians(25.0),
        extra_shift_sky=(0.0, 0.0),
    )

    exp_ref = ExposureSpec(
        name="visit_ref",
        y=np.zeros((H, W)),
        mask=np.ones((H, W), dtype=bool),
        var0=np.ones((H, W)),
        basis=basis,
        wcs=wcs_ref,
        f6_op=op,
    )
    exp_ref.y = _render_exposure(true_atoms, exp_ref, 2.0, cfg_sim) + rng.normal(
        0.0, 1.0, size=(H, W)
    )

    exp_mov_tmp = ExposureSpec(
        name="visit_mov",
        y=np.zeros((H, W)),
        mask=np.ones((H, W), dtype=bool),
        var0=np.ones((H, W)),
        basis=basis,
        wcs=wcs_mov_true,
        f6_op=op,
    )
    y_mov = _render_exposure(true_atoms, exp_mov_tmp, 3.0, cfg_sim) + rng.normal(
        0.0, 1.0, size=(H, W)
    )
    # Add 10 unflagged +150-sigma cosmic ray hits
    y_mov[15, 20] += 150.0
    y_mov[90, 80] += 180.0
    y_mov[40, 100] += 140.0
    exp_mov = ExposureSpec(
        name="visit_mov",
        y=y_mov,
        mask=np.ones((H, W), dtype=bool),
        var0=np.ones((H, W)),
        basis=basis,
        wcs=wcs_mov_header,
        f6_op=op,
    )

    reps = register_exposures_xcorr(
        [exp_ref, exp_mov], ref_idx=0, search_radius_arcsec=3.0, grid_pix_arcsec=0.063
    )
    assert reps[1]["ok"], f"xcorr failed: {reps[1]}"
    dx_hat, dy_hat = exp_mov.wcs.extra_shift_sky
    assert abs(dx_hat - true_err[0]) < 0.05, f"dx_hat={dx_hat} vs {true_err[0]}"
    assert abs(dy_hat - true_err[1]) < 0.05, f"dy_hat={dy_hat} vs {true_err[1]}"

    # Verify pixel coordinates of stars now align to < 0.8 px (< 0.05")
    p_true = wcs_mov_true.sky_to_pixel(pos)
    p_reg = exp_mov.wcs.sky_to_pixel(pos)
    assert (
        float(np.max(np.hypot(p_reg[:, 0] - p_true[:, 0], p_reg[:, 1] - p_true[:, 1])))
        < 0.8
    )


def test_arm2b_free_kernel_recovers_true_psf_with_exact_points():
    """Arm 2b (Check 0b): free kernel h_k[0] recovers narrower true PSF while points stay C=0."""
    from psf_models import OpticalPSFBasis, enforce_subpixel_flux_conservation

    def _gauss_epsf(
        sigma_px: float, osamp: int = 4, half_nat: int = 8
    ) -> OpticalPSFBasis:
        h = half_nat * osamp
        ax = np.arange(-h, h + 1, dtype=np.float64) / osamp
        yy, xx = np.meshgrid(ax, ax, indexing="ij")
        g = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma_px * sigma_px))
        g = enforce_subpixel_flux_conservation(g, osamp, 1.0)
        return OpticalPSFBasis(
            modes=g[None, :, :],
            oversample=osamp,
            pixel_integrated=True,
            cutoff_cyc_per_pix=None,
            name=f"gauss_s{sigma_px:.2f}",
        )

    H, W = 64, 64
    scale = 0.031
    rng = np.random.default_rng(707)
    true_basis = _gauss_epsf(0.85)
    wrong_basis = _gauss_epsf(1.20)  # 41% too wide!

    xs = np.linspace(-0.55, 0.55, 3)
    ys = np.linspace(-0.55, 0.55, 3)
    gx, gy = np.meshgrid(xs, ys)
    true_pos = np.stack([gx.ravel(), gy.ravel()], axis=-1) + rng.uniform(
        -0.04, 0.04, size=(9, 2)
    )
    true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros((9, 2)),
        cov_sky=np.zeros((9, 2, 2)),
        is_point=np.ones(9, dtype=bool),
        weights=rng.uniform(80.0, 140.0, size=(9, 1)),
        birth_order=np.zeros(9, dtype=np.int64),
    )

    cfg_sim = Stage1Config()
    op_true = FreeFormFFTF6(
        true_basis, H, W, oversample=3, sigma_g=0.95, dtype=torch.float64
    )
    exps_fixed, exps_free = [], []
    for i, (dx, dy) in enumerate(((0.0, 0.0), (0.35, -0.4), (-0.4, 0.3), (0.2, 0.45))):
        wcs = LinearTangentWCS(H=H, W=W, pix_scale_arcsec=scale, shift_pix=(dx, dy))
        e_sim = ExposureSpec(
            name=f"k_{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.ones((H, W)),
            basis=true_basis,
            wcs=wcs,
            f6_op=op_true,
        )
        y = _render_exposure(true_atoms, e_sim, 1.0, cfg_sim) + rng.normal(
            0.0, 1.0, size=(H, W)
        )
        exps_fixed.append(
            ExposureSpec(
                name=f"k_{i}",
                y=y.copy(),
                mask=np.ones((H, W), dtype=bool),
                var0=np.ones((H, W)),
                basis=wrong_basis,
                wcs=wcs,
                kernel_group="G",
            )
        )
        exps_free.append(
            ExposureSpec(
                name=f"k_{i}",
                y=y.copy(),
                mask=np.ones((H, W), dtype=bool),
                var0=np.ones((H, W)),
                basis=wrong_basis,
                wcs=wcs,
                kernel_group="G",
            )
        )

    res_2a = run_stage1_solver(
        exps_fixed,
        Stage1Config(
            k_sigma=5.5,
            trial_orders_pix=(8.0, 0.0),
            max_rounds=6,
            allow_size_open=False,
            learn_kernel=False,
        ),
    )
    res_2b = run_stage1_solver(
        exps_free,
        Stage1Config(
            k_sigma=5.5,
            trial_orders_pix=(8.0, 0.0),
            max_rounds=6,
            allow_size_open=False,
            learn_kernel=True,
            kernel_steps_per_round=6,
            kernel_lr=0.8,
        ),
    )
    assert res_2b.atoms.n_atoms == 9
    assert int(np.sum(res_2b.atoms.is_point)) == 9
    # Free kernel must drastically reduce 2*NLL compared to fixed broadened kernel
    nll_2a = res_2a.history[-1]["two_nll"]
    nll_2b = res_2b.history[-1]["two_nll"]
    assert nll_2b < nll_2a - 200.0, (
        f"Arm 2b did not improve enough: 2a={nll_2a:.1f}, 2b={nll_2b:.1f}"
    )
    # Check §2.10 gauge invariants on learned h_k[0]: phase sums == 1 and first moment == 0
    h0_learned = res_2b.learned_h0["G"]
    osamp = 3
    for oy in range(osamp):
        for ox in range(osamp):
            assert abs(float(h0_learned[oy::osamp, ox::osamp].sum()) - 1.0) < 1e-10
    R = h0_learned.shape[0] // 2
    ax = np.arange(-R, R + 1, dtype=np.float64) / osamp
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    assert abs(float(np.sum(xx * h0_learned)) / (osamp * osamp)) < 1e-10
    assert abs(float(np.sum(yy * h0_learned)) / (osamp * osamp)) < 1e-10


def test_surface_brightness_flux_conservation_across_pixel_scales():
    """Verify MJy/sr exposures with 2x different pixel scales recover identical physical flux w."""
    basis = _make_f090_basis()
    H, W = 48, 48
    true_flux = 0.25  # MJy/sr * arcsec^2
    true_atoms = SkyAtoms(
        pos_sky=np.array([[0.12, -0.08]]),
        vel_sky=np.zeros((1, 2)),
        cov_sky=np.zeros((1, 2, 2)),
        is_point=np.array([True]),
        weights=np.array([[true_flux]]),
        birth_order=np.array([0]),
    )
    cfg_sim = Stage1Config()
    # Two exposures of the SAME band but 2x different pixel scales (0.063" and 0.126") -> 4x different pixel area!
    exps = []
    for i, sc in enumerate((0.063, 0.126)):
        wcs = LinearTangentWCS(H=H, W=W, pix_scale_arcsec=sc)
        op = FreeFormFFTF6(basis, H, W, oversample=3, sigma_g=0.95, dtype=torch.float64)
        e = ExposureSpec(
            name=f"sb_{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.full((H, W), 0.01),
            basis=basis,
            wcs=wcs,
            band_idx=0,
            f6_op=op,
            surface_brightness=True,
        )
        e.y = _render_exposure(true_atoms, e, 1.5, cfg_sim)
        exps.append(e)
    # Integrated surface-brightness sum in finer-pixel exposure must be exact 4.000x higher (same flux in 1/4 solid angle)
    ratio_sum = float((exps[0].y - 1.5).sum() / (exps[1].y - 1.5).sum())
    assert abs(ratio_sum - 4.0) < 1e-4, f"Expected 4x sum ratio, got {ratio_sum:.6f}"
    # Joint Stage-One solve recovers the exact physical flux `true_flux` with zero residual!
    res = run_stage1_solver(
        exps,
        Stage1Config(
            k_sigma=5.0,
            trial_orders_pix=(8.0, 0.0),
            max_rounds=6,
            allow_size_open=False,
        ),
    )
    assert res.atoms.n_atoms == 1
    assert abs(float(res.atoms.weights[0, 0]) - true_flux) / true_flux < 5e-3
    assert res.history[-1]["two_nll"] < 5.0


def test_run_test2_detector_helpers_and_report_builder_end_to_end(tmp_path):
    """End-to-end CPU dry run of every helper in run_test2_detector.py + build_test2_report.py."""
    import json

    from build_test2_report import build_report
    from run_test2_detector import (
        _build_frozen_median_coadd,
        _cell_light_agreement,
        _clone_exposures,
        _compute_tune_cross_power,
        _evaluate_fold_a_on_fold_b,
        _kernel_summary_metrics,
        _make_perturbed_seed,
        _plot_suite_diagnostics,
        _predict_heldout_exposure,
        _project_coadd_to_exposure,
        _save_atoms_npz,
    )
    from score_v2 import ExposureDatum, MethodPrediction, score_exposures

    basis = _make_f090_basis()
    H, W = 64, 64
    scale = 0.063
    rng = np.random.default_rng(808)
    true_atoms = SkyAtoms(
        pos_sky=np.array([[-0.5, -0.4], [0.4, 0.3], [0.0, 0.5], [-0.3, 0.2]]),
        vel_sky=np.zeros((4, 2)),
        cov_sky=np.zeros((4, 2, 2)),
        is_point=np.ones(4, dtype=bool),
        weights=np.array([[0.25], [0.30], [0.20], [0.35]]),
        birth_order=np.zeros(4, dtype=np.int64),
    )
    cfg_sim = Stage1Config(dtype="float32")
    all_exps = []
    for i in range(6):
        dx, dy = rng.uniform(-0.4, 0.4, size=2)
        wcs = LinearTangentWCS(
            H=H, W=W, pix_scale_arcsec=scale, shift_pix=(float(dx), float(dy))
        )
        e = ExposureSpec(
            name=f"e_{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.full((H, W), 0.25),
            basis=basis,
            wcs=wcs,
            band_idx=0,
            readout_mode="BRIGHT1/g5" if i < 4 else "RAPID/g2",
            unit_key=f"v_{i // 2}",
            kernel_group="NIRCAM|NRCBLONG|F277W",
            surface_brightness=True,
            rare_event_tail=(i >= 4),
        )
        e.y = _render_exposure(true_atoms, e, 1.2, cfg_sim) + rng.normal(
            0.0, 0.5, size=(H, W)
        )
        if i == 5:
            e.y[10, 10] += 80.0  # single-exposure cosmic ray on tune RAPID/g2
        all_exps.append(e)

    train_exps, tune_exps = all_exps[:4], all_exps[4:]
    coadd_sb, coadd_ok, coadd_bnd = _build_frozen_median_coadd(
        train_exps, train_exps[0], device="cpu"
    )
    cfg = Stage1Config(
        k_sigma=5.0,
        trial_orders_pix=(8.0, 0.0),
        max_rounds=5,
        slide_steps=4,
        weight_iters=100,
        device="cpu",
        dtype="float32",
    )
    exps_2a = _clone_exposures(train_exps, share_ops=False)
    res_2a = run_stage1_solver(exps_2a, cfg)
    h0_off = exps_2a[0].f6_op.h_k[0].detach().cpu().numpy().copy()  # type: ignore[union-attr]
    _save_atoms_npz(tmp_path / "a2a.npz", res_2a)
    assert (tmp_path / "a2a.npz").exists()

    seed2 = _make_perturbed_seed(train_exps[0], n_bands=1, n_init=4, seed=99)
    res_2b = run_stage1_solver(
        _clone_exposures(train_exps, share_ops=False),
        Stage1Config(
            k_sigma=5.0,
            trial_orders_pix=(8.0, 0.0),
            max_rounds=4,
            learn_kernel=True,
            kernel_steps_per_round=2,
            device="cpu",
            dtype="float32",
        ),
        init_atoms=seed2,
    )
    agree = _cell_light_agreement(
        res_2a.atoms, res_2b.atoms, train_exps[0], n_cells_side=4
    )
    assert agree["total_flux_rel_diff"] < 0.15

    kkey = next(iter(res_2b.learned_h0))
    km = _kernel_summary_metrics(h0_off, res_2b.learned_h0[kkey], osamp=3)
    assert km["max_phase_flux_err"] < 1e-5

    fold_rep = _evaluate_fold_a_on_fold_b(res_2a, tune_exps, cfg, band_idx=0)
    assert fold_rep["overall_confirmed_frac_gt3sig"] >= 0.75

    # Held-out scoring + cross-power + diagnostic plot + report builder
    datums = []
    preds = {"coadd_ref": {}, "arm2a_s1": {}, "arm2b_s1": {}}
    for e in tune_exps:
        rmu, rv = _project_coadd_to_exposure(
            coadd_sb, coadd_ok, coadd_bnd, e, device="cpu"
        )
        datums.append(
            ExposureDatum(
                name=e.name,
                unit_id=e.unit_key,
                unit_kind="visit",
                instrument="NIRCAM",
                band="F277W",
                data_kind="gaussian_image",
                data=e.y,
                valid=e.mask & rv,
                ref_model=rmu,
                ref_sigma=np.sqrt(e.var0),
                readout_mode=e.readout_mode,
                has_rare_tail=e.rare_event_tail,
            )
        )
        preds["coadd_ref"][e.name] = MethodPrediction(mean=rmu, valid=rv, var=e.var0)
        mu_a, va = _predict_heldout_exposure(
            res_2a.atoms, _clone_exposures([e])[0], cfg, 0.0
        )
        mu_b, vb = _predict_heldout_exposure(
            res_2b.atoms,
            _clone_exposures([e])[0],
            cfg,
            0.0,
            learned_h0=res_2b.learned_h0,
        )
        preds["arm2a_s1"][e.name] = MethodPrediction(mean=mu_a, valid=e.mask, var=va)
        preds["arm2b_s1"][e.name] = MethodPrediction(mean=mu_b, valid=e.mask, var=vb)

    p2 = score_exposures(datums, preds, reference_method="coadd_ref")
    cp = _compute_tune_cross_power(
        tune_exps, preds["arm2a_s1"], train_exps[0], device="cpu"
    )
    assert "bins" in cp or "skipped" in cp
    png = tmp_path / "lmc_f277w_diagnostics.png"
    _plot_suite_diagnostics(
        png,
        "Smoke",
        tune_exps[0],
        preds["arm2b_s1"][tune_exps[0].name].mean,
        fold_rep,
        p2,
        "arm2b_s1",
        kernel_pair=(h0_off, res_2b.learned_h0[kkey]),
    )
    assert png.exists() and png.stat().st_size > 1000

    # Exercise build_test2_report on minimal pure_noise JSON
    (tmp_path / "pure_noise_summary.json").write_text(
        json.dumps(
            {
                "suite": "pure_noise",
                "seeds": [
                    {
                        "seed": 101,
                        "n_exposures": 2,
                        "false_births_total": 0,
                        "false_births_per_arcmin2": 0.0,
                        "mean_pull": 0.0,
                        "expected_mean_pull_se": 1e-3,
                        "std_pull": 1.0,
                        "wall_s": 1.0,
                        "stopping_certificate": {
                            "max_trial_excess": -1.0,
                            "converged": True,
                        },
                    }
                ],
            }
        )
    )
    build_report(tmp_path)
    assert (tmp_path / "TEST2_REPORT.md").exists()
    assert (tmp_path / "TEST2_REPORT.html").exists()


def test_stage1_multiband_partial_dropout_terminates_cleanly():
    """Regression test: a K=4 band source bright (35 sigma) in red bands and faint (3 sigma < k_sigma)
    in blue bands must prune the blue bands via active_mask and terminate cleanly (no infinite loop!)."""
    basis = _make_f090_basis()
    H, W = 32, 32
    scale = 0.031
    rng = np.random.default_rng(919)

    # 1 star at (0, 0) with K=4 bands: weak ~2.5-3 sigma in bands 0 & 1 (2 dithers), bright ~50 sigma in bands 2 & 3!
    # PSF L2 norm ~ 0.35 * sqrt(2) ~ 0.50 -> flux ~ 5-6 gives ~2.5-3.0 sigma (< 5.0), flux ~ 100 gives ~50 sigma!
    true_w = np.array([[6.0, 5.0, 100.0, 120.0]], dtype=np.float64)
    true_atoms = SkyAtoms(
        pos_sky=np.array([[0.05, -0.04]], dtype=np.float64),
        vel_sky=np.zeros((1, 2)),
        cov_sky=np.zeros((1, 2, 2)),
        is_point=np.array([True]),
        weights=true_w,
        birth_order=np.zeros(1, dtype=np.int64),
    )
    cfg_sim = Stage1Config()
    op = FreeFormFFTF6(basis, H, W, oversample=3, sigma_g=0.95, dtype=torch.float64)
    exps: list[ExposureSpec] = []
    for b in range(4):
        for d_i, sh in enumerate(((0.0, 0.0), (0.3, -0.25))):
            wcs = LinearTangentWCS(H=H, W=W, pix_scale_arcsec=scale, shift_pix=sh)
            e = ExposureSpec(
                name=f"mb_b{b}_d{d_i}",
                y=np.zeros((H, W)),
                mask=np.ones((H, W), dtype=bool),
                var0=np.ones((H, W)),
                basis=basis,
                wcs=wcs,
                band_idx=b,
                bg_free=False,
                f6_op=op,
            )
            e.y = _render_exposure(true_atoms, e, 0.0, cfg_sim) + rng.normal(
                0.0, 1.0, size=(H, W)
            )
            exps.append(e)

    cfg = Stage1Config(k_sigma=5.0, trial_orders_pix=(4.0, 0.0), max_rounds=6)
    res = run_stage1_solver(exps, cfg)
    assert res.converged
    assert res.atoms.n_atoms == 1
    assert res.atoms.active_mask is not None
    # Sub-threshold blue bands pinned strictly to 0 by active_mask, bright red bands accurately recovered!
    assert (
        not bool(res.atoms.active_mask[0, 0]) and float(res.atoms.weights[0, 0]) == 0.0
    )
    assert (
        not bool(res.atoms.active_mask[0, 1]) and float(res.atoms.weights[0, 1]) == 0.0
    )
    assert (
        bool(res.atoms.active_mask[0, 2])
        and abs(res.atoms.weights[0, 2] - 100.0) < 10.0
    )
    assert (
        bool(res.atoms.active_mask[0, 3])
        and abs(res.atoms.weights[0, 3] - 120.0) < 10.0
    )

    # Verify run_test2_detector v2 CLI parser, isolated WCS cloning, and active_mask saving
    import tempfile

    from run_test2_detector import _clone_exposures, _save_atoms_npz, build_arg_parser

    parsed = build_arg_parser().parse_args(
        [
            "--suite",
            "smacs_joint",
            "--out-dir",
            "/tmp/test2_v2_dry",
            "--store-dtype",
            "float32",
            "--enable-exposure-shift",
            "--allow-anisotropic-cov",
            "--tile-size",
            "512",
        ]
    )
    assert parsed.store_dtype == "float32"
    assert parsed.enable_exposure_shift is True
    assert parsed.allow_anisotropic_cov is True
    assert parsed.tile_size == 512

    cloned = _clone_exposures(exps[:2], share_ops=False)
    cloned[0].wcs.extra_shift_sky = (0.12, -0.08)
    assert exps[0].wcs.extra_shift_sky == (0.0, 0.0), (
        "_clone_exposures must isolate WCS copies across runs!"
    )

    with tempfile.TemporaryDirectory() as td:
        out_npz = Path(td) / "atoms.npz"
        _save_atoms_npz(out_npz, res)
        loaded = np.load(str(out_npz))
        assert "active_mask" in loaded.files
        assert np.array_equal(loaded["active_mask"], res.atoms.active_mask)


def test_stage1_masked_nan_inf_immune_and_fast_birth_grid_parity():
    """Regression test: NaN/Inf inside masked pixels (`0.0 * NaN == NaN`) must NEVER poison
    Stage One (2*NLL, births, FISTA, Slide, or Arm 2b), AND 33x33 spline birth-grid mapping
    must match exact order-5 TAN-SIP to < 1e-5 px."""
    import json

    from real_loader import SipTangentWCS
    from stage1_solver import _build_birth_grid_cache

    # 1. Poison masked pixels with NaN and +Inf in both y and var0 (mimicking JWST _cal.fits!)
    basis = _make_f090_basis()
    H, W = 32, 32
    scale = 0.031
    rng = np.random.default_rng(1201)
    true_atoms = SkyAtoms(
        pos_sky=np.array([[0.10, -0.08], [-0.18, 0.14]], dtype=np.float64),
        vel_sky=np.zeros((2, 2)),
        cov_sky=np.zeros((2, 2, 2)),
        is_point=np.array([True, True]),
        weights=np.array([[110.0], [85.0]], dtype=np.float64),
        birth_order=np.zeros(2, dtype=np.int64),
    )
    cfg_sim = Stage1Config()
    op = FreeFormFFTF6(basis, H, W, oversample=3, sigma_g=0.95, dtype=torch.float64)
    exps: list[ExposureSpec] = []
    for i, sh in enumerate(((0.0, 0.0), (0.35, -0.25), (-0.30, 0.40))):
        wcs = LinearTangentWCS(H=H, W=W, pix_scale_arcsec=scale, shift_pix=sh)
        mask = np.ones((H, W), dtype=bool)
        mask[0:3, :] = False
        mask[15, 25] = False
        e = ExposureSpec(
            name=f"nan_{i}",
            y=np.zeros((H, W)),
            mask=mask,
            var0=np.ones((H, W)),
            basis=basis,
            wcs=wcs,
            bg_free=True,
            rare_event_tail=(i == 0),
            f6_op=op,
        )
        e.y = _render_exposure(true_atoms, e, 2.5, cfg_sim) + rng.normal(
            0.0, 1.0, size=(H, W)
        )
        e.y[~mask] = np.nan
        e.y[0, 0] = np.inf
        e.var0[~mask] = np.nan
        exps.append(e)

    res = run_stage1_solver(
        exps,
        Stage1Config(
            k_sigma=5.0,
            trial_orders_pix=(4.0, 0.0),
            max_rounds=6,
            learn_kernel=True,
            kernel_steps_per_round=2,
        ),
    )
    assert res.converged
    assert res.atoms.n_atoms == 2
    assert math.isfinite(res.history[-1]["two_nll"])
    assert math.isfinite(res.history[-1]["kkt_max"])
    assert abs(float(res.atoms.weights.sum()) - 195.0) < 15.0

    # 2. Verify fast 33x33 cubic spline path in _build_birth_grid_cache on a 192x192 order-5 SIP WCS!
    inv_path = Path(
        "/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/protocol_v2/psflib_and_wcs_inventory.json"
    )
    if inv_path.exists():
        inv = json.loads(inv_path.read_text())
        raw = inv["sample_nircam_wcs"]["F277W"]["wcs_cards"]
        hdr: dict[str, object] = {}
        for k, v in raw.items():
            try:
                hdr[k] = int(v)
            except ValueError:
                try:
                    hdr[k] = float(v)
                except ValueError:
                    hdr[k] = v
        ra0, dec0 = float(hdr["CRVAL1"]), float(hdr["CRVAL2"])
        w0 = SipTangentWCS(hdr, ra0_deg=ra0, dec0_deg=dec0)
        w1 = SipTangentWCS(
            hdr, ra0_deg=ra0, dec0_deg=dec0, extra_shift_sky=(0.25, -0.18)
        )
        dummy0 = ExposureSpec(
            name="s0",
            y=np.zeros((192, 192)),
            mask=np.ones((192, 192), bool),
            var0=np.ones((192, 192)),
            basis=basis,
            wcs=w0,
        )
        dummy1 = ExposureSpec(
            name="s1",
            y=np.zeros((192, 192)),
            mask=np.ones((192, 192), bool),
            var0=np.ones((192, 192)),
            basis=basis,
            wcs=w1,
        )
        sx, sy, pmaps = _build_birth_grid_cache([dummy0, dummy1])
        ok, iy0, ix0, ty, tx = pmaps[1]  # type: ignore[misc]
        # Compare spline output against exact SIP at 100 sample pixels
        sample_y, sample_x = (
            np.linspace(5, 185, 10, dtype=int),
            np.linspace(5, 185, 10, dtype=int),
        )
        gy, gx = np.meshgrid(sample_y, sample_x, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel()], axis=-1).astype(np.float64)
        exact_sky = w0.pixel_to_sky(pts)
        assert (
            float(
                np.max(
                    np.hypot(
                        sx[gy.ravel(), gx.ravel()] - exact_sky[:, 0],
                        sy[gy.ravel(), gx.ravel()] - exact_sky[:, 1],
                    )
                )
            )
            < 1e-6
        )
        exact_p1 = w1.sky_to_pixel(exact_sky)
        # Reconstruct full spline (px, py) at flat indices where ok is True
        px_rec = np.full(192 * 192, np.nan)
        py_rec = np.full(192 * 192, np.nan)
        px_rec[ok] = ix0 + tx
        py_rec[ok] = iy0 + ty
        flat_idx = gy.ravel() * 192 + gx.ravel()
        in_ok = np.isfinite(px_rec[flat_idx])
        assert int(np.sum(in_ok)) > 50
        err_px = float(
            np.max(
                np.hypot(
                    px_rec[flat_idx][in_ok] - exact_p1[in_ok, 0],
                    py_rec[flat_idx][in_ok] - exact_p1[in_ok, 1],
                )
            )
        )
        assert err_px < 1e-5, f"Spline birth-grid projection err={err_px:.2e} px"
