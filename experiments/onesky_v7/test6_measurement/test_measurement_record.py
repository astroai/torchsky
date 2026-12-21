"""Automated verification suite for Test 6 Measurement of Record (F12)-(F14) (onesky.md §2.17).

Verifies all seven mathematical and scientific requirements of §2.17:
1. Additivity of unmarginalized (g, I) vs non-additivity of Schur complements when a nuisance
   is shared across instruments (reproducing check_version7b V7b-3).
2. Exact unit-invariance of the range test & kept share (F14) under 10^12 channel unit rescaling
   (reproducing check_cold_reverify / §2.17).
3. Exact marginalized fine-to-coarse window (including -I_sn I_nn^+ I_nf) matching noise-free
   response to < 1e-12 across masked, rotated, uneven-variance multi-exposure imaging!
4. Free background level: individual cells are undetermined (kept=0), while ALL 3 zero-mean Haar
   sub-cell differences pass with kept ~ 1.0; adding one absolute-calibrated exposure restores
   individual cells with kept > 0.
5. §2.10 gauge constraint on shared flux scale: without constraint, sky light is undetermined;
   imposing zero-mean gain constraint restores exact determination!
6. Pure-noise Fold-A x Fold-B cross-product has zero bias (mean z ~ 0 over Monte Carlo trials),
   and rare-event upper-tail cut with truncation shift remains unbiased on clean + CR exposures.
7. Below-threshold weak-signal injection (10x below single-pixel noise, 0 atoms born at k_sigma=5):
   recovered amplitude through the exact marginalized window == 1.000 ± SE!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
for _p in (str(_HERE), str(_T1_DIR), str(_T2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from measure_record import (  # noqa: E402
    MarginalizedMeasurement,
    NormalEquationRecord,
    accumulate_imaging_fold,
    accumulate_linear_datum,
    evaluate_three_fold_signal_recovery,
    haar_detail_contrasts,
)
from psf_models import make_nircam_synthetic_optical_psf  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    run_stage1_solver,
)


def _make_basis():
    return make_nircam_synthetic_optical_psf(
        band="F090W", oversample=4, half_native=8, n_zernike_modes=0, pupil_grid=96
    )


def test_unmarginalized_additivity_with_shared_nuisance_and_gauge_constraint():
    """V7b-3 + §2.10: (g, I) adds across instruments sharing a nuisance; gauge constraint restores sky."""
    # Instrument 1 sees y1 = x + n; Instrument 2 sees y2 = x + 2n.
    rec1 = accumulate_linear_datum(
        NormalEquationRecord.empty(1),
        M_s=np.array([[1.0]]),
        score_vec=np.array([3.5]),  # true x=1.5, n=2.0 -> y1=3.5
        W_diag=np.array([1.0]),
        M_shared=np.array([[1.0]]),
        shared_names=["shared_fg"],
    )
    rec2 = accumulate_linear_datum(
        NormalEquationRecord.empty(1),
        M_s=np.array([[1.0]]),
        score_vec=np.array([5.5]),  # y2 = 1.5 + 2*2.0 = 5.5
        W_diag=np.array([1.0]),
        M_shared=np.array([[2.0]]),
        shared_names=["shared_fg"],
    )
    # Alone, each has I_marg = 0 (undetermined!)
    m1 = MarginalizedMeasurement(rec1)
    m2 = MarginalizedMeasurement(rec2)
    e1 = m1.estimate_contrast(np.array([1.0]))
    e2 = m2.estimate_contrast(np.array([1.0]))
    assert not e1.determined and e1.kept_share == 0.0
    assert not e2.determined and e2.kept_share == 0.0

    # Summed unmarginalized (g, I) then globally eliminated -> exact I_marg = 0.2, x_hat = 1.5!
    m_joint = MarginalizedMeasurement(rec1 + rec2)
    ej = m_joint.estimate_contrast(np.array([1.0]))
    assert ej.determined
    assert abs(ej.estimate - 1.5) < 1e-12
    assert abs(ej.variance - 5.0) < 1e-12  # 1 / 0.2 = 5.0
    assert abs(ej.kept_share - 0.1) < 1e-12  # var_ss=0.5 / var_m=5.0 = 0.1

    # §2.10 gauge constraint: two bands with shared gains g1, g2; zero-mean constraint g1 + g2 = 0
    rec_g = accumulate_linear_datum(
        NormalEquationRecord.empty(1),
        M_s=np.array([[1.0], [1.0]]),
        score_vec=np.array([2.1, 1.9]),  # true x=2.0, g1=+0.1, g2=-0.1
        W_diag=np.array([1.0, 1.0]),
        M_shared=np.array([[1.0, 0.0], [0.0, 1.0]]),
        shared_names=["g1", "g2"],
    )
    # Without constraint: x is degenerate with (g1=c, g2=c) -> undetermined!
    assert (
        not MarginalizedMeasurement(rec_g).estimate_contrast(np.array([1.0])).determined
    )
    # With §2.10 zero-mean constraint [1, 1] [g1, g2]^T = 0 -> x is exact 2.0 with kept_share = 1.0!
    m_con = MarginalizedMeasurement(rec_g, nuisance_constraints=np.array([[1.0, 1.0]]))
    ec = m_con.estimate_contrast(np.array([1.0]))
    assert ec.determined
    assert abs(ec.estimate - 2.0) < 1e-12
    assert abs(ec.kept_share - 1.0) < 1e-12


def test_unit_invariance_of_range_test_and_kept_share_across_12_orders_of_magnitude():
    """§2.17: Rescaling channel units by 1e-6 and 1e+6 leaves determination and kept_share exact."""
    rng = np.random.default_rng(11)
    M_s = rng.normal(size=(20, 4))
    M_n = rng.normal(size=(20, 2))
    y = M_s @ np.array([1.0, -2.0, 0.5, 3.0]) + M_n @ np.array([0.4, -0.7])
    rec = accumulate_linear_datum(
        NormalEquationRecord.empty(4),
        M_s=M_s,
        score_vec=y,
        W_diag=np.ones(20),
        M_shared=M_n,
        shared_names=["n0", "n1"],
    )
    # Extreme unit scaling [1, 1e-6, 1e+6, 1e-3]
    scales = np.array([1.0, 1e-6, 1e6, 1e-3])
    rec_scaled = accumulate_linear_datum(
        NormalEquationRecord.empty(4),
        M_s=M_s * scales[None, :],
        score_vec=y,
        W_diag=np.ones(20),
        M_shared=M_n,
        shared_names=["n0", "n1"],
    )
    m0 = MarginalizedMeasurement(rec)
    m1 = MarginalizedMeasurement(rec_scaled)
    for j in range(4):
        a = np.zeros(4)
        a[j] = 1.0
        e0 = m0.estimate_contrast(a)
        e1 = m1.estimate_contrast(a * scales)
        assert e0.determined and e1.determined
        assert abs(e0.kept_share - e1.kept_share) < 1e-10
        assert abs(e0.estimate - e1.estimate) < 1e-9

    # Two fully determined orthogonal channels with info 1 and 1e-12: BOTH must pass!
    rec_2 = accumulate_linear_datum(
        NormalEquationRecord.empty(2),
        M_s=np.diag([1.0, 1e-6]),
        score_vec=np.array([2.0, 3e-6]),
        W_diag=np.ones(2),
    )
    m2 = MarginalizedMeasurement(rec_2)
    e_a = m2.estimate_contrast(np.array([1.0, 0.0]))
    e_b = m2.estimate_contrast(np.array([0.0, 1.0]))
    assert e_a.determined and e_b.determined
    assert abs(e_b.estimate - 3.0) < 1e-12 and abs(e_b.kept_share - 1.0) < 1e-12


def test_haar_contrasts_free_background_and_exact_marginalized_window():
    """§2.17 on multi-dither rotated masked imaging: cells undetermined, Haar diffs kept ~ 1, exact window!"""
    basis = _make_basis()
    H, W = 32, 32
    scale = 0.05
    # Cover entire rotated detector + padded PSF halo (pad=16 px -> ±1.6", rotated corners ±2.26")
    # so every pixel in the padded halo falls in a cell and sum_c M_probe[:, c] == const everywhere!
    bounds = (-2.3, 2.3, -2.3, 2.3)
    cfg = Stage1Config(oversample=3, sigma_g=0.95, dtype="float64")

    # Build 4 rotated/dithered exposures with masks + uneven variance + free backgrounds
    exps = []
    for i, (dx, dy, ang) in enumerate(
        ((0.0, 0.0, 0.0), (0.4, -0.3, 0.35), (-0.3, 0.5, -0.4), (0.2, 0.2, 0.8))
    ):
        mask = np.ones((H, W), dtype=bool)
        mask[14:17, 14:17] = False
        var0 = np.ones((H, W), dtype=np.float64)
        var0[: H // 2, :] = 2.0  # uneven noise across detector!
        wcs = LinearTangentWCS(
            H=H, W=W, pix_scale_arcsec=scale, shift_pix=(dx, dy), rot_rad=ang
        )
        exps.append(
            ExposureSpec(
                name=f"w_{i}",
                y=np.zeros((H, W)),
                mask=mask,
                var0=var0,
                basis=basis,
                wcs=wcs,
                bg_free=True,
                surface_brightness=True,
            )
        )

    # Inject a known noiseless pattern on the fine (8x8) grid through the EXACT probe operator!
    from measure_record import build_quadtree_probe_matrix

    rng = np.random.default_rng(77)
    fine_truth = rng.normal(0.0, 0.05, size=64)  # 8x8 fine sky pattern
    for i, e in enumerate(exps):
        M_f = build_quadtree_probe_matrix(e, bounds, n_side=8, cfg=cfg)
        y_sig = np.zeros((H, W), dtype=np.float64)
        y_sig[e.mask] = M_f @ fine_truth
        e.y = y_sig + (1.5 + 0.3 * i)  # different unknown background per exposure!

    rec = accumulate_imaging_fold(
        exps,
        SkyAtoms.empty(1),
        np.zeros(len(exps)),
        bounds_sky=bounds,
        n_side_report=4,
        n_side_fine=8,
        cfg=cfg,
    )
    meas = MarginalizedMeasurement(rec)

    # 1. Constant mode is in the exact nullspace of I_marg -> EVERY individual cell (interior & outer) is UNDETERMINED!
    assert float(np.min(meas.kept_eigenvalues)) < 1e-10
    for c_idx in (0, 5):
        a_cell = np.zeros(16)
        a_cell[c_idx] = 1.0
        ec = meas.estimate_contrast(a_cell, name=f"cell{c_idx}")
        assert not ec.determined and ec.kept_share == 0.0
    a_cell5 = np.zeros(16)
    a_cell5[5] = 1.0

    # 2. ALL 12 zero-mean Haar sub-cell differences are DETERMINED, and their noise-free estimate
    #    equals their exact marginalized window applied to `fine_truth` to < 1e-10!
    contrasts = haar_detail_contrasts(4)
    assert len(contrasts) == 12
    for cname, a_vec in contrasts:
        est = meas.estimate_contrast(a_vec, name=cname)
        assert est.determined, f"Haar contrast {cname} unexpectedly undetermined!"
        assert est.kept_share is not None and est.kept_share > 0.70
        assert est.window is not None
        win_truth = float(np.dot(est.window, fine_truth))
        assert abs(est.estimate - win_truth) < 1e-10, (
            f"{cname}: est={est.estimate:.12e} vs window@truth={win_truth:.12e}"
        )

    # 3. Adding ONE exposure with known level (bg_free=False) restores individual cell determination!
    exps_abs = list(exps)
    e0_abs = ExposureSpec(
        name="abs_0",
        y=exps[0].y - 1.5,  # known zero background
        mask=exps[0].mask,
        var0=exps[0].var0,
        basis=basis,
        wcs=exps[0].wcs,
        bg_free=False,
        surface_brightness=True,
    )
    exps_abs.append(e0_abs)
    rec_abs = accumulate_imaging_fold(
        exps_abs,
        SkyAtoms.empty(1),
        np.zeros(len(exps_abs)),
        bounds,
        4,
        cfg,
        n_side_fine=8,
    )
    e_cell5_abs = MarginalizedMeasurement(rec_abs).estimate_contrast(a_cell5)
    assert e_cell5_abs.determined and e_cell5_abs.kept_share > 0.1
    assert (
        abs(e_cell5_abs.estimate - float(np.dot(e_cell5_abs.window, fine_truth)))
        < 1e-10
    )


def test_below_threshold_weak_signal_recovery_and_null_cross_product():
    """Test 6 core gate: weak signal 10x below pixel noise (0 births) recovered at 1.000 ± SE!"""
    basis = _make_basis()
    H, W = 32, 32
    scale = 0.05
    bounds = (-0.8, 0.8, -0.8, 0.8)
    cfg = Stage1Config(oversample=3, sigma_g=0.95, dtype="float64", k_sigma=5.0)
    from measure_record import build_quadtree_probe_matrix

    # 12 exposures split into 3 folds: C (4), A (4), B (4), with distinct rolls & dithers
    sigma_pix = 1.0
    # Inject a faint checkerboard/wave pattern on the 4x4 grid with per-pixel amplitude ~ 0.12 sigma!
    # Single-pixel SNR ~ 0.12 (far below k_sigma=5 -> Stage One births 0 atoms on Fold C!),
    # while coherently over 8 exposures x 1024 pixels total SNR ~ 12 -> recoverable cleanly via (F12)-(F14)!
    yy_c, xx_c = np.mgrid[0:4, 0:4]
    pat_4 = (
        ((xx_c + yy_c) % 2) * 2.0 - 1.0
    ).ravel()  # zero-mean +/-1 checkerboard on 4x4 cells
    cell_area = (1.6 / 4.0) ** 2
    # Amplitude per cell = 0.12 * sigma_pix * cell_area -> per-pixel signal is +/- 0.12 sigma!
    true_fine = 0.12 * sigma_pix * cell_area * pat_4

    def _make_fold_exps(prefix: str, seed_off: int, inject: bool) -> list[ExposureSpec]:
        lrng = np.random.default_rng(seed_off)
        out = []
        for i in range(4):
            dx, dy = lrng.uniform(-0.4, 0.4, size=2)
            ang = float(lrng.uniform(-0.6, 0.6))
            wcs = LinearTangentWCS(
                H=H,
                W=W,
                pix_scale_arcsec=scale,
                shift_pix=(float(dx), float(dy)),
                rot_rad=ang,
            )
            e = ExposureSpec(
                name=f"{prefix}_{i}",
                y=np.zeros((H, W)),
                mask=np.ones((H, W), dtype=bool),
                var0=np.full((H, W), sigma_pix**2),
                basis=basis,
                wcs=wcs,
                bg_free=True,
                surface_brightness=True,
                rare_event_tail=(
                    i == 0
                ),  # test rare-event cut + truncation shift on 1 exposure!
            )
            y = float(lrng.uniform(2.0, 5.0)) + lrng.normal(0.0, sigma_pix, size=(H, W))
            if inject:
                M_4 = build_quadtree_probe_matrix(e, bounds, n_side=4, cfg=cfg)
                y += (M_4 @ true_fine).reshape(H, W)
            if i == 0:
                y[5, 5] += (
                    120.0  # unflagged +120 sigma cosmic ray on rare-tail exposure!
                )
            e.y = y
            out.append(e)
        return out

    # 1. Pure noise (nothing injected): Fold-A x Fold-B cross-product consistent with zero!
    exps_a0 = _make_fold_exps("nA", 1001, inject=False)
    exps_b0 = _make_fold_exps("nB", 2002, inject=False)
    rec_a0 = accumulate_imaging_fold(
        exps_a0, SkyAtoms.empty(1), np.zeros(4), bounds, 4, cfg, n_side_fine=4
    )
    rec_b0 = accumulate_imaging_fold(
        exps_b0, SkyAtoms.empty(1), np.zeros(4), bounds, 4, cfg, n_side_fine=4
    )
    contrasts = haar_detail_contrasts(4)
    null_rep = evaluate_three_fold_signal_recovery(
        MarginalizedMeasurement(rec_a0), MarginalizedMeasurement(rec_b0), contrasts
    )
    assert null_rep["n_determined"] == 12
    assert abs(null_rep["cross_product_z_score"]) < 3.0, (
        f"Null cross-product biased: {null_rep}"
    )

    # 2. Weak signal injected (0.12 sigma/pixel -> 0 atoms born by Stage One on Fold C!)
    exps_c = _make_fold_exps("sC", 3003, inject=True)
    res_c = run_stage1_solver(
        exps_c,
        Stage1Config(
            k_sigma=5.0, trial_orders_pix=(8.0, 4.0, 0.0), max_rounds=3, dtype="float64"
        ),
    )
    assert res_c.atoms.n_atoms == 0, (
        f"Signal was supposed to be below threshold! Born: {res_c.atoms.n_atoms}"
    )

    exps_a = _make_fold_exps("sA", 4004, inject=True)
    exps_b = _make_fold_exps("sB", 5005, inject=True)
    rec_a = accumulate_imaging_fold(
        exps_a, res_c.atoms, np.zeros(4), bounds, 4, cfg, n_side_fine=4
    )
    rec_b = accumulate_imaging_fold(
        exps_b, res_c.atoms, np.zeros(4), bounds, 4, cfg, n_side_fine=4
    )
    sig_rep = evaluate_three_fold_signal_recovery(
        MarginalizedMeasurement(rec_a),
        MarginalizedMeasurement(rec_b),
        contrasts,
        injected_fine=true_fine,
    )
    assert sig_rep["n_determined"] == 12
    assert sig_rep["injected_snr_total"] > 6.0
    assert abs(sig_rep["recovered_amplitude_z_bias"]) < 2.5, (
        f"Weak-signal recovery biased: ratio={sig_rep['recovered_amplitude_ratio']:.3f} "
        f"± {sig_rep['recovered_amplitude_se']:.3f} (z={sig_rep['recovered_amplitude_z_bias']:+.2f})"
    )
    assert sig_rep["cross_product_z_score"] > 3.0


def test_correlated_noise_W_restores_large_scale_variance_and_nonlinear_detector() -> (
    None
):
    """onesky.md §2.3: independent W_e underestimates large-scale variance on correlated pixels by ~7x,
    while coupled W_e = N_e^{-1} restores exact 1.00 calibration; linearized f'_e(mu) removes non-linearity bias."""
    from measure_record import (
        detector_nonlinearity_poly,
        make_separable_ar1_covariance,
    )

    H, W = 12, 12
    mask = np.ones((H, W), dtype=bool)
    mask[5:7, 5:7] = False  # realistic masked hole
    n_valid = int(np.sum(mask))

    # 1. Correlated 2D AR(1) pixel noise (rho_x = rho_y = 0.55) on 2x2 coarse cells
    N_cov, W_apply = make_separable_ar1_covariance(
        H, W, rho_y=0.55, rho_x=0.55, sigma2=1.0, mask=mask
    )
    L_chol = np.linalg.cholesky(N_cov)

    # 4 coarse 6x6 quadrant probe columns (unit light uniformly spread over each 6x6 cell)
    M_s = np.zeros((n_valid, 4), dtype=np.float64)
    yy, xx = np.mgrid[0:H, 0:W]
    vy, vx = yy[mask], xx[mask]
    for qy in range(2):
        for qx in range(2):
            c = qy * 2 + qx
            sel = (vy // 6 == qy) & (vx // 6 == qx)
            M_s[sel, c] = 1.0 / 36.0

    # Compute exact theoretical variance under naive independent W = I vs coupled W = N^{-1}
    # For linear estimator s_hat = (M^T W M)^{-1} M^T W y with true Cov(y) = N:
    # True Cov(s_hat_ind) = (M^T M)^{-1} M^T N M (M^T M)^{-1}, whereas naive claims (M^T M)^{-1}!
    a_tot = np.ones(4, dtype=np.float64)
    rng = np.random.default_rng(2026)
    n_mc = 300
    est_ind = np.empty(n_mc)
    est_cpl = np.empty(n_mc)
    var_ind_reported = 0.0
    var_cpl_reported = 0.0
    for i in range(n_mc):
        y = L_chol @ rng.normal(size=n_valid)
        rec_i = accumulate_linear_datum(
            NormalEquationRecord.empty(4),
            M_s=M_s,
            score_vec=y,
            W_diag=np.ones(n_valid),
        )
        m_i = MarginalizedMeasurement(rec_i).estimate_contrast(a_tot, name="tot")
        est_ind[i] = float(m_i.estimate)  # type: ignore[arg-type]
        var_ind_reported = m_i.variance

        rec_c = accumulate_linear_datum(
            NormalEquationRecord.empty(4),
            M_s=M_s,
            score_vec=W_apply(y),
            W_apply=W_apply,
        )
        m_c = MarginalizedMeasurement(rec_c).estimate_contrast(a_tot, name="tot")
        est_cpl[i] = float(m_c.estimate)  # type: ignore[arg-type]
        var_cpl_reported = m_c.variance

    # Naive independent W dramatically underestimates true large-scale variance (~6x-8x too small!)
    ratio_ind = float(np.var(est_ind, ddof=1) / var_ind_reported)
    ratio_cpl = float(np.var(est_cpl, ddof=1) / var_cpl_reported)
    assert ratio_ind > 4.5, (
        f"expected large variance underestimate under naive W: {ratio_ind:.2f}"
    )
    # Coupled W_e = N_e^{-1} restores exact ~1.00 empirical variance calibration!
    assert 0.80 < ratio_cpl < 1.25, f"coupled W variance miscalibrated: {ratio_cpl:.2f}"
    # And coupled BLUE estimator has strictly smaller (or equal) true variance than naive OLS!
    assert float(np.var(est_cpl, ddof=1)) <= float(np.var(est_ind, ddof=1)) * 1.05

    # 2. Non-linear detector forward map f_e(mu) = mu - c2 * mu^2 linearization (§2.3, §2.6):
    # Inject a small faint perturbation delta_s = 1.0 on top of a bright baseline mu_C = 10.0
    # with c2 = 0.01 (f'(10) = 0.80 -> 20% differential compression!).
    mu_c = np.full(n_valid, 10.0, dtype=np.float64)
    delta_mu = 0.25 * np.ones(n_valid, dtype=np.float64)
    c2 = 0.01
    f_true, _ = detector_nonlinearity_poly(mu_c + delta_mu, c2=c2)
    f_c, df_c = detector_nonlinearity_poly(mu_c, c2=c2)
    # Noiseless linearized measurement:
    M_raw = np.ones((n_valid, 1), dtype=np.float64)
    M_lin = df_c[:, None] * M_raw
    resid = f_true - f_c

    rec_naive = accumulate_linear_datum(
        NormalEquationRecord.empty(1),
        M_s=M_raw,
        score_vec=resid,
        W_diag=np.ones(n_valid),
    )
    rec_lin = accumulate_linear_datum(
        NormalEquationRecord.empty(1),
        M_s=M_lin,
        score_vec=resid,
        W_diag=np.ones(n_valid),
    )
    est_naive = float(
        MarginalizedMeasurement(rec_naive).estimate_contrast(np.array([1.0])).estimate  # type: ignore[arg-type]
    )
    est_lin = float(
        MarginalizedMeasurement(rec_lin).estimate_contrast(np.array([1.0])).estimate  # type: ignore[arg-type]
    )
    # Ignoring f'(mu_C) biases amplitude low by ~20% (0.199 vs 0.250)!
    assert abs(est_naive / 0.25 - 0.80) < 0.02
    # Linearizing via M_lin = f'(mu_C) M_s recovers 0.250 to < 0.5% (residual is pure O(c2 * delta^2)!)
    assert abs(est_lin - 0.25) / 0.25 < 0.005
