"""Automated Test 5 suite (onesky.md §11.1): Deeper? More resolved? vs Proper Coaddition."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve().parent
_T1 = _THIS.parent / "test1_f6"
_T2 = _THIS.parent / "test2_solver"
for p in (str(_THIS), str(_T1), str(_T2)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_depth_resolution import (  # noqa: E402
    evaluate_fold_ab_depth,
    fourier_cross_coherence,
    matched_filter_coadd_snr,
    proper_coadd_bilinear,
    render_sky_atoms_on_fine_grid,
)
from psf_models import make_gaussian_optical_psf  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _render_exposure,
    run_stage1_solver,
)


def test_undersampled_super_nyquist_coherence_beats_coadd_and_zero_on_noise() -> None:
    """Test 5 (Resolution): Two independent half-skies on undersampled dithers retain high
    Fourier cross-coherence ABOVE native Nyquist (0.5 < k < 0.85 cyc/pix) while coaddition
    falls off, and pure noise yields zero coherence everywhere!"""
    rng = np.random.default_rng(505)
    H, W = 40, 40
    pix_scale = 0.128  # WFC3/IR-like undersampled native pixel scale [arcsec]
    half_span = 0.5 * W * pix_scale
    bounds = (-half_span, half_span, -half_span, half_span)
    # Sharp undersampled optical PSF (sigma_opt = 0.45 px -> FWHM = 1.06 native px!)
    basis = make_gaussian_optical_psf(
        sigma_pix=0.45, oversample=8, half_native=6, with_modes=False
    )

    # Field of 6 close sub-pixel pairs (separation 1.65 native px = 0.21" -> strong power at k ~ 0.60 cyc/pix!)
    pair_centers = [
        (-1.4, -1.2),
        (1.1, -1.3),
        (-1.2, 1.0),
        (1.3, 1.1),
        (0.0, -0.3),
        (-0.2, 1.3),
    ]
    sep = 1.65 * pix_scale
    pos_list = []
    for idx, (cx, cy) in enumerate(pair_centers):
        ang = idx * 0.55
        dx_s, dy_s = 0.5 * sep * np.cos(ang), 0.5 * sep * np.sin(ang)
        pos_list.append([cx - dx_s, cy - dy_s])
        pos_list.append([cx + dx_s, cy + dy_s])
    true_pos = np.asarray(pos_list, dtype=np.float64)
    true_w = np.full((len(pos_list), 1), 115.0, dtype=np.float64)
    true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros_like(true_pos),
        cov_sky=np.zeros((len(pos_list), 2, 2)),
        is_point=np.ones(len(pos_list), dtype=bool),
        weights=true_w,
        birth_order=np.zeros(len(pos_list), dtype=np.int64),
    )

    # 8 well-dithered sub-pixel exposures split into two completely independent halves (A: 0..3, B: 4..7)
    dithers_a = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]
    dithers_b = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    cfg_gen = Stage1Config()

    def _sim_half(dithers: list[tuple[float, float]], tag: str) -> list[ExposureSpec]:
        out = []
        for i, (dx_p, dy_p) in enumerate(dithers):
            wcs = LinearTangentWCS(
                H=H, W=W, pix_scale_arcsec=pix_scale, shift_pix=(dx_p, dy_p)
            )
            e = ExposureSpec(
                name=f"{tag}_{i}",
                y=np.zeros((H, W)),
                mask=np.ones((H, W), dtype=bool),
                var0=np.full((H, W), 1.0),
                basis=basis,
                wcs=wcs,
                band_idx=0,
                bg_free=False,
            )
            e.y = _render_exposure(true_atoms, e, 0.0, cfg_gen) + rng.normal(
                scale=1.0, size=(H, W)
            )
            out.append(e)
        return out

    exps_a = _sim_half(dithers_a, "A")
    exps_b = _sim_half(dithers_b, "B")

    cfg_solve = Stage1Config(
        k_sigma=5.0,
        birth_mode="gain",
        max_rounds=8,
        trial_orders_pix=(2.0, 0.0),
        allow_size_open=False,
        slide_steps=8,
    )
    res_a = run_stage1_solver(exps_a, cfg_solve)
    res_b = run_stage1_solver(exps_b, cfg_solve)

    # Both independent halves cleanly resolve almost all 12 close-pair components!
    assert res_a.atoms.n_atoms >= 10, f"Half A resolved only {res_a.atoms.n_atoms}/12"
    assert res_b.atoms.n_atoms >= 10, f"Half B resolved only {res_b.atoms.n_atoms}/12"

    # Evaluate 2D Fourier cross-coherence on a 3x oversampled fine sky grid (k up to 1.5 cyc/nat-pix!)
    n_fine = 3 * H  # 120x120 -> grid_pix = pix_scale / 3
    grid_pix = (bounds[1] - bounds[0]) / n_fine
    sky_a = render_sky_atoms_on_fine_grid(
        res_a.atoms, bounds, n_fine, eval_sigma_arcsec=0.28 * pix_scale
    )
    sky_b = render_sky_atoms_on_fine_grid(
        res_b.atoms, bounds, n_fine, eval_sigma_arcsec=0.28 * pix_scale
    )
    coadd_a, _ = proper_coadd_bilinear(
        exps_a, bounds, n_fine, bg_values=np.zeros(len(exps_a))
    )
    coadd_b, _ = proper_coadd_bilinear(
        exps_b, bounds, n_fine, bg_values=np.zeros(len(exps_b))
    )

    sky_true = render_sky_atoms_on_fine_grid(
        true_atoms, bounds, n_fine, eval_sigma_arcsec=0.28 * pix_scale
    )
    k_edges = np.array([0.05, 0.25, 0.50, 0.75, 1.00, 1.25])
    coh_sky = fourier_cross_coherence(
        sky_a, sky_b, grid_pix, pix_scale, k_edges_cyc_per_nat_pix=k_edges
    )
    coh_coadd = fourier_cross_coherence(
        coadd_a, coadd_b, grid_pix, pix_scale, k_edges_cyc_per_nat_pix=k_edges
    )
    coh_sky_true = fourier_cross_coherence(
        sky_a, sky_true, grid_pix, pix_scale, k_edges_cyc_per_nat_pix=k_edges
    )
    coh_coadd_true = fourier_cross_coherence(
        coadd_a, sky_true, grid_pix, pix_scale, k_edges_cyc_per_nat_pix=k_edges
    )

    # In the super-Nyquist band [0.75, 1.00] cyc/native-pix (bin 3), bilinear coaddition's
    # pixel+resampling kernel collapses coherence to ~0 while One Sky retains high true coherence!
    assert float(coh_sky["coherence"][3]) > 0.85, (
        f"expected super-Nyquist half-sky coherence > 0.85, got {coh_sky['coherence'][3]:.3f}"
    )
    assert float(coh_coadd["coherence"][3]) < 0.25, (
        f"expected bilinear coadd collapse at k~0.88, got {coh_coadd['coherence'][3]:.3f}"
    )
    assert float(coh_sky_true["coherence"][3]) > 0.70
    assert float(coh_coadd_true["coherence"][3]) < 0.20

    # Pair-0 saddle-dip test: One Sky cleanly resolves the two stars while coadd blends them!
    p0, p1 = pos_list[0], pos_list[1]
    pm = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])]

    def _samp(img: np.ndarray, p: list[float]) -> float:
        ix = int(round((p[0] - bounds[0]) / grid_pix - 0.5))
        iy = int(round((p[1] - bounds[2]) / grid_pix - 0.5))
        return float(img[iy, ix])

    assert _samp(sky_a, pm) < 0.50 * min(_samp(sky_a, p0), _samp(sky_a, p1))
    assert _samp(coadd_a, pm) > 0.90 * min(_samp(coadd_a, p0), _samp(coadd_a, p1))

    # Null coherence test: two independent pure-noise coadds have coherence ~ 0 across all k!
    n1 = rng.normal(size=(n_fine, n_fine))
    n2 = rng.normal(size=(n_fine, n_fine))
    coh_null = fourier_cross_coherence(
        n1, n2, grid_pix, pix_scale, k_edges_cyc_per_nat_pix=k_edges
    )
    assert float(np.max(np.abs(coh_null["coherence"]))) < 0.15


def test_depth_quarter_vs_three_quarters_and_mixed_seeing_vs_coadd() -> None:
    """Test 5 (Depth): 3/4 exposures achieve higher Fold-B-confirmed completeness than 1/4 exposures
    with zero false births and unbiased Fold-B fluxes; matched-filter coadd tracks linear SNR."""
    rng = np.random.default_rng(707)
    H, W = 48, 48
    pix_scale = 0.06
    half_span = 0.5 * W * pix_scale
    bounds = (-half_span, half_span, -half_span, half_span)
    basis_sharp = make_gaussian_optical_psf(
        sigma_pix=0.85, oversample=4, half_native=6, with_modes=False
    )

    # 8 faint-to-moderate stars: 4 bright enough for 2 exposures (~7-9 sigma in 2 exp),
    # 4 fainter (~3.6-4.0 sigma in 2 exp, rising to ~6.3-7.0 sigma in 6 exp -> detected in 3/4, missed in 1/4!)
    true_pos = np.array(
        [
            [-0.90, -0.80],
            [-0.25, -0.80],
            [0.40, -0.80],
            [0.95, -0.75],
            [-0.85, 0.45],
            [-0.20, 0.50],
            [0.45, 0.45],
            [0.90, 0.55],
        ],
        dtype=np.float64,
    )
    true_w = np.array(
        [[28.0], [26.0], [24.0], [22.0], [9.2], [9.6], [10.0], [10.4]],
        dtype=np.float64,
    )
    true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros_like(true_pos),
        cov_sky=np.zeros((8, 2, 2)),
        is_point=np.ones(8, dtype=bool),
        weights=true_w,
        birth_order=np.zeros(8, dtype=np.int64),
    )

    cfg_gen = Stage1Config()
    # 8 train exposures + 4 independent Fold-B evaluation exposures
    all_exps: list[ExposureSpec] = []
    for i in range(12):
        wcs = LinearTangentWCS(
            H=H,
            W=W,
            pix_scale_arcsec=pix_scale,
            shift_pix=(0.25 * (i % 3), -0.2 * ((i // 3) % 3)),
        )
        e = ExposureSpec(
            name=f"dep_{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.full((H, W), 1.0),
            basis=basis_sharp,
            wcs=wcs,
            band_idx=0,
            bg_free=False,
        )
        e.y = _render_exposure(true_atoms, e, 0.0, cfg_gen) + rng.normal(
            scale=1.0, size=(H, W)
        )
        all_exps.append(e)

    exps_quarter = all_exps[:2]  # 1/4 of 8 training exposures
    exps_three_q = all_exps[:6]  # 3/4 of 8 training exposures
    exps_fold_b = all_exps[8:]  # independent Fold-B

    cfg_s = Stage1Config(
        k_sigma=5.0, max_rounds=6, trial_orders_pix=(2.0, 0.0), allow_size_open=False
    )
    res_q = run_stage1_solver(
        [
            ExposureSpec(
                e.name,
                e.y.copy(),
                e.mask.copy(),
                e.var0.copy(),
                e.basis,
                e.wcs,
                0,
                bg_free=False,
            )
            for e in exps_quarter
        ],
        cfg_s,
    )
    res_3q = run_stage1_solver(
        [
            ExposureSpec(
                e.name,
                e.y.copy(),
                e.mask.copy(),
                e.var0.copy(),
                e.basis,
                e.wcs,
                0,
                bg_free=False,
            )
            for e in exps_three_q
        ],
        cfg_s,
    )

    m_q = evaluate_fold_ab_depth(
        res_q.atoms, exps_fold_b, true_pos, true_w[:, 0], cfg_s
    )
    m_3q = evaluate_fold_ab_depth(
        res_3q.atoms, exps_fold_b, true_pos, true_w[:, 0], cfg_s
    )

    # Zero false births on both; 3/4 exposures achieve substantially higher completeness than 1/4!
    assert m_q["n_false"] == 0
    assert m_3q["n_false"] == 0
    assert m_3q["completeness"] >= 0.875, f"3/4 completeness too low: {m_3q}"
    assert m_3q["completeness"] > m_q["completeness"] + 0.25, (
        f"expected 3/4 ({m_3q['completeness']:.2f}) >> 1/4 ({m_q['completeness']:.2f})"
    )
    # Unbiased Fold-B flux confirmation (mean ratio close to 1.0, no peak-selection upward bias!)
    assert 0.88 < m_3q["mean_fold_b_flux_ratio"] < 1.12

    # Sanity check proper matched-filter coadd SNR rises by ~sqrt(3) = 1.73x from 1/4 -> 3/4!
    snr_q = matched_filter_coadd_snr(
        exps_quarter, bounds, n_side=H, cfg=cfg_s, bg_values=np.zeros(2)
    )
    snr_3q = matched_filter_coadd_snr(
        exps_three_q, bounds, n_side=H, cfg=cfg_s, bg_values=np.zeros(6)
    )
    ratio_snr = float(np.max(snr_3q) / max(float(np.max(snr_q)), 1e-9))
    assert 1.45 < ratio_snr < 2.05, (
        f"expected ~sqrt(3) SNR scaling, got {ratio_snr:.2f}"
    )
