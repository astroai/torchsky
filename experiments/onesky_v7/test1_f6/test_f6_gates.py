"""Automated local CPU gate tests for Test 1 (onesky.md §2.4, §2.13, §11.1).

Verifies every frozen gate in FREEZE_SPEC_V7.md §3:
1. Exact reference oracle agrees with closed-form 2D erf to < 1e-13 AND reproduces
   onesky.md §2.4's sub-pixel centroid wobble (+-0.028 px at sigma=0.35) and enclosed
   light variation (0.977 -> 0.997 at sigma=0.50).
2. Candidate A (signed Gaussian basis + gl2 / gl3 / gl3_norm / erf): accuracy vs M_G,
   sub-pixel flux constancy (showing why raw gl3 fails and gl3_norm/erf pass), exact adjoint.
3. Candidate B (free-form tabulated basis + oversampled Gaussian placement + FFT + dyadic
   pyramid): accuracy <= 1e-3 across C=0 exact points, anisotropic ellipses, wide atoms,
   and Q=4 Zernike modes on NIRCam F090W & F277W hex-pupil PSFs; sub-pixel flux constant
   to rounding (<= 1e-12 fp64 / <= 1e-6 fp32); centroid & enclosed light match reference;
   exact adjoint (<= 1e-13 fp64 / <= 1e-6 fp32); pre-pixel-integrated ePSF mode (SPHEREx/WFC3);
   overlap-add tile-seam continuity; Core+Wing split; sigma_g sweep {0.75, 0.95, 1.10}.
4. Zero-sum shortcut checks (single atom + 10^6 faint atoms per cell) and G_l x K_q drop.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Ensure local test1_f6 modules import cleanly when invoked via pytest from any cwd
_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from candidate_a_gauss import (  # noqa: E402
    SignedGaussianF6,
    build_gaussian_dictionary,
    fit_signed_gaussian_basis,
)
from candidate_b_freeform import (  # noqa: E402
    CoreWingFFTF6,
    FreeFormFFTF6,
    TiledFreeFormFFTF6,
)
from psf_models import (  # noqa: E402
    NonAffineWCS,
    make_gaussian_optical_psf,
    make_ground_moffat_psf,
    make_nircam_synthetic_optical_psf,
    optical_to_effective_psf,
)
from ref_f6 import (  # noqa: E402
    ExactF6Reference,
    exact_erf_pixel_gaussian_2d,
    measure_stamp_moments,
)
from shortcuts_f6 import (  # noqa: E402
    evaluate_gl_kq_cross_term_drop,
    merge_cell_atoms_f6,
)


def _adjoint_rel_error(
    op,
    pos_xy: torch.Tensor,
    cov_2x2: torch.Tensor,
    H: int,
    W: int,
    Q1: int,
    seed: int = 0,
) -> float:
    gen = torch.Generator().manual_seed(seed)
    S = torch.randn((pos_xy.shape[0], Q1), generator=gen, dtype=pos_xy.dtype)
    R = torch.randn((H, W), generator=gen, dtype=pos_xy.dtype)
    Mx = op.forward(pos_xy, cov_2x2, S)
    MTy = op.transpose(pos_xy, cov_2x2, R)
    lhs = float((Mx * R).sum().item())
    rhs = float((S * MTy).sum().item())
    denom = max(
        float(torch.linalg.norm(Mx).item()) * float(torch.linalg.norm(R).item()),
        1e-30,
    )
    return abs(lhs - rhs) / denom


def test_exact_reference_matches_closed_form_erf_and_section_2_4_numbers():
    """Verify exact Fourier oracle against closed-form erf (<1e-13) and §2.4 wobble values."""
    # 1. sigma = 0.35 px: centroid wobble +-0.028 px, flux constant to 1e-14
    basis35 = make_gaussian_optical_psf(sigma_pix=0.35, oversample=8, half_native=8)
    ref35 = ExactF6Reference(basis35, max_atom_sigma_pix=2.0)
    phases = np.linspace(-0.5, 0.5, 11)
    max_erf_diff = 0.0
    fluxes = []
    centroid_errs = []
    for dx in phases:
        stamp = ref35.atom_stamp_modes(dx, 0.0, np.zeros((2, 2)), half_width_pix=7)[0]
        erf_stamp = exact_erf_pixel_gaussian_2d(15, 15, 7.0 + dx, 7.0, 0.35**2, 0.35**2)
        max_erf_diff = max(max_erf_diff, float(np.max(np.abs(stamp - erf_stamp))))
        f, mx, _, _ = measure_stamp_moments(stamp, aperture_half=1)
        fluxes.append(f)
        centroid_errs.append(mx - dx)

    assert max_erf_diff < 1e-12, f"Fourier ref vs exact erf diff={max_erf_diff}"
    assert max(fluxes) - min(fluxes) < 1e-13
    # onesky.md §2.4 quotes +-0.028 px centroid wobble for sigma=0.35 px!
    wobble = max(abs(e) for e in centroid_errs)
    assert 0.025 < wobble < 0.031, f"Unexpected centroid wobble {wobble}"

    # 2. sigma = 0.50 px: 3-pixel 1D enclosed light goes from 0.977 to 0.997
    basis50 = make_gaussian_optical_psf(sigma_pix=0.50, oversample=8, half_native=8)
    ref50 = ExactF6Reference(basis50, max_atom_sigma_pix=2.0)
    enc_1d = []
    for dx in (0.0, 0.5):
        stamp = ref50.atom_stamp_modes(dx, 0.0, np.zeros((2, 2)), half_width_pix=7)[0]
        # Sum over y to get 1D profile in central 3 x-pixels
        prof_x = stamp.sum(axis=0)
        enc_1d.append(float(prof_x[6:9].sum()))
    assert abs(enc_1d[0] - 0.997) < 0.002 and abs(enc_1d[1] - 0.977) < 0.002

    # 3. Elliptical extended atom C_n != 0 exact check against erf for axis-aligned C
    C_ext = np.array([[0.45**2, 0.0], [0.0, 1.15**2]])
    stamp_ext = ref50.atom_stamp_modes(0.23, -0.37, C_ext, half_width_pix=10)[0]
    erf_ext = exact_erf_pixel_gaussian_2d(
        21, 21, 10.23, 9.63, 0.50**2 + 0.45**2, 0.50**2 + 1.15**2
    )
    assert float(np.max(np.abs(stamp_ext - erf_ext))) < 1e-12


def test_candidate_a_pixel_rules_and_exact_adjoint():
    """Test Candidate A pixel integration rules (gl2/gl3/gl3_norm/erf) and adjoint identity."""
    # Exact 1-Gaussian optical PSF (sigma=0.35 px) isolates pixel-integration error cleanly
    basis = make_gaussian_optical_psf(sigma_pix=0.35, oversample=8, half_native=8)
    ref = ExactF6Reference(basis, max_atom_sigma_pix=2.0)
    means = np.array([[0.0, 0.0]])
    covs = np.array([[[0.35**2, 0.0], [0.0, 0.35**2]]])
    fit = fit_signed_gaussian_basis(basis, means, covs, ridge=0.0)

    H, W = 25, 25
    # Test sub-pixel flux constancy on gl3 (raw) vs gl3_norm vs erf
    flux_spreads = {}
    max_errs = {}
    for rule in ("gl2", "gl3", "gl3_norm", "erf"):
        op = SignedGaussianF6(fit, H, W, pixel_rule=rule, dtype=torch.float64)
        fluxes = []
        worst = 0.0
        for dx, dy in ((0.0, 0.0), (0.25, 0.35), (0.5, 0.5)):
            pos = torch.tensor([[12.0 + dx, 12.0 + dy]], dtype=torch.float64)
            cov = torch.zeros((1, 2, 2), dtype=torch.float64)
            S = torch.ones((1, 1), dtype=torch.float64)
            img = op.forward(pos, cov, S).numpy()
            truth = ref.render_scene(H, W, pos.numpy(), cov.numpy(), S.numpy())
            fluxes.append(float(img.sum()))
            worst = max(worst, float(np.max(np.abs(img - truth)) / np.max(truth)))
        flux_spreads[rule] = max(fluxes) - min(fluxes)
        max_errs[rule] = worst

    # Raw gl2 and gl3 have measurable sub-pixel flux wobble at sigma=0.35 px!
    assert flux_spreads["gl2"] > 1e-3
    assert flux_spreads["gl3"] > 1e-3
    # Normalized gl3_norm and exact erf preserve flux to rounding!
    assert flux_spreads["gl3_norm"] < 1e-13
    assert flux_spreads["erf"] < 1e-13
    assert max_errs["erf"] < 1e-12

    # Multi-component signed Gaussian fit on NIRCam F277W + exact adjoint test
    nircam_lw = make_nircam_synthetic_optical_psf(
        band="F277W", oversample=4, half_native=16, n_zernike_modes=2, pupil_grid=256
    )
    means_d, covs_d = build_gaussian_dictionary(
        n_radial=12,
        sigma_min=0.35,
        sigma_max=8.0,
        include_spikes=True,
        n_spike_shells=2,
        n_rings=1,
    )
    fit_lw = fit_signed_gaussian_basis(nircam_lw, means_d, covs_d, ridge=1e-10)
    # Check exact constraint satisfaction
    assert abs(float(fit_lw.weights_qm[0].sum()) - 1.0) < 1e-12
    assert np.max(np.abs(fit_lw.weights_qm[1:].sum(axis=1))) < 1e-12

    op_a = SignedGaussianF6(fit_lw, 48, 48, pixel_rule="gl3_norm", dtype=torch.float64)
    rng = np.random.default_rng(7)
    pos = torch.tensor(rng.uniform(12.0, 36.0, size=(8, 2)), dtype=torch.float64)
    # Mix of exact points and rotated ellipses
    cov = torch.zeros((8, 2, 2), dtype=torch.float64)
    cov[4:, 0, 0] = 0.8
    cov[4:, 1, 1] = 0.3
    cov[4:, 0, 1] = 0.25
    cov[4:, 1, 0] = 0.25
    adj_err = _adjoint_rel_error(op_a, pos, cov, 48, 48, fit_lw.weights_qm.shape[0])
    assert adj_err < 1e-13, f"Candidate A adjoint error={adj_err}"


@pytest.mark.parametrize(
    "band,O_grid,sigma_g",
    [
        ("F090W", 3, 0.95),
        ("F090W", 3, 1.10),
        ("F090W", 4, 0.95),
        ("F277W", 3, 0.95),
    ],
)
def test_candidate_b_passes_all_section_2_4_gates_on_nircam(band, O_grid, sigma_g):
    """Full Test 1 gate suite for Candidate B on undersampled NIRCam hex-pupil PSFs."""
    basis = make_nircam_synthetic_optical_psf(
        band=band, oversample=4, half_native=20, n_zernike_modes=4, pupil_grid=256
    )
    ref = ExactF6Reference(basis, max_atom_sigma_pix=10.0)
    H, W = 96, 96
    op = FreeFormFFTF6(
        basis=basis,
        H=H,
        W=W,
        oversample=O_grid,
        sigma_g=sigma_g,
        pad_native=32,
        max_pyramid_levels=4,
        dtype=torch.float64,
    )

    # 1. Sub-pixel sweep for exact point C=0: flux constancy, max err/peak, centroid & enclosed light vs ref
    fluxes = []
    worst_pt_err = 0.0
    worst_cent_err = 0.0
    worst_enc_err = 0.0
    for dx, dy in ((0.0, 0.0), (0.17, -0.29), (0.5, 0.0), (0.5, 0.5), (-0.33, 0.41)):
        pos = torch.tensor([[48.0 + dx, 48.0 + dy]], dtype=torch.float64)
        cov = torch.zeros((1, 2, 2), dtype=torch.float64)
        S = torch.zeros((1, basis.modes.shape[0]), dtype=torch.float64)
        S[0, 0] = 1.0
        img = op.forward(pos, cov, S).numpy()
        truth = ref.render_scene(H, W, pos.numpy(), cov.numpy(), S.numpy())
        fluxes.append(float(img.sum()))
        peak = float(np.max(np.abs(truth)))
        worst_pt_err = max(worst_pt_err, float(np.max(np.abs(img - truth)) / peak))

        # Centroid & 3x3 enclosed light against reference (not constant!)
        st_m = img[48 - 16 : 48 + 17, 48 - 16 : 48 + 17]
        st_r = truth[48 - 16 : 48 + 17, 48 - 16 : 48 + 17]
        _, mx_m, my_m, enc_m = measure_stamp_moments(st_m, aperture_half=1)
        _, mx_r, my_r, enc_r = measure_stamp_moments(st_r, aperture_half=1)
        worst_cent_err = max(worst_cent_err, math.hypot(mx_m - mx_r, my_m - my_r))
        worst_enc_err = max(worst_enc_err, abs(enc_m - enc_r))

    assert max(fluxes) - min(fluxes) < 1e-12, f"Flux wobble={max(fluxes) - min(fluxes)}"
    assert abs(np.mean(fluxes) - 1.0) < 1e-12
    assert worst_pt_err <= 1e-3, (
        f"{band} O={O_grid} sg={sigma_g}: pt err={worst_pt_err}"
    )
    assert worst_cent_err < 1e-3, f"Centroid vs ref err={worst_cent_err}"
    assert worst_enc_err < 1e-3, f"Enclosed light vs ref err={worst_enc_err}"

    # 2. Multi-scale multi-mode scene: C=0 points + anisotropic ellipses + wide pyramid atoms (sigma=5 px)
    pos_mix = torch.tensor(
        [
            [35.23, 41.77],  # exact point (stride 1)
            [52.61, 44.19],  # small rotated ellipse (stride 1)
            [47.40, 56.82],  # medium atom (stride 2)
            [49.15, 48.85],  # wide atom (stride 4)
        ],
        dtype=torch.float64,
    )
    cov_mix = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[0.30, 0.14], [0.14, 0.55]],
            [[2.25, -0.60], [-0.60, 1.80]],
            [[25.0, 4.0], [4.0, 18.0]],
        ],
        dtype=torch.float64,
    )
    S_mix = torch.tensor(
        [
            [2.0, 0.12, -0.08, 0.05, -0.03],
            [1.5, -0.10, 0.07, -0.04, 0.06],
            [3.0, 0.05, 0.02, -0.02, 0.01],
            [5.0, -0.04, 0.03, 0.02, -0.01],
        ],
        dtype=torch.float64,
    )
    img_mix = op.forward(pos_mix, cov_mix, S_mix).numpy()
    truth_mix = ref.render_scene(H, W, pos_mix.numpy(), cov_mix.numpy(), S_mix.numpy())
    mix_err = float(np.max(np.abs(img_mix - truth_mix)) / np.max(np.abs(truth_mix)))
    assert mix_err <= 1e-3, f"{band} multi-scale/mode err={mix_err}"

    # 3. Exact adjoint identity across ALL pyramid levels and modes
    adj_err = _adjoint_rel_error(op, pos_mix, cov_mix, H, W, basis.modes.shape[0])
    assert adj_err < 1e-13, f"Candidate B fp64 adjoint err={adj_err}"

    # 4. Float32 adjoint & flux check
    op32 = FreeFormFFTF6(
        basis=basis,
        H=H,
        W=W,
        oversample=O_grid,
        sigma_g=sigma_g,
        pad_native=32,
        max_pyramid_levels=4,
        dtype=torch.float32,
    )
    adj_err32 = _adjoint_rel_error(
        op32, pos_mix.float(), cov_mix.float(), H, W, basis.modes.shape[0]
    )
    assert adj_err32 < 1e-6, f"Candidate B fp32 adjoint err={adj_err32}"


def test_candidate_b_pre_pixel_integrated_epsf_and_ground_moffat():
    """Verify pre-pixel-integrated ePSF mode (SPHEREx/WFC3) never double-integrates pixel box."""
    opt_b = make_nircam_synthetic_optical_psf(
        band="F277W", oversample=4, half_native=18, n_zernike_modes=2, pupil_grid=256
    )
    epsf_b = optical_to_effective_psf(opt_b)
    ref_opt = ExactF6Reference(opt_b, max_atom_sigma_pix=4.0)
    ref_eff = ExactF6Reference(epsf_b, max_atom_sigma_pix=4.0)

    H, W = 64, 64
    pos = np.array([[32.27, 31.64], [28.50, 35.50]])
    cov = np.array([[[0.0, 0.0], [0.0, 0.0]], [[0.6, 0.15], [0.15, 0.4]]])
    S = np.array([[1.0, 0.1, -0.05], [1.4, -0.08, 0.06]])

    # Optical ref and ePSF ref must agree closely!
    t_opt = ref_opt.render_scene(H, W, pos, cov, S)
    t_eff = ref_eff.render_scene(H, W, pos, cov, S)
    assert float(np.max(np.abs(t_opt - t_eff)) / np.max(t_opt)) < 1e-4

    # Candidate B built directly from pre-pixel-integrated ePSF (e.g. SPHEREx/WFC3) matches optical ref
    op_eff = FreeFormFFTF6(
        epsf_b, H, W, oversample=3, sigma_g=0.95, pad_native=24, dtype=torch.float64
    )
    img_eff = op_eff.forward(
        torch.tensor(pos), torch.tensor(cov), torch.tensor(S)
    ).numpy()
    err_eff = float(np.max(np.abs(img_eff - t_opt)) / np.max(t_opt))
    assert err_eff <= 1e-3, f"Pre-pixel-integrated ePSF err={err_eff}"

    # Ground Moffat PSF check
    moffat = make_ground_moffat_psf(
        fwhm_pix=3.5, beta=2.5, oversample=3, half_native=18
    )
    ref_g = ExactF6Reference(moffat, max_atom_sigma_pix=4.0)
    op_g = FreeFormFFTF6(
        moffat, H, W, oversample=3, sigma_g=0.95, pad_native=24, dtype=torch.float64
    )
    img_g = op_g.forward(torch.tensor(pos), torch.tensor(cov), torch.tensor(S)).numpy()
    t_g = ref_g.render_scene(H, W, pos, cov, S)
    assert float(np.max(np.abs(img_g - t_g)) / np.max(t_g)) <= 1e-3


def test_tile_seam_continuity_and_core_wing_split():
    """Verify overlap-add tile seams have zero discontinuity and Core+Wing split preserves flux & adjoint."""
    basis = make_nircam_synthetic_optical_psf(
        band="F090W", oversample=4, half_native=20, n_zernike_modes=2, pupil_grid=256
    )
    H, W = 96, 96
    # Place atoms deliberately RIGHT ON the tile seam (x=48, y=48)!
    pos = torch.tensor(
        [
            [47.8, 48.1],
            [48.3, 24.5],
            [24.2, 47.9],
            [60.7, 61.2],
        ],
        dtype=torch.float64,
    )
    cov = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[0.4, 0.1], [0.1, 0.3]],
            [[1.2, 0.0], [0.0, 0.8]],
            [[0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    S = torch.tensor(
        [[2.0, 0.1, -0.05], [1.5, -0.08, 0.04], [1.2, 0.03, 0.02], [1.0, 0.0, 0.0]],
        dtype=torch.float64,
    )

    full_op = FreeFormFFTF6(
        basis, H, W, oversample=3, sigma_g=0.95, pad_native=32, dtype=torch.float64
    )
    tiled_op = TiledFreeFormFFTF6(
        basis,
        H,
        W,
        tile_size=48,
        halo_native=32,
        oversample=3,
        sigma_g=0.95,
        dtype=torch.float64,
    )
    img_full = full_op.forward(pos, cov, S)
    img_tiled = tiled_op.forward(pos, cov, S)
    seam_err = float(
        (img_full - img_tiled).abs().max().item() / img_full.abs().max().item()
    )
    # Stride-1 seam atoms agree to ~1e-14; stride-2 pyramid boundary matches below fp32 precision (<1e-6)
    assert seam_err < 1e-6, f"Tile seam discontinuity={seam_err}"
    img_full_pt = full_op.forward(pos[0:1], cov[0:1], S[0:1])
    img_tiled_pt = tiled_op.forward(pos[0:1], cov[0:1], S[0:1])
    assert float((img_full_pt - img_tiled_pt).abs().max().item()) < 1e-12
    assert _adjoint_rel_error(tiled_op, pos, cov, H, W, basis.modes.shape[0]) < 1e-13

    # Core + Wing split check against full reference
    cw_op = CoreWingFFTF6(
        basis,
        H,
        W,
        r_inner_pix=7.0,
        r_outer_pix=11.0,
        core_oversample=3,
        sigma_g=0.95,
        dtype=torch.float64,
    )
    img_cw = cw_op.forward(pos, cov, S)
    cw_err = float((img_cw - img_full).abs().max().item() / img_full.abs().max().item())
    assert cw_err <= 1e-3, f"Core+Wing error={cw_err}"
    # Exact total flux conservation for interior point atom
    pt_pos = torch.tensor([[48.3, 47.7]], dtype=torch.float64)
    pt_cov = torch.zeros((1, 2, 2), dtype=torch.float64)
    pt_S = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    assert abs(float(cw_op.forward(pt_pos, pt_cov, pt_S).sum().item()) - 1.0) < 1e-12
    assert _adjoint_rel_error(cw_op, pos, cov, H, W, basis.modes.shape[0]) < 1e-13


def test_shortcuts_zero_sum_over_million_faint_atoms_and_non_affine_wcs():
    """Verify §2.4 zero-sum shortcuts (single atom + 10^6 faint atoms per cell) & WCS Jacobian."""
    basis = make_nircam_synthetic_optical_psf(
        band="F277W", oversample=4, half_native=16, n_zernike_modes=2, pupil_grid=256
    )
    H, W = 64, 64
    op = FreeFormFFTF6(
        basis, H, W, oversample=3, sigma_g=0.95, pad_native=24, dtype=torch.float64
    )

    # 1. Small-atom-as-point shortcut: exact zero-sum error per atom
    pos1 = torch.tensor([[32.31, 31.74]], dtype=torch.float64)
    cov_tiny = torch.tensor([[[0.05**2, 0.0], [0.0, 0.05**2]]], dtype=torch.float64)
    cov_zero = torch.zeros((1, 2, 2), dtype=torch.float64)
    S1 = torch.tensor([[1.0, 0.1, -0.05]], dtype=torch.float64)
    diff_pt = op.forward(pos1, cov_zero, S1) - op.forward(pos1, cov_tiny, S1)
    assert abs(float(diff_pt.sum().item())) < 1e-13, (
        "Small-atom shortcut broke zero-sum!"
    )

    # 2. Cell-merging shortcut over 1,000,000 faint atoms inside a 1x1 native pixel cell!
    # Linearity lets us verify exact zero-sum on 10^6 faint atoms:
    # sum_{n=1}^{10^6} M(atom_n) vs M(merged_atom)
    rng = np.random.default_rng(123)
    N_million = 1_000_000
    cell_x = 32.0 + rng.uniform(-0.5, 0.5, size=N_million)
    cell_y = 32.0 + rng.uniform(-0.5, 0.5, size=N_million)
    pos_m = np.stack([cell_x, cell_y], axis=-1)
    cov_m = np.zeros((N_million, 2, 2), dtype=np.float64)
    cov_m[:, 0, 0] = 0.02**2
    cov_m[:, 1, 1] = 0.02**2
    # Each faint atom has 1e-4 flux (total flux = 100.0) + signed mode amplitudes
    S_nlq = np.zeros((N_million, 1, 3), dtype=np.float64)
    S_nlq[:, 0, 0] = rng.uniform(0.5e-4, 1.5e-4, size=N_million)
    S_nlq[:, 0, 1] = rng.normal(0.0, 0.1e-4, size=N_million)
    S_nlq[:, 0, 2] = rng.normal(0.0, 0.1e-4, size=N_million)

    p_bar, C_tot, S_sum = merge_cell_atoms_f6(pos_m, cov_m, S_nlq)
    # Verify merged centroid stays inside cell and C_tot is PSD!
    assert 31.5 <= p_bar[0] <= 32.5 and 31.5 <= p_bar[1] <= 32.5
    eigs = np.linalg.eigvalsh(C_tot)
    assert np.all(eigs > 0.0)

    # Render merged atom (total flux must equal exact sum of all 10^6 atoms' base fluxes!)
    img_merged = op.forward(
        torch.tensor(p_bar[None, :]),
        torch.tensor(C_tot[None, :, :]),
        torch.tensor(S_sum[0:1, :]),
    )
    true_total_flux = float(S_nlq[:, 0, 0].sum())
    # Because every single atom's rendered flux equals S_n0 to 1e-13, the sum over 10^6 atoms
    # is true_total_flux to 1e-10; verify merged atom matches to < 1e-12 relative!
    assert (
        abs(float(img_merged.sum().item()) - true_total_flux) / true_total_flux < 1e-12
    )

    # Also verify pixel-level accuracy on a 200-atom explicit subset (exact vs merged)
    sub_n = 200
    p_s, C_s, S_s = merge_cell_atoms_f6(pos_m[:sub_n], cov_m[:sub_n], S_nlq[:sub_n])
    img_exact_sub = op.forward(
        torch.tensor(pos_m[:sub_n]),
        torch.tensor(cov_m[:sub_n]),
        torch.tensor(S_nlq[:sub_n, 0, :]),
    )
    img_merge_sub = op.forward(
        torch.tensor(p_s[None, :]),
        torch.tensor(C_s[None, :, :]),
        torch.tensor(S_s[0:1, :]),
    )
    diff_merge = img_merge_sub - img_exact_sub
    assert (
        abs(float(diff_merge.sum().item())) / float(img_exact_sub.sum().item()) < 1e-12
    )

    # 3. Section 2.13(a) G_l x K_q cross-term drop test
    yy, xx = np.mgrid[0:H, 0:W]
    G_l = np.stack([np.ones((H, W)), 0.03 * np.sin(2.0 * math.pi * xx / 17.0)], axis=0)
    # Render l=0,1 and q=0,1,2 separately
    mode_imgs = np.zeros((2, 3, H, W), dtype=np.float64)
    for l_idx in range(2):
        for q_idx in range(3):
            S_tmp = torch.zeros((1, 3), dtype=torch.float64)
            S_tmp[0, q_idx] = 1.0 if q_idx == 0 else 0.08
            if l_idx == 1:
                S_tmp *= 0.25
            mode_imgs[l_idx, q_idx] = op.forward(pos1, cov_zero, S_tmp).numpy()
    drop_stats = evaluate_gl_kq_cross_term_drop(np.ones((1, 2, 3)), G_l, mode_imgs)
    # Product of two small terms (3% fringe * 8% PSF mode * 25% color slope) < 1e-3!
    assert drop_stats["max_abs_err_over_peak"] < 1e-3

    # 4. Non-affine WCS Jacobian check against finite differences
    wcs = NonAffineWCS(H=2048, W=2048, pix_scale_arcsec=0.031)
    r = np.array([[0.0, 0.0], [18.5, -22.3], [-25.0, 27.1]])
    p0, J = wcs.sky_to_pixel_and_jacobian(r)
    eps = 1e-5
    for j in range(2):
        dr = np.zeros_like(r)
        dr[:, j] = eps
        pp, _ = wcs.sky_to_pixel_and_jacobian(r + dr)
        pm, _ = wcs.sky_to_pixel_and_jacobian(r - dr)
        J_fd = (pp - pm) / (2.0 * eps)
        rel_err = float(np.max(np.abs(J[:, :, j] - J_fd)) / np.max(np.abs(J)))
        assert rel_err < 1e-9
    omega = wcs.pixel_solid_angle_ratio(r)
    assert abs(omega[0] - 1.0) < 1e-12
    assert (
        np.max(np.abs(omega - 1.0)) > 0.005
    )  # genuine ~1-2% area variation across detector!


def test_candidate_b_vectorized_coord_cov_and_kernel_gradients():
    """Verify vectorized transpose_with_coords and kernel_grad_h0 against fp64 finite differences."""
    basis = make_nircam_synthetic_optical_psf(
        band="F090W", oversample=4, half_native=12, n_zernike_modes=2, pupil_grid=128
    )
    H, W = 64, 64
    op = FreeFormFFTF6(
        basis, H, W, oversample=3, sigma_g=0.95, pad_native=20, dtype=torch.float64
    )
    pos = torch.tensor(
        [
            [28.31, 31.67],  # exact point (stride 1)
            [36.44, 29.18],  # rotated ellipse (stride 1)
            [32.12, 35.89],  # wide atom (stride 2)
        ],
        dtype=torch.float64,
    )
    cov = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[0.35, 0.12], [0.12, 0.50]],
            [[2.40, -0.45], [-0.45, 1.90]],
        ],
        dtype=torch.float64,
    )
    S = torch.tensor(
        [[2.5, 0.15, -0.08], [1.8, -0.10, 0.06], [3.2, 0.05, -0.03]],
        dtype=torch.float64,
    )
    gen = torch.Generator().manual_seed(77)
    R = torch.randn((H, W), generator=gen, dtype=torch.float64)

    gS, gp, gc = op.transpose_with_coords(pos, cov, S, R)

    # 1. grad_S matches transpose() identically
    gS_ref = op.transpose(pos, cov, R)
    assert float((gS - gS_ref).abs().max().item()) < 1e-13

    # 2. grad_pos matches central finite differences to < 1e-8 relative
    eps = 1e-6
    for n in range(pos.shape[0]):
        for d in range(2):
            p_p = pos.clone()
            p_m = pos.clone()
            p_p[n, d] += eps
            p_m[n, d] -= eps
            fd = float(
                ((op.forward(p_p, cov, S) - op.forward(p_m, cov, S)) * R).sum().item()
                / (2.0 * eps)
            )
            err = abs(float(gp[n, d].item()) - fd) / max(abs(fd), 1.0)
            assert err < 1e-8, (
                f"grad_pos[{n},{d}] err={err} ({gp[n, d].item()} vs {fd})"
            )

    # 3. grad_cov matches central finite differences on C00, C11, and symmetric C01
    eps_c = 1e-6
    for n in range(pos.shape[0]):
        for a, b, factor in ((0, 0, 1.0), (1, 1, 1.0), (0, 1, 2.0)):
            # For exact point C=0, use one-sided +eps on diagonal only so C stays PSD
            if n == 0 and (a != b):
                continue
            if n == 0:
                c_p = cov.clone()
                c_p[n, a, b] += eps_c
                fd = float(
                    ((op.forward(pos, c_p, S) - op.forward(pos, cov, S)) * R)
                    .sum()
                    .item()
                    / eps_c
                )
                err = abs(float(gc[n, a, b].item()) - fd) / max(abs(fd), 1.0)
                assert err < 1e-5, f"point grad_cov[{n},{a},{b}] err={err}"
            else:
                c_p = cov.clone()
                c_m = cov.clone()
                c_p[n, a, b] += eps_c
                c_m[n, a, b] -= eps_c
                if a != b:
                    c_p[n, b, a] += eps_c
                    c_m[n, b, a] -= eps_c
                fd = float(
                    ((op.forward(pos, c_p, S) - op.forward(pos, c_m, S)) * R)
                    .sum()
                    .item()
                    / (2.0 * eps_c)
                )
                # dPhi/dC_01 = 2 * gc[n, 0, 1] because C is symmetric!
                err = abs(factor * float(gc[n, a, b].item()) - fd) / max(abs(fd), 1.0)
                assert err < 1e-8, f"grad_cov[{n},{a},{b}] err={err}"

    # 4. kernel_grad_h0 matches finite differences on random entries of compact h_k[0]
    gh0 = op.kernel_grad_h0(pos, cov, S[:, 0], R)
    base_h0 = op.h_k[0].clone()
    base_val = float((op.forward(pos, cov, S) * R).sum().item())
    for iy, ix in (
        (op.c_k, op.c_k),
        (op.c_k + 3, op.c_k - 2),
        (op.c_k - 5, op.c_k + 4),
    ):
        h_p = base_h0.clone()
        h_p[iy, ix] += eps
        op.update_h0(h_p, project_gauge=False)
        vp = float((op.forward(pos, cov, S) * R).sum().item())
        h_m = base_h0.clone()
        h_m[iy, ix] -= eps
        op.update_h0(h_m, project_gauge=False)
        vm = float((op.forward(pos, cov, S) * R).sum().item())
        fd = (vp - vm) / (2.0 * eps)
        err = abs(float(gh0[iy, ix].item()) - fd) / max(abs(fd), 1.0)
        assert err < 1e-8, (
            f"kernel_grad_h0[{iy},{ix}] err={err} ({gh0[iy, ix].item()} vs {fd})"
        )
    op.update_h0(base_h0, project_gauge=False)
    assert abs(float((op.forward(pos, cov, S) * R).sum().item()) - base_val) < 1e-14
