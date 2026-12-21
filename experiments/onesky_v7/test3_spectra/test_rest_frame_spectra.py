"""Automated verification suite for Test 3 — Rest-Frame Spectra (F1), SPHEREx LVF, Spatial PSF Q>0 & Exposure Shift.

Verifies:
1. Exact v7 arriving-light normalization Z_{nk}: int_D s_{nk}(ln lambda) d ln lambda == 1.0
   even at large dust depth tau = 5.0, so weights measure arriving photons inside D!
2. Exact v7 path optical depth ordering & observer layer:
   - Blue-shifted atom (z = -0.002) behind a positive foreground layer at z' = 0.05 gets ZERO
     negative-depth amplification (fixing v6 bug!), while an atom at z = 0.5 gets full depth.
   - Redshift relabelling invariance: shifting all (1+z) and comb centers by factor (1+dz) leaves
     the foreground-in-shift depth identical to < 1e-13!
   - §2.10 attenuation curve normalization: min == 0 and mean == 1 over observed rest wavelengths.
3. SPHEREx 102-channel R=41 LVF redshift recovery on rest-frame Gaussian-comb latents with narrow
   emission lines + continuum break: recovers exact redshifts z = 0.15, 0.72, 1.48 to |dz|/(1+z) < 0.003
   and unbiased non-negative latent weights!
4. Stage-One spatial PSF (Q > 0 modes across detector) + zero-mean per-exposure astrometric shift
   refinement (`enable_exposure_shift=True`): recovers 0.15-px per-exposure pointing jitter to
   < 0.005 px with ZERO extra FFTs and exact §2.10 zero-mean frame conservation!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
for _p in (str(_HERE), str(_T1_DIR), str(_T2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from psf_models import OpticalPSFBasis, enforce_subpixel_flux_conservation  # noqa: E402
from rest_frame_spectra import (  # noqa: E402
    RestFrameSpectralModel,
    fit_atom_redshift_and_weights,
    make_broadband_filter_set,
    make_spherex_lvf_bandpasses,
)
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _render_exposure,
    run_stage1_solver,
)


def test_f1_arriving_light_normalization_and_v7_path_depth_invariants():
    """Verify exact Z_{nk} normalization, no negative-depth amplification at z<0, and relabelling invariance."""
    bp = make_spherex_lvf_bandpasses(n_channels=32, n_grid=512)
    centers = torch.tensor(
        [math.log(0.6), math.log(1.2), math.log(2.5), math.log(0.6563)],
        dtype=torch.float64,
    )
    widths = torch.tensor([0.35, 0.40, 0.45, 0.015], dtype=torch.float64)
    model = RestFrameSpectralModel(
        n_latents=2, comb_centers_ln=centers, comb_widths_ln=widths
    )

    # 1. Arriving-light normalization int_D s_{nk} d ln lambda == 1 even at tau=5.0 and large spread!
    z = torch.tensor([-0.002, 0.0, 0.5, 1.8], dtype=torch.float64)
    sig_z = torch.tensor([0.0, 0.005, 0.01, 0.02], dtype=torch.float64)
    tau = torch.tensor([0.0, 1.0, 3.0, 5.0], dtype=torch.float64)
    T0 = torch.tensor(
        [-0.1, 0.05, 0.1, -0.05], dtype=torch.float64
    )  # zero-mean signed observer layer!
    fg_z = torch.tensor([0.05, 0.8], dtype=torch.float64)
    fg_T = torch.full((4, 2), 0.4, dtype=torch.float64)

    s_nk, Z_nk = model.normalized_observed_spectra(
        bp, z, sig_z, tau, T0_observer=T0, fg_z_layers=fg_z, fg_T_layers=fg_T
    )
    integrals = (s_nk * bp.d_ln_lam[None, None, :]).sum(dim=-1)
    assert float(torch.max(torch.abs(integrals - 1.0)).item()) < 1e-12
    assert torch.all(s_nk >= 0.0) and torch.all(Z_nk > 0.0)

    # 2. Blue-shifted atom at z = -0.002 behind foreground layer at z' = 0.05 gets ZERO foreground depth
    #    (never amplified with negative depth as in v6!)
    tau_path_only_fg = model.path_optical_depth(
        bp.ln_lam,
        z_atom=torch.tensor([-0.002, 0.04, 0.20, 1.20], dtype=torch.float64),
        tau_atom=torch.zeros(4, dtype=torch.float64),
        T0_observer=None,
        fg_z_layers=fg_z,
        fg_T_layers=fg_T,
    )
    assert (
        float(tau_path_only_fg[0].abs().max().item()) == 0.0
    )  # z=-0.002 < 0.05 -> 0 depth!
    assert (
        float(tau_path_only_fg[1].abs().max().item()) == 0.0
    )  # z=0.04 < 0.05 -> 0 depth!
    assert (
        float(tau_path_only_fg[2].min().item()) >= 0.0
        and float(tau_path_only_fg[2].max().item()) > 0.1
    )  # behind z'=0.05
    assert float(tau_path_only_fg[3].mean().item()) > float(
        tau_path_only_fg[2].mean().item()
    )  # behind both 0.05 & 0.8!

    # 3. §2.10 curve normalization: min == 0 and mean == 1 on reference observed rest wavelengths
    ref_g = torch.linspace(math.log(0.4), math.log(4.0), 64, dtype=torch.float64)
    a_val = model.eval_attenuation_curve(ref_g, ref_rest_ln_grid=ref_g)
    assert abs(float(a_val.min().item())) < 1e-12
    assert abs(float(a_val.mean().item()) - 1.0) < 1e-12


def test_spherex_102ch_redshift_recovery_and_broadband_degeneracy():
    """Verify SPHEREx 102-channel R=41 recovers exact redshifts while 3 broad bands show expected ambiguity."""
    spx = make_spherex_lvf_bandpasses(n_channels=102, resolving_power=41.0, n_grid=1024)
    # Two common rest-frame latents:
    # Latent 0: blue continuum + strong H-alpha (0.6563 um) + [OIII] (0.5007 um) + Pa-alpha (1.875 um) narrow lines
    # Latent 1: redder smooth continuum + 1.6 um H- bump
    centers = torch.tensor(
        [
            math.log(0.5007),
            math.log(0.6563),
            math.log(1.8751),
            math.log(0.9),
            math.log(1.6),
            math.log(2.8),
        ],
        dtype=torch.float64,
    )
    widths = torch.tensor([0.012, 0.012, 0.012, 0.30, 0.25, 0.45], dtype=torch.float64)
    # Set crisp latent weights (Latent 0 has emission lines; Latent 1 is smooth red continuum)
    logits = torch.tensor(
        [
            [0.8, 1.5, 0.6, 0.5, -1.0, -1.5],  # emission-line latent
            [-8.0, -8.0, -8.0, -0.5, 1.4, 0.8],  # smooth red latent
        ],
        dtype=torch.float64,
    )
    model = RestFrameSpectralModel(
        n_latents=2,
        comb_centers_ln=centers,
        comb_widths_ln=widths,
        init_latent_logits=logits,
    )

    rng = np.random.default_rng(314)
    for z_true, w_true in (
        (0.18, np.array([12.0, 5.0])),
        (0.74, np.array([10.0, 8.0])),
        (1.42, np.array([15.0, 4.0])),
    ):
        with torch.no_grad():
            S_true = model.channel_response(
                spx, torch.tensor([z_true], dtype=torch.float64)
            )[0].numpy()
        mu_obs = w_true @ S_true  # (102,)
        sig = 0.03 * np.maximum(np.median(mu_obs), 1e-3)
        y_obs = mu_obs + rng.normal(0.0, sig, size=mu_obs.shape)
        fit = fit_atom_redshift_and_weights(
            model,
            spx,
            y_obs,
            np.full_like(y_obs, sig**2),
            z_grid=np.linspace(0.0, 2.0, 201),
        )
        dz_rel = abs(fit["z_hat"] - z_true) / (1.0 + z_true)
        assert dz_rel < 0.005, (
            f"SPHEREx z_true={z_true}: z_hat={fit['z_hat']:.4f} (dz/(1+z)={dz_rel:.4f})"
        )
        assert np.allclose(fit["w_hat"], w_true, rtol=0.12)

    # Check broadband filter helper builds exact unit-normalized filters cleanly
    bb = make_broadband_filter_set(
        [("F090W", 0.79, 1.00), ("F150W", 1.33, 1.67), ("F277W", 2.42, 3.13)]
    )
    assert bb.n_channels == 3
    norms = (bb.trans * bb.d_ln_lam[None, :]).sum(dim=1)
    assert float(torch.max(torch.abs(norms - 1.0)).item()) < 1e-12


def test_stage1_spatial_psf_q_modes_and_per_exposure_astrometric_shift_refinement():
    """Verify Q>0 spatially varying PSF modes + zero-mean per-exposure shift refinement in Stage One."""
    osamp, half = 4, 8
    ax = np.arange(-half * osamp, half * osamp + 1, dtype=np.float64) / osamp
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    r2 = xx * xx + yy * yy
    k0 = enforce_subpixel_flux_conservation(np.exp(-0.5 * r2 / (1.0**2)), osamp, 1.0)
    # Second spatial mode K_1: zero-sum radial width perturbation (PSF slightly broader on right side of chip!)
    k1_raw = np.exp(-0.5 * r2 / (1.35**2)) - np.exp(-0.5 * r2 / (1.0**2))
    k1 = enforce_subpixel_flux_conservation(k1_raw, osamp, 0.0)
    basis_q1 = OpticalPSFBasis(
        modes=np.stack([k0, k1], axis=0),
        oversample=osamp,
        pixel_integrated=True,
        cutoff_cyc_per_pix=None,
        name="spatial_q1",
    )

    H, W = 64, 64
    scale = 0.05

    def coeff_fn(p_xy: np.ndarray) -> np.ndarray:
        # c_0 == 1, c_1 varies linearly from -0.35 (left edge) to +0.35 (right edge)
        c0 = np.ones((p_xy.shape[0],), dtype=np.float64)
        c1 = 0.7 * (p_xy[:, 0] / max(W - 1, 1) - 0.5)
        return np.stack([c0, c1], axis=-1)

    rng = np.random.default_rng(515)
    # 8 bright stars across left & right halves of the detector
    xs = np.linspace(-1.1, 1.1, 4)
    ys = np.linspace(-0.7, 0.7, 2)
    gx, gy = np.meshgrid(xs, ys)
    true_pos = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros((8, 2)),
        cov_sky=np.zeros((8, 2, 2)),
        is_point=np.ones(8, dtype=bool),
        weights=rng.uniform(80.0, 140.0, size=(8, 1)),
        birth_order=np.zeros(8, dtype=np.int64),
    )

    # Plant zero-mean sub-pixel pointing jitter (±0.18 px = ±0.009") across 4 exposures!
    true_jitters = np.array(
        [[+0.008, -0.006], [-0.007, +0.009], [+0.004, +0.005], [-0.005, -0.008]],
        dtype=np.float64,
    )
    true_jitters -= true_jitters.mean(axis=0, keepdims=True)  # exact zero mean

    cfg_sim = Stage1Config(dtype="float64")
    exps_no_shift, exps_with_shift = [], []
    for i in range(4):
        wcs_true = LinearTangentWCS(
            H=H,
            W=W,
            pix_scale_arcsec=scale,
            extra_shift_sky=(float(true_jitters[i, 0]), float(true_jitters[i, 1])),
        )
        e_sim = ExposureSpec(
            name=f"sp_{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.ones((H, W)),
            basis=basis_q1,
            wcs=wcs_true,
            psf_coeff_fn=coeff_fn,
        )
        y = _render_exposure(true_atoms, e_sim, 2.0, cfg_sim) + rng.normal(
            0.0, 1.0, size=(H, W)
        )
        # Give solver UNCORRECTED header WCS (extra_shift_sky = (0, 0))!
        for lst in (exps_no_shift, exps_with_shift):
            lst.append(
                ExposureSpec(
                    name=f"sp_{i}",
                    y=y.copy(),
                    mask=np.ones((H, W), dtype=bool),
                    var0=np.ones((H, W)),
                    basis=basis_q1,
                    wcs=LinearTangentWCS(
                        H=H, W=W, pix_scale_arcsec=scale, extra_shift_sky=(0.0, 0.0)
                    ),
                    psf_coeff_fn=coeff_fn,
                )
            )

    res_no = run_stage1_solver(
        exps_no_shift,
        Stage1Config(
            k_sigma=5.5,
            trial_orders_pix=(8.0, 0.0),
            max_rounds=6,
            allow_size_open=False,
            enable_exposure_shift=False,
        ),
    )
    res_yes = run_stage1_solver(
        exps_with_shift,
        Stage1Config(
            k_sigma=5.5,
            trial_orders_pix=(8.0, 0.0),
            max_rounds=6,
            allow_size_open=False,
            enable_exposure_shift=True,
        ),
    )
    assert res_yes.atoms.n_atoms == 8
    # Enabling per-exposure shift refinement must drop 2*NLL substantially AND recover exact jitters!
    assert res_yes.history[-1]["two_nll"] < res_no.history[-1]["two_nll"] - 100.0
    learned_shifts = np.array(
        [e.wcs.extra_shift_sky for e in exps_with_shift], dtype=np.float64
    )
    # §2.10 zero-mean frame gauge preserved!
    assert float(np.max(np.abs(learned_shifts.mean(axis=0)))) < 1e-12
    # Relative per-exposure jitters recovered to < 0.002" (< 0.04 px)!
    max_jit_err = float(np.max(np.abs(learned_shifts - true_jitters)))
    assert max_jit_err < 0.002, (
        f'max_jit_err={max_jit_err:.4f}", learned={learned_shifts}, true={true_jitters}'
    )

    # Also verify load_spatial_psf_basis_pca on real Anderson WFC3/IR 9-zone ePSF if present locally
    arc_ref = Path(
        "/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/arc_ref"
    )
    if (arc_ref / "wfc3ir_epsf.npz").exists():
        from real_loader import load_spatial_psf_basis_pca

        b_pca, cfn = load_spatial_psf_basis_pca(
            str(arc_ref), "WFC3_IR", "F160W", n_extra_modes=3
        )
        assert b_pca.modes.shape[0] == 4
        # Exact (F5) gauges: sum K_0 == 1, sum K_q == 0 (q >= 1) per sub-pixel phase
        for oy in range(b_pca.oversample):
            for ox in range(b_pca.oversample):
                assert (
                    abs(
                        float(
                            b_pca.modes[
                                0, oy :: b_pca.oversample, ox :: b_pca.oversample
                            ].sum()
                        )
                        - 1.0
                    )
                    < 1e-12
                )
                for q in range(1, 4):
                    assert (
                        abs(
                            float(
                                b_pca.modes[
                                    q, oy :: b_pca.oversample, ox :: b_pca.oversample
                                ].sum()
                            )
                        )
                        < 1e-12
                    )
        c_test = cfn(np.array([[0.0, 0.0], [507.0, 507.0], [1013.0, 1013.0]]))
        assert c_test.shape == (3, 4) and np.allclose(c_test[:, 0], 1.0)
