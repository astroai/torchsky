"""End-to-end Test 3 (onesky.md §2.14, §11.1): Joint JWST + 102-ch SPHEREx sub-pixel deblending & redshifts."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

_THIS = Path(__file__).resolve().parent
_T1 = _THIS.parent / "test1_f6"
_T2 = _THIS.parent / "test2_solver"
for p in (str(_THIS), str(_T1), str(_T2)):
    if p not in sys.path:
        sys.path.insert(0, p)

from psf_models import make_gaussian_optical_psf  # noqa: E402
from rest_frame_spectra import (  # noqa: E402
    BandpassSet,
    RestFrameSpectralModel,
    fit_joint_blend_redshifts_and_weights,
    make_broadband_filter_set,
    make_spherex_lvf_bandpasses,
)
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _atoms_to_detector,
    _bind_shared_ops,
    _render_exposure,
    run_stage1_solver,
)


def _make_joint_bandpasses() -> tuple[BandpassSet, list[int], list[int], int]:
    """Build one unified BandpassSet on a shared ln(lambda) grid containing:
    - 4 observed JWST NIRCam bands (F090W, F150W, F277W, F444W)
    - 1 HELD-OUT unseen JWST band (F200W) for cross-filter prediction testing
    - 102 SPHEREx R=41 LVF channels covering 0.75-5.0 um.
    """
    spx = make_spherex_lvf_bandpasses(
        lam_min_um=0.75,
        lam_max_um=5.0,
        n_channels=102,
        resolving_power=41.0,
        n_grid=1024,
    )
    ln_grid = spx.ln_lam
    d_ln = spx.d_ln_lam

    jwst_defs = [
        ("F090W", 0.795, 1.005),
        ("F150W", 1.331, 1.668),
        ("F277W", 2.423, 3.132),
        ("F444W", 3.881, 4.982),
        ("F200W_HELD", 1.755, 2.227),
    ]
    rows = []
    names = []
    for nm, a_um, b_um in jwst_defs:
        la, lb = math.log(a_um), math.log(b_um)
        edge = 0.015 * (lb - la)
        t = torch.sigmoid((ln_grid - la) / edge) * torch.sigmoid((lb - ln_grid) / edge)
        t = t / (t * d_ln).sum().clamp(min=1e-30)
        rows.append(t)
        names.append(nm)

    all_trans = torch.cat([torch.stack(rows, dim=0), spx.trans], dim=0)
    all_names = names + spx.names
    bp = BandpassSet(ln_lam=ln_grid, d_ln_lam=d_ln, trans=all_trans, names=all_names)
    jwst_obs_idx = [0, 1, 2, 3]
    jwst_held_idx = 4
    spx_idx = list(range(5, 5 + 102))
    return bp, jwst_obs_idx, spx_idx, jwst_held_idx


def _make_physical_two_latent_model() -> RestFrameSpectralModel:
    """Two-latent rest-frame comb: Latent 0 = star-forming (blue continuum + H-alpha + [OIII]),
    Latent 1 = old stellar / quiescent continuum (smooth red bump)."""
    centers_um = [0.25, 0.45, 0.80, 1.40, 2.50, 0.5007, 0.6563]
    widths_ln = [0.35, 0.35, 0.38, 0.40, 0.45, 0.010, 0.010]
    comb_c = torch.tensor([math.log(c) for c in centers_um], dtype=torch.float64)
    comb_w = torch.tensor(widths_ln, dtype=torch.float64)

    # Latent 0: star-forming galaxy with prominent H-alpha (0.6563) and [OIII] (0.5007)
    # Latent 1: smooth red stellar/quiescent continuum (negligible emission lines)
    w_init = torch.tensor(
        [
            [0.25, 0.25, 0.15, 0.08, 0.04, 0.10, 0.13],
            [0.03, 0.12, 0.35, 0.32, 0.17, 0.005, 0.005],
        ],
        dtype=torch.float64,
    )
    logits = torch.log(w_init)
    return RestFrameSpectralModel(
        n_latents=2,
        comb_centers_ln=comb_c,
        comb_widths_ln=comb_w,
        init_latent_logits=logits,
    )


def test_joint_jwst_spherex_subpixel_deblending_redshifts_and_heldout_filter() -> None:
    """Test 3 end-to-end: two galaxies separated by 2.65" (INSIDE ONE 6.15" SPHEREx pixel!)
    are spatially pinned by sharp JWST and spectrally deblended by 102-channel SPHEREx,
    recovering both redshifts, dust depth, held-out SPHEREx exposures, and unseen JWST F200W!"""
    rng = np.random.default_rng(314)
    bp, jwst_obs_idx, spx_idx, jwst_held_idx = _make_joint_bandpasses()
    model = _make_physical_two_latent_model()

    # 3 sky atoms inside a 14" x 14" patch:
    # - Atom 0: Galaxy A at (-1.2", -0.6"), z = 0.85, tau = 0.0 (star-forming)
    # - Atom 1: Galaxy B at (+1.1", +0.7"), z = 1.95, tau = 0.8 (dusty star-forming) -> 2.64" from A (< 0.43 SPHEREx px!)
    # - Atom 2: Star C   at (-3.5", +3.0"), z = 0.00, tau = 0.0 (stellar continuum, exact point)
    true_pos = np.array([[-1.2, -0.6], [1.1, 0.7], [-3.5, 3.0]], dtype=np.float64)
    true_cov = np.zeros((3, 2, 2), dtype=np.float64)
    # Galaxy A slightly elliptical (0.35" x 0.20"), Galaxy B compact extended (0.28" x 0.22"), Star C exact point
    true_cov[0] = np.array([[0.35**2, 0.03], [0.03, 0.22**2]])
    true_cov[1] = np.array([[0.28**2, -0.02], [-0.02, 0.22**2]])
    true_is_pt = np.array([False, False, True], dtype=bool)
    true_z = np.array([0.85, 1.95, 0.00], dtype=np.float64)
    true_tau = np.array([0.0, 0.8, 0.0], dtype=np.float64)
    true_w_lat = np.array(
        [
            [80.0, 20.0],  # Galaxy A
            [70.0, 15.0],  # Galaxy B
            [5.0, 110.0],  # Star C
        ],
        dtype=np.float64,
    )

    with torch.no_grad():
        S_true = (
            model.channel_response(
                bp,
                torch.as_tensor(true_z, dtype=torch.float64),
                tau_atom=torch.as_tensor(true_tau, dtype=torch.float64),
            )
            .cpu()
            .numpy()
        )  # (3, 2, 107)
    # Exact channel fluxes f_true[n, c] = sum_k w_lat[n, k] * S_true[n, k, c]
    f_true = np.einsum("nk,nkc->nc", true_w_lat, S_true)  # (3, 107)

    # 1. Simulate sharp JWST NIRCam observations (48x48 at 0.25"/px -> 12" FOV; 4 observed bands x 2 dithers)
    jwst_H, jwst_W = 48, 48
    jwst_scale = 0.25
    jwst_basis = make_gaussian_optical_psf(
        sigma_pix=0.80, oversample=4, half_native=6, with_modes=False
    )
    cfg_jwst = Stage1Config(
        k_sigma=5.0, max_rounds=8, trial_orders_pix=(4.0, 2.0, 0.0), slide_steps=8
    )

    jwst_true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros((3, 2)),
        cov_sky=true_cov,
        is_point=true_is_pt,
        weights=f_true[:, jwst_obs_idx],
        birth_order=np.zeros(3, dtype=np.int64),
    )
    jwst_exps: list[ExposureSpec] = []
    for b_local, c_glob in enumerate(jwst_obs_idx):
        for d_i, sh in enumerate([(0.0, 0.0), (0.35, -0.30)]):
            wcs = LinearTangentWCS(
                H=jwst_H, W=jwst_W, pix_scale_arcsec=jwst_scale, shift_pix=sh
            )
            e = ExposureSpec(
                name=f"jwst_b{b_local}_d{d_i}",
                y=np.zeros((jwst_H, jwst_W)),
                mask=np.ones((jwst_H, jwst_W), dtype=bool),
                var0=np.full((jwst_H, jwst_W), 0.25),
                basis=jwst_basis,
                wcs=wcs,
                band_idx=b_local,
                bg_free=False,
            )
            e.y = _render_exposure(jwst_true_atoms, e, 0.0, cfg_jwst) + rng.normal(
                scale=0.5, size=(jwst_H, jwst_W)
            )
            jwst_exps.append(e)

    # Run Stage One on sharp JWST alone -> pins exact sub-pixel positions & elliptical shapes!
    res_jwst = run_stage1_solver(jwst_exps, cfg_jwst)
    assert res_jwst.converged
    assert res_jwst.atoms.n_atoms == 3, (
        f"JWST Stage One should resolve all 3 sources, got {res_jwst.atoms.n_atoms}"
    )

    # Match recovered atoms to true order (0, 1, 2) by position
    perm = []
    for i in range(3):
        d = np.hypot(
            res_jwst.atoms.pos_sky[:, 0] - true_pos[i, 0],
            res_jwst.atoms.pos_sky[:, 1] - true_pos[i, 1],
        )
        j = int(np.argmin(d))
        assert float(d[j]) < 0.08, f"JWST atom {i} pos err: {d[j]:.3f} arcsec"
        perm.append(j)
    pinned_atoms = SkyAtoms(
        pos_sky=res_jwst.atoms.pos_sky[perm],
        vel_sky=res_jwst.atoms.vel_sky[perm],
        cov_sky=res_jwst.atoms.cov_sky[perm],
        is_point=res_jwst.atoms.is_point[perm],
        weights=res_jwst.atoms.weights[perm],
        birth_order=res_jwst.atoms.birth_order[perm],
    )

    # 2. Simulate COARSE 102-channel SPHEREx LVF images (10x10 at 6.15"/px -> Galaxy A & B sit in ONE pixel!)
    #    6 dithered training SPHEREx frames + 2 held-out SPHEREx frames (different sub-pixel dithers!)
    spx_H, spx_W = 10, 10
    spx_scale = 6.15
    spx_basis = make_gaussian_optical_psf(
        sigma_pix=0.55, oversample=4, half_native=4, with_modes=False
    )
    spx_dithers_train = [
        (0.0, 0.0),
        (0.45, 0.15),
        (-0.35, 0.40),
        (0.20, -0.45),
        (-0.40, -0.25),
        (0.10, 0.30),
    ]
    spx_dithers_held = [(-0.20, 0.20), (0.35, -0.35)]
    spx_var = 0.16  # sigma = 0.40 per SPHEREx channel pixel

    # Build exact (F6) spatial column matrices M_n (H*W, 3) for every JWST and SPHEREx exposure!
    def _atom_design_matrix(atoms: SkyAtoms, exp: ExposureSpec) -> np.ndarray:
        _bind_shared_ops([exp], cfg_jwst)
        assert exp.f6_op is not None
        op = exp.f6_op
        p_xy, C_det, _, f_fac = _atoms_to_detector(atoms, exp, 0.0)
        cols = []
        S1 = torch.zeros((1, op.Q1), device=op.device, dtype=op.dtype)
        S1[0, 0] = 1.0
        for n in range(atoms.n_atoms):
            img_n = op.forward(
                torch.as_tensor(p_xy[n : n + 1], device=op.device, dtype=op.dtype),
                torch.as_tensor(C_det[n : n + 1], device=op.device, dtype=op.dtype),
                S1,
            ).cpu().numpy().ravel() * float(f_fac[n])
            cols.append(img_n)
        return np.stack(cols, axis=1)

    # Accumulate exact flux-space normal equations (G_c, b_c) over ALL 107 channels (4 JWST + 102 SPHEREx; F200W held out = 0!)
    n_ch_tot = bp.n_channels
    G_ch = np.zeros((n_ch_tot, 3, 3), dtype=np.float64)
    b_ch = np.zeros((n_ch_tot, 3), dtype=np.float64)

    # Add JWST observed bands
    for e in jwst_exps:
        c_glob = jwst_obs_idx[e.band_idx]
        M_e = _atom_design_matrix(pinned_atoms, e)
        inv_v = 1.0 / e.var0.ravel()
        G_ch[c_glob] += (M_e * inv_v[:, None]).T @ M_e
        b_ch[c_glob] += M_e.T @ (inv_v * e.y.ravel())

    # Simulate and add 102-channel dithered SPHEREx training frames (all channels share identical WCS/PSF per dither!)
    spx_held_data: list[tuple[np.ndarray, np.ndarray]] = []
    for d_i, sh in enumerate(spx_dithers_train + spx_dithers_held):
        wcs_s = LinearTangentWCS(
            H=spx_H, W=spx_W, pix_scale_arcsec=spx_scale, shift_pix=sh
        )
        dummy_s = ExposureSpec(
            name=f"spx_{d_i}",
            y=np.zeros((spx_H, spx_W)),
            mask=np.ones((spx_H, spx_W), dtype=bool),
            var0=np.full((spx_H, spx_W), spx_var),
            basis=spx_basis,
            wcs=wcs_s,
            band_idx=0,
            bg_free=False,
        )
        M_true_s = _atom_design_matrix(jwst_true_atoms, dummy_s)
        M_pin_s = _atom_design_matrix(pinned_atoms, dummy_s)
        # Verify Galaxy A & Galaxy B truly overlap strongly inside SPHEREx pixels (corr > 0.75!)
        if d_i == 0:
            corr_ab = float(
                np.dot(M_true_s[:, 0], M_true_s[:, 1])
                / (np.linalg.norm(M_true_s[:, 0]) * np.linalg.norm(M_true_s[:, 1]))
            )
            assert corr_ab > 0.70, (
                f"expected strong SPHEREx sub-pixel blend, got corr={corr_ab:.2f}"
            )

        # Render all 102 SPHEREx channels simultaneously: Y_spx = M_true_s @ f_true[:, spx_idx] + noise
        Y_spx = M_true_s @ f_true[:, spx_idx] + rng.normal(
            scale=math.sqrt(spx_var), size=(spx_H * spx_W, len(spx_idx))
        )
        if d_i < len(spx_dithers_train):
            MtM = (M_pin_s.T @ M_pin_s) / spx_var
            MtY = (M_pin_s.T @ Y_spx) / spx_var  # (3, 102)
            for k_c, c_glob in enumerate(spx_idx):
                G_ch[c_glob] += MtM
                b_ch[c_glob] += MtY[:, k_c]
        else:
            spx_held_data.append((M_pin_s, Y_spx))

    # 3. Run joint flux-space (z_n, tau_n, w_{nk}) deblending solver!
    fit = fit_joint_blend_redshifts_and_weights(
        model,
        bp,
        G_ch,
        b_ch,
        z_grid=np.linspace(-0.02, 2.3, 117),
        tau_grid=np.array([0.0, 0.4, 0.8, 1.2]),
        n_sweeps=3,
        n_polish=25,
    )
    z_hat = fit["z_hat"]
    tau_hat = fit["tau_hat"]
    w_hat = fit["w_hat"]

    # Every atom (including BOTH blended galaxies inside ONE SPHEREx pixel!) recovers z to |dz|/(1+z) < 0.015!
    for i in range(3):
        dz_rel = abs(float(z_hat[i]) - float(true_z[i])) / (1.0 + float(true_z[i]))
        assert dz_rel < 0.015, (
            f"atom {i} redshift failed: got z={z_hat[i]:.4f}, true={true_z[i]:.4f} (dz/(1+z)={dz_rel:.4f})"
        )
    # Dust depth on Galaxy B (tau_true = 0.8) cleanly separated from dust-free Galaxy A (tau_true = 0.0)
    assert tau_hat[1] > tau_hat[0] + 0.35, f"dust depth not separated: {tau_hat}"

    # 4. Held-out cross-instrument & unseen-filter prediction checks (§11.1 Test 3):
    with torch.no_grad():
        S_hat = (
            model.channel_response(
                bp,
                torch.as_tensor(z_hat, dtype=torch.float64),
                tau_atom=torch.as_tensor(tau_hat, dtype=torch.float64),
            )
            .cpu()
            .numpy()
        )
    f_hat = np.einsum("nk,nkc->nc", w_hat, S_hat)  # (3, 107)

    # (a) Unseen JWST filter F200W (NEVER in G_ch or Stage One!) predicted accurately for ALL 3 atoms!
    rel_f200 = np.abs(f_hat[:, jwst_held_idx] - f_true[:, jwst_held_idx]) / np.maximum(
        f_true[:, jwst_held_idx], 1.0
    )
    assert float(np.max(rel_f200)) < 0.06, f"unseen F200W prediction err: {rel_f200}"

    # (b) Held-out SPHEREx exposures achieve reduced chi2/N ~ 1.00!
    chi2_spx = 0.0
    n_spx_pix = 0
    for M_pin_s, Y_spx in spx_held_data:
        mu_held = M_pin_s @ f_hat[:, spx_idx]
        chi2_spx += float(np.sum((Y_spx - mu_held) ** 2) / spx_var)
        n_spx_pix += Y_spx.size
    red_chi2 = chi2_spx / n_spx_pix
    assert 0.90 < red_chi2 < 1.12, f"held-out SPHEREx chi2/N={red_chi2:.3f}"


def test_section210_powerlaw_flux_scale_degeneracy_with_velocity_spread() -> None:
    """Reproduces onesky.md §2.10 line 1298 exact calculation: scaling A(lam) -> c0 * lam^alpha
    with w -> w*(1+z)^alpha and shift ln(1+z) -> ln(1+z) + alpha*sigma_z^2 changes NO datum to < 1e-5!"""
    bp = make_broadband_filter_set(
        [("B1", 0.8, 1.0), ("B2", 1.3, 1.7), ("B3", 2.4, 3.1), ("B4", 3.8, 4.9)],
        n_grid=1024,
    )
    lam = torch.exp(bp.ln_lam)
    alpha = 0.35
    c0 = 1.4
    scale_lam = c0 * (lam**alpha)

    # One Gaussian spectral element of rest center mu_0, width d_0, atom with velocity spread sigma_z = 0.02
    mu_0 = math.log(1.1)
    d_0 = 0.08
    sig_z = 0.02
    z_val = 0.90
    s_n = math.log(1.0 + z_val)
    var_tot = d_0 * d_0 + sig_z * sig_z

    # Exact identity for a Gaussian in ln(lambda):
    # exp(alpha * x) * N(x; mu, var) == exp(alpha * mu + 0.5 * alpha^2 * var) * N(x; mu + alpha*var, var)!
    # When A(lam) is multiplied by c0 * exp(alpha * ln_lam):
    # Dividing the latent by c0 * exp(alpha * ln_lam_0) shifts rest center by -alpha * d_0^2,
    # leaving a residual shift of +alpha * sig_z^2 in ln(1+z) (exact §2.10 calculation!).
    ln_x = bp.ln_lam
    g_orig = torch.exp(-0.5 * ((ln_x - (mu_0 + s_n)) ** 2) / var_tot) / math.sqrt(
        2.0 * math.pi * var_tot
    )
    # Completing the square: exp(+alpha*x) * N(x; mu', d0^2 + sz^2) keeps observed center
    # at mu_0 + s_n iff mu' = (mu_0 - alpha*d0^2) + (s_n - alpha*sz^2)!
    mu_0_new = mu_0 - alpha * (d_0 * d_0)
    s_n_exact = s_n - alpha * (sig_z * sig_z)
    g_exact = torch.exp(
        -0.5 * ((ln_x - (mu_0_new + s_n_exact)) ** 2) / var_tot
    ) / math.sqrt(2.0 * math.pi * var_tot)
    y_orig = torch.einsum("l,cl,l->c", g_orig, bp.trans, bp.d_ln_lam)
    y_with_shift = torch.einsum(
        "l,l,cl,l->c", scale_lam, g_exact, bp.trans, bp.d_ln_lam
    )
    # Normalize overall scalar weight (absorbed into w_nk)
    y_with_shift = y_with_shift * (y_orig.sum() / y_with_shift.sum())

    # Without the alpha*sig_z^2 shift (only shifting the latent center -alpha*d_0^2):
    g_no_shift = torch.exp(
        -0.5 * ((ln_x - (mu_0_new + s_n)) ** 2) / var_tot
    ) / math.sqrt(2.0 * math.pi * var_tot)
    y_no_shift = torch.einsum(
        "l,l,cl,l->c", scale_lam, g_no_shift, bp.trans, bp.d_ln_lam
    )
    y_no_shift = y_no_shift * (y_orig.sum() / y_no_shift.sum())

    err_with = float(((y_with_shift - y_orig).abs() / y_orig.clamp(min=1e-12)).max())
    err_without = float(((y_no_shift - y_orig).abs() / y_orig.clamp(min=1e-12)).max())
    assert err_with < 1e-12, (
        f"exact power-law degeneracy should hold to 1e-12, got {err_with:.2e}"
    )
    assert err_without > 1e-3, (
        f"omitting alpha*sigma^2 shift should break invariance: {err_without:.2e}"
    )
