"""Track 4 tests: TiledFreeFormFFTF6 analytic grads, device-native FISTA, float32 RAM, halo tiling."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

_THIS = Path(__file__).resolve().parent
_T1 = _THIS.parent / "test1_f6"
for p in (str(_THIS), str(_T1)):
    if p not in sys.path:
        sys.path.insert(0, p)

from candidate_b_freeform import FreeFormFFTF6, TiledFreeFormFFTF6  # noqa: E402
from psf_models import (  # noqa: E402
    make_gaussian_optical_psf,
    make_nircam_synthetic_optical_psf,
)
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _bind_shared_ops,
    _compute_effective_weights,
    _fit_weights_convex,
    _render_exposure,
    run_stage1_solver,
    solve_tiled_halo_sky,
)


def test_tiled_transpose_with_coords_and_kernel_grad_exact_parity() -> None:
    """TiledFreeFormFFTF6 forward, transpose, transpose_with_coords, and kernel_grad_h0 match full-frame."""
    basis = make_gaussian_optical_psf(
        sigma_pix=0.95, oversample=4, half_native=8, with_modes=True
    )
    H, W = 64, 64

    # Mix of exact points and elliptical extended atoms placed right across tile seams (x=32, y=32)
    pos_np = np.array(
        [
            [31.7, 32.2],  # exact point right on corner of all 4 tiles
            [32.0, 15.4],  # exact point on vertical seam
            [18.3, 31.9],  # elliptical extended atom straddling horizontal seam
            [47.5, 48.1],  # interior extended atom
            [12.2, 14.8],  # interior point
        ],
        dtype=np.float64,
    )
    cov_np = np.zeros((5, 2, 2), dtype=np.float64)
    cov_np[2] = np.array([[1.4, 0.35], [0.35, 0.9]])
    cov_np[3] = np.array([[2.0, -0.4], [-0.4, 1.6]])
    S_np = np.array(
        [
            [120.0, 10.0, -4.0],
            [80.0, -5.0, 6.0],
            [150.0, 15.0, -9.0],
            [95.0, -8.0, 3.0],
            [60.0, 4.0, -2.0],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(123)
    img_np = rng.normal(size=(H, W))

    # Point atoms (level-0 pyramid) match to < 1e-13 in fp64; level-1 pyramid extended atoms
    # match to < 1e-7 in fp64 (coarse-grid Nyquist aliasing ~3e-9 across distinct tile FFT sizes).
    for dtype, tol in [(torch.float64, 1e-7), (torch.float32, 2e-4)]:
        op_full = FreeFormFFTF6(
            basis, H, W, oversample=3, sigma_g=0.95, device="cpu", dtype=dtype
        )
        op_tile = TiledFreeFormFFTF6(
            basis,
            H,
            W,
            tile_size=32,
            halo_native=None,
            oversample=3,
            sigma_g=0.95,
            device="cpu",
            dtype=dtype,
        )
        pos_t = torch.as_tensor(pos_np, dtype=dtype)
        cov_t = torch.as_tensor(cov_np, dtype=dtype)
        S_t = torch.as_tensor(S_np, dtype=dtype)
        img_t = torch.as_tensor(img_np, dtype=dtype)

        f_full = op_full.forward(pos_t, cov_t, S_t)
        f_tile = op_tile.forward(pos_t, cov_t, S_t)
        rel_fwd = float(
            (f_full - f_tile).abs().max() / f_full.abs().max().clamp(min=1e-12)
        )
        assert rel_fwd < tol, f"tiled forward mismatch ({dtype}): {rel_fwd:.2e}"

        t_full = op_full.transpose(pos_t, cov_t, img_t)
        t_tile = op_tile.transpose(pos_t, cov_t, img_t)
        rel_tr = float(
            (t_full - t_tile).abs().max() / t_full.abs().max().clamp(min=1e-12)
        )
        assert rel_tr < tol, f"tiled transpose mismatch ({dtype}): {rel_tr:.2e}"

        gS_f, gp_f, gc_f = op_full.transpose_with_coords(pos_t, cov_t, S_t, img_t)
        gS_t, gp_t, gc_t = op_tile.transpose_with_coords(pos_t, cov_t, S_t, img_t)
        for name, a, b in [
            ("grad_S", gS_f, gS_t),
            ("grad_pos", gp_f, gp_t),
            ("grad_cov", gc_f, gc_t),
        ]:
            rel = float((a - b).abs().max() / a.abs().max().clamp(min=1e-12))
            assert rel < tol, f"tiled {name} mismatch ({dtype}): {rel:.2e}"

        gh_f = op_full.kernel_grad_h0(pos_t, cov_t, S_t[:, 0], img_t)
        gh_t = op_tile.kernel_grad_h0(pos_t, cov_t, S_t[:, 0], img_t)
        rel_gh = float((gh_f - gh_t).abs().max() / gh_f.abs().max().clamp(min=1e-12))
        assert rel_gh < tol, f"tiled kernel_grad_h0 mismatch ({dtype}): {rel_gh:.2e}"

        # Synchronized update_h0 keeps all unique tile operators identical to full-frame
        delta = 1e-3 * gh_f / gh_f.abs().max().clamp(min=1e-12)
        op_full.update_h0(op_full.h_k[0] - delta, project_gauge=True)
        op_tile.update_h0(op_tile.h_k[0] - delta, project_gauge=True)
        assert float((op_full.h_k[0] - op_tile.h_k[0]).abs().max()) < tol
        f_full2 = op_full.forward(pos_t, cov_t, S_t)
        f_tile2 = op_tile.forward(pos_t, cov_t, S_t)
        rel_fwd2 = float(
            (f_full2 - f_tile2).abs().max() / f_full2.abs().max().clamp(min=1e-12)
        )
        assert rel_fwd2 < tol


def _make_synthetic_scene(
    H: int = 64,
    W: int = 64,
    n_exp: int = 3,
    pix_scale: float = 0.05,
    seed: int = 42,
    store_dtype: str = "float64",
) -> tuple[list[ExposureSpec], SkyAtoms, np.ndarray]:
    """Generate a multi-exposure dithered synthetic field with stars straddling x=0 seam."""
    rng = np.random.default_rng(seed)
    basis = make_nircam_synthetic_optical_psf(
        band="F090W", oversample=4, half_native=8, n_zernike_modes=0, pupil_grid=128
    )
    # 5 sources: 4 exact points (two flanking X=0 seam + one ON X=0) and 1 extended galaxy
    true_pos = np.array(
        [
            [-0.80, -0.55],
            [-0.07, 0.35],  # just left of X=0 seam (1.4 px)
            [0.00, -0.45],  # right ON X=0 seam
            [0.10, 0.12],  # just right of X=0 seam (2.0 px)
            [0.85, 0.60],  # extended galaxy
        ],
        dtype=np.float64,
    )
    true_cov = np.zeros((5, 2, 2), dtype=np.float64)
    s_gal = 2.0 * pix_scale
    true_cov[4] = np.array([[s_gal * s_gal, 0.0], [0.0, s_gal * s_gal]])
    true_is_pt = np.array([True, True, True, True, False], dtype=bool)
    true_w = np.array([[650.0], [500.0], [580.0], [450.0], [1800.0]], dtype=np.float64)
    true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros((5, 2), dtype=np.float64),
        cov_sky=true_cov,
        is_point=true_is_pt,
        weights=true_w,
        birth_order=np.zeros(5, dtype=np.int64),
    )

    dithers = [(0.0, 0.0), (0.45, -0.35), (-0.30, 0.50)]
    rots = [0.0, 0.08, -0.06]
    bgs = np.array([12.0, 15.5, 9.2], dtype=np.float64)[:n_exp]
    cfg_gen = Stage1Config(device="cpu", dtype="float64")
    arr_dt = np.float32 if store_dtype == "float32" else np.float64

    exps: list[ExposureSpec] = []
    for i in range(n_exp):
        wcs = LinearTangentWCS(
            H=H,
            W=W,
            pix_scale_arcsec=pix_scale,
            rot_rad=rots[i % len(rots)],
            shift_pix=dithers[i % len(dithers)],
        )
        var0 = np.full((H, W), 1.0, dtype=np.float64)
        mask = np.ones((H, W), dtype=bool)
        dummy = ExposureSpec(
            name=f"exp_{i}",
            y=np.zeros((H, W), dtype=np.float64),
            mask=mask,
            var0=var0,
            basis=basis,
            wcs=wcs,
            band_idx=0,
            kernel_group="moffat_b0",
        )
        mu = _render_exposure(true_atoms, dummy, float(bgs[i]), cfg_gen)
        y = mu + rng.normal(scale=np.sqrt(var0))
        exps.append(
            ExposureSpec(
                name=f"exp_{i}",
                y=y.astype(arr_dt, copy=False),
                mask=mask,
                var0=var0.astype(arr_dt, copy=False),
                basis=basis,
                wcs=wcs,
                band_idx=0,
                kernel_group="moffat_b0",
            )
        )
    return exps, true_atoms, bgs


def test_device_native_fista_exact_parity_vs_streaming_and_float32() -> None:
    """Staged device-native FISTA matches streaming fallback to < 1e-12, and float32 storage stays < 1e-4."""
    exps_64, true_atoms, true_bg = _make_synthetic_scene(store_dtype="float64", seed=17)
    exps_32, _, _ = _make_synthetic_scene(store_dtype="float32", seed=17)

    cfg_staged = Stage1Config(
        device="cpu", dtype="float64", fista_device_budget_mb=2048.0, weight_iters=250
    )
    cfg_stream = Stage1Config(
        device="cpu", dtype="float64", fista_device_budget_mb=0.0, weight_iters=250
    )
    _bind_shared_ops(exps_64, cfg_staged)
    _bind_shared_ops(exps_32, cfg_staged)

    init_atoms = true_atoms.copy()
    init_atoms.weights = np.full_like(true_atoms.weights, 100.0)
    bg0 = np.zeros(len(exps_64), dtype=np.float64)
    w_eff_64 = [
        _compute_effective_weights(e, np.zeros_like(e.y, dtype=np.float64), False)[2]
        for e in exps_64
    ]
    w_eff_32 = [
        _compute_effective_weights(e, np.zeros_like(e.y, dtype=np.float64), False)[2]
        for e in exps_32
    ]

    t0 = time.perf_counter()
    w_staged, bg_staged, mods_staged, info_staged = _fit_weights_convex(
        init_atoms, bg0, exps_64, w_eff_64, cfg_staged
    )
    dt_staged = time.perf_counter() - t0

    t1 = time.perf_counter()
    w_stream, bg_stream, mods_stream, info_stream = _fit_weights_convex(
        init_atoms, bg0, exps_64, w_eff_64, cfg_stream
    )
    dt_stream = time.perf_counter() - t1

    assert np.max(np.abs(w_staged - w_stream)) < 1e-12
    assert np.max(np.abs(bg_staged - bg_stream)) < 1e-12
    for m1, m2 in zip(mods_staged, mods_stream):
        assert np.max(np.abs(m1 - m2)) < 1e-12
    assert info_staged["iters"] == info_stream["iters"]
    assert dt_staged >= 0.0 and dt_stream >= 0.0

    # Float32 exposure array storage halves CPU RAM while matching float64 fit to < 1e-4 relative
    assert exps_32[0].y.dtype == np.float32
    assert exps_32[0].var0.dtype == np.float32
    w_f32, bg_f32, _, _ = _fit_weights_convex(
        init_atoms, bg0, exps_32, w_eff_32, cfg_staged
    )
    rel_w32 = float(np.max(np.abs(w_f32 - w_staged) / np.maximum(w_staged, 1.0)))
    assert rel_w32 < 1e-4, f"float32 storage flux drift too large: {rel_w32:.2e}"
    assert float(np.max(np.abs(bg_f32 - bg_staged))) < 1e-4


def test_stage1_tiled_operator_parity_with_full_frame() -> None:
    """run_stage1_solver with tile_size=32 matches full-frame run_stage1_solver cleanly."""
    exps_full, true_atoms, _ = _make_synthetic_scene(seed=31)
    exps_tile, _, _ = _make_synthetic_scene(seed=31)

    cfg_full = Stage1Config(
        k_sigma=5.0,
        max_rounds=8,
        trial_orders_pix=(4.0, 2.0, 0.0),
        tile_size=None,
        device="cpu",
        dtype="float64",
    )
    cfg_tile = Stage1Config(
        k_sigma=5.0,
        max_rounds=8,
        trial_orders_pix=(4.0, 2.0, 0.0),
        tile_size=32,
        device="cpu",
        dtype="float64",
    )
    res_full = run_stage1_solver(exps_full, cfg_full)
    res_tile = run_stage1_solver(exps_tile, cfg_tile)

    assert isinstance(exps_tile[0].f6_op, TiledFreeFormFFTF6)
    assert res_full.converged and res_tile.converged
    assert res_full.atoms.n_atoms == true_atoms.n_atoms
    assert res_tile.atoms.n_atoms == res_full.atoms.n_atoms

    # Match recovered atoms by position
    for i in range(res_full.atoms.n_atoms):
        d = np.hypot(
            res_tile.atoms.pos_sky[:, 0] - res_full.atoms.pos_sky[i, 0],
            res_tile.atoms.pos_sky[:, 1] - res_full.atoms.pos_sky[i, 1],
        )
        j = int(np.argmin(d))
        assert float(d[j]) < 1e-3, f"tiled pos diff: {d[j]:.2e}"
        rel_f = abs(res_tile.atoms.weights[j, 0] - res_full.atoms.weights[i, 0]) / max(
            res_full.atoms.weights[i, 0], 1.0
        )
        assert rel_f < 1e-3, f"tiled flux diff: {rel_f:.2e}"


def test_solve_tiled_halo_sky_zero_seam_duplicates() -> None:
    """solve_tiled_halo_sky splits across a star-rich seam with ZERO double births and matching fluxes."""
    exps_full, true_atoms, _ = _make_synthetic_scene(seed=99)
    exps_halo, _, _ = _make_synthetic_scene(seed=99)

    cfg = Stage1Config(
        k_sigma=5.0,
        max_rounds=8,
        trial_orders_pix=(4.0, 2.0, 0.0),
        device="cpu",
        dtype="float64",
    )
    res_full = run_stage1_solver(exps_full, cfg)

    # Split field right along X = 0.0" (with 3 true stars at X = -0.07", 0.00", +0.10"!)
    tile_boxes = [
        (-2.0, 0.0, -2.0, 2.0),  # left half-open tile: X in [-2.0, 0.0)
        (0.0, 2.0, -2.0, 2.0),  # right half-open tile: X in [0.0, 2.0)
    ]
    res_halo = solve_tiled_halo_sky(exps_halo, tile_boxes, halo_arcsec=0.65, cfg=cfg)

    assert res_full.converged and res_halo.converged
    assert res_full.atoms.n_atoms == true_atoms.n_atoms == 5
    # Zero double births across the seam!
    assert res_halo.atoms.n_atoms == true_atoms.n_atoms, (
        f"expected {true_atoms.n_atoms} atoms (zero seam duplicates), got {res_halo.atoms.n_atoms}"
    )

    # Verify every true star & galaxy is recovered cleanly without seam flux bias
    for i in range(true_atoms.n_atoms):
        d = np.hypot(
            res_halo.atoms.pos_sky[:, 0] - true_atoms.pos_sky[i, 0],
            res_halo.atoms.pos_sky[:, 1] - true_atoms.pos_sky[i, 1],
        )
        j = int(np.argmin(d))
        assert float(d[j]) < 0.015, f"atom {i} pos err: {d[j]:.4f} arcsec"
        rel_f = abs(res_halo.atoms.weights[j, 0] - true_atoms.weights[i, 0]) / max(
            true_atoms.weights[i, 0], 1.0
        )
        assert rel_f < 0.04, f"atom {i} flux err vs truth: {rel_f:.3f}"

        # Also compare directly against full-frame solve (should match to < 1%)
        d_f = np.hypot(
            res_full.atoms.pos_sky[:, 0] - true_atoms.pos_sky[i, 0],
            res_full.atoms.pos_sky[:, 1] - true_atoms.pos_sky[i, 1],
        )
        jf = int(np.argmin(d_f))
        rel_vs_full = abs(
            res_halo.atoms.weights[j, 0] - res_full.atoms.weights[jf, 0]
        ) / max(res_full.atoms.weights[jf, 0], 1.0)
        assert rel_vs_full < 0.01, (
            f"atom {i} halo vs full-frame flux diff: {rel_vs_full:.4f}"
        )


def test_stage1_anisotropic_ellipse_recovery_vs_isotropic() -> None:
    """SPD(2) anisotropic covariance slide recovers an inclined elliptical galaxy as ONE atom."""
    rng = np.random.default_rng(77)
    H, W = 64, 64
    pix_scale = 0.05
    basis = make_nircam_synthetic_optical_psf(
        band="F090W", oversample=4, half_native=8, n_zernike_modes=0, pupil_grid=128
    )
    # Strongly elongated galaxy: major=3.5 px, minor=1.1 px (b/a=0.31), PA=35 deg
    theta = np.deg2rad(35.0)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    maj = 3.5 * pix_scale
    min_a = 1.1 * pix_scale
    C_true = R @ np.diag([maj * maj, min_a * min_a]) @ R.T

    true_atoms = SkyAtoms(
        pos_sky=np.array([[0.15, -0.10]], dtype=np.float64),
        vel_sky=np.zeros((1, 2), dtype=np.float64),
        cov_sky=C_true[None, :, :],
        is_point=np.array([False]),
        weights=np.array([[2400.0]], dtype=np.float64),
        birth_order=np.array([0], dtype=np.int64),
    )

    cfg_gen = Stage1Config(device="cpu", dtype="float64")
    exps_aniso: list[ExposureSpec] = []
    exps_iso: list[ExposureSpec] = []
    for i, (dx, dy, rot) in enumerate(
        [(0.0, 0.0, 0.0), (0.35, -0.25, 0.12), (-0.4, 0.3, -0.09)]
    ):
        wcs = LinearTangentWCS(
            H=H, W=W, pix_scale_arcsec=pix_scale, rot_rad=rot, shift_pix=(dx, dy)
        )
        var0 = np.full((H, W), 1.0, dtype=np.float64)
        mask = np.ones((H, W), dtype=bool)
        dummy = ExposureSpec(
            name=f"gal_{i}",
            y=np.zeros((H, W)),
            mask=mask,
            var0=var0,
            basis=basis,
            wcs=wcs,
            band_idx=0,
            kernel_group="gal_f090",
        )
        mu = _render_exposure(true_atoms, dummy, 10.0, cfg_gen)
        y = mu + rng.normal(scale=1.0, size=(H, W))
        for dst in (exps_aniso, exps_iso):
            dst.append(
                ExposureSpec(
                    name=f"gal_{i}",
                    y=y.copy(),
                    mask=mask.copy(),
                    var0=var0.copy(),
                    basis=basis,
                    wcs=LinearTangentWCS(
                        H=H,
                        W=W,
                        pix_scale_arcsec=pix_scale,
                        rot_rad=rot,
                        shift_pix=(dx, dy),
                    ),
                    band_idx=0,
                    kernel_group="gal_f090",
                )
            )

    cfg_aniso = Stage1Config(
        k_sigma=5.0,
        max_rounds=8,
        trial_orders_pix=(4.0, 2.0, 0.0),
        allow_anisotropic_cov=True,
        slide_steps=10,
    )
    cfg_iso = Stage1Config(
        k_sigma=5.0,
        max_rounds=8,
        trial_orders_pix=(4.0, 2.0, 0.0),
        allow_anisotropic_cov=False,
        slide_steps=10,
    )
    res_aniso = run_stage1_solver(exps_aniso, cfg_aniso)
    res_iso = run_stage1_solver(exps_iso, cfg_iso)

    assert res_aniso.converged
    # Anisotropic SPD(2) slide recovers the entire elongated galaxy as EXACTLY 1 elliptical atom!
    assert res_aniso.atoms.n_atoms == 1, (
        f"expected 1 elliptical atom, got {res_aniso.atoms.n_atoms}"
    )
    # Whereas isotropic-only slide is forced to fragment it into multiple round blobs!
    assert res_iso.atoms.n_atoms >= 3, (
        f"expected isotropic fragmentation (>=3), got {res_iso.atoms.n_atoms}"
    )

    # Verify recovered ellipse covariance (major, minor, PA) and flux match truth!
    C_rec = res_aniso.atoms.cov_sky[0]
    ev_t, U_t = np.linalg.eigh(C_true)
    ev_r, U_r = np.linalg.eigh(C_rec)
    assert abs(np.sqrt(ev_r[1]) - maj) / maj < 0.04
    assert abs(np.sqrt(ev_r[0]) - min_a) / min_a < 0.06
    # Major-axis eigenvector alignment |cos(dtheta)| > 0.995 (< 6 deg error)
    assert abs(float(np.dot(U_r[:, 1], U_t[:, 1]))) > 0.995
    assert abs(float(res_aniso.atoms.weights[0, 0]) - 2400.0) / 2400.0 < 0.02
    # Strictly better criterion (fewer atoms AND equal or lower 2*NLL)
    assert (
        res_aniso.stopping_certificate["final_criterion"]
        < res_iso.stopping_certificate["final_criterion"] - 40.0
    )
