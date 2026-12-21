"""Full-detector GPU Test 2 runner for One Sky Version 7 + v7b (onesky.md §2.6, §11.1).

Executes the frozen Test 2 validation suites on real 2048x2048 JWST NIRCam and 1014x1014
HST WFC3/IR exposures under Protocol v2 (score_v2.py):

  1. `--suite pure_noise`:
     Real 2048x2048 NRCBLONG/F277W footprints, TAN-SIP WCS, var0, and DQ masks from
     `splits_v2_LMC.json`, with pixel values replaced by pure N(bg, var0) noise (2 seeds).
     Measures false birth rate per area vs k_sigma expectation and summed residual bias.

  2. `--suite lmc_f277w`:
     Full 2048x2048 crowded LMC NRCBLONG/F277W (25 train = 20 BRIGHT1/g5 + 5 RAPID/g2;
     12 tune = 6 BRIGHT1/g5 + 6 RAPID/g2; nested fold_A=6, fold_B=6).
     - Coarse visit registration via Padfield masked normalized xcorr (up to 3.5").
     - Frozen train-only median coadd reference (`coadd_ref`) for Protocol v2 classes & baseline.
     - Arm 2a (fixed official NRCB5/F277W PSF): 2 seeds (empty + perturbed) + gain-birth ablation.
     - Arm 2b (free compact kernel h_k[0] from official start): 2 seeds (Check 0b exact points).
     - Fold-A births -> Fold-B confirmation per order & blank-sky bias.
     - Protocol v2 scoring on held-out `tune` (overall + BRIGHT1/g5 + RAPID/g2 + 2D cross-power).

  3. `--suite smacs_joint`:
     Full-detector multi-instrument SMACS 0723: NIRCam NRCBLONG/F277W (2048x2048, train=5, tune=2)
     + overlapping HST WFC3/IR F160W (1014x1014, train=15, tune=3, 9.41-yr baseline).
     - Joint static (2 seeds), joint proper motion (F2, 2 seeds), and joint Arm 2b free kernel.
     - Fold-A -> Fold-B confirmation per order (points + galaxies + ICL) & blank-sky bias.
     - Protocol v2 scoring separately per instrument (`NIRCAM/F277W`, `WFC3_IR/F160W`).

Strictly keeps `untouched` splits sealed unless `--include-untouched` is explicitly passed.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_P2_DIR = _HERE.parent / "protocol_v2"
for _p in (str(_HERE), str(_T1_DIR), str(_P2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from real_loader import load_real_exposure, register_exposures_xcorr  # noqa: E402
from score_v2 import (  # noqa: E402
    ExposureDatum,
    MethodPrediction,
    radial_cross_power,
    score_exposures,
    summarize_seeds,
)
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    SkyAtoms,
    Stage1Config,
    Stage1Result,
    _bind_shared_ops,
    _compute_effective_weights,
    _fit_weights_convex,
    _render_exposure,
    model_variance,
    run_stage1_solver,
)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _clone_exposures(
    exps: list[ExposureSpec], *, share_ops: bool = False
) -> list[ExposureSpec]:
    """Shallow-clone ExposureSpec list with isolated WCS copies (so shift/kernel updates never leak across runs)."""
    out = []
    for e in exps:
        out.append(
            ExposureSpec(
                name=e.name,
                y=e.y,
                mask=e.mask,
                var0=e.var0,
                basis=e.basis,
                wcs=copy.copy(e.wcs),
                band_idx=e.band_idx,
                epoch_yr=e.epoch_yr,
                gain_inv=e.gain_inv,
                model_err_frac=e.model_err_frac,
                var0_level=e.var0_level,
                var0_photon=e.var0_photon,
                rare_event_tail=e.rare_event_tail,
                pi_tail=e.pi_tail,
                kappa_tail=e.kappa_tail,
                bg_free=e.bg_free,
                readout_mode=e.readout_mode,
                unit_key=e.unit_key,
                f6_op=e.f6_op if share_ops else None,
                kernel_group=e.kernel_group,
                surface_brightness=e.surface_brightness,
            )
        )
    return out


def _select_split_records(
    splits_path: str,
    *,
    targets: list[tuple[str, str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str], dict[str, str]]:
    sp = json.loads(Path(splits_path).read_text())
    f2s = {rn: s for s, lst in sp["splits"].items() for rn in lst}
    f2f = {rn: s for s, lst in sp["measurement_folds"].items() for rn in lst}
    target_set = set(targets)
    selected = [
        e
        for e in sp["exposures"]
        if (e["instrument"], e["detector"], e["filter"]) in target_set
    ]
    return sp, selected, f2s, f2f


def _build_frozen_median_coadd(
    train_exps: list[ExposureSpec],
    ref_exp: ExposureSpec,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Build a strictly out-of-sample frozen median coadd on `ref_exp`'s tangent plane from `train_exps`.

    Subtracting each exposure's median background before stacking makes the median stack immune
    to per-exposure background offsets AND single-exposure cosmic rays!
    Returns (coadd_sb, coadd_valid, (xmin, xmax, ymin, ymax)).
    """
    dev = torch.device(device)
    H_r, W_r = ref_exp.y.shape
    corners = np.array(
        [[0, 0], [W_r - 1, 0], [0, H_r - 1], [W_r - 1, H_r - 1]], dtype=np.float64
    )
    c_sky = ref_exp.wcs.pixel_to_sky(corners)
    xmin, ymin = float(np.min(c_sky[:, 0])), float(np.min(c_sky[:, 1]))
    xmax, ymax = float(np.max(c_sky[:, 0])), float(np.max(c_sky[:, 1]))
    scale = float(ref_exp.wcs.pix_scale_arcsec)
    nx = max(64, min(2048, int(round((xmax - xmin) / scale)) + 1))
    ny = max(64, min(2048, int(round((ymax - ymin) / scale)) + 1))
    gx = np.linspace(xmin, xmax, nx)
    gy = np.linspace(ymin, ymax, ny)
    use_spline = (nx * ny) > 4096
    if use_spline:
        from scipy.interpolate import RectBivariateSpline

        n_c = 33
        gx_c = np.linspace(xmin, xmax, n_c)
        gy_c = np.linspace(ymin, ymax, n_c)
        YYc, XXc = np.meshgrid(gy_c, gx_c, indexing="ij")
        sky_pts_c = np.stack([XXc.ravel(), YYc.ravel()], axis=-1)
    else:
        YY, XX = np.meshgrid(gy, gx, indexing="ij")
        sky_pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)

    stack = np.full((len(train_exps), ny, nx), np.nan, dtype=np.float32)
    for i, exp in enumerate(train_exps):
        if use_spline:
            pc = (
                exp.wcs.sky_to_pixel(sky_pts_c)
                if hasattr(exp.wcs, "sky_to_pixel")
                else exp.wcs.sky_to_pixel_and_jacobian(sky_pts_c)[0]
            ).reshape(n_c, n_c, 2)
            px_2d = RectBivariateSpline(gy_c, gx_c, pc[:, :, 0], kx=3, ky=3)(gy, gx)
            py_2d = RectBivariateSpline(gy_c, gx_c, pc[:, :, 1], kx=3, ky=3)(gy, gx)
        else:
            p = (
                exp.wcs.sky_to_pixel(sky_pts)
                if hasattr(exp.wcs, "sky_to_pixel")
                else exp.wcs.sky_to_pixel_and_jacobian(sky_pts)[0]
            )
            px_2d = p[:, 0].reshape(ny, nx)
            py_2d = p[:, 1].reshape(ny, nx)
        H_e, W_e = exp.y.shape
        px_n = 2.0 * px_2d / max(W_e - 1, 1) - 1.0
        py_n = 2.0 * py_2d / max(H_e - 1, 1) - 1.0
        grid = torch.as_tensor(
            np.stack([px_n, py_n], axis=-1)[None], device=dev, dtype=torch.float32
        )
        bg_e = float(np.median(exp.y[exp.mask])) if np.any(exp.mask) else 0.0
        img_t = torch.as_tensor(
            np.where(exp.mask, exp.y - bg_e, 0.0).astype(np.float32), device=dev
        )[None, None]
        msk_t = torch.as_tensor(exp.mask.astype(np.float32), device=dev)[None, None]
        pi = F.grid_sample(img_t, grid, mode="bilinear", align_corners=True)[0, 0]
        pm = F.grid_sample(msk_t, grid, mode="bilinear", align_corners=True)[0, 0]
        ok = (pm > 0.99).cpu().numpy()
        arr = pi.cpu().numpy()
        arr[~ok] = np.nan
        stack[i] = arr

    with np.errstate(all="ignore"):
        coadd = np.nanmedian(stack, axis=0)
    valid = np.isfinite(coadd)
    coadd = np.where(valid, coadd, 0.0).astype(np.float64)
    return coadd, valid, (xmin, xmax, ymin, ymax)


def _project_coadd_to_exposure(
    coadd: np.ndarray,
    coadd_valid: np.ndarray,
    bounds: tuple[float, float, float, float],
    exp: ExposureSpec,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Re-project frozen train median coadd onto held-out exposure `exp` and fit scalar bg_e."""
    dev = torch.device(device)
    H, W = exp.y.shape
    if (H * W) > 4096:
        from scipy.interpolate import RectBivariateSpline

        n_c = 33
        gy_c = np.linspace(0.0, float(H - 1), n_c)
        gx_c = np.linspace(0.0, float(W - 1), n_c)
        YYc, XXc = np.meshgrid(gy_c, gx_c, indexing="ij")
        sky_c = exp.wcs.pixel_to_sky(
            np.stack([XXc.ravel(), YYc.ravel()], axis=-1)
        ).reshape(n_c, n_c, 2)
        ys = np.arange(H, dtype=np.float64)
        xs = np.arange(W, dtype=np.float64)
        sky_x = RectBivariateSpline(gy_c, gx_c, sky_c[:, :, 0], kx=3, ky=3)(ys, xs)
        sky_y = RectBivariateSpline(gy_c, gx_c, sky_c[:, :, 1], kx=3, ky=3)(ys, xs)
    else:
        yy, xx = np.mgrid[0:H, 0:W]
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float64)
        sky = exp.wcs.pixel_to_sky(pts)
        sky_x = sky[:, 0].reshape(H, W)
        sky_y = sky[:, 1].reshape(H, W)
    xmin, xmax, ymin, ymax = bounds
    gx_n = 2.0 * (sky_x - xmin) / max(xmax - xmin, 1e-9) - 1.0
    gy_n = 2.0 * (sky_y - ymin) / max(ymax - ymin, 1e-9) - 1.0
    grid = torch.as_tensor(
        np.stack([gx_n, gy_n], axis=-1)[None], device=dev, dtype=torch.float32
    )
    c_t = torch.as_tensor(coadd.astype(np.float32), device=dev)[None, None]
    v_t = torch.as_tensor(coadd_valid.astype(np.float32), device=dev)[None, None]
    p_c = (
        F.grid_sample(c_t, grid, mode="bilinear", align_corners=True)[0, 0]
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    p_v = (
        (F.grid_sample(v_t, grid, mode="bilinear", align_corners=True)[0, 0] > 0.99)
        .cpu()
        .numpy()
    )
    # Fit ONLY 1 scalar background bg_e on valid pixels (using 1/var0 weights, immune to y-dependent variance)
    ok = exp.mask & p_v
    if np.any(ok):
        w = 1.0 / np.maximum(exp.var0[ok], 1e-30)
        bg = float(np.sum(w * (exp.y[ok] - p_c[ok])) / np.sum(w))
    else:
        bg = 0.0
    return p_c + bg, p_v


def _predict_heldout_exposure(
    atoms: SkyAtoms,
    exp: ExposureSpec,
    cfg: Stage1Config,
    t0_yr: float,
    learned_h0: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render frozen sky atoms (and optional learned Arm 2b kernel) on held-out exposure `exp`.

    Fits ONLY 1 scalar background offset `bg_e` analytically on valid pixels using 1/var0 weights
    (with robust Huber/IRLS background pass if exp.rare_event_tail so cosmic rays don't bias bg_e).
    Returns (mu_pred, V_pred) strictly under the model variance law.
    """
    if exp.f6_op is None:
        _bind_shared_ops([exp], cfg)
    assert exp.f6_op is not None
    if learned_h0:
        kkey = exp.kernel_group or exp.basis.name
        if kkey in learned_h0:
            exp.f6_op.update_h0(
                torch.as_tensor(
                    learned_h0[kkey], device=exp.f6_op.device, dtype=exp.f6_op.dtype
                ),
                project_gauge=False,
            )

    sky_img = _render_exposure(atoms, exp, 0.0, cfg, t0_yr=t0_yr)
    if np.any(exp.mask):
        diff = exp.y[exp.mask] - sky_img[exp.mask]
        # Robust median init + one inverse-var0 pass excluding >5 sigma positive CR hits
        bg_med = float(np.median(diff))
        sig0 = np.sqrt(np.maximum(exp.var0[exp.mask], 1e-30))
        inlier = (diff - bg_med) < 5.0 * sig0
        if np.any(inlier):
            w = 1.0 / np.maximum(exp.var0[exp.mask][inlier], 1e-30)
            bg = float(np.sum(w * diff[inlier]) / np.sum(w))
        else:
            bg = bg_med
    else:
        bg = 0.0
    mu = sky_img + bg
    V = np.maximum(model_variance(exp, mu), 1e-30)
    return mu, V


def _make_perturbed_seed(
    ref_exp: ExposureSpec,
    n_bands: int,
    n_init: int = 48,
    seed: int = 202,
) -> SkyAtoms:
    """Create a deliberately messy second seed (random wide + point atoms) to verify seed convergence."""
    rng = np.random.default_rng(seed)
    H, W = ref_exp.y.shape
    px = rng.uniform(0.08 * W, 0.92 * W, size=n_init)
    py = rng.uniform(0.08 * H, 0.92 * H, size=n_init)
    pos_sky = ref_exp.wcs.pixel_to_sky(np.stack([px, py], axis=-1))
    scale = float(ref_exp.wcs.pix_scale_arcsec)
    is_pt = np.arange(n_init) % 2 == 0
    cov = np.zeros((n_init, 2, 2), dtype=np.float64)
    for i in range(n_init):
        if not is_pt[i]:
            s = float(rng.uniform(2.0, 10.0)) * scale
            cov[i] = np.array([[s * s, 0.0], [0.0, s * s]])
    med_sig = (
        float(np.sqrt(np.median(ref_exp.var0[ref_exp.mask])))
        if np.any(ref_exp.mask)
        else 1.0
    )
    # Convert surface brightness noise scale to flux scale
    flux_scale = med_sig * (scale * scale) if ref_exp.surface_brightness else med_sig
    w = rng.uniform(5.0, 25.0, size=(n_init, n_bands)) * flux_scale
    return SkyAtoms(
        pos_sky=pos_sky,
        vel_sky=np.zeros((n_init, 2), dtype=np.float64),
        cov_sky=cov,
        is_point=is_pt,
        weights=w,
        birth_order=np.zeros(n_init, dtype=np.int64),
    )


def _cell_light_agreement(
    atoms_a: SkyAtoms,
    atoms_b: SkyAtoms,
    ref_exp: ExposureSpec,
    n_cells_side: int = 16,
    band_idx: int = 0,
) -> dict[str, Any]:
    """Compare two independent seeds as total light per coarse sky cell and per atom scale."""
    H, W = ref_exp.y.shape
    corners = np.array(
        [[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], dtype=np.float64
    )
    c_sky = ref_exp.wcs.pixel_to_sky(corners)
    xmin, ymin = float(np.min(c_sky[:, 0])), float(np.min(c_sky[:, 1]))
    xmax, ymax = float(np.max(c_sky[:, 0])), float(np.max(c_sky[:, 1]))

    def _grid_flux(at: SkyAtoms) -> np.ndarray:
        g = np.zeros((n_cells_side, n_cells_side), dtype=np.float64)
        if at.n_atoms == 0:
            return g
        ix = np.floor(
            (at.pos_sky[:, 0] - xmin) / max(xmax - xmin, 1e-9) * n_cells_side
        ).astype(int)
        iy = np.floor(
            (at.pos_sky[:, 1] - ymin) / max(ymax - ymin, 1e-9) * n_cells_side
        ).astype(int)
        ok = (ix >= 0) & (ix < n_cells_side) & (iy >= 0) & (iy < n_cells_side)
        np.add.at(g, (iy[ok], ix[ok]), at.weights[ok, band_idx])
        return g

    ga = _grid_flux(atoms_a)
    gb = _grid_flux(atoms_b)
    tot_a = float(ga.sum())
    tot_b = float(gb.sum())
    l1_rel = float(np.sum(np.abs(ga - gb)) / max(0.5 * (tot_a + tot_b), 1e-30))
    bright_cells = (ga + gb) > 0.01 * np.max(ga + gb)
    med_cell_rel = (
        float(
            np.median(
                np.abs(ga[bright_cells] - gb[bright_cells])
                / np.maximum(0.5 * (ga[bright_cells] + gb[bright_cells]), 1e-30)
            )
        )
        if np.any(bright_cells)
        else 0.0
    )

    # Light by scale bin (exact point vs compact <2px vs mid 2-6px vs wide >=6px)
    scale = float(ref_exp.wcs.pix_scale_arcsec)

    def _by_scale(at: SkyAtoms) -> dict[str, dict[str, float]]:
        out = {}
        if at.n_atoms == 0:
            for lbl in ("exact_point_C0", "compact_lt2px", "mid_2to6px", "wide_ge6px"):
                out[lbl] = {"n_atoms": 0, "flux": 0.0, "flux_share": 0.0}
            return out
        sig_px = (
            np.sqrt(0.5 * np.maximum(at.cov_sky[:, 0, 0] + at.cov_sky[:, 1, 1], 0.0))
            / scale
        )
        w = at.weights[:, band_idx]
        wtot = max(float(w.sum()), 1e-30)
        bins = {
            "exact_point_C0": at.is_point,
            "compact_lt2px": (~at.is_point) & (sig_px < 2.0),
            "mid_2to6px": (~at.is_point) & (sig_px >= 2.0) & (sig_px < 6.0),
            "wide_ge6px": (~at.is_point) & (sig_px >= 6.0),
        }
        for lbl, m in bins.items():
            out[lbl] = {
                "n_atoms": int(np.sum(m)),
                "flux": float(w[m].sum()),
                "flux_share": float(w[m].sum() / wtot),
            }
        return out

    return {
        "n_cells_side": n_cells_side,
        "total_flux_seed1": tot_a,
        "total_flux_seed2": tot_b,
        "total_flux_rel_diff": abs(tot_a - tot_b) / max(0.5 * (tot_a + tot_b), 1e-30),
        "cell_l1_rel_diff": l1_rel,
        "bright_cell_median_rel_diff": med_cell_rel,
        "scale_breakdown_seed1": _by_scale(atoms_a),
        "scale_breakdown_seed2": _by_scale(atoms_b),
    }


def _evaluate_fold_a_on_fold_b(
    res_a: Stage1Result,
    fold_b: list[ExposureSpec],
    cfg: Stage1Config,
    band_idx: int = 0,
    t0_yr: float = 0.0,
) -> dict[str, Any]:
    """Refit Fold-A atoms on completely independent Fold-B exposures: confirmation per order & blank-sky bias."""
    if not fold_b or res_a.atoms.n_atoms == 0:
        return {"n_fold_a_atoms": res_a.atoms.n_atoms, "n_fold_b_exps": len(fold_b)}
    fb = _clone_exposures(fold_b, share_ops=False)
    _bind_shared_ops(fb, cfg)
    bg_b = np.array(
        [float(np.median(e.y[e.mask])) if np.any(e.mask) else 0.0 for e in fb],
        dtype=np.float64,
    )
    # Initial model variance from Fold-A predictions on Fold B (never data-dependent!)
    mods0 = [
        _render_exposure(res_a.atoms, e, bg_b[i], cfg, t0_yr) for i, e in enumerate(fb)
    ]
    w_eff_b = [
        _compute_effective_weights(e, m, enable_rare_tail=True)[2]
        for e, m in zip(fb, mods0)
    ]
    w_b, bg_b, mods_b, fit_b = _fit_weights_convex(
        res_a.atoms, bg_b, fb, w_eff_b, cfg, t0_yr
    )

    # Compute diagonal Fisher on Fold B so we know SNR_B = w_b * sqrt(I_B) for every Fold-A atom!
    from stage1_solver import _atom_diagonal_fisher, _atoms_to_detector

    N = res_a.atoms.n_atoms
    I_b = np.zeros(N, dtype=np.float64)
    for e, w_e in zip(fb, w_eff_b):
        if e.band_idx != band_idx:
            continue
        assert e.f6_op is not None
        p_xy, C_det, _, f_fac = _atoms_to_detector(res_a.atoms, e, t0_yr)
        I_b += _atom_diagonal_fisher(e.f6_op, p_xy, C_det, w_e) * (f_fac * f_fac)
    snr_b = w_b[:, band_idx] * np.sqrt(np.maximum(I_b, 0.0))

    per_order: dict[str, Any] = {}
    for ord_idx, cell_pix in enumerate(cfg.trial_orders_pix):
        sel = res_a.atoms.birth_order == ord_idx
        n_o = int(np.sum(sel))
        if n_o == 0:
            per_order[f"ord_{ord_idx}_d{cell_pix:g}"] = {
                "n_born_A": 0,
                "n_confirmed_gt3sig": 0,
                "n_confirmed_gt0": 0,
                "confirmed_frac_gt3sig": None,
                "flux_ratio_B_over_A": None,
            }
            continue
        wa = res_a.atoms.weights[sel, band_idx]
        wb = w_b[sel, band_idx]
        sb = snr_b[sel]
        n_c3 = int(np.sum(sb >= 3.0))
        n_c0 = int(np.sum(wb > 1e-12))
        per_order[f"ord_{ord_idx}_d{cell_pix:g}"] = {
            "n_born_A": n_o,
            "n_confirmed_gt3sig": n_c3,
            "n_confirmed_gt0": n_c0,
            "confirmed_frac_gt3sig": float(n_c3 / n_o),
            "confirmed_frac_gt0": float(n_c0 / n_o),
            "median_snr_B": float(np.median(sb)),
            "flux_ratio_B_over_A": float(wb.sum() / max(float(wa.sum()), 1e-30)),
        }

    # Blank-sky residual bias on Fold B: pixels where predicted sky signal (mu - bg) < 0.2 * sqrt(var0)
    blank_pulls = []
    for e, m, b_val in zip(fb, mods_b, bg_b):
        if e.band_idx != band_idx:
            continue
        sig0 = np.sqrt(np.maximum(e.var0, 1e-30))
        blank = e.mask & (np.abs(m - b_val) < 0.2 * sig0)
        if np.any(blank):
            blank_pulls.append(
                ((e.y[blank] - m[blank]) / sig0[blank]).astype(np.float64)
            )
    if blank_pulls:
        bp = np.concatenate(blank_pulls)
        # Clip extreme >10 sigma cosmic rays when measuring Gaussian core bias, report both raw & clipped
        bp_core = bp[np.abs(bp) < 10.0]
        blank_stats = {
            "n_blank_pixels": int(bp.size),
            "raw_mean_pull": float(np.mean(bp)),
            "clipped10_mean_pull": float(np.mean(bp_core)) if bp_core.size else 0.0,
            "median_pull": float(np.median(bp)),
            "pull_nmad": float(1.4826 * np.median(np.abs(bp - np.median(bp)))),
        }
    else:
        blank_stats = {"n_blank_pixels": 0}

    return {
        "n_fold_a_atoms": N,
        "n_fold_b_exps": len(fb),
        "fold_b_kkt_max": fit_b["kkt_max"],
        "overall_confirmed_frac_gt3sig": float(np.mean(snr_b >= 3.0)),
        "overall_confirmed_frac_gt0": float(np.mean(w_b[:, band_idx] > 1e-12)),
        "per_order_confirmation": per_order,
        "blank_sky_bias_fold_b": blank_stats,
    }


def _kernel_summary_metrics(
    h0_init: np.ndarray, h0_learned: np.ndarray, osamp: int = 3
) -> dict[str, float]:
    """Quantify Arm 2b kernel change: second-moment width, peak ratio, flux & centroid gauge errors."""
    R = h0_learned.shape[0] // 2
    ax = np.arange(-R, R + 1, dtype=np.float64) / osamp
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    rr2 = xx * xx + yy * yy

    def _core_r2(h: np.ndarray) -> float:
        # Second moment inside core r <= 3 native pixels (using positive part to avoid deconvolved sidelobes)
        core = (rr2 <= 9.0) & (h > 0)
        w = h[core]
        return float(np.sum(w * rr2[core]) / max(float(np.sum(w)), 1e-30))

    phase_err = max(
        abs(float(h0_learned[py::osamp, px::osamp].sum()) - 1.0)
        for py in range(osamp)
        for px in range(osamp)
    )
    mx = float(np.sum(xx * h0_learned) / (osamp * osamp))
    my = float(np.sum(yy * h0_learned) / (osamp * osamp))
    r2_init = _core_r2(h0_init)
    r2_learn = _core_r2(h0_learned)
    return {
        "rel_l2_change": float(
            np.linalg.norm(h0_learned - h0_init)
            / max(float(np.linalg.norm(h0_init)), 1e-30)
        ),
        "peak_init": float(h0_init.max()),
        "peak_learned": float(h0_learned.max()),
        "core_rms_radius_init_px": math.sqrt(max(r2_init, 0.0)),
        "core_rms_radius_learned_px": math.sqrt(max(r2_learn, 0.0)),
        "max_phase_flux_err": phase_err,
        "centroid_x_err_px": mx,
        "centroid_y_err_px": my,
    }


def _compute_tune_cross_power(
    tune_exps: list[ExposureSpec],
    preds_by_exp: dict[str, MethodPrediction],
    ref_exp: ExposureSpec,
    device: str = "cuda",
) -> dict[str, Any]:
    """Compute 2D disjoint-unit residual cross-power between two halves of held-out tune units."""
    units = sorted({e.unit_key for e in tune_exps})
    if len(units) < 2:
        return {"skipped": "fewer than 2 tune units"}
    half_a = set(units[0::2])
    exps_a = [e for e in tune_exps if e.unit_key in half_a]
    exps_b = [e for e in tune_exps if e.unit_key not in half_a]
    if not exps_a or not exps_b:
        return {"skipped": "empty half"}

    dev = torch.device(device)
    H_r, W_r = ref_exp.y.shape
    corners = np.array(
        [[0, 0], [W_r - 1, 0], [0, H_r - 1], [W_r - 1, H_r - 1]], dtype=np.float64
    )
    c_sky = ref_exp.wcs.pixel_to_sky(corners)
    xmin, ymin = float(np.min(c_sky[:, 0])), float(np.min(c_sky[:, 1]))
    xmax, ymax = float(np.max(c_sky[:, 0])), float(np.max(c_sky[:, 1]))
    # Project onto a 512x512 common tangent grid (fast, zero-padded cleanly)
    nx, ny = 512, 512
    gx = np.linspace(xmin, xmax, nx)
    gy = np.linspace(ymin, ymax, ny)
    YY, XX = np.meshgrid(gy, gx, indexing="ij")
    sky_pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)

    def _stack_pull(sub: list[ExposureSpec]) -> tuple[np.ndarray, np.ndarray]:
        num = np.zeros((ny, nx), dtype=np.float64)
        den = np.zeros((ny, nx), dtype=np.float64)
        for e in sub:
            pred = preds_by_exp[e.name]
            v = pred.var if pred.var is not None else e.var0
            z = np.where(e.mask, (e.y - pred.mean) / np.sqrt(np.maximum(v, 1e-30)), 0.0)
            # Clip extreme >15 sigma CRs so cross-power tests sky/PSF structure, not single-hit CRs
            z = np.clip(z, -15.0, 15.0)
            p = (
                e.wcs.sky_to_pixel(sky_pts)
                if hasattr(e.wcs, "sky_to_pixel")
                else e.wcs.sky_to_pixel_and_jacobian(sky_pts)[0]
            )
            H_e, W_e = e.y.shape
            px_n = (2.0 * p[:, 0] / max(W_e - 1, 1) - 1.0).reshape(ny, nx)
            py_n = (2.0 * p[:, 1] / max(H_e - 1, 1) - 1.0).reshape(ny, nx)
            grid = torch.as_tensor(
                np.stack([px_n, py_n], axis=-1)[None], device=dev, dtype=torch.float32
            )
            zt = torch.as_tensor(z.astype(np.float32), device=dev)[None, None]
            mt = torch.as_tensor(e.mask.astype(np.float32), device=dev)[None, None]
            pz = (
                F.grid_sample(zt, grid, mode="bilinear", align_corners=True)[0, 0]
                .cpu()
                .numpy()
            )
            pm = (
                F.grid_sample(mt, grid, mode="bilinear", align_corners=True)[0, 0]
                .cpu()
                .numpy()
            )
            ok = pm > 0.99
            num[ok] += pz[ok]
            den[ok] += 1.0
        ok_all = den > 0
        avg = np.where(ok_all, num / np.maximum(den, 1.0), 0.0)
        return avg, ok_all

    ra, oka = _stack_pull(exps_a)
    rb, okb = _stack_pull(exps_b)
    return radial_cross_power(ra, rb, oka & okb, n_bins=8)


def _fit_frame_record(
    fit_exps: list[ExposureSpec],
    ref_name: str,
    tune_exps: list[ExposureSpec],
    reg_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """The shifts a fit gave its exposures, and where held-out exposures sit in its frame.

    An exposure sees the sky position r at pixel P(r + s). Before a fit, s is the offset found
    by cross-correlation against the reference exposure, whose own s is 0. The fit moves every
    training s, the reference's included. A held-out exposure registered against the reference
    is therefore at its cross-correlation offset plus the shift the fit gave the reference.
    """
    fit_shifts = {
        e.name: [float(v) for v in getattr(e.wcs, "extra_shift_sky", (0.0, 0.0))]
        for e in fit_exps
    }
    s_ref = fit_shifts.get(ref_name, [0.0, 0.0])
    ok_by_name = {str(r.get("name", "")): bool(r.get("ok", False)) for r in reg_reports}
    reports = []
    for e in tune_exps:
        sx, sy = (float(v) for v in getattr(e.wcs, "extra_shift_sky", (0.0, 0.0)))
        reports.append(
            {
                "name": e.name,
                "ok": ok_by_name.get(e.name, False),
                "dX_arcsec": sx + s_ref[0],
                "dY_arcsec": sy + s_ref[1],
                "dX_xcorr_arcsec": sx,
                "dY_xcorr_arcsec": sy,
            }
        )
    return {
        "reference_exposure": ref_name,
        "reference_shift_fit_arcsec": s_ref,
        "train_shifts_fit_arcsec": fit_shifts,
        "registration": {"frame": "fit", "reports": reports},
    }


def _save_atoms_npz(path: Path, res: Stage1Result) -> None:
    d: dict[str, Any] = {
        "pos_sky": res.atoms.pos_sky,
        "vel_sky": res.atoms.vel_sky,
        "cov_sky": res.atoms.cov_sky,
        "is_point": res.atoms.is_point,
        "weights": res.atoms.weights,
        "birth_order": res.atoms.birth_order,
        "bg": res.bg,
    }
    if res.atoms.birth_round is not None:
        d["birth_round"] = res.atoms.birth_round
    if res.atoms.active_mask is not None:
        d["active_mask"] = res.atoms.active_mask
    if getattr(res, "exposure_shifts", None) is not None:
        d["exposure_shifts"] = np.asarray(res.exposure_shifts, dtype=np.float64)
    for k, arr in res.learned_h0.items():
        d[f"h0_{k.replace('|', '_')}"] = arr
    np.savez_compressed(str(path), **d)


def _plot_suite_diagnostics(
    out_png: Path,
    title: str,
    ref_exp: ExposureSpec,
    model_img: np.ndarray,
    fold_report: dict[str, Any],
    p2_report: dict[str, Any],
    method_key: str,
    kernel_pair: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=140)
    H, W = ref_exp.y.shape
    cy, cx = H // 2, W // 2
    r = min(128, H // 4, W // 4)
    sl = (slice(cy - r, cy + r), slice(cx - r, cx + r))

    bg = float(np.median(ref_exp.y[ref_exp.mask])) if np.any(ref_exp.mask) else 0.0
    sig = (
        float(np.sqrt(np.median(ref_exp.var0[ref_exp.mask])))
        if np.any(ref_exp.mask)
        else 1.0
    )
    y_cut = np.arcsinh((ref_exp.y[sl] - bg) / (3.0 * max(sig, 1e-9)))
    m_cut = np.arcsinh((model_img[sl] - bg) / (3.0 * max(sig, 1e-9)))
    v_cut = model_variance(ref_exp, model_img)[sl]
    pull_cut = np.where(
        ref_exp.mask[sl],
        (ref_exp.y[sl] - model_img[sl]) / np.sqrt(np.maximum(v_cut, 1e-30)),
        0.0,
    )

    vmin, vmax = np.percentile(y_cut, [2, 99.5])
    axes[0, 0].imshow(y_cut, origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f"Data cutout ({ref_exp.name[:24]})")
    axes[0, 1].imshow(m_cut, origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
    axes[0, 1].set_title(f"Stage-One model ({method_key})")
    im_r = axes[0, 2].imshow(
        pull_cut, origin="lower", cmap="RdBu_r", vmin=-5.0, vmax=5.0
    )
    axes[0, 2].set_title("Normalized pull (y - mu)/sigma [-5, +5]")
    plt.colorbar(im_r, ax=axes[0, 2], fraction=0.046)

    # Panel 4: Fold-A -> Fold-B confirmation per order
    ax = axes[1, 0]
    po = fold_report.get("per_order_confirmation", {})
    if po:
        labels = list(po.keys())
        n_a = [po[k]["n_born_A"] for k in labels]
        n_c = [po[k]["n_confirmed_gt3sig"] for k in labels]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, n_a, width=0.35, label="Born on Fold A")
        ax.bar(x + 0.18, n_c, width=0.35, label="Confirmed >=3sig on Fold B")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [s.replace("ord_", "o") for s in labels],
            rotation=35,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("Atoms")
        ax.set_title("Fold-A -> Fold-B confirmation by order")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No fold confirmation data", ha="center", va="center")

    # Panel 5: Protocol v2 reduced chi2 by SNR class
    ax = axes[1, 1]
    cls_clean = p2_report.get("classes_rare_quarantined", {})
    snr_keys = ["<1", "1-5", "5-20", "20-50", "50-200", ">200", "headline >=5"]
    x_lbls, y_ref, y_m = [], [], []
    ref_m = p2_report.get("reference_method", "coadd_ref")
    for k in snr_keys:
        blk = cls_clean.get(k, {}).get("methods", {})
        if ref_m in blk and method_key in blk:
            x_lbls.append(k)
            y_ref.append(blk[ref_m]["reduced_chi2_per_dof"]["value"])
            y_m.append(blk[method_key]["reduced_chi2_per_dof"]["value"])
    if x_lbls:
        x = np.arange(len(x_lbls))
        ax.plot(x, y_ref, "o--", label=ref_m)
        ax.plot(x, y_m, "s-", label=method_key)
        ax.axhline(1.0, color="gray", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(x_lbls, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Reduced chi^2 / dof (rare-quarantined)")
        ax.set_title("Protocol v2 tune reduced chi^2 vs SNR")
        ax.legend(fontsize=8)

    # Panel 6: Arm 2b kernel diff or pull histogram
    ax = axes[1, 2]
    if kernel_pair is not None:
        h_init, h_learn = kernel_pair
        R = h_learn.shape[0] // 2
        c = min(15, R)
        diff = (
            h_learn[R - c : R + c + 1, R - c : R + c + 1]
            - h_init[R - c : R + c + 1, R - c : R + c + 1]
        )
        vmax_d = max(float(np.max(np.abs(diff))), 1e-6)
        im_k = ax.imshow(diff, origin="lower", cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d)
        ax.set_title("Arm 2b learned h0 - official h0 (core)")
        plt.colorbar(im_k, ax=ax, fraction=0.046)
    else:
        p_flat = pull_cut[ref_exp.mask[sl]]
        p_flat = p_flat[np.abs(p_flat) < 8.0]
        ax.hist(p_flat, bins=60, density=True, alpha=0.7, label="Residual pulls")
        xx_g = np.linspace(-6, 6, 200)
        ax.plot(
            xx_g,
            np.exp(-0.5 * xx_g * xx_g) / math.sqrt(2.0 * math.pi),
            "k--",
            label="N(0,1)",
        )
        ax.set_title("Cutout normalized pull distribution")
        ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(str(out_png))
    plt.close(fig)


# ======================================================================================
# Suite 2.0: Pure noise on real 2048x2048 NIRCam footprint + real DQ masks + real var0
# ======================================================================================
def run_suite_pure_noise(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, recs, f2s, _ = _select_split_records(
        args.splits_lmc, targets=[("NIRCAM", "NRCBLONG", "F277W")]
    )
    train_recs = [r for r in recs if f2s.get(r["rootname"]) == "train"]
    # Pick up to 12 real exposures spanning both BRIGHT1/g5 and RAPID/g2
    b1 = [r for r in train_recs if r["readout_mode"] == "BRIGHT1/g5"][:8]
    r2 = [r for r in train_recs if r["readout_mode"] == "RAPID/g2"][:4]
    chosen = (b1 + r2)[: (4 if args.smoke else 12)]

    # Use median CRVAL as field tangent center
    import torchfits

    ras, decs = [], []
    for r in chosen:
        h1 = dict(torchfits.read_header(r["path"], "SCI"))
        ras.append(float(h1["CRVAL1"]))
        decs.append(float(h1["CRVAL2"]))
    ra0, dec0 = float(np.median(ras)), float(np.median(decs))

    base_exps = [
        load_real_exposure(
            r["path"],
            ra0_deg=ra0,
            dec0_deg=dec0,
            psflib_dir=args.psflib_dir,
            band_idx=0,
            readout_mode=r["readout_mode"],
            unit_key=r["visit_key"],
            model_err_frac=0.0,
            rare_event_tail=False,
            store_dtype=args.store_dtype,
        )
        for r in chosen
    ]
    print(
        f"[pure_noise] Loaded {len(base_exps)} real 2048x2048 NRCBLONG/F277W footprints",
        flush=True,
    )

    # Compute footprint sky area [arcmin^2]
    H, W = base_exps[0].y.shape
    scale = float(base_exps[0].wcs.pix_scale_arcsec)
    area_arcmin2 = (H * W * scale * scale) / 3600.0

    seed_reports = []
    for seed in (101, 202):
        rng = np.random.default_rng(seed)
        exps_n = _clone_exposures(base_exps, share_ops=False)
        for e in exps_n:
            bg_true = float(rng.uniform(0.5, 2.0))
            sig0 = np.sqrt(np.maximum(e.var0, 1e-30))
            e.y = bg_true + rng.normal(0.0, 1.0, size=e.y.shape) * sig0
            e.y[~e.mask] = (
                1e6  # poison masked pixels to prove masks are strictly honored!
            )
            e.gain_inv = 0.0
            e.model_err_frac = 0.0

        cfg = Stage1Config(
            k_sigma=5.0,
            trial_orders_pix=(16.0, 8.0, 4.0, 2.0, 1.0, 0.0),
            max_rounds=5,
            max_births_per_round=128,
            enable_slide=True,
            tile_size=args.tile_size,
            device=args.device,
            dtype="float32",
            verbose=True,
        )
        res = run_stage1_solver(exps_n, cfg)
        all_pulls = np.concatenate(
            [
                (e.y[e.mask] - m[e.mask]) / np.sqrt(np.maximum(e.var0[e.mask], 1e-30))
                for e, m in zip(exps_n, res.models)
            ]
        )
        all_resids = np.concatenate(
            [e.y[e.mask] - m[e.mask] for e, m in zip(exps_n, res.models)]
        )
        # Gaussian 1-sided tail expectation at k=5.0: ~2.87e-7 per independent pixel/mode
        n_valid_ref = int(np.sum(exps_n[0].mask))
        seed_reports.append(
            {
                "seed": seed,
                "n_exposures": len(exps_n),
                "n_valid_pixels_total": int(all_pulls.size),
                "footprint_area_arcmin2": area_arcmin2,
                "false_births_total": res.atoms.n_atoms,
                "false_births_per_arcmin2": float(res.atoms.n_atoms / area_arcmin2),
                "false_births_per_million_ref_pix": float(
                    res.atoms.n_atoms / (n_valid_ref / 1e6)
                ),
                "expected_gaussian_5sig_per_million_modes": 0.2867,
                "mean_pull": float(np.mean(all_pulls)),
                "std_pull": float(np.std(all_pulls)),
                "expected_mean_pull_se": float(1.0 / math.sqrt(all_pulls.size)),
                "summed_residual_light_mjysr_pix": float(np.sum(all_resids)),
                "stopping_certificate": res.stopping_certificate,
                "wall_s": res.wall_s,
            }
        )
        print(
            f"[pure_noise seed={seed}] false_births={res.atoms.n_atoms}, "
            f"mean_pull={seed_reports[-1]['mean_pull']:+.3e} (se={seed_reports[-1]['expected_mean_pull_se']:.2e}), "
            f"max_excess={res.stopping_certificate['max_trial_excess']:+.2f}, wall={res.wall_s:.1f}s",
            flush=True,
        )

    summary = {
        "suite": "pure_noise",
        "detector": "NIRCAM/NRCBLONG/F277W",
        "k_sigma": 5.0,
        "seeds": seed_reports,
    }
    (out_dir / "pure_noise_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )
    md_lines = [
        "# Test 2.0 — Pure Noise on Real 2048x2048 NIRCam Footprint & DQ Masks",
        "",
        "| Seed | Exposures | False births | False births / arcmin^2 | Max trial excess (k=5) | Mean pull (SE) | Std pull | Converged | GPU Wall [s] |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for sr in seed_reports:
        cert = sr["stopping_certificate"]
        md_lines.append(
            f"| {sr['seed']} | {sr['n_exposures']} | {sr['false_births_total']} "
            f"| {sr['false_births_per_arcmin2']:.4f} | {cert['max_trial_excess']:+.3f} "
            f"| {sr['mean_pull']:+.2e} ({sr['expected_mean_pull_se']:.1e}) "
            f"| {sr['std_pull']:.5f} | {cert['converged']} ({cert.get('stop_reason', '?')})"
            f" | {sr['wall_s']:.1f} |"
        )
    (out_dir / "pure_noise_summary.md").write_text("\n".join(md_lines) + "\n")
    return summary


# ======================================================================================
# Suite 2.1: LMC Full 2048x2048 Detector (NRCBLONG/F277W — Arm 2a, Arm 2b, Gain, Folds)
# ======================================================================================
def run_suite_lmc_f277w(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp, recs, f2s, f2f = _select_split_records(
        args.splits_lmc, targets=[("NIRCAM", "NRCBLONG", "F277W")]
    )
    train_recs = [r for r in recs if f2s.get(r["rootname"]) == "train"]
    tune_recs = [r for r in recs if f2s.get(r["rootname"]) == "tune"]
    if args.smoke:
        train_recs = train_recs[:6]
        tune_recs = tune_recs[:4]

    import torchfits

    ras, decs = [], []
    for r in train_recs:
        h1 = dict(torchfits.read_header(r["path"], "SCI"))
        ras.append(float(h1["CRVAL1"]))
        decs.append(float(h1["CRVAL2"]))
    ra0, dec0 = float(np.median(ras)), float(np.median(decs))

    print(
        f"[lmc_f277w] Loading {len(train_recs)} train + {len(tune_recs)} tune exposures "
        f"(ra0={ra0:.5f}, dec0={dec0:.5f})",
        flush=True,
    )
    # Put a BRIGHT1/g5 exposure first as the clean reference frame!
    train_recs.sort(
        key=lambda r: (0 if r["readout_mode"] == "BRIGHT1/g5" else 1, r["rootname"])
    )

    train_exps = [
        load_real_exposure(
            r["path"],
            ra0_deg=ra0,
            dec0_deg=dec0,
            psflib_dir=args.psflib_dir,
            band_idx=0,
            readout_mode=r["readout_mode"],
            unit_key=r["visit_key"],
            model_err_frac=0.015,
            rare_event_tail=None,  # auto-enables rare tail on RAPID/g2!
            store_dtype=args.store_dtype,
        )
        for r in train_recs
    ]
    tune_exps = [
        load_real_exposure(
            r["path"],
            ra0_deg=ra0,
            dec0_deg=dec0,
            psflib_dir=args.psflib_dir,
            band_idx=0,
            readout_mode=r["readout_mode"],
            unit_key=r["visit_key"],
            model_err_frac=0.015,
            rare_event_tail=None,
            store_dtype=args.store_dtype,
        )
        for r in tune_recs
    ]

    # Coarse visit registration (LMC visits can be offset by several arcseconds!)
    t_reg = time.perf_counter()
    reg_all = register_exposures_xcorr(
        train_exps + tune_exps,
        ref_idx=0,
        search_radius_arcsec=6.0,
        grid_pix_arcsec=0.10,
        device=args.device,
    )
    n_reg_ok = sum(1 for r in reg_all if r["ok"])
    ok_shifts = [math.hypot(r["dX_arcsec"], r["dY_arcsec"]) for r in reg_all if r["ok"]]
    max_shift = max(ok_shifts) if ok_shifts else 0.0
    print(
        f"[lmc_f277w] Registered {n_reg_ok}/{len(reg_all)} exposures in {time.perf_counter() - t_reg:.1f}s "
        f"(max shift = {max_shift:.3f} arcsec)",
        flush=True,
    )

    # Frozen out-of-sample median coadd reference from train exposures ONLY
    coadd_sb, coadd_ok, coadd_bounds = _build_frozen_median_coadd(
        train_exps, train_exps[0], device=args.device
    )

    max_rounds = 4 if args.smoke else args.max_rounds
    max_bpr = 128 if args.smoke else args.max_births_per_round
    max_bpr = None if max_bpr < 0 else max_bpr  # negative: no cap (section 2.6)
    t0_yr = float(np.mean([e.epoch_yr for e in train_exps]))

    base_cfg = dict(
        k_sigma=5.5,
        max_rounds=max_rounds,
        max_births_per_round=max_bpr,
        trial_orders_pix=(16.0, 8.0, 4.0, 2.0, 1.0, 0.0),
        enable_slide=True,
        enable_motion=False,
        enable_exposure_shift=args.enable_exposure_shift,
        allow_size_open=True,
        allow_anisotropic_cov=args.allow_anisotropic_cov,
        size_open_delta_ll=25.0,
        slide_steps=4,
        weight_iters=120,
        weight_tol=5e-4,
        tile_size=args.tile_size,
        device=args.device,
        dtype="float32",
        verbose=True,
    )

    # 1. Arm 2a — Seed 1 (empty start, fixed official NRCB5/F277W PSF)
    print(
        "=== [lmc_f277w] Arm 2a Seed 1 (empty start, fixed official PSF) ===",
        flush=True,
    )
    exps_2a_s1 = _clone_exposures(train_exps, share_ops=False)
    res_2a_s1 = run_stage1_solver(
        exps_2a_s1, Stage1Config(**base_cfg, birth_mode="residual", learn_kernel=False)
    )
    _save_atoms_npz(out_dir / "lmc_arm2a_seed1.npz", res_2a_s1)
    h0_official = exps_2a_s1[0].f6_op.h_k[0].detach().cpu().numpy().copy()  # type: ignore[union-attr]
    res_2a_s1.models.clear()
    res_2a_s1.w_eff.clear()
    del exps_2a_s1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Arm 2a — Seed 2 (perturbed random start)
    print(
        "=== [lmc_f277w] Arm 2a Seed 2 (perturbed start, fixed official PSF) ===",
        flush=True,
    )
    exps_2a_s2 = _clone_exposures(train_exps, share_ops=False)
    seed2_init = _make_perturbed_seed(train_exps[0], n_bands=1, n_init=64, seed=202)
    res_2a_s2 = run_stage1_solver(
        exps_2a_s2,
        Stage1Config(**base_cfg, birth_mode="residual", learn_kernel=False),
        init_atoms=seed2_init,
    )
    _save_atoms_npz(out_dir / "lmc_arm2a_seed2.npz", res_2a_s2)
    res_2a_s2.models.clear()
    res_2a_s2.w_eff.clear()
    del exps_2a_s2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Arm 2a — Gain births ablation
    print("=== [lmc_f277w] Arm 2a Gain births (birth_mode='gain') ===", flush=True)
    exps_2a_g = _clone_exposures(train_exps, share_ops=False)
    res_2a_g = run_stage1_solver(
        exps_2a_g, Stage1Config(**base_cfg, birth_mode="gain", learn_kernel=False)
    )
    res_2a_g.models.clear()
    res_2a_g.w_eff.clear()
    del exps_2a_g
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Arm 2b — Seed 1 (free compact kernel h_k[0] from official start, Check 0b)
    print(
        "=== [lmc_f277w] Arm 2b Seed 1 (free kernel from official start) ===",
        flush=True,
    )
    exps_2b_s1 = _clone_exposures(train_exps, share_ops=False)
    res_2b_s1 = run_stage1_solver(
        exps_2b_s1,
        Stage1Config(
            **base_cfg,
            birth_mode="residual",
            learn_kernel=True,
            kernel_steps_per_round=4,
            kernel_lr=0.35,
        ),
    )
    _save_atoms_npz(out_dir / "lmc_arm2b_seed1.npz", res_2b_s1)
    res_2b_s1.models.clear()
    res_2b_s1.w_eff.clear()
    del exps_2b_s1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Arm 2b — Seed 2 (perturbed start + free kernel)
    print(
        "=== [lmc_f277w] Arm 2b Seed 2 (perturbed start + free kernel) ===", flush=True
    )
    exps_2b_s2 = _clone_exposures(train_exps, share_ops=False)
    res_2b_s2 = run_stage1_solver(
        exps_2b_s2,
        Stage1Config(
            **base_cfg,
            birth_mode="residual",
            learn_kernel=True,
            kernel_steps_per_round=4,
            kernel_lr=0.35,
        ),
        init_atoms=_make_perturbed_seed(train_exps[0], n_bands=1, n_init=64, seed=303),
    )
    res_2b_s2.models.clear()
    res_2b_s2.w_eff.clear()
    del exps_2b_s2
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Fold-A -> Fold-B independent confirmation & blank-sky bias
    fold_a_exps = [
        e for r, e in zip(train_recs, train_exps) if f2f.get(r["rootname"]) == "fold_A"
    ]
    fold_b_exps = [
        e for r, e in zip(train_recs, train_exps) if f2f.get(r["rootname"]) == "fold_B"
    ]
    if args.smoke and (not fold_a_exps or not fold_b_exps):
        fold_a_exps = train_exps[:3]
        fold_b_exps = train_exps[3:]
    print(
        f"=== [lmc_f277w] Fold-A ({len(fold_a_exps)} exp) -> Fold-B ({len(fold_b_exps)} exp) confirmation ===",
        flush=True,
    )
    res_fold_a = run_stage1_solver(
        _clone_exposures(fold_a_exps, share_ops=False),
        Stage1Config(**base_cfg, birth_mode="residual", learn_kernel=False),
    )
    res_fold_a.models.clear()
    res_fold_a.w_eff.clear()
    fold_report = _evaluate_fold_a_on_fold_b(
        res_fold_a, fold_b_exps, Stage1Config(**base_cfg), band_idx=0, t0_yr=t0_yr
    )
    del res_fold_a
    gc.collect()

    # 7. Protocol v2 evaluation on held-out `tune` exposures
    print(
        f"=== [lmc_f277w] Protocol v2 scoring on {len(tune_exps)} held-out tune exposures ===",
        flush=True,
    )
    eval_cfg = Stage1Config(**base_cfg)
    datums: list[ExposureDatum] = []
    preds: dict[str, dict[str, MethodPrediction]] = {
        "coadd_ref": {},
        "arm2a_s1": {},
        "arm2a_s2": {},
        "arm2a_gain": {},
        "arm2b_s1": {},
        "arm2b_s2": {},
    }
    models_map = {
        "arm2a_s1": (res_2a_s1, None),
        "arm2a_s2": (res_2a_s2, None),
        "arm2a_gain": (res_2a_g, None),
        "arm2b_s1": (res_2b_s1, res_2b_s1.learned_h0),
        "arm2b_s2": (res_2b_s2, res_2b_s2.learned_h0),
    }

    # Share one FreeFormFFTF6 operator per method across all tune exposures (saves ~55 FFT setups)
    eval_exps_by_method: dict[str, list[ExposureSpec]] = {}
    for mname in models_map:
        elist = _clone_exposures(tune_exps, share_ops=False)
        _bind_shared_ops(elist, eval_cfg)
        eval_exps_by_method[mname] = elist

    for idx_t, exp in enumerate(tune_exps):
        ref_mu, ref_v = _project_coadd_to_exposure(
            coadd_sb, coadd_ok, coadd_bounds, exp, device=args.device
        )
        ref_var = np.maximum(model_variance(exp, ref_mu), 1e-30)
        datums.append(
            ExposureDatum(
                name=exp.name,
                unit_id=exp.unit_key,
                unit_kind="visit",
                instrument="NIRCAM",
                band="F277W",
                data_kind="gaussian_image",
                data=exp.y,
                valid=exp.mask & ref_v,
                ref_model=ref_mu,
                ref_sigma=np.sqrt(np.maximum(exp.var0, 1e-30)),
                readout_mode=exp.readout_mode,
                has_rare_tail=exp.rare_event_tail,
            )
        )
        preds["coadd_ref"][exp.name] = MethodPrediction(
            mean=ref_mu, valid=ref_v, var=ref_var
        )

        for mname, (res_m, lh0) in models_map.items():
            e_eval = eval_exps_by_method[mname][idx_t]
            mu_m, v_m = _predict_heldout_exposure(
                res_m.atoms, e_eval, eval_cfg, t0_yr, learned_h0=lh0
            )
            preds[mname][exp.name] = MethodPrediction(
                mean=mu_m, valid=exp.mask, var=v_m
            )

    p2_all = score_exposures(datums, preds, reference_method="coadd_ref")
    # Stratify separately by BRIGHT1/g5 and RAPID/g2
    p2_by_readout: dict[str, Any] = {}
    for rmode in sorted({d.readout_mode for d in datums}):
        sub_d = [d for d in datums if d.readout_mode == rmode]
        p2_by_readout[rmode] = score_exposures(
            sub_d, preds, reference_method="coadd_ref"
        )

    # Seed spread guard on headline >=5 mean_lpd (Arm 2a vs Arm 2b vs coadd_ref)
    hl = p2_all["classes_rare_quarantined"]["headline >=5"]["methods"]
    seed_guard_lpd = summarize_seeds(
        [
            {
                "coadd_ref": hl["coadd_ref"]["mean_lpd_nats_per_datum"]["value"],
                "arm2a": hl["arm2a_s1"]["mean_lpd_nats_per_datum"]["value"],
                "arm2b": hl["arm2b_s1"]["mean_lpd_nats_per_datum"]["value"],
            },
            {
                "coadd_ref": hl["coadd_ref"]["mean_lpd_nats_per_datum"]["value"],
                "arm2a": hl["arm2a_s2"]["mean_lpd_nats_per_datum"]["value"],
                "arm2b": hl["arm2b_s2"]["mean_lpd_nats_per_datum"]["value"],
            },
        ],
        baseline="arm2a",
        higher_is_better=True,
    )

    # 2D residual cross-power across disjoint halves of tune visits
    cp_coadd = _compute_tune_cross_power(
        tune_exps, preds["coadd_ref"], train_exps[0], args.device
    )
    cp_2a = _compute_tune_cross_power(
        tune_exps, preds["arm2a_s1"], train_exps[0], args.device
    )
    cp_2b = _compute_tune_cross_power(
        tune_exps, preds["arm2b_s1"], train_exps[0], args.device
    )

    kkey = next(iter(res_2b_s1.learned_h0))
    kern_s1 = _kernel_summary_metrics(h0_official, res_2b_s1.learned_h0[kkey], osamp=3)
    kern_s2 = _kernel_summary_metrics(h0_official, res_2b_s2.learned_h0[kkey], osamp=3)

    # Diagnostic plot on first tune BRIGHT1 exposure
    t_show = next(
        (e for e in tune_exps if e.readout_mode == "BRIGHT1/g5"), tune_exps[0]
    )
    _plot_suite_diagnostics(
        out_dir / "lmc_f277w_diagnostics.png",
        "Test 2.1 — LMC Full 2048x2048 NRCBLONG/F277W (Stage-One Arm 2a vs Arm 2b)",
        t_show,
        preds["arm2b_s1"][t_show.name].mean,
        fold_report,
        p2_all,
        "arm2b_s1",
        kernel_pair=(h0_official, res_2b_s1.learned_h0[kkey]),
    )

    summary = {
        "suite": "lmc_f277w",
        "detector": "NIRCAM/NRCBLONG/F277W",
        "config_v2": {
            "store_dtype": args.store_dtype,
            "enable_exposure_shift": args.enable_exposure_shift,
            "allow_anisotropic_cov": args.allow_anisotropic_cov,
            "tile_size": args.tile_size,
        },
        "n_train": len(train_exps),
        "n_tune": len(tune_exps),
        "registration": {
            "n_ok": n_reg_ok,
            "n_total": len(reg_all),
            "max_shift_arcsec": max_shift,
            "reports": reg_all,
        },
        "stopping_certificates": {
            "arm2a_s1": res_2a_s1.stopping_certificate,
            "arm2a_s2": res_2a_s2.stopping_certificate,
            "arm2a_gain": res_2a_g.stopping_certificate,
            "arm2b_s1": res_2b_s1.stopping_certificate,
            "arm2b_s2": res_2b_s2.stopping_certificate,
        },
        "seed_convergence_arm2a": _cell_light_agreement(
            res_2a_s1.atoms, res_2a_s2.atoms, train_exps[0]
        ),
        "seed_convergence_arm2b": _cell_light_agreement(
            res_2b_s1.atoms, res_2b_s2.atoms, train_exps[0]
        ),
        "arm2b_kernel_metrics": {"seed1": kern_s1, "seed2": kern_s2},
        "fold_a_to_fold_b": fold_report,
        "protocol_v2_all_tune": p2_all,
        "protocol_v2_by_readout": p2_by_readout,
        "seed_guard_headline_lpd": seed_guard_lpd,
        "cross_power_tune": {
            "coadd_ref": cp_coadd,
            "arm2a_s1": cp_2a,
            "arm2b_s1": cp_2b,
        },
    }
    (out_dir / "lmc_f277w_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )
    _write_markdown_report(out_dir / "lmc_f277w_summary.md", summary)
    return summary


# ======================================================================================
# Suite 2.2: SMACS 0723 Full-Detector Joint NIRCam F277W + HST WFC3/IR F160W (9.41 yr)
# ======================================================================================
def run_suite_smacs_joint(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, recs, f2s, f2f = _select_split_records(
        args.splits_smacs,
        targets=[("NIRCAM", "NRCBLONG", "F277W"), ("WFC3_IR", "IR", "F160W")],
    )
    train_recs = [r for r in recs if f2s.get(r["rootname"]) == "train"]
    tune_recs = [r for r in recs if f2s.get(r["rootname"]) == "tune"]
    # Put NIRCam first so exposures[0] is the full 2048x2048 NRCBLONG tangent reference!
    train_recs.sort(
        key=lambda r: (0 if r["instrument"] == "NIRCAM" else 1, r["rootname"])
    )
    tune_recs.sort(
        key=lambda r: (0 if r["instrument"] == "NIRCAM" else 1, r["rootname"])
    )
    if args.smoke:
        tr_jw = [r for r in train_recs if r["instrument"] == "NIRCAM"][:3]
        tr_hs = [r for r in train_recs if r["instrument"] != "NIRCAM"][:3]
        tu_jw = [r for r in tune_recs if r["instrument"] == "NIRCAM"][:1]
        tu_hs = [r for r in tune_recs if r["instrument"] != "NIRCAM"][:2]
        train_recs, tune_recs = tr_jw + tr_hs, tu_jw + tu_hs

    import torchfits

    # Tangent center from NIRCam NRCBLONG/F277W median CRVAL
    jw_train = [r for r in train_recs if r["instrument"] == "NIRCAM"]
    ras = [
        float(dict(torchfits.read_header(r["path"], "SCI"))["CRVAL1"]) for r in jw_train
    ]
    decs = [
        float(dict(torchfits.read_header(r["path"], "SCI"))["CRVAL2"]) for r in jw_train
    ]
    ra0, dec0 = float(np.median(ras)), float(np.median(decs))

    def _load_list(rlist: list[dict[str, Any]]) -> list[ExposureSpec]:
        out = []
        for r in rlist:
            bidx = 0 if r["instrument"] == "NIRCAM" else 1
            ukey = r["dither_group"] if r["instrument"] == "NIRCAM" else r["visit_key"]
            out.append(
                load_real_exposure(
                    r["path"],
                    ra0_deg=ra0,
                    dec0_deg=dec0,
                    psflib_dir=args.psflib_dir,
                    band_idx=bidx,
                    readout_mode=r["readout_mode"],
                    unit_key=ukey,
                    model_err_frac=0.015,
                    rare_event_tail=False,
                    store_dtype=args.store_dtype,
                )
            )
        return out

    train_exps = _load_list(train_recs)
    tune_exps = _load_list(tune_recs)
    epochs = [e.epoch_yr for e in train_exps]
    print(
        f"[smacs_joint] Loaded {len(train_exps)} train + {len(tune_exps)} tune exposures "
        f"(epoch span = {max(epochs) - min(epochs):.2f} yr)",
        flush=True,
    )

    # Register all NIRCam + HST exposures onto NIRCam train[0] tangent plane!
    reg_all = register_exposures_xcorr(
        train_exps + tune_exps,
        ref_idx=0,
        search_radius_arcsec=3.5,
        grid_pix_arcsec=0.063,
        device=args.device,
    )
    n_reg_ok = sum(1 for r in reg_all if r["ok"])
    max_shift = max(math.hypot(r["dX_arcsec"], r["dY_arcsec"]) for r in reg_all)
    print(
        f'[smacs_joint] Registered {n_reg_ok}/{len(reg_all)} exposures (max shift = {max_shift:.3f}")',
        flush=True,
    )

    # Build separate frozen train-only median coadd references per instrument
    jw_tr = [e for e in train_exps if e.band_idx == 0]
    hs_tr = [e for e in train_exps if e.band_idx == 1]
    coadd_jw = _build_frozen_median_coadd(jw_tr, jw_tr[0], device=args.device)
    coadd_hs = _build_frozen_median_coadd(hs_tr, hs_tr[0], device=args.device)

    max_rounds = 4 if args.smoke else args.max_rounds
    max_bpr = 128 if args.smoke else args.max_births_per_round
    max_bpr = None if max_bpr < 0 else max_bpr  # negative: no cap (section 2.6)
    t0_yr = float(np.mean(epochs))

    base_cfg = dict(
        k_sigma=5.5,
        max_rounds=max_rounds,
        max_births_per_round=max_bpr,
        trial_orders_pix=(16.0, 8.0, 4.0, 2.0, 1.0, 0.0),
        enable_slide=True,
        enable_exposure_shift=args.enable_exposure_shift,
        allow_size_open=True,
        allow_anisotropic_cov=args.allow_anisotropic_cov,
        size_open_delta_ll=20.0,
        slide_steps=5,
        weight_iters=140,
        weight_tol=5e-4,
        tile_size=args.tile_size,
        device=args.device,
        dtype="float32",
        verbose=True,
    )

    # 1. Joint Static — Seed 1 & Seed 2
    print("=== [smacs_joint] Joint Static Seed 1 ===", flush=True)
    exps_st1 = _clone_exposures(train_exps, share_ops=False)
    res_st1 = run_stage1_solver(
        exps_st1, Stage1Config(**base_cfg, enable_motion=False, learn_kernel=False)
    )
    _save_atoms_npz(out_dir / "smacs_static_seed1.npz", res_st1)
    # The certificate, the per-round history and the frame of this fit, beside the saved atoms
    try:
        train_xcorr = {
            e.name: [float(v) for v in getattr(e.wcs, "extra_shift_sky", (0.0, 0.0))]
            for e in train_exps
        }
        fit_rec = _fit_frame_record(exps_st1, train_exps[0].name, tune_exps, reg_all)
        fit_rec.update(
            suite="smacs_joint",
            arm="static_seed1",
            certificate=res_st1.stopping_certificate,
            train_shifts_xcorr_arcsec=train_xcorr,
            registration_xcorr=reg_all,
            n_train=len(train_exps),
            n_tune=len(tune_exps),
        )
        (out_dir / "smacs_static_seed1_fit.json").write_text(
            json.dumps(fit_rec, indent=1, default=_json_default)
        )
    except Exception as exc:  # the saved atoms must not depend on this record
        print(f"[smacs_joint] fit record not written: {exc!r}", flush=True)
    if getattr(args, "only_static_seed1", False):
        cert = res_st1.stopping_certificate
        print(
            f"[smacs_joint] static seed 1 alone: {cert['n_atoms']} atoms, {cert['rounds']} rounds,"
            f" stop={cert['stop_reason']} converged={cert['converged']}"
            f" excess={cert['max_trial_excess']:+.2f}",
            flush=True,
        )
        return {"suite": "smacs_joint", "arm": "static_seed1", "certificate": cert}
    h0_init_map = {}
    for e in exps_st1:
        if e.f6_op is not None and e.kernel_group not in h0_init_map:
            h0_init_map[e.kernel_group] = e.f6_op.h_k[0].detach().cpu().numpy().copy()
    res_st1.models.clear()
    res_st1.w_eff.clear()
    del exps_st1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("=== [smacs_joint] Joint Static Seed 2 (perturbed start) ===", flush=True)
    res_st2 = run_stage1_solver(
        _clone_exposures(train_exps, share_ops=False),
        Stage1Config(**base_cfg, enable_motion=False, learn_kernel=False),
        init_atoms=_make_perturbed_seed(train_exps[0], n_bands=2, n_init=64, seed=202),
    )
    res_st2.models.clear()
    res_st2.w_eff.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Joint Proper Motion (F2) — Seed 1 & Seed 2
    print("=== [smacs_joint] Joint Proper Motion (F2) Seed 1 ===", flush=True)
    exps_pm1 = _clone_exposures(train_exps, share_ops=False)
    res_pm1 = run_stage1_solver(
        exps_pm1, Stage1Config(**base_cfg, enable_motion=True, learn_kernel=False)
    )
    _save_atoms_npz(out_dir / "smacs_motion_seed1.npz", res_pm1)
    res_pm1.models.clear()
    res_pm1.w_eff.clear()
    del exps_pm1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        "=== [smacs_joint] Joint Proper Motion (F2) Seed 2 (perturbed start) ===",
        flush=True,
    )
    res_pm2 = run_stage1_solver(
        _clone_exposures(train_exps, share_ops=False),
        Stage1Config(**base_cfg, enable_motion=True, learn_kernel=False),
        init_atoms=_make_perturbed_seed(train_exps[0], n_bands=2, n_init=64, seed=303),
    )
    res_pm2.models.clear()
    res_pm2.w_eff.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Joint Proper Motion + Arm 2b Free Kernel (both NIRCam and WFC3/IR kernels!)
    print("=== [smacs_joint] Joint Motion + Arm 2b Free Kernel ===", flush=True)
    exps_2b = _clone_exposures(train_exps, share_ops=False)
    res_2b = run_stage1_solver(
        exps_2b,
        Stage1Config(
            **base_cfg,
            enable_motion=True,
            learn_kernel=True,
            kernel_steps_per_round=4,
            kernel_lr=0.35,
        ),
    )
    _save_atoms_npz(out_dir / "smacs_motion_arm2b.npz", res_2b)
    res_2b.models.clear()
    res_2b.w_eff.clear()
    del exps_2b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    kern_metrics = {
        k: _kernel_summary_metrics(h0_init_map[k], arr, osamp=3)
        for k, arr in res_2b.learned_h0.items()
        if k in h0_init_map
    }

    # 4. Fold-A -> Fold-B confirmation on NIRCam F277W + WFC3/IR F160W
    fold_a_exps = [
        e for r, e in zip(train_recs, train_exps) if f2f.get(r["rootname"]) == "fold_A"
    ]
    fold_b_exps = [
        e for r, e in zip(train_recs, train_exps) if f2f.get(r["rootname"]) == "fold_B"
    ]
    if not fold_a_exps or not fold_b_exps:
        fold_a_exps = train_exps[0::2]
        fold_b_exps = train_exps[1::2]
    # Ensure a NIRCam exposure is first in fold_a_exps for full footprint grid
    fold_a_exps.sort(key=lambda e: e.band_idx)
    res_fold_a = run_stage1_solver(
        _clone_exposures(fold_a_exps, share_ops=False),
        Stage1Config(**base_cfg, enable_motion=False, learn_kernel=False),
    )
    fold_report_jw = _evaluate_fold_a_on_fold_b(
        res_fold_a, fold_b_exps, Stage1Config(**base_cfg), band_idx=0, t0_yr=t0_yr
    )
    fold_report_hs = _evaluate_fold_a_on_fold_b(
        res_fold_a, fold_b_exps, Stage1Config(**base_cfg), band_idx=1, t0_yr=t0_yr
    )

    # 5. Protocol v2 evaluation on held-out `tune` exposures (separately per instrument!)
    eval_cfg = Stage1Config(**base_cfg)
    models_map = {
        "static_s1": (res_st1, None),
        "static_s2": (res_st2, None),
        "motion_s1": (res_pm1, None),
        "motion_s2": (res_pm2, None),
        "motion_arm2b": (res_2b, res_2b.learned_h0),
    }
    p2_by_inst: dict[str, Any] = {}
    preds_all: dict[str, dict[str, MethodPrediction]] = {
        k: {} for k in ("coadd_ref", *models_map.keys())
    }
    for inst_lbl, bidx, coadd_tup, ukind, band_lbl in (
        ("NIRCAM_F277W", 0, coadd_jw, "dither_position", "F277W"),
        ("WFC3IR_F160W", 1, coadd_hs, "visit", "F160W"),
    ):
        sub_tune = [e for e in tune_exps if e.band_idx == bidx]
        if not sub_tune:
            continue
        c_sb, c_ok, c_bnd = coadd_tup
        eval_sub_by_m: dict[str, list[ExposureSpec]] = {}
        for mname in models_map:
            elist = _clone_exposures(sub_tune, share_ops=False)
            _bind_shared_ops(elist, eval_cfg)
            eval_sub_by_m[mname] = elist
        datums = []
        for idx_s, exp in enumerate(sub_tune):
            ref_mu, ref_v = _project_coadd_to_exposure(
                c_sb, c_ok, c_bnd, exp, device=args.device
            )
            ref_var = np.maximum(model_variance(exp, ref_mu), 1e-30)
            datums.append(
                ExposureDatum(
                    name=exp.name,
                    unit_id=exp.unit_key,
                    unit_kind=ukind,
                    instrument=inst_lbl.split("_")[0],
                    band=band_lbl,
                    data_kind="gaussian_image",
                    data=exp.y,
                    valid=exp.mask & ref_v,
                    ref_model=ref_mu,
                    ref_sigma=np.sqrt(np.maximum(exp.var0, 1e-30)),
                    readout_mode=exp.readout_mode,
                    has_rare_tail=False,
                )
            )
            preds_all["coadd_ref"][exp.name] = MethodPrediction(
                mean=ref_mu, valid=ref_v, var=ref_var
            )
            for mname, (res_m, lh0) in models_map.items():
                e_ev = eval_sub_by_m[mname][idx_s]
                mu_m, v_m = _predict_heldout_exposure(
                    res_m.atoms, e_ev, eval_cfg, t0_yr, learned_h0=lh0
                )
                preds_all[mname][exp.name] = MethodPrediction(
                    mean=mu_m, valid=exp.mask, var=v_m
                )
        p2_by_inst[inst_lbl] = score_exposures(
            datums, preds_all, reference_method="coadd_ref"
        )

    # Motion velocity distribution summary on bright point sources
    pm_speeds = (
        np.hypot(res_pm1.atoms.vel_sky[:, 0], res_pm1.atoms.vel_sky[:, 1]) * 1000.0
    )  # mas/yr
    pt_pm = (
        pm_speeds[res_pm1.atoms.is_point]
        if np.any(res_pm1.atoms.is_point)
        else np.array([])
    )
    motion_stats = {
        "n_point_atoms": int(pt_pm.size),
        "n_extended_atoms": int(np.sum(~res_pm1.atoms.is_point)),
        "median_point_pm_mas_yr": float(np.median(pt_pm)) if pt_pm.size else 0.0,
        "p95_point_pm_mas_yr": float(np.percentile(pt_pm, 95)) if pt_pm.size else 0.0,
        "max_point_pm_mas_yr": float(np.max(pt_pm)) if pt_pm.size else 0.0,
        "n_moving_gt5mas_yr": int(np.sum(pt_pm > 5.0)) if pt_pm.size else 0,
    }

    # Diagnostic plot on first tune NIRCam exposure
    jw_show = next((e for e in tune_exps if e.band_idx == 0), tune_exps[0])
    kkey_jw = next((k for k in res_2b.learned_h0 if "NIRCAM" in k), None)
    _plot_suite_diagnostics(
        out_dir / "smacs_joint_diagnostics.png",
        "Test 2.2 — SMACS 0723 Joint NIRCam F277W + HST WFC3/IR F160W (9.41 yr)",
        jw_show,
        preds_all["motion_arm2b"][jw_show.name].mean,
        fold_report_jw,
        p2_by_inst.get("NIRCAM_F277W", {}),
        "motion_arm2b",
        kernel_pair=(h0_init_map[kkey_jw], res_2b.learned_h0[kkey_jw])
        if kkey_jw
        else None,
    )

    summary = {
        "suite": "smacs_joint",
        "instruments": ["NIRCAM/NRCBLONG/F277W", "WFC3_IR/IR/F160W"],
        "config_v2": {
            "store_dtype": args.store_dtype,
            "enable_exposure_shift": args.enable_exposure_shift,
            "allow_anisotropic_cov": args.allow_anisotropic_cov,
            "tile_size": args.tile_size,
        },
        "epoch_span_yr": float(max(epochs) - min(epochs)),
        "n_train": len(train_exps),
        "n_tune": len(tune_exps),
        "registration": {
            "n_ok": n_reg_ok,
            "n_total": len(reg_all),
            "max_shift_arcsec": max_shift,
            "reports": reg_all,
        },
        "stopping_certificates": {
            "static_s1": res_st1.stopping_certificate,
            "static_s2": res_st2.stopping_certificate,
            "motion_s1": res_pm1.stopping_certificate,
            "motion_s2": res_pm2.stopping_certificate,
            "motion_arm2b": res_2b.stopping_certificate,
        },
        "seed_convergence_static_f277w": _cell_light_agreement(
            res_st1.atoms, res_st2.atoms, jw_tr[0], band_idx=0
        ),
        "seed_convergence_motion_f277w": _cell_light_agreement(
            res_pm1.atoms, res_pm2.atoms, jw_tr[0], band_idx=0
        ),
        "motion_stats": motion_stats,
        "arm2b_kernel_metrics": kern_metrics,
        "fold_a_to_fold_b": {
            "NIRCAM_F277W": fold_report_jw,
            "WFC3IR_F160W": fold_report_hs,
        },
        "protocol_v2_by_instrument": p2_by_inst,
    }
    (out_dir / "smacs_joint_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )
    _write_markdown_report(out_dir / "smacs_joint_summary.md", summary)
    return summary


def _write_markdown_report(md_path: Path, summary: dict[str, Any]) -> None:
    lines = [f"# Test 2 Summary — `{summary['suite']}`", ""]
    lines.append("## Stopping Certificates")
    lines.append("")
    lines.append(
        "| Run | Atoms | Exact points (C=0) | Rounds | Converged | Max trial excess | Min sqrt(Lambda) | GPU Wall [s] |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|")
    for k, c in summary.get("stopping_certificates", {}).items():
        lines.append(
            f"| `{k}` | {c['n_atoms']} | {c['n_point_atoms']} | {c['rounds']} "
            f"| {c['converged']} ({c.get('stop_reason', '?')}) | {c['max_trial_excess']:+.3f} "
            f"| {c['min_surviving_sqrt_Lambda']:.2f} | {c['wall_s']:.1f} |"
        )
    lines.append("")

    # Protocol v2 tables
    p2_blocks = {}
    if "protocol_v2_all_tune" in summary:
        p2_blocks["All tune exposures"] = summary["protocol_v2_all_tune"]
        for rm, blk in summary.get("protocol_v2_by_readout", {}).items():
            p2_blocks[f"Readout `{rm}`"] = blk
    for inst, blk in summary.get("protocol_v2_by_instrument", {}).items():
        p2_blocks[f"Instrument `{inst}`"] = blk

    for label, blk in p2_blocks.items():
        lines.append(
            f"## Protocol v2 Held-Out Tune — {label} (`headline >=5`, rare-quarantined)"
        )
        lines.append("")
        hl = blk.get("classes_rare_quarantined", {}).get("headline >=5", {})
        methods = hl.get("methods", {})
        lines.append(
            "| Method | Mean LPD [nats/px] | Delta LPD vs coadd_ref | Reduced chi^2/dof | Expected chi^2/dof | Pull NMAD | Frac resid RMS |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m, r in methods.items():
            dl = r.get("delta_lpd_minus_ref", {}).get("value")
            dl_s = f"{dl:+.4f}" if dl is not None else "0 (ref)"
            fr = r.get("frac_resid_rms")
            fr_s = f"{fr:.4f}" if fr is not None else "n/a"
            exp_c = r["expected_reduced_chi2_under_model"]
            lines.append(
                f"| `{m}` | {r['mean_lpd_nats_per_datum']['value']:.4f} | {dl_s} "
                f"| {r['reduced_chi2_per_dof']['value']:.4f} "
                f"| {exp_c['mean']:.4f} ± {exp_c['sd']:.4f} "
                f"| {r['pull_nmad']:.4f} | {fr_s} |"
            )
        lines.append("")

    md_path.write_text("\n".join(lines) + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="One Sky v7 Test 2 full-detector GPU suite"
    )
    ap.add_argument(
        "--suite",
        required=True,
        choices=("pure_noise", "lmc_f277w", "smacs_joint"),
    )
    ap.add_argument(
        "--splits-lmc",
        default="/arc/projects/astroai/torchsky/onesky/scripts/v7/protocol_v2/splits_v2_LMC.json",
    )
    ap.add_argument(
        "--splits-smacs",
        default="/arc/projects/astroai/torchsky/onesky/scripts/v7/protocol_v2/splits_v2_SMACS.json",
    )
    ap.add_argument(
        "--psflib-dir", default="/arc/projects/astroai/torchsky/calib/psflib/v1"
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-rounds", type=int, default=12)
    ap.add_argument(
        "--max-births-per-round",
        type=int,
        default=512,
        help="budget on births per round; a negative value means no cap (section 2.6)",
    )
    ap.add_argument("--store-dtype", choices=("float32", "float64"), default="float64")
    ap.add_argument("--enable-exposure-shift", action="store_true")
    ap.add_argument("--allow-anisotropic-cov", action="store_true")
    ap.add_argument("--tile-size", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--only-static-seed1",
        action="store_true",
        help="smacs_joint: stop after the static fit of seed 1 (atoms and fit record saved)",
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    t0 = time.perf_counter()
    if args.suite == "pure_noise":
        run_suite_pure_noise(args)
    elif args.suite == "lmc_f277w":
        run_suite_lmc_f277w(args)
    elif args.suite == "smacs_joint":
        run_suite_smacs_joint(args)
    print(
        f"=== SUITE {args.suite} COMPLETE in {time.perf_counter() - t0:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
