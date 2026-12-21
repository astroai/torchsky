"""Test 5 (onesky.md §11.1): Depth & Spatial-Frequency Coherence vs Proper Coaddition.

Implements:
- Optimal inverse-variance bilinear/drizzle coaddition baseline on a common fine sky grid.
- Optimal PSF-matched proper coaddition SNR map (Zackay & Ofek 2017 / §2.6 baseline).
- Fine-grid deconvolved/sky rendering of `SkyAtoms` (at arbitrary sub-pixel oversampling,
  band-limited by a clean evaluation beam) for comparing two independent half-sky fits.
- Azimuthally averaged 2D Fourier cross-coherence C(k) between independent half-skies
  (Fold A vs Fold B) as a function of spatial frequency k [cycles / native pixel], plus
  coherence against ground truth.
- Unbiased Fold-A-birth / Fold-B-flux depth evaluation (1/4 vs 3/4 exposures, mixed seeing).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_T1 = str(Path(__file__).resolve().parent.parent / "test1_f6")
_T2 = str(Path(__file__).resolve().parent.parent / "test2_solver")
for p in (_T1, _T2):
    if p not in sys.path:
        sys.path.insert(0, p)

from stage1_solver import (  # noqa: E402
    ExposureSpec,
    SkyAtoms,
    Stage1Config,
    _bind_shared_ops,
    _compute_effective_weights,
    _fit_weights_convex,
    _trial_score_and_fisher_maps,
)


def render_sky_atoms_on_fine_grid(
    atoms: SkyAtoms,
    bounds_sky: tuple[float, float, float, float],
    n_side: int,
    *,
    band_idx: int = 0,
    eval_sigma_arcsec: float = 0.0,
) -> np.ndarray:
    """Render `SkyAtoms` directly onto a clean fine sky grid (n_side, n_side) [flux/cell].

    Convolves each atom's intrinsic Gaussian covariance `C_n` with a tiny isotropic evaluation
    beam `eval_sigma_arcsec` (e.g. 0.25 native pixels) so exact point atoms (C=0) have well-defined
    finite bandwidth for 2D Fourier cross-coherence analysis without grid-snapping aliasing.
    """
    xmin, xmax, ymin, ymax = bounds_sky
    dx = (xmax - xmin) / n_side
    dy = (ymax - ymin) / n_side
    xc = xmin + (np.arange(n_side, dtype=np.float64) + 0.5) * dx
    yc = ymin + (np.arange(n_side, dtype=np.float64) + 0.5) * dy
    img = np.zeros((n_side, n_side), dtype=np.float64)
    if atoms.n_atoms == 0:
        return img

    s2_eval = max(float(eval_sigma_arcsec), 0.35 * min(dx, dy)) ** 2
    for n in range(atoms.n_atoms):
        w = float(atoms.weights[n, band_idx])
        if w <= 0.0:
            continue
        rx, ry = float(atoms.pos_sky[n, 0]), float(atoms.pos_sky[n, 1])
        C = (
            np.zeros((2, 2), dtype=np.float64)
            if atoms.is_point[n]
            else atoms.cov_sky[n].copy()
        )
        C[0, 0] += s2_eval
        C[1, 1] += s2_eval
        detC = max(float(C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]), 1e-30)
        inv00, inv11, inv01 = C[1, 1] / detC, C[0, 0] / detC, -C[0, 1] / detC
        # Restrict evaluation to 5-sigma bounding box for speed
        rad_x = 5.5 * math.sqrt(max(float(C[0, 0]), s2_eval))
        rad_y = 5.5 * math.sqrt(max(float(C[1, 1]), s2_eval))
        ix0 = max(0, int(math.floor((rx - rad_x - xmin) / dx)))
        ix1 = min(n_side, int(math.ceil((rx + rad_x - xmin) / dx)) + 1)
        iy0 = max(0, int(math.floor((ry - rad_y - ymin) / dy)))
        iy1 = min(n_side, int(math.ceil((ry + rad_y - ymin) / dy)) + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        dx_v = xc[ix0:ix1][None, :] - rx
        dy_v = yc[iy0:iy1][:, None] - ry
        q = inv00 * dx_v * dx_v + 2.0 * inv01 * dx_v * dy_v + inv11 * dy_v * dy_v
        g = np.exp(-0.5 * q) * (dx * dy / (2.0 * math.pi * math.sqrt(detC)))
        img[iy0:iy1, ix0:ix1] += w * g
    return img


def proper_coadd_bilinear(
    exposures: list[ExposureSpec],
    bounds_sky: tuple[float, float, float, float],
    n_side: int,
    *,
    bg_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-variance bilinear/drizzle coaddition baseline onto a common sky grid (n_side, n_side).

    Returns `(coadd_img, weight_map)` where each exposure is background-subtracted and
    inverse-variance weighted onto the target tangent-plane grid without PSF deconvolution.
    """
    xmin, xmax, ymin, ymax = bounds_sky
    dx = (xmax - xmin) / n_side
    dy = (ymax - ymin) / n_side
    xc = xmin + (np.arange(n_side, dtype=np.float64) + 0.5) * dx
    yc = ymin + (np.arange(n_side, dtype=np.float64) + 0.5) * dy
    YY, XX = np.meshgrid(yc, xc, indexing="ij")
    sky_pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)

    num = np.zeros(n_side * n_side, dtype=np.float64)
    den = np.zeros(n_side * n_side, dtype=np.float64)

    for i, exp in enumerate(exposures):
        H, W = exp.y.shape
        bg = (
            float(bg_values[i])
            if bg_values is not None
            else (float(np.median(exp.y[exp.mask])) if np.any(exp.mask) else 0.0)
        )
        p = (
            exp.wcs.sky_to_pixel(sky_pts)
            if hasattr(exp.wcs, "sky_to_pixel")
            else exp.wcs.sky_to_pixel_and_jacobian(sky_pts)[0]
        )
        fx, fy = p[:, 0], p[:, 1]
        ix = np.floor(fx).astype(np.int32)
        iy = np.floor(fy).astype(np.int32)
        ok = (ix >= 0) & (ix < W - 1) & (iy >= 0) & (iy < H - 1)
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            continue
        ix0, iy0 = ix[idx], iy[idx]
        tx = fx[idx] - ix0
        ty = fy[idx] - iy0
        # Only use corners where all 4 pixels are unmasked
        m_ok = (
            exp.mask[iy0, ix0]
            & exp.mask[iy0, ix0 + 1]
            & exp.mask[iy0 + 1, ix0]
            & exp.mask[iy0 + 1, ix0 + 1]
        )
        idx = idx[m_ok]
        ix0, iy0, tx, ty = ix0[m_ok], iy0[m_ok], tx[m_ok], ty[m_ok]
        if idx.size == 0:
            continue
        y_sub = exp.y.astype(np.float64) - bg
        v_e = np.maximum(exp.var0.astype(np.float64), 1e-30)
        w00 = (1.0 - ty) * (1.0 - tx)
        w01 = (1.0 - ty) * tx
        w10 = ty * (1.0 - tx)
        w11 = ty * tx
        val = (
            w00 * y_sub[iy0, ix0]
            + w01 * y_sub[iy0, ix0 + 1]
            + w10 * y_sub[iy0 + 1, ix0]
            + w11 * y_sub[iy0 + 1, ix0 + 1]
        )
        var_interp = (
            (w00 * w00) * v_e[iy0, ix0]
            + (w01 * w01) * v_e[iy0, ix0 + 1]
            + (w10 * w10) * v_e[iy0 + 1, ix0]
            + (w11 * w11) * v_e[iy0 + 1, ix0 + 1]
        )
        inv_v = 1.0 / np.maximum(var_interp, 1e-30)
        num[idx] += inv_v * val
        den[idx] += inv_v

    coadd = np.where(den > 0.0, num / np.maximum(den, 1e-30), 0.0).reshape(
        n_side, n_side
    )
    return coadd, den.reshape(n_side, n_side)


def matched_filter_coadd_snr(
    exposures: list[ExposureSpec],
    bounds_sky: tuple[float, float, float, float],
    n_side: int,
    cfg: Stage1Config,
    *,
    bg_values: np.ndarray | None = None,
) -> np.ndarray:
    """Optimal PSF-matched linear coaddition SNR map (Zackay & Ofek 2017 proper coadd baseline)."""
    _bind_shared_ops(exposures, cfg)
    xmin, xmax, ymin, ymax = bounds_sky
    dx = (xmax - xmin) / n_side
    dy = (ymax - ymin) / n_side
    xc = xmin + (np.arange(n_side, dtype=np.float64) + 0.5) * dx
    yc = ymin + (np.arange(n_side, dtype=np.float64) + 0.5) * dy
    YY, XX = np.meshgrid(yc, xc, indexing="ij")
    sky_pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)

    g_tot = np.zeros(n_side * n_side, dtype=np.float64)
    I_tot = np.zeros(n_side * n_side, dtype=np.float64)

    for i, exp in enumerate(exposures):
        assert exp.f6_op is not None
        bg = (
            float(bg_values[i])
            if bg_values is not None
            else (float(np.median(exp.y[exp.mask])) if np.any(exp.mask) else 0.0)
        )
        w_e = np.where(exp.mask, 1.0 / np.maximum(exp.var0, 1e-30), 0.0)
        g_e, I_e = _trial_score_and_fisher_maps(
            exp.f6_op, w_e, exp.y.astype(np.float64) - bg, sigma_pix=0.0
        )
        H, W = exp.y.shape
        p = (
            exp.wcs.sky_to_pixel(sky_pts)
            if hasattr(exp.wcs, "sky_to_pixel")
            else exp.wcs.sky_to_pixel_and_jacobian(sky_pts)[0]
        )
        fx, fy = p[:, 0], p[:, 1]
        ix = np.floor(fx).astype(np.int32)
        iy = np.floor(fy).astype(np.int32)
        ok = (ix >= 0) & (ix < W - 1) & (iy >= 0) & (iy < H - 1)
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            continue
        ix0, iy0 = ix[idx], iy[idx]
        tx, ty = fx[idx] - ix0, fy[idx] - iy0
        w00 = (1.0 - ty) * (1.0 - tx)
        w01 = (1.0 - ty) * tx
        w10 = ty * (1.0 - tx)
        w11 = ty * tx
        g_tot[idx] += (
            w00 * g_e[iy0, ix0]
            + w01 * g_e[iy0, ix0 + 1]
            + w10 * g_e[iy0 + 1, ix0]
            + w11 * g_e[iy0 + 1, ix0 + 1]
        )
        I_tot[idx] += (
            w00 * I_e[iy0, ix0]
            + w01 * I_e[iy0, ix0 + 1]
            + w10 * I_e[iy0 + 1, ix0]
            + w11 * I_e[iy0 + 1, ix0 + 1]
        )

    snr = np.where(I_tot > 1e-18, g_tot / np.sqrt(np.maximum(I_tot, 1e-30)), 0.0)
    return snr.reshape(n_side, n_side)


def fourier_cross_coherence(
    img_a: np.ndarray,
    img_b: np.ndarray,
    grid_pix_arcsec: float,
    native_pix_arcsec: float,
    *,
    k_edges_cyc_per_nat_pix: np.ndarray | None = None,
    hann_window: bool = True,
) -> dict[str, np.ndarray]:
    """Azimuthally averaged 2D Fourier cross-coherence C(k) between two independent half-skies.

    C(k) = Re(<A(k) B*(k)>) / sqrt(<|A(k)|^2> <|B(k)|^2>) in [-1, 1].
    Frequencies are reported in `cycles / native pixel` so native Nyquist is identically 0.5!
    """
    a = np.asarray(img_a, dtype=np.float64) - float(np.mean(img_a))
    b = np.asarray(img_b, dtype=np.float64) - float(np.mean(img_b))
    ny, nx = a.shape
    if hann_window:
        wy = np.hanning(ny)[:, None]
        wx = np.hanning(nx)[None, :]
        win = wy * wx
        a = a * win
        b = b * win

    Fa = np.fft.rfft2(a)
    Fb = np.fft.rfft2(b)
    # Frequency in cycles per native pixel = freq_grid [cyc/grid_px] * (native_pix / grid_pix)
    scale = float(native_pix_arcsec) / float(grid_pix_arcsec)
    ky = np.fft.fftfreq(ny)[:, None] * scale
    kx = np.fft.rfftfreq(nx)[None, :] * scale
    kr = np.hypot(kx, ky)

    if k_edges_cyc_per_nat_pix is None:
        k_max = 0.5 * scale
        k_edges_cyc_per_nat_pix = np.linspace(0.05, min(k_max, 1.25), 13)
    edges = np.asarray(k_edges_cyc_per_nat_pix, dtype=np.float64)
    n_bins = edges.size - 1
    k_mid = 0.5 * (edges[:-1] + edges[1:])
    coh = np.full(n_bins, np.nan, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    # Weight interior rfft modes by 2 (conjugate symmetry) so azimuthal average is exact
    mult = np.full(Fa.shape, 2.0, dtype=np.float64)
    mult[:, 0] = 1.0
    if nx % 2 == 0:
        mult[:, -1] = 1.0

    cross = np.real(Fa * np.conj(Fb)) * mult
    pa = (np.abs(Fa) ** 2) * mult
    pb = (np.abs(Fb) ** 2) * mult

    for i in range(n_bins):
        sel = (kr >= edges[i]) & (kr < edges[i + 1])
        counts[i] = int(np.sum(sel))
        if counts[i] == 0:
            continue
        den = math.sqrt(max(float(np.sum(pa[sel])) * float(np.sum(pb[sel])), 0.0))
        coh[i] = float(np.sum(cross[sel]) / den) if den > 1e-30 else 0.0

    return {
        "k_edges": edges,
        "k_mid": k_mid,
        "coherence": coh,
        "n_modes": counts,
    }


def evaluate_fold_ab_depth(
    atoms_fold_a: SkyAtoms,
    exposures_fold_b: list[ExposureSpec],
    true_pos_sky: np.ndarray,
    true_flux: np.ndarray,
    cfg: Stage1Config,
    *,
    match_radius_arcsec: float = 0.12,
    confirm_sigma: float = 3.0,
) -> dict[str, Any]:
    """Score Fold-A births on independent Fold-B exposures (unbiased flux & confirmation rate, §2.6)."""
    _bind_shared_ops(exposures_fold_b, cfg)
    n_true = int(true_pos_sky.shape[0])
    n_det = atoms_fold_a.n_atoms

    # Fit Fold-A atom fluxes strictly on independent Fold-B exposures (zero selection bias!)
    bg_b = np.array(
        [
            float(np.median(e.y[e.mask])) if np.any(e.mask) else 0.0
            for e in exposures_fold_b
        ],
        dtype=np.float64,
    )
    w_eff_b = [
        _compute_effective_weights(
            e, np.full_like(e.y, bg_b[i], dtype=np.float64), enable_rare_tail=False
        )[2]
        for i, e in enumerate(exposures_fold_b)
    ]
    w_b, _, _, _ = _fit_weights_convex(
        atoms_fold_a, bg_b, exposures_fold_b, w_eff_b, cfg
    )

    matched_true = 0
    matched_flux_ratios: list[float] = []
    used_det: set[int] = set()
    for t_idx in range(n_true):
        if n_det == 0:
            break
        d = np.hypot(
            atoms_fold_a.pos_sky[:, 0] - true_pos_sky[t_idx, 0],
            atoms_fold_a.pos_sky[:, 1] - true_pos_sky[t_idx, 1],
        )
        j = int(np.argmin(d))
        if float(d[j]) <= match_radius_arcsec and j not in used_det:
            matched_true += 1
            used_det.add(j)
            if true_flux[t_idx] > 0:
                matched_flux_ratios.append(float(w_b[j, 0] / true_flux[t_idx]))

    n_false = max(0, n_det - matched_true)
    # Count how many Fold-A births retain positive confirmed flux on independent Fold-B
    n_confirmed_b = int(np.sum(w_b[:, 0] > 0.0)) if n_det > 0 else 0
    return {
        "n_true": n_true,
        "n_detected": n_det,
        "n_matched": matched_true,
        "n_false": n_false,
        "completeness": matched_true / max(n_true, 1),
        "n_confirmed_fold_b": n_confirmed_b,
        "mean_fold_b_flux_ratio": (
            float(np.mean(matched_flux_ratios)) if matched_flux_ratios else float("nan")
        ),
    }
