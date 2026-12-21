"""Stage-One Solver for One Sky Version 7 + v7b (onesky.md §2.6, §11.1 Test 2).

Full-detector GPU-scalable implementation of the catalogue-free, L1-free Stage-One round:
- Single atom population across all scales (exact points C=0 + elliptical Gaussians;
  no diffuse grid, no size floor, no L1 penalty in any weight fit).
- Exact (F6) rendering via Test 1 winner `FreeFormFFTF6` (O=3, sigma_g=0.95).
- Multiple exposures of the same (detector, filter) share a single `FreeFormFFTF6` operator
  to keep peak GPU RAM < 2 GB on a 12 GB MIG slice while streaming exposures one at a time.
- Step 1 (Birth): GPU-native 2-FFT trial search across all tree orders (exact g and I on
  arbitrary masks and uneven variance), global best-order selection by Lambda^1D (with
  coarsest-order tie-break), plus Schur-complement `birth_mode="gain"` on blends.
- Step 2 (Weights): unpenalized strictly convex non-negative fit (w >= 0, exact analytical
  background profiling) via preconditioned FISTA with adaptive restart under frozen
  expected-Fisher variance and one-sided cosmic-ray IRLS (F7) activated from Round 2 onward.
- Step 3 (Removal): O(N log N) cKDTree overlap graph + exact leave-one-out NNLS gain
  (using tight local boxes on full 2048x2048 detectors for O(N) runtime).
- Step 4 (Slide): O(1)-FFT vectorized analytic coordinate, proper-motion (F2), and
  covariance slide via `op.transpose_with_coords` with metric damping and backtracking line
  search (exact points C=0 open only if normalized score exceeds `size_open_delta_ll`).
- Optional Arm 2b (Free Kernel): projected gradient step on compact oversampled kernel h_k[0]
  via `op.kernel_grad_h0` + exact §2.10 flux and zero-first-moment gauge projection.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import maximum_filter
from scipy.optimize import nnls
from scipy.spatial import cKDTree

_T1_DIR = str(Path(__file__).resolve().parent.parent / "test1_f6")
if _T1_DIR not in sys.path:
    sys.path.insert(0, _T1_DIR)

from candidate_b_freeform import FreeFormFFTF6, TiledFreeFormFFTF6  # noqa: E402
from psf_models import OpticalPSFBasis  # noqa: E402


@dataclass
class LinearTangentWCS:
    """Affine tangent-plane WCS mapping sky offsets r=(x_sky, y_sky) [arcsec] -> detector (x, y) [px]."""

    H: int
    W: int
    pix_scale_arcsec: float = 0.031
    rot_rad: float = 0.0
    shift_pix: tuple[float, float] = (0.0, 0.0)
    extra_shift_sky: tuple[float, float] = (0.0, 0.0)

    def sky_to_pixel(self, r_arcsec: np.ndarray) -> np.ndarray:
        p, _ = self.sky_to_pixel_and_jacobian(r_arcsec)
        return p

    def sky_to_pixel_and_jacobian(
        self, r_arcsec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r = np.asarray(r_arcsec, dtype=np.float64)
        inv_s = 1.0 / self.pix_scale_arcsec
        c, s = math.cos(self.rot_rad), math.sin(self.rot_rad)
        J0 = np.array([[c * inv_s, -s * inv_s], [s * inv_s, c * inv_s]])
        r_adj = r + np.array(self.extra_shift_sky, dtype=np.float64)[None, :]
        p = r_adj @ J0.T
        p[:, 0] += 0.5 * self.W + self.shift_pix[0]
        p[:, 1] += 0.5 * self.H + self.shift_pix[1]
        J = np.broadcast_to(J0[None, :, :], (r.shape[0], 2, 2)).copy()
        return p, J

    def pixel_to_sky(self, p_xy: np.ndarray) -> np.ndarray:
        p = np.asarray(p_xy, dtype=np.float64)
        dx = (p[:, 0] - 0.5 * self.W - self.shift_pix[0]) * self.pix_scale_arcsec
        dy = (p[:, 1] - 0.5 * self.H - self.shift_pix[1]) * self.pix_scale_arcsec
        c, s = math.cos(self.rot_rad), math.sin(self.rot_rad)
        rx = c * dx + s * dy - self.extra_shift_sky[0]
        ry = -s * dx + c * dy - self.extra_shift_sky[1]
        return np.stack([rx, ry], axis=-1)


@dataclass
class ExposureSpec:
    """One calibrated exposure entering Stage One."""

    name: str
    y: (
        np.ndarray
    )  # (H, W) observed pixel values (kept in CPU RAM; streamed to GPU per op)
    mask: np.ndarray  # (H, W) bool, True = valid pixel
    # (H, W) noise variance at the mean `var0_level` (read noise plus the photon noise of that
    # level; never from y). See `model_variance` for the law built on it.
    var0: np.ndarray
    basis: OpticalPSFBasis
    wcs: Any  # implements sky_to_pixel_and_jacobian(r_arcsec) & pixel_to_sky(p_xy)
    band_idx: int = 0
    epoch_yr: float = 0.0
    gain_inv: float = 0.0
    model_err_frac: float = 0.0
    rare_event_tail: bool = False
    pi_tail: float = 1e-3
    kappa_tail: float = 20.0
    bg_free: bool = True
    readout_mode: str = "UNKNOWN"
    unit_key: str = ""
    f6_op: FreeFormFFTF6 | TiledFreeFormFFTF6 | None = None
    kernel_group: str = (
        ""  # exposures sharing a kernel_group share one FreeFormFFTF6 instance
    )
    surface_brightness: bool = (
        False  # True for MJy/sr data: multiply atom amplitude by |det(J)|
    )
    psf_coeff_fn: Any = (
        None  # optional callable p_xy (N,2) -> c_q (N, Q+1) with c_0 == 1 (F5)
    )
    # Mean (data units) at which `var0` was evaluated. 0 means `var0` is the variance at zero
    # signal. A loader that puts the sky's photon noise in `var0` must give the sky level here.
    var0_level: float = 0.0
    # Part of `var0` that is the photon noise of `var0_level` (0 when a loader cannot separate it).
    var0_photon: float = 0.0


def model_variance(
    exp: ExposureSpec, mu: np.ndarray, var0: np.ndarray | None = None
) -> np.ndarray:
    """Variance of the data of `exp` at the model mean `mu`: the law of (F7). No mask is applied.

    `exp.var0` is the variance at the mean `exp.var0_level`, so the photon noise of that level
    is already in it. Only the departure of `mu` from the level changes the variance:

        d = mu - var0_level
        V = var0 + gain_inv * d + (model_err_frac * d)**2          for d >= 0
        V = var0 - var0_photon * min(-d, var0_level) / var0_level  for d < 0

    Below the level the photon part of `var0` falls in proportion to the mean, down to
    `var0 - var0_photon` (the variance at zero signal) at `mu = 0`; where a loader cannot
    separate that part (`var0_photon = 0`) the variance stays at `var0`. With `var0_level = 0`
    the law is `var0 + gain_inv * max(mu, 0) + (model_err_frac * max(mu, 0))**2`.

    Adding `gain_inv * mu` to a `var0` that already holds the sky's photon noise counts that
    noise twice (measured on SMACS, 29 November 2026: 1.87 times the pipeline variance in
    empty sky on NIRCam F277W).
    """
    mu64 = np.asarray(mu, dtype=np.float64)
    v0 = np.asarray(exp.var0 if var0 is None else var0, dtype=np.float64)
    level = float(exp.var0_level)
    d = mu64 - level
    up = np.maximum(d, 0.0)
    V = v0 + exp.gain_inv * up + (exp.model_err_frac**2) * (up * up)
    photon = float(exp.var0_photon)
    if level > 0.0 and photon > 0.0:
        down = np.clip(-d, 0.0, level) / level
        V = np.where(v0 > photon, V - photon * down, V)
    return V


@dataclass
class SkyAtoms:
    """Single population of sky atoms across all scales (exact points C=0 allowed)."""

    pos_sky: np.ndarray  # (N, 2) sky tangent coords [arcsec]
    vel_sky: np.ndarray  # (N, 2) proper motion [arcsec/yr] (F2)
    cov_sky: (
        np.ndarray
    )  # (N, 2, 2) sky-frame Gaussian covariance [arcsec^2] (0 for exact points)
    is_point: np.ndarray  # (N,) bool: True for exact point atoms (C=0)
    weights: np.ndarray  # (N, K) non-negative fluxes w_{nk} >= 0
    birth_order: np.ndarray  # (N,) int: tree order at birth (diagnostic only)
    active_mask: np.ndarray | None = (
        None  # optional (N, K) bool: active (n, k) weight support (F10)
    )
    # optional (N,) int: round in which the atom was born (0 = given at the start; diagnostic)
    birth_round: np.ndarray | None = None

    @property
    def n_atoms(self) -> int:
        return int(self.pos_sky.shape[0])

    @classmethod
    def empty(cls, n_bands: int) -> SkyAtoms:
        return cls(
            pos_sky=np.zeros((0, 2), dtype=np.float64),
            vel_sky=np.zeros((0, 2), dtype=np.float64),
            cov_sky=np.zeros((0, 2, 2), dtype=np.float64),
            is_point=np.zeros((0,), dtype=bool),
            weights=np.zeros((0, n_bands), dtype=np.float64),
            birth_order=np.zeros((0,), dtype=np.int64),
            active_mask=np.zeros((0, n_bands), dtype=bool),
            birth_round=np.zeros((0,), dtype=np.int64),
        )

    def copy(self) -> SkyAtoms:
        return SkyAtoms(
            pos_sky=self.pos_sky.copy(),
            vel_sky=self.vel_sky.copy(),
            cov_sky=self.cov_sky.copy(),
            is_point=self.is_point.copy(),
            weights=self.weights.copy(),
            birth_order=self.birth_order.copy(),
            active_mask=None if self.active_mask is None else self.active_mask.copy(),
            birth_round=None if self.birth_round is None else self.birth_round.copy(),
        )


@dataclass
class Stage1Config:
    """Hyperparameters of Stage One (no L1 cost anywhere!)."""

    k_sigma: float = 5.0
    k_sigma_fn: Any = (
        None  # optional callable (sky_x, sky_y, band_idx, sigma_pix) -> k_tilde (F9)
    )
    birth_mode: str = "residual"  # "residual" (Lambda^1D) or "gain" (Schur blend gain)
    max_rounds: int = 12
    # None: an atom is born at every peak above its threshold (section 2.6 has no cap).
    # An integer is a budget on births per round, largest excess first; 0 means no births.
    max_births_per_round: int | None = None
    trial_orders_pix: tuple[float, ...] = (16.0, 8.0, 4.0, 2.0, 1.0, 0.0)
    trial_width_ratio: float = 0.75
    enable_slide: bool = True
    enable_motion: bool = False
    enable_exposure_shift: bool = (
        False  # zero-mean per-exposure (dX_e, dY_e) refinement in Slide
    )
    allow_size_open: bool = True
    allow_anisotropic_cov: bool = True
    size_open_delta_ll: float = 16.0
    slide_steps: int = 6
    weight_iters: int = 200
    weight_tol: float = 1e-5
    stop_tol: float = 0.05
    learn_kernel: bool = False  # Arm 2b: free compact oversampled kernel h_k[0]
    kernel_steps_per_round: int = 3
    kernel_lr: float = 0.3
    oversample: int = 3
    sigma_g: float = 0.95
    tile_size: int | None = (
        None  # if set (< max(H, W)), binds TiledFreeFormFFTF6 for bounded VRAM
    )
    fista_device_budget_mb: float = (
        2048.0  # stage (y, w_eff) on device during FISTA up to this budget
    )
    device: str = "cpu"
    dtype: str = "float64"
    verbose: bool = False


@dataclass
class Stage1Result:
    """Outputs and stopping certificate of a Stage-One solve."""

    atoms: SkyAtoms
    bg: np.ndarray
    models: list[np.ndarray]
    w_eff: list[np.ndarray]
    rounds: int
    converged: bool
    stopping_certificate: dict[str, Any]
    history: list[dict[str, Any]] = field(default_factory=list)
    wall_s: float = 0.0
    learned_h0: dict[str, np.ndarray] = field(default_factory=dict)


def _bind_shared_ops(exposures: list[ExposureSpec], cfg: Stage1Config) -> None:
    """Ensure every exposure has an (F6) operator, sharing instances by kernel_group."""
    dt = torch.float64 if cfg.dtype == "float64" else torch.float32
    cache: dict[tuple[str, int, int, str, int | None], Any] = {}
    for exp in exposures:
        if exp.f6_op is not None:
            continue
        H, W = exp.y.shape
        use_tiled = cfg.tile_size is not None and cfg.tile_size < max(H, W)
        tkey = cfg.tile_size if use_tiled else None
        gkey = exp.kernel_group or f"{exp.basis.name}|{exp.band_idx}"
        key = (gkey, H, W, exp.basis.name, tkey)
        if key not in cache:
            if use_tiled and cfg.tile_size is not None:
                cache[key] = TiledFreeFormFFTF6(
                    basis=exp.basis,
                    H=H,
                    W=W,
                    tile_size=cfg.tile_size,
                    oversample=cfg.oversample,
                    sigma_g=cfg.sigma_g,
                    device=cfg.device,
                    dtype=dt,
                )
            else:
                cache[key] = FreeFormFFTF6(
                    basis=exp.basis,
                    H=H,
                    W=W,
                    oversample=cfg.oversample,
                    sigma_g=cfg.sigma_g,
                    device=cfg.device,
                    dtype=dt,
                )
        exp.f6_op = cache[key]


def _atoms_to_detector(
    atoms: SkyAtoms, exp: ExposureSpec, t0_yr: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map sky atoms (with motion F2) -> (p_xy, C_det, J, flux_fac) for exposure `exp`.

    When `exp.surface_brightness` is True (MJy/sr data), `flux_fac = |det(J)|` [pix^2/arcsec^2]
    converts integrated sky flux w [MJy/sr * arcsec^2] to pixel surface brightness [MJy/sr]
    without double-counting pixel solid angle across pixel scales or SIP distortion.
    """
    if atoms.n_atoms == 0:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 2, 2), dtype=np.float64),
            np.zeros((0, 2, 2), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    r_t = atoms.pos_sky + atoms.vel_sky * (exp.epoch_yr - t0_yr)
    p_xy, J = exp.wcs.sky_to_pixel_and_jacobian(r_t)
    C_det = np.einsum("nij,njk,nlk->nil", J, atoms.cov_sky, J)
    if np.any(atoms.is_point):
        C_det[atoms.is_point] = 0.0
    if exp.surface_brightness:
        flux_fac = np.abs(J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0])
    else:
        flux_fac = np.ones((atoms.n_atoms,), dtype=np.float64)
    return p_xy, C_det, J, flux_fac


def _psf_mode_coeffs(exp: ExposureSpec, p_xy: np.ndarray, q1: int) -> np.ndarray:
    """Evaluate spatial PSF mode coefficients c_q(p) (N, Q+1) with c_0 == 1 (F5)."""
    N = p_xy.shape[0]
    if exp.psf_coeff_fn is not None and q1 > 1:
        c = np.asarray(exp.psf_coeff_fn(p_xy), dtype=np.float64)
        if c.shape[1] >= q1:
            return c[:, :q1]
        out = np.zeros((N, q1), dtype=np.float64)
        out[:, : c.shape[1]] = c
        return out
    out = np.zeros((N, q1), dtype=np.float64)
    out[:, 0] = 1.0
    return out


def _render_exposure(
    atoms: SkyAtoms,
    exp: ExposureSpec,
    bg_e: float,
    cfg: Stage1Config,
    t0_yr: float = 0.0,
) -> np.ndarray:
    H, W = exp.y.shape
    if atoms.n_atoms == 0:
        return np.full((H, W), float(bg_e), dtype=np.float64)
    if exp.f6_op is None:
        _bind_shared_ops([exp], cfg)
    assert exp.f6_op is not None
    op = exp.f6_op
    p_xy, C_det, _, flux_fac = _atoms_to_detector(atoms, exp, t0_yr)
    c_q = _psf_mode_coeffs(exp, p_xy, op.Q1)
    S = (atoms.weights[:, exp.band_idx] * flux_fac)[:, None] * c_q
    img = (
        op.forward(
            torch.as_tensor(p_xy, device=op.device, dtype=op.dtype),
            torch.as_tensor(C_det, device=op.device, dtype=op.dtype),
            torch.as_tensor(S, device=op.device, dtype=op.dtype),
        )
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    return img + float(bg_e)


def _compute_effective_weights(
    exp: ExposureSpec, mu: np.ndarray, enable_rare_tail: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute frozen expected-Fisher variance V(mu), one-sided cosmic-ray IRLS p_in, and w_eff (F7)."""
    var0_safe = np.where(
        exp.mask & np.isfinite(exp.var0) & (exp.var0 > 0.0), exp.var0, 1.0
    )
    V = model_variance(exp, mu, var0=var0_safe)
    V = np.where(exp.mask, np.maximum(V, 1e-30), 1.0)
    if enable_rare_tail and exp.rare_event_tail and exp.pi_tail > 0.0:
        y_safe = np.where(exp.mask, exp.y, 0.0)
        resid = np.where(exp.mask, y_safe - mu, 0.0)
        r_pos = np.maximum(resid, 0.0)
        r2_over_v = (r_pos * r_pos) / V
        kap = float(exp.kappa_tail)
        log_odds = (
            math.log(exp.pi_tail / max(1.0 - exp.pi_tail, 1e-15))
            - math.log(kap)
            + 0.5 * r2_over_v * (1.0 - 1.0 / (kap * kap))
        )
        p_in = np.where(
            resid <= 0.0,
            1.0,
            np.where(
                log_odds > 40.0,
                0.0,
                np.where(
                    log_odds < -40.0,
                    1.0,
                    1.0 / (1.0 + np.exp(np.clip(log_odds, -40.0, 40.0))),
                ),
            ),
        )
    else:
        p_in = np.ones_like(V)
    w_eff = np.where(exp.mask & np.isfinite(exp.y), p_in / V, 0.0)
    return V, p_in, w_eff


def _weighted_nll_2x(
    exposures: list[ExposureSpec],
    models: list[np.ndarray],
    w_eff_list: list[np.ndarray],
) -> float:
    tot = 0.0
    for exp, mu, w in zip(exposures, models, w_eff_list):
        r = np.where(exp.mask, exp.y - mu, 0.0)
        tot += float(np.sum(w * r * r))
    return tot


def _correlate_2d_torch(
    img_np: np.ndarray,
    ker_zero_t: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> np.ndarray:
    """GPU-native zero-padded 2D correlation: out[y, x] = sum_{dy, dx} img[y+dy, x+dx] ker[dy, dx]."""
    H, W = img_np.shape
    # Pad by at most 2*min(H, 96) for local PSF/trial kernels, or full 2*H for small images
    pad_y = min(H, 192)
    pad_x = min(W, 192)
    Hp = _next_smooth(H + pad_y)
    Wp = _next_smooth(W + pad_x)
    hy_pos = min((H + 1) // 2, Hp // 2)
    hy_neg = min(H // 2, Hp // 2 - 1)
    hx_pos = min((W + 1) // 2, Wp // 2)
    hx_neg = min(W // 2, Wp // 2 - 1)

    k_pad = torch.zeros((Hp, Wp), device=device, dtype=dtype)
    k_pad[:hy_pos, :hx_pos] = ker_zero_t[:hy_pos, :hx_pos]
    if hx_neg > 0:
        k_pad[:hy_pos, -hx_neg:] = ker_zero_t[:hy_pos, -hx_neg:]
    if hy_neg > 0:
        k_pad[-hy_neg:, :hx_pos] = ker_zero_t[-hy_neg:, :hx_pos]
    if hy_neg > 0 and hx_neg > 0:
        k_pad[-hy_neg:, -hx_neg:] = ker_zero_t[-hy_neg:, -hx_neg:]

    i_pad = torch.zeros((Hp, Wp), device=device, dtype=dtype)
    i_pad[:H, :W] = torch.as_tensor(img_np, device=device, dtype=dtype)
    out = torch.fft.irfft2(
        torch.fft.rfft2(i_pad) * torch.fft.rfft2(k_pad).conj(), s=(Hp, Wp)
    )
    return out[:H, :W].cpu().numpy().astype(np.float64)


def _next_smooth(n: int) -> int:
    m = n
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def _trial_native_kernel_torch(op: FreeFormFFTF6, sigma_pix: float) -> torch.Tensor:
    """Render one centered trial atom of width `sigma_pix` onto native (H, W) zero-centered tensor."""
    H, W = op.H, op.W
    cy, cx = H // 2, W // 2
    pos = torch.tensor([[float(cx), float(cy)]], device=op.device, dtype=op.dtype)
    cov = torch.zeros((1, 2, 2), device=op.device, dtype=op.dtype)
    if sigma_pix > 0.0:
        cov[0, 0, 0] = sigma_pix * sigma_pix
        cov[0, 1, 1] = sigma_pix * sigma_pix
    S = torch.zeros((1, op.Q1), device=op.device, dtype=op.dtype)
    S[0, 0] = 1.0
    k = op.forward(pos, cov, S)
    return torch.roll(k, shifts=(-cy, -cx), dims=(0, 1))


def _fisher_map_for_trial_sigma(
    op: FreeFormFFTF6,
    w_eff: np.ndarray,
    sigma_pix: float,
    k0_cache: dict[tuple[int, float], torch.Tensor] | None = None,
) -> np.ndarray:
    ckey = (id(op), round(float(sigma_pix), 5))
    if k0_cache is not None and ckey in k0_cache:
        k0 = k0_cache[ckey]
    else:
        k0 = _trial_native_kernel_torch(op, sigma_pix)
        if k0_cache is not None:
            k0_cache[ckey] = k0
    return np.maximum(_correlate_2d_torch(w_eff, k0 * k0, op.device, op.dtype), 0.0)


def _trial_score_and_fisher_maps(
    op: FreeFormFFTF6,
    w_eff: np.ndarray,
    resid: np.ndarray,
    sigma_pix: float,
    k0_cached: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    k0 = _trial_native_kernel_torch(op, sigma_pix) if k0_cached is None else k0_cached
    g_map = _correlate_2d_torch(w_eff * resid, k0, op.device, op.dtype)
    I_map = np.maximum(_correlate_2d_torch(w_eff, k0 * k0, op.device, op.dtype), 0.0)
    return g_map, I_map


def _atom_diagonal_fisher(
    op: FreeFormFFTF6,
    pos_xy: np.ndarray,
    cov_2x2: np.ndarray,
    w_eff: np.ndarray,
    k0_cache: dict[tuple[int, float], torch.Tensor] | None = None,
) -> np.ndarray:
    """Fast O(B * HW log HW) diagonal Fisher I_n = sum_i w_eff[i] M_{i,n}^2 on GPU."""
    N = pos_xy.shape[0]
    if N == 0:
        return np.zeros((0,), dtype=np.float64)
    H, W = op.H, op.W
    is_pt = np.max(np.abs(cov_2x2), axis=(1, 2)) <= 1e-12
    I_out = np.zeros(N, dtype=np.float64)
    in_bounds = (
        (pos_xy[:, 0] >= -8)
        & (pos_xy[:, 0] < W + 8)
        & (pos_xy[:, 1] >= -8)
        & (pos_xy[:, 1] < H + 8)
    )
    pt_idx = np.nonzero(is_pt & in_bounds)[0]
    if pt_idx.size > 0:
        I_map = _fisher_map_for_trial_sigma(op, w_eff, sigma_pix=0.0, k0_cache=k0_cache)
        ix = np.clip(np.round(pos_xy[pt_idx, 0]).astype(int), 0, W - 1)
        iy = np.clip(np.round(pos_xy[pt_idx, 1]).astype(int), 0, H - 1)
        I_out[pt_idx] = np.maximum(I_map[iy, ix], 0.0)

    ext_idx = np.nonzero((~is_pt) & in_bounds)[0]
    if ext_idx.size > 0:
        dets = np.maximum(
            cov_2x2[ext_idx, 0, 0] * cov_2x2[ext_idx, 1, 1]
            - cov_2x2[ext_idx, 0, 1] ** 2,
            1e-12,
        )
        sigs = dets**0.25
        bins = np.round(np.log2(np.maximum(sigs, 0.125)) * 2.0) / 2.0
        for bval in np.unique(bins):
            sub = ext_idx[bins == bval]
            sig_rep = float(2.0**bval)
            I_map = _fisher_map_for_trial_sigma(
                op, w_eff, sigma_pix=sig_rep, k0_cache=k0_cache
            )
            ix = np.clip(np.round(pos_xy[sub, 0]).astype(int), 0, W - 1)
            iy = np.clip(np.round(pos_xy[sub, 1]).astype(int), 0, H - 1)
            I_out[sub] = np.maximum(I_map[iy, ix], 0.0)
    return I_out


def _fit_weights_convex(
    atoms: SkyAtoms,
    bg: np.ndarray,
    exposures: list[ExposureSpec],
    w_eff_list: list[np.ndarray],
    cfg: Stage1Config,
    t0_yr: float = 0.0,
    *,
    bands_to_fit: set[int] | None = None,
    max_iters: int | None = None,
    prev_models: list[np.ndarray] | None = None,
    k0_cache: dict[tuple[int, float], torch.Tensor] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Step 2: Unpenalized strictly convex fit of w >= 0 (with profiled bg) via Per-Band
    Exact-Quadratic Projected Barzilai-Borwein (Dai-Fletcher PBB, Numer. Math. 2005).

    Because Stage-One exposures are strictly decoupled across bands `exp.band_idx`, each band
    solves its own diagonally preconditioned NNLS QP with independent alternating BB1/BB2 steps,
    exact relative quadratic energy `df = 0.5 * (g_k + g_try)^T d` (immune to float32 constant-floor
    cancellation), and zero-extra-FFT exact 1D feasible line-search safeguard (`tau in [0, 1]`).
    """
    N = atoms.n_atoms
    K = atoms.weights.shape[1]
    bg_out = bg.copy()
    if N == 0:
        models = []
        for e_idx, (exp, w_e) in enumerate(zip(exposures, w_eff_list)):
            if exp.bg_free:
                wsum = float(np.sum(w_e))
                y_s = np.where(exp.mask, exp.y, 0.0)
                bg_out[e_idx] = float(np.sum(w_e * y_s) / wsum) if wsum > 0 else 0.0
            models.append(np.full_like(exp.y, bg_out[e_idx], dtype=np.float64))
        return (
            atoms.weights.copy(),
            bg_out,
            models,
            {"iters": 0, "kkt_max": 0.0, "converged": True},
        )

    fit_bands = sorted(set(range(K)) if bands_to_fit is None else set(bands_to_fit))
    if k0_cache is None:
        k0_cache = {}
    n_iters_max = cfg.weight_iters if max_iters is None else int(max_iters)
    support = (
        np.ones((N, K), dtype=bool)
        if atoms.active_mask is None
        else np.asarray(atoms.active_mask, dtype=bool)
    )
    w_final = atoms.weights.copy()

    if prev_models is not None:
        mods_final = list(prev_models)
    else:
        fit_band_set = set(fit_bands)
        mods_final = [
            _render_exposure(atoms, e, bg_out[i], cfg, t0_yr)
            if e.band_idx not in fit_band_set
            else np.empty((0, 0), dtype=np.float64)
            for i, e in enumerate(exposures)
        ]

    elem_bytes = 8 if cfg.dtype == "float64" else 4
    # In float32, rounding noise in g_u scales as ~1e-7 * max(u); cap tolerance above noise floor
    rel_floor = 1e-4 if cfg.dtype == "float32" else 0.0
    max_iters_used = 0
    max_kkt_all = 0.0
    all_converged = True

    for k in fit_bands:
        active_e_idx = [i for i, e in enumerate(exposures) if e.band_idx == k]
        if not active_e_idx:
            continue

        det_coords = [
            _atoms_to_detector(atoms, exposures[i], t0_yr) for i in active_e_idx
        ]
        ops = [exposures[i].f6_op for i in active_e_idx]
        assert all(op is not None for op in ops)

        dev_pos = [
            torch.as_tensor(p, device=op.device, dtype=op.dtype)
            for op, (p, _, _, _) in zip(ops, det_coords)
        ]
        dev_cov = [
            torch.as_tensor(c, device=op.device, dtype=op.dtype)
            for op, (_, c, _, _) in zip(ops, det_coords)
        ]
        flux_facs = [f for _, _, _, f in det_coords]
        mode_coeffs = [
            _psf_mode_coeffs(exposures[i], p, op.Q1)
            for i, op, (p, _, _, _) in zip(active_e_idx, ops, det_coords)
        ]

        I_k = np.zeros(N, dtype=np.float64)
        for i, op, (p_xy, C_det, _, f_fac) in zip(active_e_idx, ops, det_coords):
            I_k += _atom_diagonal_fisher(
                op, p_xy, C_det, w_eff_list[i], k0_cache=k0_cache
            ) * (f_fac * f_fac)

        act_k = support[:, k] & (I_k > 1e-30)
        inv_sI = np.where(act_k, 1.0 / np.sqrt(np.maximum(I_k, 1e-30)), 0.0)
        w_sum_exp = np.array(
            [float(np.sum(w_eff_list[i])) for i in active_e_idx], dtype=np.float64
        )

        # Device-native staging per band up to `fista_device_budget_mb`
        tot_mb = sum(2 * exposures[i].y.size * elem_bytes for i in active_e_idx) / (
            1024.0 * 1024.0
        )
        stage_on_dev = tot_mb <= cfg.fista_device_budget_mb
        if stage_on_dev:
            y_devs: list[torch.Tensor | None] = [
                torch.as_tensor(
                    np.where(exposures[i].mask, exposures[i].y, 0.0),
                    device=op.device,
                    dtype=op.dtype,
                )
                for i, op in zip(active_e_idx, ops)
            ]
            w_devs: list[torch.Tensor | None] = [
                torch.as_tensor(w_eff_list[i], device=op.device, dtype=op.dtype)
                for i, op in zip(active_e_idx, ops)
            ]
        else:
            y_devs = [None] * len(active_e_idx)
            w_devs = [None] * len(active_e_idx)

        def _get_yw(loc_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            op = ops[loc_idx]
            yt = y_devs[loc_idx]
            wt = w_devs[loc_idx]
            if yt is None or wt is None:
                gi = active_e_idx[loc_idx]
                e = exposures[gi]
                yt = torch.as_tensor(
                    np.where(e.mask, e.y, 0.0), device=op.device, dtype=op.dtype
                )
                wt = torch.as_tensor(w_eff_list[gi], device=op.device, dtype=op.dtype)
            return yt, wt

        def _eval_grad_k(u_vec: np.ndarray) -> np.ndarray:
            w_vec = u_vec * inv_sI
            g_w = np.zeros(N, dtype=np.float64)
            for loc_idx, (gi, op, pt, ct, f_fac, cq) in enumerate(
                zip(active_e_idx, ops, dev_pos, dev_cov, flux_facs, mode_coeffs)
            ):
                exp = exposures[gi]
                S = (w_vec * f_fac)[:, None] * cq
                m0 = op.forward(
                    pt, ct, torch.as_tensor(S, device=op.device, dtype=op.dtype)
                )
                yt, wt = _get_yw(loc_idx)
                if exp.bg_free and w_sum_exp[loc_idx] > 0:
                    bg_out[gi] = (
                        float((wt * (yt - m0)).sum().item()) / w_sum_exp[loc_idx]
                    )
                wr = wt * (m0 + bg_out[gi] - yt)
                g_S = op.transpose(pt, ct, wr).cpu().numpy().astype(np.float64)
                g_w += np.sum(g_S * cq, axis=1) * f_fac
            return g_w * inv_sI

        u = np.where(
            act_k,
            np.maximum(atoms.weights[:, k] * np.sqrt(np.maximum(I_k, 0.0)), 0.0),
            0.0,
        )
        g_cur = _eval_grad_k(u) if np.any(act_k) else np.zeros(N, dtype=np.float64)
        f_rel = 0.0
        f_hist = [0.0]
        alpha = 1.0
        it_k = 0
        kkt_k = 0.0
        conv_k = False
        interp_streak = 0

        for it in range(1, n_iters_max + 1):
            kkt_vec = np.where(
                act_k,
                np.where(u > 1e-12, np.abs(g_cur), np.maximum(-g_cur, 0.0)),
                0.0,
            )
            kkt_k = float(np.max(kkt_vec)) if kkt_vec.size else 0.0
            tol_eff = max(cfg.weight_tol, rel_floor * max(float(np.max(u)), 1.0))
            if kkt_k <= tol_eff:
                conv_k = True
                break

            it_k = it
            u_try = np.where(act_k, np.maximum(u - alpha * g_cur, 0.0), 0.0)
            d = u_try - u
            gd = float(np.sum(g_cur * d))
            if gd >= -1e-30:
                conv_k = True
                break

            g_try = _eval_grad_k(u_try)
            y = g_try - g_cur
            dy = float(np.sum(d * y))
            # Exact quadratic objective change f(u_try) - f(u) in float64 (zero constant-floor cancellation!)
            df_exact = 0.5 * float(np.sum((g_cur + g_try) * d))
            f_try = f_rel + df_exact
            f_ref = max(f_hist[-8:])

            if f_try <= f_ref + 1e-4 * gd:
                u = u_try
                g_cur = g_try
                f_rel = f_try
                interp_streak = 0
            else:
                # Exact 1D quadratic minimizer along feasible segment u + tau * d (zero extra FFTs!)
                tau = float(np.clip(-gd / max(dy, 1e-30), 0.0, 1.0))
                u = np.where(act_k, np.maximum(u + tau * d, 0.0), 0.0)
                f_rel = f_rel + tau * gd + 0.5 * (tau * tau) * dy
                interp_streak += 1
                if interp_streak >= 8:
                    g_cur = _eval_grad_k(u)
                    interp_streak = 0
                else:
                    g_cur = g_cur + tau * y

            f_hist.append(f_rel)
            if dy > 1e-30:
                dd = float(np.sum(d * d))
                yy = float(np.sum(y * y))
                alpha = (dd / dy) if (it % 2 == 1) else (dy / max(yy, 1e-30))
                alpha = float(np.clip(alpha, 1e-4, 1e3))
            else:
                alpha = 0.5

        if not conv_k:
            kkt_vec = np.where(
                act_k,
                np.where(u > 1e-12, np.abs(g_cur), np.maximum(-g_cur, 0.0)),
                0.0,
            )
            kkt_k = float(np.max(kkt_vec)) if kkt_vec.size else 0.0
            tol_eff = max(cfg.weight_tol, rel_floor * max(float(np.max(u)), 1.0))
            conv_k = kkt_k <= tol_eff

        max_iters_used = max(max_iters_used, it_k)
        max_kkt_all = max(max_kkt_all, kkt_k)
        all_converged = all_converged and conv_k
        w_final[:, k] = u * inv_sI

        for loc_idx, (gi, op, pt, ct, f_fac, cq) in enumerate(
            zip(active_e_idx, ops, dev_pos, dev_cov, flux_facs, mode_coeffs)
        ):
            exp = exposures[gi]
            S = (w_final[:, k] * f_fac)[:, None] * cq
            m0 = op.forward(
                pt, ct, torch.as_tensor(S, device=op.device, dtype=op.dtype)
            )
            yt, wt = _get_yw(loc_idx)
            if exp.bg_free and w_sum_exp[loc_idx] > 0:
                bg_out[gi] = float((wt * (yt - m0)).sum().item()) / w_sum_exp[loc_idx]
            mods_final[gi] = (m0 + bg_out[gi]).cpu().numpy().astype(np.float64)

        y_devs.clear()
        w_devs.clear()

    return (
        w_final,
        bg_out,
        mods_final,
        {"iters": max_iters_used, "kkt_max": max_kkt_all, "converged": all_converged},
    )


def _build_birth_grid_cache(
    exposures: list[ExposureSpec],
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None],
]:
    """Precompute reference sky grid and exact bilinear projections to every exposure once.

    For large detectors (H*W > 16384), evaluates exact WCS on a 33x33 node grid and applies
    exact cubic spline interpolation (< 1e-6 px accuracy on order-5 TAN-SIP, >500x faster).
    """
    ref_exp = exposures[0]
    H, W = ref_exp.y.shape
    use_spline = (H * W) > 16384

    if use_spline:
        from scipy.interpolate import RectBivariateSpline

        n_c = 33
        gy_c = np.linspace(0.0, float(H - 1), n_c)
        gx_c = np.linspace(0.0, float(W - 1), n_c)
        YYc, XXc = np.meshgrid(gy_c, gx_c, indexing="ij")
        ref_pc = np.stack([XXc.ravel(), YYc.ravel()], axis=-1)
        sky_c = ref_exp.wcs.pixel_to_sky(ref_pc).reshape(n_c, n_c, 2)
        ys = np.arange(H, dtype=np.float64)
        xs = np.arange(W, dtype=np.float64)
        sky_x_grid = RectBivariateSpline(gy_c, gx_c, sky_c[:, :, 0], kx=3, ky=3)(ys, xs)
        sky_y_grid = RectBivariateSpline(gy_c, gx_c, sky_c[:, :, 1], kx=3, ky=3)(ys, xs)
        sky_c_flat = sky_c.reshape(-1, 2)
    else:
        yy, xx = np.mgrid[0:H, 0:W]
        ref_p = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float64)
        sky_grid = ref_exp.wcs.pixel_to_sky(ref_p)  # (H*W, 2)
        sky_x_grid = sky_grid[:, 0].reshape(H, W)
        sky_y_grid = sky_grid[:, 1].reshape(H, W)

    proj_maps: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    ] = []
    for exp in exposures:
        if exp is ref_exp:
            proj_maps.append(None)
        else:
            if use_spline:
                if hasattr(exp.wcs, "sky_to_pixel"):
                    pe_c = exp.wcs.sky_to_pixel(sky_c_flat).reshape(n_c, n_c, 2)
                else:
                    pe_c = exp.wcs.sky_to_pixel_and_jacobian(sky_c_flat)[0].reshape(
                        n_c, n_c, 2
                    )
                fx = RectBivariateSpline(gy_c, gx_c, pe_c[:, :, 0], kx=3, ky=3)(
                    ys, xs
                ).ravel()
                fy = RectBivariateSpline(gy_c, gx_c, pe_c[:, :, 1], kx=3, ky=3)(
                    ys, xs
                ).ravel()
            else:
                if hasattr(exp.wcs, "sky_to_pixel"):
                    p_e = exp.wcs.sky_to_pixel(sky_grid)
                else:
                    p_e, _ = exp.wcs.sky_to_pixel_and_jacobian(sky_grid)
                fx = p_e[:, 0]
                fy = p_e[:, 1]
            He, We = exp.y.shape
            ix = np.floor(fx).astype(np.int32)
            iy = np.floor(fy).astype(np.int32)
            ok = (ix >= 0) & (ix < We - 1) & (iy >= 0) & (iy < He - 1)
            tx = (fx[ok] - ix[ok]).astype(np.float64)
            ty = (fy[ok] - iy[ok]).astype(np.float64)
            proj_maps.append((ok, iy[ok], ix[ok], ty, tx))
    return sky_x_grid, sky_y_grid, proj_maps


def _step_births(
    atoms: SkyAtoms,
    exposures: list[ExposureSpec],
    models: list[np.ndarray],
    w_eff_list: list[np.ndarray],
    cfg: Stage1Config,
    t0_yr: float = 0.0,
    birth_cache: tuple[
        np.ndarray,
        np.ndarray,
        list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None],
    ]
    | None = None,
    round_idx: int = 0,
    stats: dict[str, Any] | None = None,
) -> tuple[SkyAtoms, int, float, dict[str, int]]:
    """Step 1: multi-order trial search; atoms are born at the peaks of Lambda^1D above threshold.

    With `cfg.max_births_per_round = None` every peak that passes the separation and duplicate
    rules is born (section 2.6). `stats`, when given, receives the number of peaks above
    threshold, the number of new atoms and whether a cap stopped the births.
    """
    ref_exp = exposures[0]
    H, W = ref_exp.y.shape
    K = atoms.weights.shape[1]
    k2 = cfg.k_sigma * cfg.k_sigma
    pix_scale = float(getattr(ref_exp.wcs, "pix_scale_arcsec", 0.031))

    if birth_cache is None:
        sky_x_grid, sky_y_grid, proj_maps = _build_birth_grid_cache(exposures)
    else:
        sky_x_grid, sky_y_grid, proj_maps = birth_cache

    new_pos: list[np.ndarray] = []
    new_cov: list[np.ndarray] = []
    new_is_pt: list[bool] = []
    new_w: list[np.ndarray] = []
    new_act: list[np.ndarray] = []
    new_ord: list[int] = []
    exist_active = (
        np.ones_like(atoms.weights, dtype=bool)
        if atoms.active_mask is None
        else atoms.active_mask.copy()
    )
    n_reactivated = 0
    births_by_order: dict[str, int] = {
        f"ord_{i}_d{d:g}": 0 for i, d in enumerate(cfg.trial_orders_pix)
    }
    max_excess = -float("inf")

    # Cache trial kernels per (op_id, rounded sigma) so shared-operator exposures don't re-FFT k0
    k0_trial_cache: dict[tuple[int, float], torch.Tensor] = {}

    order_results: list[
        tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for ord_idx, cell_pix in enumerate(cfg.trial_orders_pix):
        sigma_pix = 0.0 if cell_pix <= 0.0 else cfg.trial_width_ratio * cell_pix
        g_tot = np.zeros((K, H, W), dtype=np.float64)
        I_tot = np.zeros((K, H, W), dtype=np.float64)
        for exp, mu, w_e, pmap in zip(exposures, models, w_eff_list, proj_maps):
            assert exp.f6_op is not None
            op = exp.f6_op
            exp_scale = float(getattr(exp.wcs, "pix_scale_arcsec", pix_scale))
            sig_e = sigma_pix * (pix_scale / exp_scale)
            ckey = (id(op), round(sig_e, 5))
            if ckey not in k0_trial_cache:
                k0_trial_cache[ckey] = _trial_native_kernel_torch(op, sig_e)
            g_e, I_e = _trial_score_and_fisher_maps(
                op,
                w_e,
                np.where(exp.mask, exp.y - mu, 0.0),
                sig_e,
                k0_cached=k0_trial_cache[ckey],
            )
            if exp.surface_brightness:
                ff = 1.0 / (exp_scale * exp_scale)
                g_e = g_e * ff
                I_e = I_e * (ff * ff)
            if pmap is None:
                g_tot[exp.band_idx] += g_e
                I_tot[exp.band_idx] += I_e
            else:
                ok, iy0, ix0, ty, tx = pmap
                w00 = (1.0 - ty) * (1.0 - tx)
                w01 = (1.0 - ty) * tx
                w10 = ty * (1.0 - tx)
                w11 = ty * tx
                g_proj = np.zeros(H * W, dtype=np.float64)
                I_proj = np.zeros(H * W, dtype=np.float64)
                g_proj[ok] = (
                    g_e[iy0, ix0] * w00
                    + g_e[iy0, ix0 + 1] * w01
                    + g_e[iy0 + 1, ix0] * w10
                    + g_e[iy0 + 1, ix0 + 1] * w11
                )
                I_proj[ok] = (
                    I_e[iy0, ix0] * w00
                    + I_e[iy0, ix0 + 1] * w01
                    + I_e[iy0 + 1, ix0] * w10
                    + I_e[iy0 + 1, ix0 + 1] * w11
                )
                g_tot[exp.band_idx] += g_proj.reshape(H, W)
                I_tot[exp.band_idx] += I_proj.reshape(H, W)

        valid_I = I_tot > 1e-18
        lam_1d = np.where(
            valid_I, (np.maximum(g_tot, 0.0) ** 2) / np.maximum(I_tot, 1e-30), 0.0
        )
        if cfg.k_sigma_fn is not None:
            k_grid = np.stack(
                [
                    np.asarray(
                        cfg.k_sigma_fn(sky_x_grid, sky_y_grid, k, sigma_pix),
                        dtype=np.float64,
                    )
                    for k in range(K)
                ],
                axis=0,
            )
            k2_grid = k_grid * k_grid
            best_band = np.argmax(lam_1d - k2_grid, axis=0)
            best_lam = np.take_along_axis(lam_1d, best_band[None], axis=0)[0]
            best_k2 = np.take_along_axis(k2_grid, best_band[None], axis=0)[0]
        else:
            best_band = np.argmax(lam_1d, axis=0)
            best_lam = np.max(lam_1d, axis=0)
            best_k2 = np.full((H, W), k2, dtype=np.float64)
        best_valid = np.any(valid_I, axis=0)

        if cfg.birth_mode == "gain" and atoms.n_atoms > 0:
            best_lam = _upgrade_blend_gain_map(
                best_lam,
                best_band,
                g_tot,
                I_tot,
                sigma_pix,
                atoms,
                exposures,
                w_eff_list,
                cfg,
                t0_yr,
                sky_x_grid,
                sky_y_grid,
            )

        if np.any(best_valid):
            ord_excess = float(
                np.max(np.sqrt(best_lam[best_valid]) - np.sqrt(best_k2[best_valid]))
            )
            max_excess = max(max_excess, ord_excess)
        order_results.append(
            (ord_idx, sigma_pix, best_lam, best_k2, best_valid, g_tot, I_tot)
        )

    cap = cfg.max_births_per_round
    n_orders = len(cfg.trial_orders_pix)
    sig_by_ord = [
        0.0 if c <= 0.0 else cfg.trial_width_ratio * c for c in cfg.trial_orders_pix
    ]
    cand_sc: list[np.ndarray] = []
    cand_ord: list[np.ndarray] = []
    cand_y: list[np.ndarray] = []
    cand_x: list[np.ndarray] = []
    n_candidates = 0
    for ord_idx, sigma_pix, best_lam, best_k2, best_valid, _, _ in order_results:
        # Birth only at 2D local maxima of Lambda^1D so unsubtracted bright stars/galaxies
        # never spawn fake rings of atoms on their monotonic downhill skirts in Round 1.
        local_max = best_lam >= maximum_filter(
            best_lam, size=3, mode="constant", cval=-1.0
        )
        cand_mask = best_valid & (best_lam > best_k2) & local_max
        if not np.any(cand_mask):
            continue
        ys_c, xs_c = np.nonzero(cand_mask)
        sc_c = best_lam[ys_c, xs_c] - best_k2[ys_c, xs_c]
        n_candidates += int(sc_c.size)
        if cap is not None:
            # under a budget only the best few per order can be reached
            top_k = min(sc_c.size, max(512, 12 * cap))
            if sc_c.size > top_k:
                part = np.argpartition(-sc_c, top_k)[:top_k]
                ys_c, xs_c, sc_c = ys_c[part], xs_c[part], sc_c[part]
        cand_sc.append(np.asarray(sc_c, dtype=np.float64))
        cand_ord.append(np.full(sc_c.size, ord_idx, dtype=np.int64))
        cand_y.append(np.asarray(ys_c, dtype=np.int64))
        cand_x.append(np.asarray(xs_c, dtype=np.int64))

    if cand_sc:
        sc_all = np.concatenate(cand_sc)
        ord_all = np.concatenate(cand_ord)
        y_all = np.concatenate(cand_y)
        x_all = np.concatenate(cand_x)
        # largest excess first; ties to the coarsest order, then to the order of the search
        visit = np.lexsort((np.arange(sc_all.size), ord_all, -sc_all))
    else:
        ord_all = y_all = x_all = np.zeros(0, dtype=np.int64)
        visit = np.zeros(0, dtype=np.int64)

    # Two births of one round stay apart by max(3, 2.2 * the larger of their sizes) pixels.
    # blocked[o] marks where a trial atom of order o is too close to one already chosen: the
    # same test as comparing every pair, at a cost that does not grow with their number.
    blocked = np.zeros((n_orders, H, W), dtype=bool)
    discs: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
    for oa in range(n_orders):
        for ob in range(n_orders):
            rad = max(3.0, 2.2 * max(sig_by_ord[oa], sig_by_ord[ob], 1.0))
            ri = int(math.ceil(rad))
            dd = np.arange(-ri, ri + 1)
            discs[(oa, ob)] = (
                ri,
                (dd[:, None] ** 2 + dd[None, :] ** 2) < rad * rad,
            )

    # Build cKDTree over existing atoms for fast duplicate check
    exist_tree = cKDTree(atoms.pos_sky) if atoms.n_atoms > 0 else None
    n_chosen = 0
    cap_reached = False
    for ci in visit:
        ord_idx, yc, xc = int(ord_all[ci]), int(y_all[ci]), int(x_all[ci])
        sigma_pix = sig_by_ord[ord_idx]
        if cap is not None and n_chosen >= cap:
            cap_reached = True
            break
        if blocked[ord_idx, yc, xc]:
            continue
        rx = float(sky_x_grid[yc, xc])
        ry = float(sky_y_grid[yc, xc])
        _, _, _, best_k2, _, g_tot, I_tot = order_results[ord_idx]
        if exist_tree is not None:
            r_dup = max(0.75, 0.5 * sigma_pix) * pix_scale
            nbrs = exist_tree.query_ball_point([rx, ry], r_dup)
            if any(atoms.birth_order[nb] == ord_idx for nb in nbrs):
                # If an existing atom sits here with an inactive band k that now crosses k_tilde^2,
                # activate that (n, k) weight instead of spawning a duplicate atom!
                for nb in nbrs:
                    if atoms.birth_order[nb] != ord_idx:
                        continue
                    for k in range(K):
                        if (
                            not exist_active[nb, k]
                            and I_tot[k, yc, xc] > 1e-18
                            and g_tot[k, yc, xc] > 0.0
                            and (g_tot[k, yc, xc] ** 2) / I_tot[k, yc, xc]
                            > float(best_k2[yc, xc])
                        ):
                            exist_active[nb, k] = True
                            n_reactivated += 1
                continue

        n_chosen += 1
        for ob in range(n_orders):
            ri, disc = discs[(ord_idx, ob)]
            y0, y1 = max(0, yc - ri), min(H, yc + ri + 1)
            x0, x1 = max(0, xc - ri), min(W, xc + ri + 1)
            blocked[ob, y0:y1, x0:x1] |= disc[
                y0 - (yc - ri) : y1 - (yc - ri), x0 - (xc - ri) : x1 - (xc - ri)
            ]
        new_pos.append(np.array([rx, ry], dtype=np.float64))
        if sigma_pix <= 0.0:
            new_cov.append(np.zeros((2, 2), dtype=np.float64))
            new_is_pt.append(True)
        else:
            s_sky = sigma_pix * pix_scale
            new_cov.append(
                np.array([[s_sky * s_sky, 0.0], [0.0, s_sky * s_sky]], dtype=np.float64)
            )
            new_is_pt.append(False)
        w_init = np.zeros(K, dtype=np.float64)
        act_init = np.zeros(K, dtype=bool)
        k2_here = float(best_k2[yc, xc])
        lam_at_pt = np.zeros(K, dtype=np.float64)
        for k in range(K):
            if I_tot[k, yc, xc] > 1e-18 and g_tot[k, yc, xc] > 0.0:
                lam_at_pt[k] = float(
                    (g_tot[k, yc, xc] * g_tot[k, yc, xc]) / I_tot[k, yc, xc]
                )
        k_win = int(np.argmax(lam_at_pt))
        for k in range(K):
            if I_tot[k, yc, xc] > 1e-18 and g_tot[k, yc, xc] > 0.0:
                # Always activate the winning band; activate secondary bands only if they have
                # meaningful pre-slide SNR (>= 0.5*k^2, ~0.71*k_sigma) so sub-threshold dropouts
                # in shallower/smaller-FOV bands do not flood _step_removals with noise weights.
                if k == k_win or lam_at_pt[k] >= 0.5 * k2_here:
                    w_init[k] = float(g_tot[k, yc, xc] / I_tot[k, yc, xc])
                    act_init[k] = True
        new_w.append(w_init)
        new_act.append(act_init)
        new_ord.append(ord_idx)
        births_by_order[f"ord_{ord_idx}_d{cfg.trial_orders_pix[ord_idx]:g}"] += 1

    n_born = len(new_pos)
    if stats is not None:
        stats.update(
            n_candidates=n_candidates,
            n_new_atoms=n_born,
            n_reactivated=n_reactivated,
            births_cap=cap,
            births_cap_reached=cap_reached,
        )
    if n_born == 0:
        if n_reactivated > 0:
            out_re = atoms.copy()
            out_re.active_mask = exist_active
            return out_re, n_reactivated, max_excess, births_by_order
        return atoms, 0, max_excess, births_by_order

    out = SkyAtoms(
        pos_sky=np.vstack([atoms.pos_sky, np.asarray(new_pos)])
        if atoms.n_atoms
        else np.asarray(new_pos),
        vel_sky=np.vstack([atoms.vel_sky, np.zeros((n_born, 2))])
        if atoms.n_atoms
        else np.zeros((n_born, 2)),
        cov_sky=np.concatenate([atoms.cov_sky, np.asarray(new_cov)], axis=0)
        if atoms.n_atoms
        else np.asarray(new_cov),
        is_point=np.concatenate([atoms.is_point, np.asarray(new_is_pt, dtype=bool)])
        if atoms.n_atoms
        else np.asarray(new_is_pt, dtype=bool),
        weights=np.vstack([atoms.weights, np.asarray(new_w)])
        if atoms.n_atoms
        else np.asarray(new_w),
        birth_order=np.concatenate(
            [atoms.birth_order, np.asarray(new_ord, dtype=np.int64)]
        )
        if atoms.n_atoms
        else np.asarray(new_ord, dtype=np.int64),
        active_mask=np.vstack([exist_active, np.asarray(new_act, dtype=bool)])
        if atoms.n_atoms
        else np.asarray(new_act, dtype=bool),
        birth_round=np.concatenate(
            [_birth_rounds(atoms), np.full(n_born, int(round_idx), dtype=np.int64)]
        ),
    )
    return out, n_born + n_reactivated, max_excess, births_by_order


def _local_stamp_approx(
    k0_center: np.ndarray,
    H: int,
    W: int,
    px: float,
    py: float,
    C_det: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> np.ndarray:
    """Fast local box stamp for Gram matrix on large detectors (exact shift + Gaussian width)."""
    # k0_center is a small centered native stamp (2*r+1, 2*r+1) of a point atom
    bh, bw = y1 - y0, x1 - x0
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    dx = xx - px
    dy = yy - py
    # Check if exact point: bilinearly shift k0_center directly!
    if float(np.max(np.abs(C_det))) <= 1e-12:
        hk, wk = k0_center.shape
        rky, rkx = hk // 2, wk // 2
        fx = dx + rkx
        fy = dy + rky
        ix = np.floor(fx).astype(np.int32)
        iy = np.floor(fy).astype(np.int32)
        tx = fx - ix
        ty = fy - iy
        ok = (ix >= 0) & (ix < wk - 1) & (iy >= 0) & (iy < hk - 1)
        out = np.zeros((bh, bw), dtype=np.float64)
        if np.any(ok):
            ix0, iy0 = ix[ok], iy[ok]
            tx0, ty0 = tx[ok], ty[ok]
            out[ok] = (
                k0_center[iy0, ix0] * (1.0 - ty0) * (1.0 - tx0)
                + k0_center[iy0, ix0 + 1] * (1.0 - ty0) * tx0
                + k0_center[iy0 + 1, ix0] * ty0 * (1.0 - tx0)
                + k0_center[iy0 + 1, ix0 + 1] * ty0 * tx0
            )
        return out
    # Extended atom: add PSF variance ~0.6^2 to C_det for fast local Gram overlap
    C_eff = C_det + 0.36 * np.eye(2)
    det = max(C_eff[0, 0] * C_eff[1, 1] - C_eff[0, 1] ** 2, 1e-12)
    inv00, inv11, inv01 = C_eff[1, 1] / det, C_eff[0, 0] / det, -C_eff[0, 1] / det
    quad = inv00 * dx * dx + 2.0 * inv01 * dx * dy + inv11 * dy * dy
    g = np.exp(-0.5 * quad) / (2.0 * math.pi * math.sqrt(det))
    return g


def _extract_centered_point_stamp(op: FreeFormFFTF6, half: int = 12) -> np.ndarray:
    k_zero = _trial_native_kernel_torch(op, 0.0).cpu().numpy().astype(np.float64)
    hy = min(half, max(0, (k_zero.shape[0] - 1) // 2))
    hx = min(half, max(0, (k_zero.shape[1] - 1) // 2))
    k_c = np.roll(np.roll(k_zero, hy, axis=0), hx, axis=1)
    return k_c[: 2 * hy + 1, : 2 * hx + 1].copy()


def _upgrade_blend_gain_map(
    best_lam: np.ndarray,
    best_band: np.ndarray,
    g_tot: np.ndarray,
    I_tot: np.ndarray,
    sigma_pix: float,
    atoms: SkyAtoms,
    exposures: list[ExposureSpec],
    w_eff_list: list[np.ndarray],
    cfg: Stage1Config,
    t0_yr: float,
    sky_x_grid: np.ndarray,
    sky_y_grid: np.ndarray,
) -> np.ndarray:
    """Compute Schur-complement blend gain Lambda_blend = g^2 / I_eff near existing atoms."""
    k2 = cfg.k_sigma * cfg.k_sigma
    cand = (best_lam >= 0.35 * k2) & (best_lam <= k2 * 1.05)
    if not np.any(cand):
        return best_lam
    out = best_lam.copy()
    ys, xs = np.nonzero(cand)
    top = np.argsort(-best_lam[ys, xs])[:64]
    ref_scale = float(getattr(exposures[0].wcs, "pix_scale_arcsec", 0.031))
    tree = cKDTree(atoms.pos_sky)
    det_all = [_atoms_to_detector(atoms, exp, t0_yr) for exp in exposures]
    small_mode = max(exposures[0].y.shape) <= 128
    k0_cache = (
        None
        if small_mode
        else [_extract_centered_point_stamp(exp.f6_op, 12) for exp in exposures]  # type: ignore[arg-type]
    )

    for idx_t in top:
        yc, xc = int(ys[idx_t]), int(xs[idx_t])
        k = int(best_band[yc, xc])
        g0 = float(g_tot[k, yc, xc])
        I0 = float(I_tot[k, yc, xc])
        if g0 <= 0.0 or I0 <= 1e-18:
            continue
        rx, ry = float(sky_x_grid[yc, xc]), float(sky_y_grid[yc, xc])
        r_search = max(6.0, 4.0 * sigma_pix) * ref_scale
        nbrs = [
            nb
            for nb in tree.query_ball_point([rx, ry], r_search)
            if atoms.weights[nb, k] > 0
        ]
        if not nbrs or len(nbrs) > 12:
            continue
        m = len(nbrs)
        G_loc = np.zeros((m + 1, m + 1), dtype=np.float64)
        for e_idx, (exp, w_e, (p_all, C_all, _, f_all)) in enumerate(
            zip(exposures, w_eff_list, det_all)
        ):
            if exp.band_idx != k:
                continue
            assert exp.f6_op is not None
            op = exp.f6_op
            p_tr, J_tr = exp.wcs.sky_to_pixel_and_jacobian(np.array([[rx, ry]]))
            f_tr = (
                abs(
                    float(J_tr[0, 0, 0] * J_tr[0, 1, 1] - J_tr[0, 0, 1] * J_tr[0, 1, 0])
                )
                if exp.surface_brightness
                else 1.0
            )
            C_tr = np.zeros((2, 2), dtype=np.float64)
            if sigma_pix > 0.0:
                s_sky = sigma_pix * ref_scale
                C_tr = J_tr[0] @ (s_sky * s_sky * np.eye(2)) @ J_tr[0].T
            if small_mode:
                S1 = torch.zeros((1, op.Q1), device=op.device, dtype=op.dtype)
                S1[0, 0] = 1.0
                stamps = [
                    op.forward(
                        torch.as_tensor(p_tr, device=op.device, dtype=op.dtype),
                        torch.as_tensor(C_tr[None], device=op.device, dtype=op.dtype),
                        S1,
                    )
                    .cpu()
                    .numpy()
                    .ravel()
                    * f_tr
                ]
                for ni in nbrs:
                    stamps.append(
                        op.forward(
                            torch.as_tensor(
                                p_all[ni : ni + 1], device=op.device, dtype=op.dtype
                            ),
                            torch.as_tensor(
                                C_all[ni : ni + 1], device=op.device, dtype=op.dtype
                            ),
                            S1,
                        )
                        .cpu()
                        .numpy()
                        .ravel()
                        * float(f_all[ni])
                    )
                M_mat = np.stack(stamps, axis=1)
                G_loc += (M_mat * w_e.ravel()[:, None]).T @ M_mat
            else:
                H_e, W_e = exp.y.shape
                px0, py0 = int(round(float(p_tr[0, 0]))), int(round(float(p_tr[0, 1])))
                y0, y1 = max(0, py0 - 16), min(H_e, py0 + 17)
                x0, x1 = max(0, px0 - 16), min(W_e, px0 + 17)
                if y0 >= y1 or x0 >= x1:
                    continue
                assert k0_cache is not None
                k0c = k0_cache[e_idx]
                stamps = [
                    _local_stamp_approx(
                        k0c,
                        H_e,
                        W_e,
                        float(p_tr[0, 0]),
                        float(p_tr[0, 1]),
                        C_tr,
                        y0,
                        y1,
                        x0,
                        x1,
                    ).ravel()
                    * f_tr
                ]
                for ni in nbrs:
                    stamps.append(
                        _local_stamp_approx(
                            k0c,
                            H_e,
                            W_e,
                            float(p_all[ni, 0]),
                            float(p_all[ni, 1]),
                            C_all[ni],
                            y0,
                            y1,
                            x0,
                            x1,
                        ).ravel()
                        * float(f_all[ni])
                    )
                M_mat = np.stack(stamps, axis=1)
                w_box = w_e[y0:y1, x0:x1].ravel()
                G_loc += (M_mat * w_box[:, None]).T @ M_mat
        H_nn = G_loc[1:, 1:] + 1e-12 * np.eye(m)
        c_vec = G_loc[1:, 0]
        I_eff = float(G_loc[0, 0] - c_vec @ np.linalg.solve(H_nn, c_vec))
        if I_eff > 1e-12 * G_loc[0, 0]:
            out[yc, xc] = max(out[yc, xc], (g0 * g0) / I_eff)
    return out


def _subset_atoms(atoms: SkyAtoms, keep_mask: np.ndarray) -> SkyAtoms:
    return SkyAtoms(
        pos_sky=atoms.pos_sky[keep_mask].copy(),
        vel_sky=atoms.vel_sky[keep_mask].copy(),
        cov_sky=atoms.cov_sky[keep_mask].copy(),
        is_point=atoms.is_point[keep_mask].copy(),
        weights=atoms.weights[keep_mask].copy(),
        birth_order=atoms.birth_order[keep_mask].copy(),
        active_mask=None
        if atoms.active_mask is None
        else atoms.active_mask[keep_mask].copy(),
        birth_round=None
        if atoms.birth_round is None
        else atoms.birth_round[keep_mask].copy(),
    )


def _birth_rounds(atoms: SkyAtoms) -> np.ndarray:
    """Round of birth of every atom (0 where it is not recorded)."""
    if atoms.birth_round is None:
        return np.zeros(atoms.n_atoms, dtype=np.int64)
    return np.asarray(atoms.birth_round, dtype=np.int64)


def _nnls_residual_sq(a_mat: np.ndarray, rhs: np.ndarray) -> float | None:
    """min over w >= 0 of |a_mat w - rhs|^2, or None when the solver does not converge.

    scipy stops after 3 n iterations by default and raises; an ill-conditioned blend can need
    more (this ended the SMACS job of 28 November 2026 after ten rounds).
    """
    try:
        return float(nnls(a_mat, rhs)[1] ** 2)
    except RuntimeError:
        try:
            n_it = max(500, 100 * int(a_mat.shape[1]))
            return float(nnls(a_mat, rhs, maxiter=n_it)[1] ** 2)
        except RuntimeError:
            return None


def _atom_overlap_radii(atoms: SkyAtoms, ref_scale: float) -> np.ndarray:
    tr = atoms.cov_sky[:, 0, 0] + atoms.cov_sky[:, 1, 1]
    return np.maximum(2.5 * ref_scale, 2.0 * np.sqrt(np.maximum(tr, 0.0)))


def _leave_one_out_gains(
    atoms: SkyAtoms,
    exposures: list[ExposureSpec],
    w_eff_list: list[np.ndarray],
    t0_yr: float = 0.0,
    *,
    bands_filter: set[int] | None = None,
    k0_fisher_cache: dict[tuple[int, float], torch.Tensor] | None = None,
) -> tuple[np.ndarray, list[list[int]]]:
    """O(N log N) leave-one-out gain Lambda_{nk} via cKDTree overlap clusters & tight local boxes."""
    N, K = atoms.weights.shape
    lam = np.full((N, K), float("inf"), dtype=np.float64)
    n_gain_failed = 0
    if N == 0:
        return lam, []

    eval_bands = set(range(K)) if bands_filter is None else set(bands_filter)
    ref_scale = float(getattr(exposures[0].wcs, "pix_scale_arcsec", 0.031))
    rad_sky = _atom_overlap_radii(atoms, ref_scale)
    max_rad = float(np.max(rad_sky))

    # Build overlap connected components in O(N log N) without O(N^2) blowup when a few wide atoms exist:
    # compact-compact pairs use a tight radius; wide atoms query only their own overlap radius.
    tree = cKDTree(atoms.pos_sky)
    parent = list(range(N))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    r_compact = 3.5 * ref_scale
    compact_idx = np.nonzero(rad_sky <= r_compact)[0]
    wide_idx = np.nonzero(rad_sky > r_compact)[0]
    if compact_idx.size > 1:
        c_tree = cKDTree(atoms.pos_sky[compact_idx])
        for ci, cj in c_tree.query_pairs(r=2.0 * r_compact):
            i, j = int(compact_idx[ci]), int(compact_idx[cj])
            if math.hypot(
                atoms.pos_sky[i, 0] - atoms.pos_sky[j, 0],
                atoms.pos_sky[i, 1] - atoms.pos_sky[j, 1],
            ) < (rad_sky[i] + rad_sky[j]):
                _union(i, j)
    for wi in wide_idx:
        i = int(wi)
        for j in tree.query_ball_point(atoms.pos_sky[i], r=rad_sky[i] + max_rad):
            if j != i and math.hypot(
                atoms.pos_sky[i, 0] - atoms.pos_sky[j, 0],
                atoms.pos_sky[i, 1] - atoms.pos_sky[j, 1],
            ) < (rad_sky[i] + rad_sky[j]):
                _union(i, j)

    clusters_map: dict[int, list[int]] = {}
    for i in range(N):
        clusters_map.setdefault(find(i), []).append(i)
    clusters = list(clusters_map.values())

    det_coords = [_atoms_to_detector(atoms, exp, t0_yr) for exp in exposures]
    ops = [exp.f6_op for exp in exposures]
    assert all(op is not None for op in ops)
    if k0_fisher_cache is None:
        k0_fisher_cache = {}

    # 1. Exact O(1) gain for isolated single-atom clusters
    iso_nodes = [c[0] for c in clusters if len(c) == 1]
    if iso_nodes:
        iso_arr = np.asarray(iso_nodes, dtype=int)
        I_iso = np.zeros((len(iso_nodes), K), dtype=np.float64)
        for exp, w_e, op, (p_xy, C_det, _, f_fac) in zip(
            exposures, w_eff_list, ops, det_coords
        ):
            if exp.band_idx not in eval_bands:
                continue
            I_iso[:, exp.band_idx] += _atom_diagonal_fisher(
                op, p_xy[iso_arr], C_det[iso_arr], w_e, k0_cache=k0_fisher_cache
            ) * (f_fac[iso_arr] ** 2)
        for idx_i, node in enumerate(iso_nodes):
            for k in eval_bands:
                if atoms.weights[node, k] > 1e-15:
                    lam[node, k] = (atoms.weights[node, k] ** 2) * I_iso[idx_i, k]

    # 2. Multi-atom overlapping clusters
    small_mode = max(exposures[0].y.shape) <= 128
    k0_by_op: dict[int, np.ndarray] = {}
    if not small_mode:
        for op in ops:
            oid = id(op)
            if oid not in k0_by_op:
                k0_by_op[oid] = _extract_centered_point_stamp(op, 12)
    k0_cache = None if small_mode else [k0_by_op[id(op)] for op in ops]
    multi_count = sum(len(c) for c in clusters if len(c) > 1)
    band_exp_indices: dict[int, tuple[list[int], float]] = {}
    for k in range(K):
        e_k = [idx for idx, exp in enumerate(exposures) if exp.band_idx == k]
        if (not small_mode) and multi_count > 120 and len(e_k) > 8:
            stride_e = max(1, len(e_k) // 8)
            sel_e = e_k[::stride_e][:8]
            band_exp_indices[k] = (sel_e, float(len(e_k)) / float(len(sel_e)))
        else:
            band_exp_indices[k] = (e_k, 1.0)

    for comp in clusters:
        if len(comp) == 1:
            continue
        # For very large crowded clusters (> 20 atoms), evaluate each atom against its <=12 nearest neighbors
        if len(comp) <= 20:
            sub_groups = [(comp, list(range(len(comp))))]
        else:
            comp_arr_all = np.asarray(comp, dtype=int)
            sub_tree = cKDTree(atoms.pos_sky[comp_arr_all])
            sub_groups = []
            for local_i, global_i in enumerate(comp):
                _, nbr_idx = sub_tree.query(
                    atoms.pos_sky[global_i], k=min(12, len(comp))
                )
                nbr_global = [comp[int(z)] for z in np.atleast_1d(nbr_idx)]
                pos_self = nbr_global.index(global_i)
                sub_groups.append((nbr_global, [pos_self]))

        for grp, targets in sub_groups:
            m = len(grp)
            grp_arr = np.asarray(grp, dtype=int)
            for k in eval_bands:
                w_sub = atoms.weights[grp_arr, k]
                if not any(w_sub[t] > 1e-15 for t in targets):
                    continue
                G_loc = np.zeros((m, m), dtype=np.float64)
                e_list_k, e_scale_k = band_exp_indices[k]
                for e_idx in e_list_k:
                    exp = exposures[e_idx]
                    w_e = w_eff_list[e_idx]
                    op = ops[e_idx]
                    p_xy, C_det, _, f_fac = det_coords[e_idx]
                    if small_mode:
                        S1 = torch.zeros((1, op.Q1), device=op.device, dtype=op.dtype)
                        S1[0, 0] = 1.0
                        stamps = [
                            op.forward(
                                torch.as_tensor(
                                    p_xy[ni : ni + 1], device=op.device, dtype=op.dtype
                                ),
                                torch.as_tensor(
                                    C_det[ni : ni + 1], device=op.device, dtype=op.dtype
                                ),
                                S1,
                            )
                            .cpu()
                            .numpy()
                            .ravel()
                            * float(f_fac[ni])
                            for ni in grp_arr
                        ]
                        M_mat = np.stack(stamps, axis=1)
                        G_loc += (M_mat * w_e.ravel()[:, None]).T @ M_mat
                    else:
                        H_e, W_e = exp.y.shape
                        if len(targets) == 1:
                            # Tight box around the single target atom's own footprint (prevents
                            # 300x300 CPU boxes when one distant neighbor in the 12-NN group is wide)
                            t_ni = int(grp_arr[targets[0]])
                            sig_t = math.sqrt(
                                max(
                                    0.5 * float(C_det[t_ni, 0, 0] + C_det[t_ni, 1, 1]),
                                    0.0,
                                )
                            )
                            box_r = min(28, max(14, int(math.ceil(3.0 * sig_t)) + 4))
                            x0 = max(0, int(math.floor(float(p_xy[t_ni, 0]))) - box_r)
                            x1 = min(
                                W_e, int(math.ceil(float(p_xy[t_ni, 0]))) + box_r + 1
                            )
                            y0 = max(0, int(math.floor(float(p_xy[t_ni, 1]))) - box_r)
                            y1 = min(
                                H_e, int(math.ceil(float(p_xy[t_ni, 1]))) + box_r + 1
                            )
                        else:
                            pts_g = p_xy[grp_arr]
                            pad_b = 14
                            x0 = max(
                                0, int(math.floor(float(np.min(pts_g[:, 0])))) - pad_b
                            )
                            x1 = min(
                                W_e,
                                int(math.ceil(float(np.max(pts_g[:, 0])))) + pad_b + 1,
                            )
                            y0 = max(
                                0, int(math.floor(float(np.min(pts_g[:, 1])))) - pad_b
                            )
                            y1 = min(
                                H_e,
                                int(math.ceil(float(np.max(pts_g[:, 1])))) + pad_b + 1,
                            )
                        if x0 >= x1 or y0 >= y1:
                            continue
                        assert k0_cache is not None
                        k0c = k0_cache[e_idx]
                        stamps = [
                            _local_stamp_approx(
                                k0c,
                                H_e,
                                W_e,
                                float(p_xy[ni, 0]),
                                float(p_xy[ni, 1]),
                                C_det[ni],
                                y0,
                                y1,
                                x0,
                                x1,
                            ).ravel()
                            * float(f_fac[ni])
                            for ni in grp_arr
                        ]
                        M_mat = np.stack(stamps, axis=1)
                        w_box = w_e[y0:y1, x0:x1].ravel()
                        G_loc += (M_mat * w_box[:, None]).T @ M_mat
                if e_scale_k != 1.0:
                    G_loc *= e_scale_k

                eigvals, eigvecs = np.linalg.eigh(0.5 * (G_loc + G_loc.T))
                eigvals = np.maximum(eigvals, 0.0)
                R_mat = np.sqrt(eigvals)[:, None] * eigvecs.T
                rhs = R_mat @ w_sub
                for j in targets:
                    if w_sub[j] <= 1e-15:
                        continue
                    keep_j = [idx for idx in range(m) if idx != j]
                    gain_j = _nnls_residual_sq(R_mat[:, keep_j], rhs)
                    if gain_j is None:
                        # its gain is not known this round: the weight stays (gain left at inf)
                        n_gain_failed += 1
                        continue
                    lam[grp_arr[j], k] = gain_j
    if n_gain_failed:
        print(
            f"[stage1] removal: the gain of {n_gain_failed} blended weights could not be"
            " computed (nnls did not converge); they are kept this round",
            flush=True,
        )
    return lam, clusters


def _step_removals(
    atoms: SkyAtoms,
    bg: np.ndarray,
    exposures: list[ExposureSpec],
    models: list[np.ndarray],
    w_eff_list: list[np.ndarray],
    cfg: Stage1Config,
    t0_yr: float = 0.0,
    *,
    k0_cache: dict[tuple[int, float], torch.Tensor] | None = None,
) -> tuple[SkyAtoms, np.ndarray, list[np.ndarray], int, float]:
    """Step 3: Exact leave-one-out gain removal with band-decoupled independent-set pruning.

    Because bands are decoupled in Stage One, each band `k` prunes independently; within any
    large chained cluster, pairwise non-overlapping atoms (`dist >= 1.5*(r_i + r_j)`) drop
    together in one warm-started band-local FISTA refit, avoiding O(N) sequential full solves.
    """
    k2 = cfg.k_sigma * cfg.k_sigma
    n_removed = 0
    cur_atoms = atoms.copy()
    if cur_atoms.active_mask is None:
        cur_atoms.active_mask = cur_atoms.weights > 1e-15
    cur_bg = bg.copy()
    cur_models = models
    if k0_cache is None:
        k0_cache = {}

    K_tot = cur_atoms.weights.shape[1]
    ref_scale = float(getattr(exposures[0].wcs, "pix_scale_arcsec", 0.031))
    dirty_bands: set[int] = set(range(K_tot))
    all_dropped_bands: set[int] = set()
    cached_lam: np.ndarray | None = None
    last_converged = True

    while cur_atoms.n_atoms > 0:
        assert cur_atoms.active_mask is not None
        # Any active weight driven to zero by FISTA gains nothing and leaves the support (§2.6)
        cur_atoms.active_mask &= cur_atoms.weights > 1e-15
        alive = np.any(cur_atoms.active_mask, axis=1)
        if not np.all(alive):
            n_removed += int(np.sum(~alive))
            cur_atoms = _subset_atoms(cur_atoms, alive)
            if cached_lam is not None:
                cached_lam = cached_lam[alive]
            if cur_atoms.n_atoms == 0:
                _, cur_bg, cur_models, _ = _fit_weights_convex(
                    cur_atoms,
                    cur_bg,
                    exposures,
                    w_eff_list,
                    cfg,
                    t0_yr,
                    k0_cache=k0_cache,
                )
                return cur_atoms, cur_bg, cur_models, n_removed, float("inf")

        lam_dirty, clusters = _leave_one_out_gains(
            cur_atoms,
            exposures,
            w_eff_list,
            t0_yr,
            bands_filter=dirty_bands,
            k0_fisher_cache=k0_cache,
        )
        if cached_lam is None or cached_lam.shape != lam_dirty.shape:
            lam_nk = lam_dirty
        else:
            lam_nk = cached_lam
            for bk in dirty_bands:
                lam_nk[:, bk] = lam_dirty[:, bk]
        cached_lam = lam_nk

        active_mask = cur_atoms.active_mask & (cur_atoms.weights > 1e-15)
        if not np.any(active_mask):
            return (
                SkyAtoms.empty(cur_atoms.weights.shape[1]),
                cur_bg,
                cur_models,
                n_removed,
                float("inf"),
            )

        if cfg.k_sigma_fn is not None:
            sig_atoms_pix = (
                np.sqrt(
                    0.5
                    * np.maximum(
                        cur_atoms.cov_sky[:, 0, 0] + cur_atoms.cov_sky[:, 1, 1], 0.0
                    )
                )
                / ref_scale
            )
            sig_atoms_pix = np.where(cur_atoms.is_point, 0.0, sig_atoms_pix)
            k2_nk = np.empty_like(lam_nk)
            for k in range(K_tot):
                kv = np.asarray(
                    cfg.k_sigma_fn(
                        cur_atoms.pos_sky[:, 0],
                        cur_atoms.pos_sky[:, 1],
                        k,
                        sig_atoms_pix,
                    ),
                    dtype=np.float64,
                )
                k2_nk[:, k] = kv * kv
        else:
            k2_nk = np.full_like(lam_nk, k2)

        margins = lam_nk - k2_nk
        min_margin = float(np.min(margins[active_mask]))
        if min_margin >= -1e-9:
            # If warm-started removal refits stopped short of convergence, polish dirty bands once
            if all_dropped_bands and not last_converged:
                cur_atoms.weights, cur_bg, cur_models, _ = _fit_weights_convex(
                    cur_atoms,
                    cur_bg,
                    exposures,
                    w_eff_list,
                    cfg,
                    t0_yr,
                    bands_to_fit=all_dropped_bands,
                    prev_models=cur_models,
                    k0_cache=k0_cache,
                )
            return (
                cur_atoms,
                cur_bg,
                cur_models,
                n_removed,
                math.sqrt(max(float(np.min(lam_nk[active_mask])), 0.0)),
            )

        # Band-decoupled greedy independent-set pruning: drop non-overlapping failing weights
        # per band simultaneously while keeping strictly overlapping pairs sequential!
        rad_sky = _atom_overlap_radii(cur_atoms, ref_scale)
        dropped_bands: set[int] = set()
        for k in range(K_tot):
            for comp in clusters:
                failing = [
                    (float(margins[ni, k]), ni)
                    for ni in comp
                    if cur_atoms.weights[ni, k] > 1e-15 and margins[ni, k] < -1e-9
                ]
                if not failing:
                    continue
                failing.sort(key=lambda t: t[0])
                picked: list[int] = []
                for _, ni in failing:
                    if picked:
                        px_i, py_i = (
                            float(cur_atoms.pos_sky[ni, 0]),
                            float(cur_atoms.pos_sky[ni, 1]),
                        )
                        ri = float(rad_sky[ni])
                        if any(
                            math.hypot(
                                px_i - float(cur_atoms.pos_sky[pj, 0]),
                                py_i - float(cur_atoms.pos_sky[pj, 1]),
                            )
                            < 1.5 * (ri + float(rad_sky[pj]))
                            for pj in picked
                        ):
                            continue
                    picked.append(ni)
                    cur_atoms.weights[ni, k] = 0.0
                    assert cur_atoms.active_mask is not None
                    cur_atoms.active_mask[ni, k] = False
                    n_removed += 1
                    dropped_bands.add(k)

        if not dropped_bands:
            break
        all_dropped_bands.update(dropped_bands)
        dirty_bands = dropped_bands
        assert cur_atoms.active_mask is not None
        keep = np.any(cur_atoms.active_mask, axis=1)
        if not np.all(keep):
            cur_atoms = _subset_atoms(cur_atoms, keep)
            cached_lam = cached_lam[keep]
        # Warm-started band-local FISTA refit only on bands that dropped weights!
        cur_atoms.weights, cur_bg, cur_models, f_info = _fit_weights_convex(
            cur_atoms,
            cur_bg,
            exposures,
            w_eff_list,
            cfg,
            t0_yr,
            bands_to_fit=dropped_bands,
            max_iters=min(cfg.weight_iters, 35),
            prev_models=cur_models,
            k0_cache=k0_cache,
        )
        last_converged = bool(f_info.get("converged", False))

    return cur_atoms, cur_bg, cur_models, n_removed, float("inf")


def _step_slide(
    atoms: SkyAtoms,
    bg: np.ndarray,
    exposures: list[ExposureSpec],
    models: list[np.ndarray],
    w_eff_list: list[np.ndarray],
    cfg: Stage1Config,
    t0_yr: float = 0.0,
    *,
    k0_cache: dict[tuple[int, float], torch.Tensor] | None = None,
) -> tuple[SkyAtoms, list[np.ndarray]]:
    """Step 4: O(1)-FFT vectorized analytic coordinate, motion (F2), and covariance slide.

    Uses `FreeFormFFTF6.transpose_with_coords` so ALL N atoms slide simultaneously in ONE
    FFT pass per exposure (scales to 100,000 atoms on a 2048x2048 GPU detector!).
    """
    if atoms.n_atoms == 0 or not cfg.enable_slide:
        return atoms, models
    cur = atoms.copy()
    cur_models = [m.copy() for m in models]
    N = cur.n_atoms
    ref_scale = float(getattr(exposures[0].wcs, "pix_scale_arcsec", 0.031))
    epochs = np.array([e.epoch_yr for e in exposures], dtype=np.float64)
    dt_vec = epochs - t0_yr
    dt_span = float(np.max(epochs) - np.min(epochs)) if len(epochs) > 1 else 0.0
    dt_var = float(np.mean(dt_vec * dt_vec)) if len(epochs) > 1 else 0.0
    do_vel = bool(cfg.enable_motion and dt_span > 1e-3 and dt_var > 1e-6)
    if k0_cache is None:
        k0_cache = {}

    # Diagonal Fisher per atom (single pass shared with per-exposure shift curvature!)
    det_coords = [_atoms_to_detector(cur, exp, t0_yr) for exp in exposures]
    I_tot = np.zeros(N, dtype=np.float64)
    w2_I_tot = np.zeros(N, dtype=np.float64)
    do_shift = bool(cfg.enable_exposure_shift and len(exposures) > 1)
    sig_atom0 = np.sqrt(
        0.5 * np.maximum(cur.cov_sky[:, 0, 0] + cur.cov_sky[:, 1, 1], 0.0)
    )
    H_shift_exp = np.array(
        [
            4.0 / (float(getattr(e.wcs, "pix_scale_arcsec", ref_scale)) ** 2)
            for e in exposures
        ],
        dtype=np.float64,
    )
    for e_idx, (exp, w_e, (p_xy, C_det, _, f_fac)) in enumerate(
        zip(exposures, w_eff_list, det_coords)
    ):
        assert exp.f6_op is not None
        I_e = _atom_diagonal_fisher(exp.f6_op, p_xy, C_det, w_e, k0_cache=k0_cache) * (
            f_fac * f_fac
        )
        I_tot += I_e
        w2_Ie = (cur.weights[:, exp.band_idx] ** 2) * I_e
        w2_I_tot += w2_Ie
        if do_shift:
            exp_sc = float(getattr(exp.wcs, "pix_scale_arcsec", ref_scale))
            sig_eff_e = np.maximum(sig_atom0, 0.50 * exp_sc)
            H_shift_exp[e_idx] += float(np.sum(0.5 * w2_Ie / (sig_eff_e * sig_eff_e)))

    base_2nll = _weighted_nll_2x(exposures, cur_models, w_eff_list)
    step_scale = 1.0

    for _ in range(cfg.slide_steps):
        # 1. Exact vectorized analytic gradient of 2*NLL = sum_e ||sqrt(w_e)(mu_e - y_e)||^2
        # Note: d/dtheta (0.5 * sum w (mu - y)^2) = <dmu/dtheta, w*(mu - y)>, so descent is -grad!
        g_pos_sky = np.zeros((N, 2), dtype=np.float64)
        g_vel_sky = np.zeros((N, 2), dtype=np.float64)
        g_cov_sky = np.zeros((N, 2, 2), dtype=np.float64)
        g_w_nk = np.zeros((N, cur.weights.shape[1]), dtype=np.float64)
        g_shift_exp = np.zeros((len(exposures), 2), dtype=np.float64)

        for e_idx, (exp, mod, w_e) in enumerate(zip(exposures, cur_models, w_eff_list)):
            assert exp.f6_op is not None
            op = exp.f6_op
            p_xy, C_det, J, f_fac = _atoms_to_detector(cur, exp, t0_yr)
            cq = _psf_mode_coeffs(exp, p_xy, op.Q1)
            S = (cur.weights[:, exp.band_idx] * f_fac)[:, None] * cq
            y_s = np.where(exp.mask, exp.y, 0.0)
            wr = np.where(exp.mask, w_e * (mod - y_s), 0.0)
            gS_det, gp_det, gc_det = op.transpose_with_coords(
                torch.as_tensor(p_xy, device=op.device, dtype=op.dtype),
                torch.as_tensor(C_det, device=op.device, dtype=op.dtype),
                torch.as_tensor(S, device=op.device, dtype=op.dtype),
                torch.as_tensor(wr, device=op.device, dtype=op.dtype),
            )
            gS_np = gS_det.cpu().numpy().astype(np.float64)
            gp_np = gp_det.cpu().numpy().astype(np.float64)
            gc_np = gc_det.cpu().numpy().astype(np.float64)
            g_w_nk[:, exp.band_idx] += np.sum(gS_np * cq, axis=1) * f_fac
            # Pull detector gradients back to sky tangent plane via exact WCS Jacobian J = dp/dr:
            # g_r = J^T g_p ;  g_Csky = J^T g_Cdet J
            gr_e = np.einsum("nji,nj->ni", J, gp_np)
            g_pos_sky += gr_e
            if do_shift:
                g_shift_exp[e_idx] = np.sum(gr_e, axis=0)
            if do_vel:
                g_vel_sky += float(dt_vec[e_idx]) * gr_e
            g_cov_sky += np.einsum("nji,njk,nkl->nil", J, gc_np, J)

        # Natural metric curvature per atom (Gauss-Newton diagonal in atom's own convolved scale)
        s2_atom = 0.5 * np.maximum(cur.cov_sky[:, 0, 0] + cur.cov_sky[:, 1, 1], 0.0)
        s2_eff = s2_atom + (0.50 * ref_scale) ** 2
        sig_eff = np.sqrt(s2_eff)
        # Curvature of 0.5*2nll w.r.t. sky position [arcsec^-2]: H_pos = w^2 I / (2 * sig_eff^2)
        # Metric damping floor: 1 / sig_eff^2 prevents faint/noisy atoms from drifting!
        H_pos = (0.5 * w2_I_tot + 2.0) / s2_eff
        dp_raw = -g_pos_sky / H_pos[:, None]
        p_norm = np.hypot(dp_raw[:, 0], dp_raw[:, 1])
        p_cap = 0.5 * sig_eff
        dp_step = dp_raw * np.minimum(1.0, p_cap / np.maximum(p_norm, 1e-30))[:, None]

        dshift_step = np.zeros((len(exposures), 2), dtype=np.float64)
        old_shifts = [
            tuple(getattr(e.wcs, "extra_shift_sky", (0.0, 0.0))) for e in exposures
        ]
        if do_shift:
            ds_raw = -g_shift_exp / H_shift_exp[:, None]
            # §2.10 Fisher-weighted zero-mean frame gauge across exposures: orthogonal projection
            # in the astrometric Fisher metric so deep sharp exposures anchor the sky frame and
            # shallower/coarser instruments cannot drag the shared frame!
            w_gauge = H_shift_exp / max(float(np.sum(H_shift_exp)), 1e-30)
            ds_raw = ds_raw - np.sum(w_gauge[:, None] * ds_raw, axis=0, keepdims=True)
            ds_norm = np.hypot(ds_raw[:, 0], ds_raw[:, 1])
            ds_cap = 0.35 * ref_scale
            dshift_step = (
                ds_raw * np.minimum(1.0, ds_cap / np.maximum(ds_norm, 1e-30))[:, None]
            )
            dshift_step = dshift_step - np.sum(
                w_gauge[:, None] * dshift_step, axis=0, keepdims=True
            )

        dv_step = np.zeros((N, 2), dtype=np.float64)
        if do_vel:
            H_vel = H_pos * dt_var + 2.0 / (s2_eff / max(dt_var, 1e-6))
            dv_raw = -g_vel_sky / H_vel[:, None]
            v_disp = np.hypot(dv_raw[:, 0], dv_raw[:, 1]) * dt_span
            dv_step = (
                dv_raw * np.minimum(1.0, p_cap / np.maximum(v_disp, 1e-30))[:, None]
            )

        # Coupled (w, C) affine-invariant Riemannian SPD(2) natural-gradient slide:
        # In the whitened tangent frame S = C^{-1/2} dC C^{-1/2} = alpha*I + s1*E1 + s2*E2:
        # - Isotropic dilation alpha couples to w with exact correlation rho = -1/sqrt(2)
        #   (dw/w = +0.5 * eta * alpha, Schur curvature 0.25 * eta^2 * w^2 * I_n).
        # - Trace-free shear (s1, s2) is strictly orthogonal to both w and alpha
        #   (exact Fisher curvature 0.25 * eta^2 * w^2 * I_n each), letting elongated galaxies
        #   and lensed arcs converge into single elliptical atoms with guaranteed C_new > 0!
        ext_mask = ~cur.is_point
        tr_g_cov = g_cov_sky[:, 0, 0] + g_cov_sky[:, 1, 1]  # d(0.5*2nll)/d(s^2)
        H_s2 = (0.5 * w2_I_tot + 4.0) / (s2_eff * s2_eff)

        alpha_step = np.zeros(N, dtype=np.float64)
        s1_step = np.zeros(N, dtype=np.float64)
        s2_step = np.zeros(N, dtype=np.float64)
        eta_ext = np.zeros(N, dtype=np.float64)
        c_half_ext: np.ndarray | None = None
        if np.any(ext_mask):
            C_ext = cur.cov_sky[ext_mask]
            # Vectorized symmetric 2x2 eigendecomposition: C = U diag(lam) U^T
            ev_c, U_c = np.linalg.eigh(0.5 * (C_ext + np.swapaxes(C_ext, -1, -2)))
            ev_c = np.maximum(ev_c, (0.05 * ref_scale) ** 2)
            sq_ev = np.sqrt(ev_c)
            c_half_ext = np.einsum("nij,nj,nkj->nik", U_c, sq_ev, U_c)
            # Tangent-space gradient G_tan = C^{1/2} G C^{1/2}
            G_ext = 0.5 * (
                g_cov_sky[ext_mask] + np.swapaxes(g_cov_sky[ext_mask], -1, -2)
            )
            G_tan = np.einsum("nij,njk,nkl->nil", c_half_ext, G_ext, c_half_ext)

            # Effective PSF dilution factor eta = 0.5 * tr((C + s_psf^2 I)^{-1} C) in (0, 1]
            s2_psf = (0.50 * ref_scale) ** 2
            eta = 0.5 * (
                ev_c[:, 0] / (ev_c[:, 0] + s2_psf) + ev_c[:, 1] / (ev_c[:, 1] + s2_psf)
            )
            eta_ext[ext_mask] = eta

            # 1. Isotropic dilation alpha along exact (w, alpha) valley tangent
            g_alpha = (
                G_tan[:, 0, 0]
                + G_tan[:, 1, 1]
                + 0.5 * eta * np.sum(cur.weights[ext_mask] * g_w_nk[ext_mask], axis=1)
            )
            H_alpha = 0.25 * (eta * eta) * w2_I_tot[ext_mask] + 4.0
            alpha_step[ext_mask] = np.clip(-g_alpha / H_alpha, -0.45, 0.45)

            # 2. Orthogonal trace-free shear (s1, s2) for elliptical shapes
            if cfg.allow_anisotropic_cov:
                g_s1 = G_tan[:, 0, 0] - G_tan[:, 1, 1]
                g_s2 = 2.0 * G_tan[:, 0, 1]
                H_sh = 0.25 * (eta * eta) * w2_I_tot[ext_mask] + 8.0
                s1_raw = -g_s1 / H_sh
                s2_raw = -g_s2 / H_sh
                sh_norm = np.hypot(s1_raw, s2_raw)
                sh_cap = 0.45
                sh_scale = np.minimum(1.0, sh_cap / np.maximum(sh_norm, 1e-30))
                s1_step[ext_mask] = s1_raw * sh_scale
                s2_step[ext_mask] = s2_raw * sh_scale

        # Backtracking line search on weighted 2*NLL
        accepted = False
        alpha = step_scale
        for _ in range(6):
            cand = cur.copy()
            cand.pos_sky = cur.pos_sky + alpha * dp_step
            if do_shift:
                for e_idx, exp in enumerate(exposures):
                    exp.wcs.extra_shift_sky = (
                        old_shifts[e_idx][0] + float(alpha * dshift_step[e_idx, 0]),
                        old_shifts[e_idx][1] + float(alpha * dshift_step[e_idx, 1]),
                    )
            if do_vel:
                cand.vel_sky = cur.vel_sky + alpha * dv_step
            if np.any(ext_mask) and c_half_ext is not None:
                a_e = alpha * alpha_step[ext_mask]
                s1_e = alpha * s1_step[ext_mask]
                s2_e = alpha * s2_step[ext_mask]
                # Exact geodesic retraction C_new = C^{1/2} exp(S) C^{1/2} on SPD(2)
                S_mat = np.empty((a_e.shape[0], 2, 2), dtype=np.float64)
                S_mat[:, 0, 0] = a_e + s1_e
                S_mat[:, 1, 1] = a_e - s1_e
                S_mat[:, 0, 1] = s2_e
                S_mat[:, 1, 0] = s2_e
                es, Us = np.linalg.eigh(S_mat)
                expS = np.einsum(
                    "nij,nj,nkj->nik", Us, np.exp(np.clip(es, -2.0, 2.0)), Us
                )
                C_new = np.einsum("nij,njk,nkl->nil", c_half_ext, expS, c_half_ext)
                C_new = 0.5 * (C_new + np.swapaxes(C_new, -1, -2))
                # Bound maximum axis ratio (<= 8:1 -> eigenvalue ratio <= 64) to prevent rank-1 needles
                ev_n, U_n = np.linalg.eigh(C_new)
                ev_n = np.maximum(ev_n, (0.05 * ref_scale) ** 2)
                ev_n[:, 0] = np.maximum(ev_n[:, 0], ev_n[:, 1] / 64.0)
                C_new = np.einsum("nij,nj,nkj->nik", U_n, ev_n, U_n)
                cand.cov_sky[ext_mask] = 0.5 * (C_new + np.swapaxes(C_new, -1, -2))
                # Follow exact valley tangent w_new = w * exp(0.5 * eta * a_e) (strictly positive!)
                w_fac = np.exp(np.clip(0.5 * eta_ext[ext_mask] * a_e, -1.0, 1.0))
                cand.weights[ext_mask] = cur.weights[ext_mask] * w_fac[:, None]
                # Snap sub-resolution blobs cleanly back to exact points C=0
                lam_max_all = np.zeros(N, dtype=np.float64)
                lam_max_all[ext_mask] = ev_n[:, 1]
                snap_pt = ext_mask & (np.sqrt(lam_max_all) < 0.22 * ref_scale)
                if np.any(snap_pt):
                    cand.cov_sky[snap_pt] = 0.0
                    cand.is_point[snap_pt] = True

            cand_models = [
                _render_exposure(cand, exp, bg[i], cfg, t0_yr)
                for i, exp in enumerate(exposures)
            ]
            cand_2nll = _weighted_nll_2x(exposures, cand_models, w_eff_list)
            if cand_2nll < base_2nll - 1e-7:
                cur = cand
                cur_models = cand_models
                base_2nll = cand_2nll
                step_scale = min(1.5, alpha * 1.25)
                accepted = True
                break
            alpha *= 0.4
        if not accepted and do_shift:
            for e_idx, exp in enumerate(exposures):
                exp.wcs.extra_shift_sky = old_shifts[e_idx]

        # Check exact-point opening only if gradient pulls strongly toward wider C > 0
        if cfg.allow_size_open and np.any(cur.is_point):
            pt_idx = np.nonzero(cur.is_point)[0]
            # Score test for opening s^2 > 0 at exact point: (-tr_g_cov > 0)^2 / H_s2 > size_open_delta_ll
            score_open = (np.maximum(-tr_g_cov[pt_idx], 0.0) ** 2) / np.maximum(
                H_s2[pt_idx], 1e-30
            )
            open_sel = pt_idx[score_open > cfg.size_open_delta_ll]
            if open_sel.size > 0:
                cand = cur.copy()
                s_open = 0.45 * ref_scale
                cand.cov_sky[open_sel, 0, 0] = s_open * s_open
                cand.cov_sky[open_sel, 1, 1] = s_open * s_open
                cand.cov_sky[open_sel, 0, 1] = 0.0
                cand.cov_sky[open_sel, 1, 0] = 0.0
                cand.is_point[open_sel] = False
                cand_models = [
                    _render_exposure(cand, exp, bg[i], cfg, t0_yr)
                    for i, exp in enumerate(exposures)
                ]
                cand_2nll = _weighted_nll_2x(exposures, cand_models, w_eff_list)
                if base_2nll - cand_2nll > cfg.size_open_delta_ll * open_sel.size * 0.5:
                    cur = cand
                    cur_models = cand_models
                    base_2nll = cand_2nll
                    accepted = True

        if not accepted:
            break

    return cur, cur_models


def _step_kernel_h0(
    atoms: SkyAtoms,
    bg: np.ndarray,
    exposures: list[ExposureSpec],
    models: list[np.ndarray],
    w_eff_list: list[np.ndarray],
    cfg: Stage1Config,
    t0_yr: float = 0.0,
) -> list[np.ndarray]:
    """Arm 2b: projected gradient steps on compact oversampled kernel h_k[0] per kernel group.

    Enforces exact §2.10 flux-conservation and zero-first-moment gauges via `op.update_h0`,
    accepting steps only when weighted 2*NLL decreases.
    """
    if atoms.n_atoms == 0 or not cfg.learn_kernel:
        return models
    # Group exposures by their shared FreeFormFFTF6 instance
    op_groups: dict[int, tuple[FreeFormFFTF6, list[int]]] = {}
    for e_idx, exp in enumerate(exposures):
        assert exp.f6_op is not None
        oid = id(exp.f6_op)
        if oid not in op_groups:
            op_groups[oid] = (exp.f6_op, [])
        op_groups[oid][1].append(e_idx)

    cur_models = [m.copy() for m in models]
    for op, e_indices in op_groups.values():
        sub_exps = [exposures[i] for i in e_indices]
        sub_w = [w_eff_list[i] for i in e_indices]
        det_c = [_atoms_to_detector(atoms, e, t0_yr) for e in sub_exps]
        dev_pos = [
            torch.as_tensor(p, device=op.device, dtype=op.dtype) for p, _, _, _ in det_c
        ]
        dev_cov = [
            torch.as_tensor(c, device=op.device, dtype=op.dtype) for _, c, _, _ in det_c
        ]
        dev_s0 = [
            torch.as_tensor(
                atoms.weights[:, e.band_idx] * f, device=op.device, dtype=op.dtype
            )
            for e, (_, _, _, f) in zip(sub_exps, det_c)
        ]

        # Approximate curvature scalar sum_e sum_n (w_{e,n}*f)^2 * median(w_eff)
        curv = 0.0
        for e, w_e, (_, _, _, f) in zip(sub_exps, sub_w, det_c):
            w_med = float(np.median(w_e[e.mask])) if np.any(e.mask) else 1.0
            curv += float(np.sum((atoms.weights[:, e.band_idx] * f) ** 2)) * w_med
        curv = max(curv, 1e-12)

        for _ in range(cfg.kernel_steps_per_round):
            base_2nll = sum(
                float(np.sum(w_e * np.where(e.mask, e.y - cur_models[i], 0.0) ** 2))
                for i, e, w_e in zip(e_indices, sub_exps, sub_w)
            )
            g_h0 = torch.zeros_like(op.h_k[0])
            for i, e, w_e, pt, ct, s0t in zip(
                e_indices, sub_exps, sub_w, dev_pos, dev_cov, dev_s0
            ):
                y_s = np.where(e.mask, e.y, 0.0)
                wr = np.where(e.mask, w_e * (cur_models[i] - y_s), 0.0)
                g_h0.add_(
                    op.kernel_grad_h0(
                        pt,
                        ct,
                        s0t,
                        torch.as_tensor(wr, device=op.device, dtype=op.dtype),
                    )
                )

            old_h0 = op.h_k[0].clone()
            lr = cfg.kernel_lr / curv
            accepted = False
            for _ in range(6):
                op.update_h0(old_h0 - lr * g_h0, project_gauge=True)
                cand_mods = [
                    _render_exposure(atoms, exposures[i], bg[i], cfg, t0_yr)
                    for i in e_indices
                ]
                cand_2nll = sum(
                    float(np.sum(w_e * np.where(e.mask, e.y - cm, 0.0) ** 2))
                    for e, w_e, cm in zip(sub_exps, sub_w, cand_mods)
                )
                if cand_2nll < base_2nll - 1e-7:
                    for i, cm in zip(e_indices, cand_mods):
                        cur_models[i] = cm
                    accepted = True
                    break
                lr *= 0.35
            if not accepted:
                op.update_h0(old_h0, project_gauge=False)
                break
    return cur_models


def run_stage1_solver(
    exposures: list[ExposureSpec],
    cfg: Stage1Config | None = None,
    init_atoms: SkyAtoms | None = None,
    init_bg: np.ndarray | None = None,
) -> Stage1Result:
    """Execute the full Stage-One solver (onesky.md §2.6) to stopping certificate."""
    t_start = time.perf_counter()
    if cfg is None:
        cfg = Stage1Config()
    if not exposures:
        raise ValueError("exposures must be non-empty")

    _bind_shared_ops(exposures, cfg)
    n_bands = max(e.band_idx for e in exposures) + 1
    t0_yr = float(np.mean([e.epoch_yr for e in exposures]))

    atoms = SkyAtoms.empty(n_bands) if init_atoms is None else init_atoms.copy()
    bg = (
        np.array(
            [
                float(np.median(e.y[e.mask & np.isfinite(e.y)]))
                if np.any(e.mask & np.isfinite(e.y))
                else 0.0
                for e in exposures
            ],
            dtype=np.float64,
        )
        if init_bg is None
        else np.asarray(init_bg, dtype=np.float64).copy()
    )

    models = [
        _render_exposure(atoms, exp, bg[i], cfg, t0_yr)
        for i, exp in enumerate(exposures)
    ]
    w_eff_list = [
        _compute_effective_weights(exp, mu, enable_rare_tail=False)[2]
        for exp, mu in zip(exposures, models)
    ]

    atoms.weights, bg, models, _ = _fit_weights_convex(
        atoms, bg, exposures, w_eff_list, cfg, t0_yr
    )
    birth_cache = _build_birth_grid_cache(exposures)

    history: list[dict[str, Any]] = []
    converged = False
    stop_reason = "round_cap"
    idle_excess: float | None = (
        None  # excess of the previous round if nothing moved in it
    )
    max_excess = float("inf")
    min_surv = float("inf")
    any_rare_tail = any(e.rare_event_tail and e.pi_tail > 0.0 for e in exposures)

    k0_shared_cache: dict[tuple[int, float], torch.Tensor] = {}

    for r in range(1, cfg.max_rounds + 1):
        t_r = time.perf_counter()
        use_rare = r >= 2
        w_eff_list = [
            _compute_effective_weights(exp, mu, enable_rare_tail=use_rare)[2]
            for exp, mu in zip(exposures, models)
        ]
        if use_rare and r == 2 and any_rare_tail and atoms.n_atoms > 0:
            atoms.weights, bg, models, _ = _fit_weights_convex(
                atoms,
                bg,
                exposures,
                w_eff_list,
                cfg,
                t0_yr,
                max_iters=min(cfg.weight_iters, 50),
                k0_cache=k0_shared_cache,
            )
            atoms, bg, models, _, min_surv = _step_removals(
                atoms,
                bg,
                exposures,
                models,
                w_eff_list,
                cfg,
                t0_yr,
                k0_cache=k0_shared_cache,
            )

        prev_n_atoms = atoms.n_atoms
        prev_two_nll = _weighted_nll_2x(exposures, models, w_eff_list)

        # Step 1: Births
        birth_stats: dict[str, Any] = {}
        atoms, n_born, max_excess, births_by_ord = _step_births(
            atoms,
            exposures,
            models,
            w_eff_list,
            cfg,
            t0_yr,
            birth_cache=birth_cache,
            round_idx=r,
            stats=birth_stats,
        )
        n_new_atoms = atoms.n_atoms - prev_n_atoms

        # Steps 2-4 (§2.6): Warm fit -> Slide -> Warm fit -> Polish Slide -> Full convex fit -> Removal.
        # Two short slide stages before removal & next births eliminate bright-star integer-grid
        # dipole residuals (preventing spurious companion births) while running Removal ONCE per round!
        n_removed = 0
        if cfg.enable_slide and atoms.n_atoms > 0 and (n_born > 0 or r == 1):
            atoms.weights, bg, models, fit_info = _fit_weights_convex(
                atoms,
                bg,
                exposures,
                w_eff_list,
                cfg,
                t0_yr,
                max_iters=min(cfg.weight_iters, 50),
                k0_cache=k0_shared_cache,
            )
            atoms, models = _step_slide(
                atoms,
                bg,
                exposures,
                models,
                w_eff_list,
                cfg,
                t0_yr,
                k0_cache=k0_shared_cache,
            )
            if n_born > 0:
                atoms.weights, bg, models, fit_info = _fit_weights_convex(
                    atoms,
                    bg,
                    exposures,
                    w_eff_list,
                    cfg,
                    t0_yr,
                    max_iters=min(cfg.weight_iters, 50),
                    k0_cache=k0_shared_cache,
                )
                atoms, models = _step_slide(
                    atoms,
                    bg,
                    exposures,
                    models,
                    w_eff_list,
                    cfg,
                    t0_yr,
                    k0_cache=k0_shared_cache,
                )
            atoms.weights, bg, models, fit_info = _fit_weights_convex(
                atoms,
                bg,
                exposures,
                w_eff_list,
                cfg,
                t0_yr,
                k0_cache=k0_shared_cache,
            )
            atoms, bg, models, n_removed, min_surv = _step_removals(
                atoms,
                bg,
                exposures,
                models,
                w_eff_list,
                cfg,
                t0_yr,
                k0_cache=k0_shared_cache,
            )
        else:
            atoms.weights, bg, models, fit_info = _fit_weights_convex(
                atoms,
                bg,
                exposures,
                w_eff_list,
                cfg,
                t0_yr,
                k0_cache=k0_shared_cache,
            )
            atoms, bg, models, n_removed, min_surv = _step_removals(
                atoms,
                bg,
                exposures,
                models,
                w_eff_list,
                cfg,
                t0_yr,
                k0_cache=k0_shared_cache,
            )

        # Optional Step 5 (Arm 2b): Free kernel update
        if cfg.learn_kernel and atoms.n_atoms > 0 and r >= 2:
            models = _step_kernel_h0(
                atoms, bg, exposures, models, w_eff_list, cfg, t0_yr
            )
            # Kernel h_k[0] changed -> invalidate cached trial kernels!
            k0_shared_cache.clear()
            atoms.weights, bg, models, fit_info = _fit_weights_convex(
                atoms,
                bg,
                exposures,
                w_eff_list,
                cfg,
                t0_yr,
                k0_cache=k0_shared_cache,
            )

        # What became of this round's births: section 2.6 says a birth is never undone by the
        # same data. The count of births undone measures how far the search is from that.
        n_new_kept = int(np.sum(_birth_rounds(atoms) == r))
        n_new_undone = n_new_atoms - n_new_kept
        n_old_removed = prev_n_atoms - (atoms.n_atoms - n_new_kept)
        weights_ok = bool(fit_info.get("converged", False))
        n_active_w = int(np.sum(atoms.weights > 1e-15))
        two_nll = _weighted_nll_2x(exposures, models, w_eff_list)
        if cfg.k_sigma_fn is not None and atoms.n_atoms > 0:
            ref_scale = float(getattr(exposures[0].wcs, "pix_scale_arcsec", 0.031))
            sig_p = (
                np.sqrt(
                    0.5
                    * np.maximum(atoms.cov_sky[:, 0, 0] + atoms.cov_sky[:, 1, 1], 0.0)
                )
                / ref_scale
            )
            sig_p = np.where(atoms.is_point, 0.0, sig_p)
            pen_sum = 0.0
            for k in range(atoms.weights.shape[1]):
                act_k = atoms.weights[:, k] > 1e-15
                if np.any(act_k):
                    kv = np.asarray(
                        cfg.k_sigma_fn(
                            atoms.pos_sky[act_k, 0],
                            atoms.pos_sky[act_k, 1],
                            k,
                            sig_p[act_k],
                        ),
                        dtype=np.float64,
                    )
                    pen_sum += float(np.sum(kv * kv))
            criterion = two_nll + pen_sum
        else:
            criterion = two_nll + n_active_w * (cfg.k_sigma**2)
        h_rec = {
            "round": r,
            "n_atoms": atoms.n_atoms,
            "n_point_atoms": int(np.sum(atoms.is_point)) if atoms.n_atoms else 0,
            "n_active_weights": n_active_w,
            "n_born": n_born,
            "n_removed": n_removed,
            "max_trial_excess": max_excess,
            "min_surviving_sqrt_Lambda": min_surv,
            "two_nll": two_nll,
            "criterion": criterion,
            "births_by_order": births_by_ord,
            "kkt_max": fit_info["kkt_max"],
            "weights_converged": weights_ok,
            "n_candidates": int(birth_stats.get("n_candidates", 0)),
            "n_new_atoms": n_new_atoms,
            "n_new_atoms_undone": n_new_undone,
            "n_old_atoms_removed": n_old_removed,
            "births_cap_reached": bool(birth_stats.get("births_cap_reached", False)),
            "round_s": time.perf_counter() - t_r,
        }
        history.append(h_rec)
        if cfg.verbose:
            print(
                f"[stage1 r={r:2d}] atoms={atoms.n_atoms} (pts={h_rec['n_point_atoms']}) "
                f"+{n_born}/-{n_removed} excess={max_excess:+.2f} minL={min_surv:.2f} "
                f"2nll={two_nll:.1f} kkt={fit_info['kkt_max']:.1e} dt={h_rec['round_s']:.1f}s"
                f" | peaks={h_rec['n_candidates']} new={n_new_atoms} undone={n_new_undone}"
                f" old_removed={n_old_removed}"
                f"{' CAP' if h_rec['births_cap_reached'] else ''}"
                f"{'' if weights_ok else ' weights-not-converged'}",
                flush=True,
            )

        no_progress_cycle = (
            n_born > 0
            and n_removed >= n_born
            and atoms.n_atoms == prev_n_atoms
            and two_nll >= prev_two_nll - 1e-4
        )
        # The stop of section 2.6 is a criterion: no trial atom above its threshold, no weight
        # below it, at weights that are the optimum of the likelihood. Anything else that ends
        # the rounds is named and is not convergence.
        if r >= 2 or not any_rare_tail:
            no_move = n_born == 0 and n_removed == 0
            if no_move and weights_ok and max_excess < cfg.stop_tol:
                converged = True
                stop_reason = "criterion"
                break
            if no_move and weights_ok and not cfg.learn_kernel:
                # Nothing can be born or removed, yet a trial atom stays above its threshold
                # where an atom of that order already sits. The excess was read before this
                # round's refit under the variance of the new model, so one such round is not
                # an end: two in a row with no fall of the excess are, and the gap is reported.
                if idle_excess is not None and max_excess >= idle_excess - cfg.stop_tol:
                    stop_reason = "no_move_left"
                    break
                idle_excess = max_excess
            else:
                idle_excess = None
            if no_progress_cycle:
                # every birth of the round was undone and the criterion did not fall: the same
                # round would repeat
                stop_reason = "births_undone"
                break

    # Collect learned kernels if Arm 2b was enabled
    learned_h0: dict[str, np.ndarray] = {}
    if cfg.learn_kernel:
        for exp in exposures:
            if exp.f6_op is not None:
                kname = exp.kernel_group or exp.basis.name
                if kname not in learned_h0:
                    learned_h0[kname] = exp.f6_op.h_k[0].detach().cpu().numpy().copy()

    wall_s = time.perf_counter() - t_start
    cert = {
        "converged": converged,
        "stop_reason": stop_reason,
        "weights_converged": bool(history[-1]["weights_converged"])
        if history
        else False,
        "kkt_max": float(history[-1]["kkt_max"]) if history else 0.0,
        "births_cap": cfg.max_births_per_round,
        "rounds_history": [
            {k: v for k, v in h.items() if k != "births_by_order"} for h in history
        ],
        "rounds": len(history),
        "n_atoms": atoms.n_atoms,
        "n_point_atoms": int(np.sum(atoms.is_point)) if atoms.n_atoms else 0,
        "n_extended_atoms": int(np.sum(~atoms.is_point)) if atoms.n_atoms else 0,
        "max_trial_excess": max_excess,
        "min_surviving_sqrt_Lambda": min_surv,
        "final_criterion": history[-1]["criterion"] if history else 0.0,
        "k_sigma": cfg.k_sigma,
        "birth_mode": cfg.birth_mode,
        "learn_kernel": cfg.learn_kernel,
        "wall_s": wall_s,
    }
    return Stage1Result(
        atoms=atoms,
        bg=bg,
        models=models,
        w_eff=w_eff_list,
        rounds=len(history),
        converged=converged,
        stopping_certificate=cert,
        history=history,
        wall_s=wall_s,
        learned_h0=learned_h0,
    )


def solve_tiled_halo_sky(
    exposures: list[ExposureSpec],
    tile_sky_boxes: list[tuple[float, float, float, float]],
    halo_arcsec: float,
    cfg: Stage1Config,
) -> Stage1Result:
    """Survey-scale multi-tile Stage-One solver with halo overlap and unique half-open seam ownership.

    Each tile `m` solves over exposures masked to `(tile_box + halo_arcsec)` so bright halo stars
    are cleanly modelled without creating fake wing atoms inside the seam, then keeps ONLY atoms
    whose final slid position falls in the tile's half-open ownership box `[xmin, xmax) x [ymin, ymax)`.
    Finally merges all owned atoms across tiles and runs one global unpenalized convex weight +
    removal + slide polish across the full field.
    """
    t0 = time.perf_counter()
    _bind_shared_ops(exposures, cfg)
    n_bands = max(e.band_idx for e in exposures) + 1
    owned_list: list[SkyAtoms] = []

    for xmin, xmax, ymin, ymax in tile_sky_boxes:
        hx0, hx1 = xmin - halo_arcsec, xmax + halo_arcsec
        hy0, hy1 = ymin - halo_arcsec, ymax + halo_arcsec
        tile_exps: list[ExposureSpec] = []
        for e in exposures:
            H, W = e.y.shape
            yy, xx = np.mgrid[0:H, 0:W]
            sky = e.wcs.pixel_to_sky(
                np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float64)
            )
            in_halo = (
                (sky[:, 0] >= hx0)
                & (sky[:, 0] <= hx1)
                & (sky[:, 1] >= hy0)
                & (sky[:, 1] <= hy1)
            ).reshape(H, W)
            m_tile = e.mask & in_halo
            if not np.any(m_tile):
                continue
            tile_exps.append(
                ExposureSpec(
                    name=e.name,
                    y=e.y,
                    mask=m_tile,
                    var0=e.var0,
                    basis=e.basis,
                    wcs=e.wcs,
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
                    f6_op=e.f6_op,
                    kernel_group=e.kernel_group,
                    surface_brightness=e.surface_brightness,
                    psf_coeff_fn=e.psf_coeff_fn,
                )
            )
        if not tile_exps:
            continue
        res_t = run_stage1_solver(tile_exps, cfg)
        at = res_t.atoms
        if at.n_atoms > 0:
            own = (
                (at.pos_sky[:, 0] >= xmin)
                & (at.pos_sky[:, 0] < xmax)
                & (at.pos_sky[:, 1] >= ymin)
                & (at.pos_sky[:, 1] < ymax)
            )
            if np.any(own):
                owned_list.append(_subset_atoms(at, own))

    if owned_list:
        merged = SkyAtoms(
            pos_sky=np.vstack([a.pos_sky for a in owned_list]),
            vel_sky=np.vstack([a.vel_sky for a in owned_list]),
            cov_sky=np.concatenate([a.cov_sky for a in owned_list], axis=0),
            is_point=np.concatenate([a.is_point for a in owned_list]),
            weights=np.vstack([a.weights for a in owned_list]),
            birth_order=np.concatenate([a.birth_order for a in owned_list]),
            birth_round=np.concatenate([_birth_rounds(a) for a in owned_list]),
            active_mask=np.vstack(
                [
                    (a.weights > 1e-15) if a.active_mask is None else a.active_mask
                    for a in owned_list
                ]
            ),
        )
    else:
        merged = SkyAtoms.empty(n_bands)

    # Final global polish pass (weights + removal + slide) over full footprint with merged owned atoms
    polish_cfg = Stage1Config(
        k_sigma=cfg.k_sigma,
        birth_mode=cfg.birth_mode,
        max_rounds=2,
        max_births_per_round=cfg.max_births_per_round,
        trial_orders_pix=cfg.trial_orders_pix,
        trial_width_ratio=cfg.trial_width_ratio,
        enable_slide=cfg.enable_slide,
        enable_motion=cfg.enable_motion,
        enable_exposure_shift=cfg.enable_exposure_shift,
        allow_size_open=cfg.allow_size_open,
        allow_anisotropic_cov=cfg.allow_anisotropic_cov,
        size_open_delta_ll=cfg.size_open_delta_ll,
        slide_steps=cfg.slide_steps,
        weight_iters=cfg.weight_iters,
        weight_tol=cfg.weight_tol,
        stop_tol=cfg.stop_tol,
        learn_kernel=cfg.learn_kernel,
        oversample=cfg.oversample,
        sigma_g=cfg.sigma_g,
        tile_size=cfg.tile_size,
        fista_device_budget_mb=cfg.fista_device_budget_mb,
        device=cfg.device,
        dtype=cfg.dtype,
        verbose=cfg.verbose,
    )
    res_final = run_stage1_solver(exposures, polish_cfg, init_atoms=merged)
    res_final.wall_s = time.perf_counter() - t0
    return res_final
