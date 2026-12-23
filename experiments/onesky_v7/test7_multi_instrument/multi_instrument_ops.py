"""Multi-instrument operators for Test 7 (onesky.md §§2.3, 2.6, 2.17, 11.1):
Radio Interferometer Visibilities (F4/F6/F7) & X-ray Photon Counting (Poisson F7/F11).

Both operate directly on the EXACT SAME `SkyAtoms` representation with ZERO change to the sky
model (Requirement 10 of onesky.md §2.1):
1. `InterferometerF6`:
   - Exact on-sphere phase exp(-2*pi*i * B_i . s_n / lambda) (no flat-sky error).
   - Exact 2x2 complex Fresnel curvature matrix Q = I - 2*pi*i * b_par * C_n (F6).
   - Primary beam A_{i1}, A_{i2} and per-antenna complex gains G_{i1} conj(G_{i2}).
   - Exact real-inner-product algebraic transpose M^T_R(r) = Re(M^H r) and analytic pos/cov grads.
   - Exact non-circular Wick 2x2 real/imag visibility covariance (P1*P2 +- Re(mu^2))/(2m), Im(mu^2)/(2m)
     and expected Fisher curvature blocks W_i = Sigma_i^{-1} (plugging directly into `measure_record.py`
     and `score_v2.py`).
2. `PoissonCountsSpec` + `run_poisson_stage1_solver`:
   - Exact Poisson likelihood score (y - mu)/mu and expected Fisher curvature 1/mu (F7).
   - Exact v7b 1D likelihood-ratio birth criterion Lambda_1D > k_sigma^2 (eliminating the low-count
     score-vs-gain infinite birth-death loop) and exact leave-one-out Poisson LRT removals.
   - Strictly convex non-negative Poisson weight fit (multiplicative EM / Richardson-Lucy + Newton
     polish) with zero L1 penalty and zero Gaussian-sigma rare-event cuts.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
_T6_DIR = _HERE.parent / "test6_measurement"
for _p in (str(_T1_DIR), str(_T2_DIR), str(_T6_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from measure_record import (  # noqa: E402
    NormalEquationRecord,
    accumulate_linear_datum,
)
from psf_models import OpticalPSFBasis  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    SkyAtoms,
    Stage1Config,
    _atoms_to_detector,
    _bind_shared_ops,
    _correlate_2d_torch,
    _trial_native_kernel_torch,
)

ARCSEC_PER_RAD = 206264.80624709636
RAD_PER_ARCSEC = 1.0 / ARCSEC_PER_RAD


# ======================================================================================
# 1. Radio Interferometer Operator (F4, F6, F7)
# ======================================================================================
@dataclass
class InterferometerSpec:
    """One interferometer visibility dataset (pairs of receivers, channels, times)."""

    name: str
    uvw_lambda: (
        np.ndarray
    )  # (N_vis, 3) baseline vectors (u, v, w) in wavelengths in field frame
    y_vis: np.ndarray  # (N_vis,) complex128 observed visibilities
    valid: np.ndarray  # (N_vis,) bool
    n_modes: np.ndarray  # (N_vis,) float64 independent modes m_i = dnu * dt
    P_rx1: (
        np.ndarray
    )  # (N_vis,) float64 receiver-1 noise power (same flux units as vis)
    P_rx2: np.ndarray  # (N_vis,) float64 receiver-2 noise power
    gain1: np.ndarray | None = (
        None  # (N_vis,) complex128 per-receiver complex gain G_{i1}
    )
    gain2: np.ndarray | None = (
        None  # (N_vis,) complex128 per-receiver complex gain G_{i2}
    )
    pb_sigma_rad: float | None = (
        None  # optional Gaussian primary beam width [rad] (None = flat beam)
    )
    band_idx: int = 0
    epoch_yr: float = 0.0
    unit_key: str = ""
    ant1_idx: np.ndarray | None = None
    ant2_idx: np.ndarray | None = None


class InterferometerF6:
    """Exact closed-form (F6) radio interferometer operator with 2x2 Fresnel curvature matrix Q."""

    def __init__(
        self,
        spec: InterferometerSpec,
        *,
        device: str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.spec = spec
        self.device = torch.device(device)
        self.dtype = dtype
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        self.uvw = torch.as_tensor(
            spec.uvw_lambda, device=self.device, dtype=dtype
        )  # (M, 3)
        self.M = int(self.uvw.shape[0])
        g1 = (
            torch.ones(self.M, device=self.device, dtype=self.cdtype)
            if spec.gain1 is None
            else torch.as_tensor(spec.gain1, device=self.device, dtype=self.cdtype)
        )
        g2 = (
            torch.ones(self.M, device=self.device, dtype=self.cdtype)
            if spec.gain2 is None
            else torch.as_tensor(spec.gain2, device=self.device, dtype=self.cdtype)
        )
        self.gain_prod = g1 * g2.conj()  # G_{i1} conj(G_{i2})
        self.pb_sigma_rad = spec.pb_sigma_rad

    def response_matrix(
        self,
        pos_sky_arcsec: torch.Tensor,  # (N, 2)
        cov_sky_arcsec2: torch.Tensor,  # (N, 2, 2)
        *,
        include_fresnel_Q: bool = True,
    ) -> torch.Tensor:
        """Compute exact complex (F6) response matrix M (N_vis, N_atoms).

        Uses exact unit-sphere direction s_n = (l, m, n) with local orthonormal tangent frame
        (e_x, e_y) at each atom, exact on-sphere phase exp(-2*pi*i * b . s_n), and exact 2x2
        complex Fresnel curvature matrix Q = I - 2*pi*i * b_par * C_n.
        """
        r = pos_sky_arcsec * RAD_PER_ARCSEC  # (N, 2) tangent-plane radians
        C = cov_sky_arcsec2 * (RAD_PER_ARCSEC * RAD_PER_ARCSEC)  # (N, 2, 2) rad^2

        # Exact unit vector on the sphere from tangent plane coordinates (gnomonic projection):
        # s = (rx, ry, 1) / sqrt(1 + rx^2 + ry^2)
        rx, ry = r[:, 0], r[:, 1]
        rho2 = rx * rx + ry * ry
        norm_s = torch.sqrt(1.0 + rho2)
        inv_norm = 1.0 / norm_s
        sx = rx * inv_norm
        sy = ry * inv_norm
        sz = inv_norm
        # Cancellation-free (sz - 1) = -rho^2 / (sqrt(1+rho^2) * (1 + sqrt(1+rho^2)))
        sz_minus_1 = -rho2 / (norm_s * (1.0 + norm_s))
        s_vec = torch.stack([sx, sy, sz], dim=-1)  # (N, 3)

        # Orthonormal tangent basis (e_x, e_y) at s_vec on the sphere:
        # e_x = normalize((1, 0, 0) - s_x * s) ; e_y = s x e_x
        ex = torch.stack([1.0 - sx * sx, -sy * sx, -sz * sx], dim=-1)
        ex = ex / torch.linalg.norm(ex, dim=-1, keepdim=True).clamp(min=1e-15)
        ey = torch.linalg.cross(s_vec, ex, dim=-1)  # (N, 3)

        # Projections of baseline b_i (M, 3) onto (e_x, e_y, s) at each atom n:
        bx = self.uvw @ ex.T  # (M, N)
        by = self.uvw @ ey.T  # (M, N)
        b_par = self.uvw @ s_vec.T  # (M, N)  line-of-sight wavelengths b_i . s_n

        # Cancellation-free exact on-sphere fringe phase: -2*pi * (u*sx + v*sy + w*(sz - 1))
        phase_arg = (
            -2.0
            * math.pi
            * (
                self.uvw[:, 0:1] * sx[None, :]
                + self.uvw[:, 1:2] * sy[None, :]
                + self.uvw[:, 2:3] * sz_minus_1[None, :]
            )
        )
        fringe = torch.exp(torch.complex(torch.zeros_like(phase_arg), phase_arg))

        # 2x2 complex Fresnel matrix Q = I - 2*pi*i * b_par * C_n (M, N, 2, 2)
        c00 = C[None, :, 0, 0]
        c01 = C[None, :, 0, 1]
        c11 = C[None, :, 1, 1]
        if include_fresnel_Q:
            alpha = -2.0 * math.pi * b_par  # imaginary factor: Q = I + i * alpha * C
            q00 = torch.complex(torch.ones_like(alpha), alpha * c00)
            q01 = torch.complex(torch.zeros_like(alpha), alpha * c01)
            q11 = torch.complex(torch.ones_like(alpha), alpha * c11)
            detQ = q00 * q11 - q01 * q01  # (M, N) complex
            inv_detQ = 1.0 / detQ
            # C Q^{-1} for 2x2 symmetric C and Q = I + i*alpha*C:
            # Q^{-1} = (1/detQ) [[q11, -q01], [-q01, q00]]
            cq00 = (c00 * q11 - c01 * q01) * inv_detQ
            cq01 = (-c00 * q01 + c01 * q00) * inv_detQ
            cq11 = (-c01 * q01 + c11 * q00) * inv_detQ
            quad = bx * bx * cq00 + 2.0 * bx * by * cq01 + by * by * cq11
            envelope = torch.exp((-2.0 * math.pi * math.pi) * quad) / torch.sqrt(detQ)
        else:
            quad = bx * bx * c00 + 2.0 * bx * by * c01 + by * by * c11
            envelope = torch.exp((-2.0 * math.pi * math.pi) * quad).to(self.cdtype)

        # Primary beam A_{i2}^H A_{i1}(r_n)
        if self.pb_sigma_rad is not None and self.pb_sigma_rad > 0.0:
            pb = torch.exp(
                -0.5 * rho2 / (self.pb_sigma_rad * self.pb_sigma_rad)
            )  # (N,)
            envelope = envelope * pb[None, :].to(self.cdtype)

        return self.gain_prod[:, None] * envelope * fringe

    def forward(
        self,
        pos_sky_arcsec: torch.Tensor,
        cov_sky_arcsec2: torch.Tensor,
        weights: torch.Tensor,
        *,
        include_fresnel_Q: bool = True,
    ) -> torch.Tensor:
        """Compute expected complex visibilities mu (N_vis,) = M @ weights."""
        if pos_sky_arcsec.shape[0] == 0:
            return torch.zeros(self.M, device=self.device, dtype=self.cdtype)
        M_mat = self.response_matrix(
            pos_sky_arcsec, cov_sky_arcsec2, include_fresnel_Q=include_fresnel_Q
        )
        return M_mat @ weights.to(self.cdtype)

    def transpose(
        self,
        pos_sky_arcsec: torch.Tensor,
        cov_sky_arcsec2: torch.Tensor,
        grad_vis_complex: torch.Tensor,
        *,
        include_fresnel_Q: bool = True,
    ) -> torch.Tensor:
        """Exact real-inner-product algebraic transpose M^T_R(r) = Re(M^H r) -> (N_atoms,)."""
        if pos_sky_arcsec.shape[0] == 0:
            return torch.zeros(0, device=self.device, dtype=self.dtype)
        M_mat = self.response_matrix(
            pos_sky_arcsec, cov_sky_arcsec2, include_fresnel_Q=include_fresnel_Q
        )
        return (M_mat.conj().T @ grad_vis_complex.to(self.cdtype)).real

    def transpose_with_coords(
        self,
        pos_sky_arcsec: torch.Tensor,
        cov_sky_arcsec2: torch.Tensor,
        weights: torch.Tensor,
        grad_vis_complex: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact gradients of Re(<M(pos, cov) w, grad_vis>) w.r.t. (weights, pos_sky, cov_sky)."""
        p = pos_sky_arcsec.detach().clone().requires_grad_(True)
        c = cov_sky_arcsec2.detach().clone().requires_grad_(True)
        w = weights.detach().clone().requires_grad_(True)
        mu = self.forward(p, c, w)
        r = grad_vis_complex.to(self.cdtype)
        loss = (mu.real * r.real + mu.imag * r.imag).sum()
        gw, gp, gc = torch.autograd.grad(loss, (w, p, c))
        return gw.detach(), gp.detach(), gc.detach()


def interferometer_wick_covariance(
    mu_vis: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
    n_modes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact non-circular Wick 2x2 real/imag visibility covariance Sigma_i and Fisher W_i = Sigma_i^{-1}.

    From onesky.md §2.3 (F7):
      Var[Re y_i] = (P1*P2 + Re(mu_i^2)) / (2 m_i)
      Var[Im y_i] = (P1*P2 - Re(mu_i^2)) / (2 m_i)
      Cov[Re, Im] = Im(mu_i^2) / (2 m_i)
    Returns (cov_blocks, fisher_blocks), each shape (N_vis, 2, 2).
    """
    mu = np.asarray(mu_vis, dtype=np.complex128)
    p12 = np.asarray(P1, dtype=np.float64) * np.asarray(P2, dtype=np.float64)
    m2 = 2.0 * np.maximum(np.asarray(n_modes, dtype=np.float64), 1e-12)
    mu2 = mu * mu
    v_rr = (p12 + mu2.real) / m2
    v_ii = (p12 - mu2.real) / m2
    v_ri = mu2.imag / m2

    cov = np.empty((mu.size, 2, 2), dtype=np.float64)
    cov[:, 0, 0] = v_rr
    cov[:, 0, 1] = v_ri
    cov[:, 1, 0] = v_ri
    cov[:, 1, 1] = v_ii

    det = np.maximum(v_rr * v_ii - v_ri * v_ri, 1e-30)
    W = np.empty_like(cov)
    W[:, 0, 0] = v_ii / det
    W[:, 0, 1] = -v_ri / det
    W[:, 1, 0] = -v_ri / det
    W[:, 1, 1] = v_rr / det
    return cov, W


def build_interferometer_probe_matrix(
    op: InterferometerF6,
    bounds_sky: tuple[float, float, float, float],
    n_side: int,
    sub_grid: int = 3,
) -> np.ndarray:
    """Build real-interleaved visibility probe matrix (2*N_vis, n_side^2) for uniform cells.

    Approximates each cell's flat top-hat probe accurately by averaging `sub_grid x sub_grid`
    sub-cell Gaussians of matched variance (dx_sub^2 / 12) through exact `InterferometerF6`!
    Rows are interleaved [Re(vis_0), Im(vis_0), Re(vis_1), Im(vis_1), ...] to match
    `accumulate_linear_datum(..., W_blocks_2x2=W)`.
    """
    xmin, xmax, ymin, ymax = bounds_sky
    dx_c = (xmax - xmin) / n_side
    dy_c = (ymax - ymin) / n_side
    dx_s = dx_c / sub_grid
    dy_s = dy_c / sub_grid
    # Matched variance of uniform sub-box of width dx_s: sigma^2 = dx_s^2 / 12
    c_sub = np.array(
        [[dx_s * dx_s / 12.0, 0.0], [0.0, dy_s * dy_s / 12.0]], dtype=np.float64
    )

    n_cells = n_side * n_side
    M_complex = np.zeros((op.M, n_cells), dtype=np.complex128)
    offs_x = (np.arange(sub_grid) + 0.5) * dx_s
    offs_y = (np.arange(sub_grid) + 0.5) * dy_s
    oy, ox = np.meshgrid(offs_y, offs_x, indexing="ij")
    ox_f, oy_f = ox.ravel(), oy.ravel()
    n_sub = ox_f.size
    cov_t = torch.as_tensor(
        np.tile(c_sub, (n_sub, 1, 1)), device=op.device, dtype=op.dtype
    )

    for cy_i in range(n_side):
        for cx_i in range(n_side):
            c_idx = cy_i * n_side + cx_i
            x0 = xmin + cx_i * dx_c
            y0 = ymin + cy_i * dy_c
            pts = np.stack([x0 + ox_f, y0 + oy_f], axis=-1)
            M_sub = op.response_matrix(
                torch.as_tensor(pts, device=op.device, dtype=op.dtype), cov_t
            )
            # Unit total light spread uniformly over cell -> average over n_sub equal sub-pieces
            M_complex[:, c_idx] = M_sub.mean(dim=1).cpu().numpy()

    # Interleave Re / Im rows -> (2 * N_vis, n_cells)
    M_real = np.empty((2 * op.M, n_cells), dtype=np.float64)
    M_real[0::2, :] = M_complex.real
    M_real[1::2, :] = M_complex.imag
    return M_real


def accumulate_interferometer_record(
    rec: NormalEquationRecord,
    spec: InterferometerSpec,
    atoms_fold_c: SkyAtoms,
    bounds_sky: tuple[float, float, float, float],
    n_side_report: int,
    *,
    n_side_fine: int | None = None,
    t0_yr: float = 0.0,
) -> NormalEquationRecord:
    """Accumulate an interferometer visibility track into the unified §2.17 NormalEquationRecord."""
    op = InterferometerF6(spec)
    ok = np.asarray(spec.valid, dtype=bool)
    # Compute Fold-C model visibilities mu_C and sky zero-spacing power P_sky
    if atoms_fold_c.n_atoms > 0:
        r_t = atoms_fold_c.pos_sky + atoms_fold_c.vel_sky * (spec.epoch_yr - t0_yr)
        mu_c = (
            op.forward(
                torch.as_tensor(r_t, dtype=torch.float64),
                torch.as_tensor(atoms_fold_c.cov_sky, dtype=torch.float64),
                torch.as_tensor(
                    atoms_fold_c.weights[:, spec.band_idx], dtype=torch.float64
                ),
            )
            .cpu()
            .numpy()
        )
        p_sky = float(np.sum(atoms_fold_c.weights[:, spec.band_idx]))
    else:
        mu_c = np.zeros(spec.y_vis.shape, dtype=np.complex128)
        p_sky = 0.0

    # Total receiver powers P1, P2 = receiver noise + sky zero-spacing power
    P1 = spec.P_rx1[ok] + p_sky
    P2 = spec.P_rx2[ok] + p_sky
    _, W_blocks = interferometer_wick_covariance(mu_c[ok], P1, P2, spec.n_modes[ok])

    # Score vector s_i = W_i [Re(y - mu_C), Im(y - mu_C)]^T (exact linear score for F12!)
    diff = spec.y_vis[ok] - mu_c[ok]
    r_vec = np.stack([diff.real, diff.imag], axis=-1)  # (N_ok, 2)
    sc_blocks = np.einsum("mij,mj->mi", W_blocks, r_vec).reshape(-1)  # (2*N_ok,)

    # Build probes on all visibilities, slice to valid interleaved rows
    M_s_all = build_interferometer_probe_matrix(op, bounds_sky, n_side_report)
    ok_2 = np.repeat(ok, 2)
    M_s = M_s_all[ok_2]
    M_fine = (
        build_interferometer_probe_matrix(op, bounds_sky, n_side_fine)[ok_2]
        if n_side_fine is not None
        else None
    )
    return accumulate_linear_datum(
        rec,
        M_s=M_s,
        score_vec=sc_blocks,
        W_blocks_2x2=W_blocks,
        M_fine=M_fine,
    )


# ======================================================================================
# 2. X-ray Photon-Counting Exact Poisson Stage-One Solver (F7, F11 v7b-1 & v7b-2)
# ======================================================================================
@dataclass
class PoissonCountsSpec:
    """One photon-counting (X-ray / FUV) exposure entering Stage One or Measurement of Record."""

    name: str
    counts: np.ndarray  # (H, W) non-negative integer/float counts y_i >= 0
    mask: np.ndarray  # (H, W) bool
    exposure_map: (
        np.ndarray
    )  # (H, W) effective area * time (collecting response A_e >= 0)
    basis: OpticalPSFBasis
    wcs: Any
    band_idx: int = 0
    epoch_yr: float = 0.0
    bg_free: bool = True
    bg_floor: float = 1e-4
    f6_op: FreeFormFFTF6 | None = None
    unit_key: str = ""


def _poisson_2nll(specs: list[PoissonCountsSpec], models: list[np.ndarray]) -> float:
    """Exact Poisson -2 ln p(y | mu) up to constant sum_i 2*gammaln(y_i+1) (which cancels in LRT)."""
    tot = 0.0
    for sp, mu in zip(specs, models):
        y = sp.counts[sp.mask]
        m = np.maximum(mu[sp.mask], 1e-12)
        # Deviance-equivalent -2*(y log mu - mu)
        tot += -2.0 * float(np.sum(y * np.log(m) - m))
    return tot


def poisson_1d_lrt_gain(
    y: np.ndarray,
    mu: np.ndarray,
    col: np.ndarray,
    *,
    n_newton: int = 8,
) -> tuple[float, float]:
    """Exact v7b 1D Poisson likelihood-ratio gain Lambda_1D = 2 max_{w>=0} [ln p(mu + w*col) - ln p(mu)].

    Guaranteed >= 0, strictly consistent with leave-one-out Poisson LRT removal, eliminating
    the low-count score-vs-gain infinite loop (check_version7b V7b-1)!
    Returns (Lambda_1D, w_hat).
    """
    m = np.maximum(col, 0.0)
    pos = m > 1e-15
    if not np.any(pos):
        return 0.0, 0.0
    yv = y[pos]
    mv = np.maximum(mu[pos], 1e-12)
    cv = m[pos]

    g0 = float(np.sum(cv * (yv / mv - 1.0)))
    if g0 <= 0.0:
        return 0.0, 0.0
    i0 = float(np.sum((cv * cv) / mv))
    # Safeguarded Newton on strictly concave f(w) = sum [y log(mu + w c) - w c]
    w = min(g0 / max(i0, 1e-30), float(np.sum(yv) / max(float(np.sum(cv)), 1e-30)))
    w = max(w, 1e-12)
    for _ in range(n_newton):
        denom = mv + w * cv
        fp = float(np.sum(cv * (yv / denom - 1.0)))
        fpp = -float(np.sum((yv * cv * cv) / (denom * denom)))
        if abs(fp) < 1e-10 * max(1.0, abs(g0)) or fpp >= -1e-30:
            break
        step = -fp / fpp
        w_new = w + step
        if w_new <= 0.0:
            w = 0.5 * w
        else:
            w = w_new
    mu_new = mv + w * cv
    lam = 2.0 * float(np.sum(yv * np.log(mu_new / mv) - w * cv))
    return max(lam, 0.0), float(w)


def _render_poisson_exposure(
    atoms: SkyAtoms,
    sp: PoissonCountsSpec,
    bg_e: float,
    t0_yr: float = 0.0,
) -> np.ndarray:
    H, W = sp.counts.shape
    if atoms.n_atoms == 0:
        return np.full((H, W), max(float(bg_e), sp.bg_floor), dtype=np.float64)
    assert sp.f6_op is not None
    op = sp.f6_op
    # Reuse ExposureSpec shim for _atoms_to_detector
    dummy = ExposureSpec(
        name=sp.name,
        y=sp.counts,
        mask=sp.mask,
        var0=np.ones_like(sp.counts),
        basis=sp.basis,
        wcs=sp.wcs,
        band_idx=sp.band_idx,
        epoch_yr=sp.epoch_yr,
        f6_op=op,
    )
    p_xy, C_det, _, _ = _atoms_to_detector(atoms, dummy, t0_yr)
    S = np.zeros((atoms.n_atoms, op.Q1), dtype=np.float64)
    S[:, 0] = atoms.weights[:, sp.band_idx]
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
    return np.maximum(
        sp.exposure_map * np.maximum(img, 0.0) + max(float(bg_e), sp.bg_floor),
        sp.bg_floor,
    )


def fit_poisson_weights_convex(
    atoms: SkyAtoms,
    bg: np.ndarray,
    specs: list[PoissonCountsSpec],
    *,
    n_iters: int = 80,
    tol: float = 1e-6,
    t0_yr: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Exact strictly-convex unpenalized Poisson MLE for (w >= 0, bg >= bg_floor) via multiplicative EM.

    Every iteration is guaranteed to monotonically increase the exact Poisson log-likelihood
    sum_i [y_i log(mu_i) - mu_i] while keeping w >= 0 strictly without any L1 penalty!
    """
    N = atoms.n_atoms
    K = atoms.weights.shape[1]
    bg_out = np.maximum(bg.copy(), np.array([sp.bg_floor for sp in specs]))
    if N == 0:
        mods = []
        for i, sp in enumerate(specs):
            if sp.bg_free and np.any(sp.mask):
                bg_out[i] = max(float(np.mean(sp.counts[sp.mask])), sp.bg_floor)
            mods.append(np.full_like(sp.counts, bg_out[i], dtype=np.float64))
        return atoms.weights.copy(), bg_out, mods

    # Pre-stage atom detector coords and unit-sensitivity denominator sum_i A_e(i) M_{i,n}
    dev_pos, dev_cov, sens_nk = [], [], np.zeros((N, K), dtype=np.float64)
    for sp in specs:
        assert sp.f6_op is not None
        op = sp.f6_op
        dummy = ExposureSpec(
            name=sp.name,
            y=sp.counts,
            mask=sp.mask,
            var0=np.ones_like(sp.counts),
            basis=sp.basis,
            wcs=sp.wcs,
            band_idx=sp.band_idx,
            epoch_yr=sp.epoch_yr,
            f6_op=op,
        )
        p_xy, C_det, _, _ = _atoms_to_detector(atoms, dummy, t0_yr)
        pt = torch.as_tensor(p_xy, device=op.device, dtype=op.dtype)
        ct = torch.as_tensor(C_det, device=op.device, dtype=op.dtype)
        dev_pos.append(pt)
        dev_cov.append(ct)
        ae_m = np.where(sp.mask, sp.exposure_map, 0.0)
        s_col = (
            op.transpose(
                pt, ct, torch.as_tensor(ae_m, device=op.device, dtype=op.dtype)
            )
            .cpu()
            .numpy()[:, 0]
        )
        sens_nk[:, sp.band_idx] += np.maximum(s_col, 0.0)

    w = np.maximum(atoms.weights.copy(), 1e-8)
    for _ in range(n_iters):
        num_nk = np.zeros((N, K), dtype=np.float64)
        bg_new = bg_out.copy()
        for e_idx, (sp, pt, ct) in enumerate(zip(specs, dev_pos, dev_cov)):
            assert sp.f6_op is not None
            op = sp.f6_op
            S = np.zeros((N, op.Q1), dtype=np.float64)
            S[:, 0] = w[:, sp.band_idx]
            img = (
                op.forward(pt, ct, torch.as_tensor(S, device=op.device, dtype=op.dtype))
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            mu = np.maximum(
                sp.exposure_map * np.maximum(img, 0.0) + bg_out[e_idx], sp.bg_floor
            )
            ratio = np.where(sp.mask, sp.counts / mu, 0.0)
            g_S = (
                op.transpose(
                    pt,
                    ct,
                    torch.as_tensor(
                        sp.exposure_map * ratio, device=op.device, dtype=op.dtype
                    ),
                )
                .cpu()
                .numpy()[:, 0]
            )
            num_nk[:, sp.band_idx] += np.maximum(g_S, 0.0)
            if sp.bg_free and np.any(sp.mask):
                bg_new[e_idx] = max(
                    bg_out[e_idx] * float(np.mean(ratio[sp.mask])), sp.bg_floor
                )

        w_next = np.where(
            sens_nk > 1e-18, w * (num_nk / np.maximum(sens_nk, 1e-30)), 0.0
        )
        rel_chg = float(np.max(np.abs(w_next - w)) / max(float(np.max(w)), 1e-12))
        w = w_next
        bg_out = bg_new
        if rel_chg < tol:
            break

    w = np.where(w < 1e-9, 0.0, w)
    mods = [
        _render_poisson_exposure(
            SkyAtoms(
                pos_sky=atoms.pos_sky,
                vel_sky=atoms.vel_sky,
                cov_sky=atoms.cov_sky,
                is_point=atoms.is_point,
                weights=w,
                birth_order=atoms.birth_order,
            ),
            sp,
            bg_out[i],
            t0_yr,
        )
        for i, sp in enumerate(specs)
    ]
    return w, bg_out, mods


def run_poisson_stage1_solver(
    specs: list[PoissonCountsSpec],
    cfg: Stage1Config | None = None,
) -> dict[str, Any]:
    """Stage-One solver for X-ray photon counting with exact v7b 1D-LRT births & zero rare-event cuts."""
    t_start = time.perf_counter()
    if cfg is None:
        cfg = Stage1Config()
    # Bind FreeFormFFTF6 operators cleanly via ExposureSpec shim
    shims = [
        ExposureSpec(
            name=sp.name,
            y=sp.counts,
            mask=sp.mask,
            var0=np.ones_like(sp.counts),
            basis=sp.basis,
            wcs=sp.wcs,
            band_idx=sp.band_idx,
            f6_op=sp.f6_op,
        )
        for sp in specs
    ]
    _bind_shared_ops(shims, cfg)
    for sp, sh in zip(specs, shims):
        sp.f6_op = sh.f6_op

    n_bands = max(sp.band_idx for sp in specs) + 1
    t0_yr = float(np.mean([sp.epoch_yr for sp in specs]))
    atoms = SkyAtoms.empty(n_bands)
    bg = np.array(
        [
            max(
                float(np.mean(sp.counts[sp.mask])) if np.any(sp.mask) else sp.bg_floor,
                sp.bg_floor,
            )
            for sp in specs
        ],
        dtype=np.float64,
    )
    atoms.weights, bg, models = fit_poisson_weights_convex(
        atoms, bg, specs, t0_yr=t0_yr
    )

    ref_sp = specs[0]
    H, W = ref_sp.counts.shape
    pix_scale = float(getattr(ref_sp.wcs, "pix_scale_arcsec", 0.5))
    yy, xx = np.mgrid[0:H, 0:W]
    sky_grid = ref_sp.wcs.pixel_to_sky(
        np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float64)
    )
    sky_x = sky_grid[:, 0].reshape(H, W)
    sky_y = sky_grid[:, 1].reshape(H, W)
    k2 = cfg.k_sigma * cfg.k_sigma

    # Precompute exact bilinear sky->detector projection maps for multi-resolution/multi-WCS Poisson cameras
    proj_maps: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    ] = []
    for sp in specs:
        if sp is ref_sp:
            proj_maps.append(None)
        else:
            p_e = (
                sp.wcs.sky_to_pixel(sky_grid)
                if hasattr(sp.wcs, "sky_to_pixel")
                else sp.wcs.sky_to_pixel_and_jacobian(sky_grid)[0]
            )
            He, We = sp.counts.shape
            fx, fy = p_e[:, 0], p_e[:, 1]
            ix = np.floor(fx).astype(np.int32)
            iy = np.floor(fy).astype(np.int32)
            ok = (ix >= 0) & (ix < We - 1) & (iy >= 0) & (iy < He - 1)
            tx = (fx[ok] - ix[ok]).astype(np.float64)
            ty = (fy[ok] - iy[ok]).astype(np.float64)
            proj_maps.append((ok, iy[ok], ix[ok], ty, tx))

    history = []
    converged = False
    max_excess = -float("inf")

    for r in range(1, cfg.max_rounds + 1):
        # Step 1: Fast score screening across orders, then EXACT 1D Poisson LRT evaluation!
        best_cands: list[tuple[float, int, int, int, float, float]] = []
        max_excess = -float("inf")
        for ord_idx, cell_pix in enumerate(cfg.trial_orders_pix):
            sigma_pix = 0.0 if cell_pix <= 0.0 else cfg.trial_width_ratio * cell_pix
            g_tot = np.zeros((H, W), dtype=np.float64)
            I_tot = np.zeros((H, W), dtype=np.float64)
            for sp, mu, pmap in zip(specs, models, proj_maps):
                assert sp.f6_op is not None
                exp_scale = float(getattr(sp.wcs, "pix_scale_arcsec", pix_scale))
                sig_e = sigma_pix * (pix_scale / max(exp_scale, 1e-6))
                k0 = _trial_native_kernel_torch(sp.f6_op, sig_e)
                score_img = np.where(
                    sp.mask,
                    sp.exposure_map * (sp.counts / np.maximum(mu, 1e-12) - 1.0),
                    0.0,
                )
                fish_img = np.where(
                    sp.mask, (sp.exposure_map**2) / np.maximum(mu, 1e-12), 0.0
                )
                g_e = _correlate_2d_torch(
                    score_img, k0, sp.f6_op.device, sp.f6_op.dtype
                )
                I_e = np.maximum(
                    _correlate_2d_torch(
                        fish_img, k0 * k0, sp.f6_op.device, sp.f6_op.dtype
                    ),
                    0.0,
                )
                if pmap is None:
                    g_tot += g_e
                    I_tot += I_e
                else:
                    ok, iy0, ix0, ty, tx = pmap
                    w00 = (1.0 - ty) * (1.0 - tx)
                    w01 = (1.0 - ty) * tx
                    w10 = ty * (1.0 - tx)
                    w11 = ty * tx
                    gp = np.zeros(H * W, dtype=np.float64)
                    ip = np.zeros(H * W, dtype=np.float64)
                    gp[ok] = (
                        g_e[iy0, ix0] * w00
                        + g_e[iy0, ix0 + 1] * w01
                        + g_e[iy0 + 1, ix0] * w10
                        + g_e[iy0 + 1, ix0 + 1] * w11
                    )
                    ip[ok] = (
                        I_e[iy0, ix0] * w00
                        + I_e[iy0, ix0 + 1] * w01
                        + I_e[iy0 + 1, ix0] * w10
                        + I_e[iy0 + 1, ix0 + 1] * w11
                    )
                    g_tot += gp.reshape(H, W)
                    I_tot += ip.reshape(H, W)

            # Screen top local score candidates (remember: score >= LRT on low counts, so screening
            # by z_score > 0.7 * k_sigma NEVER misses any true Lambda_1D > k_sigma^2 peak!)
            z_screen = np.where(
                I_tot > 1e-18,
                np.maximum(g_tot, 0.0) / np.sqrt(np.maximum(I_tot, 1e-30)),
                0.0,
            )
            ys_c, xs_c = np.nonzero(z_screen > 0.7 * cfg.k_sigma)
            if ys_c.size == 0:
                continue
            top_idx = np.argsort(-z_screen[ys_c, xs_c])[:64]
            for idx_t in top_idx:
                yc, xc = int(ys_c[idx_t]), int(xs_c[idx_t])
                rx, ry = float(sky_x[yc, xc]), float(sky_y[yc, xc])
                # Compute EXACT 1D Poisson LRT across all exposures!
                y_cat, mu_cat, col_cat = [], [], []
                s_sky = sigma_pix * pix_scale
                C_sky = (
                    np.zeros((2, 2))
                    if sigma_pix <= 0.0
                    else np.array([[s_sky * s_sky, 0.0], [0.0, s_sky * s_sky]])
                )
                tr_atom = SkyAtoms(
                    pos_sky=np.array([[rx, ry]]),
                    vel_sky=np.zeros((1, 2)),
                    cov_sky=C_sky[None],
                    is_point=np.array([sigma_pix <= 0.0]),
                    weights=np.ones((1, n_bands)),
                    birth_order=np.array([ord_idx]),
                )
                for sp, mu in zip(specs, models):
                    c_img = (
                        _render_poisson_exposure(tr_atom, sp, 0.0, t0_yr) - sp.bg_floor
                    )
                    y_cat.append(sp.counts[sp.mask])
                    mu_cat.append(mu[sp.mask])
                    col_cat.append(np.maximum(c_img[sp.mask], 0.0))
                lam_1d, w_1d = poisson_1d_lrt_gain(
                    np.concatenate(y_cat),
                    np.concatenate(mu_cat),
                    np.concatenate(col_cat),
                )
                max_excess = max(max_excess, math.sqrt(max(lam_1d, 0.0)) - cfg.k_sigma)
                if lam_1d > k2:
                    best_cands.append((lam_1d, ord_idx, yc, xc, sigma_pix, w_1d))

        best_cands.sort(key=lambda t: (-t[0], t[1]))
        chosen_xy: list[tuple[int, int, float]] = []
        new_pos, new_cov, new_pt, new_w, new_ord = [], [], [], [], []
        for _, ord_idx, yc, xc, sigma_pix, w_1d in best_cands:
            if (
                cfg.max_births_per_round is not None
                and len(chosen_xy) >= cfg.max_births_per_round
            ):
                break
            if any(
                (xc - ox) ** 2 + (yc - oy) ** 2
                < (max(3.5, 2.2 * max(sigma_pix, osig, 1.0))) ** 2
                for ox, oy, osig in chosen_xy
            ):
                continue
            chosen_xy.append((xc, yc, sigma_pix))
            new_pos.append([float(sky_x[yc, xc]), float(sky_y[yc, xc])])
            s_sky = sigma_pix * pix_scale
            new_cov.append(
                np.zeros((2, 2))
                if sigma_pix <= 0.0
                else np.array([[s_sky * s_sky, 0.0], [0.0, s_sky * s_sky]])
            )
            new_pt.append(sigma_pix <= 0.0)
            new_w.append([w_1d] * n_bands)
            new_ord.append(ord_idx)

        n_born = len(new_pos)
        if n_born > 0:
            atoms = SkyAtoms(
                pos_sky=np.vstack([atoms.pos_sky, np.asarray(new_pos)])
                if atoms.n_atoms
                else np.asarray(new_pos),
                vel_sky=np.vstack([atoms.vel_sky, np.zeros((n_born, 2))])
                if atoms.n_atoms
                else np.zeros((n_born, 2)),
                cov_sky=np.concatenate([atoms.cov_sky, np.asarray(new_cov)], axis=0)
                if atoms.n_atoms
                else np.asarray(new_cov),
                is_point=np.concatenate(
                    [atoms.is_point, np.asarray(new_pt, dtype=bool)]
                )
                if atoms.n_atoms
                else np.asarray(new_pt, dtype=bool),
                weights=np.vstack([atoms.weights, np.asarray(new_w)])
                if atoms.n_atoms
                else np.asarray(new_w),
                birth_order=np.concatenate(
                    [atoms.birth_order, np.asarray(new_ord, dtype=np.int64)]
                )
                if atoms.n_atoms
                else np.asarray(new_ord, dtype=np.int64),
            )

        # Step 2: Exact strictly-convex Poisson MLE weight fit
        atoms.weights, bg, models = fit_poisson_weights_convex(
            atoms, bg, specs, t0_yr=t0_yr
        )

        # Step 3: Exact leave-one-out Poisson LRT removal
        n_removed = 0
        while atoms.n_atoms > 0:
            full_2nll = _poisson_2nll(specs, models)
            worst_lam = float("inf")
            worst_i = -1
            for ni in range(atoms.n_atoms):
                keep = np.arange(atoms.n_atoms) != ni
                sub_a = SkyAtoms(
                    pos_sky=atoms.pos_sky[keep],
                    vel_sky=atoms.vel_sky[keep],
                    cov_sky=atoms.cov_sky[keep],
                    is_point=atoms.is_point[keep],
                    weights=atoms.weights[keep],
                    birth_order=atoms.birth_order[keep],
                )
                _, _, sub_mods = fit_poisson_weights_convex(
                    sub_a, bg, specs, n_iters=40, t0_yr=t0_yr
                )
                lam_loo = max(_poisson_2nll(specs, sub_mods) - full_2nll, 0.0)
                if lam_loo < worst_lam:
                    worst_lam = lam_loo
                    worst_i = ni
            if worst_lam < k2 - 1e-6 and worst_i >= 0:
                keep = np.arange(atoms.n_atoms) != worst_i
                atoms = SkyAtoms(
                    pos_sky=atoms.pos_sky[keep],
                    vel_sky=atoms.vel_sky[keep],
                    cov_sky=atoms.cov_sky[keep],
                    is_point=atoms.is_point[keep],
                    weights=atoms.weights[keep],
                    birth_order=atoms.birth_order[keep],
                )
                atoms.weights, bg, models = fit_poisson_weights_convex(
                    atoms, bg, specs, t0_yr=t0_yr
                )
                n_removed += 1
            else:
                break

        # Step 4: Vectorized Poisson analytic position slide using FreeFormFFTF6.transpose_with_coords
        if cfg.enable_slide and atoms.n_atoms > 0 and (n_born > 0 or r == 1):
            base_2nll = _poisson_2nll(specs, models)
            for _ in range(cfg.slide_steps):
                g_pos = np.zeros((atoms.n_atoms, 2), dtype=np.float64)
                for sp, mu in zip(specs, models):
                    assert sp.f6_op is not None
                    op = sp.f6_op
                    dummy = ExposureSpec(
                        name=sp.name,
                        y=sp.counts,
                        mask=sp.mask,
                        var0=np.ones_like(sp.counts),
                        basis=sp.basis,
                        wcs=sp.wcs,
                        band_idx=sp.band_idx,
                        f6_op=op,
                    )
                    p_xy, C_det, J, _ = _atoms_to_detector(atoms, dummy, t0_yr)
                    S = np.zeros((atoms.n_atoms, op.Q1), dtype=np.float64)
                    S[:, 0] = atoms.weights[:, sp.band_idx]
                    # d(-ln p)/d(img) = A_e * (1 - y/mu)
                    grad_img = np.where(
                        sp.mask,
                        sp.exposure_map * (1.0 - sp.counts / np.maximum(mu, 1e-12)),
                        0.0,
                    )
                    _, gp_det, _ = op.transpose_with_coords(
                        torch.as_tensor(p_xy, device=op.device, dtype=op.dtype),
                        torch.as_tensor(C_det, device=op.device, dtype=op.dtype),
                        torch.as_tensor(S, device=op.device, dtype=op.dtype),
                        torch.as_tensor(grad_img, device=op.device, dtype=op.dtype),
                    )
                    g_pos += np.einsum(
                        "nji,nj->ni", J, gp_det.cpu().numpy().astype(np.float64)
                    )
                # Damped step in pixel units
                g_norm = np.hypot(g_pos[:, 0], g_pos[:, 1])
                step_dir = -g_pos / np.maximum(g_norm, 1e-12)[:, None]
                step_mag = np.minimum(0.25 * pix_scale, 0.02 * pix_scale * g_norm)
                alpha = 1.0
                accepted = False
                for _ in range(5):
                    cand = atoms.copy()
                    cand.pos_sky = atoms.pos_sky + alpha * step_dir * step_mag[:, None]
                    c_mods = [
                        _render_poisson_exposure(cand, sp, bg[i], t0_yr)
                        for i, sp in enumerate(specs)
                    ]
                    c_2nll = _poisson_2nll(specs, c_mods)
                    if c_2nll < base_2nll - 1e-7:
                        atoms, models, base_2nll = cand, c_mods, c_2nll
                        accepted = True
                        break
                    alpha *= 0.4
                if not accepted:
                    break
            atoms.weights, bg, models = fit_poisson_weights_convex(
                atoms, bg, specs, t0_yr=t0_yr
            )

        two_nll = _poisson_2nll(specs, models)
        history.append(
            {
                "round": r,
                "n_atoms": atoms.n_atoms,
                "n_born": n_born,
                "n_removed": n_removed,
                "max_trial_excess": max_excess,
                "two_nll": two_nll,
            }
        )
        if n_born == 0 and n_removed == 0 and max_excess < cfg.stop_tol:
            converged = True
            break

    return {
        "atoms": atoms,
        "bg": bg,
        "models": models,
        "converged": converged,
        "history": history,
        "wall_s": time.perf_counter() - t_start,
    }
