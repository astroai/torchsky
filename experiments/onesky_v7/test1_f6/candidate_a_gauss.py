"""Candidate A for (F6): Signed Gaussian stencil basis with explicit forward & transpose.

Implements onesky.md §2.4 Candidate A:
    K_q(d) = sum_{m=1}^{M_G} a_{q,m} N(d; mu_m, Sigma_m),
    sum_m a_{0,m} = 1,  sum_m a_{q,m} = 0 (q >= 1).
Convolution with a Gaussian atom N(p_n, C_n) is closed form:
    (K_q * N_{C_n})(d) = sum_m a_{q,m} N(d; mu_m, Sigma_m + C_n).

Pixel integration options (all tested head-to-head in Test 1):
- "gl2":      2x2 Gauss-Legendre sub-pixel quadrature per component.
- "gl3":      3x3 Gauss-Legendre sub-pixel quadrature per component.
- "gl3_norm": 3x3 Gauss-Legendre normalized to exact unit discrete sum per component
              (guarantees exact sub-pixel flux conservation to rounding).
- "erf":      exact separable erf for axis-aligned components (falls back to gl3_norm
              for non-zero off-diagonal covariance).

Explicit `forward(S)` and explicit `transpose(R)` use the exact same discrete stamp weights,
giving adjoint identity |<Mx, y> - <x, M^T y>| / (||Mx|| ||y||) <= 1e-6 (fp32) / 1e-14 (fp64).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from psf_models import OpticalPSFBasis

# Gauss-Legendre nodes and weights on [-0.5, +0.5]
_GL2_X = (-1.0 / (2.0 * math.sqrt(3.0)), +1.0 / (2.0 * math.sqrt(3.0)))
_GL2_W = (0.5, 0.5)
_GL3_X = (-0.5 * math.sqrt(3.0 / 5.0), 0.0, +0.5 * math.sqrt(3.0 / 5.0))
_GL3_W = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)


@dataclass
class SignedGaussianKernelFit:
    """Fitted signed Gaussian basis representation of an optical PSF basis K_0..K_Q."""

    weights_qm: (
        np.ndarray
    )  # (Q+1, M_G) signed coefficients; sum_m w[0,m]=1, w[q>=1,m]=0
    means_m2: np.ndarray  # (M_G, 2) component offsets [native pixels]
    covs_m22: np.ndarray  # (M_G, 2, 2) component covariances [native pixels^2]
    fit_max_abs_over_peak: float
    fit_rel_rms: float


def build_gaussian_dictionary(
    n_radial: int = 16,
    sigma_min: float = 0.25,
    sigma_max: float = 14.0,
    include_spikes: bool = True,
    n_spike_shells: int = 5,
    n_rings: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a structured multi-scale signed Gaussian dictionary for JWST-like PSFs.

    Combines:
    - `n_radial` centered log-spaced isotropic Gaussians (core + Airy rings + extended halo).
    - Optional 6-fold + 2-fold spike-aligned elongated Gaussians along JWST strut/hex angles
      (0, 30, 60, 90, 120, 150 deg) at `n_spike_shells` radii.
    - Optional azimuthal ring knots (6-fold symmetric offsets around the first Airy rings).
    Returns (means_m2, covs_m22).
    """
    means: list[list[float]] = []
    covs: list[list[list[float]]] = []

    sigmas = np.geomspace(sigma_min, sigma_max, n_radial)
    for s in sigmas:
        means.append([0.0, 0.0])
        covs.append([[s * s, 0.0], [0.0, s * s]])

    if include_spikes:
        # 6-fold hex diffraction spikes (every 60 deg) + 2-fold strut spike (90 deg)
        angles_deg = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0]
        radii = np.geomspace(1.4, 14.0, n_spike_shells)
        for r in radii:
            s_par = 0.42 * r
            s_perp = max(0.35, 0.14 * r)
            for ang in angles_deg:
                th = math.radians(ang)
                c, s = math.cos(th), math.sin(th)
                R = np.array([[c, -s], [s, c]])
                C = R @ np.diag([s_par * s_par, s_perp * s_perp]) @ R.T
                for sign in (+1.0, -1.0):
                    means.append([sign * r * c, sign * r * s])
                    covs.append(C.tolist())

    if n_rings > 0:
        ring_radii = np.geomspace(0.8, 3.5, n_rings)
        for r in ring_radii:
            sr = 0.35 * r
            for k in range(6):
                th = math.radians(60.0 * k)
                means.append([r * math.cos(th), r * math.sin(th)])
                covs.append([[sr * sr, 0.0], [0.0, sr * sr]])

    return np.asarray(means, dtype=np.float64), np.asarray(covs, dtype=np.float64)


def fit_signed_gaussian_basis(
    basis: OpticalPSFBasis,
    means_m2: np.ndarray,
    covs_m22: np.ndarray,
    ridge: float = 1e-10,
) -> SignedGaussianKernelFit:
    """Fit signed weights a_{q,m} to optical PSF modes K_q with exact sum constraints.

    Solves constrained linear least squares (KKT system) on the oversampled optical grid
    subject to sum_m a_{0,m} = 1 and sum_m a_{q,m} = 0 (q >= 1).
    """
    if basis.pixel_integrated:
        raise ValueError(
            "Candidate A fits the optical-only PSF (pixel integration is applied by the stencil)."
        )
    osamp = basis.oversample
    Q1, M, _ = basis.modes.shape
    c = M // 2
    ax = (np.arange(M, dtype=np.float64) - c) / osamp
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    M_G = means_m2.shape[0]
    area = 1.0 / (
        osamp * osamp
    )  # continuous density * area = discrete oversampled weight

    # Build design matrix B of shape (M*M, M_G)
    B = np.empty((M * M, M_G), dtype=np.float64)
    for m in range(M_G):
        dx = xx - means_m2[m, 0]
        dy = yy - means_m2[m, 1]
        C = covs_m22[m]
        det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
        inv_c00 = C[1, 1] / det
        inv_c11 = C[0, 0] / det
        inv_c01 = -C[0, 1] / det
        quad = inv_c00 * dx * dx + 2.0 * inv_c01 * dx * dy + inv_c11 * dy * dy
        norm = area / (2.0 * math.pi * math.sqrt(det))
        B[:, m] = (norm * np.exp(-0.5 * quad)).ravel()

    # Exact linear equality constraint: 1^T a_q = delta_{q,0}
    G = B.T @ B + ridge * np.eye(M_G)
    ones = np.ones((M_G, 1), dtype=np.float64)
    KKT = np.block([[G, ones], [ones.T, np.zeros((1, 1))]])

    weights = np.empty((Q1, M_G), dtype=np.float64)
    for q in range(Q1):
        y = basis.modes[q].ravel()
        rhs = np.concatenate([B.T @ y, [1.0 if q == 0 else 0.0]])
        sol = np.linalg.solve(KKT, rhs)
        weights[q] = sol[:M_G]

    # Measure fit accuracy on K_0 (optical domain)
    k0_hat = (B @ weights[0]).reshape(M, M)
    err = k0_hat - basis.modes[0]
    max_over_peak = float(np.max(np.abs(err)) / np.max(np.abs(basis.modes[0])))
    rel_rms = float(np.linalg.norm(err) / np.linalg.norm(basis.modes[0]))
    return SignedGaussianKernelFit(
        weights_qm=weights,
        means_m2=means_m2,
        covs_m22=covs_m22,
        fit_max_abs_over_peak=max_over_peak,
        fit_rel_rms=rel_rms,
    )


class SignedGaussianF6:
    """Explicit forward & exact transpose operator for Candidate A on CPU or CUDA."""

    def __init__(
        self,
        fit: SignedGaussianKernelFit,
        H: int,
        W: int,
        pixel_rule: str = "gl3_norm",
        sigma_trunc: float = 5.0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        if pixel_rule not in ("gl2", "gl3", "gl3_norm", "erf"):
            raise ValueError(f"Unknown pixel_rule: {pixel_rule}")
        self.H = int(H)
        self.W = int(W)
        self.pixel_rule = pixel_rule
        self.sigma_trunc = float(sigma_trunc)
        self.device = torch.device(device)
        self.dtype = dtype

        self.Q1, self.M_G = fit.weights_qm.shape
        self.weights_qm = torch.as_tensor(
            fit.weights_qm, device=self.device, dtype=dtype
        )
        self.means_m2 = torch.as_tensor(fit.means_m2, device=self.device, dtype=dtype)
        self.covs_m22 = torch.as_tensor(fit.covs_m22, device=self.device, dtype=dtype)

        if pixel_rule == "gl2":
            qx, qw = _GL2_X, _GL2_W
        else:
            qx, qw = _GL3_X, _GL3_W
        qy_g, qx_g = np.meshgrid(qx, qx, indexing="ij")
        wy_g, wx_g = np.meshgrid(qw, qw, indexing="ij")
        self.quad_dx = torch.as_tensor(qx_g.ravel(), device=self.device, dtype=dtype)
        self.quad_dy = torch.as_tensor(qy_g.ravel(), device=self.device, dtype=dtype)
        self.quad_w = torch.as_tensor(
            (wx_g * wy_g).ravel(), device=self.device, dtype=dtype
        )

    def _component_stamp(
        self,
        pos_xy: torch.Tensor,  # (B, 2)
        cov_2x2: torch.Tensor,  # (B, 2, 2)
        m: int,
        half_w: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute discrete pixel stamp (B, P) and flat pixel indices (B, P) for PSF mode m."""
        B = pos_xy.shape[0]
        cx = pos_xy[:, 0] + self.means_m2[m, 0]  # (B,)
        cy = pos_xy[:, 1] + self.means_m2[m, 1]
        C = cov_2x2 + self.covs_m22[m][None, :, :]  # (B, 2, 2)

        ix0 = torch.round(cx).long()  # (B,)
        iy0 = torch.round(cy).long()
        offs = torch.arange(-half_w, half_w + 1, device=self.device, dtype=torch.long)
        xs = ix0[:, None] + offs[None, :]  # (B, D)
        ys = iy0[:, None] + offs[None, :]  # (B, D)
        D = 2 * half_w + 1

        use_erf = self.pixel_rule == "erf" and bool(
            torch.all(
                torch.abs(C[:, 0, 1]) <= 1e-12 * torch.sqrt(C[:, 0, 0] * C[:, 1, 1])
            )
        )
        if use_erf:
            sx = torch.sqrt(2.0 * C[:, 0, 0])[:, None]
            sy = torch.sqrt(2.0 * C[:, 1, 1])[:, None]
            dx_c = xs.to(self.dtype) - cx[:, None]
            dy_c = ys.to(self.dtype) - cy[:, None]
            gx = 0.5 * (torch.erf((dx_c + 0.5) / sx) - torch.erf((dx_c - 0.5) / sx))
            gy = 0.5 * (torch.erf((dy_c + 0.5) / sy) - torch.erf((dy_c - 0.5) / sy))
            stamp = (gy[:, :, None] * gx[:, None, :]).reshape(B, D * D)
        else:
            det = (C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1] * C[:, 1, 0]).clamp(min=1e-30)
            inv00 = (C[:, 1, 1] / det)[:, None, None, None]
            inv11 = (C[:, 0, 0] / det)[:, None, None, None]
            inv01 = (-C[:, 0, 1] / det)[:, None, None, None]
            norm = (1.0 / (2.0 * math.pi * torch.sqrt(det)))[:, None, None]

            # Pixel offsets (B, D, Qp)
            dx = (xs.to(self.dtype) - cx[:, None])[:, :, None] + self.quad_dx[
                None, None, :
            ]
            dy = (ys.to(self.dtype) - cy[:, None])[:, :, None] + self.quad_dy[
                None, None, :
            ]
            # Broadcast over (B, Dy, Dx, Qp)
            dx4 = dx[:, None, :, :]
            dy4 = dy[:, :, None, :]
            quad = inv00 * (dx4 * dx4) + 2.0 * inv01 * (dx4 * dy4) + inv11 * (dy4 * dy4)
            val = torch.exp(-0.5 * quad) @ self.quad_w  # (B, Dy, Dx)
            stamp = (val * norm).reshape(B, D * D)
            if self.pixel_rule in ("gl3_norm", "erf"):
                # Exact discrete sum conservation (linear in atom amplitudes S)
                ssum = stamp.sum(dim=1, keepdim=True).clamp(min=1e-30)
                stamp = stamp / ssum

        okx = (xs >= 0) & (xs < self.W)  # (B, D)
        oky = (ys >= 0) & (ys < self.H)  # (B, D)
        valid = (oky[:, :, None] & okx[:, None, :]).reshape(B, D * D)
        flat = (
            ys[:, :, None].clamp(0, self.H - 1) * self.W
            + xs[:, None, :].clamp(0, self.W - 1)
        ).reshape(B, D * D)
        return stamp, flat, valid

    def _half_width_for_mode(self, cov_2x2: torch.Tensor, m: int) -> int:
        C = cov_2x2 + self.covs_m22[m][None, :, :]
        tr = C[:, 0, 0] + C[:, 1, 1]
        diff = C[:, 0, 0] - C[:, 1, 1]
        lmax = 0.5 * (tr + torch.sqrt(diff * diff + 4.0 * C[:, 0, 1] * C[:, 0, 1]))
        max_sig = float(torch.sqrt(lmax.max().clamp(min=0.0)).item())
        return max(
            2, min(max(self.H, self.W), int(math.ceil(self.sigma_trunc * max_sig)) + 1)
        )

    def forward(
        self,
        pos_xy: torch.Tensor,
        cov_2x2: torch.Tensor,
        S_nq: torch.Tensor,
        chunk_atoms: int = 2048,
    ) -> torch.Tensor:
        """Explicit linear forward operator M(S) -> (H, W) detector image."""
        N = pos_xy.shape[0]
        # Transform mode amplitudes S (N, Q+1) -> Gaussian component amplitudes A (N, M_G)
        A_nm = S_nq @ self.weights_qm  # (N, M_G)
        out = torch.zeros(self.H * self.W, device=self.device, dtype=self.dtype)
        for m in range(self.M_G):
            amp_m = A_nm[:, m]
            if not torch.any(amp_m != 0):
                continue
            hw = self._half_width_for_mode(cov_2x2, m)
            # Adjust chunk size so memory per chunk stays bounded (~64 MB)
            P = (2 * hw + 1) ** 2
            step = max(1, min(chunk_atoms, 2_000_000 // max(P, 1)))
            for i0 in range(0, N, step):
                i1 = min(N, i0 + step)
                stamp, flat, valid = self._component_stamp(
                    pos_xy[i0:i1], cov_2x2[i0:i1], m, hw
                )
                contrib = torch.where(
                    valid, stamp * amp_m[i0:i1, None], torch.zeros_like(stamp)
                )
                out.scatter_add_(0, flat.reshape(-1), contrib.reshape(-1))
        return out.view(self.H, self.W)

    def transpose(
        self,
        pos_xy: torch.Tensor,
        cov_2x2: torch.Tensor,
        img_hw: torch.Tensor,
        chunk_atoms: int = 2048,
    ) -> torch.Tensor:
        """Explicit algebraic transpose M^T(img) -> (N, Q+1) atom mode gradients."""
        N = pos_xy.shape[0]
        flat_img = img_hw.reshape(-1)
        grad_A = torch.zeros((N, self.M_G), device=self.device, dtype=self.dtype)
        for m in range(self.M_G):
            hw = self._half_width_for_mode(cov_2x2, m)
            P = (2 * hw + 1) ** 2
            step = max(1, min(chunk_atoms, 2_000_000 // max(P, 1)))
            for i0 in range(0, N, step):
                i1 = min(N, i0 + step)
                stamp, flat, valid = self._component_stamp(
                    pos_xy[i0:i1], cov_2x2[i0:i1], m, hw
                )
                vals = flat_img[flat]
                vals = torch.where(valid, vals, torch.zeros_like(vals))
                grad_A[i0:i1, m] = (vals * stamp).sum(dim=1)
        return grad_A @ self.weights_qm.T
