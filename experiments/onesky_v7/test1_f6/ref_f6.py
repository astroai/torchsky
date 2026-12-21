"""Double-precision exact pixel-integrated reference oracle for (F6) (onesky.md §2.4, §11.1).

Computes:
    M_{i, nq} = (K_q * N_{C_n})(p_i - p_n)
in float64 with zero-padded Fourier integration:
- When `basis.pixel_integrated == False` (optical-only PSF such as STPSF OVERDIST/OVERSAMP,
  Airy/hex-pupil, analytic Gaussian): multiplies K_q_hat(f) by exact pixel-box
  sinc(f_x) * sinc(f_y), exact Gaussian atom exp(-2 pi^2 f^T C_n f), and exact sub-pixel
  shift exp(-2 pi i f . delta_n), then decimates to native pixels.
- When `basis.pixel_integrated == True` (ePSF that already contains pixel response such as
  WFC3/IR STDPSF, SPHEREx 441-zone ePSF, psflib/v1): omits the extra sinc factor so the
  pixel box is NEVER applied twice.

Also provides a closed-form 2D erf integrator for axis-aligned Gaussian optical PSFs to
independently verify the Fourier oracle to < 1e-13.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erf

from psf_models import OpticalPSFBasis


def exact_erf_pixel_gaussian_2d(
    H: int,
    W: int,
    px: float,
    py: float,
    var_x: float,
    var_y: float,
) -> np.ndarray:
    """Closed-form exact pixel-box integral of an axis-aligned 2D Gaussian N((px,py), diag(var_x,var_y)).

    Each native pixel (iy, ix) integrates over [ix - 0.5, ix + 0.5] x [iy - 0.5, iy + 0.5].
    Exact to machine precision (~1e-15) for any var_x, var_y > 0.
    """
    sx = math.sqrt(2.0 * var_x)
    sy = math.sqrt(2.0 * var_y)
    xs = np.arange(W, dtype=np.float64)
    ys = np.arange(H, dtype=np.float64)
    gx = 0.5 * (erf((xs + 0.5 - px) / sx) - erf((xs - 0.5 - px) / sx))
    gy = 0.5 * (erf((ys + 0.5 - py) / sy) - erf((ys - 0.5 - py) / sy))
    return gy[:, None] * gx[None, :]


def _next_smooth_multiple(n: int, mult: int) -> int:
    """Smallest integer >= n divisible by `mult` whose quotient has only factors 2, 3, 5."""
    q = (n + mult - 1) // mult
    while True:
        k = q
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return q * mult
        q += 1


class ExactF6Reference:
    """Double-precision Fourier reference evaluator for (F6) single-atom stamps & full scenes."""

    def __init__(self, basis: OpticalPSFBasis, max_atom_sigma_pix: float = 16.0):
        self.basis = basis
        self.O = int(basis.oversample)
        self.Q1, self.M, _ = basis.modes.shape
        self.pixel_integrated = bool(basis.pixel_integrated)

        # Pad enough so circular wraparound of PSF + widest atom is < 1e-14
        pad_native = int(math.ceil(6.0 * max_atom_sigma_pix)) + 6
        min_L = self.M + 2 * pad_native * self.O
        self.L = _next_smooth_multiple(min_L, self.O)
        self.L_nat = self.L // self.O

        # Frequencies in cycles per NATIVE detector pixel: range [-O/2, O/2)
        fy = np.fft.fftfreq(self.L, d=1.0 / self.O)
        fx = np.fft.rfftfreq(self.L, d=1.0 / self.O)
        self.fy = fy
        self.fx = fx
        self.FY = fy[:, None]
        self.FX = fx[None, :]

        # Zero-centered rfft2 of each kernel mode
        c = self.M // 2
        self.K_hat = np.empty((self.Q1, self.L, fx.size), dtype=np.complex128)
        box_ft = 1.0 if self.pixel_integrated else (np.sinc(self.FY) * np.sinc(self.FX))
        for q in range(self.Q1):
            buf = np.zeros((self.L, self.L), dtype=np.float64)
            buf[: self.M, : self.M] = basis.modes[q]
            buf = np.roll(np.roll(buf, -c, axis=0), -c, axis=1)
            self.K_hat[q] = np.fft.rfft2(buf) * box_ft

    def atom_stamp_modes(
        self,
        dx: float,
        dy: float,
        cov_2x2: np.ndarray,
        half_width_pix: int,
    ) -> np.ndarray:
        """Exact pixel-integrated stamps for all Q+1 modes at sub-pixel offset (dx, dy).

        Evaluates (K_q * N_C)(iy - dy, ix - dx) for native integer offsets
        iy, ix in [-half_width_pix, +half_width_pix].
        Returns float64 array of shape (Q+1, 2*half_width_pix+1, 2*half_width_pix+1).
        """
        C = np.asarray(cov_2x2, dtype=np.float64)
        cxx, cxy, cyy = float(C[0, 0]), float(C[0, 1]), float(C[1, 1])
        # Gaussian atom Fourier transform: exp(-2 pi^2 f^T C f) (exact even when C == 0)
        quad = (
            cxx * (self.FX * self.FX)
            + 2.0 * cxy * (self.FX * self.FY)
            + cyy * (self.FY * self.FY)
        )
        atom_ft = np.exp((-2.0 * math.pi * math.pi) * quad)
        shift_ft = np.exp((-2.0j * math.pi) * (self.FX * dx + self.FY * dy))
        factor = atom_ft * shift_ft  # (L, L//2+1)

        # Wait: normalization check!
        # In optical-only mode, sum(K_0) = 1 on fine grid (spacing 1/O), so continuous density is O^2 * K_0.
        # Convolving with continuous unit pixel box integrates over area 1, so sampling the
        # discrete convolution at stride O needs factor O^2 so native sum == sum(K_0) == 1.
        # In pixel_integrated mode, each decimated O-stride phase ALREADY sums to 1 (so
        # sum(K_0_epsf) = O^2), hence scale = 1.0!
        scale = 1.0 if self.pixel_integrated else float(self.O * self.O)

        h = int(half_width_pix)
        if 2 * h + 1 > self.L_nat:
            raise ValueError(
                f"half_width_pix={h} exceeds reference native size L_nat={self.L_nat}"
            )
        idx = np.arange(-h, h + 1) % self.L_nat
        stamps = np.empty((self.Q1, 2 * h + 1, 2 * h + 1), dtype=np.float64)
        for q in range(self.Q1):
            fine = np.fft.irfft2(self.K_hat[q] * factor, s=(self.L, self.L))
            # Decimate at native pixels (stride O starting from 0)
            nat = fine[:: self.O, :: self.O] * scale
            stamps[q] = nat[np.ix_(idx, idx)]
        return stamps

    def render_scene(
        self,
        H: int,
        W: int,
        pos_xy: np.ndarray,
        cov_2x2: np.ndarray,
        S_nq: np.ndarray,
        half_width_pix: int | None = None,
    ) -> np.ndarray:
        """Render N atoms onto an (H, W) detector image in double precision (exact reference).

        Args:
            pos_xy: (N, 2) detector pixel coordinates (x, y).
            cov_2x2: (N, 2, 2) detector-frame Gaussian covariances (may be 0 for points).
            S_nq: (N, Q+1) exposure-integrated mode amplitudes.
            half_width_pix: stamp half-width in native pixels (defaults to full support).
        """
        pos = np.asarray(pos_xy, dtype=np.float64)
        cov = np.asarray(cov_2x2, dtype=np.float64)
        S = np.asarray(S_nq, dtype=np.float64)
        img = np.zeros((H, W), dtype=np.float64)
        psf_half = self.M // (2 * self.O)
        for n in range(pos.shape[0]):
            px, py = float(pos[n, 0]), float(pos[n, 1])
            ix0 = int(round(px))
            iy0 = int(round(py))
            dx = px - ix0
            dy = py - iy0
            lam_max = float(
                0.5 * (cov[n, 0, 0] + cov[n, 1, 1])
                + 0.5 * math.hypot(cov[n, 0, 0] - cov[n, 1, 1], 2.0 * cov[n, 0, 1])
            )
            hw = (
                int(half_width_pix)
                if half_width_pix is not None
                else min(
                    self.L_nat // 2 - 1,
                    psf_half + int(math.ceil(5.5 * math.sqrt(max(lam_max, 0.0)))) + 4,
                )
            )
            stamps = self.atom_stamp_modes(dx, dy, cov[n], hw)  # (Q+1, 2h+1, 2h+1)
            combined = np.tensordot(S[n], stamps, axes=([0], [0]))
            y0, y1 = iy0 - hw, iy0 + hw + 1
            x0, x1 = ix0 - hw, ix0 + hw + 1
            cy0, cy1 = max(0, y0), min(H, y1)
            cx0, cx1 = max(0, x0), min(W, x1)
            if cy0 < cy1 and cx0 < cx1:
                img[cy0:cy1, cx0:cx1] += combined[
                    cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0
                ]
        return img


def measure_stamp_moments(
    stamp: np.ndarray,
    ix0: int = 0,
    iy0: int = 0,
    aperture_half: int = 1,
) -> tuple[float, float, float, float]:
    """Compute (total_flux, centroid_x, centroid_y, enclosed_light) on a native stamp.

    `aperture_half=1` is the central 3x3 pixel box (matching onesky.md §2.4's test).
    """
    H, W = stamp.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    xx = (xx - cx + ix0).astype(np.float64)
    yy = (yy - cy + iy0).astype(np.float64)
    flux = float(stamp.sum())
    if abs(flux) > 1e-15:
        mx = float((stamp * xx).sum() / flux)
        my = float((stamp * yy).sum() / flux)
    else:
        mx, my = float("nan"), float("nan")
    enc = float(
        stamp[
            cy - aperture_half : cy + aperture_half + 1,
            cx - aperture_half : cx + aperture_half + 1,
        ].sum()
    )
    return flux, mx, my, enc
