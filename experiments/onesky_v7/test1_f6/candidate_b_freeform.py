"""Candidate B for (F6): Free-form tabulated basis + oversampled Gaussian placement + FFT.

Implements onesky.md §2.4 Candidate B and §2.13 options (a)-(c):
- Oversampled detector grid (oversample O in {3, 4}, grid spacing h = 1/O native pixels).
- Each atom n at continuous detector position p_n with covariance C_n >= 0 (including exact
  points C_n == 0) is placed with covariance Sigma_place = C_n + sigma_p^2 I (sigma_p = sigma_g / O),
  normalized per atom so sum(g_n) == 1 exactly.
- Wide atoms (lambda_min(C_n) >= (s^2 - 1) * sigma_p^2 for dyadic stride s = 2^m) are placed
  with tiny constant-size stencils on a stride-s coarse grid and embedded directly into the
  low-frequency slice of the fine Fourier plane (exact Parseval adjoint with factor 1/s^2).
- The tabulated PSF modes K_q are pre-deconvolved in Fourier space by exp(-2 pi^2 sigma_p^2 ||f||^2)
  with exact zeroing of all nonzero integer-pixel alias harmonics (r_y, r_x) != (0, 0), guaranteeing
  EXACT sub-pixel flux conservation to machine rounding for every atom position and size.
- Explicit `forward(S)` and explicit algebraic `transpose(R)` (zero autograd overhead).
- Also provides `TiledFreeFormFFTF6` (disjoint output tiles)
  and `CoreWingFFTF6` (Section 2.13 option c: sharp core at O=3 + smooth wing at O=1).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch

from psf_models import OpticalPSFBasis


def _next_smooth_multiple(n: int, mult: int) -> int:
    q = (n + mult - 1) // mult
    while True:
        k = q
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return q * mult
        q += 1


def _build_deconvolved_transfer_functions(
    basis: OpticalPSFBasis,
    O_grid: int,
    H_nat: int,
    W_nat: int,
    sigma_g: float,
    cutoff_override: float | None = None,
    compact_half_nat: int | None = None,
    target_sums: np.ndarray | None = None,
    return_spatial: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute compact-support deconvolved rfft2 transfer functions H_tilde (Q+1, H_f, W_f//2+1).

    Constructs each deconvolved real-space kernel h_q on a compact oversampled box
    [-R_k, +R_k] native pixels using a smooth C^1 radial frequency taper (never a hard step
    cutoff, preventing Gibbs ringing from leaking past pad_nat / tile halos), enforces exact
    phase-wise sum == target_sums[q] (default delta_{q,0}) across all O_grid^2 sub-pixel
    phases directly on the compact kernel, then zero-pads into (H_f, W_f) before rfft2.
    """
    O_in = int(basis.oversample)
    Q1, M_in, _ = basis.modes.shape
    psf_half_nat = int(math.ceil((M_in - 1) / (2.0 * O_in)))
    R_k = (
        int(compact_half_nat)
        if compact_half_nat is not None
        else min(min(H_nat, W_nat) // 2 - 2, psf_half_nat + 5)
    )
    # Build compact h_q on a local padded grid large enough for wrap-free deconvolution
    L_nat_loc = _next_smooth_multiple(max(2 * R_k + 16, 2 * psf_half_nat + 16), 2)
    L_in = O_in * L_nat_loc
    L_f = O_grid * L_nat_loc

    fy_in = np.fft.fftfreq(L_in, d=1.0 / O_in)
    fx_in = np.fft.rfftfreq(L_in, d=1.0 / O_in)
    box_ft = (
        1.0
        if basis.pixel_integrated
        else (np.sinc(fy_in)[:, None] * np.sinc(fx_in)[None, :])
    )
    in_norm = float(O_in * O_in) if basis.pixel_integrated else 1.0

    # Target frequencies on local fine grid (L_f, L_f // 2 + 1)
    fy_f = np.fft.fftfreq(L_f, d=1.0 / O_grid)
    fx_f = np.fft.rfftfreq(L_f, d=1.0 / O_grid)
    FY, FX = np.meshgrid(fy_f, fx_f, indexing="ij")
    f_rad2 = FX * FX + FY * FY
    f_rad = np.sqrt(f_rad2)

    sigma_p = float(sigma_g) / float(O_grid)
    f_cut = cutoff_override if cutoff_override is not None else basis.cutoff_cyc_per_pix
    # Smooth C^1 radial roll-off (eliminates Gibbs ringing from box-truncated PSF wings)
    f_nyq = 0.5 * O_grid
    if f_cut is not None and f_cut < 0.90 * f_nyq:
        f_lo = min(f_cut * 1.02, 0.86 * f_nyq)
        f_hi = min(max(f_cut * 1.32, f_lo + 0.15), 0.98 * f_nyq)
    else:
        f_lo = 0.84 * f_nyq
        f_hi = 0.98 * f_nyq
    t = np.clip((f_rad - f_lo) / max(f_hi - f_lo, 1e-9), 0.0, 1.0)
    band_mask = 1.0 - t * t * (3.0 - 2.0 * t)
    deconv = np.where(
        band_mask > 0.0,
        np.exp((2.0 * math.pi * math.pi * sigma_p * sigma_p) * f_rad2) * band_mask,
        0.0,
    )

    c_in = M_in // 2
    ny_pos = min((L_in + 1) // 2, (L_f + 1) // 2)
    ny_neg = min(L_in // 2, L_f // 2)
    nx_copy = min(L_in // 2 + 1, L_f // 2 + 1)
    if L_f != L_in and L_f % 2 == 0:
        ny_neg = min(ny_neg, L_f // 2 - 1)
    if L_f != L_in and L_f % 2 == 0:
        nx_copy = min(nx_copy, L_f // 2)

    H_f = O_grid * H_nat
    W_f = O_grid * W_nat
    M_k = 2 * R_k * O_grid + 1
    c_k = M_k // 2
    ax_k = (np.arange(M_k, dtype=np.float64) - c_k) / O_grid
    ky_g, kx_g = np.meshgrid(ax_k, ax_k, indexing="ij")
    r_inf = np.maximum(np.abs(kx_g), np.abs(ky_g))
    tw = np.clip((r_inf - (R_k - 2.0)) / 2.0, 0.0, 1.0)
    win_k = 1.0 - tw * tw * (3.0 - 2.0 * tw)

    H_tilde = np.zeros((Q1, H_f, W_f // 2 + 1), dtype=np.complex128)
    h_k_all = np.zeros((Q1, M_k, M_k), dtype=np.float64)
    for q in range(Q1):
        buf = np.zeros((L_in, L_in), dtype=np.float64)
        buf[:M_in, :M_in] = basis.modes[q]
        buf = np.roll(np.roll(buf, -c_in, axis=0), -c_in, axis=1)
        K_hat_in = (np.fft.rfft2(buf) * box_ft) / in_norm

        K_hat_loc = np.zeros((L_f, L_f // 2 + 1), dtype=np.complex128)
        K_hat_loc[:ny_pos, :nx_copy] = K_hat_in[:ny_pos, :nx_copy]
        if ny_neg > 0:
            K_hat_loc[-ny_neg:, :nx_copy] = K_hat_in[-ny_neg:, :nx_copy]

        h_loc = np.fft.irfft2(K_hat_loc * deconv * float(O_grid * O_grid), s=(L_f, L_f))
        h_shift = np.roll(np.roll(h_loc, c_k, axis=0), c_k, axis=1)
        h_k = h_shift[:M_k, :M_k] * win_k

        # Enforce exact phase-wise sum == target directly on the compact kernel h_k
        target = (
            float(target_sums[q])
            if target_sums is not None
            else (1.0 if q == 0 else 0.0)
        )
        for py in range(O_grid):
            for px in range(O_grid):
                sub = h_k[py::O_grid, px::O_grid]
                s = float(sub.sum())
                if q == 0 and target > 0.0 and s > 1e-12:
                    sub *= target / s
                else:
                    w_abs = np.abs(sub)
                    ws = float(w_abs.sum())
                    if ws > 1e-15:
                        sub -= (s - target) * (w_abs / ws)

        h_k_all[q] = h_k
        full_buf = np.zeros((H_f, W_f), dtype=np.float64)
        full_buf[:M_k, :M_k] = h_k
        full_buf = np.roll(np.roll(full_buf, -c_k, axis=0), -c_k, axis=1)
        H_tilde[q] = np.fft.rfft2(full_buf)
    if return_spatial:
        return H_tilde, h_k_all
    return H_tilde


class FreeFormFFTF6:
    """Explicit forward & exact algebraic transpose for Candidate B on CPU or CUDA."""

    def __init__(
        self,
        basis: OpticalPSFBasis,
        H: int,
        W: int,
        oversample: int = 3,
        sigma_g: float = 0.95,
        stencil_radius: int | None = None,
        pad_native: int | None = None,
        max_pyramid_levels: int = 4,
        cutoff_override: float | None = None,
        target_sums: np.ndarray | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        self.H = int(H)
        self.W = int(W)
        self.O = int(oversample)
        self.sigma_g = float(sigma_g)
        self.sigma_p = self.sigma_g / float(self.O)
        self.Q1 = int(basis.modes.shape[0])
        self.device = torch.device(device)
        self.dtype = dtype
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64

        # Default stencil radius covers >= 5 sigma_g (9x9 for 0.75, 11x11 for 0.95, 13x13 for 1.10)
        self.base_radius = (
            int(stencil_radius)
            if stencil_radius is not None
            else max(4, int(math.ceil(5.2 * self.sigma_g)))
        )
        psf_half_nat = int(math.ceil(basis.modes.shape[1] / (2.0 * basis.oversample)))
        self.pad_nat = (
            int(pad_native) if pad_native is not None else max(psf_half_nat + 8, 24)
        )

        # Ensure H_nat, W_nat are divisible by 2^(max_pyramid_levels - 1) so coarse FFT grids align exactly
        self.max_pyr_levels = max(1, int(max_pyramid_levels))
        pyr_mult = 1 << (self.max_pyr_levels - 1)
        self.H_nat = _next_smooth_multiple(self.H + 2 * self.pad_nat, pyr_mult)
        self.W_nat = _next_smooth_multiple(self.W + 2 * self.pad_nat, pyr_mult)
        self.H_f = self.O * self.H_nat
        self.W_f = self.O * self.W_nat

        # Check actual available pyramid levels (coarse grid must remain >= 16)
        self.strides = [1]
        for lvl in range(1, self.max_pyr_levels):
            s = 1 << lvl
            if (
                self.H_f % s == 0
                and self.W_f % s == 0
                and self.H_f // s >= 16
                and self.W_f // s >= 16
            ):
                self.strides.append(s)

        self.compact_half_nat = min(
            min(self.H_nat, self.W_nat) // 2 - 2,
            int(math.ceil((basis.modes.shape[1] - 1) / (2.0 * basis.oversample))) + 5,
        )
        if self.compact_half_nat > self.pad_nat:
            # the off-grid stencil points are dropped as unable to reach the image (`_on_grid`): a point
            # off the grid reaches less than compact_half_nat native pixels in, and the image starts pad_nat in
            raise ValueError(
                f"pad_native {self.pad_nat} is below the compact PSF half-width {self.compact_half_nat}"
            )
        self.M_k = 2 * self.compact_half_nat * self.O + 1
        self.c_k = self.M_k // 2
        H_tilde_np, h_k_np = _build_deconvolved_transfer_functions(
            basis=basis,
            O_grid=self.O,
            H_nat=self.H_nat,
            W_nat=self.W_nat,
            sigma_g=self.sigma_g,
            cutoff_override=cutoff_override,
            compact_half_nat=self.compact_half_nat,
            target_sums=target_sums,
            return_spatial=True,
        )
        self.H_tilde = torch.as_tensor(
            H_tilde_np, device=self.device, dtype=self.cdtype
        )
        self.h_k = torch.as_tensor(h_k_np, device=self.device, dtype=self.dtype)

    def _assign_pyramid_levels(
        self, cov_2x2: torch.Tensor, pos_xy: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Assign each atom to the coarsest stride s where lambda_min(C_n + sigma_p^2 I) >= (s * sigma_p)^2.

        With `pos_xy`, an atom whose placement stencil crosses the edge of the padded grid stays on the
        finest grid: its off-grid points are dropped (`_on_grid`), and only on the finest grid is that cut
        exact (the compact PSF kernel spreads each point over compact_half_nat < pad_nat pixels; a coarse
        grid's spectral embedding would ring across the image)."""
        C00 = cov_2x2[:, 0, 0]
        C11 = cov_2x2[:, 1, 1]
        C01 = cov_2x2[:, 0, 1]
        tr = C00 + C11
        diff = C00 - C11
        lmin = 0.5 * (tr - torch.sqrt((diff * diff + 4.0 * C01 * C01).clamp(min=0.0)))
        eff_min_var = lmin + self.sigma_p * self.sigma_p
        levels = torch.zeros(cov_2x2.shape[0], device=self.device, dtype=torch.long)
        for idx, s in enumerate(self.strides[1:], start=1):
            # 1.15x safety margin keeps coarse-Nyquist Gaussian amplitude < 1e-9 across tiles
            thresh = (1.15 * s * self.sigma_p) ** 2
            levels = torch.where(
                eff_min_var >= thresh, torch.full_like(levels, idx), levels
            )
        if pos_xy is not None and levels.numel() > 0:
            # stencil half-extent in native pixels: 5.2 sigma along the major axis (as `_radius_for_batch`)
            # plus the rounding of radius and centre on the coarsest grid (up to 1.5 of its cells), so an
            # atom called off-grid has no coarse stencil point on the grid: crossing [0, W_nat) x [0, H_nat)
            lmax = 0.5 * (
                tr + torch.sqrt((diff * diff + 4.0 * C01 * C01).clamp(min=0.0))
            )
            ext = (
                5.2 * torch.sqrt(lmax + self.sigma_p * self.sigma_p)
                + 2.0 * float(self.strides[-1]) / float(self.O)
                + 1.0
            )
            cx = pos_xy[:, 0] + float(self.pad_nat)
            cy = pos_xy[:, 1] + float(self.pad_nat)
            off_x = (cx + ext < 0) | (cx - ext >= self.W_nat)
            off_y = (cy + ext < 0) | (cy - ext >= self.H_nat)
            cross_x = (cx - ext < 0) | (cx + ext >= self.W_nat)
            cross_y = (cy - ext < 0) | (cy + ext >= self.H_nat)
            straddle = (cross_x | cross_y) & ~(off_x | off_y)
            levels = torch.where(straddle, torch.zeros_like(levels), levels)
        return levels

    def _stencil_for_stride(
        self,
        pos_xy: torch.Tensor,  # (B, 2) native pixels
        cov_2x2: torch.Tensor,  # (B, 2, 2) native pixels^2
        stride: int,
        radius: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute normalized discrete Gaussian placement weights (B, P) and wrapped flat indices (B, P)
        on the stride-s grid of shape (H_f // s, W_f // s)."""
        w, flat, _ = self._placement(pos_xy, cov_2x2, stride, radius, derivs=False)
        return w, flat

    def _placement(
        self,
        pos_xy: torch.Tensor,  # (B, 2) native pixels
        cov_2x2: torch.Tensor,  # (B, 2, 2) native pixels^2
        stride: int,
        radius: int,
        derivs: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
        """Placement weights w (B, P) and flat indices (B, P) on the stride-s grid; with `derivs`, also
        (vx, vy, off): v = Sigma^-1 (x_grid - c) in grid cells, and off (B, 5) the moments
        (vx, vy, vx^2, vy^2, vx vy) of the normalised Gaussian's dropped part, which the coordinate
        gradients' normalisation term needs (`transpose_with_coords`).

        The stencil is the atom's own (2 r_n + 1)^2 square of cells around its rounded centre (r_n from
        `_stencil_radii`, at most the bucket's r), normalised by its sum Z, less the points off the padded
        grid (`_on_grid`): those are the dropped part. A square
        wider than the grid on an axis is evaluated on that axis's grid cells only, so its cost is bounded
        by the grid however large the atom; its Z is then the Gaussian's sum over the infinite lattice
        (`_lattice_norm`), which the square's sum equals to its 5.2-sigma tail (< 1e-6)."""
        Hc = self.H_f // stride
        Wc = self.W_f // stride
        scale = float(self.O) / float(stride)  # coarse grid cells per native pixel
        cx = (pos_xy[:, 0] + float(self.pad_nat)) * scale
        cy = (pos_xy[:, 1] + float(self.pad_nat)) * scale

        # Total placement covariance in coarse-grid cell units
        s2 = scale * scale
        C00 = (cov_2x2[:, 0, 0] + self.sigma_p * self.sigma_p) * s2
        C11 = (cov_2x2[:, 1, 1] + self.sigma_p * self.sigma_p) * s2
        C01 = cov_2x2[:, 0, 1] * s2
        det = (C00 * C11 - C01 * C01).clamp(min=1e-30)
        inv00 = (C11 / det)[:, None, None]
        inv11 = (C00 / det)[:, None, None]
        inv01 = (-C01 / det)[:, None, None]

        B = pos_xy.shape[0]
        D = 2 * radius + 1
        clip_x = D > Wc
        clip_y = D > Hc
        ix0 = torch.round(cx).long()
        iy0 = torch.round(cy).long()
        offs = torch.arange(-radius, radius + 1, device=self.device, dtype=torch.long)
        if clip_x:
            xs = torch.arange(Wc, device=self.device, dtype=torch.long)[None, :].expand(
                B, Wc
            )
        else:
            xs = ix0[:, None] + offs[None, :]  # (B, Dx)
        if clip_y:
            ys = torch.arange(Hc, device=self.device, dtype=torch.long)[None, :].expand(
                B, Hc
            )
        else:
            ys = iy0[:, None] + offs[None, :]  # (B, Dy)

        dx = (xs.to(self.dtype) - cx[:, None])[:, None, :]  # (B, 1, Dx)
        dy = (ys.to(self.dtype) - cy[:, None])[:, :, None]  # (B, Dy, 1)
        quad = inv00 * (dx * dx) + 2.0 * inv01 * (dx * dy) + inv11 * (dy * dy)
        # each atom's own (2 r_n + 1)^2 square (`_stencil_radii`), whatever the bucket's radius, so its
        # placement does not depend on which other atoms share the bucket
        r_n = self._stencil_radii(cov_2x2, stride)[:, None]
        in_x = (xs - ix0[:, None]).abs() <= r_n
        in_y = (ys - iy0[:, None]).abs() <= r_n
        own = (in_y[:, :, None] & in_x[:, None, :]).reshape(B, -1).to(self.dtype)
        e = torch.exp(-0.5 * quad).reshape(B, -1) * own
        keep = self._on_grid(xs, ys, Hc, Wc)
        moments = None
        if clip_x or clip_y:
            # the own square on the grid; Z and its moments over the lattice in closed form
            keep = keep * own
            Z, moments = self._lattice_norm(cx, cy, C00, C11, C01, det)
            w_full = e / Z[:, None]
        else:
            w_full = e / e.sum(dim=1, keepdim=True).clamp(min=1e-30)
        w = w_full * keep

        wx = torch.remainder(xs, Wc)
        wy = torch.remainder(ys, Hc)
        flat = (wy[:, :, None] * Wc + wx[:, None, :]).reshape(B, -1)
        if not derivs:
            return w, flat, None

        vx = (inv00 * dx + inv01 * dy).reshape(B, -1)
        vy = (inv01 * dx + inv11 * dy).reshape(B, -1)
        if moments is not None:
            kept = torch.stack(
                [
                    (w * vx).sum(dim=1),
                    (w * vy).sum(dim=1),
                    (w * vx * vx).sum(dim=1),
                    (w * vy * vy).sum(dim=1),
                    (w * vx * vy).sum(dim=1),
                ],
                dim=1,
            )
            off = moments - kept
        elif bool((keep < 1.0).any()):
            wo = w_full - w
            off = torch.stack(
                [
                    (wo * vx).sum(dim=1),
                    (wo * vy).sum(dim=1),
                    (wo * vx * vx).sum(dim=1),
                    (wo * vy * vy).sum(dim=1),
                    (wo * vx * vy).sum(dim=1),
                ],
                dim=1,
            )
        else:
            off = torch.zeros((B, 5), device=self.device, dtype=self.dtype)
        return w, flat, (vx, vy, off)

    _ALIAS_K = 2  # Poisson-sum harmonics |k| <= 2 per axis: the next ones are < exp(-18 pi^2 sigma_g^2)

    def _lattice_norm(
        self,
        cx: torch.Tensor,
        cy: torch.Tensor,
        C00: torch.Tensor,
        C11: torch.Tensor,
        C01: torch.Tensor,
        det: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum Z over the integer lattice of exp(-(x-c)^T C^-1 (x-c) / 2) (grid cells), and the moments
        (B, 5) of v = C^-1 (x - c) under it: (vx, vy, vx^2, vy^2, vx vy) = (dlnZ/dc, 2 dlnZ/dC).

        Poisson summation: Z = 2 pi sqrt(det C) sum_k exp(-2 pi^2 k^T C k) cos(2 pi k.c). The placement
        covariance is at least sigma_g^2 cells^2 on the finest grid (sigma_p sets it), so the harmonics
        beyond |k| = 2 are below exp(-18 pi^2 sigma_g^2) ~ 1e-70 for sigma_g = 0.95."""
        r = torch.arange(
            -self._ALIAS_K, self._ALIAS_K + 1, device=self.device, dtype=self.dtype
        )
        kx = r[None, :].expand(r.numel(), -1).reshape(1, -1)
        ky = r[:, None].expand(-1, r.numel()).reshape(1, -1)
        kCk = (
            C00[:, None] * kx * kx
            + 2.0 * C01[:, None] * kx * ky
            + C11[:, None] * ky * ky
        )
        g = torch.exp(-2.0 * math.pi**2 * kCk)
        ph = 2.0 * math.pi * (kx * cx[:, None] + ky * cy[:, None])
        a = g * torch.cos(ph)
        b = g * torch.sin(ph)
        A = a.sum(dim=1)
        Z = 2.0 * math.pi * torch.sqrt(det) * A
        two_pi = 2.0 * math.pi
        four_pi2 = 4.0 * math.pi**2
        mx = -two_pi * (b * kx).sum(dim=1) / A
        my = -two_pi * (b * ky).sum(dim=1) / A
        mxx = C11 / det - four_pi2 * (a * kx * kx).sum(dim=1) / A
        myy = C00 / det - four_pi2 * (a * ky * ky).sum(dim=1) / A
        mxy = -C01 / det - four_pi2 * (a * kx * ky).sum(dim=1) / A
        return Z, torch.stack([mx, my, mxx, myy, mxy], dim=1)

    def _stencil_points(self, radius: int, stride: int) -> int:
        """Points per atom of a radius-r stencil on the stride-s grid (`_placement` clips it to the grid)."""
        D = 2 * radius + 1
        return min(D, self.W_f // stride) * min(D, self.H_f // stride)

    def _on_grid(
        self, xs: torch.Tensor, ys: torch.Tensor, Hc: int, Wc: int
    ) -> torch.Tensor:
        """(B, D*D) mask of the stencil points on the padded grid. A point off it lies more than pad_nat
        native pixels outside the image, so none of its PSF-convolved light (compact_half_nat <= pad_nat)
        reaches the image: dropping it is exact. Wrapping it periodically would put that light back into the
        image as a ghost on the opposite side (an atom outside one exposure's cutout, seen in another)."""
        ok_x = (xs >= 0) & (xs < Wc)
        ok_y = (ys >= 0) & (ys < Hc)
        return (
            (ok_y[:, :, None] & ok_x[:, None, :])
            .reshape(xs.shape[0], -1)
            .to(self.dtype)
        )

    def _radius_for_batch(self, cov_2x2: torch.Tensor, stride: int) -> int:
        scale = float(self.O) / float(stride)
        C00 = (cov_2x2[:, 0, 0] + self.sigma_p * self.sigma_p) * (scale * scale)
        C11 = (cov_2x2[:, 1, 1] + self.sigma_p * self.sigma_p) * (scale * scale)
        C01 = cov_2x2[:, 0, 1] * (scale * scale)
        tr = C00 + C11
        diff = C00 - C11
        lmax = 0.5 * (tr + torch.sqrt((diff * diff + 4.0 * C01 * C01).clamp(min=0.0)))
        max_sig = float(torch.sqrt(lmax.max().clamp(min=0.0)).item())
        # no cap at half the grid: off-grid stencil points are dropped (`_on_grid`), never wrapped, so a
        # stencil wider than the grid is exact (an atom larger than the cutout); a cap would truncate it
        return max(self.base_radius, int(math.ceil(5.2 * max_sig)))

    def _stencil_radii(self, cov_2x2: torch.Tensor, stride: int) -> torch.Tensor:
        """Each atom's placement stencil radius in grid cells on one pyramid level, uncapped: 5.2 sigma
        along the major axis of its placement covariance, at least `base_radius`."""
        scale = float(self.O) / float(stride)
        s2 = scale * scale
        C00 = (cov_2x2[:, 0, 0] + self.sigma_p * self.sigma_p) * s2
        C11 = (cov_2x2[:, 1, 1] + self.sigma_p * self.sigma_p) * s2
        C01 = cov_2x2[:, 0, 1] * s2
        tr = C00 + C11
        diff = C00 - C11
        lmax = 0.5 * (tr + torch.sqrt((diff * diff + 4.0 * C01 * C01).clamp(min=0.0)))
        return (
            torch.ceil(5.2 * torch.sqrt(lmax.clamp(min=0.0)))
            .long()
            .clamp_min(self.base_radius)
        )

    def _radius_buckets_for_level(
        self, cov_2x2: torch.Tensor, stride: int
    ) -> list[tuple[torch.Tensor, int]]:
        """Partition atoms on one pyramid level into dyadic stencil-radius buckets.

        Eliminates the O(N * rad_max^2) blowup where a single elongated anisotropic atom
        forces hundreds of point/compact atoms on the same level to evaluate huge stencils.
        Each atom is placed on its own square (`_placement`), so the bucketing changes the cost
        only; forward & transpose use identical buckets.
        """
        n_l = cov_2x2.shape[0]
        if n_l == 0:
            return []
        # every radius whose square is wider than the grid on both axes is the same stencil (the whole
        # grid, `_placement`): one bucket
        r_full = max(self.H_f // stride, self.W_f // stride) // 2 + 1
        rads = self._stencil_radii(cov_2x2, stride).clamp(max=r_full)
        r_max_all = int(rads.max().item())
        max_cap = r_max_all
        if r_max_all <= self.base_radius:
            return [
                (
                    torch.arange(n_l, device=self.device, dtype=torch.long),
                    self.base_radius,
                )
            ]

        edges = [self.base_radius]
        cur = self.base_radius
        while cur < r_max_all:
            cur = min(max_cap, max(cur + 4, cur * 2))
            edges.append(cur)
            if cur >= max_cap:
                break
        buckets: list[tuple[torch.Tensor, int]] = []
        lo = -1
        for hi in edges:
            sub = torch.nonzero((rads > lo) & (rads <= hi), as_tuple=False).squeeze(-1)
            if sub.numel() > 0:
                buckets.append((sub, int(rads[sub].max().item())))
            lo = hi
        return buckets

    def _embed_coarse_fft_into_fine_2d(
        self, F_fine: torch.Tensor, F_coarse: torch.Tensor, stride: int
    ) -> None:
        """Add strictly interior low frequencies of F_coarse (Hc, Wc//2+1) into F_fine (Hf, Wf//2+1)."""
        if stride == 1:
            F_fine.add_(F_coarse)
            return
        Hc = self.H_f // stride
        Wc = self.W_f // stride
        ky_pos = (Hc - 1) // 2 + 1
        ky_neg = (Hc - 1) // 2
        kx_end = (Wc - 1) // 2 + 1
        F_fine[:ky_pos, :kx_end].add_(F_coarse[:ky_pos, :kx_end])
        if ky_neg > 0:
            F_fine[-ky_neg:, :kx_end].add_(F_coarse[-ky_neg:, :kx_end])

    def _slice_fine_fft_to_coarse_2d(
        self, F_fine: torch.Tensor, stride: int
    ) -> torch.Tensor:
        """Exact Parseval adjoint of `_embed_coarse_fft_into_fine_2d` (scaled by 1/s^2)."""
        if stride == 1:
            return F_fine
        Hc = self.H_f // stride
        Wc = self.W_f // stride
        out = torch.zeros((Hc, Wc // 2 + 1), device=self.device, dtype=self.cdtype)
        ky_pos = (Hc - 1) // 2 + 1
        ky_neg = (Hc - 1) // 2
        kx_end = (Wc - 1) // 2 + 1
        inv_s2 = 1.0 / float(stride * stride)
        out[:ky_pos, :kx_end] = F_fine[:ky_pos, :kx_end] * inv_s2
        if ky_neg > 0:
            out[-ky_neg:, :kx_end] = F_fine[-ky_neg:, :kx_end] * inv_s2
        return out

    def forward(
        self,
        pos_xy: torch.Tensor,
        cov_2x2: torch.Tensor,
        S_nq: torch.Tensor,
        chunk_atoms: int = 8192,
    ) -> torch.Tensor:
        """Explicit linear forward operator M(S) -> (H, W).

        Computes each atom's placement stencil ONCE across all Q+1 modes, then streams
        2D rfft2 mode-by-mode into a single F_sum buffer to minimize cuFFT peak memory.
        """
        levels = self._assign_pyramid_levels(cov_2x2, pos_xy)
        F_sum = torch.zeros(
            (self.H_f, self.W_f // 2 + 1),
            device=self.device,
            dtype=self.cdtype,
        )

        for lvl, stride in enumerate(self.strides):
            idx = torch.nonzero(levels == lvl, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            Hc = self.H_f // stride
            Wc = self.W_f // stride
            grid = torch.zeros((self.Q1, Hc * Wc), device=self.device, dtype=self.dtype)
            pos_l = pos_xy[idx]
            cov_l = cov_2x2[idx]
            S_l = S_nq[idx]
            for sub, rad in self._radius_buckets_for_level(cov_l, stride):
                pos_b = pos_l[sub]
                cov_b = cov_l[sub]
                S_b = S_l[sub]
                P = self._stencil_points(rad, stride)
                step = max(1, min(chunk_atoms, 4_000_000 // max(P, 1)))
                n_b = sub.numel()
                for i0 in range(0, n_b, step):
                    i1 = min(n_b, i0 + step)
                    w, flat = self._stencil_for_stride(
                        pos_b[i0:i1], cov_b[i0:i1], stride, rad
                    )
                    flat_1d = flat.reshape(-1)
                    for q in range(self.Q1):
                        contrib = (w * S_b[i0:i1, q : q + 1]).reshape(-1)
                        grid[q].scatter_add_(0, flat_1d, contrib)
            # Stream single-plane rfft2 per mode into F_sum (small cuFFT workspace)
            for q in range(self.Q1):
                F_cq = torch.fft.rfft2(grid[q].view(Hc, Wc))
                if stride == 1:
                    F_sum.addcmul_(F_cq, self.H_tilde[q])
                else:
                    ky_pos = (Hc - 1) // 2 + 1
                    ky_neg = (Hc - 1) // 2
                    kx_end = (Wc - 1) // 2 + 1
                    F_sum[:ky_pos, :kx_end].addcmul_(
                        F_cq[:ky_pos, :kx_end], self.H_tilde[q, :ky_pos, :kx_end]
                    )
                    if ky_neg > 0:
                        F_sum[-ky_neg:, :kx_end].addcmul_(
                            F_cq[-ky_neg:, :kx_end], self.H_tilde[q, -ky_neg:, :kx_end]
                        )
            del grid

        fine_img = torch.fft.irfft2(F_sum, s=(self.H_f, self.W_f))
        y0 = self.pad_nat * self.O
        x0 = self.pad_nat * self.O
        return fine_img[
            y0 : y0 + self.H * self.O : self.O,
            x0 : x0 + self.W * self.O : self.O,
        ].contiguous()

    def transpose(
        self,
        pos_xy: torch.Tensor,
        cov_2x2: torch.Tensor,
        img_hw: torch.Tensor,
        chunk_atoms: int = 8192,
    ) -> torch.Tensor:
        """Explicit algebraic transpose M^T(img) -> (N, Q+1).

        Streams single-plane irfft2 per mode and computes each atom's gather stencil ONCE
        across all Q+1 modes.
        """
        R_fine = torch.zeros((self.H_f, self.W_f), device=self.device, dtype=self.dtype)
        y0 = self.pad_nat * self.O
        x0 = self.pad_nat * self.O
        R_fine[
            y0 : y0 + self.H * self.O : self.O,
            x0 : x0 + self.W * self.O : self.O,
        ] = img_hw

        F_R = torch.fft.rfft2(R_fine)
        del R_fine

        levels = self._assign_pyramid_levels(cov_2x2, pos_xy)
        grad_S = torch.zeros(
            (pos_xy.shape[0], self.Q1), device=self.device, dtype=self.dtype
        )
        for lvl, stride in enumerate(self.strides):
            idx = torch.nonzero(levels == lvl, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            Hc = self.H_f // stride
            Wc = self.W_f // stride
            adj_grid = torch.empty(
                (self.Q1, Hc * Wc), device=self.device, dtype=self.dtype
            )
            for q in range(self.Q1):
                F_adj_q = F_R * self.H_tilde[q].conj()
                F_cq = self._slice_fine_fft_to_coarse_2d(F_adj_q, stride)
                adj_grid[q] = torch.fft.irfft2(F_cq, s=(Hc, Wc)).reshape(Hc * Wc)

            pos_l = pos_xy[idx]
            cov_l = cov_2x2[idx]
            g_lvl = torch.empty(
                (idx.numel(), self.Q1), device=self.device, dtype=self.dtype
            )
            for sub, rad in self._radius_buckets_for_level(cov_l, stride):
                pos_b = pos_l[sub]
                cov_b = cov_l[sub]
                P = self._stencil_points(rad, stride)
                step = max(1, min(chunk_atoms, 4_000_000 // max(P, 1)))
                n_b = sub.numel()
                g_b = torch.empty((n_b, self.Q1), device=self.device, dtype=self.dtype)
                for i0 in range(0, n_b, step):
                    i1 = min(n_b, i0 + step)
                    w, flat = self._stencil_for_stride(
                        pos_b[i0:i1], cov_b[i0:i1], stride, rad
                    )
                    for q in range(self.Q1):
                        vals = adj_grid[q][flat]
                        g_b[i0:i1, q] = (vals * w).sum(dim=1)
                g_lvl[sub] = g_b
            grad_S[idx] = g_lvl
            del adj_grid
        return grad_S

    def transpose_with_coords(
        self,
        pos_xy: torch.Tensor,
        cov_2x2: torch.Tensor,
        S_nq: torch.Tensor,
        img_hw: torch.Tensor,
        chunk_atoms: int = 8192,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized exact gradients of <M(S, pos, cov), img_hw> w.r.t. (S, pos_xy, cov_2x2).

        Computes all three gradients simultaneously in ONE FFT pass per mode (O(1) FFTs
        independent of N atoms) — enabling full-detector 100k-atom Stage-One Slide on GPU!
        Returns:
            grad_S:   (N, Q+1)
            grad_pos: (N, 2)  derivative w.r.t. detector pixel coords (px, py)
            grad_cov: (N, 2, 2) symmetric matrix gradient dPhi/dC such that dPhi = tr(grad_cov @ dC)
        """
        R_fine = torch.zeros((self.H_f, self.W_f), device=self.device, dtype=self.dtype)
        y0 = self.pad_nat * self.O
        x0 = self.pad_nat * self.O
        R_fine[
            y0 : y0 + self.H * self.O : self.O,
            x0 : x0 + self.W * self.O : self.O,
        ] = img_hw
        F_R = torch.fft.rfft2(R_fine)
        del R_fine

        N = pos_xy.shape[0]
        levels = self._assign_pyramid_levels(cov_2x2, pos_xy)
        grad_S = torch.zeros((N, self.Q1), device=self.device, dtype=self.dtype)
        grad_pos = torch.zeros((N, 2), device=self.device, dtype=self.dtype)
        grad_cov = torch.zeros((N, 2, 2), device=self.device, dtype=self.dtype)

        for lvl, stride in enumerate(self.strides):
            idx = torch.nonzero(levels == lvl, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            Hc = self.H_f // stride
            Wc = self.W_f // stride
            scale = float(self.O) / float(stride)
            s2 = scale * scale

            adj_grid = torch.empty(
                (self.Q1, Hc * Wc), device=self.device, dtype=self.dtype
            )
            for q in range(self.Q1):
                F_adj_q = F_R * self.H_tilde[q].conj()
                F_cq = self._slice_fine_fft_to_coarse_2d(F_adj_q, stride)
                adj_grid[q] = torch.fft.irfft2(F_cq, s=(Hc, Wc)).reshape(Hc * Wc)

            pos_l = pos_xy[idx]
            cov_l = cov_2x2[idx]
            S_l = S_nq[idx]
            n_l = idx.numel()
            gS_l = torch.empty((n_l, self.Q1), device=self.device, dtype=self.dtype)
            gp_l = torch.empty((n_l, 2), device=self.device, dtype=self.dtype)
            gc_l = torch.empty((n_l, 2, 2), device=self.device, dtype=self.dtype)
            for sub, rad in self._radius_buckets_for_level(cov_l, stride):
                pos_b = pos_l[sub]
                cov_b = cov_l[sub]
                S_b = S_l[sub]
                P = self._stencil_points(rad, stride)
                step = max(1, min(chunk_atoms, 2_000_000 // max(P, 1)))
                n_b = sub.numel()
                gS_b = torch.empty((n_b, self.Q1), device=self.device, dtype=self.dtype)
                gp_b = torch.empty((n_b, 2), device=self.device, dtype=self.dtype)
                gc_b = torch.empty((n_b, 2, 2), device=self.device, dtype=self.dtype)
                for i0 in range(0, n_b, step):
                    i1 = min(n_b, i0 + step)
                    w, flat, dv = self._placement(
                        pos_b[i0:i1], cov_b[i0:i1], stride, rad, derivs=True
                    )
                    assert dv is not None
                    vx, vy, off = dv
                    A_tot = torch.zeros_like(w)
                    for q in range(self.Q1):
                        vals = adj_grid[q][flat]
                        gS_b[i0:i1, q] = (vals * w).sum(dim=1)
                        A_tot.add_(vals * S_b[i0:i1, q : q + 1])
                    phi = (A_tot * w).sum(dim=1, keepdim=True)
                    # exact derivative including Z normalization: Z sums the whole stencil, so its
                    # term also takes the moments of the points dropped off the grid (`off`)
                    wd = w * (A_tot - phi)
                    ph = phi[:, 0]
                    gp_b[i0:i1, 0] = scale * ((wd * vx).sum(dim=1) - ph * off[:, 0])
                    gp_b[i0:i1, 1] = scale * ((wd * vy).sum(dim=1) - ph * off[:, 1])
                    gc_b[i0:i1, 0, 0] = (0.5 * s2) * (
                        (wd * vx * vx).sum(dim=1) - ph * off[:, 2]
                    )
                    gc_b[i0:i1, 1, 1] = (0.5 * s2) * (
                        (wd * vy * vy).sum(dim=1) - ph * off[:, 3]
                    )
                    c01 = (0.5 * s2) * ((wd * vx * vy).sum(dim=1) - ph * off[:, 4])
                    gc_b[i0:i1, 0, 1] = c01
                    gc_b[i0:i1, 1, 0] = c01
                gS_l[sub] = gS_b
                gp_l[sub] = gp_b
                gc_l[sub] = gc_b
            grad_S[idx] = gS_l
            grad_pos[idx] = gp_l
            grad_cov[idx] = gc_l
            del adj_grid
        return grad_S, grad_pos, grad_cov

    def kernel_grad_h0(
        self,
        pos_xy: torch.Tensor,
        cov_2x2: torch.Tensor,
        S_n0: torch.Tensor,
        img_hw: torch.Tensor,
        chunk_atoms: int = 8192,
    ) -> torch.Tensor:
        """Exact gradient of <M(S; h_0), img_hw> w.r.t. compact oversampled kernel h_k[0] (M_k, M_k).

        Enables Arm 2b (free kernel learning starting from official psflib/v1) in ONE FFT pair!
        """
        # Build F_0 = rfft2(placed atoms for q=0)
        levels = self._assign_pyramid_levels(cov_2x2, pos_xy)
        F_0 = torch.zeros(
            (self.H_f, self.W_f // 2 + 1), device=self.device, dtype=self.cdtype
        )
        for lvl, stride in enumerate(self.strides):
            idx = torch.nonzero(levels == lvl, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            Hc = self.H_f // stride
            Wc = self.W_f // stride
            grid = torch.zeros(Hc * Wc, device=self.device, dtype=self.dtype)
            pos_l = pos_xy[idx]
            cov_l = cov_2x2[idx]
            s0_l = S_n0[idx]
            for sub, rad in self._radius_buckets_for_level(cov_l, stride):
                pos_b = pos_l[sub]
                cov_b = cov_l[sub]
                s0_b = s0_l[sub]
                P = self._stencil_points(rad, stride)
                step = max(1, min(chunk_atoms, 4_000_000 // max(P, 1)))
                n_b = sub.numel()
                for i0 in range(0, n_b, step):
                    i1 = min(n_b, i0 + step)
                    w, flat = self._stencil_for_stride(
                        pos_b[i0:i1], cov_b[i0:i1], stride, rad
                    )
                    grid.scatter_add_(
                        0, flat.reshape(-1), (w * s0_b[i0:i1, None]).reshape(-1)
                    )
            F_c = torch.fft.rfft2(grid.view(Hc, Wc))
            self._embed_coarse_fft_into_fine_2d(F_0, F_c, stride)

        R_fine = torch.zeros((self.H_f, self.W_f), device=self.device, dtype=self.dtype)
        y0 = self.pad_nat * self.O
        x0 = self.pad_nat * self.O
        R_fine[
            y0 : y0 + self.H * self.O : self.O,
            x0 : x0 + self.W * self.O : self.O,
        ] = img_hw
        F_R = torch.fft.rfft2(R_fine)
        full_grad = torch.fft.irfft2(F_0.conj() * F_R, s=(self.H_f, self.W_f))
        shifted = torch.roll(full_grad, shifts=(self.c_k, self.c_k), dims=(0, 1))
        return shifted[: self.M_k, : self.M_k].contiguous()

    def update_h0(self, new_h0: torch.Tensor, project_gauge: bool = True) -> None:
        """Update compact kernel h_k[0] and refresh H_tilde[0], enforcing exact §2.10 gauges.

        Projects simultaneously onto:
          1. Exact phase-wise unit sum: sum_{y in py, x in px} h0[y, x] == 1 for all O^2 phases.
          2. Exact zero first moment: sum_{y, x} x * h0 == 0 and sum_{y, x} y * h0 == 0.
        Uses a smooth radial interior envelope so outer box boundaries stay near zero.
        """
        h0 = new_h0.to(device=self.device, dtype=self.dtype).clone()
        if project_gauge:
            ax = (
                torch.arange(self.M_k, device=self.device, dtype=self.dtype) - self.c_k
            ) / float(self.O)
            yy, xx = torch.meshgrid(ax, ax, indexing="ij")
            r_max = max(float(self.c_k) / float(self.O), 1.0)
            rr = torch.hypot(xx, yy) / r_max
            # Smooth compact envelope: 1 over core & wings, 0 at outer box edge
            env = torch.clamp(1.0 - rr**6, min=0.0)
            h0 = h0 * env

            # 1. Exact phase-wise unit sum weighted by env (keeps outer boundary at 0)
            for py in range(self.O):
                for px in range(self.O):
                    sub = h0[py :: self.O, px :: self.O]
                    w_sub = env[py :: self.O, px :: self.O]
                    w_tot = w_sub.sum()
                    if float(w_tot.item()) > 1e-12:
                        sub.add_(((1.0 - sub.sum()) / w_tot) * w_sub)

            # 2. Exact zero first-moment projection orthogonal to all O^2 phase sums!
            # Within each phase (py, px), v_x = (x - mean_w(x)) * env has sum == 0 identically,
            # so subtracting alpha_x * v_x preserves every phase sum == 1.0 to machine precision!
            vx = torch.zeros_like(h0)
            vy = torch.zeros_like(h0)
            for py in range(self.O):
                for px in range(self.O):
                    w_sub = env[py :: self.O, px :: self.O]
                    w_tot = w_sub.sum().clamp(min=1e-12)
                    xs = xx[py :: self.O, px :: self.O]
                    ys = yy[py :: self.O, px :: self.O]
                    mx_p = (w_sub * xs).sum() / w_tot
                    my_p = (w_sub * ys).sum() / w_tot
                    vx[py :: self.O, px :: self.O] = (xs - mx_p) * w_sub
                    vy[py :: self.O, px :: self.O] = (ys - my_p) * w_sub

            # Solve exact 2x2 Gram system [[<x, vx>, <x, vy>], [<y, vx>, <y, vy>]] [ax, ay] = [mx, my]
            g00 = float((xx * vx).sum().item())
            g01 = float((xx * vy).sum().item())
            g10 = float((yy * vx).sum().item())
            g11 = float((yy * vy).sum().item())
            mx_tot = float((h0 * xx).sum().item())
            my_tot = float((h0 * yy).sum().item())
            det = g00 * g11 - g01 * g10
            if abs(det) > 1e-12:
                ax_c = (g11 * mx_tot - g01 * my_tot) / det
                ay_c = (-g10 * mx_tot + g00 * my_tot) / det
                h0.sub_(ax_c * vx + ay_c * vy)

        self.h_k[0] = h0
        full_buf = torch.zeros(
            (self.H_f, self.W_f), device=self.device, dtype=self.dtype
        )
        full_buf[: self.M_k, : self.M_k] = h0
        full_buf = torch.roll(full_buf, shifts=(-self.c_k, -self.c_k), dims=(0, 1))
        self.H_tilde[0] = torch.fft.rfft2(full_buf)


class TiledFreeFormFFTF6:
    """Render disjoint output tiles using the projected atom and kernel support.

    Positions and covariances must already include the detector projection and
    any motion represented by the scene. A trail sampled as several atoms uses
    the support of each sample. `halo_native` is a minimum selection margin.
    Tile FFT storage grows with the widest overlapping stencil.

    With `max_pyramid_levels=1` the selection is exact for the discrete model:
    the Gaussian placement stencil and the deconvolved kernel both have finite
    support. Coarse Fourier interpolation has noncompact tails. With the
    pyramid enabled, the selection drops those tails outside the halo and the
    interpolant can depend weakly on the tile FFT dimensions; an atom whose
    stencil crosses a tile's padded grid is also placed on the finest grid in
    that tile (`FreeFormFFTF6._assign_pyramid_levels`), so a tile and the full
    frame may place it on different levels. Both match the exact one-level
    render to the coarse levels' accuracy (`test_tiled_support.py`).
    """

    def __init__(
        self,
        basis: OpticalPSFBasis,
        H: int,
        W: int,
        tile_size: int = 512,
        halo_native: int | None = None,
        oversample: int = 3,
        sigma_g: float = 0.95,
        max_pyramid_levels: int = 3,
        target_sums: np.ndarray | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        self.H = int(H)
        self.W = int(W)
        self.tile_size = int(tile_size)
        psf_half = math.ceil(basis.modes.shape[1] / (2.0 * basis.oversample))
        self.halo = int(halo_native) if halo_native is not None else psf_half + 16
        if min(self.H, self.W, self.tile_size) <= 0 or self.halo < 0:
            raise ValueError(
                "Tile dimensions must be positive and halo_native must be nonnegative"
            )
        self.device = torch.device(device)
        self.dtype = dtype
        self.Q1 = int(basis.modes.shape[0])
        self._basis = replace(basis, modes=basis.modes.copy())
        self._oversample = oversample
        self._sigma_g = sigma_g
        self._max_pyramid_levels = max(1, int(max_pyramid_levels))
        self._target_sums = (
            None if target_sums is None else np.array(target_sums, copy=True)
        )
        max_stride = 1 << (self._max_pyramid_levels - 1)
        # An even translation on every grid also preserves rounding at half-cell ties.
        self._phase_period = 2 * max_stride
        phase_prefix = self._phase_period - math.gcd(self.tile_size, self._phase_period)
        self._y_prefix = phase_prefix if self.H > self.tile_size else 0
        self._x_prefix = phase_prefix if self.W > self.tile_size else 0
        self._phase_pad = max(psf_half + 8, 24)
        self._base_pad = self._align_padding(
            max(self.halo + psf_half + 8, math.ceil(8 * max_stride / oversample))
        )
        self._kernel_updated = False
        shape = (
            min(self.H, self.tile_size) + self._y_prefix,
            min(self.W, self.tile_size) + self._x_prefix,
        )
        self._template = self._make_tile_op(*shape, self._base_pad)
        self._base_ops = {shape: self._template}

    def _align_padding(self, pad: int) -> int:
        return pad + (self._phase_pad - pad) % self._phase_period

    def _make_tile_op(self, height: int, width: int, pad: int) -> FreeFormFFTF6:
        op = FreeFormFFTF6(
            basis=self._basis,
            H=height,
            W=width,
            oversample=self._oversample,
            sigma_g=self._sigma_g,
            pad_native=pad,
            max_pyramid_levels=self._max_pyramid_levels,
            target_sums=self._target_sums,
            device=self.device,
            dtype=self.dtype,
        )
        if self._kernel_updated:
            op.update_h0(self._template.h_k[0], project_gauge=False)
        return op

    def _tiles_for_scene(self, pos_xy: torch.Tensor, cov_2x2: torch.Tensor):
        levels = self._template._assign_pyramid_levels(cov_2x2)
        reach = torch.full_like(pos_xy[:, 0], self.halo)
        for level, stride in enumerate(self._template.strides):
            idx = torch.nonzero(levels == level, as_tuple=False).squeeze(-1)
            radius = self._template._stencil_radii(cov_2x2[idx], stride)
            # The stencil centre can round by half a cell.
            cells_per_pixel = 2 * self._oversample
            span = ((2 * radius + 1) * stride + cells_per_pixel - 1) // cells_per_pixel
            reach[idx] = (
                (span + self._template.compact_half_nat)
                .clamp_min(self.halo)
                .to(reach.dtype)
            )

        # Reuse the last expanded FFT within a call without retaining a grid
        # for every distinct stencil size in the scene.
        expanded_ops: dict[tuple[int, int, int], FreeFormFFTF6] = {}
        for y0 in range(0, self.H, self.tile_size):
            y1 = min(self.H, y0 + self.tile_size)
            for x0 in range(0, self.W, self.tile_size):
                x1 = min(self.W, x0 + self.tile_size)
                mask = (
                    (pos_xy[:, 0] + reach >= x0)
                    & (pos_xy[:, 0] - reach <= x1 - 1)
                    & (pos_xy[:, 1] + reach >= y0)
                    & (pos_xy[:, 1] - reach <= y1 - 1)
                )
                idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                # The source centre is at most reach outside the owned pixels
                # and the response extends reach farther. A period >= width
                # + 2 * reach excludes periodic copies from the owned pixels.
                pad = self._align_padding(
                    max(self._base_pad, int(reach[idx].max().item()))
                )
                dy = y0 % self._phase_period
                dx = x0 % self._phase_period
                shape = (y1 - y0 + self._y_prefix, x1 - x0 + self._x_prefix)
                if pad == self._base_pad:
                    op = self._base_ops.get(shape)
                    if op is None:
                        op = self._make_tile_op(*shape, pad)
                        self._base_ops[shape] = op
                else:
                    key = (*shape, pad)
                    op = expanded_ops.get(key)
                    if op is None:
                        expanded_ops.clear()
                        op = self._make_tile_op(*shape, pad)
                        expanded_ops[key] = op
                origin = pos_xy.new_tensor((x0 - dx, y0 - dy))
                owned = (slice(y0, y1), slice(x0, x1))
                crop = (slice(dy, dy + y1 - y0), slice(dx, dx + x1 - x0))
                padding = (dx, self._x_prefix - dx, dy, self._y_prefix - dy)
                yield owned, crop, padding, op, idx, pos_xy[idx] - origin

    def forward(
        self, pos_xy: torch.Tensor, cov_2x2: torch.Tensor, S_nq: torch.Tensor
    ) -> torch.Tensor:
        out = torch.zeros((self.H, self.W), device=self.device, dtype=self.dtype)
        for owned, crop, _, op, idx, local_pos in self._tiles_for_scene(
            pos_xy, cov_2x2
        ):
            out[owned] = op.forward(local_pos, cov_2x2[idx], S_nq[idx])[crop]
        return out

    def transpose(
        self, pos_xy: torch.Tensor, cov_2x2: torch.Tensor, img_hw: torch.Tensor
    ) -> torch.Tensor:
        grad_S = torch.zeros(
            (pos_xy.shape[0], self.Q1), device=self.device, dtype=self.dtype
        )
        for owned, _, padding, op, idx, local_pos in self._tiles_for_scene(
            pos_xy, cov_2x2
        ):
            tile_img = torch.nn.functional.pad(img_hw[owned], padding)
            grad_S[idx] += op.transpose(local_pos, cov_2x2[idx], tile_img)
        return grad_S

    def transpose_with_coords(
        self,
        pos_xy: torch.Tensor,
        cov_2x2: torch.Tensor,
        S_nq: torch.Tensor,
        img_hw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact tiled algebraic transpose + analytic pos/cov gradients (bounded GPU VRAM)."""
        N = pos_xy.shape[0]
        grad_S = torch.zeros((N, self.Q1), device=self.device, dtype=self.dtype)
        grad_pos = torch.zeros((N, 2), device=self.device, dtype=self.dtype)
        grad_cov = torch.zeros((N, 2, 2), device=self.device, dtype=self.dtype)
        for owned, _, padding, op, idx, local_pos in self._tiles_for_scene(
            pos_xy, cov_2x2
        ):
            tile_img = torch.nn.functional.pad(img_hw[owned], padding)
            gs, gp, gc = op.transpose_with_coords(
                local_pos, cov_2x2[idx], S_nq[idx], tile_img
            )
            grad_S[idx] += gs
            grad_pos[idx] += gp
            grad_cov[idx] += gc
        return grad_S, grad_pos, grad_cov

    @property
    def h_k(self) -> torch.Tensor:
        return self._template.h_k

    def kernel_grad_h0(
        self,
        pos_xy: torch.Tensor,
        cov_2x2: torch.Tensor,
        S_n0: torch.Tensor,
        img_hw: torch.Tensor,
    ) -> torch.Tensor:
        """Exact tiled gradient of <M(S; h_0), img_hw> w.r.t. compact oversampled kernel h_k[0]."""
        grad_h0 = torch.zeros_like(self.h_k[0])
        for owned, _, padding, op, idx, local_pos in self._tiles_for_scene(
            pos_xy, cov_2x2
        ):
            tile_img = torch.nn.functional.pad(img_hw[owned], padding)
            grad_h0.add_(
                op.kernel_grad_h0(local_pos, cov_2x2[idx], S_n0[idx], tile_img)
            )
        return grad_h0

    def update_h0(self, new_h0: torch.Tensor, project_gauge: bool = True) -> None:
        """Update compact kernel h_k[0] consistently across all unique tile operators."""
        self._template.update_h0(new_h0, project_gauge=project_gauge)
        self._kernel_updated = True
        for op in self._base_ops.values():
            if op is not self._template:
                op.update_h0(self._template.h_k[0], project_gauge=False)


def split_kernel_core_wing(
    basis: OpticalPSFBasis, r_inner_pix: float = 7.0, r_outer_pix: float = 11.0
) -> tuple[OpticalPSFBasis, OpticalPSFBasis]:
    """Split an optical PSF basis cleanly into a compact core (r <= r_outer) and smooth wing.

    Smooth C1 radial partition of unity w(r) + (1 - w(r)) == 1 preserves exact total flux:
    sum(K_0^core) + sum(K_0^wing) == 1, and sum(K_q^core) + sum(K_q^wing) == 0.
    """
    osamp = basis.oversample
    Q1, M, _ = basis.modes.shape
    c = M // 2
    ax = (np.arange(M, dtype=np.float64) - c) / osamp
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    rr = np.hypot(xx, yy)
    t = np.clip((rr - r_inner_pix) / max(r_outer_pix - r_inner_pix, 1e-9), 0.0, 1.0)
    w = 1.0 - t * t * (3.0 - 2.0 * t)  # 1 inside r_inner, 0 outside r_outer

    # Crop core to tight box around r_outer_pix
    h_core = min(c, int(math.ceil(r_outer_pix * osamp)) + 2 * osamp)
    core_full = basis.modes * w[None, :, :]
    wing_full = basis.modes * (1.0 - w[None, :, :])
    core_crop = core_full[
        :, c - h_core : c + h_core + 1, c - h_core : c + h_core + 1
    ].copy()

    core_basis = OpticalPSFBasis(
        modes=core_crop,
        oversample=osamp,
        pixel_integrated=basis.pixel_integrated,
        cutoff_cyc_per_pix=basis.cutoff_cyc_per_pix,
        name=basis.name + "_core",
    )
    wing_basis = OpticalPSFBasis(
        modes=wing_full,
        oversample=osamp,
        pixel_integrated=basis.pixel_integrated,
        cutoff_cyc_per_pix=None,
        name=basis.name + "_wing",
    )
    return core_basis, wing_basis


class CoreWingFFTF6:
    """Section 2.13 option (c): compact core at O=3 + smooth extended wing at native O=1.

    Note on DC flux split: because K_0 = K_0^core + K_0^wing has fraction f_core = sum(K_0^core)
    and f_wing = 1 - f_core, we preserve exact sub-pixel flux conservation by keeping the exact
    unnormalized DC share in each part so their sum is identically 1.0 across all sub-pixel phases!
    """

    def __init__(
        self,
        basis: OpticalPSFBasis,
        H: int,
        W: int,
        r_inner_pix: float = 7.0,
        r_outer_pix: float = 11.0,
        core_oversample: int = 3,
        sigma_g: float = 0.95,
        core_tile_size: int | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        core_b, wing_b = split_kernel_core_wing(basis, r_inner_pix, r_outer_pix)
        # Preserve each component's true flux share (f_core + f_wing == 1.0)
        in_norm = float(basis.oversample**2) if basis.pixel_integrated else 1.0
        self.core_shares = core_b.modes.sum(axis=(1, 2)) / in_norm
        self.wing_shares = wing_b.modes.sum(axis=(1, 2)) / in_norm

        # Build core operator (optionally tiled with small halo!) and native-grid wing operator
        if core_tile_size is not None and core_tile_size < max(H, W):
            self.core_op: FreeFormFFTF6 | TiledFreeFormFFTF6 = TiledFreeFormFFTF6(
                basis=core_b,
                H=H,
                W=W,
                tile_size=core_tile_size,
                halo_native=int(math.ceil(r_outer_pix)) + 10,
                oversample=core_oversample,
                sigma_g=sigma_g,
                target_sums=self.core_shares,
                device=device,
                dtype=dtype,
            )
        else:
            self.core_op = FreeFormFFTF6(
                basis=core_b,
                H=H,
                W=W,
                oversample=core_oversample,
                sigma_g=sigma_g,
                pad_native=int(math.ceil(r_outer_pix)) + 10,
                target_sums=self.core_shares,
                device=device,
                dtype=dtype,
            )

        self.wing_op = FreeFormFFTF6(
            basis=wing_b,
            H=H,
            W=W,
            oversample=1,
            sigma_g=sigma_g,
            target_sums=self.wing_shares,
            device=device,
            dtype=dtype,
        )

    def forward(
        self, pos_xy: torch.Tensor, cov_2x2: torch.Tensor, S_nq: torch.Tensor
    ) -> torch.Tensor:
        return self.core_op.forward(pos_xy, cov_2x2, S_nq) + self.wing_op.forward(
            pos_xy, cov_2x2, S_nq
        )

    def transpose(
        self, pos_xy: torch.Tensor, cov_2x2: torch.Tensor, img_hw: torch.Tensor
    ) -> torch.Tensor:
        return self.core_op.transpose(pos_xy, cov_2x2, img_hw) + self.wing_op.transpose(
            pos_xy, cov_2x2, img_hw
        )
