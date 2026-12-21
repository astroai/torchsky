"""Test-bed PSF models and non-affine detector WCS for Test 1 (onesky.md §2.4, §11.1).

Provides:
- Exact analytic Gaussian optical PSF (cross-check against closed-form erf pixel integral).
- Realistic JWST NIRCam hex-pupil diffraction optical PSF basis (18-segment hexagonal
  aperture + 3 secondary support struts + Zernike field variation modes K_0..K_Q),
  strictly band-limited at the physical optical cutoff f_c = (D / lambda) * theta_pix.
- Ground Moffat optical PSF and pre-pixel-integrated effective PSF helpers (WFC3/IR, SPHEREx).
- Non-affine SIP-like detector WCS with exact analytic Jacobian D'_e = dD_e/dr.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class OpticalPSFBasis:
    """Oversampled PSF basis K_0..K_Q on a square (Q+1, M, M) grid.

    Attributes:
        modes: float64 array (Q+1, M, M). Center sample is at index (M // 2, M // 2).
            For pixel_integrated=False: optical-only PSF normalized so sum(K_0) == 1
            and sum(K_q) == 0 for q >= 1.
            For pixel_integrated=True: effective PSF already convolved with the native
            detector pixel box (e.g. Anderson STDPSF, SPHEREx 441-zone ePSF, psflib/v1),
            normalized so every sub-pixel decimation phase sums to 1 (q=0) or 0 (q>=1).
        oversample: integer oversampling factor O (grid spacing = 1 / O native pixels).
        pixel_integrated: whether `modes` already includes native pixel box integration.
        cutoff_cyc_per_pix: optional optical bandlimit in cycles/native pixel (None if not strictly bandlimited).
        name: human-readable identifier.
    """

    modes: np.ndarray
    oversample: int
    pixel_integrated: bool
    cutoff_cyc_per_pix: float | None
    name: str


def enforce_subpixel_flux_conservation(
    epsf: np.ndarray, oversample: int, target_sum: float
) -> np.ndarray:
    """Enforce exact sum == target_sum on every (O x O) decimated native-pixel phase.

    For a pre-pixel-integrated ePSF sampled at pitch 1/O, the discrete sum over native pixels
    is independent of sub-pixel shift iff every phase (phi_y, phi_x) in {0..O-1}^2 has the
    same sum `target_sum`. This adjusts only the mean of each phase cleanly (zero change
    when the ePSF was built with an exact O-sample pixel box).
    """
    out = np.array(epsf, dtype=np.float64, copy=True)
    osamp = int(oversample)
    if target_sum != 0.0:
        # Scale each phase multiplicatively when non-negative/positive sum, preserving positivity
        for py in range(osamp):
            for px in range(osamp):
                sub = out[py::osamp, px::osamp]
                s = float(sub.sum())
                if abs(s) > 1e-15:
                    sub *= target_sum / s
    else:
        # Zero-sum mode q >= 1: subtract tiny phase-wise residual proportional to |sub|
        for py in range(osamp):
            for px in range(osamp):
                sub = out[py::osamp, px::osamp]
                s = float(sub.sum())
                w = np.abs(sub)
                ws = float(w.sum())
                if ws > 1e-15:
                    sub -= s * (w / ws)
    return out


def make_gaussian_optical_psf(
    sigma_pix: float,
    oversample: int = 8,
    half_native: int = 8,
    with_modes: bool = False,
) -> OpticalPSFBasis:
    """Analytic isotropic Gaussian optical PSF (before pixel box integration).

    With oversample=8 and sigma_pix >= 0.30, aliasing is < 1e-13.
    If with_modes=True, adds Q=2 zero-sum optical shape modes (defocus / radial Laplacian
    and astigmatism / quadrupole) for multi-mode testing.
    """
    osamp = int(oversample)
    M = 2 * half_native * osamp + 1
    c = M // 2
    ax = (np.arange(M, dtype=np.float64) - c) / osamp
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    r2 = xx * xx + yy * yy
    s2 = float(sigma_pix) ** 2
    k0 = np.exp(-0.5 * r2 / s2)
    k0 /= k0.sum()
    if not with_modes:
        modes = k0[None, :, :]
    else:
        # Mode 1: radial breathing (second derivative / size change), zero sum
        k1 = (r2 / s2 - 2.0) * k0
        k1 -= k1.sum() * k0
        k1 /= np.abs(k1).sum()
        # Mode 2: astigmatism (x^2 - y^2), zero sum
        k2 = ((xx * xx - yy * yy) / s2) * k0
        k2 -= k2.sum() * k0
        k2 /= np.abs(k2).sum()
        modes = np.stack([k0, k1, k2], axis=0)
    return OpticalPSFBasis(
        modes=modes,
        oversample=osamp,
        pixel_integrated=False,
        cutoff_cyc_per_pix=None,
        name=f"gauss_opt_s{sigma_pix:.2f}_O{osamp}",
    )


def _hex_mask(u: np.ndarray, v: np.ndarray, flat_to_flat: float) -> np.ndarray:
    """Regular hexagon centered at (0,0) with flat-to-flat distance `flat_to_flat`."""
    r_in = 0.5 * flat_to_flat
    au = np.abs(u)
    av = np.abs(v)
    return (av <= r_in) & (0.5 * av + 0.5 * math.sqrt(3.0) * au <= r_in)


def _jwst_pupil(u: np.ndarray, v: np.ndarray, diameter_m: float = 6.5) -> np.ndarray:
    """Physically faithful 18-segment JWST hexagonal primary + 3 secondary support struts."""
    seg_f2f = diameter_m / 5.0  # 1.3 m flat-to-flat per segment (5 rings across 6.5 m)
    # Segment centers in hex axial coordinates (q, r) with 1 <= max(|q|,|r|,|q+r|) <= 2
    pitch = seg_f2f * 1.005  # tiny inter-segment gap
    pupil = np.zeros_like(u, dtype=np.float64)
    for q in range(-2, 3):
        for r in range(-2, 3):
            s = -q - r
            ring = max(abs(q), abs(r), abs(s))
            if ring == 0 or ring > 2:
                continue
            cx = pitch * (math.sqrt(3.0) * 0.5 * q)
            cy = pitch * (r + 0.5 * q)
            # Rotate segment centers 30 deg so flat edges align like JWST V2/V3
            pupil = np.maximum(pupil, _hex_mask(u - cx, v - cy, seg_f2f * 0.985))
    # 3 secondary mirror support struts: one vertical (+y) and two at +-120 deg (-30 deg from horizontal)
    strut_w = 0.08  # meters
    for ang_deg in (90.0, 210.0, 330.0):
        th = math.radians(ang_deg)
        along = u * math.cos(th) + v * math.sin(th)
        perp = -u * math.sin(th) + v * math.cos(th)
        strut = (along >= 0.0) & (np.abs(perp) <= 0.5 * strut_w)
        pupil[strut] = 0.0
    return pupil


def make_nircam_synthetic_optical_psf(
    band: str = "F090W",
    oversample: int = 4,
    half_native: int = 32,
    n_zernike_modes: int = 4,
    pupil_grid: int = 512,
) -> OpticalPSFBasis:
    """Band-limited JWST NIRCam optical PSF basis from exact Fraunhoffer hex-pupil FFT.

    Produces K_0 (nominal PSF) plus Q=n_zernike_modes zero-sum spatial-variation modes
    built by finite differences of low-order Zernike aberrations (defocus, astigmatism 0/45,
    coma x) on the JWST segmented pupil, matching realistic focal-plane PSF variation.
    Strictly optical-only (no pixel box); band-limited at f_c = (D/lambda)*theta_pix.
    """
    specs = {
        "F090W": (0.90e-6, 0.031),  # cutoff ~ 1.086 cyc/pix (strongly undersampled!)
        "F150W": (1.50e-6, 0.031),  # cutoff ~ 0.652 cyc/pix
        "F200W": (1.99e-6, 0.031),  # cutoff ~ 0.491 cyc/pix
        "F277W": (2.77e-6, 0.063),  # cutoff ~ 0.718 cyc/pix (LW undersampled)
        "F444W": (4.42e-6, 0.063),  # cutoff ~ 0.450 cyc/pix
    }
    if band not in specs:
        raise ValueError(f"Unsupported band {band}; choose from {sorted(specs)}")
    lam_m, pix_arcsec = specs[band]
    D = 6.5  # meters
    osamp = int(oversample)
    pix_rad = pix_arcsec / 206264.80624709636
    # Physical optical cutoff in cycles per native pixel: f_c = (D / lam) * pix_rad
    f_cut = (D / lam_m) * pix_rad
    # In Fraunhoffer FFT of size N_p, image pitch is d_theta = lam / (N_p * du).
    # We need d_theta = pix_rad / osamp  =>  du = osamp * lam / (N_p * pix_rad).
    # Pupil extent L_u = N_p * du = osamp * lam / pix_rad = osamp * D / f_cut.
    # Requires L_u > 2 * D (i.e. osamp > 2 * f_cut) so optical MTF fits strictly inside Nyquist!
    if osamp <= 2.0 * f_cut:
        raise ValueError(
            f"oversample={osamp} is too small for band {band} (2*f_cut={2 * f_cut:.3f})"
        )
    N_p = int(pupil_grid)
    L_u = osamp * lam_m / pix_rad
    du = L_u / N_p
    coords = (np.arange(N_p, dtype=np.float64) - N_p // 2) * du
    uu, vv = np.meshgrid(coords, coords, indexing="ij")
    amp = _jwst_pupil(uu, vv, diameter_m=D)
    rho = np.hypot(uu, vv) / (0.5 * D)
    phi = np.arctan2(vv, uu)

    # Low-order Zernike phase polynomials on the pupil (radians RMS ~ 0.25 rad)
    zernikes = [
        2.0 * rho**2 - 1.0,  # defocus
        (rho**2) * np.cos(2.0 * phi),  # astigmatism 0
        (rho**2) * np.sin(2.0 * phi),  # astigmatism 45
        (3.0 * rho**3 - 2.0 * rho) * np.cos(phi),  # coma x
        (3.0 * rho**3 - 2.0 * rho) * np.sin(phi),  # coma y
    ]

    def _psf_from_phase(phase_rad: np.ndarray) -> np.ndarray:
        field = amp * np.exp(1j * phase_rad)
        img = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field)))) ** 2
        # Extract centered odd M x M cutout (M = 2 * half_native * osamp + 1)
        M = 2 * half_native * osamp + 1
        c = N_p // 2
        h = M // 2
        cut = img[c - h : c + h + 1, c - h : c + h + 1].copy()
        cut /= cut.sum()
        return cut

    # Nominal small wavefront error (realistic ~60 nm RMS WFE)
    base_phase = 0.15 * zernikes[0] + 0.08 * zernikes[1] - 0.06 * zernikes[3]
    k0 = _psf_from_phase(base_phase)
    modes = [k0]
    eps = 0.20
    for j in range(min(n_zernike_modes, len(zernikes))):
        kp = _psf_from_phase(base_phase + eps * zernikes[j])
        km = _psf_from_phase(base_phase - eps * zernikes[j])
        dq = 0.5 * (kp - km) / eps
        # Exact zero sum
        dq -= dq.sum() * k0
        modes.append(dq)
    return OpticalPSFBasis(
        modes=np.stack(modes, axis=0),
        oversample=osamp,
        pixel_integrated=False,
        cutoff_cyc_per_pix=f_cut,
        name=f"nircam_hex_{band}_O{osamp}",
    )


def make_ground_moffat_psf(
    fwhm_pix: float = 3.5,
    beta: float = 2.5,
    oversample: int = 3,
    half_native: int = 24,
) -> OpticalPSFBasis:
    """Ground-based seeing Moffat optical PSF with Q=2 elliptic/size variation modes."""
    osamp = int(oversample)
    M = 2 * half_native * osamp + 1
    c = M // 2
    ax = (np.arange(M, dtype=np.float64) - c) / osamp
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    r2 = xx * xx + yy * yy
    alpha = (0.5 * fwhm_pix) / math.sqrt(2.0 ** (1.0 / beta) - 1.0)
    k0 = (1.0 + r2 / (alpha * alpha)) ** (-beta)
    k0 /= k0.sum()
    # Breathing mode & ellipticity mode (zero sum)
    k1 = (1.0 + r2 / ((1.05 * alpha) ** 2)) ** (-beta)
    k1 = k1 / k1.sum() - k0
    k2 = (1.0 + ((xx * 1.05) ** 2 + (yy / 1.05) ** 2) / (alpha * alpha)) ** (-beta)
    k2 = k2 / k2.sum() - k0
    return OpticalPSFBasis(
        modes=np.stack([k0, k1, k2], axis=0),
        oversample=osamp,
        pixel_integrated=False,
        cutoff_cyc_per_pix=None,
        name=f"ground_moffat_fwhm{fwhm_pix:.1f}_b{beta:.1f}_O{osamp}",
    )


def optical_to_effective_psf(basis: OpticalPSFBasis) -> OpticalPSFBasis:
    """Convert an optical-only PSF basis to an exact pixel-integrated ePSF on the same grid.

    Useful to test the pre-pixel-integrated (SPHEREx / WFC3-STDPSF) code path against
    the optical-only exact Fourier reference.
    """
    if basis.pixel_integrated:
        return basis
    osamp = basis.oversample
    Q1, M, _ = basis.modes.shape
    # Pad cleanly to avoid wraparound during exact sinc box convolution, and expand output by 1 native pixel
    # on each side so the +-0.5 px box-convolution tails are not clipped.
    pad = 4 * osamp
    L = M + 2 * pad
    L = ((L + osamp - 1) // osamp) * osamp
    M_out = M + 2 * osamp
    c_out = M_out // 2
    fy = np.fft.fftfreq(L, d=1.0 / osamp)
    fx = np.fft.fftfreq(L, d=1.0 / osamp)
    box_ft = np.sinc(fy)[:, None] * np.sinc(fx)[None, :]
    out = np.empty((Q1, M_out, M_out), dtype=np.float64)
    c_in = M // 2
    for q in range(Q1):
        buf = np.zeros((L, L), dtype=np.float64)
        # Place center at (0, 0) via roll so phase is zero-centered
        buf[:M, :M] = basis.modes[q]
        buf = np.roll(np.roll(buf, -c_in, axis=0), -c_in, axis=1)
        conv = np.fft.ifft2(np.fft.fft2(buf) * box_ft).real
        conv = np.roll(np.roll(conv, c_out, axis=0), c_out, axis=1)
        # Scale by osamp^2 for ALL modes (including q >= 1) so each decimated phase is in native pixel units
        cut = conv[:M_out, :M_out] * float(osamp * osamp)
        out[q] = enforce_subpixel_flux_conservation(cut, osamp, 1.0 if q == 0 else 0.0)
    return OpticalPSFBasis(
        modes=out,
        oversample=osamp,
        pixel_integrated=True,
        cutoff_cyc_per_pix=basis.cutoff_cyc_per_pix,
        name=basis.name + "_epsf",
    )


@dataclass
class NonAffineWCS:
    """Synthetic realistic NIRCam-like non-affine SIP polynomial distortion model.

    Maps sky tangent offsets r = (x_sky, y_sky) [arcsec] -> detector pixels p = (x, y)
    on a detector of size (H, W) with ~2% smooth cubic/quadratic distortion and scale
    variation across the detector, plus exact analytic Jacobian D'_e = dp / dr.
    """

    H: int = 2048
    W: int = 2048
    pix_scale_arcsec: float = 0.031
    rot_rad: float = 0.25
    # Quadratic & cubic distortion coefficients in normalized [-1, 1] detector coords
    c20: float = 0.008
    c11: float = -0.006
    c02: float = 0.005
    c30: float = 0.004
    c03: float = -0.003

    def sky_to_pixel_and_jacobian(
        self, r_arcsec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map r_arcsec (N, 2) -> p_pix (N, 2) and Jacobian J = dp/dr (N, 2, 2) [pix / arcsec]."""
        r = np.asarray(r_arcsec, dtype=np.float64)
        inv_s = 1.0 / self.pix_scale_arcsec
        cr, sr = math.cos(self.rot_rad), math.sin(self.rot_rad)
        # Linear tangent -> normalized [-1, 1] detector coordinates u, v
        L = np.array([[cr * inv_s, -sr * inv_s], [sr * inv_s, cr * inv_s]])
        dp_lin = r @ L.T  # pixel offset from detector center
        half_w = 0.5 * self.W
        half_h = 0.5 * self.H
        u = dp_lin[:, 0] / half_w
        v = dp_lin[:, 1] / half_h

        du_nl = self.c20 * u * u + self.c11 * u * v + self.c30 * u * u * u
        dv_nl = self.c02 * v * v - self.c11 * u * v + self.c03 * v * v * v

        px = half_w * (1.0 + u + du_nl)
        py = half_h * (1.0 + v + dv_nl)
        p = np.stack([px, py], axis=-1)

        # Exact Jacobian dp/d(dp_lin) @ L
        dpx_du = half_w * (
            1.0 + 2.0 * self.c20 * u + self.c11 * v + 3.0 * self.c30 * u * u
        )
        dpx_dv = half_w * (self.c11 * u)
        dpy_du = half_h * (-self.c11 * v)
        dpy_dv = half_h * (
            1.0 + 2.0 * self.c02 * v - self.c11 * u + 3.0 * self.c03 * v * v
        )

        J_nl = np.empty((r.shape[0], 2, 2), dtype=np.float64)
        J_nl[:, 0, 0] = dpx_du / half_w
        J_nl[:, 0, 1] = dpx_dv / half_h
        J_nl[:, 1, 0] = dpy_du / half_w
        J_nl[:, 1, 1] = dpy_dv / half_h
        J = J_nl @ L[None, :, :]
        return p, J

    def pixel_solid_angle_ratio(self, r_arcsec: np.ndarray) -> np.ndarray:
        """Relative pixel solid angle |det(dp/dr)|^-1 / pix_scale^2 (1.0 at center)."""
        _, J = self.sky_to_pixel_and_jacobian(r_arcsec)
        detJ = np.abs(J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0])
        return (1.0 / detJ) / (self.pix_scale_arcsec**2)
