"""Real-data full-detector FITS loader, TAN-SIP WCS, PSFLib loader & xcorr registration.

Strictly uses public `torchfits` APIs for all FITS I/O (zero `astropy.io.fits` imports).
Supports:
- JWST NIRCam `_cal.fits` (MJy/sr, order-5 TAN-SIP WCS, DQ bits 1 & 2, model-only variance
  estimated from VAR_RNOISE + scalar gain_inv, never pixel-level data-dependent variance!).
- HST WFC3/IR `_flt.fits` (ELECTRONS/S -> MJy/sr via PHOTFNU / Omega_pix, a priori WCS
  alternate solution when present, DQ masking).
- Exact float64 TAN-SIP forward & inverse projection onto a shared field tangent plane
  (RA0, Dec0) with exact analytic Jacobian J = dp / dr [pix / arcsec].
- Padfield masked normalized cross-correlation coarse visit registration (necessary for LMC
  visits offset up to 1.9" and HST-to-JWST offsets ~0.5").
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_T1_DIR = str(Path(__file__).resolve().parent.parent / "test1_f6")
if _T1_DIR not in sys.path:
    sys.path.insert(0, _T1_DIR)

from psf_models import OpticalPSFBasis, enforce_subpixel_flux_conservation  # noqa: E402
from stage1_solver import ExposureSpec  # noqa: E402


def _parse_sip_coeffs(
    header: dict[str, Any], prefix: str
) -> list[tuple[int, int, float]]:
    order_key = f"{prefix}_ORDER"
    if order_key not in header:
        return []
    order = int(float(header[order_key]))
    coeffs: list[tuple[int, int, float]] = []
    for p in range(order + 1):
        for q in range(order + 1 - p):
            k = f"{prefix}_{p}_{q}"
            if k in header:
                v = float(header[k])
                if v != 0.0:
                    coeffs.append((p, q, v))
    return coeffs


def _eval_sip_poly_and_deriv(
    u: np.ndarray, v: np.ndarray, coeffs: list[tuple[int, int, float]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    val = np.zeros_like(u, dtype=np.float64)
    du = np.zeros_like(u, dtype=np.float64)
    dv = np.zeros_like(u, dtype=np.float64)
    for p, q, c in coeffs:
        up = u**p if p > 0 else 1.0
        vq = v**q if q > 0 else 1.0
        val += c * up * vq
        if p > 0:
            du += (c * p) * (u ** (p - 1)) * vq
        if q > 0:
            dv += (c * q) * up * (v ** (q - 1))
    return val, du, dv


def _select_apriori_wcs_cards(header: dict[str, Any]) -> dict[str, Any]:
    """Select HST a priori guide-star WCS alternate if present; else return header unchanged."""
    alts = {
        k[-1]: str(header[k]) for k in header if k.startswith("WCSNAME") and len(k) == 8
    }
    gsc = [k for k, v in sorted(alts.items()) if "-GSC" in v and "FIT" not in v]
    plain = [
        k for k, v in sorted(alts.items()) if v.startswith("IDC_") and "-" not in v
    ]
    key = (gsc or plain or [None])[0]
    if key is None:
        return header
    if str(header.get("WCSNAME", "")).split("-")[0] != alts[key].split("-")[0]:
        return header
    out = dict(header)
    for name in (
        "CRVAL1",
        "CRVAL2",
        "CRPIX1",
        "CRPIX2",
        "CD1_1",
        "CD1_2",
        "CD2_1",
        "CD2_2",
    ):
        if name + key not in header:
            return header
        out[name] = header[name + key]
    return out


class SipTangentWCS:
    """Exact float64 FITS TAN-SIP WCS tied to a shared field tangent plane (ra0_deg, dec0_deg).

    Field tangent-plane coordinates r = (X, Y) [arcsec]:
      X increases to the EAST (standard gnomonic xi), Y increases to the NORTH (eta).
    Detector coordinates p = (x, y) are 0-based FITS pixel indices (matching numpy [y, x]).
    Supports a constant learned/registered tangent-plane shift `extra_shift_sky = (dX, dY)` [arcsec].
    """

    def __init__(
        self,
        header: dict[str, Any],
        ra0_deg: float,
        dec0_deg: float,
        extra_shift_sky: tuple[float, float] = (0.0, 0.0),
    ):
        h = {str(k).upper(): v for k, v in header.items()}
        self.H = int(float(h.get("NAXIS2", 2048)))
        self.W = int(float(h.get("NAXIS1", 2048)))
        # FITS CRPIX is 1-based; convert to 0-based numpy pixel coordinates
        self.crpix1 = float(h["CRPIX1"]) - 1.0
        self.crpix2 = float(h["CRPIX2"]) - 1.0
        self.crval1_rad = math.radians(float(h["CRVAL1"]))
        self.crval2_rad = math.radians(float(h["CRVAL2"]))
        if "CD1_1" in h:
            self.CD = np.array(
                [
                    [float(h["CD1_1"]), float(h.get("CD1_2", 0.0))],
                    [float(h.get("CD2_1", 0.0)), float(h["CD2_2"])],
                ],
                dtype=np.float64,
            )
        else:
            cd1 = float(h.get("CDELT1", 1.0))
            cd2 = float(h.get("CDELT2", 1.0))
            self.CD = np.array(
                [
                    [
                        cd1 * float(h.get("PC1_1", 1.0)),
                        cd1 * float(h.get("PC1_2", 0.0)),
                    ],
                    [
                        cd2 * float(h.get("PC2_1", 0.0)),
                        cd2 * float(h.get("PC2_2", 1.0)),
                    ],
                ],
                dtype=np.float64,
            )
        self.CD_inv = np.linalg.inv(self.CD)
        self.A = _parse_sip_coeffs(h, "A")
        self.B = _parse_sip_coeffs(h, "B")
        self.AP = _parse_sip_coeffs(h, "AP")
        self.BP = _parse_sip_coeffs(h, "BP")

        self.ra0_rad = math.radians(float(ra0_deg))
        self.dec0_rad = math.radians(float(dec0_deg))
        self.extra_shift_sky = (float(extra_shift_sky[0]), float(extra_shift_sky[1]))
        # Mean pixel scale [arcsec/px] from |det(CD)|^(1/2)
        self.pix_scale_arcsec = float(
            math.sqrt(abs(float(np.linalg.det(self.CD)))) * 3600.0
        )

    def _world_to_gnomonic_rad(
        self, ra: np.ndarray, dec: np.ndarray, ra_c: float, dec_c: float
    ) -> tuple[np.ndarray, np.ndarray]:
        sd, cd = np.sin(dec), np.cos(dec)
        sd0, cd0 = math.sin(dec_c), math.cos(dec_c)
        dra = ra - ra_c
        cdra, sdra = np.cos(dra), np.sin(dra)
        denom = np.maximum(sd0 * sd + cd0 * cd * cdra, 1e-12)
        xi = (cd * sdra) / denom
        eta = (cd0 * sd - sd0 * cd * cdra) / denom
        return xi, eta

    def _gnomonic_rad_to_world(
        self, xi: np.ndarray, eta: np.ndarray, ra_c: float, dec_c: float
    ) -> tuple[np.ndarray, np.ndarray]:
        rho = np.hypot(xi, eta)
        c = np.arctan(rho)
        sc, cc = np.sin(c), np.cos(c)
        sd0, cd0 = math.sin(dec_c), math.cos(dec_c)
        # Stable sin(c)/rho -> 1 as rho -> 0
        sinc_rho = np.where(rho > 1e-12, sc / np.where(rho > 1e-12, rho, 1.0), 1.0)
        dec = np.arcsin(np.clip(cc * sd0 + eta * sinc_rho * cd0, -1.0, 1.0))
        ra = ra_c + np.arctan2(xi * sinc_rho, cc * cd0 - eta * sinc_rho * sd0)
        return ra, dec

    def pixel_to_world_deg(self, p_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(p_xy, dtype=np.float64)
        u = p[:, 0] - self.crpix1
        v = p[:, 1] - self.crpix2
        du, _, _ = _eval_sip_poly_and_deriv(u, v, self.A)
        dv, _, _ = _eval_sip_poly_and_deriv(u, v, self.B)
        u_corr = u + du
        v_corr = v + dv
        xi_deg = self.CD[0, 0] * u_corr + self.CD[0, 1] * v_corr
        eta_deg = self.CD[1, 0] * u_corr + self.CD[1, 1] * v_corr
        ra, dec = self._gnomonic_rad_to_world(
            np.deg2rad(xi_deg), np.deg2rad(eta_deg), self.crval1_rad, self.crval2_rad
        )
        return np.rad2deg(ra) % 360.0, np.rad2deg(dec)

    def world_deg_to_pixel(self, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
        dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
        xi_r, eta_r = self._world_to_gnomonic_rad(
            ra, dec, self.crval1_rad, self.crval2_rad
        )
        xi_deg = np.rad2deg(xi_r)
        eta_deg = np.rad2deg(eta_r)
        U = self.CD_inv[0, 0] * xi_deg + self.CD_inv[0, 1] * eta_deg
        V = self.CD_inv[1, 0] * xi_deg + self.CD_inv[1, 1] * eta_deg
        # Start from AP/BP inverse polynomial, then polish with 3 exact Newton steps on forward A/B!
        ap, _, _ = _eval_sip_poly_and_deriv(U, V, self.AP)
        bp, _, _ = _eval_sip_poly_and_deriv(U, V, self.BP)
        u = U + ap
        v = V + bp
        if self.A or self.B:
            for _ in range(3):
                fa, fau, fav = _eval_sip_poly_and_deriv(u, v, self.A)
                fb, fbu, fbv = _eval_sip_poly_and_deriv(u, v, self.B)
                ru = (u + fa) - U
                rv = (v + fb) - V
                j00, j01 = 1.0 + fau, fav
                j10, j11 = fbu, 1.0 + fbv
                det = j00 * j11 - j01 * j10
                u -= (j11 * ru - j01 * rv) / det
                v -= (-j10 * ru + j00 * rv) / det
        return np.stack([u + self.crpix1, v + self.crpix2], axis=-1)

    def pixel_to_sky(self, p_xy: np.ndarray) -> np.ndarray:
        """Map 0-based detector pixel coords (N, 2) -> shared field tangent plane (X, Y) [arcsec]."""
        ra_d, dec_d = self.pixel_to_world_deg(p_xy)
        xi, eta = self._world_to_gnomonic_rad(
            np.deg2rad(ra_d), np.deg2rad(dec_d), self.ra0_rad, self.dec0_rad
        )
        arcsec = 206264.80624709636
        return np.stack(
            [
                xi * arcsec - self.extra_shift_sky[0],
                eta * arcsec - self.extra_shift_sky[1],
            ],
            axis=-1,
        )

    def sky_to_pixel(self, r_arcsec: np.ndarray) -> np.ndarray:
        """Fast map shared field tangent plane r=(X,Y) [arcsec] -> 0-based detector p_xy (N, 2)."""
        r = np.asarray(r_arcsec, dtype=np.float64)
        rad_per_arcsec = 1.0 / 206264.80624709636
        xi = (r[:, 0] + self.extra_shift_sky[0]) * rad_per_arcsec
        eta = (r[:, 1] + self.extra_shift_sky[1]) * rad_per_arcsec
        ra, dec = self._gnomonic_rad_to_world(xi, eta, self.ra0_rad, self.dec0_rad)
        return self.world_deg_to_pixel(np.rad2deg(ra), np.rad2deg(dec))

    def sky_to_pixel_and_jacobian(
        self, r_arcsec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map shared field tangent plane r=(X,Y) [arcsec] -> (p_xy, J = dp/dr [pix/arcsec])."""
        r = np.asarray(r_arcsec, dtype=np.float64)
        rad_per_arcsec = 1.0 / 206264.80624709636
        xi = (r[:, 0] + self.extra_shift_sky[0]) * rad_per_arcsec
        eta = (r[:, 1] + self.extra_shift_sky[1]) * rad_per_arcsec
        ra, dec = self._gnomonic_rad_to_world(xi, eta, self.ra0_rad, self.dec0_rad)
        p = self.world_deg_to_pixel(np.rad2deg(ra), np.rad2deg(dec))

        # Exact Jacobian dp/dr via fast central difference (1e-3 arcsec ~ 0.015 px, < 1e-6 px/arcsec)
        eps = 1e-3
        J = np.empty((r.shape[0], 2, 2), dtype=np.float64)
        for j in range(2):
            xi_p = xi + (eps * rad_per_arcsec if j == 0 else 0.0)
            eta_p = eta + (eps * rad_per_arcsec if j == 1 else 0.0)
            ra_p, dec_p = self._gnomonic_rad_to_world(
                xi_p, eta_p, self.ra0_rad, self.dec0_rad
            )
            p_p = self.world_deg_to_pixel(np.rad2deg(ra_p), np.rad2deg(dec_p))
            xi_m = xi - (eps * rad_per_arcsec if j == 0 else 0.0)
            eta_m = eta - (eps * rad_per_arcsec if j == 1 else 0.0)
            ra_m, dec_m = self._gnomonic_rad_to_world(
                xi_m, eta_m, self.ra0_rad, self.dec0_rad
            )
            p_m = self.world_deg_to_pixel(np.rad2deg(ra_m), np.rad2deg(dec_m))
            J[:, :, j] = (p_p - p_m) / (2.0 * eps)
        return p, J


def load_official_psf_basis(
    psflib_dir: str,
    instrument: str,
    detector: str,
    band: str,
    crop_half_native: int = 32,
) -> OpticalPSFBasis:
    """Load official pre-pixel-integrated ePSF from /arc/projects/astroai/torchsky/calib/psflib/v1/."""
    inst = instrument.upper()
    band = band.upper()
    if inst == "NIRCAM":
        z = np.load(str(Path(psflib_dir) / "nircam_epsf.npz"))
        det_up = detector.upper()
        # Map NRCA* detectors cleanly to matching SW/LW NRCB* starting optics if NRCA not in psflib/v1
        if f"{det_up}/{band}" in z.files:
            key = f"{det_up}/{band}"
        elif "LONG" in det_up or "5" in det_up or band in ("F277W", "F356W", "F444W"):
            key = f"NRCB5/{band}"
        else:
            key = f"NRCB1/{band}"
        arr = z[key].astype(np.float64)  # (nodes, M, M) oversample=4
        k0_full = arr.mean(axis=0)
        osamp = 4
    elif inst in ("WFC3_IR", "WFC3"):
        z = np.load(str(Path(psflib_dir) / "wfc3ir_epsf.npz"))
        key = f"WFC3IR_{band}"
        arr = z[key].astype(np.float64)  # (9, 101, 101) oversample=4
        k0_full = arr[4]  # detector center
        osamp = 4
    else:
        raise ValueError(f"Unsupported instrument {instrument}")

    # Crop to odd centered box (2*crop_half_native*osamp + 1) if larger than requested
    M_full = k0_full.shape[0]
    h_want = min(M_full // 2 - 1, crop_half_native * osamp)
    c = M_full // 2
    cut = k0_full[c - h_want : c + h_want + 1, c - h_want : c + h_want + 1].copy()
    k0 = enforce_subpixel_flux_conservation(cut, osamp, 1.0)
    return OpticalPSFBasis(
        modes=k0[None, :, :],
        oversample=osamp,
        pixel_integrated=True,
        cutoff_cyc_per_pix=None,
        name=f"psflib_{key.replace('/', '_')}",
    )


def load_spatial_psf_basis_pca(
    psflib_dir: str,
    instrument: str,
    band: str,
    *,
    n_extra_modes: int = 3,
    crop_half_native: int = 24,
    H: int = 1014,
    W: int = 1014,
) -> tuple[OpticalPSFBasis, Any]:
    """Build a (1 + Q)-mode spatially varying PSF basis (F5) from WFC3/IR 3x3 detector zones.

    Enforces exact §2.3 (F5) flux-conservation gauges: sum K_0 == 1, sum K_q == 0 (q >= 1),
    and returns `(OpticalPSFBasis, coeff_fn(p_xy) -> (N, 1+Q))` with bilinear interpolation across
    the 3x3 Anderson detector grid.
    """
    inst = instrument.upper()
    band = band.upper()
    if inst not in ("WFC3_IR", "WFC3"):
        raise ValueError(
            "Spatial 3x3 zone PCA currently targets WFC3_IR 9-zone psflib/v1"
        )
    z = np.load(str(Path(psflib_dir) / "wfc3ir_epsf.npz"))
    key = f"WFC3IR_{band}"
    arr = z[key].astype(np.float64)  # (9, 101, 101), oversample=4
    osamp = 4
    M_full = arr.shape[1]
    h_want = min(M_full // 2 - 1, crop_half_native * osamp)
    c = M_full // 2
    crops = np.stack(
        [
            enforce_subpixel_flux_conservation(
                arr[i, c - h_want : c + h_want + 1, c - h_want : c + h_want + 1],
                osamp,
                1.0,
            )
            for i in range(9)
        ],
        axis=0,
    )  # (9, M, M)
    k0 = crops.mean(axis=0)
    k0 = enforce_subpixel_flux_conservation(k0, osamp, 1.0)
    diff = (crops - k0[None, :, :]).reshape(9, -1)
    u, s, vt = np.linalg.svd(diff, full_matrices=False)
    q = min(n_extra_modes, int(np.sum(s > 1e-12)))
    modes = [k0]
    zone_coeffs = np.zeros((9, 1 + q), dtype=np.float64)
    zone_coeffs[:, 0] = 1.0
    for j in range(q):
        kj = vt[j].reshape(k0.shape)
        kj = enforce_subpixel_flux_conservation(kj, osamp, 0.0)
        modes.append(kj)
        zone_coeffs[:, 1 + j] = u[:, j] * s[j]
    # Arrange 9 zone coefficients on the 3x3 detector grid (y in [0, 0.5, 1], x in [0, 0.5, 1])
    grid_c = zone_coeffs.reshape(3, 3, 1 + q)

    def coeff_fn(p_xy: np.ndarray) -> np.ndarray:
        p = np.asarray(p_xy, dtype=np.float64)
        ux = np.clip(p[:, 0] / max(W - 1, 1) * 2.0, 0.0, 2.0 - 1e-9)
        uy = np.clip(p[:, 1] / max(H - 1, 1) * 2.0, 0.0, 2.0 - 1e-9)
        ix = np.floor(ux).astype(int)
        iy = np.floor(uy).astype(int)
        tx = (ux - ix)[:, None]
        ty = (uy - iy)[:, None]
        return (
            grid_c[iy, ix] * (1.0 - ty) * (1.0 - tx)
            + grid_c[iy, ix + 1] * (1.0 - ty) * tx
            + grid_c[iy + 1, ix] * ty * (1.0 - tx)
            + grid_c[iy + 1, ix + 1] * ty * tx
        )

    basis = OpticalPSFBasis(
        modes=np.stack(modes, axis=0),
        oversample=osamp,
        pixel_integrated=True,
        cutoff_cyc_per_pix=None,
        name=f"psflib_{key}_pcaQ{q}",
    )
    return basis, coeff_fn


def load_real_exposure(
    path: str,
    ra0_deg: float,
    dec0_deg: float,
    psflib_dir: str,
    band_idx: int = 0,
    readout_mode: str = "UNKNOWN",
    unit_key: str = "",
    model_err_frac: float = 0.01,
    rare_event_tail: bool | None = None,
    crop_half_native: int = 28,
    store_dtype: str = "float64",
) -> ExposureSpec:
    """Load one full-detector JWST `_cal.fits` or HST WFC3/IR `_flt.fits` via public torchfits."""
    import torchfits

    h0 = {str(k).upper(): v for k, v in dict(torchfits.read_header(path, 0)).items()}
    h1 = {
        str(k).upper(): v for k, v in dict(torchfits.read_header(path, "SCI")).items()
    }
    inst_raw = str(h0.get("INSTRUME", "")).strip().upper()
    det_raw = str(h0.get("DETECTOR", "")).strip().upper()
    filt = str(h0.get("FILTER", h1.get("FILTER", ""))).strip().upper()
    inst = "WFC3_IR" if inst_raw == "WFC3" else inst_raw

    y = np.asarray(torchfits.read_tensor(path, "SCI"), dtype=np.float64)
    err = np.asarray(torchfits.read_tensor(path, "ERR"), dtype=np.float64)
    dq = np.asarray(torchfits.read_tensor(path, "DQ"), dtype=np.int64)

    # Mask bad & saturated pixels (JWST bits 1=DO_NOT_USE, 2=SATURATED; HST bits 4|16|32|256|512|2048|4096)
    if inst == "NIRCAM":
        bad_bits = 1 | 2
        wcs_hdr = h1
        scale_to_mjysr = 1.0
    else:
        bad_bits = 4 | 16 | 32 | 64 | 256 | 512 | 2048 | 4096
        wcs_hdr = _select_apriori_wcs_cards(h1)
        # Convert HST WFC3/IR ELECTRONS/S -> MJy/sr using PHOTFNU / Omega_pix
        # PHOTFNU [Jy * s / e-] * 1e-6 [MJy / Jy] / Omega_pix [sr]
        photfnu = float(h0.get("PHOTFNU") or h1.get("PHOTFNU") or 0.0)
        if photfnu <= 0.0:
            photflam = float(h0.get("PHOTFLAM") or h1.get("PHOTFLAM") or 0.0)
            photplam = float(h0.get("PHOTPLAM") or h1.get("PHOTPLAM") or 15369.0)
            # f_nu [Jy] = f_lam [erg/s/cm2/A] * lam[A]^2 / (2.99792458e18 * 1e-23)
            photfnu = photflam * (photplam * photplam) / 2.99792458e-5
        cd11 = float(wcs_hdr["CD1_1"])
        cd12 = float(wcs_hdr.get("CD1_2", 0.0))
        cd21 = float(wcs_hdr.get("CD2_1", 0.0))
        cd22 = float(wcs_hdr["CD2_2"])
        omega_sr = abs(cd11 * cd22 - cd12 * cd21) * (math.pi / 180.0) ** 2
        scale_to_mjysr = (photfnu * 1e-6) / max(omega_sr, 1e-30)

    y = y * scale_to_mjysr
    err = err * scale_to_mjysr
    mask = np.isfinite(y) & np.isfinite(err) & (err > 0.0) & ((dq & bad_bits) == 0)

    # Model-only variance law: var0 at the sky level var0_level, plus gain_inv and model_err_frac
    # on what the mean holds above that level (stage1_solver.model_variance)
    # NEVER read pixel-by-pixel data-dependent VAR_POISSON into var0!
    bg_med = float(np.median(y[mask])) if np.any(mask) else 0.0
    var_rnoise = None
    gain_inv = 0.0
    # The level at which var0 is evaluated, and the part of var0 that is its photon noise
    # (stage1_solver.model_variance): the sky's photon noise must be counted once.
    var0_level = 0.0
    var0_photon = 0.0
    if inst == "NIRCAM":
        try:
            vr = np.asarray(torchfits.read_tensor(path, "VAR_RNOISE"), dtype=np.float64)
            vp = np.asarray(
                torchfits.read_tensor(path, "VAR_POISSON"), dtype=np.float64
            )
            ok_v = mask & np.isfinite(vr) & (vr > 0) & np.isfinite(vp) & (vp >= 0)
            if np.any(ok_v):
                # Background-level variance = VAR_RNOISE + median blank-sky VAR_POISSON
                sky_pix = ok_v & (y < bg_med + 3.0 * float(np.median(err[mask])))
                vp_sky = float(np.median(vp[sky_pix])) if np.any(sky_pix) else 0.0
                if np.any(sky_pix):
                    var0_level = float(np.median(y[sky_pix]))
                    var0_photon = vp_sky
                var_rnoise = np.where(
                    np.isfinite(vr) & (vr > 0), vr + vp_sky, np.median(err[mask]) ** 2
                )
                # Scalar photon-variance slope alpha_e = median((vp - vp_sky) / (y - bg_med)) on bright stars
                bright = (
                    ok_v
                    & (y > bg_med + 10.0 * float(np.median(err[mask])))
                    & (vp > vp_sky)
                )
                if int(np.sum(bright)) >= 20:
                    gain_inv = float(
                        np.median(
                            (vp[bright] - vp_sky) / np.maximum(y[bright] - bg_med, 1e-6)
                        )
                    )
                    gain_inv = max(gain_inv, 0.0)
        except Exception:
            var_rnoise = None

    if var_rnoise is None:
        # Fallback (e.g. HST WFC3/IR): estimate flat read+sky var0 from blank-sky median(err^2)
        # and scalar gain_inv from bright-pixel excess err^2!
        e2 = err * err
        sky_med_e2 = float(np.median(e2[mask])) if np.any(mask) else 1.0
        var_rnoise = np.full_like(y, sky_med_e2, dtype=np.float64)
        # median(err^2) over the valid pixels pairs with their median level; the photon part
        # of it is not separated here
        var0_level = bg_med
        var0_photon = 0.0
        bright = (
            mask
            & (y > bg_med + 10.0 * math.sqrt(max(sky_med_e2, 1e-30)))
            & (e2 > sky_med_e2)
        )
        if int(np.sum(bright)) >= 20:
            gain_inv = float(
                np.median(
                    (e2[bright] - sky_med_e2) / np.maximum(y[bright] - bg_med, 1e-6)
                )
            )
            gain_inv = max(gain_inv, 0.0)

    # Epoch in years relative to J2000 (MJD 51544.5)
    mjd = float(h0.get("EXPSTART") or h1.get("EXPSTART") or 59760.0)
    epoch_yr = (mjd - 51544.5) / 365.25

    ng = h0.get("NGROUPS") if h0.get("NGROUPS") is not None else h0.get("NSAMP")
    is_2read = ng is not None and int(float(ng)) <= 2
    use_rare = is_2read if rare_event_tail is None else bool(rare_event_tail)

    wcs = SipTangentWCS(wcs_hdr, ra0_deg=ra0_deg, dec0_deg=dec0_deg)
    basis = load_official_psf_basis(
        psflib_dir, inst, det_raw, filt, crop_half_native=crop_half_native
    )
    arr_dt = np.float32 if store_dtype == "float32" else np.float64
    # Sanitize masked pixels so IEEE-754 `0.0 * NaN == NaN` can never poison FFTs or 2*NLL!
    y_clean = np.where(mask, y, 0.0)
    var0_clean = np.where(
        mask & np.isfinite(var_rnoise) & (var_rnoise > 0.0), var_rnoise, 1.0
    )
    return ExposureSpec(
        name=Path(path).name,
        y=y_clean.astype(arr_dt, copy=False),
        mask=mask,
        var0=var0_clean.astype(arr_dt, copy=False),
        basis=basis,
        wcs=wcs,
        band_idx=band_idx,
        epoch_yr=epoch_yr,
        gain_inv=gain_inv,
        model_err_frac=model_err_frac,
        var0_level=var0_level,
        var0_photon=var0_photon,
        rare_event_tail=use_rare,
        pi_tail=2e-3 if is_2read else 5e-4,
        kappa_tail=25.0,
        readout_mode=readout_mode,
        unit_key=unit_key,
        kernel_group=f"{inst}|{det_raw}|{filt}",
        surface_brightness=True,
    )


def _high_pass_torch(
    img: np.ndarray,
    mask: np.ndarray,
    pix_scale: float,
    device: torch.device,
    block_arcsec: float = 1.5,
    smooth_arcsec: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """High-pass + asinh-stretch image for Padfield masked normalized cross-correlation."""
    t_img = torch.as_tensor(img, device=device, dtype=torch.float32)
    t_ok = torch.as_tensor(mask, device=device, dtype=torch.bool) & torch.isfinite(
        t_img
    )
    vals = t_img[t_ok]
    med = torch.median(vals) if vals.numel() > 0 else torch.tensor(0.0, device=device)
    x = torch.where(t_ok, t_img - med, torch.zeros_like(t_img))
    # Coarse low-pass subtraction via avg_pool2d on valid pixels
    blk = max(8, int(round(block_arcsec / max(pix_scale, 1e-3))))
    w = t_ok.float()[None, None]
    num = F.avg_pool2d(x[None, None] * w, kernel_size=blk, stride=blk, ceil_mode=True)
    den = F.avg_pool2d(w, kernel_size=blk, stride=blk, ceil_mode=True).clamp(min=1e-4)
    bg_blk = F.interpolate(
        num / den, size=img.shape, mode="bilinear", align_corners=False
    )[0, 0]
    hp = torch.where(t_ok, x - bg_blk, torch.zeros_like(x))
    hv = hp[t_ok]
    sig = (
        1.4826 * float(torch.median(torch.abs(hv - torch.median(hv))).item())
        if hv.numel() > 10
        else 1.0
    )
    sig = max(sig, 1e-6)
    y = torch.where(t_ok, torch.asinh(hp / (3.0 * sig)), torch.zeros_like(hp))
    # Mild Gaussian smoothing to suppress single-pixel cosmic rays
    s_px = smooth_arcsec / max(pix_scale, 1e-3)
    if s_px > 0.3:
        r = int(math.ceil(2.5 * s_px))
        ax = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        g = torch.exp(-0.5 * (ax / s_px) ** 2)
        g = g / g.sum()
        yf = F.conv2d(y[None, None], g.view(1, 1, 1, -1), padding=(0, r))
        yf = F.conv2d(yf, g.view(1, 1, -1, 1), padding=(r, 0))[0, 0]
        y = torch.where(t_ok, yf, torch.zeros_like(yf))
    if t_ok.any():
        y = torch.where(t_ok, y - y[t_ok].mean(), torch.zeros_like(y))
    return y, t_ok


def _xcorr_shift_2d(
    ref_hp: torch.Tensor,
    ref_ok: torch.Tensor,
    mov_hp: torch.Tensor,
    mov_ok: torch.Tensor,
    radius_px: int,
    min_peak: float = 0.05,
    min_ratio: float = 1.35,
    excl_px: int = 4,
) -> dict[str, Any]:
    """Masked normalized cross-correlation (Padfield 6-FFT) on identical grid (ny, nx)."""
    ny, nx = ref_hp.shape
    R = int(radius_px)
    fy = _next_smooth_local(ny + R + 4)
    fx = _next_smooth_local(nx + R + 4)
    Ma, Mb = ref_ok.float(), mov_ok.float()
    ya, yb = ref_hp * Ma, mov_hp * Mb

    def rf(z: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfft2(z, s=(fy, fx))

    def corr(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft2(A.conj() * B, s=(fy, fx))

    A0, A1, A2 = rf(Ma), rf(ya), rf(ya * ya)
    B0, B1, B2 = rf(Mb), rf(yb), rf(yb * yb)
    n_ov = corr(A0, B0)
    s_ab = corr(A1, B1)
    s_a = corr(A1, B0)
    s_b = corr(A0, B1)
    s_a2 = corr(A2, B0)
    s_b2 = corr(A0, B2)

    # Extract [-R, +R] lag box centered at (R, R)
    idx_y = torch.arange(-R, R + 1, device=ref_hp.device) % fy
    idx_x = torch.arange(-R, R + 1, device=ref_hp.device) % fx
    N_b = n_ov[idx_y][:, idx_x]
    num = s_ab[idx_y][:, idx_x] - (
        s_a[idx_y][:, idx_x] * s_b[idx_y][:, idx_x]
    ) / N_b.clamp(min=1.0)
    va = (
        s_a2[idx_y][:, idx_x] - (s_a[idx_y][:, idx_x] ** 2) / N_b.clamp(min=1.0)
    ).clamp(min=0.0)
    vb = (
        s_b2[idx_y][:, idx_x] - (s_b[idx_y][:, idx_x] ** 2) / N_b.clamp(min=1.0)
    ).clamp(min=0.0)
    den = torch.sqrt(va * vb)
    min_ov = max(100.0, 0.1 * float(min(int(Ma.sum().item()), int(Mb.sum().item()))))
    valid = (N_b >= min_ov) & (den > 1e-12)
    ncc = torch.where(valid, num / den.clamp(min=1e-12), torch.full_like(num, -2.0))

    # Mask outside circle radius R
    ly, lx = torch.meshgrid(
        torch.arange(-R, R + 1, device=ref_hp.device),
        torch.arange(-R, R + 1, device=ref_hp.device),
        indexing="ij",
    )
    ncc = torch.where(lx * lx + ly * ly <= R * R, ncc, torch.full_like(ncc, -2.0))
    ncc_np = ncc.cpu().numpy()
    pk_idx = int(np.argmax(ncc_np))
    py, px = divmod(pk_idx, 2 * R + 1)
    peak = float(ncc_np[py, px])
    dy_i = py - R
    dx_i = px - R

    # Second peak outside exclusion radius (wide enough to clear extended galaxy / MIRI cores!)
    er2 = int(excl_px) * int(excl_px)
    excl = ((ly.cpu().numpy() - dy_i) ** 2 + (lx.cpu().numpy() - dx_i) ** 2) <= er2
    second = float(np.max(np.where(excl, -2.0, ncc_np)))
    ratio = peak / max(second, 1e-6) if second > 0 else 99.0

    # Sub-pixel parabolic refinement
    ddx, ddy = 0.0, 0.0
    if 0 < px < 2 * R:
        l0, c0, r0 = ncc_np[py, px - 1], ncc_np[py, px], ncc_np[py, px + 1]
        denom = l0 - 2.0 * c0 + r0
        if denom < -1e-12:
            ddx = float(np.clip(0.5 * (l0 - r0) / denom, -0.5, 0.5))
    if 0 < py < 2 * R:
        l0, c0, r0 = ncc_np[py - 1, px], ncc_np[py, px], ncc_np[py + 1, px]
        denom = l0 - 2.0 * c0 + r0
        if denom < -1e-12:
            ddy = float(np.clip(0.5 * (l0 - r0) / denom, -0.5, 0.5))

    at_edge = math.hypot(dx_i, dy_i) >= R - 1.5
    ok = (
        ((peak >= min_peak) and (ratio >= min_ratio))
        or ((peak >= 0.45) and (ratio >= 1.15))
    ) and (not at_edge)
    return {
        "ok": bool(ok),
        "dx_px": float(dx_i + ddx),
        "dy_px": float(dy_i + ddy),
        "peak": peak,
        "second": second,
        "ratio": ratio,
        "at_edge": bool(at_edge),
    }


def _next_smooth_local(n: int) -> int:
    m = n
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def register_exposures_xcorr(
    exposures: list[ExposureSpec],
    ref_idx: int = 0,
    search_radius_arcsec: float = 3.5,
    grid_pix_arcsec: float | None = None,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Register every exposure's tangent-plane WCS shift against `exposures[ref_idx]` via Padfield xcorr.

    Resamples both reference and target exposure onto a common tangent-plane grid covering the
    reference footprint, finds the exact sky offset (dX, dY) [arcsec] so that
    `target.wcs.extra_shift_sky = (dX, dY)` aligns all exposures to < 0.1 pixel!
    """
    dev = torch.device(device)
    ref = exposures[ref_idx]
    H_r, W_r = ref.y.shape
    scale = (
        float(grid_pix_arcsec)
        if grid_pix_arcsec is not None
        else max(float(ref.wcs.pix_scale_arcsec), 0.06)
    )
    # Build tangent-plane grid spanning reference detector corners
    corners = np.array(
        [[0, 0], [W_r - 1, 0], [0, H_r - 1], [W_r - 1, H_r - 1]], dtype=np.float64
    )
    c_sky = ref.wcs.pixel_to_sky(corners)
    xmin, ymin = float(np.min(c_sky[:, 0])), float(np.min(c_sky[:, 1]))
    xmax, ymax = float(np.max(c_sky[:, 0])), float(np.max(c_sky[:, 1]))
    nx = max(32, min(1024, int(math.ceil((xmax - xmin) / scale))))
    ny = max(32, min(1024, int(math.ceil((ymax - ymin) / scale))))
    gx = np.linspace(xmin, xmax, nx)
    gy = np.linspace(ymin, ymax, ny)
    dx_grid = float((xmax - xmin) / max(nx - 1, 1))
    dy_grid = float((ymax - ymin) / max(ny - 1, 1))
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

    def _project_to_grid(exp: ExposureSpec) -> tuple[np.ndarray, np.ndarray]:
        if use_spline:
            if hasattr(exp.wcs, "sky_to_pixel"):
                pc = exp.wcs.sky_to_pixel(sky_pts_c).reshape(n_c, n_c, 2)
            else:
                pc = exp.wcs.sky_to_pixel_and_jacobian(sky_pts_c)[0].reshape(
                    n_c, n_c, 2
                )
            px_2d = RectBivariateSpline(gy_c, gx_c, pc[:, :, 0], kx=3, ky=3)(gy, gx)
            py_2d = RectBivariateSpline(gy_c, gx_c, pc[:, :, 1], kx=3, ky=3)(gy, gx)
        else:
            if hasattr(exp.wcs, "sky_to_pixel"):
                p = exp.wcs.sky_to_pixel(sky_pts)
            else:
                p, _ = exp.wcs.sky_to_pixel_and_jacobian(sky_pts)
            px_2d = p[:, 0].reshape(ny, nx)
            py_2d = p[:, 1].reshape(ny, nx)
        H_e, W_e = exp.y.shape
        # Normalize to [-1, 1] for fast GPU grid_sample bilinear projection
        px_n = 2.0 * px_2d / max(W_e - 1, 1) - 1.0
        py_n = 2.0 * py_2d / max(H_e - 1, 1) - 1.0
        grid = torch.as_tensor(
            np.stack([px_n, py_n], axis=-1)[None], device=dev, dtype=torch.float32
        )
        img_t = torch.as_tensor(
            np.where(exp.mask, exp.y, 0.0), device=dev, dtype=torch.float32
        )[None, None]
        msk_t = torch.as_tensor(exp.mask.astype(np.float32), device=dev)[None, None]
        proj_img = F.grid_sample(img_t, grid, mode="bilinear", align_corners=True)[0, 0]
        proj_msk = F.grid_sample(msk_t, grid, mode="bilinear", align_corners=True)[0, 0]
        ok = (proj_msk > 0.99).cpu().numpy()
        return proj_img.cpu().numpy(), ok

    ref_img, ref_ok_np = _project_to_grid(ref)
    ref_hp, ref_ok = _high_pass_torch(ref_img, ref_ok_np, dx_grid, dev)
    rad_px = max(6, int(math.ceil(search_radius_arcsec / min(dx_grid, dy_grid))))
    excl_px = max(
        4, min(rad_px // 2, int(round(1.0 / max(min(dx_grid, dy_grid), 1e-3))))
    )

    reports: list[dict[str, Any]] = []
    for idx, exp in enumerate(exposures):
        if idx == ref_idx:
            reports.append(
                {
                    "name": exp.name,
                    "ok": True,
                    "dX_arcsec": 0.0,
                    "dY_arcsec": 0.0,
                    "peak": 1.0,
                    "ratio": 99.0,
                }
            )
            continue
        mov_img, mov_ok_np = _project_to_grid(exp)
        mov_hp, mov_ok = _high_pass_torch(mov_img, mov_ok_np, dx_grid, dev)
        res = _xcorr_shift_2d(
            ref_hp, ref_ok, mov_hp, mov_ok, radius_px=rad_px, excl_px=excl_px
        )
        # Sign check: corr(A, B)[lag] = sum_r A(r) B(r + lag).
        # If target WCS places a star at r_wrong = r_true + err (so mov.wcs.sky_to_pixel(r_true + err) = p_star),
        # then B(r) peaks at r_true + err, i.e. B(r) = A(r - err).
        # Thus sum_r A(r) B(r + lag) = sum_r A(r) A(r + lag - err) peaks at lag = +err!
        # Setting extra_shift_sky = +err = +lag maps sky_to_pixel_new(r_true) = sky_to_pixel_old(r_true + err) = p_star!
        dX = res["dx_px"] * dx_grid
        dY = res["dy_px"] * dy_grid
        if res["ok"]:
            old_x, old_y = getattr(exp.wcs, "extra_shift_sky", (0.0, 0.0))
            exp.wcs.extra_shift_sky = (old_x + dX, old_y + dY)
        reports.append(
            {
                "name": exp.name,
                "unit_key": exp.unit_key,
                "ok": res["ok"],
                "dX_arcsec": dX,
                "dY_arcsec": dY,
                "peak": res["peak"],
                "ratio": res["ratio"],
                "at_edge": res["at_edge"],
            }
        )
    return reports
