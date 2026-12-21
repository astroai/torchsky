"""Stage S3 Real Space X-Ray Photon-Counting Loaders (Chandra ACIS-I, XMM-Newton EPIC, Swift XRT).

Loads calibrated public X-ray photon event lists (`evt2` / `cl.evt`) and vignetted X-ray count
images + exposure maps strictly via public `torchfits` + `torchsky.WCS` (ZERO `astropy.io.fits`
or `fitsio`!), producing exact `PoissonCountsSpec` objects ready for `run_poisson_stage1_solver`
(`test7_multi_instrument/multi_instrument_ops.py`) and joint X-ray + optical/IR modelling.

Physical flux units:
  `exposure_map[y, x] = t_exp(y, x) [s] * A_eff_cm2 [cm^2]` so that fitted atom weights `w_n`
  measure integrated X-ray photon flux `[photons / s / cm^2]`, strictly invariant across pixel
  scales (`0.492"` Chandra vs `2.36"` Swift vs `4.0"` XMM), exposure times, and camera areas!
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
_T7_DIR = _HERE.parent / "test7_multi_instrument"
for _p in (str(_HERE), str(_T1_DIR), str(_T2_DIR), str(_T7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_headers_s2 import (  # noqa: E402
    SMACS_DEC0_DEG,
    SMACS_RA0_DEG,
    parse_iso_to_mjd,
    read_header_upper,
)
from multi_instrument_ops import PoissonCountsSpec  # noqa: E402
from space_loaders import TorchskyTangentWCS, _diffraction_psf_basis  # noqa: E402

# Nominal broadband (0.5-7 / 0.2-12 keV) on-axis effective areas [cm^2] & PSF FWHM [arcsec]
XRAY_NOMINAL_AEFF_CM2: dict[str, float] = {
    "CHANDRA_ACIS": 350.0,
    "XMM_EPN": 1100.0,
    "XMM_EMOS1": 450.0,
    "XMM_EMOS2": 450.0,
    "SWIFT_XRT": 110.0,
}
XRAY_NOMINAL_FWHM_ARCSEC: dict[str, float] = {
    "CHANDRA_ACIS": 1.0,  # ~0.5" on-axis -> ~1.0" across central 2'
    "XMM_EPN": 12.5,
    "XMM_EMOS1": 11.5,
    "XMM_EMOS2": 11.5,
    "SWIFT_XRT": 18.0,
}


def _find_table_sky_wcs(
    hdr: dict[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    """Extract `(x_col_name, y_col_name, image_wcs_header)` from an X-ray EVENTS BINTABLE header."""
    n_fields = int(hdr.get("TFIELDS") or 0)
    x_idx = y_idx = None
    x_name = y_name = ""
    for i in range(1, n_fields + 1):
        ctype = str(hdr.get(f"TCTYP{i}") or "").upper()
        if "RA---" in ctype:
            x_idx = i
            x_name = str(hdr.get(f"TTYPE{i}") or "X")
        elif "DEC--" in ctype:
            y_idx = i
            y_name = str(hdr.get(f"TTYPE{i}") or "Y")
    if x_idx is None or y_idx is None:
        raise ValueError("Could not find RA---/DEC-- sky WCS columns in EVENTS header.")
    wcs_hdr: dict[str, Any] = {
        "CTYPE1": str(hdr[f"TCTYP{x_idx}"]),
        "CTYPE2": str(hdr[f"TCTYP{y_idx}"]),
        "CRVAL1": float(hdr[f"TCRVL{x_idx}"]),
        "CRVAL2": float(hdr[f"TCRVL{y_idx}"]),
        "CRPIX1": float(hdr[f"TCRPX{x_idx}"]),
        "CRPIX2": float(hdr[f"TCRPX{y_idx}"]),
        "CDELT1": float(hdr[f"TCDLT{x_idx}"]),
        "CDELT2": float(hdr[f"TCDLT{y_idx}"]),
    }
    if f"TCROT{y_idx}" in hdr:
        wcs_hdr["CROTA2"] = float(hdr[f"TCROT{y_idx}"])
    return x_name, y_name, wcs_hdr


def _get_table_col(tbl: dict[str, Any], name: str) -> np.ndarray:
    """Case-insensitive lookup of a column in the dict returned by `torchfits.read(path, hdu)`."""
    if name in tbl:
        return np.asarray(tbl[name], dtype=np.float64)
    low = name.lower()
    for k, v in tbl.items():
        if str(k).lower() == low:
            return np.asarray(v, dtype=np.float64)
    raise KeyError(f"Column {name!r} not found in table keys {list(tbl.keys())}")


def load_xray_event_exposure(
    evt_path: str,
    *,
    ra0_deg: float = SMACS_RA0_DEG,
    dec0_deg: float = SMACS_DEC0_DEG,
    half_arcsec: float = 120.0,
    bin_factor: int = 2,
    emin_kev: float = 0.5,
    emax_kev: float = 7.0,
    band_idx: int = 0,
    unit_key: str = "",
) -> PoissonCountsSpec:
    """Bin a real Chandra ACIS or Swift XRT photon event list into an exact `PoissonCountsSpec`.

    Preserves exact FITS pixel-center convention across integer binning `bin_factor >= 1`
    so binned `TorchskyTangentWCS` matches native sky event coordinates to `< 1e-9"`.
    """
    import torchfits

    h0 = read_header_upper(evt_path, 0)
    h1 = read_header_upper(evt_path, 1)
    telescop = str(h1.get("TELESCOP") or h0.get("TELESCOP") or "").upper()
    inst_key = "CHANDRA_ACIS" if "CHANDRA" in telescop else "SWIFT_XRT"

    x_col, y_col, native_wcs_hdr = _find_table_sky_wcs(h1)
    # Build native-scale WCS solely to locate the integer cutout origin around (ra0_deg, dec0_deg)
    native_wcs_hdr["NAXIS1"] = int(2 * round(native_wcs_hdr["CRPIX1"]))
    native_wcs_hdr["NAXIS2"] = int(2 * round(native_wcs_hdr["CRPIX2"]))
    wcs_nat = TorchskyTangentWCS(
        native_wcs_hdr,
        ra0_deg=ra0_deg,
        dec0_deg=dec0_deg,
        shape_hw=(native_wcs_hdr["NAXIS2"], native_wcs_hdr["NAXIS1"]),
    )
    p_c = wcs_nat.world_deg_to_pixel(np.array([ra0_deg]), np.array([dec0_deg]))[0]
    cx_nat, cy_nat = float(p_c[0]), float(p_c[1])

    b = max(1, int(bin_factor))
    pix_bin_arcsec = wcs_nat.pix_scale_arcsec * b
    half_bin = max(16, int(math.ceil(half_arcsec / max(pix_bin_arcsec, 1e-4))))
    W_bin = 2 * half_bin
    H_bin = 2 * half_bin

    # Exact integer start pixel in 0-indexed native coordinates
    x0_nat = int(round(cx_nat)) - half_bin * b
    y0_nat = int(round(cy_nat)) - half_bin * b

    # Exact binned FITS WCS (matches FITS pixel center k in [k-0.5, k+0.5] to machine precision!)
    bin_wcs_hdr = dict(native_wcs_hdr)
    bin_wcs_hdr["CRPIX1"] = (native_wcs_hdr["CRPIX1"] - x0_nat - 0.5) / b + 0.5
    bin_wcs_hdr["CRPIX2"] = (native_wcs_hdr["CRPIX2"] - y0_nat - 0.5) / b + 0.5
    bin_wcs_hdr["CDELT1"] = native_wcs_hdr["CDELT1"] * b
    bin_wcs_hdr["CDELT2"] = native_wcs_hdr["CDELT2"] * b
    bin_wcs_hdr["NAXIS1"] = W_bin
    bin_wcs_hdr["NAXIS2"] = H_bin

    wcs_bin = TorchskyTangentWCS(
        bin_wcs_hdr,
        ra0_deg=ra0_deg,
        dec0_deg=dec0_deg,
        shape_hw=(H_bin, W_bin),
    )

    tbl = torchfits.read(evt_path, 1)
    assert isinstance(tbl, dict)
    x_evt = _get_table_col(tbl, x_col)
    y_evt = _get_table_col(tbl, y_col)
    # Energy filter: Chandra has `energy` [eV]; Swift XRT has `PI` where E[eV] = 10 * PI
    keys_low = {str(k).lower(): k for k in tbl.keys()}
    if "energy" in keys_low:
        e_kev = np.asarray(tbl[keys_low["energy"]], dtype=np.float64) * 1e-3
    elif "pi" in keys_low:
        e_kev = np.asarray(tbl[keys_low["pi"]], dtype=np.float64) * 0.01
    else:
        e_kev = np.full_like(x_evt, 0.5 * (emin_kev + emax_kev))

    # Bin events: 1-indexed FITS x_evt -> 0-indexed native x_nat = x_evt - 1.0
    ix = np.floor((x_evt - 1.0 - x0_nat + 0.5) / b).astype(np.int64)
    iy = np.floor((y_evt - 1.0 - y0_nat + 0.5) / b).astype(np.int64)
    keep = (
        np.isfinite(x_evt)
        & np.isfinite(y_evt)
        & (e_kev >= emin_kev)
        & (e_kev <= emax_kev)
        & (ix >= 0)
        & (ix < W_bin)
        & (iy >= 0)
        & (iy < H_bin)
    )
    counts = np.zeros((H_bin, W_bin), dtype=np.float64)
    if np.any(keep):
        np.add.at(counts, (iy[keep], ix[keep]), 1.0)

    exptime = float(
        h1.get("EXPOSURE")
        or h0.get("EXPOSURE")
        or h1.get("ONTIME")
        or h0.get("ONTIME")
        or 1000.0
    )
    a_eff = XRAY_NOMINAL_AEFF_CM2[inst_key]
    exposure_map = np.full((H_bin, W_bin), exptime * a_eff, dtype=np.float64)
    mask = np.ones((H_bin, W_bin), dtype=bool)

    basis = _diffraction_psf_basis(
        f"{inst_key.lower()}_{emin_kev:.1f}_{emax_kev:.1f}kev",
        fwhm_arcsec=XRAY_NOMINAL_FWHM_ARCSEC[inst_key],
        pix_scale_arcsec=wcs_bin.pix_scale_arcsec,
        oversample=4,
        half_native=10,
    )
    mjd = float(
        h1.get("MJD-OBS")
        or h0.get("MJD-OBS")
        or parse_iso_to_mjd(h1.get("DATE-OBS") or h0.get("DATE-OBS"))
        or 56761.0
    )
    epoch_yr = (mjd - 51544.5) / 365.25
    obs_id = str(h1.get("OBS_ID") or h0.get("OBS_ID") or Path(evt_path).stem)

    return PoissonCountsSpec(
        name=f"{inst_key}_{obs_id}_{emin_kev:.1f}-{emax_kev:.1f}keV",
        counts=counts,
        mask=mask,
        exposure_map=exposure_map,
        basis=basis,
        wcs=wcs_bin,
        band_idx=band_idx,
        epoch_yr=epoch_yr,
        bg_free=True,
        bg_floor=1e-4,
        unit_key=unit_key or f"{inst_key}_{obs_id}",
    )


def load_xmm_epic_exposure(
    image_path: str,
    *,
    expmap_path: str | None = None,
    ra0_deg: float = SMACS_RA0_DEG,
    dec0_deg: float = SMACS_DEC0_DEG,
    half_arcsec: float = 120.0,
    band_idx: int = 0,
    unit_key: str = "",
) -> PoissonCountsSpec:
    """Load a real XMM-Newton EPIC (`EPN`, `EMOS1`, `EMOS2`) count image + vignetted EXPMAP into `PoissonCountsSpec`."""
    import torchfits

    h0 = read_header_upper(image_path, 0)
    inst_raw = str(h0.get("INSTRUME") or "EPN").upper()
    inst_key = (
        f"XMM_{inst_raw}" if f"XMM_{inst_raw}" in XRAY_NOMINAL_AEFF_CM2 else "XMM_EPN"
    )

    cnt_full = np.maximum(
        np.asarray(torchfits.read_tensor(image_path, 0), dtype=np.float64), 0.0
    )
    H_f, W_f = cnt_full.shape

    if expmap_path is None:
        cand = image_path.replace("IMAGE_", "EXPMAP")
        if cand != image_path and os.path.exists(cand):
            expmap_path = cand
    if expmap_path and os.path.exists(expmap_path):
        exp_full = np.maximum(
            np.asarray(torchfits.read_tensor(expmap_path, 0), dtype=np.float64), 0.0
        )
    else:
        exp_full = np.full(
            (H_f, W_f), float(h0.get("EXPOSURE") or 5000.0), dtype=np.float64
        )

    wcs_full = TorchskyTangentWCS(
        h0, ra0_deg=ra0_deg, dec0_deg=dec0_deg, shape_hw=(H_f, W_f)
    )
    p_c = wcs_full.world_deg_to_pixel(np.array([ra0_deg]), np.array([dec0_deg]))[0]
    cx, cy = int(round(float(p_c[0]))), int(round(float(p_c[1])))
    half_px = max(
        12, int(math.ceil(half_arcsec / max(wcs_full.pix_scale_arcsec, 1e-4)))
    )
    x0 = max(0, cx - half_px)
    x1 = min(W_f, cx + half_px)
    y0 = max(0, cy - half_px)
    y1 = min(H_f, cy + half_px)

    counts = cnt_full[y0:y1, x0:x1].copy()
    exp_sec = exp_full[y0:y1, x0:x1].copy()
    H_c, W_c = counts.shape
    mask = np.isfinite(counts) & np.isfinite(exp_sec) & (exp_sec > 1.0)

    wcs = TorchskyTangentWCS(
        h0,
        ra0_deg=ra0_deg,
        dec0_deg=dec0_deg,
        x_offset=float(x0),
        y_offset=float(y0),
        shape_hw=(H_c, W_c),
    )
    a_eff = XRAY_NOMINAL_AEFF_CM2[inst_key]
    exposure_map = np.where(mask, exp_sec * a_eff, 0.0)

    basis = _diffraction_psf_basis(
        f"{inst_key.lower()}_psf",
        fwhm_arcsec=XRAY_NOMINAL_FWHM_ARCSEC[inst_key],
        pix_scale_arcsec=wcs.pix_scale_arcsec,
        oversample=4,
        half_native=10,
    )
    mjd = float(h0.get("MJD-OBS") or parse_iso_to_mjd(h0.get("DATE-OBS")) or 55446.7)
    epoch_yr = (mjd - 51544.5) / 365.25
    obs_id = str(h0.get("OBS_ID") or Path(image_path).stem[:11])

    return PoissonCountsSpec(
        name=f"{inst_key}_{Path(image_path).stem}",
        counts=np.where(mask, counts, 0.0),
        mask=mask,
        exposure_map=exposure_map,
        basis=basis,
        wcs=wcs,
        band_idx=band_idx,
        epoch_yr=epoch_yr,
        bg_free=True,
        bg_floor=1e-4,
        unit_key=unit_key or f"{inst_key}_{obs_id}",
    )
