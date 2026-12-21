"""Synthetic exposures for the self-supervised track: tests and smoke runs, no real data.

A field of Gaussian sources on a flat sky level is observed by several instruments with
different pixel scales, rotations, PSF widths and a quadratic optical distortion. Each exposure
draws its pixels from the Stage One variance law at the true mean, so the completion loss and
the coadd control can be checked against known answers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ssl_geometry import ExposureMeta, ExposureView

BAND_EDGES_UM: dict[str, tuple[float, float]] = {
    "F150W": (1.331, 1.668),
    "F200W": (1.755, 2.227),
    "F277W": (2.423, 3.132),
    "F140W": (1.192, 1.600),
}


@dataclass
class SynthWCS:
    """Rotation, scale and a quadratic distortion; inverse by Newton iterations.

    pixel u = p - crpix; distorted u_d = u + a * (ux^2 - uy^2, 2 ux uy) / L;
    sky r = r_ref + s * R(theta) u_d.
    """

    H: int
    W: int
    pix_scale_arcsec: float
    rot_rad: float = 0.0
    r_ref: tuple[float, float] = (0.0, 0.0)
    distortion: float = 0.0

    def _crpix(self) -> np.ndarray:
        return np.array([0.5 * (self.W - 1), 0.5 * (self.H - 1)])

    def _R(self) -> np.ndarray:
        c, s = math.cos(self.rot_rad), math.sin(self.rot_rad)
        return np.array([[c, -s], [s, c]])

    def _L(self) -> float:
        return float(max(self.H, self.W))

    def _f(self, u: np.ndarray) -> np.ndarray:
        return np.stack([u[:, 0] ** 2 - u[:, 1] ** 2, 2.0 * u[:, 0] * u[:, 1]], axis=-1)

    def _df(self, u: np.ndarray) -> np.ndarray:
        J = np.empty((u.shape[0], 2, 2))
        J[:, 0, 0] = 2 * u[:, 0]
        J[:, 0, 1] = -2 * u[:, 1]
        J[:, 1, 0] = 2 * u[:, 1]
        J[:, 1, 1] = 2 * u[:, 0]
        return J

    def pixel_to_sky(self, p_xy: np.ndarray) -> np.ndarray:
        p = np.asarray(p_xy, dtype=np.float64).reshape(-1, 2)
        u = p - self._crpix()[None, :]
        ud = u + self.distortion * self._f(u) / self._L()
        return (
            np.asarray(self.r_ref)[None, :] + self.pix_scale_arcsec * ud @ self._R().T
        )

    def sky_to_pixel_and_jacobian(
        self, r_arcsec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r = np.asarray(r_arcsec, dtype=np.float64).reshape(-1, 2)
        R = self._R()
        ud = (r - np.asarray(self.r_ref)[None, :]) @ R / self.pix_scale_arcsec
        u = ud.copy()
        a, L = self.distortion, self._L()
        for _ in range(30):
            g = u + a * self._f(u) / L - ud
            Jg = np.eye(2)[None] + a * self._df(u) / L
            u = u - np.linalg.solve(Jg, g[..., None])[..., 0]
            if np.max(np.abs(g)) < 1e-12:
                break
        Jg = np.eye(2)[None] + a * self._df(u) / L
        # d u / d r = Jg^-1 R^T / s
        J = np.linalg.solve(Jg, np.broadcast_to(R.T / self.pix_scale_arcsec, Jg.shape))
        return u + self._crpix()[None, :], J

    def sky_to_pixel(self, r_arcsec: np.ndarray) -> np.ndarray:
        return self.sky_to_pixel_and_jacobian(r_arcsec)[0]


@dataclass
class SynthBasis:
    modes: np.ndarray
    oversample: int = 1
    pixel_integrated: bool = True
    cutoff_cyc_per_pix: float | None = None
    name: str = "synth_gauss"


def gaussian_basis(sigma_px: float, size: int = 21) -> SynthBasis:
    c = size // 2
    yy, xx = np.indices((size, size), dtype=np.float64)
    k = np.exp(-0.5 * ((yy - c) ** 2 + (xx - c) ** 2) / sigma_px**2)
    return SynthBasis(modes=(k / k.sum())[None])


@dataclass
class SynthSpec:
    """Duck-typed `ExposureSpec`: the fields the track reads."""

    name: str
    y: np.ndarray
    mask: np.ndarray
    var0: np.ndarray
    basis: Any
    wcs: Any
    epoch_yr: float = 2022.5
    gain_inv: float = 0.0
    model_err_frac: float = 0.0
    var0_level: float = 0.0
    var0_photon: float = 0.0
    unit_key: str = ""
    surface_brightness: bool = True
    truth: np.ndarray | None = None  # noise-free mean, tests only


@dataclass
class SynthField:
    """Gaussian sources on a flat level; surface brightness per band (no pixel-area factor)."""

    n_src: int = 25
    half_arcsec: float = 1.2
    sky_level: float = 0.2
    seed: int = 0
    band_gain: dict[str, float] = field(
        default_factory=lambda: {"F150W": 1.0, "F200W": 1.3, "F277W": 1.6, "F140W": 0.9}
    )

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.pos = rng.uniform(
            -self.half_arcsec, self.half_arcsec, size=(self.n_src, 2)
        )
        self.flux = rng.lognormal(mean=0.0, sigma=0.8, size=self.n_src) * 0.05
        self.size = rng.uniform(0.0, 0.08, size=self.n_src)  # intrinsic sigma, arcsec

    def mean(self, r: np.ndarray, band: str, psf_sigma_arcsec: float) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64).reshape(-1, 2)
        s2 = self.size**2 + psf_sigma_arcsec**2
        d2 = ((r[:, None, :] - self.pos[None, :, :]) ** 2).sum(-1)
        img = (
            self.flux[None, :]
            / (2 * math.pi * s2[None, :])
            * np.exp(-0.5 * d2 / s2[None, :])
        ).sum(-1)
        return self.band_gain[band] * (self.sky_level + img)


@dataclass(frozen=True)
class SynthInstrument:
    name: str
    band: str
    pix_scale: float
    size_px: int
    psf_sigma_arcsec: float
    noise_sigma: float
    gain_inv: float = 0.002


DEFAULT_INSTRUMENTS: tuple[SynthInstrument, ...] = (
    SynthInstrument("NIRCAM", "F150W", 0.031, 64, 0.025, 0.02),
    SynthInstrument("NIRCAM", "F200W", 0.031, 64, 0.030, 0.02),
    SynthInstrument("NIRCAM", "F277W", 0.063, 32, 0.045, 0.015),
    SynthInstrument("WFC3_IR", "F140W", 0.13, 16, 0.07, 0.01),
)


def make_exposure(
    fld: SynthField,
    inst: SynthInstrument,
    *,
    name: str,
    unit: str,
    split: str,
    rng: np.random.Generator,
    offset: tuple[float, float] = (0.0, 0.0),
    rot_rad: float = 0.0,
    distortion: float = 0.02,
    global_shift: tuple[float, float] = (0.0, 0.0),
    bad_frac: float = 0.01,
    epoch_yr: float = 2022.5,
) -> ExposureView:
    n = inst.size_px
    wcs = SynthWCS(
        H=n,
        W=n,
        pix_scale_arcsec=inst.pix_scale,
        rot_rad=rot_rad,
        r_ref=(offset[0] + global_shift[0], offset[1] + global_shift[1]),
        distortion=distortion,
    )
    iy, ix = np.indices((n, n))
    r = (
        wcs.pixel_to_sky(np.stack([ix.ravel(), iy.ravel()], axis=-1))
        - np.asarray(global_shift)[None, :]
    )
    mu = fld.mean(r, inst.band, inst.psf_sigma_arcsec).reshape(n, n)
    level = fld.band_gain[inst.band] * fld.sky_level
    var_rn = inst.noise_sigma**2
    var0 = np.full((n, n), var_rn + inst.gain_inv * level)
    spec = SynthSpec(
        name=name,
        y=np.zeros((n, n)),
        mask=rng.uniform(size=(n, n)) >= bad_frac,
        var0=var0,
        basis=gaussian_basis(inst.psf_sigma_arcsec / inst.pix_scale),
        wcs=wcs,
        epoch_yr=epoch_yr,
        gain_inv=inst.gain_inv,
        var0_level=level,
        var0_photon=inst.gain_inv * level,
        unit_key=unit,
        truth=mu,
    )
    V = law_variance_np(spec, mu)
    spec.y = mu + np.sqrt(V) * rng.standard_normal((n, n))
    meta = ExposureMeta(
        name=name,
        instrument=inst.name,
        band=inst.band,
        band_edges_um=BAND_EDGES_UM[inst.band],
        unit=unit,
        split=split,
    )
    return ExposureView(spec, meta)


def law_variance_np(spec: Any, mu: np.ndarray) -> np.ndarray:
    """Numpy copy of the Stage One law (for synthesis; the parity test uses the solver's)."""
    d = np.asarray(mu, dtype=np.float64) - spec.var0_level
    up = np.maximum(d, 0.0)
    V = spec.var0 + spec.gain_inv * up + spec.model_err_frac**2 * up * up
    if spec.var0_level > 0 and spec.var0_photon > 0:
        down = np.clip(-d, 0.0, spec.var0_level) / spec.var0_level
        V = np.where(spec.var0 > spec.var0_photon, V - spec.var0_photon * down, V)
    return V


def make_field_views(
    *,
    seed: int = 0,
    n_units_per_band: int = 3,
    n_per_unit: int = 2,
    dither_arcsec: float = 0.35,
    global_shift: tuple[float, float] = (0.0, 0.0),
    instruments: tuple[SynthInstrument, ...] = DEFAULT_INSTRUMENTS,
    splits: tuple[str, ...] = ("train", "train", "tune"),
) -> tuple[SynthField, list[ExposureView]]:
    """A synthetic field and its exposures; unit k of each band goes to `splits[k % len]`."""
    fld = SynthField(seed=seed)
    rng = np.random.default_rng(seed + 1)
    views: list[ExposureView] = []
    for inst in instruments:
        for u in range(n_units_per_band):
            unit = f"{inst.name}|{inst.band}|dither:{u}"
            split = splits[u % len(splits)]
            for e in range(n_per_unit):
                off = tuple(rng.uniform(-dither_arcsec, dither_arcsec, size=2))
                views.append(
                    make_exposure(
                        fld,
                        inst,
                        name=f"{inst.band.lower()}u{u}e{e}",
                        unit=unit,
                        split=split,
                        rng=rng,
                        offset=off,
                        rot_rad=float(rng.uniform(-0.3, 0.3)),
                        global_shift=global_shift,
                    )
                )
    return fld, views


# ---------------------------------------------------------------------------------------
# Synthetic wide-survey coadds written as FITS files (tests and smoke runs of ssl_coadds).
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthCoaddBand:
    survey: str
    band: str
    band_edges_um: tuple[float, float]
    pix_scale_arcsec: float
    size_px: int
    psf_sigma_arcsec: float
    noise_njy: float  # per-pixel noise sigma [nJy]
    zero_point: float
    layout: str  # an `ssl_coadds.LAYOUTS` key
    rot_deg: float = 0.0
    weight_const: float = 7.3  # relative weights: w = weight_const / var_file


SYNTH_COADD_BANDS: tuple[SynthCoaddBand, ...] = (
    SynthCoaddBand(
        "CLAUDS", "u", (0.33, 0.40), 0.186, 340, 0.40, 2.0, 30.0, "image_relweight", 0.6
    ),
    SynthCoaddBand(
        "HSC", "g", (0.40, 0.55), 0.168, 380, 0.35, 1.5, 27.0, "hsc_pdr3_calexp"
    ),
    SynthCoaddBand(
        "HSC", "i", (0.69, 0.84), 0.168, 380, 0.35, 2.0, 27.0, "hsc_pdr3_calexp"
    ),
    SynthCoaddBand(
        "UltraVISTA", "Ks", (1.99, 2.31), 0.15, 420, 0.38, 4.0, 30.0, "image_ivar", -0.4
    ),
)

HSC_MASK_PLANES = {
    "BAD": 0,
    "SAT": 1,
    "INTRP": 2,
    "CR": 3,
    "EDGE": 4,
    "DETECTED": 5,
    "SUSPECT": 7,
    "NO_DATA": 8,
    "BRIGHT_OBJECT": 9,
    "CLIPPED": 10,
}


def tan_header(
    H: int,
    W: int,
    pix_scale_arcsec: float,
    ra0: float,
    dec0: float,
    rot_deg: float = 0.0,
) -> dict[str, Any]:
    t = math.radians(rot_deg)
    s = pix_scale_arcsec / 3600.0
    return {
        "NAXIS": 2,
        "NAXIS1": W,
        "NAXIS2": H,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": ra0,
        "CRVAL2": dec0,
        "CRPIX1": 0.5 * (W + 1),
        "CRPIX2": 0.5 * (H + 1),
        "CD1_1": -s * math.cos(t),
        "CD1_2": s * math.sin(t),
        "CD2_1": s * math.sin(t),
        "CD2_2": s * math.cos(t),
        "CUNIT1": "deg",
        "CUNIT2": "deg",
    }


def write_afw_archive(
    path: str,
    zero_point: float,
    *,
    constant: bool = True,
    version: int | None = None,
    with_id: bool = True,
    n_images: int = 3,
    header0: dict[str, Any] | None = None,
) -> None:
    """A new FITS file laid out like an afw Exposure's archive part, for the zero-point
    reader: an empty primary (`AR_HDU`, `PHOTOCALIB_ID`), `ARCHIVE_INDEX`, then two
    `ARCHIVE_DATA` catalogues. The PhotoCalib catalogue holds an input CCD's calibration
    first and the coadd's second, with `isConstant` packed in `flags` as afw does.
    `n_images` image HDUs are to be inserted after the primary (IMAGE, MASK, VARIANCE), so
    the index ends at HDU 2 + n_images (1-based)."""
    import torch
    import torchfits

    c = 10.0 ** (0.4 * (31.4 - zero_point))  # nJy per count
    if version == 0:
        c /= 3631e9  # maggies per count
    h0 = {"AR_HDU": 2 + int(n_images), **(header0 or {})}
    if with_id:
        h0["PHOTOCALIB_ID"] = 7
    pc = {
        "calibrationMean": torch.tensor([0.7 * c, c], dtype=torch.float64),
        "calibrationErr": torch.tensor([0.0, 0.0], dtype=torch.float64),
        "flags": torch.tensor([[False], [constant]]),
        "field": torch.tensor([4, 6], dtype=torch.int32),
    }
    if version is not None:
        pc["version"] = torch.tensor([version, version], dtype=torch.int32)
    H = torchfits.Header
    torchfits.HDUList(
        [
            torchfits.TensorHDU(torch.zeros(1), header=H(h0)),
            torchfits.TableHDU(
                {
                    "id": torch.tensor([3, 5, 7], dtype=torch.int32),
                    "cat.archive": torch.tensor([1, 2, 2], dtype=torch.int32),
                    "cat.persistable": torch.tensor([0, 0, 0], dtype=torch.int32),
                    "row0": torch.tensor([0, 0, 1], dtype=torch.int32),
                    "nrows": torch.tensor([1, 1, 1], dtype=torch.int32),
                },
                header=H({"EXTTYPE": "ARCHIVE_INDEX"}),
            ),
            torchfits.TableHDU(
                {"x": torch.tensor([1.0], dtype=torch.float64)},
                header=H(
                    {"EXTTYPE": "ARCHIVE_DATA", "AR_NAME": "SkyWcs", "AR_CATN": 1}
                ),
            ),
            torchfits.TableHDU(
                pc,
                header=H(
                    {
                        "EXTTYPE": "ARCHIVE_DATA",
                        "AR_NAME": "PhotoCalib",
                        "AR_CATN": 2,
                        "TFLAG1": "isConstant",
                    }
                ),
            ),
        ]
    ).write(path, overwrite=True)


def write_synthetic_coadds(
    out_dir: str,
    *,
    seed: int = 0,
    ra0: float = 150.1,
    dec0: float = 2.2,
    n_src: int = 60,
    sed_slope_sigma: float = 0.6,
    bands: tuple[SynthCoaddBand, ...] = SYNTH_COADD_BANDS,
    flux_scale: float = 1.0,
) -> list[Any]:
    """One coadd per band on a common patch, as FITS files in the layouts of `ssl_coadds`.

    Sources are circular Gaussians with fluxes f_band = F (lambda / 1 um)^beta, beta drawn
    with spread `sed_slope_sigma` (0 gives one colour for all) and F scaled by
    `flux_scale`. Files hold flux in the
    band's zero point. HSC-like files carry IMAGE/MASK/VARIANCE with BAD and NO_DATA pixels,
    a BRIGHT_OBJECT region (a catalogue plane, which must stay unmasked), a row-compressed
    mask and the zero point only in a PhotoCalib archive table. Returns
    `ssl_coadds.CoaddRecord`s; the true noise-free images in nJy go to `truth_<band>.npy`.
    """
    import os

    import torch
    import torchfits
    from ssl_coadds import CoaddRecord
    from space_loaders import TorchskyTangentWCS

    rng = np.random.default_rng(seed)
    half = 0.5 * min(b.size_px * b.pix_scale_arcsec for b in bands)
    pos = rng.uniform(-0.9 * half, 0.9 * half, size=(n_src, 2))
    F = flux_scale * 10 ** rng.uniform(1.5, 3.0, n_src)  # nJy at 1 um
    beta = (
        rng.normal(0.0, sed_slope_sigma, n_src)
        if sed_slope_sigma > 0
        else np.zeros(n_src)
    )
    rad = rng.uniform(0.15, 0.6, n_src)  # intrinsic sigma [arcsec]
    os.makedirs(out_dir, exist_ok=True)
    recs = []
    for b in bands:
        H = W = b.size_px
        hdr = tan_header(H, W, b.pix_scale_arcsec, ra0, dec0, b.rot_deg)
        wcs = TorchskyTangentWCS(hdr, ra0, dec0, shape_hw=(H, W))
        YY, XX = np.mgrid[0:H, 0:W]
        r = wcs.pixel_to_sky(np.stack([XX.ravel(), YY.ravel()], -1).astype(np.float64))
        lam = math.sqrt(b.band_edges_um[0] * b.band_edges_um[1])
        f = F * lam**beta
        s2 = rad**2 + b.psf_sigma_arcsec**2
        area = b.pix_scale_arcsec**2
        img = np.zeros(H * W)
        for k in range(n_src):
            d2 = np.sum((r - pos[k]) ** 2, axis=1)
            img += f[k] * area / (2 * math.pi * s2[k]) * np.exp(-0.5 * d2 / s2[k])
        truth = img.reshape(H, W)
        to_file = 10.0 ** (-0.4 * (31.4 - b.zero_point))  # nJy -> file units
        noisy = truth + rng.normal(0.0, b.noise_njy, truth.shape)
        data = (noisy * to_file).astype(np.float32)
        var_file = np.full((H, W), (b.noise_njy * to_file) ** 2, dtype=np.float32)
        if b.survey == "UltraVISTA":
            # As in the UltraVISTA DR6 mosaics: a few corrupt pixels near +-1e26 nJy with
            # ordinary weights, which only the pixel flux bound of `ssl_coadds` rejects.
            cy, cx = H // 4, 3 * W // 4
            data[cy : cy + 2, cx : cx + 2] = np.float32(-1.2e26 * to_file)
            data[cy + 2, cx] = np.float32(8.5e26 * to_file)
        np.save(os.path.join(out_dir, f"truth_{b.band}.npy"), truth)
        name = f"{b.survey.lower()}_{b.band}"
        path = os.path.join(out_dir, f"{name}.fits")
        noise_path = None
        if b.layout == "hsc_pdr3_calexp":
            mask = np.zeros((H, W), dtype=np.int32)
            mask[:, :6] |= 1 << HSC_MASK_PLANES["NO_DATA"]
            mask[rng.uniform(size=(H, W)) < 0.005] |= 1 << HSC_MASK_PLANES["BAD"]
            mask[H // 3 : H // 3 + 20, W // 2 : W // 2 + 20] |= (
                1 << HSC_MASK_PLANES["BRIGHT_OBJECT"]
            )
            # As on deep coadds: pixels where some input visit was interpolated or hit by a
            # cosmic ray carry INTRP / CR and a valid value (own stream: the rest unchanged).
            extra = np.random.default_rng([seed, 7, ord(b.band[0])]).uniform(
                size=(H, W)
            )
            mask[extra < 0.03] |= 1 << HSC_MASK_PLANES["INTRP"]
            mask[(extra >= 0.03) & (extra < 0.05)] |= 1 << HSC_MASK_PLANES["CR"]
            data[mask & (1 << HSC_MASK_PLANES["NO_DATA"]) != 0] = np.nan
            # The planes carry EXTTYPE and no EXTNAME, as the PDR3 calexps do.
            mhdr = {
                "EXTTYPE": "MASK",
                **{f"MP_{k}": v for k, v in HSC_MASK_PLANES.items()},
            }
            write_afw_archive(
                path, b.zero_point, header0={"FILTER": f"HSC-{b.band.upper()}"}
            )
            torchfits.insert_hdu(
                path,
                torch.from_numpy(data),
                index=1,
                header={**hdr, "EXTTYPE": "IMAGE"},
            )
            # Tile-compressed by rows, like the HSC planes (lossless for integers).
            torchfits.insert_hdu(
                path,
                torch.from_numpy(mask),
                index=2,
                header={**hdr, **mhdr},
                compress="RICE_1",
            )
            torchfits.insert_hdu(
                path,
                torch.from_numpy(var_file),
                index=3,
                header={**hdr, "EXTTYPE": "VARIANCE"},
            )
        else:
            torchfits.write(
                path,
                torch.from_numpy(data),
                header={
                    **hdr,
                    "MAGZERO": b.zero_point,
                    # PSF FWHM [arcsec] as CLAUDS (IQFINAL) and UltraVISTA (PSF_FWHM) give it.
                    (
                        "IQFINAL" if b.survey == "CLAUDS" else "PSF_FWHM"
                    ): 2.3548200450309493 * b.psf_sigma_arcsec,
                },
                overwrite=True,
            )
            noise_path = os.path.join(out_dir, f"{name}.weight.fits")
            if b.layout == "image_ivar":
                noise = 1.0 / var_file
            elif b.layout == "image_relweight":
                noise = b.weight_const / var_file
            else:
                noise = np.sqrt(var_file)
            torchfits.write(
                noise_path,
                torch.from_numpy(noise.astype(np.float32)),
                header=hdr,
                overwrite=True,
            )
        recs.append(
            CoaddRecord(
                name=name,
                survey=b.survey,
                band=b.band,
                band_edges_um=b.band_edges_um,
                unit=f"{b.survey}|{b.band}|synth",
                image_path=path,
                layout=b.layout,
                noise_path=noise_path,
                psf_r50_arcsec=1.1774100225154747 * b.psf_sigma_arcsec,
                epoch_yr=2019.0,
                extra={"truth": os.path.join(out_dir, f"truth_{b.band}.npy")},
            )
        )
    # The source table (truth for probes): positions, SED slope, size, total fluxes [nJy].
    from ssl_regions import tangent_to_radec

    ra, dec = tangent_to_radec(pos, ra0, dec0)
    cols = {"id": np.arange(n_src), "ra": ra, "dec": dec, "beta": beta, "rad": rad}
    for b in bands:
        lam = math.sqrt(b.band_edges_um[0] * b.band_edges_um[1])
        cols[f"flux_{b.band}"] = F * lam**beta
    np.savetxt(
        os.path.join(out_dir, "sources.csv"),
        np.stack(list(cols.values()), axis=1),
        delimiter=",",
        header=",".join(cols),
        comments="",
        fmt="%.12g",
    )
    return recs
