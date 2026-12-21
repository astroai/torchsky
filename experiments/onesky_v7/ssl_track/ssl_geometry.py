"""Exposure geometry for the self-supervised track: pixel <-> sky maps and token descriptors.

`ExposureView` wraps one calibrated exposure (an `ExposureSpec` from the Stage One loaders, or
any object with the same fields) and adds what the sampler and tokenizer need:

- pixel -> sky offsets on the field tangent plane through a coarse grid of exact WCS samples
  and bilinear interpolation (the error bound is checked against the exact WCS in the tests);
- sky -> pixel through the exact WCS (only a few points per window);
- descriptors of the measurement: pixel scale, pixel Jacobian, PSF half-light radius, band
  edges, detector position. None of them is an absolute sky position.

Array convention: `y[iy, ix]`; WCS pixel coordinates `(x, y) = (ix, iy)`, 0-based, pixel
centres on integers, as in `torchsky.wcs` and the Stage One solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ExposureMeta:
    """Bookkeeping of one exposure, from the Protocol v2 split file."""

    name: str  # rootname
    instrument: str
    band: str
    band_edges_um: tuple[float, float]  # half-power edges of the bandpass
    unit: str  # exchangeable unit key (Protocol v2 `exposure_unit`)
    split: str = "train"  # train | tune | untouched


def psf_r50_native_px(basis: Any, *, sub: int = 8) -> float:
    """Half-light radius of the PSF mode 0, in native pixels.

    Each sample of `basis.modes[0]` (pitch `1 / oversample` native pixels) is read as a cell
    of constant intensity, split into `sub x sub` sub-cells; the radius where the encircled
    flux reaches one half is interpolated on the sorted sub-cell radii. This stays exact for
    undersampled PSFs whose central sample holds most of the flux. When the basis is not
    pixel-integrated, the native pixel box is folded in through its variance (1/12 px^2 per
    axis) added to the Gaussian-equivalent variance of the radius.
    """
    k = np.clip(np.asarray(basis.modes[0], dtype=np.float64), 0.0, None)
    osamp = int(basis.oversample)
    m = k.shape[0]
    c = (m - 1) / 2.0 if m % 2 == 0 else m // 2
    tot = float(k.sum())
    if tot <= 0.0:
        raise ValueError(
            f"PSF basis {getattr(basis, 'name', '?')} has no positive flux"
        )
    nz = np.argwhere(k > 0)
    off = (np.arange(sub) + 0.5) / sub - 0.5
    oy, ox = np.meshgrid(off, off, indexing="ij")
    ry = (nz[:, 0:1] - c + oy.ravel()[None, :]) / osamp
    rx = (nz[:, 1:2] - c + ox.ravel()[None, :]) / osamp
    r = np.hypot(ry, rx).ravel()
    w = np.repeat(k[nz[:, 0], nz[:, 1]] / (sub * sub), sub * sub)
    order = np.argsort(r)
    cum = np.cumsum(w[order]) / tot
    r50 = float(np.interp(0.5, cum, r[order]))
    if not bool(getattr(basis, "pixel_integrated", False)):
        # Gaussian r50 = 1.1774 sigma; add the pixel box variance 1/12 per axis.
        sig2 = (r50 / 1.1774100225154747) ** 2 + 1.0 / 12.0
        r50 = 1.1774100225154747 * math.sqrt(sig2)
    return r50


class ExposureView:
    """Geometry and descriptors of one exposure or coadd.

    In-memory sources carry `y`, `mask`, `var0` arrays (an `ExposureSpec`). Lazy sources (a
    coadd too large to hold, see `ssl_coadds`) carry `shape`, `read_box(y0, y1, x0, x1)`,
    `noise_scale` and optionally `psf_r50_arcsec`; pixels are then read per window. All pixel
    access goes through `read_box`.
    """

    def __init__(
        self, spec: Any, meta: ExposureMeta, *, grid_step: int | None = None
    ) -> None:
        self.spec = spec
        self.meta = meta
        self.lazy = hasattr(spec, "read_box")
        if self.lazy:
            self.H, self.W = (int(s) for s in spec.shape)
            self.y = self.mask = self.var0 = None
        else:
            self.y = np.asarray(spec.y)
            self.mask = np.asarray(spec.mask, dtype=bool)
            self.var0 = np.asarray(spec.var0)
            self.H, self.W = (int(s) for s in self.y.shape)
        self.wcs = spec.wcs
        self.grid_step = int(
            grid_step if grid_step is not None else (64 if self.lazy else 8)
        )
        gx = np.unique(np.r_[np.arange(0, self.W, self.grid_step), self.W - 1]).astype(
            np.float64
        )
        gy = np.unique(np.r_[np.arange(0, self.H, self.grid_step), self.H - 1]).astype(
            np.float64
        )
        XX, YY = np.meshgrid(gx, gy)
        sky = np.asarray(
            self.wcs.pixel_to_sky(np.stack([XX.ravel(), YY.ravel()], axis=-1))
        )
        self._gx, self._gy = gx, gy
        self._grid_sky = sky.reshape(len(gy), len(gx), 2)
        cx, cy = 0.5 * (self.W - 1), 0.5 * (self.H - 1)
        centre = np.asarray(self.wcs.pixel_to_sky(np.array([[cx, cy]])))[0]
        _, J = self.wcs.sky_to_pixel_and_jacobian(centre[None, :])
        self.jac_pix_per_arcsec_centre = np.asarray(J[0], dtype=np.float64)
        self.pix_scale_arcsec = float(1.0 / math.sqrt(abs(np.linalg.det(J[0]))))
        if getattr(spec, "psf_r50_arcsec", None) is not None:
            self.psf_r50_arcsec = float(spec.psf_r50_arcsec)
        else:
            self.psf_r50_arcsec = psf_r50_native_px(spec.basis) * self.pix_scale_arcsec
        if self.lazy:
            self.noise_scale = float(spec.noise_scale)
        else:
            ok = self.mask & np.isfinite(self.var0) & (self.var0 > 0)
            if not np.any(ok):
                raise ValueError(f"{meta.name}: no valid pixel")
            self.noise_scale = float(math.sqrt(np.median(self.var0[ok])))
        if not (math.isfinite(self.noise_scale) and self.noise_scale > 0):
            raise ValueError(f"{meta.name}: invalid noise scale {self.noise_scale}")
        self.epoch_yr = float(getattr(spec, "epoch_yr", 0.0))
        self.var_law = {
            "var0_level": float(getattr(spec, "var0_level", 0.0)),
            "gain_inv": float(getattr(spec, "gain_inv", 0.0)),
            "model_err_frac": float(getattr(spec, "model_err_frac", 0.0)),
            "var0_photon": float(getattr(spec, "var0_photon", 0.0)),
        }
        corners = np.array(
            [[0, 0], [self.W - 1, 0], [self.W - 1, self.H - 1], [0, self.H - 1]],
            dtype=np.float64,
        )
        self.corners_sky = np.asarray(self.wcs.pixel_to_sky(corners))
        self.area_arcsec2 = float(self.H * self.W) * self.pix_scale_arcsec**2

    @property
    def name(self) -> str:
        return self.meta.name

    def read_box(
        self, y0: int, y1: int, x0: int, x1: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Data, validity and variance of detector rows [y0, y1) and columns [x0, x1).

        Valid means: in the mask, finite data, finite positive variance.
        """
        if not (0 <= y0 < y1 <= self.H and 0 <= x0 < x1 <= self.W):
            raise ValueError(
                f"{self.name}: box {(y0, y1, x0, x1)} outside {(self.H, self.W)}"
            )
        if self.lazy:
            y, m, v = self.spec.read_box(y0, y1, x0, x1)
            y, m, v = np.asarray(y), np.asarray(m, dtype=bool), np.asarray(v)
        else:
            y, m, v = (
                self.y[y0:y1, x0:x1],
                self.mask[y0:y1, x0:x1],
                self.var0[y0:y1, x0:x1],
            )
        ok = m & np.isfinite(y) & np.isfinite(v) & (v > 0)
        return y, ok, v

    def pix_to_sky(self, iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
        """Sky offsets (N, 2) [arcsec, field tangent plane] of pixel centres, bilinear on the grid."""
        x = np.asarray(ix, dtype=np.float64).ravel()
        y = np.asarray(iy, dtype=np.float64).ravel()
        jx = np.clip(
            np.searchsorted(self._gx, x, side="right") - 1, 0, len(self._gx) - 2
        )
        jy = np.clip(
            np.searchsorted(self._gy, y, side="right") - 1, 0, len(self._gy) - 2
        )
        x0, x1 = self._gx[jx], self._gx[jx + 1]
        y0, y1 = self._gy[jy], self._gy[jy + 1]
        tx = ((x - x0) / (x1 - x0))[:, None]
        ty = ((y - y0) / (y1 - y0))[:, None]
        g = self._grid_sky
        return (
            (1 - tx) * (1 - ty) * g[jy, jx]
            + tx * (1 - ty) * g[jy, jx + 1]
            + (1 - tx) * ty * g[jy + 1, jx]
            + tx * ty * g[jy + 1, jx + 1]
        )

    def sky_to_pix(self, r: np.ndarray) -> np.ndarray:
        """Exact pixel coordinates (N, 2) as (x, y) of sky offsets r (N, 2) [arcsec]."""
        return np.asarray(
            self.wcs.sky_to_pixel(np.asarray(r, dtype=np.float64).reshape(-1, 2))
        )

    def contains(self, r: np.ndarray) -> np.ndarray:
        """True where a sky offset falls on the detector (exact WCS, detector bounds)."""
        p = self.sky_to_pix(r)
        return (
            (p[:, 0] >= -0.5)
            & (p[:, 0] <= self.W - 0.5)
            & (p[:, 1] >= -0.5)
            & (p[:, 1] <= self.H - 0.5)
        )

    def window_bbox(
        self, centre: np.ndarray, half_arcsec: float
    ) -> tuple[int, int, int, int] | None:
        """Detector box (y0, y1, x0, x1) covering a sky-aligned square window, or None if disjoint."""
        c = np.asarray(centre, dtype=np.float64)
        h = float(half_arcsec)
        corners = c[None, :] + h * np.array(
            [[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64
        )
        p = self.sky_to_pix(corners)
        x0 = int(math.floor(p[:, 0].min())) - 1
        x1 = int(math.ceil(p[:, 0].max())) + 2
        y0 = int(math.floor(p[:, 1].min())) - 1
        y1 = int(math.ceil(p[:, 1].max())) + 2
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, self.W), min(y1, self.H)
        if x1 <= x0 or y1 <= y0:
            return None
        return y0, y1, x0, x1

    def jacobian_at(self, r: np.ndarray) -> np.ndarray:
        """d(pixel)/d(sky) (2, 2) at one sky offset, from the exact WCS."""
        _, J = self.wcs.sky_to_pixel_and_jacobian(
            np.asarray(r, dtype=np.float64).reshape(1, 2)
        )
        return np.asarray(J[0], dtype=np.float64)

    def meta_vector(
        self, J: np.ndarray, det_xy: np.ndarray, token_arcsec: float, epoch0: float
    ) -> np.ndarray:
        """Token metadata (N, F_meta) for tokens at detector positions det_xy (N, 2) as (x, y).

        The Jacobian is scaled by the pixel scale so it carries orientation and skew only.
        """
        lo, hi = self.meta.band_edges_um
        n = det_xy.shape[0]
        Js = (J * self.pix_scale_arcsec).ravel()
        row = np.array(
            [
                0.5 * (math.log(lo) + math.log(hi)),
                math.log(hi) - math.log(lo),
                math.log(self.pix_scale_arcsec / token_arcsec),
                Js[0],
                Js[1],
                Js[2],
                Js[3],
                math.log(self.psf_r50_arcsec / token_arcsec),
                0.0,
                0.0,
                self.epoch_yr - epoch0,
            ],
            dtype=np.float32,
        )
        out = np.repeat(row[None, :], n, axis=0)
        if bool(getattr(self.spec, "detector_position", True)):
            out[:, 8] = det_xy[:, 0] / max(self.W - 1, 1)
            out[:, 9] = det_xy[:, 1] / max(self.H - 1, 1)
        return out


def asinh_value(y: np.ndarray, value_scale: float) -> np.ndarray:
    """Invertible intensity transform u = asinh(y / s), with the dataset constant s."""
    return np.arcsinh(np.asarray(y, dtype=np.float64) / value_scale)


def dataset_value_scale(views: list[ExposureView]) -> float:
    """The dataset constant s of the asinh transform: median noise scale of the given exposures."""
    return float(np.median([v.noise_scale for v in views]))
