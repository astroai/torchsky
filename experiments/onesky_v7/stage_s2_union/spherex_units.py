"""Fit units from whole SPHEREx frames: one unit per fitted atom and frame, its cell of pixels; every other
catalogue source marginalised with its flux prior, the background profiled (One Sky v7 track A at the NEP
deep field; ROADMAP_AND_HANDOFF.md 5.15).

A frame is read once. Every pixel within h of a fitted ("kept") atom (its nearest pixel +- h) belongs to the
nearest such atom (`assign_cells`), so the cells partition the pixels and no pixel enters two units. At
Euclid-deep density the fitted atoms overlap on SPHEREx's 6" pixels and blend groups would percolate into
one window the size of the field; a cell stays (2 h + 1)^2 pixels at most. In a cell with pixels y, flat sky
variance s2 and unit-flux columns A_k (the owner, and the fitted neighbours whose light there their prior
cannot predict to the noise level; `frame_units`) and A_d (every other source whose ePSF reaches it):

    y = A_k f_k + A_d f_d + beta 1 + noise,    f_d ~ N(mu_d, v_d),   beta free,

is marginalised exactly over f_d and profiled over beta (and over neighbours without a prior, v_d = inf):
with R R^T = s2 I + A_d V A_d^T over the cell's valid pixels, the fitted atoms see the whitened data
R^-1 (y - A_d mu_d) with the free directions R^-1 [1, A_free] projected out. Its normal equations are
whitened per unit (`pair_system.build_pair_system`); chi2_free and dof_free are those of the fitted atoms'
free-flux fit: each unit keeps its cell's ("chi2", "dof", for moderated per-cell variance scales) and the
frame's statistics sum them.

The cells are independent: a neighbour whose light falls in two cells is marginalised in each, so the
covariance v_d a_i a_j between pixels i, j of different cells is left out, at most v_d (peak fac)^2 per
pixel pair. It is small against s2 when every source whose prior is uncertain at the noise level
(v_d (peak fac)^2 >~ s2) is fitted, which is how the runner chooses the kept atoms. The background and the
free neighbours are profiled per cell, which costs information but biases nothing.

Columns are rendered from the frame's own ePSF (the zone nearest the cell's owner) by trigonometric
interpolation of the oversampled table, with an extended source's Gaussian convolved exactly in Fourier
space (`StampRenderer`). With the table normalised so every native-pixel phase sums to one
(`psf_models.enforce_subpixel_flux_conservation`) and the DFT length a multiple of the oversampling, the
rendered stamp of a point conserves flux at any sub-pixel position: the alias harmonics of the table vanish.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

# ====================================================================================== ePSF zones


@dataclass
class EPSFZones:
    """Oversampled ePSF tables of a frame and the image pixel (0-based) each one is centred on."""

    x: np.ndarray  # (Z,)
    y: np.ndarray  # (Z,)
    table: np.ndarray  # (Z, M, M), every native-pixel phase summing to one
    osamp: int

    def nearest(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        d2 = (np.asarray(px)[:, None] - self.x[None]) ** 2 + (
            np.asarray(py)[:, None] - self.y[None]
        ) ** 2
        return np.argmin(d2, 1)


def load_epsf_zones(path: str, h1: dict[str, Any]) -> EPSFZones:
    """Every ePSF zone of a SPHEREx L2 file: the QR3 'EPSF' table (441 zones, OVSMPX) or the QR2 'PSF' cube
    (121 zones, OVERSAMP), centres moved from detector coordinates (alternate WCS 'A') to image pixels."""
    import torchfits
    from audit_headers_s2 import read_header_upper
    from psf_models import enforce_subpixel_flux_conservation

    def to_img(xd, yd):
        x = (np.asarray(xd, float) - float(h1.get("CRVAL1A", 0.0))) / float(
            h1.get("CDELT1A", 1.0)
        )
        y = (np.asarray(yd, float) - float(h1.get("CRVAL2A", 0.0))) / float(
            h1.get("CDELT2A", 1.0)
        )
        return x + float(h1.get("CRPIX1A", 0.0)) - 1.0, y + float(
            h1.get("CRPIX2A", 0.0)
        ) - 1.0

    n = int(torchfits.read_num_hdus(path))
    for i in range(1, n):
        ext = str(torchfits.read_extname(path, i) or "").strip().upper()
        if ext == "EPSF":
            hp = read_header_upper(path, i)
            tbl = torchfits.read(path, hdu=i)
            tbl = tbl[0] if isinstance(tbl, tuple) else tbl
            ov = int(hp.get("OVSMPX") or 5)
            rows = np.asarray(tbl["EPSF"], np.float64)
            side = int(round(math.sqrt(rows.shape[1])))
            tables = rows.reshape(-1, side, side)
            xd = np.asarray(tbl["XCENTER"], np.float64).reshape(-1)
            yd = np.asarray(tbl["YCENTER"], np.float64).reshape(-1)
        elif ext == "PSF":
            hp = read_header_upper(path, i)
            tables = np.asarray(torchfits.read_tensor(path, i), np.float64)
            ov = int(hp.get("OVERSAMP") or 10)
            xd = np.array([float(hp[f"XCTR_{k + 1}"]) for k in range(tables.shape[0])])
            yd = np.array([float(hp[f"YCTR_{k + 1}"]) for k in range(tables.shape[0])])
        else:
            continue
        tables = np.stack(
            [enforce_subpixel_flux_conservation(t, ov, 1.0) for t in tables]
        )
        x, y = to_img(xd, yd)
        return EPSFZones(x=x, y=y, table=tables, osamp=ov)
    raise ValueError(f"no EPSF or PSF extension in {path}")


# ====================================================================================== rendering
class StampRenderer:
    """Unit-flux stamps of points and Gaussians through a frame's ePSF tables.

    The table t (M x M, pitch 1/ov native pixels, centre index c) is zero-padded to Mp (an odd multiple of ov)
    and interpolated trigonometrically: t(u, v) = Mp^-2 Re sum_k F_k exp(2 pi i k . (u, v) / Mp). A source
    at (px, py) puts t(c + ov (i - px), c + ov (j - py)) in pixel (i, j); a Gaussian of covariance C (native
    pixels^2) multiplies F by exp(-2 pi^2 f^T C f), f in cycles per native pixel. Values beyond the support
    (the table's half-width plus 5 sigma of the Gaussian) are set to zero, so the periodic copies of the
    interpolant never enter a stamp."""

    def __init__(self, zones: EPSFZones, *, max_sigma_pix: float = 2.0, device="cpu"):
        self.zones = zones
        ov = int(zones.osamp)
        M = int(zones.table.shape[1])
        if M % 2 == 0:
            raise ValueError("ePSF tables must have an odd side (a centre sample)")
        self.ov, self.M, self.c = ov, M, (M - 1) // 2
        self.half_table = self.c / ov  # native pixels
        need = M + 2 * int(math.ceil(5.0 * max_sigma_pix * ov)) + 2
        Mp = ov * int(math.ceil(need / ov))
        if Mp % 2 == 0:
            Mp += ov
        self.Mp = Mp
        self.max_sigma = float(max_sigma_pix)
        self.device = torch.device(device)
        pad = np.zeros((zones.table.shape[0], Mp, Mp))
        pad[:, :M, :M] = zones.table
        self.F = torch.fft.fft2(
            torch.as_tensor(pad, dtype=torch.float64, device=self.device)
        )
        k = torch.fft.fftfreq(
            Mp, d=1.0 / Mp, dtype=torch.float64, device=self.device
        )  # integers
        self.k = k
        self.f = k * (ov / Mp)  # cycles per native pixel

    def render(
        self,
        zone: np.ndarray,
        px: np.ndarray,
        py: np.ndarray,
        cov: np.ndarray,
        x0: np.ndarray,
        y0: np.ndarray,
        S: int,
        *,
        work_bytes: float = 2.5e8,
    ) -> torch.Tensor:
        """(n, S, S) stamps [row = y, column = x] with origin pixel (x0, y0), unit total flux."""
        dev = self.device
        n = int(np.asarray(px).size)
        out = torch.zeros((n, S, S), dtype=torch.float64, device=dev)
        cov = np.asarray(cov, np.float64).reshape(n, 2, 2)
        sig = (
            np.sqrt(np.clip(np.linalg.eigvalsh(cov)[:, -1], 0.0, None))
            if n
            else np.zeros(0)
        )
        if n and float(sig.max()) > self.max_sigma + 1e-9:
            raise ValueError(
                f"a source of sigma {float(sig.max()):.2f} px exceeds max_sigma_pix {self.max_sigma}"
            )
        ar = torch.arange(S, dtype=torch.float64, device=dev)
        two_pi_i = 2j * math.pi
        # per source: the zone's spectrum, the Gaussian and their product (complex), the phase matrices
        chunk = max(1, int(work_bytes // (48 * self.Mp * self.Mp + 64 * S * self.Mp)))
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)

            def t(a, sl=sl):
                return torch.as_tensor(
                    np.asarray(a, np.float64)[sl], dtype=torch.float64, device=dev
                )

            dx = t(x0)[:, None] + ar[None] - t(px)[:, None]  # (c, S) native offsets
            dy = t(y0)[:, None] + ar[None] - t(py)[:, None]
            u = self.c + self.ov * dx
            v = self.c + self.ov * dy
            Ex = torch.exp(
                two_pi_i * u[:, :, None] * self.k[None, None, :] / self.Mp
            )  # (c, S, Mp)
            Ey = torch.exp(two_pi_i * v[:, :, None] * self.k[None, None, :] / self.Mp)
            C = t(cov.reshape(n, 4)).reshape(-1, 2, 2)
            fx, fy = (
                self.f[None, None, :],
                self.f[None, :, None],
            )  # F is indexed [ky, kx]
            g = torch.exp(
                -2.0
                * math.pi**2
                * (
                    C[:, 0, 0, None, None] * fx**2
                    + 2.0 * C[:, 0, 1, None, None] * fx * fy
                    + C[:, 1, 1, None, None] * fy**2
                )
            )
            Fz = self.F[torch.as_tensor(np.asarray(zone)[sl], device=dev)] * g
            st = torch.einsum("cak,ckl,cbl->cab", Ey, Fz, Ex).real / (self.Mp * self.Mp)
            reach = self.half_table + 5.0 * torch.as_tensor(
                sig[sl], dtype=torch.float64, device=dev
            )
            inside = (dy.abs()[:, :, None] <= reach[:, None, None]) & (
                dx.abs()[:, None, :] <= reach[:, None, None]
            )
            out[sl] = st * inside
        return out


@dataclass
class SourceStamps:
    """Each source's unit-flux stamp on its own grid, every pixel its light reaches (rendered once per frame
    and cut for every cell it falls in), grouped by size bucket."""

    bucket: np.ndarray  # (n,) size bucket
    slot: np.ndarray  # (n,) index within the bucket
    sx: np.ndarray  # (n,) stamp origin pixel
    sy: np.ndarray
    stamps: list[torch.Tensor]  # per bucket (k, T, T) [row = y]

    def gather(
        self, j: np.ndarray, x0: np.ndarray, y0: np.ndarray, S: int
    ) -> torch.Tensor:
        """(len(j), S, S) the stamps of sources j on the S x S grids with origin pixels (x0, y0)."""
        dev = self.stamps[0].device
        j = np.asarray(j, np.int64)
        x0, y0 = np.asarray(x0, np.int64), np.asarray(y0, np.int64)
        out = torch.zeros((j.size, S, S), dtype=torch.float64, device=dev)
        ar = np.arange(S)
        for b, st in enumerate(self.stamps):
            sel = np.flatnonzero(self.bucket[j] == b)
            if sel.size == 0:
                continue
            T = st.shape[1]
            js = j[sel]
            rows = (y0[sel] - self.sy[js])[:, None] + ar[None]
            cols = (x0[sel] - self.sx[js])[:, None] + ar[None]
            inside = ((rows >= 0) & (rows < T))[:, :, None] & (
                (cols >= 0) & (cols < T)
            )[:, None, :]
            ti = torch.as_tensor(self.slot[js], device=dev)[:, None, None]
            tr = torch.as_tensor(rows.clip(0, T - 1), device=dev)[:, :, None]
            tc = torch.as_tensor(cols.clip(0, T - 1), device=dev)[:, None, :]
            out[torch.as_tensor(sel, device=dev)] = st[ti, tr, tc] * torch.as_tensor(
                inside, device=dev
            )
        return out


class SizedRenderer:
    """`StampRenderer`s for sources of increasing size: each source goes to the smallest that holds it (the
    padded DFT length grows with the largest Gaussian, so a frame of mostly compact galaxies renders at the
    cost of points). Exact for every source; only the cost depends on the split."""

    def __init__(
        self,
        zones: EPSFZones,
        sizes: tuple[float, ...] = (0.25, 1.0, 4.0),
        device="cpu",
    ):
        self.sizes = tuple(sorted(float(v) for v in sizes))
        self.rends = [
            StampRenderer(zones, max_sigma_pix=v, device=device) for v in self.sizes
        ]
        self.half_table = self.rends[0].half_table
        self.max_sigma = self.sizes[-1]
        self.device = self.rends[0].device

    def _buckets(self, cov: np.ndarray) -> np.ndarray:
        n = cov.shape[0]
        sig = (
            np.sqrt(np.clip(np.linalg.eigvalsh(cov)[:, -1], 0.0, None))
            if n
            else np.zeros(0)
        )
        if n and float(sig.max()) > self.max_sigma + 1e-9:
            raise ValueError(
                f"a source of sigma {float(sig.max()):.2f} px exceeds the largest size {self.max_sigma}"
            )
        return np.searchsorted(np.asarray(self.sizes) + 1e-9, sig)

    def render(self, zone, px, py, cov, x0, y0, S: int) -> torch.Tensor:
        cov = np.asarray(cov, np.float64).reshape(-1, 2, 2)
        b = self._buckets(cov)
        out = torch.zeros((cov.shape[0], S, S), dtype=torch.float64, device=self.device)
        for i, r in enumerate(self.rends):
            sel = np.flatnonzero(b == i)
            if sel.size:
                a = [np.asarray(v)[sel] for v in (zone, px, py, x0, y0)]
                out[torch.as_tensor(sel, device=self.device)] = r.render(
                    a[0], a[1], a[2], cov[sel], a[3], a[4], S
                )
        return out

    def own_stamps(self, zone, px, py, cov) -> SourceStamps:
        """Each source on its own grid of side 2 r + 1 about its nearest pixel, r = ceil(half_table + 5 size
        + 1/2) of its bucket: every pixel within its support (the table's half-width + 5 sigma)."""
        cov = np.asarray(cov, np.float64).reshape(-1, 2, 2)
        px, py, zone = (
            np.asarray(px, np.float64),
            np.asarray(py, np.float64),
            np.asarray(zone),
        )
        n = cov.shape[0]
        b = self._buckets(cov)
        slot, sx, sy = (np.zeros(n, np.int64) for _ in range(3))
        stamps = []
        for i, r in enumerate(self.rends):
            sel = np.flatnonzero(b == i)
            rad = int(math.ceil(r.half_table + 5.0 * self.sizes[i] + 0.5))
            ox = np.rint(px[sel]).astype(np.int64) - rad
            oy = np.rint(py[sel]).astype(np.int64) - rad
            slot[sel], sx[sel], sy[sel] = np.arange(sel.size), ox, oy
            stamps.append(
                r.render(zone[sel], px[sel], py[sel], cov[sel], ox, oy, 2 * rad + 1)
            )
        return SourceStamps(bucket=b, slot=slot, sx=sx, sy=sy, stamps=stamps)


# ====================================================================================== cells
def assign_cells(
    px: np.ndarray, py: np.ndarray, half: int, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cell of each atom at pixel (px, py): the pixels of its box (its nearest pixel +- `half`) that lie
    in the frame of `shape` (H, W) and are nearer to it than to any other atom whose box holds them (ties go
    to the lower index). The cells partition the union of the boxes.

    Returns the box origins x0, y0 (n,) and the cells as (n, S, S) masks [row = y], S = 2 half + 1."""
    H, W = shape
    S = 2 * int(half) + 1
    px, py = np.asarray(px, np.float64), np.asarray(py, np.float64)
    n = px.size
    x0 = np.rint(px).astype(np.int64) - half
    y0 = np.rint(py).astype(np.int64) - half
    if n == 0:
        return x0, y0, np.zeros((0, S, S), bool)
    ar = np.arange(S)
    xx = np.broadcast_to(x0[:, None, None] + ar[None, None, :], (n, S, S))
    yy = np.broadcast_to(y0[:, None, None] + ar[None, :, None], (n, S, S))
    inside = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
    d2 = (xx - px[:, None, None]) ** 2 + (yy - py[:, None, None]) ** 2
    pid = np.where(inside, yy * W + xx, -1).ravel()
    atom = np.repeat(np.arange(n), S * S)
    o = np.lexsort((atom, d2.ravel(), pid))  # by pixel, then distance, then atom
    po = pid[o]
    first = np.ones(o.size, bool)
    first[1:] = po[1:] != po[:-1]
    own = np.zeros(n * S * S, bool)
    own[o[first & (po >= 0)]] = True
    return x0, y0, own.reshape(n, S, S)


def faint_image(
    frame: "FrameData", pxy: np.ndarray, flux_pix: np.ndarray
) -> np.ndarray:
    """(H, W) the sum of point sources of total pixel flux `flux_pix` at `pxy`, each through the ePSF zone
    nearest it, the table interpolated bilinearly at the pixel centres (for sources below the noise, where
    its ~1 % error is negligible; `StampRenderer` for every column)."""
    H, W = frame.y.shape
    out = np.zeros(H * W)
    n = int(np.asarray(flux_pix).size)
    if n == 0:
        return out.reshape(H, W)
    z = frame.zones
    ov, M = int(z.osamp), int(z.table.shape[1])
    c = (M - 1) // 2
    R = int(math.ceil(c / ov))
    off = np.arange(-R, R + 1)
    zone = z.nearest(pxy[:, 0], pxy[:, 1])
    for i in range(0, n, 1 << 16):
        sl = slice(i, i + (1 << 16))
        px, py, f, zz = pxy[sl, 0], pxy[sl, 1], np.asarray(flux_pix)[sl], zone[sl]
        ix = np.rint(px).astype(np.int64)[:, None, None] + off[None, None, :]
        iy = np.rint(py).astype(np.int64)[:, None, None] + off[None, :, None]
        u = c + ov * (ix - px[:, None, None])
        v = c + ov * (iy - py[:, None, None])
        u0 = np.floor(u).astype(np.int64)
        v0 = np.floor(v).astype(np.int64)
        du, dv = u - u0, v - v0
        val = np.zeros(np.broadcast_shapes(u.shape, v.shape))
        for a, wa in ((0, 1 - dv), (1, dv)):
            for b, wb in ((0, 1 - du), (1, du)):
                uu, vv = u0 + b, v0 + a
                ok = (uu >= 0) & (uu < M) & (vv >= 0) & (vv < M)
                t = z.table[
                    zz[:, None, None], np.clip(vv, 0, M - 1), np.clip(uu, 0, M - 1)
                ]
                val += np.where(ok, t, 0.0) * wa * wb
        val *= f[:, None, None]
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        flat = np.broadcast_to(iy * W + ix, val.shape)
        np.add.at(out, flat[ok], val[ok])
    return out.reshape(H, W)


# ====================================================================================== the frame
@dataclass
class FrameData:
    """One SPHEREx frame as the unit builder needs it."""

    name: str
    y: np.ndarray  # (H, W) zodi-subtracted surface brightness [MJy/sr]
    mask: np.ndarray  # (H, W) bool, valid pixels
    var0: float  # flat sky variance per pixel
    wcs: Any  # sky_to_pixel_and_jacobian(r_arcsec (n, 2)) -> (p (n, 2), J (n, 2, 2) px per arcsec)
    lam_um: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
    ]  # (x, y) -> (lam, bw) [um]
    zones: EPSFZones
    epoch_yr: float = 0.0


def flat_sky_variance(var0: Any, mask: Any) -> float:
    """The loader's flat blank-sky variance: its value on the valid pixels (masked pixels hold a sentinel, so
    no single pixel can stand for it). Fails closed when the valid pixels disagree or there are none."""
    v = np.asarray(var0, np.float64)[np.asarray(mask, bool)]
    if v.size == 0:
        raise ValueError("no valid pixel")
    lo, hi = float(v.min()), float(v.max())
    if not (lo > 0.0 and np.isfinite(hi) and hi - lo <= 1e-6 * hi):
        raise ValueError(
            f"the sky variance is not flat on the valid pixels: [{lo:g}, {hi:g}]"
        )
    return float(np.median(v))


def load_frame(path: str, ra0_deg: float, dec0_deg: float) -> FrameData:
    """A whole SPHEREx L2 frame (`space_loaders.load_spherex_exposure`: zodi subtracted, fatal flags masked,
    flat blank-sky variance) with all its ePSF zones and its exact wavelength map."""
    import torchfits
    from audit_headers_s2 import eval_spherex_wcs_wave, read_header_upper
    from space_loaders import load_spherex_exposure

    b = load_spherex_exposure(path, ra0_deg=ra0_deg, dec0_deg=dec0_deg)
    e = b.exposure
    h1 = read_header_upper(path, 1)
    n = int(torchfits.read_num_hdus(path))
    wave = next(
        i
        for i in range(1, n)
        if str(torchfits.read_extname(path, i) or "").strip().upper() == "WCS-WAVE"
    )
    wt = torchfits.read(path, hdu=wave)
    wt = wt[0] if isinstance(wt, tuple) else wt
    return FrameData(
        name=e.name,
        y=np.asarray(e.y, np.float64),
        mask=np.asarray(e.mask, bool),
        var0=flat_sky_variance(e.var0, e.mask),
        wcs=e.wcs,
        lam_um=lambda x, y: eval_spherex_wcs_wave(h1, wt, x, y),
        zones=load_epsf_zones(path, h1),
        epoch_yr=float(e.epoch_yr),
    )


# ====================================================================================== storage
_STAT_KEYS = ("chi2_free", "dof_free", "n_pix", "n_faint", "n_too_large")


def save_units(
    path: str, name: str, units: list[dict[str, Any]], stats: dict[str, Any]
) -> None:
    """One frame's units and statistics as flat arrays (npz, written atomically)."""
    import os

    m = np.array([len(u["atoms"]) for u in units], np.int64)
    r = np.array([np.asarray(u["y"]).size for u in units], np.int64)

    def cat(k: str, dt: Any) -> np.ndarray:
        if not units:
            return np.zeros(0, dt)
        return np.concatenate([np.asarray(u[k], dt).reshape(-1) for u in units])

    tmp = path + ".part.npz"
    np.savez(
        tmp,
        name=np.array(name),
        cell=np.array([u["cell"] for u in units], np.int64),
        m=m,
        r=r,
        atoms=cat("atoms", np.int64),
        src=cat("src", np.int64),
        lam_um=cat("lam_um", np.float64),
        bw_um=cat("bw_um", np.float64),
        L=cat("L", np.float64),
        y=cat("y", np.float64),
        n_nb=np.array([u["n_nb"] for u in units], np.int64),
        chi2=np.array([u["chi2"] for u in units], np.float64),
        dof=np.array([u["dof"] for u in units], np.int64),
        stats=np.array([float(stats[k]) for k in _STAT_KEYS]),
        promote=np.asarray(stats.get("promote", np.zeros(0)), np.int64),
    )
    os.replace(tmp, path)


def load_units(
    path: str, exp_index: int = 0
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """(frame name, units with "exp" = `exp_index`, statistics) as `save_units` wrote them."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    units = []
    ia = il = iy = 0
    for u in range(d["m"].size):
        m, r = int(d["m"][u]), int(d["r"][u])
        units.append(
            {
                "exp": exp_index,
                "cell": int(d["cell"][u]),
                "atoms": d["atoms"][ia : ia + m],
                "src": d["src"][ia : ia + m],
                "lam_um": d["lam_um"][ia : ia + m],
                "bw_um": d["bw_um"][ia : ia + m],
                "L": d["L"][il : il + r * m].reshape(r, m),
                "y": d["y"][iy : iy + r],
                "n_nb": int(d["n_nb"][u]),
                "chi2": float(d["chi2"][u]),
                "dof": int(d["dof"][u]),
            }
        )
        ia, il, iy = ia + m, il + r * m, iy + r
    stats: dict[str, Any] = dict(zip(_STAT_KEYS, d["stats"].tolist()))
    stats["promote"] = d["promote"]
    return str(d["name"]), units, stats


# ====================================================================================== units
def frame_units(
    frame: FrameData,
    exp_index: int,
    pos_arcsec: np.ndarray,
    cov_arcsec2: np.ndarray,
    is_point: np.ndarray,
    kept: np.ndarray,
    prior: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    half: int = 4,
    sizes_pix: tuple[float, ...] = (0.25, 1.0, 4.0),
    faint_eps: float = 0.03,
    rel_tol: float = 1e-12,
    n_eff: np.ndarray | float = 1.0,
    kappa: float = 0.3,
    device: str = "cpu",
    work_bytes: float = 5e8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The units of one frame (one per fitted atom on it, its cell) and the frame's free-fit statistics.

    `pos_arcsec` (S, 2), `cov_arcsec2` (S, 2, 2), `is_point` (S,): every catalogue source on the fit's tangent
    plane; `kept` the indices of the fitted atoms; `prior(idx, lam_um)` -> (mean, var) of those sources'
    fluxes [MJy/sr arcsec^2] at the given wavelengths (var = inf: free). Returns units for
    `pair_system.build_pair_system` (atoms numbered by their position in `kept`; "cell" is the owner's) and
    {chi2_free, dof_free, n_pix, n_faint, n_too_large} summed over the frame, with "promote" (below).

    Faint neighbours: a source whose prior flux, at the ePSF's peak pixel value, stays below `faint_eps` of the
    pixel noise ((mu^2 + v) (peak fac)^2 < eps^2 s2) is not a column: its prior mean is rendered as a point
    (bilinear in the ePSF table) and subtracted from the frame, and its variance is left out. Each such
    source changes a pixel's variance by less than eps^2 v / (mu^2 + v) s2 and its rendering by ~1 % of
    eps s (test_faint_neighbours_change_the_units_by_less_than_their_bound).

    Neighbours and depth: a neighbour's prior error is the same in every visit at a given wavelength, so it
    does not average down over the frames as the noise does. A neighbour d marginalised with its prior biases
    the owner o's flux by up to sqrt(v_d) |a_o . a_d| / |a_o|^2, against the owner's full-depth error
    s / (|a_o| sqrt(n_eff_o)), where `n_eff` (per source, or one value) is the number of visits per spectral
    resolution element (~ visits / 100 for SPHEREx). Another fitted atom is therefore fitted jointly with the
    owner in its cell where

        sqrt(v_d n_eff_o) |a_o . a_d| > kappa s |a_o|,

    and marginalised with its prior elsewhere (both are the exact likelihood of the cell's fitted atoms; a
    joint fit costs a block between the two atoms in `spectral_normal_eq`). kappa = 0: every fitted atom that
    reaches the cell; inf: the owner alone. A source that is not fitted but passes the same test is listed
    in stats["promote"]: the kept set should hold it (the runner adds such sources and rebuilds). `work_bytes`
    bounds the memory of one batch of cells."""
    dev = torch.device(device)
    H, W = frame.y.shape
    S_all = pos_arcsec.shape[0]
    kept = np.asarray(kept, np.int64)
    kpos = np.full(S_all, -1, np.int64)
    kpos[kept] = np.arange(kept.size)
    n_eff_of = np.broadcast_to(np.asarray(n_eff, np.float64), (S_all,))
    if np.unique(kept).size != kept.size:
        raise ValueError("kept holds a source twice")
    p, J = frame.wcs.sky_to_pixel_and_jacobian(np.asarray(pos_arcsec, np.float64))
    fac = np.abs(J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0])  # px^2 per arcsec^2
    cov = np.einsum("nij,njk,nlk->nil", J, np.asarray(cov_arcsec2, np.float64), J)
    cov[np.asarray(is_point, bool)] = 0.0
    rend = SizedRenderer(frame.zones, sizes_pix, device=device)
    reach = rend.half_table + 5.0 * rend.max_sigma
    stats: dict[str, Any] = {
        "chi2_free": 0.0,
        "dof_free": 0.0,
        "n_pix": 0.0,
        "n_faint": 0.0,
        "n_too_large": 0.0,
        "promote": np.zeros(0, np.int64),
    }
    # sources whose light can reach the frame, with their priors at the frame's wavelength there
    near = np.flatnonzero(
        (p[:, 0] > -reach - 1)
        & (p[:, 0] < W - 0.5 + reach + 1)
        & (p[:, 1] > -reach - 1)
        & (p[:, 1] < H - 0.5 + reach + 1)
    )
    lam_src, bw_src = frame.lam_um(
        np.clip(p[near, 0], 0, W - 1), np.clip(p[near, 1], 0, H - 1)
    )
    mean_src, var_src = prior(near, np.asarray(lam_src))
    lam_of, bw_of, mu_of, v_of = (np.zeros(S_all) for _ in range(4))
    lam_of[near], bw_of[near] = np.asarray(lam_src), np.asarray(bw_src)
    mu_of[near], v_of[near] = mean_src, var_src
    sig_src = np.sqrt(np.clip(np.linalg.eigvalsh(cov[near])[:, -1], 0.0, None))
    # sources larger than the largest renderer (a nearby galaxy, a planetary nebula) are not modelled: the
    # pixels within the table's half-width + 3 sigma of them are masked, and they leave the scene (a fitted
    # one is not fitted in this frame)
    big = sig_src > rend.max_sigma
    stats["n_too_large"] = float(big.sum())
    if bool(big.any()):
        mask = frame.mask.copy()
        gy, gx = np.mgrid[0:H, 0:W]
        for b in np.flatnonzero(big):
            r = rend.half_table + 3.0 * sig_src[b]
            mask &= (gx - p[near[b], 0]) ** 2 + (gy - p[near[b], 1]) ** 2 > r * r
        frame = dataclasses.replace(frame, mask=mask)
        near, mean_src, var_src, sig_src = (
            near[~big],
            mean_src[~big],
            var_src[~big],
            sig_src[~big],
        )
    is_kept = kpos >= 0
    # one cell per fitted atom on the frame
    pn = p[near]
    owners = near[
        is_kept[near]
        & (pn[:, 0] > -0.5)
        & (pn[:, 0] < W - 0.5)
        & (pn[:, 1] > -0.5)
        & (pn[:, 1] < H - 0.5)
    ]
    x0, y0, own = assign_cells(p[owners, 0], p[owners, 1], half, (H, W))
    S = 2 * int(half) + 1
    ar = np.arange(S)
    yc = np.clip(y0[:, None, None] + ar[None, :, None], 0, H - 1)
    xc = np.clip(x0[:, None, None] + ar[None, None, :], 0, W - 1)
    valid = own & frame.mask[yc, xc]
    live = valid.reshape(len(owners), -1).any(1)
    owners, x0, y0, valid = owners[live], x0[live], y0[live], valid[live]
    if owners.size == 0:
        return [], stats
    reach_of = np.zeros(S_all)
    reach_of[near] = rend.half_table + 5.0 * sig_src
    peak = float(frame.zones.table.max())
    amp2 = (mean_src**2 + var_src) * (peak * fac[near]) ** 2
    explicit = (
        is_kept[near] | ~np.isfinite(var_src) | (amp2 > faint_eps**2 * frame.var0)
    )
    # faint sources whose light reaches a cell: the boxes dilated by the table's half-width
    R = int(math.ceil(rend.half_table)) + 1
    hit = np.zeros((H + 2 * R, W + 2 * R), bool)
    for bx, by in zip(x0.tolist(), y0.tolist()):
        # pixel q sits at hit index q + R; the dilated box [x0 - R, x0 + S - 1 + R] at [x0, x0 + S - 1 + 2 R]
        hit[
            max(by, 0) : min(by + S - 1 + 2 * R, H + 2 * R - 1) + 1,
            max(bx, 0) : min(bx + S - 1 + 2 * R, W + 2 * R - 1) + 1,
        ] = True
    fi = np.flatnonzero(~explicit)
    gx = np.clip(np.rint(p[near[fi], 0]).astype(np.int64) + R, 0, W + 2 * R - 1)
    gy = np.clip(np.rint(p[near[fi], 1]).astype(np.int64) + R, 0, H + 2 * R - 1)
    fi = fi[hit[gy, gx]]
    faint = near[fi]
    stats["n_faint"] = float(faint.size)
    y_eff = frame.y - faint_image(frame, p[faint], mean_src[fi] * fac[faint])
    # each cell's columns: the fitted atoms and the explicit neighbours whose light reaches its box
    expl = near[explicit]
    order = expl[np.argsort(p[expl, 0], kind="stable")]
    xs = p[order, 0]
    cols_k, cols_d = [], []
    for w in range(owners.size):
        lo = np.searchsorted(xs, x0[w] - reach - 0.5)
        hi = np.searchsorted(xs, x0[w] + S - 1 + reach + 0.5, side="right")
        cand = order[lo:hi]
        cx, cy, rr = p[cand, 0], p[cand, 1], reach_of[cand]
        cand = cand[
            (cx >= x0[w] - rr - 0.5)
            & (cx <= x0[w] + S - 1 + rr + 0.5)
            & (cy >= y0[w] - rr - 0.5)
            & (cy <= y0[w] + S - 1 + rr + 0.5)
        ]
        cols_k.append(cand[is_kept[cand]])
        cols_d.append(cand[~is_kept[cand]])
    # every column source rendered once, through the ePSF zone nearest it
    uniq = np.unique(np.concatenate(cols_k + cols_d))
    stamps = rend.own_stamps(
        frame.zones.nearest(p[uniq, 0], p[uniq, 1]), p[uniq, 0], p[uniq, 1], cov[uniq]
    )
    # the owner's column in its cell (valid pixels, flux units) and its norm
    P = S * S
    f64 = torch.float64
    vmask = torch.as_tensor(valid.reshape(owners.size, P), dtype=f64, device=dev)
    a_own = (
        stamps.gather(np.searchsorted(uniq, owners), x0, y0, S).reshape(-1, P) * vmask
    )
    a_own = a_own * torch.as_tensor(fac[owners], dtype=f64, device=dev)[:, None]
    norm_own = a_own.norm(dim=1).cpu().numpy()
    tol = kappa * math.sqrt(frame.var0) * np.where(norm_own > 0, norm_own, np.inf)
    neff_own = n_eff_of[owners]
    # another fitted atom is fitted jointly in a cell only where its prior error would bias the owner's flux by
    # more than `kappa` of the owner's full-depth error (see the docstring); elsewhere it is marginalised with
    # its prior like any other source
    pw = np.repeat(np.arange(owners.size), [len(k) for k in cols_k])
    pk = np.concatenate(cols_k)
    joint = pk == owners[pw]
    other = np.flatnonzero(~joint)
    if other.size:
        dot = np.zeros(other.size)
        step = max(1, int(work_bytes // (P * 8 * 4)))
        for c0 in range(0, other.size, step):
            o = other[c0 : c0 + step]
            g = stamps.gather(np.searchsorted(uniq, pk[o]), x0[pw[o]], y0[pw[o]], S)
            tw = torch.as_tensor(pw[o], device=dev)
            dot[c0 : c0 + o.size] = (
                (g.reshape(o.size, P) * a_own[tw]).sum(1).cpu().numpy()
            )
        k_o, w_o = pk[other], pw[other]
        v_o = v_of[k_o]
        bias = np.sqrt(np.where(np.isfinite(v_o), v_o, 0.0) * neff_own[w_o]) * np.abs(
            dot * fac[k_o]
        )
        joint[other] = ~np.isfinite(v_o) | (bias > tol[w_o])
    if not joint.all():
        cut = np.cumsum([len(k) for k in cols_k])[:-1]
        jk = np.split(joint, cut)
        cols_d = [np.concatenate([d, k[~j]]) for k, j, d in zip(cols_k, jk, cols_d)]
        cols_k = [k[j] for k, j in zip(cols_k, jk)]
    # batches of cells of similar column counts, each within `work_bytes`
    nk = np.array([len(k) for k in cols_k])
    nd = np.array([len(d) for d in cols_d])
    by_cols = np.argsort(nk + nd, kind="stable")
    units: list[dict[str, Any]] = []
    i = 0
    while i < by_cols.size:
        j, m, d = i, 0, 0
        while j < by_cols.size:
            m2, d2 = max(m, nk[by_cols[j]]), max(d, nd[by_cols[j]])
            if (
                j > i
                and (j + 1 - i) * P * (3 * P + 2 * m2 + 4 * d2 + 8) * 8 > work_bytes
            ):
                break
            m, d, j = m2, d2, j + 1
        sel = by_cols[i:j]
        units += _cell_units(
            frame, y_eff, exp_index, stamps, uniq, S, x0[sel], y0[sel], valid[sel], owners[sel],
            [cols_k[t] for t in sel], [cols_d[t] for t in sel], fac, kpos, mu_of, v_of, lam_of, bw_of,
            neff_own[sel], tol[sel], stats, rel_tol, dev,
        )  # fmt: skip
        i = j
    units.sort(key=lambda u: u["cell"])
    return units, stats


def _cell_units(frame, y_img, exp_index, stamps, uniq, S, x0, y0, valid, owners, cols_k, cols_d, fac, kpos,
                mu_of, v_of, lam_of, bw_of, neff_own, tol, stats, rel_tol, dev):  # fmt: skip
    """The units of a batch of cells (see the module docstring); accumulates the free-fit statistics."""
    H, W = frame.y.shape
    n_w = owners.size
    f64 = torch.float64
    P = S * S
    ar = np.arange(S)
    yc = np.clip(y0[:, None, None] + ar[None, :, None], 0, H - 1)
    xc = np.clip(x0[:, None, None] + ar[None, None, :], 0, W - 1)
    ypix = np.where(valid, y_img[yc, xc], 0.0).reshape(n_w, P)
    valid = valid.reshape(n_w, P)
    m_max = max(len(k) for k in cols_k)
    n_max = max(max(len(d) for d in cols_d), 1)
    # every column of every cell, cut from the sources' own stamps
    src = np.concatenate(
        [np.concatenate([k, d]) for k, d in zip(cols_k, cols_d)]
    ).astype(np.int64)
    wid = np.repeat(np.arange(n_w), [len(k) + len(d) for k, d in zip(cols_k, cols_d)])
    st = stamps.gather(np.searchsorted(uniq, src), x0[wid], y0[wid], S)
    st = st.reshape(-1, P) * torch.as_tensor(fac[src], dtype=f64, device=dev)[:, None]
    Ak = torch.zeros((n_w, P, m_max), dtype=f64, device=dev)
    Ad = torch.zeros((n_w, P, n_max), dtype=f64, device=dev)
    mu = torch.zeros((n_w, n_max), dtype=f64, device=dev)
    vv = torch.zeros((n_w, n_max), dtype=f64, device=dev)
    pos = 0
    for w, (k, d) in enumerate(zip(cols_k, cols_d)):
        Ak[w, :, : len(k)] = st[pos : pos + len(k)].T
        pos += len(k)
        Ad[w, :, : len(d)] = st[pos : pos + len(d)].T
        mu[w, : len(d)] = torch.as_tensor(mu_of[d], dtype=f64, device=dev)
        vv[w, : len(d)] = torch.as_tensor(v_of[d], dtype=f64, device=dev)
        pos += len(d)
    vt = torch.as_tensor(valid, device=dev)
    vf = vt.to(f64)
    y = torch.as_tensor(ypix, dtype=f64, device=dev)
    Ak, Ad = Ak * vf[:, :, None], Ad * vf[:, :, None]
    free = ~torch.isfinite(vv)
    # neighbours that are not fitted but would bias the owner beyond tolerance (`frame_units`: "promote")
    io = torch.as_tensor(
        [int(np.flatnonzero(k == o)[0]) for k, o in zip(cols_k, owners)], device=dev
    )
    a_o = Ak[torch.arange(n_w, device=dev), :, io]  # (n_w, P)
    vfin = torch.where(free, torch.zeros_like(vv), vv)
    neff = torch.as_tensor(neff_own, dtype=f64, device=dev)[:, None]
    bias = (vfin * neff).sqrt() * torch.einsum("wpd,wp->wd", Ad, a_o).abs()
    over = (bias > torch.as_tensor(tol, dtype=f64, device=dev)[:, None]).cpu().numpy()
    if over.any():
        ws, ds = np.nonzero(over)
        stats["promote"] = np.union1d(
            stats["promote"], [cols_d[w][d] for w, d in zip(ws, ds)]
        )
    fin_v = torch.where(free, torch.zeros_like(vv), vv)
    fin_mu = torch.where(free, torch.zeros_like(mu), mu)
    y = (y - torch.einsum("wpd,wd->wp", Ad, fin_mu)) * vf
    # Sigma = s2 I + A_d V A_d^T on valid pixels, identity on the others (their rows are zero everywhere)
    Sig = (Ad * fin_v[:, None, :]) @ Ad.transpose(1, 2)
    Sig.diagonal(dim1=1, dim2=2).add_(
        torch.where(vt, torch.full_like(vf, frame.var0), torch.ones_like(vf))
    )
    Rc = torch.linalg.cholesky(Sig)
    del Sig
    yw = torch.linalg.solve_triangular(Rc, y[:, :, None], upper=False)[:, :, 0]
    Akw = torch.linalg.solve_triangular(Rc, Ak, upper=False)
    # the free directions: the background and the neighbours without a prior (their columns first)
    nf = free.sum(1)
    f_max = int(nf.max()) if n_w else 0
    first = torch.argsort((~free).to(torch.int8), dim=1, stable=True)[:, :f_max]
    Afree = torch.cat(
        [
            vf[:, :, None],
            torch.gather(Ad, 2, first[:, None, :].expand(n_w, P, f_max))
            * (torch.arange(f_max, device=dev)[None] < nf[:, None])[:, None, :],
        ],
        2,
    )
    Afw = torch.linalg.solve_triangular(Rc, Afree, upper=False)
    del Rc, Ad
    U, sv, _ = torch.linalg.svd(Afw, full_matrices=False)
    keep_dir = sv > math.sqrt(rel_tol) * sv.amax(1, keepdim=True).clamp(min=1e-300)
    Uk = U * keep_dir[:, None, :]
    yw = yw - torch.einsum("wpr,wr->wp", Uk, torch.einsum("wpr,wp->wr", Uk, yw))
    Akw = Akw - torch.einsum("wpr,wrk->wpk", Uk, torch.einsum("wpr,wpk->wrk", Uk, Akw))
    G = (Akw.transpose(1, 2) @ Akw).cpu().numpy()
    b = torch.einsum("wpk,wp->wk", Akw, yw).cpu().numpy()
    yy2 = (yw * yw).sum(1).cpu().numpy()
    n_valid = vt.sum(1).cpu().numpy()
    n_free = keep_dir.sum(1).cpu().numpy()
    units = []
    for w in range(n_w):
        m = len(cols_k[w])
        Gw, bw = G[w, :m, :m], b[w, :m]
        nz = (
            np.diag(Gw) > 0.0
        )  # fitted atoms whose light reaches the cell's valid pixels
        Gw, bw, ks = Gw[np.ix_(nz, nz)], bw[nz], cols_k[w][nz]
        ev, Q = np.linalg.eigh(0.5 * (Gw + Gw.T))
        ok = ev > rel_tol * max(float(ev.max()) if ev.size else 0.0, 1e-300)
        sq = np.sqrt(ev[ok])
        L = sq[:, None] * Q[:, ok].T
        yt = (Q[:, ok].T @ bw) / sq
        c2 = float(yy2[w]) - float(yt @ yt)
        dof = int(n_valid[w]) - int(n_free[w]) - int(ok.sum())
        stats["chi2_free"] += c2
        stats["dof_free"] += dof
        stats["n_pix"] += int(n_valid[w])
        if not ok.any():
            continue
        units.append(
            {
                "exp": exp_index,
                "cell": int(kpos[owners[w]]),
                "atoms": kpos[ks],
                "L": L,
                "y": yt,
                "lam_um": lam_of[ks],
                "bw_um": bw_of[ks],
                "src": ks,
                "n_nb": len(cols_d[w]),
                "chi2": c2,
                "dof": dof,
            }
        )
    return units
