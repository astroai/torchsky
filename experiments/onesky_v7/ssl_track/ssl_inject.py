"""Injection probe of the pixel port: how much of a synthetic source a prediction recovers.

Sources are added to every band's coadd (noise-free, so the data noise is the coadd's own),
and the held-out band is predicted twice on the same pixels, with and without them. The
recovered flux is the aperture sum of the difference of the two predictions; the injected
flux is the aperture sum of the source rendered in that band. Their ratio is 1 for a method
that recovers the source and 0 for one blind to it; plain blind-spot denoisers recover
about a third of faint flux, which is the failure this probe exists to catch. The same
difference for the controls (cross-band OLS under band holdout, block kriging under block
holdout) shows what a linear colour model or the band's own surroundings give.

Sources: circular Gaussians of intrinsic sigma `size` (0 is a point source) convolved with
each band's PSF taken as a Gaussian of the coadd's PSF half-light radius (sigma = r50 /
1.1774), with power-law SEDs f_nu proportional to lambda^beta at the bandpass's geometric
centre, normalised to AB magnitude `mag` in the target band. Pixel values are the profile
averaged over a 4 x 4 sub-pixel grid times the pixel area. The Gaussian PSF is an
approximation of the real one; the flux ratio depends on the PSF mainly through the
aperture fraction, which the injected-flux sum uses as well.

Placement: a lattice of spacing `spacing` (default: the window plus both stamps and the
aperture, so no window sees two sources), jittered by up to a quarter spacing, kept where the
position's sky cell is in the scored split and every band covers it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from ssl_embed import _owner, aperture_weights, band_key, band_order
from ssl_geometry import ExposureView
from ssl_regions import SkySplit

AB_NJY_ZP = 31.4
R50_PER_SIGMA = 1.1774100225154747
STAMP_SIGMAS = 5.0
SUB = 4


def band_lambda_um(v: ExposureView) -> float:
    lo, hi = v.meta.band_edges_um
    return math.sqrt(float(lo) * float(hi))


@dataclass
class InjectionSet:
    r: np.ndarray  # (N, 2) tangent offsets [arcsec]
    mag: np.ndarray  # (N,) AB in the target band
    beta: np.ndarray  # (N,) SED slope
    size: np.ndarray  # (N,) intrinsic sigma [arcsec]

    def __len__(self) -> int:
        return len(self.r)

    def flux_njy(self, lam_um: float, lam_target_um: float) -> np.ndarray:
        f_t = 10.0 ** (-0.4 * (self.mag - AB_NJY_ZP))
        return f_t * (lam_um / lam_target_um) ** self.beta


def place_injections(
    views: list[ExposureView],
    split: SkySplit,
    which: str,
    spacing_arcsec: float,
    *,
    n_max: int,
    mag_range: tuple[float, float],
    betas: tuple[float, ...],
    sizes: tuple[float, ...],
    seed: int = 0,
) -> InjectionSet:
    rng = np.random.default_rng(seed)
    cs = np.concatenate([v.corners_sky for v in views])
    lo, hi = cs.min(0), cs.max(0)
    gx = np.arange(lo[0] + 0.5 * spacing_arcsec, hi[0], spacing_arcsec)
    gy = np.arange(lo[1] + 0.5 * spacing_arcsec, hi[1], spacing_arcsec)
    XX, YY = np.meshgrid(gx, gy)
    r = np.stack([XX.ravel(), YY.ravel()], -1)
    r = r + rng.uniform(-0.25, 0.25, r.shape) * spacing_arcsec
    k = split.split_index_of_cells(split.cells_of_offsets(r))
    r = r[k == split.names.index(which)]
    for b in band_order(views):
        r = r[_owner([v for v in views if band_key(v) == b], r) >= 0]
    if len(r) > n_max:
        r = r[np.sort(rng.choice(len(r), n_max, replace=False))]
    n = len(r)
    return InjectionSet(
        r=r,
        mag=rng.uniform(mag_range[0], mag_range[1], n),
        beta=rng.choice(np.asarray(betas, dtype=np.float64), n),
        size=rng.choice(np.asarray(sizes, dtype=np.float64), n),
    )


def render_stamp(
    view: ExposureView, r: np.ndarray, flux: float, sigma_arcsec: float
) -> tuple[int, int, np.ndarray]:
    """(y0, x0, stamp) of a circular Gaussian of total `flux` and `sigma_arcsec` at sky
    offset r, in the view's pixel units (flux per pixel), clipped to the detector."""
    p = view.sky_to_pix(r[None])[0]
    J = view.jacobian_at(r)
    Jinv = np.linalg.inv(J)
    area = abs(float(np.linalg.det(Jinv)))  # arcsec^2 per pixel
    ext = STAMP_SIGMAS * sigma_arcsec * float(np.linalg.norm(J, 2)) + 1.0
    ya = max(int(math.floor(p[1] - ext)), 0)
    yb = min(int(math.ceil(p[1] + ext)) + 1, view.H)
    xa = max(int(math.floor(p[0] - ext)), 0)
    xb = min(int(math.ceil(p[0] + ext)) + 1, view.W)
    if yb <= ya or xb <= xa:
        return 0, 0, np.zeros((0, 0))
    s = (np.arange(SUB) + 0.5) / SUB - 0.5
    ys = (np.arange(ya, yb)[:, None] + s[None, :]).ravel() - p[1]
    xs = (np.arange(xa, xb)[:, None] + s[None, :]).ravel() - p[0]
    DX, DY = np.meshgrid(xs, ys)
    ox = Jinv[0, 0] * DX + Jinv[0, 1] * DY
    oy = Jinv[1, 0] * DX + Jinv[1, 1] * DY
    dens = np.exp(-0.5 * (ox**2 + oy**2) / sigma_arcsec**2) / (
        2.0 * math.pi * sigma_arcsec**2
    )
    h, w = yb - ya, xb - xa
    return ya, xa, flux * area * dens.reshape(h, SUB, w, SUB).mean(axis=(1, 3))


class InjectedView:
    """A view whose `read_box` adds rendered stamps; everything else is the base view's.

    The stamps are noiseless (the probe differences two predictions, so the base noise
    cancels). Where the variance plane holds the sources' own Poisson variance (HSC), it
    grows by `var_per_flux` times the injected flux, the slope at which the plane follows
    its image (`ssl_coadds.variance_tracking`), so a bright injection looks like a real
    source of that flux to the model's variance features."""

    def __init__(
        self,
        base: ExposureView,
        stamps: list[tuple[int, int, np.ndarray]],
        var_per_flux: float = 0.0,
    ):
        self._base = base
        self._var_per_flux = max(float(var_per_flux), 0.0)
        self._stamps = [s for s in stamps if s[2].size]
        self._bb = np.array(
            [
                (y0, y0 + st.shape[0], x0, x0 + st.shape[1])
                for y0, x0, st in self._stamps
            ],
            dtype=np.int64,
        ).reshape(-1, 4)

    def __getattr__(self, k: str) -> Any:
        return getattr(self._base, k)

    def read_box(self, y0: int, y1: int, x0: int, x1: int):
        y, ok, v = self._base.read_box(y0, y1, x0, x1)
        bb = self._bb
        hit = np.flatnonzero(
            (bb[:, 0] < y1) & (bb[:, 1] > y0) & (bb[:, 2] < x1) & (bb[:, 3] > x0)
        )
        if not len(hit):
            return y, ok, v
        y = np.array(y, dtype=np.float64, copy=True)
        add = np.zeros_like(y)
        for i in hit:
            sy, sx, st = self._stamps[i]
            a0, a1 = max(sy, y0), min(sy + st.shape[0], y1)
            b0, b1 = max(sx, x0), min(sx + st.shape[1], x1)
            add[a0 - y0 : a1 - y0, b0 - x0 : b1 - x0] += st[
                a0 - sy : a1 - sy, b0 - sx : b1 - sx
            ]
        y += add
        if self._var_per_flux > 0.0:
            v = np.asarray(v, dtype=np.float64) + self._var_per_flux * np.maximum(
                add, 0.0
            )
        return y, ok, v


def inject(
    views: list[ExposureView],
    inj: InjectionSet,
    target_band: str,
    var_per_flux: dict[str, float] | None = None,
) -> tuple[list[InjectedView], dict[str, list[tuple[int, int, np.ndarray]]]]:
    """Injected copies of all views, and the stamps per view name. `var_per_flux` maps a
    band (`band_key`) to its variance planes' slope on flux (absent: 0)."""
    tv = [v for v in views if v.meta.band == target_band or band_key(v) == target_band]
    if not tv:
        raise ValueError(f"no view of target band {target_band}")
    lam_t = band_lambda_um(tv[0])
    out, stamps = [], {}
    for v in views:
        f = inj.flux_njy(band_lambda_um(v), lam_t)
        s_psf = v.psf_r50_arcsec / R50_PER_SIGMA
        st = [
            render_stamp(v, inj.r[i], float(f[i]), math.hypot(inj.size[i], s_psf))
            for i in range(len(inj))
        ]
        stamps[v.name] = st
        out.append(InjectedView(v, st, (var_per_flux or {}).get(band_key(v), 0.0)))
    return out, stamps


def stamp_on_box(
    stamps: list[tuple[int, int, np.ndarray]], box: tuple[int, int, int, int]
) -> np.ndarray:
    y0, y1, x0, x1 = box
    out = np.zeros((y1 - y0, x1 - x0))
    for sy, sx, st in stamps:
        if not st.size:
            continue
        a0, a1 = max(sy, y0), min(sy + st.shape[0], y1)
        b0, b1 = max(sx, x0), min(sx + st.shape[1], x1)
        if a1 > a0 and b1 > b0:
            out[a0 - y0 : a1 - y0, b0 - x0 : b1 - x0] += st[
                a0 - sy : a1 - sy, b0 - sx : b1 - sx
            ]
    return out


def aperture_box(
    view: ExposureView, r: np.ndarray, radius_arcsec: float
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Detector box around the aperture and its weights, or None when it leaves the
    detector."""
    p = view.sky_to_pix(r[None])[0]
    J = view.jacobian_at(r)
    ext = radius_arcsec * float(np.linalg.norm(J, 2)) + 1.0
    ya, yb = int(math.floor(p[1] - ext)), int(math.ceil(p[1] + ext)) + 1
    xa, xb = int(math.floor(p[0] - ext)), int(math.ceil(p[0] + ext)) + 1
    if ya < 0 or xa < 0 or yb > view.H or xb > view.W:
        return None
    W = aperture_weights(p, np.linalg.inv(J), radius_arcsec, ya, xa, yb - ya, xb - xa)
    return (ya, yb, xa, xb), W


def summarize(
    rows: dict[str, np.ndarray],
    methods: list[str],
    mag_edges: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Median recovered/injected ratio per method, overall, per magnitude bin and per SED
    slope, with a bootstrap over injections (each sits alone in its windows)."""
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for m in methods:
        ratio = rows[f"rec_{m}"] / rows["injected"]
        ok = np.isfinite(ratio)

        def stat(sel: np.ndarray) -> dict[str, Any]:
            x = ratio[sel & ok]
            if len(x) == 0:
                return {"n": 0}
            boots = np.median(rng.choice(x, (n_boot, len(x)), replace=True), axis=1)
            return {
                "n": int(len(x)),
                "median": float(np.median(x)),
                "median_ci68": np.percentile(boots, [16, 84]).tolist(),
                "p16_p84": np.percentile(x, [16, 84]).tolist(),
            }

        res: dict[str, Any] = {"all": stat(np.ones_like(ok))}
        res["by_mag"] = [
            {
                "mag": [float(a), float(b)],
                **stat((rows["mag"] >= a) & (rows["mag"] < b)),
            }
            for a, b in zip(mag_edges[:-1], mag_edges[1:])
        ]
        res["by_beta"] = {
            str(float(bv)): stat(rows["beta"] == bv) for bv in np.unique(rows["beta"])
        }
        res["by_size"] = {
            str(float(sv)): stat(rows["size"] == sv) for sv in np.unique(rows["size"])
        }
        out[m] = res
    return out


TAIL_KS = (3.0, 5.0)
SNR_EDGES = (-np.inf, 1.0, 5.0, 20.0, np.inf)


def residual_tails(
    rows: dict[str, np.ndarray],
    methods: list[str],
    *,
    class_by: str | None = None,
    ks: tuple[float, ...] = TAIL_KS,
    edges: tuple[float, ...] = SNR_EDGES,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Invented and missed light at the injection positions before injection.

    The positions are a jittered lattice over the scored cells, not chosen from the data, so
    they sample the sky as it is. At each, z = (predicted - observed aperture flux) / aperture
    noise: a method that invents light has an excess of z > k, one that misses real light an
    excess of z < -k (both rates are about 1.3e-3 at k = 3 for an exact mean). Classes are on
    the aperture S/N of `class_by`'s prediction (a function of the context only, so not of the
    data noise). Intervals: bootstrap over positions.
    """
    rng = np.random.default_rng(seed)
    noise = rows["noise"]
    ok = np.isfinite(noise) & (noise > 0) & np.isfinite(rows["data_base"])
    cls = np.zeros(len(noise), dtype=np.int64)
    if class_by is not None:
        s = rows[f"base_{class_by}"] / np.where(ok, noise, 1.0)
        cls = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2)

    def rates(z: np.ndarray) -> dict[str, Any]:
        if len(z) == 0:
            return {"n": 0}
        boots = rng.integers(0, len(z), (n_boot, len(z)))
        out: dict[str, Any] = {"n": int(len(z))}
        for k in ks:
            for name, hit in (("invented", z > k), ("missed", z < -k)):
                b = hit[boots].mean(axis=1)
                out[f"{name}_{k:g}sigma"] = float(hit.mean())
                out[f"{name}_{k:g}sigma_ci68"] = np.percentile(b, [16, 84]).tolist()
        out["median_z"] = float(np.median(z))
        return out

    res: dict[str, Any] = {"class_by": class_by, "methods": {}}
    for m in methods:
        z = (rows[f"base_{m}"] - rows["data_base"]) / np.where(ok, noise, 1.0)
        good = ok & np.isfinite(z)
        r: dict[str, Any] = {"all": rates(z[good])}
        if class_by is not None:
            r["by_class"] = [
                {
                    "s": [float(edges[c]), float(edges[c + 1])],
                    **rates(z[good & (cls == c)]),
                }
                for c in range(len(edges) - 1)
            ]
        res["methods"][m] = r
    return res
