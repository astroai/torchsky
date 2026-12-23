"""Controls of the self-supervised track: a resampled inverse-variance coadd (exposures), a
linear cross-band colour model (coadds, `fit_crossband`, `crossband_control`), and for the
block holdout the cross-band model plus kriging of the band's own residual from a ring
around the block (`fit_block_control`, `block_control`).

The coadd predicts a held-out exposure from the other exposures of the same band, without
the target's data: each target pixel centre is mapped to the sky, then into every same-band
context exposure (never one from the target's exchangeable unit), the context pixels are
bilinearly interpolated there and the interpolated values are averaged with inverse-variance
weights. The predictive variance is the target's own noise law at the predicted mean plus the
variance of that mean.

Interpolation is on the native grids, nothing is drizzled. Counts-per-pixel data (no
`surface_brightness`) are converted through the exact pixel areas of both detectors.
PSF differences between exposures of one band are not modelled: this is a control, the
simplest honest predictor a learned model must beat.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ssl_geometry import ExposureView


@dataclass
class ControlPrediction:
    """Full-detector prediction of one exposure (NaN where not predicted)."""

    name: str
    mean: np.ndarray  # (H, W)
    var: (
        np.ndarray
    )  # (H, W) predictive variance: noise law at the mean + variance of the mean
    var_mean: np.ndarray  # (H, W) variance of the mean alone
    valid: np.ndarray  # (H, W) bool
    n_contrib: np.ndarray  # (H, W) int, context exposures contributing to each pixel


def _area_arcsec2(J: np.ndarray) -> np.ndarray:
    """Pixel area [arcsec^2] from d(pixel)/d(sky) Jacobians (N, 2, 2)."""
    return 1.0 / np.abs(np.linalg.det(J))


def bilinear_sample(
    view: ExposureView, p_xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear value and its noise variance at pixel positions (N, 2) as (x, y).

    A sample is valid only when its four neighbours are valid pixels (mask, finite data,
    positive variance); no extrapolation past the outer pixel centres.
    """
    x, y = p_xy[:, 0], p_xy[:, 1]
    inside = (x >= 0) & (x <= view.W - 1) & (y >= 0) & (y <= view.H - 1)
    xs = np.clip(np.floor(x).astype(np.int64), 0, view.W - 2)
    ys = np.clip(np.floor(y).astype(np.int64), 0, view.H - 2)
    tx = np.clip(x - xs, 0.0, 1.0)
    ty = np.clip(y - ys, 0.0, 1.0)
    val = np.zeros(x.shape)
    var = np.zeros(x.shape)
    ok = inside.copy()
    if not np.any(inside):
        return val, var, ok
    # One read of the box spanned by the inside samples' neighbours (lazy views read windows).
    by0, by1 = int(ys[inside].min()), int(ys[inside].max()) + 2
    bx0, bx1 = int(xs[inside].min()), int(xs[inside].max()) + 2
    yb, good_pix, vb = view.read_box(by0, by1, bx0, bx1)
    ysl = np.clip(ys - by0, 0, by1 - by0 - 2)
    xsl = np.clip(xs - bx0, 0, bx1 - bx0 - 2)
    for dy, dx, w in (
        (0, 0, (1 - tx) * (1 - ty)),
        (0, 1, tx * (1 - ty)),
        (1, 0, (1 - tx) * ty),
        (1, 1, tx * ty),
    ):
        yy, xx = ysl + dy, xsl + dx
        g = good_pix[yy, xx]
        ok &= g | (w == 0.0)
        val += w * np.where(g, yb[yy, xx], 0.0)
        var += w * w * np.where(g, vb[yy, xx], 0.0)
    return val, var, ok


def law_variance_view(
    view: ExposureView, mu: np.ndarray, var0: np.ndarray
) -> np.ndarray:
    """The Stage One variance law of `view` at mean `mu` with level variance `var0` (numpy)."""
    law = view.var_law
    d = np.asarray(mu, dtype=np.float64) - law["var0_level"]
    up = np.maximum(d, 0.0)
    V = var0 + law["gain_inv"] * up + law["model_err_frac"] ** 2 * up * up
    if law["var0_level"] > 0 and law["var0_photon"] > 0:
        down = np.clip(-d, 0.0, law["var0_level"]) / law["var0_level"]
        V = np.where(var0 > law["var0_photon"], V - law["var0_photon"] * down, V)
    return V


def coadd_control(
    target: ExposureView,
    pool: list[ExposureView],
    *,
    region: np.ndarray | None = None,
    chunk: int = 1 << 18,
) -> ControlPrediction:
    """Inverse-variance coadd of same-band exposures resampled onto the target's pixels.

    `region` (H, W) bool limits the pixels predicted (default: every valid target pixel).
    Context exposures from the target's exchangeable unit are never used.
    """
    H, W = target.H, target.W
    _, ok_t, var0_t = target.read_box(0, H, 0, W)
    region = ok_t if region is None else (np.asarray(region, dtype=bool) & ok_t)
    ctx = [
        v
        for v in pool
        if v is not target
        and v.meta.unit != target.meta.unit
        and v.meta.band == target.meta.band
        and v.meta.instrument == target.meta.instrument
    ]
    mean = np.full((H, W), np.nan)
    var_mean = np.full((H, W), np.nan)
    ncon = np.zeros((H, W), dtype=np.int64)
    iy_all, ix_all = np.nonzero(region)
    sb_t = bool(getattr(target.spec, "surface_brightness", False))
    for s in range(0, iy_all.size, chunk):
        iy, ix = iy_all[s : s + chunk], ix_all[s : s + chunk]
        r = target.pix_to_sky(iy, ix)
        sw = np.zeros(iy.size)
        swv = np.zeros(iy.size)
        n = np.zeros(iy.size, dtype=np.int64)
        area_t = None
        if not sb_t:
            _, Jt = target.wcs.sky_to_pixel_and_jacobian(r)
            area_t = _area_arcsec2(np.asarray(Jt))
        for c in ctx:
            # Prefilter by the context detector's sky bounding box.
            lo, hi = c.corners_sky.min(axis=0), c.corners_sky.max(axis=0)
            near = np.all((r >= lo - 1.0) & (r <= hi + 1.0), axis=1)
            if not np.any(near):
                continue
            idx = np.flatnonzero(near)
            p, Jc = c.wcs.sky_to_pixel_and_jacobian(r[idx])
            v, vv, ok = bilinear_sample(c, np.asarray(p))
            if not np.any(ok):
                continue
            if not sb_t:
                fac = area_t[idx] / _area_arcsec2(np.asarray(Jc))
                v, vv = v * fac, vv * fac * fac
            w = np.where(ok, 1.0 / np.where(ok, vv, 1.0), 0.0)
            sw[idx] += w
            swv[idx] += w * v
            n[idx] += ok
        got = sw > 0
        mean[iy[got], ix[got]] = swv[got] / sw[got]
        var_mean[iy[got], ix[got]] = 1.0 / sw[got]
        ncon[iy, ix] = n
    valid = np.isfinite(mean)
    var = np.full((H, W), np.nan)
    var[valid] = law_variance_view(target, mean[valid], var0_t[valid]) + var_mean[valid]
    return ControlPrediction(
        name=target.name,
        mean=mean,
        var=var,
        var_mean=var_mean,
        valid=valid,
        n_contrib=ncon,
    )


# ---------------------------------------------------------------------------------------
# Cross-band control for coadds: a linear colour model of the held-out band.
# ---------------------------------------------------------------------------------------


# The extra variance model of the cross-band fits, recorded in their cache identity so fits
# made under another model are refitted.
EXTRA_VARIANCE_MODEL = "s0+k2*m^2, corrected moments"


@dataclass
class CrossBandFit:
    """y_target = sum_k a_k x_k + b, with an extra variance s0^2 + k^2 m^2 beyond the noise,
    m the noise-free prediction (`scatter0` = s0^2, `scatter_frac2` = k^2)."""

    bands: list[str]
    coef: np.ndarray  # (K,)
    intercept: float
    scatter0: float  # s0^2 [target units^2]
    n_pix: int
    method: str = "ols"
    scatter_frac2: float = 0.0  # k^2 [dimensionless]

    def as_dict(self) -> dict:
        return {
            "bands": self.bands,
            "coef": [float(c) for c in self.coef],
            "intercept": self.intercept,
            "scatter0": self.scatter0,
            "scatter_frac2": self.scatter_frac2,
            "n_pix": self.n_pix,
            "method": self.method,
        }

    def extra_variance(self, mu: np.ndarray, vx: np.ndarray) -> np.ndarray:
        """At predictions `mu` with regressor noise variance `vx`: m^2 estimated by
        max(mu^2 - vx, 0)."""
        m2 = np.maximum(np.square(mu) - vx, 0.0)
        return self.scatter0 + self.scatter_frac2 * m2

    def apply(
        self, X: np.ndarray, XV: np.ndarray, have: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """On regressors (N, K) sampled by `crossband_sample` with their coverage `have`:
        the mean, its noise variance from the regressors, the extra variance, validity
        (every band present) and the number of bands used, per pixel."""
        ok = np.all(have, axis=1)
        mu = X @ self.coef + self.intercept
        vx = XV @ (self.coef**2)
        return (
            mu,
            vx,
            self.extra_variance(mu, vx),
            ok,
            np.full(len(mu), len(self.bands)),
        )


@dataclass
class CrossBandPatterns:
    """One colour model per coverage pattern of the other bands.

    Surveys do not cover the same sky (UltraVISTA and the CLAUDS u* tiles cover part of the
    HSC COSMOS patches), so a pixel's regressors are the bands that cover it. For each set of
    bands seen on the training pixels, `fits` holds the best linear predictor from exactly
    those bands, fitted on the training pixels with exactly that coverage (the conditional
    model, not the full model with bands set to zero). A pixel takes its own pattern's model,
    or, if that pattern had too few training pixels, the fitted pattern with the most bands
    among the subsets of its own (ties: more training pixels); without one it stays invalid.
    Keys are bit masks over `bands` (bit k: bands[k] present)."""

    bands: list[str]
    fits: dict[int, CrossBandFit]
    method: str = "ols"
    skipped: dict[str, str] = field(default_factory=dict)

    @property
    def n_pix(self) -> int:
        return int(sum(f.n_pix for f in self.fits.values()))

    def _names(self, mask: int) -> str:
        return "+".join(b for k, b in enumerate(self.bands) if mask >> k & 1) or "none"

    def choose(self, mask: int) -> int | None:
        """The fitted pattern a pixel with coverage `mask` uses (None: no fitted subset)."""
        best = None
        for f, fit in self.fits.items():
            if f & ~mask:
                continue
            key = (bin(f).count("1"), fit.n_pix)
            if best is None or key > best[0]:
                best = (key, f)
        return None if best is None else best[1]

    def apply(
        self, X: np.ndarray, XV: np.ndarray, have: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """As `CrossBandFit.apply`, each pixel with the model of its coverage pattern."""
        n = X.shape[0]
        mu, vx, s0 = np.full(n, np.nan), np.zeros(n), np.zeros(n)
        nb = np.zeros(n, dtype=np.int64)
        ok = np.zeros(n, dtype=bool)
        masks = np.asarray(have, dtype=np.int64) @ (1 << np.arange(len(self.bands)))
        for m in np.unique(masks):
            f = self.choose(int(m))
            if f is None:
                continue
            idx = np.flatnonzero(masks == m)
            cols = [k for k in range(len(self.bands)) if f >> k & 1]
            fit = self.fits[f]
            mu[idx] = X[np.ix_(idx, cols)] @ fit.coef + fit.intercept
            vx[idx] = XV[np.ix_(idx, cols)] @ (fit.coef**2)
            s0[idx] = fit.extra_variance(mu[idx], vx[idx])
            nb[idx] = len(cols)
            ok[idx] = True
        return mu, vx, s0, ok, nb

    def as_dict(self) -> dict:
        return {
            "bands": self.bands,
            "method": self.method,
            "n_pix": self.n_pix,
            "patterns": {
                self._names(m): f.as_dict() for m, f in sorted(self.fits.items())
            },
            "skipped": self.skipped,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CrossBandPatterns":
        """Inverse of `as_dict` (extra keys ignored)."""
        bands = list(d["bands"])
        fits = {}
        for f in d["patterns"].values():
            mask = sum(1 << bands.index(b) for b in f["bands"])
            fits[mask] = CrossBandFit(
                bands=list(f["bands"]),
                coef=np.asarray(f["coef"], dtype=np.float64),
                intercept=float(f["intercept"]),
                scatter0=float(f["scatter0"]),
                n_pix=int(f["n_pix"]),
                method=str(f["method"]),
                scatter_frac2=float(f.get("scatter_frac2", 0.0)),
            )
        return cls(bands, fits, str(d["method"]), dict(d.get("skipped", {})))


def crossband_regressors(
    target: ExposureView,
    groups: dict[str, list[ExposureView]],
    iy: np.ndarray,
    ix: np.ndarray,
    *,
    chunk: int = 1 << 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`crossband_sample` with validity where every band covers the pixel."""
    X, XV, have = crossband_sample(target, groups, iy, ix, chunk=chunk)
    return X, XV, np.all(have, axis=1)


def crossband_sample(
    target: ExposureView,
    groups: dict[str, list[ExposureView]],
    iy: np.ndarray,
    ix: np.ndarray,
    *,
    chunk: int = 1 << 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Other bands sampled at the target's pixel centres: values (N, K), variances (N, K) and
    coverage (N, K), in the target's flux-per-pixel units. Bands are taken in sorted order;
    within a band the first view with a valid sample wins (overlapping patches of one stack
    hold the same pixels). Pixels are taken in row-major chunks so that each read of another
    band spans a strip, not the whole patch."""
    iy, ix = np.asarray(iy).ravel(), np.asarray(ix).ravel()
    if iy.size > chunk:
        order = np.lexsort((ix, iy))
        X = np.zeros((iy.size, len(groups)))
        XV = np.zeros((iy.size, len(groups)))
        have = np.zeros((iy.size, len(groups)), dtype=bool)
        for s in range(0, iy.size, chunk):
            o = order[s : s + chunk]
            X[o], XV[o], have[o] = crossband_sample(
                target, groups, iy[o], ix[o], chunk=chunk
            )
        return X, XV, have
    r = target.pix_to_sky(iy, ix)
    n = r.shape[0]
    keys = sorted(groups)
    X = np.zeros((n, len(keys)))
    XV = np.zeros((n, len(keys)))
    have = np.zeros((n, len(keys)), dtype=bool)
    sb_t = bool(getattr(target.spec, "surface_brightness", False))
    area_t = None
    if not sb_t:
        _, Jt = target.wcs.sky_to_pixel_and_jacobian(r)
        area_t = _area_arcsec2(np.asarray(Jt))
    for k, band in enumerate(keys):
        for c in groups[band]:
            todo = np.flatnonzero(~have[:, k])
            if todo.size == 0:
                break
            lo, hi = c.corners_sky.min(axis=0), c.corners_sky.max(axis=0)
            near = np.all((r[todo] >= lo - 1.0) & (r[todo] <= hi + 1.0), axis=1)
            idx = todo[near]
            if idx.size == 0:
                continue
            p, Jc = c.wcs.sky_to_pixel_and_jacobian(r[idx])
            v, vv, ok = bilinear_sample(c, np.asarray(p))
            if not sb_t:
                fac = area_t[idx] / _area_arcsec2(np.asarray(Jc))
                v, vv = v * fac, vv * fac * fac
            sel = idx[ok]
            X[sel, k], XV[sel, k], have[sel, k] = v[ok], vv[ok], True
    return X, XV, have


def _box_pixels(target: ExposureView, box, region) -> tuple[np.ndarray, ...]:
    y0, y1, x0, x1 = box
    y, ok, var0 = target.read_box(y0, y1, x0, x1)
    IY, IX = np.mgrid[y0:y1, x0:x1]
    if region is not None:
        ok = ok & np.asarray(region(IY, IX), dtype=bool)
    return IY[ok], IX[ok], y[ok], var0[ok]


def fit_crossband(
    target: ExposureView,
    groups: dict[str, list[ExposureView]],
    boxes: list[tuple[int, int, int, int]],
    *,
    region=None,
    max_pix: int = 1_000_000,
    seed: int = 0,
    n_iter: int = 3,
    method: str = "ols",
) -> CrossBandFit:
    """Weighted least squares of the target band on the other bands over training pixels.

    `method="ols"` (default) is the best linear predictor from the noisy regressors, the
    honest control for a predictive score. `"eiv"` fits the colour relation of the
    noise-free fluxes instead: the regressors' noise is subtracted from the normal matrix
    (corrected least squares, Fuller 1987), so a noise-dominated sky does not attenuate the
    colours; it fails closed when the bands are too collinear for that to be identified. Either way
    the weights are the inverse predictive variance, iterated: noise of the target,
    propagated noise of the regressors, and one extra variance s0^2, the weighted mean of
    the squared residuals beyond the noise (clipped at zero). Weights that grew with the
    predicted flux would correlate with the regressors' noise and bias the colours, so the
    predictive extra variance s0^2 + k^2 m^2 is fitted afterwards on the final residuals,
    with the same weights (`extra_variance_fit`)."""
    if method not in ("eiv", "ols"):
        raise ValueError(f"unknown method {method}")
    parts = [_box_pixels(target, b, region) for b in boxes]
    iy = np.concatenate([p[0] for p in parts])
    ix = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    v0 = np.concatenate([p[3] for p in parts])
    if iy.size > max_pix:
        keep = np.sort(
            np.random.default_rng(seed).choice(iy.size, max_pix, replace=False)
        )
        iy, ix, y, v0 = iy[keep], ix[keep], y[keep], v0[keep]
    X, XV, ok = crossband_regressors(target, groups, iy, ix)
    return solve_crossband(
        y[ok], v0[ok], X[ok], XV[ok], sorted(groups), target.name, n_iter, method
    )


def crossband_samples(
    target: ExposureView,
    groups: dict[str, list[ExposureView]],
    box: tuple[int, int, int, int],
    region,
    *,
    max_pix: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, ...]:
    """Training pixels of one box for a pooled fit, at most `max_pix` drawn at random from
    the box's region: (y, var0, X, XV, have), `have` the coverage of the other bands."""
    iy, ix, y, v0 = _box_pixels(target, box, region)
    if iy.size > max_pix:
        keep = np.sort(rng.choice(iy.size, max_pix, replace=False))
        iy, ix, y, v0 = iy[keep], ix[keep], y[keep], v0[keep]
    X, XV, have = crossband_sample(target, groups, iy, ix)
    return y, v0, X, XV, have


def fit_crossband_pooled(
    samples: list[tuple[np.ndarray, ...]],
    groups: dict[str, list[ExposureView]],
    name: str,
    *,
    n_iter: int = 3,
    method: str = "ols",
) -> CrossBandPatterns:
    """The colour models of `CrossBandPatterns` on pixels pooled over several coadds of one
    band (`crossband_samples` of each), also for coadds with no training pixel of their own
    (a patch wholly in tune cells). A pattern is fitted when it holds at least 10 training
    pixels per coefficient (the rule of `fit_crossband`); fails closed when none is."""
    if method not in ("eiv", "ols"):
        raise ValueError(f"unknown method {method}")
    bands = sorted(groups)
    K = len(bands)
    empty = (
        np.zeros(0),
        np.zeros(0),
        np.zeros((0, K)),
        np.zeros((0, K)),
        np.zeros((0, K), dtype=bool),
    )
    y, v0, X, XV, have = (
        np.concatenate([e] + [s[i] for s in samples]) for i, e in enumerate(empty)
    )
    out = CrossBandPatterns(bands=bands, fits={}, method=method)
    masks = have.astype(np.int64) @ (1 << np.arange(K))
    for m in np.unique(masks):
        idx = np.flatnonzero(masks == m)
        cols = [k for k in range(K) if int(m) >> k & 1]
        label = out._names(int(m))
        try:
            out.fits[int(m)] = solve_crossband(
                y[idx],
                v0[idx],
                X[np.ix_(idx, cols)],
                XV[np.ix_(idx, cols)],
                [bands[k] for k in cols],
                f"{name} [{label}]",
                n_iter,
                method,
            )
        except ValueError as e:
            out.skipped[label] = str(e)
    if not out.fits:
        raise ValueError(
            f"{name}: {y.size} training pixels, no coverage pattern fitted "
            f"({len(out.skipped)} skipped)"
        )
    return out


def solve_crossband(
    y: np.ndarray,
    v0: np.ndarray,
    X: np.ndarray,
    XV: np.ndarray,
    bands: list[str],
    name: str,
    n_iter: int,
    method: str,
) -> CrossBandFit:
    """The iterated weighted least squares of `fit_crossband` on gathered pixels."""
    n, K = X.shape
    if n < 10 * (K + 1):
        raise ValueError(f"{name}: {n} training pixels for {K} regressors")
    A = np.concatenate([X, np.ones((n, 1))], axis=1)
    coef = np.zeros(K + 1)
    s0 = 0.0
    for _ in range(n_iter):
        V = v0 + XV @ (coef[:K] ** 2) + s0
        w = 1.0 / V
        M = (A * w[:, None]).T @ A
        rhs = (A * w[:, None]).T @ y
        if method == "eiv":
            M[:K, :K] -= np.diag(w @ XV)
            if np.linalg.eigvalsh(0.5 * (M + M.T)).min() <= 0:
                raise ValueError(
                    f"{name}: colour model not identifiable, the regressors are "
                    "noise dominated on the training pixels"
                )
        coef = np.linalg.solve(M, rhs)
        mu = A @ coef
        ex = (y - mu) ** 2 - v0 - XV @ (coef[:K] ** 2)
        w2 = w * w  # inverse variance of a squared residual, up to a factor 2
        s0 = max(float(np.sum(w2 * ex) / np.sum(w2)), 0.0)
    # The variance function on the final residuals: first with the weights of the last
    # iteration, which do not depend on any pixel's noise, then reweighted by the fitted
    # variance (see `extra_variance_fit`).
    vxp = XV @ (coef[:K] ** 2)
    vn = v0 + vxp
    m2 = np.maximum(mu * mu - vxp, 0.0)
    s0, k2 = extra_variance_fit(ex, mu, vxp, w2)
    for _ in range(n_iter):
        s0, k2 = extra_variance_fit(ex, mu, vxp, 1.0 / (vn + s0 + k2 * m2) ** 2)
    return CrossBandFit(
        bands=list(bands),
        coef=coef[:K].copy(),
        intercept=float(coef[K]),
        scatter0=s0,
        n_pix=int(n),
        method=method,
        scatter_frac2=k2,
    )


def extra_variance_fit(
    ex: np.ndarray, mu: np.ndarray, vx: np.ndarray, w: np.ndarray
) -> tuple[float, float]:
    """(s0^2, k^2) >= 0 of the extra variance s0^2 + k^2 m^2: the squared residuals beyond
    the noise, `ex`, regressed on 1 and m^2, m the noise-free prediction, with weights `w`
    that must not depend on the pixels' noise.

    A colour model fitted to all sources leaves on each a residual proportional to its flux
    (sources differ in colour, the bands' PSFs differ), which a constant extra variance
    underestimates on bright pixels: the W1 pilot's control had chi^2/dof 12 to 457 above
    SNR 20 (6 Dec 2026), about 1 + k^2 SNR^2 with k of 5 to 10 %.

    m is known only through mu = m + e, e the regressors' noise propagated by the colours
    (variance `vx`), and e enters the residual too: on empty sky ex = e^2 - vx exactly
    follows mu^2 = e^2, so a plain regression on mu^2 finds k^2 near 1 from noise alone.
    The regression uses u = mu^2 - vx (E[u | m] = m^2) and corrected moments (Fuller 1987,
    as the "eiv" colours): for Gaussian e independent of the extra scatter,
    Var(u | m) = 4 m^2 vx + 2 vx^2 and Cov(u, ex | m) = 2 vx^2 are taken out of the normal
    equations. The correction is exact for weights independent of e; efficient weights
    1 / (noise + s0^2 + k^2 max(u, 0))^2 depend on e only through k^2 u, which is small next
    to the noise wherever e matters in u (faint pixels), so `solve_crossband` refines with
    them after a first fit with noise-only weights. Two parameters: the unconstrained solution when both are non-negative, else
    the best of the one-parameter fits under the same corrected objective; k^2 = 0 when the
    corrected normal matrix is not positive definite (no brightness signal beyond noise)."""
    ex, mu, vx, w = (np.asarray(a, dtype=np.float64) for a in (ex, mu, vx, w))
    sw = float(w.sum())
    if sw <= 0:
        return 0.0, 0.0
    u = mu * mu - vx
    suu = float(w @ (u * u - 4.0 * u * vx - 2.0 * vx * vx))
    su = float(w @ u)
    se = float(w @ ex)
    sue = float(w @ (u * ex - 2.0 * vx * vx))
    c_only = max(se / sw, 0.0)
    if suu <= 0 or sw * suu - su * su <= 0:
        return c_only, 0.0
    M = np.array([[sw, su], [su, suu]])
    b = np.array([se, sue])

    def q(p: tuple[float, float]) -> float:  # corrected weighted SSE, up to a constant
        v = np.asarray(p)
        return float(v @ M @ v - 2.0 * v @ b)

    cands = [(0.0, 0.0), (c_only, 0.0), (0.0, max(sue / suu, 0.0))]
    # Solved in the scaled unknowns (s0, k2 * c), c the weighted rms of u, for conditioning.
    cs = math.sqrt(suu / sw)
    s0, kc = np.linalg.solve(M / np.array([[1.0, cs], [cs, cs * cs]]), b / [1.0, cs])
    if s0 >= 0 and kc >= 0:
        cands.append((float(s0), float(kc) / cs))
    return min(cands, key=q)


def crossband_control(
    target: ExposureView,
    groups: dict[str, list[ExposureView]],
    fit: CrossBandFit | CrossBandPatterns,
    *,
    box: tuple[int, int, int, int] | None = None,
    region=None,
    chunk: int = 1 << 18,
) -> ControlPrediction:
    """The fitted colour model on a detector box of the target (default: all of it); with
    `CrossBandPatterns`, each pixel's model follows the bands that cover it.

    The returned arrays cover the box; `origin` holds its corner, as for `predict_exposure`.
    """
    if sorted(groups) != fit.bands:
        raise ValueError(f"bands {sorted(groups)} differ from the fit's {fit.bands}")
    y0, y1, x0, x1 = box if box is not None else (0, target.H, 0, target.W)
    h, w = y1 - y0, x1 - x0
    _, ok_t, var0_t = target.read_box(y0, y1, x0, x1)
    IY, IX = np.mgrid[y0:y1, x0:x1]
    sel = ok_t if region is None else ok_t & np.asarray(region(IY, IX), dtype=bool)
    mean = np.full((h, w), np.nan)
    var = np.full((h, w), np.nan)
    var_mean = np.full((h, w), np.nan)
    ncon = np.zeros((h, w), dtype=np.int64)
    ly_all, lx_all = np.nonzero(sel)
    for s in range(0, ly_all.size, chunk):
        ly, lx = ly_all[s : s + chunk], lx_all[s : s + chunk]
        X, XV, have = crossband_sample(target, groups, ly + y0, lx + x0)
        mu, vx, s0, ok, nb = fit.apply(X, XV, have)
        ly, lx, mu, vm, nb = ly[ok], lx[ok], mu[ok], vx[ok] + s0[ok], nb[ok]
        mean[ly, lx] = mu
        var_mean[ly, lx] = vm
        var[ly, lx] = law_variance_view(target, mu, var0_t[ly, lx]) + vm
        ncon[ly, lx] = nb
    out = ControlPrediction(
        name=target.name,
        mean=mean,
        var=var,
        var_mean=var_mean,
        valid=np.isfinite(mean),
        n_contrib=ncon,
    )
    out.origin = (y0, x0)  # type: ignore[attr-defined]
    return out


# ------------------------------------------------------------------------------------------
# Block holdout: cross-band prediction plus simple kriging of the band's own residual.


@dataclass
class BlockKrigingFit:
    """Control of the block holdout, fitted on training pixels of one target coadd.

    The target band is predicted from the other bands at the pixel (`crossband`, or a
    constant when there are none), and the residual r = y - that prediction is kriged from
    the target's own pixels in a ring around the held-out block: with the stationary
    covariance K of r, the best linear unbiased predictor of r at the block is
    C_bR C_RR^-1 r_R and its variance K(0) - C_bR C_RR^-1 C_Rb (simple kriging; Wiener
    interpolation). K is the biased autocovariance of r on training boxes, which is positive
    semi-definite by construction, so every kriging system is a valid Gaussian conditional.

    Geometry is in detector pixels around the pixel nearest to each tile centre: the
    excluded square of half `h_ex` pixels contains every pixel whose sky offset lies in the
    model's excluded square (tile half side plus guard), so the control never sees a pixel
    the model is denied; the ring is the next `w_ring` pixels. With a fixed geometry the
    weights are solved once and reused for every tile whose ring is fully valid.
    """

    crossband: CrossBandFit | CrossBandPatterns | None
    intercept: float  # used without other bands: y = intercept + r
    K: np.ndarray  # (2L+1, 2L+1), lag (dy, dx) at [L + dy, L + dx]
    lag: int
    h_ex: int
    w_ring: int
    noise_mean: float  # mean noise variance of r over the fit pixels
    n_pix: int
    exclude_arcsec: float
    ring_arcsec: float
    # Coadds whose training pixels gave K, when not the target's own (`fit_block_control_band`).
    pooled_from: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "method": "blockkrig",
            "crossband": None if self.crossband is None else self.crossband.as_dict(),
            "intercept": self.intercept,
            "K0": float(self.K[self.lag, self.lag]),
            "lag": self.lag,
            "h_ex": self.h_ex,
            "w_ring": self.w_ring,
            "noise_mean": self.noise_mean,
            "n_pix": self.n_pix,
            "exclude_arcsec": self.exclude_arcsec,
            "ring_arcsec": self.ring_arcsec,
            "pooled_from": list(self.pooled_from),
        }


def _max_pix_per_arcsec(view: ExposureView) -> float:
    """Largest |d pixel / d sky| row sum over the detector corners and centre (pixels per
    arcsec along a detector axis for a unit step on both sky axes)."""
    gy = np.linspace(0, view.H - 1, 5).round()
    gx = np.linspace(0, view.W - 1, 5).round()
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    _, J = view.wcs.sky_to_pixel_and_jacobian(view.pix_to_sky(GY.ravel(), GX.ravel()))
    # 1 % above the largest sampled value: the Jacobian varies smoothly between samples.
    return 1.01 * float(np.abs(np.asarray(J)).sum(axis=2).max())


def _residual_box(
    target: ExposureView,
    groups: dict[str, list[ExposureView]],
    crossband: CrossBandFit | CrossBandPatterns | None,
    intercept: float,
    box: tuple[int, int, int, int],
    keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Residual r, its noise variance, the target's own variance and validity on a box;
    `keep` (box-shaped) limits which pixels are evaluated."""
    y0, y1, x0, x1 = box
    y, ok, v0 = target.read_box(y0, y1, x0, x1)
    ok = ok & keep
    r = np.zeros(y.shape)
    vr = np.zeros(y.shape)
    ly, lx = np.nonzero(ok)
    if crossband is None:
        r[ly, lx] = y[ly, lx] - intercept
        vr[ly, lx] = v0[ly, lx]
    else:
        X, XV, have = crossband_sample(target, groups, ly + y0, lx + x0)
        mu, vx, _, okx, _ = crossband.apply(X, XV, have)
        r[ly, lx] = np.where(okx, y[ly, lx] - mu, 0.0)
        vr[ly, lx] = v0[ly, lx] + vx
        bad = ~okx
        ok[ly[bad], lx[bad]] = False
        r[~ok] = 0.0
    return r, vr, v0, ok


class BlockControlShortfall(ValueError):
    """Too few training pixels for a block control (fewer than `min_pix`)."""

    def __init__(self, name: str, n_pix: int, min_pix: int):
        super().__init__(f"{name}: {n_pix} training pixels for the block control")
        self.name, self.n_pix, self.min_pix = name, n_pix, min_pix


def _block_geometry(
    view: ExposureView,
    block_half_arcsec: float,
    guard_arcsec: float,
    ring_arcsec: float,
) -> tuple[float, int, int]:
    ppa = _max_pix_per_arcsec(view)
    exclude = 0.5 * 2.0 * block_half_arcsec + guard_arcsec  # tile half side + guard
    h_ex = int(math.ceil(exclude * ppa + 0.5))
    w_ring = max(1, int(math.ceil(ring_arcsec * ppa)))
    return exclude, h_ex, w_ring


def _fit_block_parts(
    parts: list[tuple[ExposureView, list[tuple[int, int, int, int]], Any]],
    groups: dict[str, list[ExposureView]],
    *,
    block_half_arcsec: float,
    guard_arcsec: float,
    ring_arcsec: float,
    crossband: CrossBandFit | CrossBandPatterns | None,
    max_pix: int,
    min_pix: int,
    name: str,
) -> tuple[BlockKrigingFit, tuple[str, ...]]:
    """The block control fitted on the training pixels of (view, boxes, region) parts of one
    band, all with the first part's pixel geometry (`h_ex`, `w_ring`; others are skipped):
    one residual covariance K and one intercept over every part used, up to `max_pix`."""
    exclude, h_ex, w_ring = _block_geometry(
        parts[0][0], block_half_arcsec, guard_arcsec, ring_arcsec
    )
    L = 2 * (h_ex + w_ring)
    use = [
        p
        for p in parts
        if _block_geometry(p[0], block_half_arcsec, guard_arcsec, ring_arcsec)[1:]
        == (h_ex, w_ring)
    ]
    intercept = 0.0
    if crossband is None:
        num = den = 0.0
        for view, boxes, region in use:
            for b in boxes:
                y, ok, v0 = view.read_box(*b)
                IY, IX = np.mgrid[b[0] : b[1], b[2] : b[3]]
                ok = ok & np.asarray(region(IY, IX), dtype=bool)
                num += float(np.sum(y[ok] / v0[ok]))
                den += float(np.sum(1.0 / v0[ok]))
        if den == 0:
            raise BlockControlShortfall(name, 0, min_pix)
        intercept = num / den
    acc = np.zeros((2 * L + 1, 2 * L + 1))
    n_pix = 0
    noise_sum = 0.0
    used: list[str] = []
    for view, boxes, region in use:
        n0 = n_pix
        for b in boxes:
            if n_pix >= max_pix:
                break
            IY, IX = np.mgrid[b[0] : b[1], b[2] : b[3]]
            keep = np.asarray(region(IY, IX), dtype=bool)
            if not keep.any():
                continue
            r, vr, _, ok = _residual_box(view, groups, crossband, intercept, b, keep)
            z = np.where(ok, r, 0.0)
            h, w = z.shape
            sz = (h + L + 1, w + L + 1)
            F = np.fft.rfft2(z, s=sz)
            A = np.fft.irfft2(F * np.conj(F), s=sz)
            idx_y = np.r_[0 : L + 1, sz[0] - L : sz[0]]
            idx_x = np.r_[0 : L + 1, sz[1] - L : sz[1]]
            blk = A[np.ix_(idx_y, idx_x)]
            # reorder from [0..L, -L..-1] to [-L..L]
            acc += np.roll(np.roll(blk, L, axis=0), L, axis=1)
            n_pix += int(ok.sum())
            noise_sum += float(vr[ok].sum())
        if n_pix > n0:
            used.append(view.name)
        if n_pix >= max_pix:
            break
    if n_pix < min_pix:
        raise BlockControlShortfall(name, n_pix, min_pix)
    fit = BlockKrigingFit(
        crossband=crossband,
        intercept=intercept,
        K=acc / n_pix,
        lag=L,
        h_ex=h_ex,
        w_ring=w_ring,
        noise_mean=noise_sum / n_pix,
        n_pix=n_pix,
        exclude_arcsec=exclude,
        ring_arcsec=ring_arcsec,
    )
    return fit, tuple(used)


def fit_block_control(
    target: ExposureView,
    groups: dict[str, list[ExposureView]],
    boxes: list[tuple[int, int, int, int]],
    *,
    region,
    block_half_arcsec: float,
    guard_arcsec: float,
    ring_arcsec: float = 1.0,
    crossband: CrossBandFit | CrossBandPatterns | None = None,
    max_pix: int = 2_000_000,
    min_pix: int = 1000,
) -> BlockKrigingFit:
    """Fit the block control on the training pixels (`region`) of the given boxes.

    The covariance of the residual is the sum over boxes of the autocorrelation of the
    masked residual (zero-padded FFTs, so lags do not wrap) divided by the number of
    training pixels: the biased estimator, positive semi-definite. Fewer than `min_pix`
    training pixels raise `BlockControlShortfall` (a coadd inside test cells)."""
    fit, _ = _fit_block_parts(
        [(target, boxes, region)],
        groups,
        block_half_arcsec=block_half_arcsec,
        guard_arcsec=guard_arcsec,
        ring_arcsec=ring_arcsec,
        crossband=crossband,
        max_pix=max_pix,
        min_pix=min_pix,
        name=target.name,
    )
    return fit


def fit_block_control_band(
    parts: list[tuple[ExposureView, list[tuple[int, int, int, int]], Any]],
    groups: dict[str, list[ExposureView]],
    *,
    block_half_arcsec: float,
    guard_arcsec: float,
    ring_arcsec: float = 1.0,
    crossband: CrossBandFit | CrossBandPatterns | None = None,
    max_pix: int = 2_000_000,
    min_pix: int = 1000,
) -> BlockKrigingFit:
    """One block control for a band, from the training pixels of its coadds (`parts`, in
    the order given, up to `max_pix`): the control of a coadd with too few training pixels
    of its own (one inside test cells). K is the band's residual covariance under the same
    stationarity the per-coadd fit assumes; the coadds used are kept in `pooled_from`."""
    if not parts:
        raise BlockControlShortfall("band", 0, min_pix)
    fit, used = _fit_block_parts(
        parts,
        groups,
        block_half_arcsec=block_half_arcsec,
        guard_arcsec=guard_arcsec,
        ring_arcsec=ring_arcsec,
        crossband=crossband,
        max_pix=max_pix,
        min_pix=min_pix,
        name=f"band of {parts[0][0].name}",
    )
    return dataclasses.replace(fit, pooled_from=used)


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    """Square dilation of a boolean map by r pixels, through an integral image."""
    c = np.pad(m.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    H, W = m.shape
    ya, yb = np.clip(np.arange(H) - r, 0, H), np.clip(np.arange(H) + r + 1, 0, H)
    xa, xb = np.clip(np.arange(W) - r, 0, W), np.clip(np.arange(W) + r + 1, 0, W)
    tot = c[yb][:, xb] - c[ya][:, xb] - c[yb][:, xa] + c[ya][:, xa]
    return tot > 0


def _offsets(h_in: int, h_out: int) -> np.ndarray:
    """Integer offsets (dy, dx) with h_in < max(|dy|, |dx|) <= h_out (h_in = -1: all)."""
    d = np.arange(-h_out, h_out + 1)
    DY, DX = np.meshgrid(d, d, indexing="ij")
    m = np.maximum(np.abs(DY), np.abs(DX))
    sel = m > h_in
    return np.stack([DY[sel], DX[sel]], axis=-1)


def _cov(fit: BlockKrigingFit, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a[:, None, :] - b[None, :, :]
    return fit.K[fit.lag + d[..., 0], fit.lag + d[..., 1]]


def block_control(
    target: ExposureView,
    groups: dict[str, list[ExposureView]],
    fit: BlockKrigingFit,
    *,
    stride_arcsec: float,
    box: tuple[int, int, int, int],
    region=None,
) -> ControlPrediction:
    """The block control on the tiles that own the region's pixels of `box`.

    Tiles are the model's: sky squares of side `stride_arcsec` on the global grid
    (`tiles_for_pixels` ownership); each owned pixel is predicted from the ring of its tile."""
    y0, y1, x0, x1 = box
    h, w = y1 - y0, x1 - x0
    pad = fit.h_ex + fit.w_ring + 1
    py0, py1 = max(0, y0 - pad), min(target.H, y1 + pad)
    px0, px1 = max(0, x0 - pad), min(target.W, x1 + pad)
    _, okb, _ = target.read_box(y0, y1, x0, x1)
    IY, IX = np.mgrid[y0:y1, x0:x1]
    sel = okb if region is None else okb & np.asarray(region(IY, IX), dtype=bool)
    mean = np.full((h, w), np.nan)
    var = np.full((h, w), np.nan)
    var_mean = np.full((h, w), np.nan)
    ncon = np.zeros((h, w), dtype=np.int64)
    out = ControlPrediction(
        target.name, mean, var, var_mean, np.zeros((h, w), bool), ncon
    )
    out.origin = (y0, x0)  # type: ignore[attr-defined]
    if not sel.any():
        return out
    # Residuals on the padded box, only near the selected pixels (their rings).
    sel_p = np.zeros((py1 - py0, px1 - px0), dtype=bool)
    sel_p[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = sel
    near = _dilate(sel_p, pad)
    r, vr, v0, ok = _residual_box(
        target, groups, fit.crossband, fit.intercept, (py0, py1, px0, px1), near
    )
    # Cross-band mean at the selected pixels (and their own residual noise for the variance).
    ly, lx = np.nonzero(sel)
    gy, gx = ly + y0, lx + x0
    if fit.crossband is None:
        base = np.full(ly.size, fit.intercept)
        okx = np.ones(ly.size, bool)
        vx = np.zeros(ly.size)
    else:
        X, XV, have = crossband_sample(target, groups, gy, gx)
        base, vx, _, okx, _ = fit.crossband.apply(X, XV, have)
    # Tile of each selected pixel, exactly as `tiles_for_pixels` assigns it.
    sky = target.pix_to_sky(gy, gx)
    s = float(stride_arcsec)
    cell = np.floor(sky / s).astype(np.int64)
    ucell, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    centres = (ucell.astype(np.float64) + 0.5) * s
    cpix = np.rint(np.asarray(target.sky_to_pix(centres))[:, ::-1]).astype(
        np.int64
    )  # (y, x)
    ring = _offsets(fit.h_ex, fit.h_ex + fit.w_ring)
    inner = _offsets(-1, fit.h_ex)
    C_RR = _cov(fit, ring, ring)
    C_XR = _cov(fit, inner, ring)
    K0 = float(fit.K[fit.lag, fit.lag])
    cho = np.linalg.cholesky(C_RR)
    W_full = np.linalg.solve(cho.T, np.linalg.solve(cho, C_XR.T)).T  # (n_inner, n_ring)
    q_full = np.einsum("ij,ij->i", W_full, C_XR)
    inner_index = {(int(a), int(b)): i for i, (a, b) in enumerate(inner)}
    H, Wd = r.shape
    for t in range(len(ucell)):
        members = np.flatnonzero(inv == t)
        cy, cx = cpix[t]
        ry, rx = cy + ring[:, 0] - py0, cx + ring[:, 1] - px0
        inside = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < Wd)
        rv = np.zeros(len(ring), bool)
        rv[inside] = ok[ry[inside], rx[inside]]
        dy, dx = gy[members] - cy, gx[members] - cx
        if np.any(np.maximum(np.abs(dy), np.abs(dx)) > fit.h_ex):
            raise RuntimeError(
                f"{target.name}: a block pixel lies outside the excluded square"
            )
        rows = np.array([inner_index[(int(a), int(b))] for a, b in zip(dy, dx)])
        if rv.all():
            wts, q = W_full[rows], q_full[rows]
            rR = r[ry, rx]
        elif rv.any():
            Rv = ring[rv]
            c = np.linalg.cholesky(_cov(fit, Rv, Rv))
            Cb = _cov(fit, inner[rows], Rv)
            wts = np.linalg.solve(c.T, np.linalg.solve(c, Cb.T)).T
            q = np.einsum("ij,ij->i", wts, Cb)
            rR = r[ry[rv], rx[rv]]
        else:
            wts, q, rR = np.zeros((len(rows), 0)), np.zeros(len(rows)), np.zeros(0)
        m = members[okx[members]]
        if m.size == 0:
            continue
        keep = okx[members]
        mu = base[m] + wts[keep] @ rR
        own = v0[gy[m] - py0, gx[m] - px0]
        # Kriging variance of r with the stationary K, moved by this pixel's own noise
        # departure from the fit mean; never below the target's own noise.
        vk = K0 - q[keep] + (own + vx[m] - fit.noise_mean)
        vk = np.maximum(vk, own)
        mean[ly[m], lx[m]] = mu
        var[ly[m], lx[m]] = vk
        var_mean[ly[m], lx[m]] = vk - own
        ncon[ly[m], lx[m]] = int(rv.sum())
    out.valid = np.isfinite(mean)
    return out
