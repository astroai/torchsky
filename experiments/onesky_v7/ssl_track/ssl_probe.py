"""Probes of frozen embeddings (the embedding port): spectroscopic redshift and position leak.

Labels enter only here, after training, and only through small probes on frozen features.

Feature sets are named `<embedding>:<pool>` (an embedding file given as `name=path`, its
`feat_<pool>` array), `ap` (per-band aperture fluxes as asinh magnitudes, see below), or a
`+` join of those (`ssl:centre+ap`). All sets of one comparison are scored on the same
objects: an object enters only when every set has it.

Redshift probes predict a distribution of y = ln(1 + z) on K bins:

  hist  a linear softmax head trained on Gaussian-smoothed histogram targets (HL-Gauss,
        Imani & White 2018; Farebrother et al. 2024, "Stop regressing"), sigma = 0.75 bin
        widths as they recommend, L2 penalty chosen by cross-validation
  knn   the mean of the same smoothed targets over the k nearest fit objects in
        standardised feature space, k chosen by cross-validation

Cross-validation folds are groups of sky cells inside the fit objects, so no fold scores an
object whose cell trained it. The fit objects sit in `fit` cells (train by default) and
scores use objects in `score` cells (tune by default). Label efficiency repeats the fit on
random subsets of the fit objects.

Scores per object: CRPS of the binned distribution in y (exact for a piecewise-uniform
density), PIT, and the median as point estimate with dz = (z_p - z_s) / (1 + z_s). Summaries:
mean CRPS, NMAD = 1.4826 median|dz - median dz|, outlier fraction |dz| > 0.15 (the usual
convention), bias = median dz, PIT KS distance and central 68% coverage. Uncertainty comes
from a bootstrap over score cells, with paired differences against a reference set on the
same resamples.

Aperture magnitudes: asinh magnitudes (Lupton, Gunn & Szalay 1999) of the aperture fluxes in
nJy, mu = -2.5 / ln 10 (asinh(f / 2b) + ln b) + 31.4, with b the median aperture error of the
band over the fit objects. They stay finite for faint and negative fluxes.

Position leak: ridge regression of the tangent-plane offsets from the features, scored on
score objects as the share of the squared error of the constant fit-set mean that it removes
(an out-of-sample R^2), beside the same probe on shuffled offsets (the null) and on aperture
magnitudes (what the sky itself says about position: depth and large-scale structure).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

LN10 = math.log(10.0)
AB_NJY_ZP = 31.4
OUTLIER_DZ = 0.15
HL_SIGMA_BINS = 0.75
LAMBDAS = tuple(10.0**e for e in range(-5, 2))
KS = (5, 10, 20, 50, 100)

# ------------------------------------------------------------------------------------------
# Features


def asinh_mag(f: np.ndarray, b: np.ndarray) -> np.ndarray:
    return -2.5 / LN10 * (np.arcsinh(f / (2.0 * b)) + np.log(b)) + AB_NJY_ZP


def ap_columns(emb: dict[str, Any]) -> np.ndarray:
    """Aperture columns of the bands the features saw (`bands_used`), or of the subset
    `restrict_ap_bands` set, sorted by band key, so embeddings of regions that list more
    bands, or list them in another order, line up."""
    keys = [str(x) for x in emb["bands"]]
    used = set(emb.get("ap_bands") or bands_used(emb))
    return np.asarray(
        sorted((i for i, k in enumerate(keys) if k in used), key=keys.__getitem__),
        dtype=np.int64,
    )


def restrict_ap_bands(emb: dict[str, Any], names: list[str]) -> list[str]:
    """Limit the aperture features of `emb` to the bands `names`: keys such as HSC_g, band
    names such as g (the part after the survey) or survey names such as HSC (all its
    bands), e.g. the bands every object of a test sample is measured in. Fails closed on a
    name that matches no band the features saw. Returns the band keys kept."""
    used = bands_used(emb)
    keep = []
    for n in names:
        hit = [b for b in used if n in (b, *b.split("_", 1))]
        if not hit:
            raise ValueError(f"aperture band {n!r} is not among {used}")
        keep += [b for b in hit if b not in keep]
    emb["ap_bands"] = keep
    return sorted(keep)


def _ap_arrays(emb: dict[str, Any], radius_index: int, min_frac: float):
    cols = ap_columns(emb)
    f = emb["ap_flux"][:, cols, radius_index]
    e = emb["ap_err"][:, cols, radius_index]
    fr = emb["ap_frac"][:, cols, radius_index]
    good = np.isfinite(f) & np.isfinite(e) & (e > 0) & (fr >= min_frac)
    return f, e, good


def aperture_softening(
    embs: list[dict[str, Any]],
    fits: list[np.ndarray],
    *,
    radius_index: int = 0,
    min_frac: float = 1.0,
) -> np.ndarray:
    """Per-band asinh softening: the median aperture error over the fit objects with every
    band valid (pooled over several embeddings, e.g. fields, so all share one transform)."""
    errs = []
    for emb, fit in zip(embs, fits):
        _, e, good = _ap_arrays(emb, radius_index, min_frac)
        errs.append(e[fit & good.all(axis=1)])
    E = np.concatenate(errs)
    if not len(E):
        raise ValueError("no fit object with every aperture band valid")
    return np.median(E, axis=0)


def aperture_coverage(
    emb: dict[str, Any],
    rows: np.ndarray,
    *,
    radius_index: int = 0,
    min_frac: float = 1.0,
) -> dict[str, float]:
    """Share of `rows` whose aperture is good (measured, valid share >= `min_frac`,
    positive error) in each band of `ap_columns`, and in every band ("all")."""
    _, _, good = _ap_arrays(emb, radius_index, min_frac)
    keys = [str(emb["bands"][i]) for i in ap_columns(emb)]
    g = good[np.asarray(rows, bool)]
    n = max(len(g), 1)
    out = {k: float(g[:, j].sum()) / n for j, k in enumerate(keys)}
    out["all"] = float(g.all(axis=1).sum()) / n
    return out


def _selection(
    emb: dict[str, Any],
    rows: np.ndarray,
    oks: dict[str, np.ndarray],
    *,
    radius_index: int,
    min_frac: float,
    score: np.ndarray | None = None,
) -> dict[str, Any]:
    """How many of `rows` (and of the `score` rows among them) each feature set keeps, with
    the aperture bands' good shares when a set uses apertures: the record of why a probe has
    the rows it has."""
    out: dict[str, Any] = {"rows": int(rows.sum())}
    out["kept"] = {k: int((rows & ok).sum()) for k, ok in oks.items()}
    if score is not None:
        out["score_rows"] = int(score.sum())
        out["kept_score"] = {k: int((score & ok).sum()) for k, ok in oks.items()}
    if any("ap" in k.split("+") for k in oks):
        out["aperture_good_share"] = aperture_coverage(
            emb, rows, radius_index=radius_index, min_frac=min_frac
        )
    return out


class TooFewObjects(ValueError):
    """A probe without enough fit or score rows; carries the selection record."""

    def __init__(self, msg: str, n_fit: int, n_score: int, selection: dict[str, Any]):
        super().__init__(msg)
        self.n_fit, self.n_score, self.selection = n_fit, n_score, selection


def _too_few(what: str, n_fit: int, n_score: int, sel: dict[str, Any]) -> TooFewObjects:
    msg = (
        f"too few {what}: {n_fit} fit, {n_score} score; of {sel['rows']} rows, kept by "
    )
    msg += ", ".join(f"{k} {v}" for k, v in sel["kept"].items())
    if "aperture_good_share" in sel:
        msg += "; apertures good with valid share >= min frac: " + ", ".join(
            f"{k} {v:.3f}" for k, v in sel["aperture_good_share"].items()
        )
    return TooFewObjects(msg, n_fit, n_score, sel)


def aperture_features(
    emb: dict[str, Any],
    fit: np.ndarray,
    *,
    radius_index: int = 0,
    min_frac: float = 1.0,
    softening: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Asinh magnitudes (N, n_bands) of the bands the features saw (`ap_columns`) and
    validity: every band measured with a valid share
    of at least `min_frac` and a finite positive error. The softening defaults to the
    median error of the fit objects."""
    f, e, good = _ap_arrays(emb, radius_index, min_frac)
    ok = good.all(axis=1)
    if softening is not None:
        b = np.asarray(softening, dtype=np.float64)
    elif (fit & ok).any():
        b = aperture_softening(
            [emb], [fit], radius_index=radius_index, min_frac=min_frac
        )
    else:
        # No fit row has every band: the probe stops on too few rows, saying why.
        return np.zeros(f.shape), np.zeros(len(f), bool)
    X = asinh_mag(np.where(good, f, 0.0), b[None, :])
    return np.where(good, X, 0.0), ok


def feature_set(
    spec: str,
    embs: dict[str, dict[str, Any]],
    fit: np.ndarray,
    *,
    ap_radius_index: int = 0,
    ap_min_frac: float = 1.0,
    ap_softening: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """(X, ok, blocks): the joined features of `spec` (`name:pool` or `ap`, joined by `+`),
    which rows have all of them, and the column count of each part."""
    parts, oks = [], []
    first = next(iter(embs.values()))
    for part in spec.split("+"):
        if part == "ap":
            X, ok = aperture_features(
                first,
                fit,
                radius_index=ap_radius_index,
                min_frac=ap_min_frac,
                softening=ap_softening,
            )
        else:
            name, _, pool = part.partition(":")
            if name not in embs or f"feat_{pool}" not in embs[name]:
                raise ValueError(f"feature set {part!r}: no such embedding or pool")
            X = np.asarray(embs[name][f"feat_{pool}"], dtype=np.float64)
            ok = np.asarray(embs[name]["valid"], bool) & np.all(np.isfinite(X), axis=1)
            X = np.where(ok[:, None], X, 0.0)
        parts.append(X)
        oks.append(ok)
    blocks = tuple(int(x.shape[1]) for x in parts)
    return np.concatenate(parts, axis=1), np.logical_and.reduce(oks), blocks


class Standardize:
    """Per-column standardisation on the fitted rows. With `blocks` (column counts of joined
    feature sets), the columns of block b are further scaled by sqrt(D / (B d_b)), giving
    every block the same share of the total variance D (block scaling of multi-block
    analysis): one shared ridge penalty, or one Euclidean distance, then weighs a 10-column
    block like a 256-column one. A single block is left as is."""

    def __init__(self, X: np.ndarray, blocks: tuple[int, ...] | None = None):
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        D = X.shape[1]
        self.w = np.ones(D)
        if blocks is not None and len(blocks) > 1:
            if sum(blocks) != D:
                raise ValueError(f"blocks {blocks} do not add up to {D} columns")
            B = len(blocks)
            self.w = np.concatenate(
                [np.full(d, math.sqrt(D / (B * d))) for d in blocks]
            )

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.sd * self.w


# ------------------------------------------------------------------------------------------
# Binned distributions


def hl_targets(y: np.ndarray, edges: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian N(y, sigma^2) integrated over the bins, renormalised over the support."""
    t = torch.special.ndtr(
        torch.as_tensor((edges[None, :] - y[:, None]) / sigma, dtype=torch.float64)
    ).numpy()
    p = np.diff(t, axis=1)
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-300)


def cdf_at_edges(pdf: np.ndarray) -> np.ndarray:
    c = np.cumsum(pdf, axis=1)
    c = c / c[:, -1:]
    return np.concatenate([np.zeros((len(pdf), 1)), c], axis=1)


def crps_hist(pdf: np.ndarray, edges: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact CRPS of piecewise-uniform densities (N, K) on `edges` (K+1) at y (N)."""
    F = cdf_at_edges(pdf)
    a, b = edges[None, :-1], edges[None, 1:]
    h = b - a
    F0, F1 = F[:, :-1], F[:, 1:]
    yc = np.clip(y[:, None], a, b)
    Fy = F0 + (F1 - F0) * (yc - a) / h
    lo = (yc - a) * (F0**2 + F0 * Fy + Fy**2) / 3.0
    Gy, G1 = 1.0 - Fy, 1.0 - F1
    hi = (b - yc) * (Gy**2 + Gy * G1 + G1**2) / 3.0
    out = (lo + hi).sum(axis=1)
    return out + np.maximum(edges[0] - y, 0.0) + np.maximum(y - edges[-1], 0.0)


def pit_hist(pdf: np.ndarray, edges: np.ndarray, y: np.ndarray) -> np.ndarray:
    F = cdf_at_edges(pdf)
    k = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, len(edges) - 2)
    a, b = edges[k], edges[k + 1]
    t = np.clip((y - a) / (b - a), 0.0, 1.0)
    rows = np.arange(len(y))
    return F[rows, k] + t * (F[rows, k + 1] - F[rows, k])


def median_hist(pdf: np.ndarray, edges: np.ndarray) -> np.ndarray:
    F = cdf_at_edges(pdf)
    k = np.clip((F < 0.5).sum(axis=1), 1, len(edges) - 1)
    rows = np.arange(len(F))
    F0, F1 = F[rows, k - 1], F[rows, k]
    t = np.where(F1 > F0, (0.5 - F0) / np.where(F1 > F0, F1 - F0, 1.0), 0.5)
    return edges[k - 1] + t * (edges[k] - edges[k - 1])


# ------------------------------------------------------------------------------------------
# Probes


def softmax_fit(
    Xt: torch.Tensor, T: torch.Tensor, lam: float, init: tuple | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weights (W, b) of a linear softmax head minimising the cross-entropy against target
    distributions T plus lam/2 |W|^2. The objective is convex; L-BFGS with a strong-Wolfe
    line search solves it in float64. `init` warm-starts it (penalty paths)."""
    D, K = Xt.shape[1], T.shape[1]
    if init is None:
        W0 = torch.zeros(D, K, dtype=torch.float64, device=Xt.device)
        # The bias starts at the log mean target: the best constant prediction.
        b0 = torch.log(T.mean(0).clamp_min(1e-12))
    else:
        W0, b0 = init
    W = W0.clone().to(Xt.device).requires_grad_(True)
    b = b0.clone().to(Xt.device).requires_grad_(True)
    opt = torch.optim.LBFGS(
        [W, b],
        lr=1.0,
        max_iter=300,
        history_size=20,
        tolerance_grad=1e-7,
        tolerance_change=1e-10,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        logp = torch.log_softmax(Xt @ W + b, dim=1)
        loss = -(T * logp).sum(1).mean() + 0.5 * lam * (W**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


class HistProbe:
    """Linear softmax head on HL-Gauss targets, L2 penalty `lam` on the weights."""

    def __init__(
        self,
        edges: np.ndarray,
        lam: float,
        sigma_bins: float = HL_SIGMA_BINS,
        device: str = "cpu",
        blocks: tuple[int, ...] | None = None,
    ):
        self.edges = np.asarray(edges, dtype=np.float64)
        self.lam = float(lam)
        self.sigma = sigma_bins * float(np.diff(self.edges).mean())
        self.device = device
        self.blocks = blocks

    def fit(
        self, X: np.ndarray, y: np.ndarray, init: tuple | None = None
    ) -> "HistProbe":
        self.std = Standardize(X, self.blocks)
        Xt = torch.as_tensor(self.std(X), dtype=torch.float64, device=self.device)
        T = torch.as_tensor(hl_targets(y, self.edges, self.sigma), device=self.device)
        self.W, self.b = softmax_fit(Xt, T, self.lam, init)
        return self

    @property
    def state(self) -> tuple:
        return self.W, self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xt = torch.as_tensor(self.std(X), dtype=torch.float64, device=self.device)
        return torch.softmax(Xt @ self.W + self.b, dim=1).cpu().numpy()


class KnnProbe:
    """Mean smoothed target of the k nearest fit objects (Euclidean, standardised)."""

    def __init__(
        self,
        edges: np.ndarray,
        k: int,
        sigma_bins: float = HL_SIGMA_BINS,
        device: str = "cpu",
        blocks: tuple[int, ...] | None = None,
    ):
        self.edges = np.asarray(edges, dtype=np.float64)
        self.k = int(k)
        self.sigma = sigma_bins * float(np.diff(self.edges).mean())
        self.device = device
        self.blocks = blocks

    def fit(self, X: np.ndarray, y: np.ndarray, init: Any = None) -> "KnnProbe":
        self.std = Standardize(X, self.blocks)
        dev = self.device
        self.X = torch.as_tensor(self.std(X), dtype=torch.float64, device=dev)
        self.T = torch.as_tensor(hl_targets(y, self.edges, self.sigma), device=dev)
        return self

    state = None

    def predict(self, X: np.ndarray, chunk: int = 4096) -> np.ndarray:
        Q = torch.as_tensor(self.std(X), dtype=torch.float64, device=self.device)
        k = min(self.k, len(self.X))
        out = []
        for i in range(0, len(Q), chunk):
            d = torch.cdist(Q[i : i + chunk], self.X)
            idx = d.topk(k, largest=False).indices
            out.append(self.T[idx].mean(1))
        if not out:
            return np.zeros((0, self.T.shape[1]))
        return torch.cat(out).cpu().numpy()


# Hyper-parameter grids, in the order the cross-validation walks them (the penalty path
# from strong to weak, so each fit warm-starts the next).
PROBES: dict[str, tuple[Callable[..., Any], tuple]] = {
    "hist": (HistProbe, tuple(sorted(LAMBDAS, reverse=True))),
    "knn": (KnnProbe, KS),
}


def group_folds(groups: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    """Fold index arrays over objects, whole groups per fold (groups shuffled by seed)."""
    u = np.unique(groups)
    if len(u) < 2:
        raise ValueError("cross-validation needs at least two sky cells")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(u)
    nf = min(n_folds, len(u))
    fold_of = {g: i % nf for i, g in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    return [np.flatnonzero(f == i) for i in range(nf)]


def fit_probe(
    kind: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    edges: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 0,
    device: str = "cpu",
    blocks: tuple[int, ...] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Hyper-parameter by grouped cross-validation (mean CRPS), then a refit on all."""
    make, grid = PROBES[kind]
    if kind == "knn":
        grid = tuple(k for k in grid if k < 0.8 * len(y)) or (max(1, len(y) // 2),)
    folds = group_folds(groups, n_folds, seed)
    cv = np.zeros(len(grid))
    for te in folds:
        tr = np.setdiff1d(np.arange(len(y)), te)
        state = None
        for j, h in enumerate(grid):
            pr = make(edges, h, device=device, blocks=blocks).fit(
                X[tr], y[tr], init=state
            )
            state = pr.state
            cv[j] += crps_hist(pr.predict(X[te]), edges, y[te]).sum()
    cv /= len(y)
    j = int(np.argmin(cv))
    # The refit on all objects walks the same path down to the chosen value.
    state = None
    for h in grid[: j + 1]:
        pr = make(edges, h, device=device, blocks=blocks).fit(X, y, init=state)
        state = pr.state
    return pr, {
        "hyper": grid[j],
        "cv_grid": list(grid),
        "cv_crps": cv.tolist(),
        "n_folds": len(folds),
    }


# ------------------------------------------------------------------------------------------
# Scores


def object_scores(
    pdf: np.ndarray, edges: np.ndarray, y: np.ndarray
) -> dict[str, np.ndarray]:
    zs = np.expm1(y)
    zp = np.expm1(median_hist(pdf, edges))
    return {
        "crps": crps_hist(pdf, edges, y),
        "pit": pit_hist(pdf, edges, y),
        "dz": (zp - zs) / (1.0 + zs),
        "zp": zp,
    }


def point_scores(
    zp: np.ndarray,
    y: np.ndarray,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Scores of a published point estimate `zp` (e.g. a catalogue photo-z): its CRPS is
    exact, |ln(1+z) - ln(1+zp)| (the CRPS of a point mass is the absolute error), but a
    point forecast pays for having no spread, so CRPS favours the probes against it; NMAD,
    outliers and bias are like for like. It has no PIT; `cover` is whether the truth is
    inside the published 68 % interval [lo, hi] (NaN without one)."""
    zp = np.asarray(zp, dtype=np.float64)
    zs = np.expm1(y)
    cover = np.full(len(y), np.nan)
    if lo is not None and hi is not None:
        iv = np.isfinite(lo) & np.isfinite(hi)
        cover[iv] = ((zs[iv] >= lo[iv]) & (zs[iv] <= hi[iv])).astype(float)
    return {
        "crps": np.abs(y - np.log1p(zp)),
        "pit": np.full(len(y), np.nan),
        "cover": cover,
        "dz": (zp - zs) / (1.0 + zs),
        "zp": zp,
    }


def summary(
    s: dict[str, np.ndarray], idx: np.ndarray | None = None
) -> dict[str, float]:
    i = slice(None) if idx is None else idx
    dz, pit = s["dz"][i], s["pit"][i]
    med = float(np.median(dz))
    n = len(dz)
    if np.isnan(pit).all():
        ks = float("nan")
    else:
        ps = np.sort(pit)
        ks = float(
            np.max(np.maximum(np.arange(1, n + 1) / n - ps, ps - np.arange(n) / n))
        )
    if "cover" in s:
        cv = s["cover"][i]
        cover = float(np.nanmean(cv)) if np.isfinite(cv).any() else float("nan")
    else:
        cover = float(np.mean((pit >= 0.16) & (pit <= 0.84)))
    return {
        "crps": float(np.mean(s["crps"][i])),
        "nmad": float(1.4826 * np.median(np.abs(dz - med))),
        "outlier_frac": float(np.mean(np.abs(dz) > OUTLIER_DZ)),
        "bias": med,
        "pit_ks": ks,
        "cover68": cover,
        "n": int(n),
    }


def bootstrap(
    scores: dict[str, dict[str, np.ndarray]],
    groups: np.ndarray,
    *,
    reference: str | None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Percentiles of every summary over cell resamples, and paired differences against
    `reference` on the same resamples."""
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(u))]
    rng = np.random.default_rng(seed)
    draws: dict[str, list[dict[str, float]]] = {m: [] for m in scores}
    for _ in range(n_boot):
        pick = rng.integers(0, len(u), len(u))
        idx = np.concatenate([members[g] for g in pick])
        for m, s in scores.items():
            draws[m].append(summary(s, idx))
    keys = ("crps", "nmad", "outlier_frac", "bias", "pit_ks", "cover68")
    q = (2.5, 16, 50, 84, 97.5)
    out: dict[str, Any] = {"n_cells": int(len(u)), "n_boot": n_boot, "methods": {}}
    for m in scores:
        out["methods"][m] = {
            k: dict(
                zip(map(str, q), np.percentile([d[k] for d in draws[m]], q).tolist())
            )
            for k in keys
        }
        if reference is not None and m != reference:
            diff = {}
            for k in keys:
                dd = np.array([a[k] - b[k] for a, b in zip(draws[m], draws[reference])])
                undefined = np.isnan(dd).any()  # e.g. PIT of a point estimate
                diff[k] = {
                    **dict(zip(map(str, q), np.percentile(dd, q).tolist())),
                    "p_below_zero": float("nan")
                    if undefined
                    else float(np.mean(dd < 0)),
                }
            out["methods"][m][f"minus_{reference}"] = diff
    return out


# ------------------------------------------------------------------------------------------
# Redshift probe


_WHERE = re.compile(r"^\s*(\w+)\s*(<=|>=|==|!=|<|>)\s*([-+0-9.eE]+)\s*$")


def parse_where(exprs: list[str], cols: dict[str, np.ndarray]) -> np.ndarray:
    ops = {
        "<": np.less,
        "<=": np.less_equal,
        ">": np.greater,
        ">=": np.greater_equal,
        "==": np.equal,
        "!=": np.not_equal,
    }
    n = len(next(iter(cols.values())))
    ok = np.ones(n, bool)
    for e in exprs:
        m = _WHERE.match(e)
        if not m:
            raise ValueError(f"cannot parse selection {e!r} (col op number)")
        c, op, v = m.groups()
        if c not in cols:
            raise ValueError(f"selection {e!r}: no column {c}")
        x = np.asarray(cols[c], dtype=np.float64)
        ok &= np.isfinite(x) & ops[op](x, float(v))
    return ok


@dataclass
class ZProbeConfig:
    features: tuple[str, ...]
    target: str = "z"
    where: tuple[str, ...] = ()
    # Further selections of the fitted and of the scored objects only (e.g. one catalogue
    # fitted, another scored: `specz_set==0`, `specz_set==1`).
    fit_where: tuple[str, ...] = ()
    score_where: tuple[str, ...] = ()
    fit_split: str = "train"
    score_split: str = "tune"
    probes: tuple[str, ...] = ("hist", "knn")
    n_labels: tuple[int, ...] = ()  # empty: all fit objects only
    n_repeats: int = 3
    n_bins: int = 100
    z_max: float | None = None
    ap_radius_index: int = 0
    ap_min_frac: float = 1.0
    reference: str | None = "ap"
    # Published point estimates (columns pz_<name>, optionally pz_<name>_lo/_hi) scored on
    # the score objects that have all of them, beside the probes, with paired differences
    # against the first (or `point_reference`).
    points: tuple[str, ...] = ()
    point_reference: str = ""
    n_folds: int = 5
    n_boot: int = 1000
    seed: int = 0
    device: str = "cpu"


def _check_same_positions(embs: dict[str, dict[str, Any]]) -> None:
    ref = next(iter(embs.values()))
    for n, e in embs.items():
        if e["r"].shape != ref["r"].shape or not np.array_equal(
            e["r"], ref["r"], equal_nan=True
        ):
            raise ValueError(f"embedding {n} is not on the same positions")


def run_zprobe(embs: dict[str, dict[str, Any]], cfg: ZProbeConfig) -> dict[str, Any]:
    _check_same_positions(embs)
    first = next(iter(embs.values()))
    names = first["split_names"]
    split, cells = first["split"], first["cell"]
    cols = {k[4:]: v for k, v in first.items() if k.startswith("col_")}
    if cfg.target not in cols:
        raise ValueError(f"no target column {cfg.target!r} (embed with --keep-cols)")
    z = np.asarray(cols[cfg.target], dtype=np.float64)
    lab = np.isfinite(z) & (z > -1.0) & parse_where(list(cfg.where), cols)
    fit0 = lab & (split == names.index(cfg.fit_split))
    fit0 &= parse_where(list(cfg.fit_where), cols)
    score0 = lab & (split == names.index(cfg.score_split))
    score0 &= parse_where(list(cfg.score_where), cols)
    feats, blocks, oks = {}, {}, {}
    ok = np.ones(len(z), bool)
    for spec in cfg.features:
        X, okf, blocks[spec] = feature_set(
            spec,
            embs,
            fit0,
            ap_radius_index=cfg.ap_radius_index,
            ap_min_frac=cfg.ap_min_frac,
        )
        feats[spec], oks[spec] = X, okf
        ok &= okf
    fit, score = np.flatnonzero(fit0 & ok), np.flatnonzero(score0 & ok)
    sel = _selection(
        first,
        fit0 | score0,
        oks,
        radius_index=cfg.ap_radius_index,
        min_frac=cfg.ap_min_frac,
        score=score0,
    )
    if len(fit) < 10 or len(score) < 10:
        raise _too_few("objects", len(fit), len(score), sel)
    y = np.log1p(z)
    y_hi = math.log1p(cfg.z_max) if cfg.z_max else float(y[fit].max()) * 1.05
    edges = np.linspace(0.0, y_hi, cfg.n_bins + 1)
    rep: dict[str, Any] = {
        "config": {**vars(cfg)},
        "n_fit": int(len(fit)),
        "n_score": int(len(score)),
        "n_score_cells": int(len(np.unique(cells[score]))),
        "selection": sel,
        "aperture_bands": [str(first["bands"][i]) for i in ap_columns(first)],
        "edges_y": [0.0, y_hi, cfg.n_bins],
        "curves": [],
    }
    full: dict[str, dict[str, np.ndarray]] = {}
    # The no-information reference: every score object gets the fit labels' distribution.
    sig = HL_SIGMA_BINS * float(np.diff(edges).mean())
    prior = hl_targets(y[fit], edges, sig).mean(0)
    full["prior"] = object_scores(np.tile(prior, (len(score), 1)), edges, y[score])
    rep["prior"] = summary(full["prior"])
    sizes = sorted({n for n in cfg.n_labels if n < len(fit)}) + [len(fit)]
    for spec, X in feats.items():
        for kind in cfg.probes:
            label = f"{kind}:{spec}"
            for n in sizes:
                reps = 1 if n == len(fit) else cfg.n_repeats
                for r in range(reps):
                    rng = np.random.default_rng([cfg.seed, n, r])
                    sub = fit if n == len(fit) else np.sort(rng.choice(fit, n, False))
                    try:
                        probe, info = fit_probe(
                            kind,
                            X[sub],
                            y[sub],
                            cells[sub],
                            edges,
                            n_folds=cfg.n_folds,
                            seed=cfg.seed + r,
                            device=cfg.device,
                            blocks=blocks[spec],
                        )
                    except ValueError as e:
                        rep["curves"].append(
                            {
                                "method": label,
                                "n_labels": n,
                                "repeat": r,
                                "error": str(e),
                            }
                        )
                        continue
                    s = object_scores(probe.predict(X[score]), edges, y[score])
                    rep["curves"].append(
                        {
                            "method": label,
                            "n_labels": int(n),
                            "repeat": r,
                            **summary(s),
                            **info,
                        }
                    )
                    if n == len(fit):
                        full[label] = s
    # Paired differences per probe kind against its reference set (or the prior).
    for kind in cfg.probes:
        sc = {m: s for m, s in full.items() if m.startswith(kind + ":") or m == "prior"}
        r_k = "prior" if cfg.reference == "prior" else f"{kind}:{cfg.reference}"
        rep[f"bootstrap_{kind}"] = bootstrap(
            sc,
            cells[score],
            reference=r_k if cfg.reference and r_k in sc else None,
            n_boot=cfg.n_boot,
            seed=cfg.seed,
        )
    rep["pit_hist"] = {
        m: np.histogram(s["pit"], bins=10, range=(0, 1))[0].tolist()
        for m, s in full.items()
    }
    if cfg.points:
        rep["points"] = point_comparison(cols, cfg, full, score, y, cells)
    return rep


def point_comparison(
    cols: dict[str, np.ndarray],
    cfg: ZProbeConfig,
    full: dict[str, dict[str, np.ndarray]],
    score: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray,
) -> dict[str, Any]:
    """Probes and published point estimates on the same objects: the score objects that
    have every point estimate (a matched subset; its size is reported)."""
    pts: dict[str, dict[str, np.ndarray]] = {}
    have = np.ones(len(score), bool)
    for name in cfg.points:
        c = f"pz_{name}"
        if c not in cols:
            raise ValueError(f"no column {c} (specz --photoz, then embed --keep-cols)")
        zp = np.asarray(cols[c], dtype=np.float64)[score]
        have &= np.isfinite(zp) & (zp >= 0.0)
        lo, hi = cols.get(f"{c}_lo"), cols.get(f"{c}_hi")
        pts[f"cat:{name}"] = point_scores(
            zp,
            y[score],
            None if lo is None else np.asarray(lo, dtype=np.float64)[score],
            None if hi is None else np.asarray(hi, dtype=np.float64)[score],
        )
    idx = np.flatnonzero(have)
    out: dict[str, Any] = {
        "n_score": int(len(score)),
        "n_with_all_points": int(len(idx)),
        "note": "point estimates: exact CRPS of a point forecast (favours the probes); "
        "no PIT; cover68 from the published 68 % interval",
    }
    if len(idx) < 10:
        out["error"] = f"only {len(idx)} score objects have every point estimate"
        return out
    ref = f"cat:{cfg.point_reference or cfg.points[0]}"
    if ref not in pts:
        raise ValueError(f"point_reference {ref} not in {list(pts)}")
    every = {**full, **pts}
    sub = {m: {k: v[idx] for k, v in s.items()} for m, s in every.items()}
    out["summary"] = {m: summary(s) for m, s in sub.items()}
    for kind in cfg.probes:
        sc = {
            m: s
            for m, s in sub.items()
            if m.startswith(kind + ":") or m == "prior" or m in pts
        }
        out[f"bootstrap_{kind}"] = bootstrap(
            sc, cells[score][idx], reference=ref, n_boot=cfg.n_boot, seed=cfg.seed
        )
    return out


# ------------------------------------------------------------------------------------------
# Position leak


def ridge_fit(
    X: np.ndarray, Y: np.ndarray, lam: float, blocks: tuple[int, ...] | None = None
) -> tuple[np.ndarray, Standardize]:
    st = Standardize(X, blocks)
    Z = st(X)
    D = Z.shape[1]
    A = Z.T @ Z + lam * len(Z) * np.eye(D)
    B = np.linalg.solve(A, Z.T @ (Y - Y.mean(0)))
    return np.vstack([B, Y.mean(0)[None, :]]), st


def ridge_predict(model: tuple[np.ndarray, Standardize], X: np.ndarray) -> np.ndarray:
    B, st = model
    return st(X) @ B[:-1] + B[-1]


def skill(Y: np.ndarray, P: np.ndarray, mean_fit: np.ndarray) -> float:
    """Share of the squared error of the constant fit-set mean that the prediction removes
    (an out-of-sample R^2 against the fit mean): about 0 or below without information."""
    return float(1.0 - ((Y - P) ** 2).sum() / ((Y - mean_fit) ** 2).sum())


def ridge_cv(
    X: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 0,
    blocks: tuple[int, ...] | None = None,
):
    folds = group_folds(groups, n_folds, seed)
    cv = []
    for lam in LAMBDAS:
        sse = 0.0
        for te in folds:
            tr = np.setdiff1d(np.arange(len(Y)), te)
            sse += float(
                (
                    (Y[te] - ridge_predict(ridge_fit(X[tr], Y[tr], lam, blocks), X[te]))
                    ** 2
                ).sum()
            )
        cv.append(sse)
    lam = LAMBDAS[int(np.argmin(cv))]
    return ridge_fit(X, Y, lam, blocks), lam


def run_leak(
    embs: dict[str, dict[str, Any]],
    features: tuple[str, ...],
    *,
    fit_split: str = "train",
    score_split: str = "tune",
    ap_radius_index: int = 0,
    ap_min_frac: float = 1.0,
    n_folds: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    _check_same_positions(embs)
    first = next(iter(embs.values()))
    names, split, cells = first["split_names"], first["split"], first["cell"]
    fit0 = split == names.index(fit_split)
    score0 = split == names.index(score_split)
    feats, blocks, oks = {}, {}, {}
    ok = np.all(np.isfinite(first["r"]), axis=1)
    for spec in features:
        X, okf, blocks[spec] = feature_set(
            spec, embs, fit0, ap_radius_index=ap_radius_index, ap_min_frac=ap_min_frac
        )
        feats[spec], oks[spec] = X, okf
        ok &= okf
    fit, score = np.flatnonzero(fit0 & ok), np.flatnonzero(score0 & ok)
    sel = _selection(
        first,
        (fit0 | score0) & np.all(np.isfinite(first["r"]), axis=1),
        oks,
        radius_index=ap_radius_index,
        min_frac=ap_min_frac,
    )
    if len(fit) < 10 or len(score) < 10:
        raise _too_few("positions", len(fit), len(score), sel)
    Y = first["r"]
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {
        "n_fit": int(len(fit)),
        "n_score": int(len(score)),
        "selection": sel,
        "r2": {},
    }
    for spec, X in feats.items():
        kw = dict(n_folds=n_folds, seed=seed, blocks=blocks[spec])
        model, lam = ridge_cv(X[fit], Y[fit], cells[fit], **kw)
        shuf = Y[fit][rng.permutation(len(fit))]
        null, lam0 = ridge_cv(X[fit], shuf, cells[fit], **kw)
        m0 = Y[fit].mean(0)
        out["r2"][spec] = {
            "r2": skill(Y[score], ridge_predict(model, X[score]), m0),
            "r2_shuffled": skill(Y[score], ridge_predict(null, X[score]), m0),
            "lambda": lam,
            "lambda_shuffled": lam0,
        }
    return out


# ------------------------------------------------------------------------------------------
# Field identity


def auc_ovr(P: np.ndarray, labels: np.ndarray) -> float:
    """Macro one-vs-rest ROC AUC of class probabilities P (N, C) (Mann-Whitney, ties at
    half)."""
    from scipy.stats import rankdata

    out = []
    for c in range(P.shape[1]):
        pos = labels == c
        n1, n0 = int(pos.sum()), int((~pos).sum())
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(P[:, c])
        out.append((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    return float(np.mean(out)) if out else float("nan")


def bands_used(emb: dict[str, Any]) -> list[str]:
    """Band keys the features saw: the region's bands minus the dropped ones."""
    drop = {b for b in str(emb["provenance"].get("drop_bands", "")).split(",") if b}
    return [
        b
        for b in (str(x) for x in emb["bands"])
        if b not in drop and b.split("_", 1)[-1] not in drop
    ]


def run_field_leak(
    fields: dict[str, dict[str, dict[str, Any]]],
    features: tuple[str, ...],
    *,
    fit_split: str = "train",
    score_split: str = "tune",
    ap_radius_index: int = 0,
    ap_min_frac: float = 1.0,
    n_folds: int = 5,
    n_perm: int = 20,
    seed: int = 0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Field identity from features: a linear softmax (multinomial logistic) probe with an
    L2 penalty chosen by grouped cross-validation (groups: sky cells of each field), fitted
    on `fit_split` positions of every field and scored on `score_split` positions by macro
    one-vs-rest AUC, with a permutation null (labels shuffled in both sets, `n_perm`
    refits). Every field must have been embedded with the same bands (the others dropped),
    or band coverage alone would name the field. Aperture magnitudes in the same probe show
    how far the sky itself (depth, seeing, source counts) tells the fields apart."""
    names = list(fields)
    if len(names) < 2:
        raise ValueError("field identity needs at least two fields")
    used = {f: [sorted(bands_used(e)) for e in fields[f].values()] for f in names}
    ref = next(iter(used.values()))[0]
    for f, u in used.items():
        if any(x != ref for x in u):
            raise ValueError(
                f"field {f} was embedded with bands {u}, not {ref}; drop the bands "
                "that not every field has"
            )
    firsts = [next(iter(fields[f].values())) for f in names]
    fit0s = [e["split"] == e["split_names"].index(fit_split) for e in firsts]
    soft = (
        aperture_softening(
            firsts, fit0s, radius_index=ap_radius_index, min_frac=ap_min_frac
        )
        if any("ap" in spec.split("+") for spec in features)
        else None
    )
    Xs: dict[str, list[np.ndarray]] = {s: [] for s in features}
    blocks: dict[str, tuple[int, ...]] = {}
    lab, grp, fit_m, score_m = [], [], [], []
    for k, f in enumerate(names):
        embs = fields[f]
        _check_same_positions(embs)
        first = next(iter(embs.values()))
        sn = first["split_names"]
        fit0 = first["split"] == sn.index(fit_split)
        ok = np.all(np.isfinite(first["r"]), axis=1)
        for spec in features:
            X, okf, blocks[spec] = feature_set(
                spec,
                embs,
                fit0,
                ap_radius_index=ap_radius_index,
                ap_min_frac=ap_min_frac,
                ap_softening=soft,
            )
            Xs[spec].append(X)
            ok &= okf
        n = len(ok)
        lab.append(np.full(n, k))
        grp.append(k * (1 << 40) + first["cell"])
        fit_m.append(fit0 & ok)
        score_m.append((first["split"] == sn.index(score_split)) & ok)
    y = np.concatenate(lab)
    g = np.concatenate(grp)
    fit = np.flatnonzero(np.concatenate(fit_m))
    score = np.flatnonzero(np.concatenate(score_m))
    if len(fit) < 10 or len(score) < 10:
        raise ValueError(f"too few positions: {len(fit)} fit, {len(score)} score")
    C = len(names)
    rng = np.random.default_rng(seed)

    def fit_cv(X: np.ndarray, yy: np.ndarray, gg: np.ndarray, bl: tuple[int, ...]):
        folds = group_folds(gg, n_folds, seed)
        grid = tuple(sorted(LAMBDAS, reverse=True))
        cv = np.zeros(len(grid))
        for te in folds:
            tr = np.setdiff1d(np.arange(len(yy)), te)
            st = Standardize(X[tr], bl)
            Xt = torch.as_tensor(st(X[tr]), dtype=torch.float64, device=device)
            Xe = torch.as_tensor(st(X[te]), dtype=torch.float64, device=device)
            T = torch.nn.functional.one_hot(torch.as_tensor(yy[tr]), C).double()
            state = None
            for j, lam in enumerate(grid):
                state = softmax_fit(Xt, T.to(device), lam, state)
                logp = torch.log_softmax(Xe @ state[0] + state[1], 1).cpu().numpy()
                cv[j] -= logp[np.arange(len(te)), yy[te]].sum()
        j = int(np.argmin(cv))
        st = Standardize(X, bl)
        Xt = torch.as_tensor(st(X), dtype=torch.float64, device=device)
        T = torch.nn.functional.one_hot(torch.as_tensor(yy), C).double().to(device)
        state = None
        for lam in grid[: j + 1]:
            state = softmax_fit(Xt, T, lam, state)
        return st, state, grid[j]

    out: dict[str, Any] = {
        "fields": names,
        "bands": ref,
        "n_fit": {f: int((y[fit] == k).sum()) for k, f in enumerate(names)},
        "n_score": {f: int((y[score] == k).sum()) for k, f in enumerate(names)},
        "auc": {},
    }
    for spec, parts in Xs.items():
        X = np.concatenate(parts)
        st, (W, b), lam = fit_cv(X[fit], y[fit], g[fit], blocks[spec])
        Xe = torch.as_tensor(st(X[score]), dtype=torch.float64, device=device)
        P = torch.softmax(Xe @ W + b, 1).cpu().numpy()
        res: dict[str, Any] = {"auc": auc_ovr(P, y[score]), "lambda": lam}
        # Permutation null: field labels shuffled over positions in both the fit and the
        # score sets, refitted at the chosen penalty.
        Xf = torch.as_tensor(st(X[fit]), dtype=torch.float64, device=device)
        null = []
        for _ in range(n_perm):
            yf, ys = rng.permutation(y[fit]), rng.permutation(y[score])
            T = torch.nn.functional.one_hot(torch.as_tensor(yf), C).double()
            W0, b0 = softmax_fit(Xf, T.to(device), lam)
            P0 = torch.softmax(Xe @ W0 + b0, 1).cpu().numpy()
            null.append(auc_ovr(P0, ys))
        if null:
            res["auc_null_mean"] = float(np.mean(null))
            res["auc_null_q95"] = float(np.quantile(null, 0.95))
            res["p_value"] = float(
                (1 + np.sum(np.asarray(null) >= res["auc"])) / (1 + len(null))
            )
        out["auc"][spec] = res
    return out
