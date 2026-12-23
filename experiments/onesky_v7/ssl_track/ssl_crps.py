"""Per-pixel CRPS beside the log-density: a second proper score, reported and never gated.

The continuous ranked probability score of a Gaussian predictive N(mu, s^2) at y has the
closed form s [z (2 Phi(z) - 1) + 2 phi(z) - 1 / sqrt(pi)], z = (y - mu) / s (Gneiting and
Raftery 2007). It is in the data's units and, unlike the log-density, grows only linearly
with a missed tail, so a method cannot buy it with a wide variance.

The pixels, classes and bootstrap are those of Protocol v2's `score_exposures` (score_v2):
the pixels every method predicted, SNR classes of the reference prediction with rare events
quarantined by the same rule, and the exchangeable unit (here the sky cell) resampled with
the same generator for every method, so the differences are paired.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import ndtr

INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def crps_gaussian(y: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """CRPS of N(mu, var) at y, elementwise (closed form; lower is better)."""
    s = np.sqrt(np.maximum(np.asarray(var, dtype=np.float64), 1e-30))
    z = (np.asarray(y, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / s
    return s * (
        z * (2.0 * ndtr(z) - 1.0)
        + 2.0 * INV_SQRT_2PI * np.exp(-0.5 * z * z)
        - INV_SQRT_PI
    )


def crps_by_class(
    data: list[Any],
    predictions: dict[str, dict[str, Any]],
    *,
    reference_method: str,
    rare_rule: tuple[float, float] = (20.0, 0.10),
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Mean per-pixel CRPS of every method by SNR class (rare events quarantined), its
    difference from the reference and its ratio to the reference, each with a 68 % interval
    from the bootstrap over units. Gaussian images only; a method without a variance is
    scored under the reference noise, as in `score_exposures`."""
    from score_v2 import SNR_BINS, _bootstrap_ratio, _reference_snr, detect_rare_events

    methods = list(predictions)
    if reference_method not in predictions:
        raise ValueError(f"reference_method {reference_method!r} not in {methods}")
    units: dict[str, int] = {}
    recs = []
    for d in data:
        if d.data_kind != "gaussian_image":
            raise ValueError(f"{d.name}: CRPS here is for gaussian_image data only")
        if any(d.name not in predictions[m] for m in methods):
            continue
        y = np.asarray(d.data, dtype=np.float64)
        sig = np.asarray(d.ref_sigma, dtype=np.float64)
        ok = (
            np.asarray(d.valid, dtype=bool)
            & np.isfinite(y)
            & np.isfinite(d.ref_model)
            & np.isfinite(sig)
            & (sig > 0)
        )
        for m in methods:
            p = predictions[m][d.name]
            ok &= np.isfinite(p.mean)
            if p.valid is not None:
                ok &= np.asarray(p.valid, dtype=bool)
            if p.var is not None:
                ok &= np.isfinite(p.var)
        if not ok.any():
            continue
        snr = _reference_snr(d, ok)[ok]
        rare = detect_rare_events(
            d, ok, threshold_sigma=rare_rule[0], ref_share_max=rare_rule[1]
        )[ok]
        c = {}
        for m in methods:
            p = predictions[m][d.name]
            var = sig**2 if p.var is None else np.asarray(p.var, dtype=np.float64)
            c[m] = crps_gaussian(y[ok], np.asarray(p.mean)[ok], var[ok])
        recs.append((units.setdefault(d.unit_id, len(units)), snr, rare, c))
    n_u = len(units)
    classes: dict[str, Any] = {}
    for label, lo, hi in SNR_BINS:
        num = {m: np.zeros(n_u) for m in methods}
        n = np.zeros(n_u)
        for gi, snr, rare, c in recs:
            sel = (~rare) & (snr >= lo) & (snr < hi)
            k = int(sel.sum())
            if not k:
                continue
            n[gi] += k
            for m in methods:
                num[m][gi] += float(c[m][sel].sum())
        tot = float(n.sum())
        if tot == 0:
            classes[label] = {"n_data": 0, "methods": {}}
            continue

        def stat(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
            lo_, hi_ = _bootstrap_ratio(a, b, n_boot=n_boot, seed=seed)
            return {"value": float(a.sum() / b.sum()), "lo": lo_, "hi": hi_}

        ms: dict[str, Any] = {}
        ref = num[reference_method]
        for m in methods:
            r = {"mean_crps": stat(num[m], n)}
            if m != reference_method:
                r["delta_crps_minus_ref"] = stat(num[m] - ref, n)
                if ref.sum() > 0:
                    r["crps_ratio_to_ref"] = stat(num[m], ref)
            ms[m] = r
        classes[label] = {"n_data": int(tot), "methods": ms}
    return {
        "score": "per-pixel Gaussian CRPS in data units; lower is better; never gated",
        "reference_method": reference_method,
        "n_units": n_u,
        "classes_rare_quarantined": classes,
    }
