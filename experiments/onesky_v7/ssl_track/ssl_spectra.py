"""Residual power by angular frequency: what a prediction misses, scale by scale.

For each scored box, the residuals data - mean of every method are taken on one common mask
(pixels valid in the data and predicted by every method), zero elsewhere, and their 2-D
power |FFT|^2 is summed in rings of spatial frequency. All methods share the mask, so their
ring powers compare directly; the ratio to a reference method tells which scales one method
gets right that the other does not (a latent objective that drops faint compact light shows
excess power at high frequency). Each ring is also divided by the summed variance of the
masked pixels, the flat level that independent noise would give; coadd noise is correlated
on the resampling kernel scale, so that level is a unit, not a floor.

Uncertainties: percentiles of the ratio over a bootstrap of boxes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

N_RINGS = 12


def ring_edges(n_min: int, n_rings: int = N_RINGS) -> np.ndarray:
    """Log-spaced ring edges in cycles per pixel, from one cycle per box to Nyquist."""
    return np.geomspace(1.0 / n_min, 0.5 * np.sqrt(2.0) + 1e-9, n_rings + 1)


def ring_power(r: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Summed |FFT|^2 of a 2-D residual (zeros outside the mask) in frequency rings."""
    h, w = r.shape
    P = np.abs(np.fft.fft2(r)) ** 2
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    k = np.hypot(fy, fx)
    idx = np.digitize(k.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    return np.bincount(idx[ok], weights=P.ravel()[ok], minlength=len(edges) - 1)


class SpectrumAccumulator:
    """Per-box ring powers of every method's residual, on boxes of one pixel scale."""

    def __init__(self, methods: list[str], n_min: int = 64, n_rings: int = N_RINGS):
        self.methods = list(methods)
        self.edges = ring_edges(n_min, n_rings)
        self.power: dict[str, list[np.ndarray]] = {m: [] for m in self.methods}
        self.noise: list[float] = []
        self.pix_arcsec: list[float] = []

    def add(
        self,
        y: np.ndarray,
        var: np.ndarray,
        mask: np.ndarray,
        means: dict[str, np.ndarray],
        pix_arcsec: float,
    ) -> None:
        if min(mask.shape) < 1.0 / self.edges[0] or not mask.any():
            return
        for m in self.methods:
            r = np.where(mask, y - means[m], 0.0)
            self.power[m].append(ring_power(r, self.edges))
        self.noise.append(float(var[mask].sum()))
        self.pix_arcsec.append(float(pix_arcsec))

    def report(
        self, reference: str, *, n_boot: int = 1000, seed: int = 0
    ) -> dict[str, Any]:
        n = len(self.noise)
        if n == 0:
            return {"n_boxes": 0}
        pix = float(np.median(self.pix_arcsec))
        k_mid = np.sqrt(self.edges[:-1] * self.edges[1:]) / pix
        noise = np.asarray(self.noise)
        P = {m: np.stack(v) for m, v in self.power.items()}  # (n_boxes, n_rings)
        rng = np.random.default_rng(seed)
        boots = rng.integers(0, n, (n_boot, n))
        out: dict[str, Any] = {
            "n_boxes": n,
            "pix_arcsec": pix,
            "k_cycles_per_arcsec": k_mid.tolist(),
            "reference": reference,
            "methods": {},
        }
        ref = P[reference]
        for m, p in P.items():
            tot = p.sum(0)
            res: dict[str, Any] = {
                "power_over_white": (tot / noise.sum()).tolist(),
            }
            if m != reference:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = p[boots].sum(1) / ref[boots].sum(1)  # (n_boot, n_rings)
                    res["ratio_to_reference"] = (tot / ref.sum(0)).tolist()
                q = np.nanpercentile(ratio, [16, 50, 84], axis=0)
                res["ratio_ci68"] = [q[0].tolist(), q[2].tolist()]
            out["methods"][m] = res
        return out
