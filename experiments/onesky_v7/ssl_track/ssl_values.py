"""Value transforms of the self-supervised track: fixed, invertible, per-pixel maps between data
units and the model's units.

Every transform here is built once from the views' noise metadata (per-view noise scales, the
variance planes' source-Poisson slope), never from batch statistics, and acts pixel by pixel,
so it commutes with rotations, flips and translations of the sky, and the inverse is exact.

The family is the variance-stabilising transform (VST) of the noise law

    V(y) = s0^2 + b |y| + (y / k)^2,

    u(y) = sign(y) log1p( (2 e (sqrt(Q) - s0) + 2 e^2 |y|) / (2 e s0 + b) ),  e = 1 / k,
    Q = e^2 y^2 + b |y| + s0^2,

whose slope du/dy = e / sqrt(Q) makes the noise of a pixel about uniform in u, in units of
1 / k. Near zero u = y / (k s0) (linear, in noise units of the anchor s0); where the
source-Poisson term b |y| dominates it grows as a square root; beyond y ~ k^2 b it grows as a
logarithm (a relative error 1 / k). With b = 0 it is exactly asinh(y / (k s0)), Lupton's
softened magnitude as a pixel transform (torchfits `ArcsinhStretch`, torchsky `AsinhStretch`
up to their normalisation), and with k = 1 and a dataset-wide s0 it is the track's original
input transform `asinh(y / s)`. The inverse is closed form:

    w = exp(|u|) (2 e s0 + b),  |y| = expm1(|u|) (2 e s0 + b) (w - b + 2 e s0) / (4 e^2 w).

The anchor s0 is per view: `global` (one value for the dataset: the median noise scale, in
data units per pixel, or per arcsec^2 with `units="arcsec2"`, so that a sky of one surface
brightness gets one u whatever the pixel grid), `band` (the median noise scale of the band's
views: one sigma means one sigma in every band; the band is known to the model through its
token metadata, so colours stay recoverable), or `pixel` (each context pixel's own noise, from
its variance; inputs only: a target's variance plane holds its own source-Poisson noise, so a
decoder anchored on it would read the answer, and the decoder uses the band anchor instead).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np
import torch

ANCHORS: tuple[str, ...] = ("global", "band", "pixel")
UNITS: tuple[str, ...] = ("pixel", "arcsec2")


def band_key(view: Any) -> str:
    return f"{view.meta.instrument}_{view.meta.band}"


@dataclass(frozen=True)
class ValueSpec:
    """Which transform: anchor of s0, softening factor k, units of the global anchor, and
    whether to add the band's source-Poisson slope b (else b = 0, an asinh)."""

    anchor: str = "global"
    k: float = 1.0
    units: str = "pixel"
    poisson: bool = False

    def __post_init__(self) -> None:
        if self.anchor not in ANCHORS:
            raise ValueError(
                f"value anchor must be one of {ANCHORS}, got {self.anchor}"
            )
        if self.units not in UNITS:
            raise ValueError(f"value units must be one of {UNITS}, got {self.units}")
        if not (math.isfinite(self.k) and self.k > 0):
            raise ValueError(f"value softening k must be > 0, got {self.k}")
        if self.units == "arcsec2" and self.anchor != "global":
            raise ValueError(
                "units=arcsec2 changes only the global anchor; band and pixel anchors "
                "are per band or per pixel already"
            )

    @property
    def is_default(self) -> bool:
        """The track's original transform asinh(y / s) with the dataset scale s."""
        return self == ValueSpec()

    @property
    def label(self) -> str:
        s = f"{self.anchor}_k{self.k:g}"
        if self.units != "pixel":
            s += f"_{self.units}"
        if self.poisson:
            s += "_poisson"
        return s


# --- the transform and its inverse (numpy for tokenisation, torch for the decoder) ---


def vst_forward(y: np.ndarray, s0: Any, b: Any, k: float) -> np.ndarray:
    """u(y) of the module docstring, element-wise (float64); s0 > 0 and b >= 0 broadcast."""
    y = np.asarray(y, dtype=np.float64)
    s0 = np.asarray(s0, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    e = 1.0 / float(k)
    ay = np.abs(y)
    q = e * e * ay * ay + b * ay + s0 * s0
    # sqrt(Q) - s0 without cancellation near y = 0.
    dq = (e * e * ay * ay + b * ay) / (np.sqrt(q) + s0)
    return np.sign(y) * np.log1p((2.0 * e * dq + 2.0 * e * e * ay) / (2.0 * e * s0 + b))


def vst_inverse_np(u: np.ndarray, s0: Any, b: Any, k: float) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    s0 = np.asarray(s0, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    e = 1.0 / float(k)
    au = np.abs(u)
    c0 = 2.0 * e * s0 + b
    w = np.exp(au) * c0
    return np.sign(u) * np.expm1(au) * c0 * (w - b + 2.0 * e * s0) / (4.0 * e * e * w)


def vst_inverse(
    u: torch.Tensor, s0: torch.Tensor, b: torch.Tensor, k: torch.Tensor
) -> torch.Tensor:
    """Data value of u (torch, float32 or wider); s0, b and k broadcast against u."""
    e = 1.0 / k
    au = u.abs()
    c0 = 2.0 * e * s0 + b
    w = torch.exp(au) * c0
    return (
        torch.sign(u)
        * torch.expm1(au)
        * c0
        * (w - b + 2.0 * e * s0)
        / (4.0 * e * e * w)
    )


def vst_slope(
    y: torch.Tensor, s0: torch.Tensor, b: torch.Tensor, k: torch.Tensor
) -> torch.Tensor:
    """dy/du at y: k sqrt(s0^2 + b |y| + (y / k)^2)."""
    return torch.sqrt(k * k * (s0 * s0 + b * y.abs()) + y * y)


# --- the per-view parameters ---


@dataclass
class ValueTransform:
    """A `ValueSpec` with its fitted constants. `s_ref` is the dataset noise scale (data
    units per pixel) that the log-inverse-variance feature is measured against; `s_sb` the
    median noise surface brightness (per arcsec^2) of the global anchor in `arcsec2` units;
    `band_s0` and `band_b` the band anchors and source-Poisson slopes (data units per pixel of
    that band's views), keyed by `instrument_band`."""

    spec: ValueSpec
    s_ref: float
    s_sb: float
    band_s0: dict[str, float] = field(default_factory=dict)
    band_b: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        spec: ValueSpec,
        views: Iterable[Any],
        band_b: dict[str, float] | None = None,
    ) -> "ValueTransform":
        views = list(views)
        if not views:
            raise ValueError("no view to fit the value transform on")
        s_ref = float(np.median([v.noise_scale for v in views]))
        s_sb = float(np.median([v.noise_scale / v.pix_scale_arcsec**2 for v in views]))
        by: dict[str, list[float]] = {}
        for v in views:
            by.setdefault(band_key(v), []).append(float(v.noise_scale))
        band_s0 = {k: float(np.median(x)) for k, x in sorted(by.items())}
        bb: dict[str, float] = {}
        if spec.poisson:
            band_b = band_b or {}
            missing = sorted(set(band_s0) - set(band_b))
            if missing:
                raise ValueError(
                    f"poisson value transform: no slope for bands {missing}"
                )
            for k_ in band_s0:
                x = float(band_b[k_])
                if not (math.isfinite(x) and x >= 0):
                    raise ValueError(
                        f"poisson slope of {k_} must be finite and >= 0, got {x}"
                    )
                bb[k_] = x
        return cls(spec=spec, s_ref=s_ref, s_sb=s_sb, band_s0=band_s0, band_b=bb)

    def as_dict(self) -> dict[str, Any]:
        return {
            "spec": asdict(self.spec),
            "s_ref": self.s_ref,
            "s_sb": self.s_sb,
            "band_s0": dict(self.band_s0),
            "band_b": dict(self.band_b),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ValueTransform":
        return cls(
            spec=ValueSpec(**d["spec"]),
            s_ref=float(d["s_ref"]),
            s_sb=float(d["s_sb"]),
            band_s0={k: float(v) for k, v in d["band_s0"].items()},
            band_b={k: float(v) for k, v in d["band_b"].items()},
        )

    def _band(self, view: Any, table: dict[str, float], what: str) -> float:
        key = band_key(view)
        if key not in table:
            raise KeyError(
                f"value transform: no {what} for band {key} (seen: {sorted(table)})"
            )
        return table[key]

    def params(self, view: Any) -> tuple[float, float, float]:
        """(s0, b, k) of a view's target pixels, data units per pixel (the decoder's
        anchor: `pixel` falls back to `band`)."""
        sp = self.spec
        if sp.anchor == "global":
            s0 = (
                self.s_sb * view.pix_scale_arcsec**2
                if sp.units == "arcsec2"
                else self.s_ref
            )
        else:
            s0 = self._band(view, self.band_s0, "noise scale")
        b = self._band(view, self.band_b, "Poisson slope") if sp.poisson else 0.0
        return float(s0), float(b), float(sp.k)

    def encode(self, view: Any, y: np.ndarray, var: np.ndarray) -> np.ndarray:
        """u of a view's pixels for the model's input (float64); `var` > 0 everywhere."""
        s0, b, k = self.params(view)
        if self.spec.anchor == "pixel":
            # The pixel's own variance already holds its source-Poisson noise, where any.
            return vst_forward(y, np.sqrt(np.asarray(var, dtype=np.float64)), 0.0, k)
        return vst_forward(y, s0, b, k)


def default_transform(value_scale: float) -> ValueTransform:
    """The original transform asinh(y / s) as a `ValueTransform` (no band constants)."""
    return ValueTransform(spec=ValueSpec(), s_ref=float(value_scale), s_sb=math.nan)


def transform_from_ckpt(ck: dict[str, Any]) -> ValueTransform | None:
    """The checkpoint's value transform, or None for the original asinh(y / s) (older
    checkpoints and the default spec), which then keeps its original code path."""
    d = ck.get("values")
    if d is None:
        return None
    vt = ValueTransform.from_dict(d)
    if abs(vt.s_ref - float(ck["value_scale"])) > 1e-9 * abs(vt.s_ref):
        raise ValueError("checkpoint value transform and value_scale disagree")
    return None if vt.spec.is_default else vt
