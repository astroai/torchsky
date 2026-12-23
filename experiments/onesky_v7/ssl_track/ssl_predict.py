"""Prediction writer of the self-supervised track: one `.npz` per held-out exposure.

A held-out exposure is tiled by sky-aligned squares of side `stride`; each region pixel is
owned by exactly one tile (`tiles_for_pixels`), each tile is the centre of one window of side
`stride + 2 margin` (the training window), and only the owned pixels are predicted, so every
pixel is predicted once from a window that extends at least `margin` beyond it. The target's
values never enter: queries carry its geometry and metadata, the variance law its level
variance `var0`.

Files follow the bridge format (`v3_v7_bridge._load_v7_pred_dir`): `mean` and `var` (the full
predictive variance), on the v3 window when one is given, plus `valid`, `y0`, `x0` and a JSON
`provenance` string.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ssl_controls import ControlPrediction
from ssl_geometry import ExposureView
from ssl_models import CompletionModel
from ssl_objectives import predictive_variance
from ssl_sampler import WindowBuilder, collate, tiles_for_pixels


@torch.no_grad()
def predict_exposure(
    model: CompletionModel,
    target: ExposureView,
    builder: WindowBuilder,
    *,
    stride_arcsec: float,
    ladder: str = "T1",
    region: Any = None,
    batch_size: int = 16,
    device: str = "cpu",
    block_guard_arcsec: float | None = None,
    box: tuple[int, int, int, int] | None = None,
    max_pairs: float | None = None,
) -> ControlPrediction:
    """Predict the region's pixels of `target`, each once.

    `block_guard_arcsec` switches to block holdout: each tile is predicted with the target's
    own view in the context, minus the tile and a guard ring. `box` = (y0, y1, x0, x1) limits
    the work (and the returned arrays) to a detector box, for coadds too large to hold; then
    `region` must be callable or None.

    A batch holds at most `batch_size` windows and, with `max_pairs`, at most that many
    context token pairs once padded (n_windows * longest context**2: the attention matrices
    of a masked attention grow so). A batch that still runs out of device memory is split in
    halves and the pair budget lowered to the halves'; one window that does not fit raises.
    Windows are predicted independently, so batching never changes the result.
    """
    if builder.half + 1e-9 < 0.5 * stride_arcsec:
        raise ValueError("window smaller than the tile stride")
    model.to(device).eval()
    y0b, y1b, x0b, x1b = box if box is not None else (0, target.H, 0, target.W)
    if box is not None and region is not None and not callable(region):
        raise ValueError("with a box, region must be callable or None")
    _, okb, _ = target.read_box(y0b, y1b, x0b, x1b)
    IY, IX = np.mgrid[y0b:y1b, x0b:x1b]
    if region is None:
        reg = okb
    elif callable(region):
        reg = okb & np.asarray(region(IY, IX), dtype=bool)
    else:
        reg = okb & np.asarray(region, dtype=bool)[y0b:y1b, x0b:x1b]

    def region_fn(iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
        inside = (iy >= y0b) & (iy < y1b) & (ix >= x0b) & (ix < x1b)
        out = np.zeros(np.shape(iy), dtype=bool)
        out[inside] = reg[iy[inside] - y0b, ix[inside] - x0b]
        return out

    h, w = y1b - y0b, x1b - x0b
    mean = np.full((h, w), np.nan)
    var = np.full((h, w), np.nan)
    var_model = np.full((h, w), np.nan)
    hits = np.zeros((h, w), dtype=np.int64)
    recs = []
    n_tiles = n_empty = 0
    exclude = (
        None if block_guard_arcsec is None else 0.5 * stride_arcsec + block_guard_arcsec
    )

    st = {"max_pairs": max_pairs or None, "n_oom": 0, "t_build": 0.0, "t_model": 0.0}

    def run(rs: list) -> None:
        b = collate(rs, builder, with_target_pix=False).to(device)
        pred, _ = model(b.context, b.queries, b.value_scale)
        V = predictive_variance(b.targets, pred)
        m = b.queries.pix_mask
        yx = b.tgt_pix_yx[m].cpu().numpy()
        mu = pred.mean[m].double().cpu().numpy()
        vv = V[m].double().cpu().numpy()
        vm = pred.var_model[m].double().cpu().numpy()
        iy, ix = yx[:, 0] - y0b, yx[:, 1] - x0b
        np.add.at(hits, (iy, ix), 1)
        mean[iy, ix], var[iy, ix], var_model[iy, ix] = mu, vv, vm

    def flush() -> None:
        t0 = time.perf_counter()
        todo = [list(recs)] if recs else []
        recs.clear()
        while todo:
            rs = todo.pop()
            try:
                run(rs)
                continue
            except torch.OutOfMemoryError:
                if len(rs) == 1:
                    raise
            # Outside the handler, so the failed batch's tensors are released first.
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            h = len(rs) // 2
            st["n_oom"] += 1
            half = max(len(rs[:h]), len(rs[h:])) * _pairs(rs) / len(rs)
            st["max_pairs"] = min(st["max_pairs"] or np.inf, half)
            todo += [rs[h:], rs[:h]]
        st["t_model"] += time.perf_counter() - t0

    for c in tiles_for_pixels(target, IY[reg], IX[reg], stride_arcsec):
        n_tiles += 1
        t0 = time.perf_counter()
        rec = builder.build(
            c,
            target,
            ladder=ladder,
            select_half=0.5 * stride_arcsec,
            half_open=True,
            region=region_fn,
            with_target_values=False,
            exclude_half=exclude,
        )
        st["t_build"] += time.perf_counter() - t0
        if rec is None:
            n_empty += 1
            continue
        if recs and st["max_pairs"] and _pairs(recs + [rec]) > st["max_pairs"]:
            flush()
        recs.append(rec)
        if len(recs) >= batch_size:
            flush()
    flush()
    if np.any(hits > 1):
        raise RuntimeError(
            f"{target.name}: {int((hits > 1).sum())} pixels predicted twice"
        )
    valid = hits == 1
    out = ControlPrediction(
        name=target.name,
        mean=mean,
        var=var,
        var_mean=var_model,
        valid=valid,
        n_contrib=hits,
    )
    out.n_tiles, out.n_tiles_without_context = n_tiles, n_empty  # type: ignore[attr-defined]
    out.origin = (y0b, x0b)  # type: ignore[attr-defined]
    out.timing = {  # type: ignore[attr-defined]
        "build_seconds": st["t_build"],
        "model_seconds": st["t_model"],
        "n_oom_splits": st["n_oom"],
        "max_pairs": st["max_pairs"],
    }
    return out


def _pairs(recs: list) -> float:
    """Context token pairs of a padded batch: n_windows * longest context**2."""
    return len(recs) * float(max(sum(t.n for t in r.context) for r in recs)) ** 2


@dataclass
class FrameMap:
    """Affine map from the loader's data frame to the bridge's (v3) data frame: y_v3 = a y + b."""

    a: float = 1.0
    b: float = 0.0
    rms_rel: float = (
        0.0  # residual RMS of the fit over the v3 err, on common valid pixels
    )
    n_pix: int = 0
    err2_over_var0: float = float(
        "nan"
    )  # median v3 err^2 / mapped var0, for information

    def apply(self, mean: np.ndarray, var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.a * mean + self.b, self.a * self.a * var


def frame_map_to_v3(
    view: ExposureView, v3_rec: Any, *, max_rms_rel: float = 1e-3
) -> FrameMap:
    """Exact affine relation between the loaded target pixels and the v3 `data` on the v3 box.

    Both arrays hold the same measured pixels, so they must agree up to units and a constant;
    the map is fitted on the common valid pixels and the call fails closed when the residual
    is not negligible against the v3 errors (different pixels, a different calibration or a
    misaligned window), instead of scoring predictions in the wrong frame.
    """
    h, w = v3_rec.shape
    if v3_rec.y0 + h > view.H or v3_rec.x0 + w > view.W:
        raise ValueError(f"{view.name}: v3 window outside the loaded detector")
    y, ok_v, var0 = view.read_box(v3_rec.y0, v3_rec.y0 + h, v3_rec.x0, v3_rec.x0 + w)
    ok = v3_rec.valid & ok_v
    n = int(ok.sum())
    if n < 16:
        raise ValueError(
            f"{view.name}: only {n} common valid pixels with the v3 window"
        )
    A = np.stack([y[ok], np.ones(n)], -1)
    coef, *_ = np.linalg.lstsq(A, v3_rec.data[ok], rcond=None)
    a, b = float(coef[0]), float(coef[1])
    res = v3_rec.data[ok] - (a * y[ok] + b)
    rms_rel = float(np.sqrt(np.mean((res / v3_rec.err[ok]) ** 2)))
    if not np.isfinite(rms_rel) or rms_rel > max_rms_rel or a <= 0:
        raise ValueError(
            f"{view.name}: loaded pixels do not map onto the v3 data (a={a:.6g}, b={b:.6g}, "
            f"residual/err rms={rms_rel:.3g}); refusing to write predictions in a wrong frame"
        )
    e2v = float(np.median(v3_rec.err[ok] ** 2 / (a * a * var0[ok])))
    return FrameMap(a=a, b=b, rms_rel=rms_rel, n_pix=n, err2_over_var0=e2v)


def fit_level_offset(view: ExposureView, pred: ControlPrediction) -> float:
    """One constant per exposure from its own data: sum((y - mean)/V) / sum(1/V).

    This is the optional sky-level rule (open question 2): it uses one number of the
    target's data, and must be applied identically to every method compared.
    """
    oy, ox = getattr(pred, "origin", (0, 0))
    h, w_ = pred.valid.shape
    y, ok_v, _ = view.read_box(oy, oy + h, ox, ox + w_)
    ok = pred.valid & ok_v
    w = 1.0 / pred.var[ok]
    return float(np.sum(w * (y[ok] - pred.mean[ok])) / np.sum(w))


def write_prediction_npz(
    path: str | Path,
    pred: ControlPrediction,
    *,
    window: tuple[int, int, int, int] | None = None,
    frame: FrameMap | None = None,
    level_offset: float = 0.0,
    provenance: dict[str, Any] | None = None,
) -> Path:
    """Write `mean`, `var`, `valid`, `y0`, `x0`, `provenance`; window = (y0, x0, h, w)."""
    mean = pred.mean + level_offset
    var = pred.var
    valid = pred.valid
    if frame is not None:
        mean, var = frame.apply(mean, var)
    # Arrays start at detector pixel `origin` (a box prediction); `window` is in detector
    # pixels and must lie inside the predicted box.
    oy, ox = getattr(pred, "origin", (0, 0))
    y0, x0 = oy, ox
    if window is not None:
        y0, x0, h, w = window
        ly, lx = y0 - oy, x0 - ox
        if ly < 0 or lx < 0 or ly + h > valid.shape[0] or lx + w > valid.shape[1]:
            raise ValueError("window outside the predicted box")
        mean, var, valid = (
            mean[ly : ly + h, lx : lx + w],
            var[ly : ly + h, lx : lx + w],
            valid[ly : ly + h, lx : lx + w],
        )
    prov = dict(provenance or {})
    prov.update(level_offset=level_offset)
    if frame is not None:
        prov.update(
            frame_a=frame.a,
            frame_b=frame.b,
            frame_rms_rel=frame.rms_rel,
            err2_over_var0=frame.err2_over_var0,
        )
    prov.update(n_valid=int(valid.sum()), n_pix=int(valid.size))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        p,
        mean=np.where(valid, mean, np.nan),
        var=np.where(valid, var, np.nan),
        valid=valid,
        y0=np.int64(y0),
        x0=np.int64(x0),
        provenance=np.array(json.dumps(prov, sort_keys=True)),
    )
    return p
