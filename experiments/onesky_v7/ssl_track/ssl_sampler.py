"""Window sampler and patch tokenizer of the self-supervised track.

A window is a sky-aligned square on the field tangent plane. Every exposure whose detector
intersects it contributes a crop on its native pixel grid; one exposure is the target, the
others are context. Nothing is resampled: a token is a patch of native pixels of one exposure,
p x p pixels with p = round(token_arcsec / pixel_scale), on a patch grid anchored at the
detector origin, so the same pixel always falls in the same patch.

Sampling (Protocol v2 rules):
- window centres are uniform over the union of the target pool's footprints (rejection with
  acceptance 1 / coverage count, which is exact), with no catalogue and no flux weighting;
- context comes from the context pool only (`train`), and never from the target's own
  exchangeable unit, which is how held-out exposures meet the train set;
- target ladder: T1 keeps the target's band in the context, T2 removes its band, T3 removes
  its instrument.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from ssl_contracts import (
    N_META_FEATURES,
    N_PIX_FEATURES,
    ContextTokens,
    TargetQueries,
    TargetValues,
    Task,
    WindowBatch,
)
from ssl_geometry import ExposureView, asinh_value


@dataclass
class TokenSet:
    """Tokens of one exposure crop inside one window (numpy, unpadded)."""

    view: ExposureView
    pix: np.ndarray  # (n, P, F_pix) float32
    pix_mask: np.ndarray  # (n, P) bool
    pix_off: np.ndarray  # (n, P, 2) float32, token units
    pix_yx: np.ndarray  # (n, P, 2) int64 detector indices, -1 outside the detector
    pos: np.ndarray  # (n, 2) float32 arcsec from the window centre
    meta: np.ndarray  # (n, F_meta) float32
    y: np.ndarray  # (n, P) float64 data (zeros when values are withheld)
    var0: np.ndarray  # (n, P) float64
    feat: np.ndarray | None = None  # (n, D_ext) from an external tokenizer

    @property
    def n(self) -> int:
        return int(self.pos.shape[0])


def patch_size_px(view: ExposureView, token_arcsec: float) -> int:
    return max(1, int(round(token_arcsec / view.pix_scale_arcsec)))


def tokenize_crop(
    view: ExposureView,
    centre: np.ndarray,
    half_arcsec: float,
    *,
    token_arcsec: float,
    value_scale: float,
    epoch0: float,
    with_values: bool = True,
    select_half: float | None = None,
    half_open: bool = False,
    region: Any = None,
    exclude_half: float | None = None,
    values: Any = None,
) -> TokenSet | None:
    """Tokens of `view` inside the window; `None` when the window misses the detector.

    Pixel values enter as asinh(y / value_scale), or through `values` (a
    `ssl_values.ValueTransform`) when given.

    `pix_mask` marks valid detector pixels inside the window square. With `select_half`, it is
    further limited to |offset| <= select_half (or tile ownership with `half_open`), and with
    `region` to pixels inside the region: a detector bool map, or a callable
    `region(iy, ix) -> bool` for detectors too large to map. With `exclude_half`, pixels with
    max(|offset|) <= exclude_half are dropped altogether (a masked block: the view then serves
    as context around its own held-out block).
    """
    c = np.asarray(centre, dtype=np.float64)
    box = view.window_bbox(c, half_arcsec)
    if box is None:
        return None
    y0, y1, x0, x1 = box
    p = patch_size_px(view, token_arcsec)
    py0, py1 = y0 // p, (y1 - 1) // p + 1
    px0, px1 = x0 // p, (x1 - 1) // p + 1
    iy = np.arange(py0 * p, py1 * p)
    ix = np.arange(px0 * p, px1 * p)
    IY, IX = np.meshgrid(iy, ix, indexing="ij")
    on_det = (IY < view.H) & (IX < view.W)
    IYc, IXc = np.minimum(IY, view.H - 1), np.minimum(IX, view.W - 1)
    # One box read (lazy sources read only this box); rows/columns past the detector stay invalid.
    ry1, rx1 = min(py1 * p, view.H), min(px1 * p, view.W)
    yb, okb, vb = view.read_box(py0 * p, ry1, px0 * p, rx1)
    Yd = np.zeros(IY.shape)
    OKd = np.zeros(IY.shape, dtype=bool)
    Vd = np.ones(IY.shape)
    h_, w_ = ry1 - py0 * p, rx1 - px0 * p
    Yd[:h_, :w_], OKd[:h_, :w_], Vd[:h_, :w_] = yb, okb, vb
    sky = view.pix_to_sky(IY.ravel(), IX.ravel()).reshape(IY.shape + (2,))
    off = sky - c[None, None, :]
    inwin = (
        on_det
        & (np.abs(off[..., 0]) <= half_arcsec)
        & (np.abs(off[..., 1]) <= half_arcsec)
    )
    valid = inwin & OKd
    if exclude_half is not None:
        # Closed square: a pixel on the block edge is a target, never context.
        valid &= ~np.all(np.abs(off) <= exclude_half, axis=-1)
    sel = valid.copy()
    if select_half is not None:
        if half_open:
            # Ownership by tile index, computed exactly as in `tiles_for_pixels`, so every pixel of
            # a tiled region belongs to one tile whatever the rounding of the offsets.
            s = 2.0 * select_half
            inner = np.all(np.floor(sky / s) == np.floor(c / s)[None, None, :], axis=-1)
        else:
            inner = np.all(np.abs(off) <= select_half, axis=-1)
        sel &= inner
    if region is not None:
        if callable(region):
            sel &= np.asarray(region(IYc, IXc), dtype=bool).reshape(IY.shape)
        else:
            sel &= np.asarray(region, dtype=bool)[IYc, IXc]

    nPy, nPx = py1 - py0, px1 - px0

    def blocks(a: np.ndarray) -> np.ndarray:
        tail = a.shape[2:]
        return (
            a.reshape((nPy, p, nPx, p) + tail)
            .swapaxes(1, 2)
            .reshape((nPy * nPx, p * p) + tail)
        )

    keep_tok = blocks(valid).any(axis=1)
    if not np.any(keep_tok):
        return None
    # Patch centres: geometric centre of the full patch on the detector (independent of masks).
    pcy = (np.arange(py0, py1) * p + 0.5 * (p - 1)).astype(np.float64)
    pcx = (np.arange(px0, px1) * p + 0.5 * (p - 1)).astype(np.float64)
    PCY, PCX = np.meshgrid(pcy, pcx, indexing="ij")
    cen_sky = view.pix_to_sky(PCY.ravel(), PCX.ravel())
    pos = cen_sky - c[None, :]
    pix_off = (blocks(sky) - cen_sky[:, None, :]) / token_arcsec

    yv = np.where(valid, Yd, 0.0).astype(np.float64)
    v0 = np.where(valid, Vd, 1.0).astype(np.float64)
    if not with_values:
        u = np.zeros_like(yv)
    elif values is not None:
        u = values.encode(view, yv, v0)
    else:
        u = asinh_value(yv, value_scale)
    livar = np.log(value_scale**2 / v0) if with_values else np.zeros_like(v0)
    feat = np.stack(
        [blocks(u), blocks(livar), pix_off[..., 0], pix_off[..., 1]], axis=-1
    ).astype(np.float32)
    yx = np.stack([np.where(on_det, IY, -1), np.where(on_det, IX, -1)], axis=-1)
    J = view.jacobian_at(c)
    meta = view.meta_vector(
        J, np.stack([PCX.ravel(), PCY.ravel()], axis=-1), token_arcsec, epoch0
    )
    k = keep_tok
    return TokenSet(
        view=view,
        pix=feat[k],
        pix_mask=blocks(sel)[k]
        if select_half is not None or region is not None
        else blocks(valid)[k],
        pix_off=pix_off[k].astype(np.float32),
        pix_yx=blocks(yx)[k].astype(np.int64),
        pos=pos[k].astype(np.float32),
        meta=meta[k],
        y=blocks(yv)[k] if with_values else np.zeros_like(blocks(yv)[k]),
        var0=blocks(v0)[k],
    )


@dataclass
class WindowRecord:
    centre: (
        np.ndarray
    )  # absolute tangent-plane centre, kept for provenance and tiling only
    target: TokenSet
    context: list[TokenSet]
    provenance: dict[str, Any]


class WindowBuilder:
    """Builds the crops of one window: context from the pool, never from the target's unit."""

    def __init__(
        self,
        context_pool: list[ExposureView],
        *,
        window_arcsec: float,
        token_arcsec: float,
        value_scale: float,
        epoch0: float,
        context_tokenizer: Any = None,
        values: Any = None,
    ) -> None:
        # `context_tokenizer` has the signature of `tokenize_crop`; an external tokenizer (a
        # frozen backbone) plugs in here. Targets always use the native tokenizer.
        self.tokenize = (
            context_tokenizer if context_tokenizer is not None else tokenize_crop
        )
        self.pool = list(context_pool)
        self.window_arcsec = float(window_arcsec)
        self.half = 0.5 * float(window_arcsec)
        self.token_arcsec = float(token_arcsec)
        self.value_scale = float(value_scale)
        # A `ssl_values.ValueTransform`, or None for the original asinh(y / value_scale).
        self.values = values
        if (
            values is not None
            and abs(values.s_ref - self.value_scale) > 1e-9 * self.value_scale
        ):
            raise ValueError("value transform and value_scale disagree")
        self.epoch0 = float(epoch0)
        cs = (
            np.stack([v.corners_sky for v in self.pool])
            if self.pool
            else np.zeros((0, 4, 2))
        )
        self._lo = cs.min(axis=1) if len(cs) else cs
        self._hi = cs.max(axis=1) if len(cs) else cs

    def candidates(self, centre: np.ndarray) -> list[int]:
        if not self.pool:
            return []
        c = np.asarray(centre)
        hit = np.all((self._lo <= c + self.half) & (self._hi >= c - self.half), axis=1)
        return [int(i) for i in np.flatnonzero(hit)]

    def context_for(
        self, centre: np.ndarray, target: ExposureView, ladder: str
    ) -> list[TokenSet]:
        out: list[TokenSet] = []
        for i in self.candidates(centre):
            v = self.pool[i]
            if v is target or v.meta.unit == target.meta.unit:
                continue
            if ladder == "T2" and v.meta.band == target.meta.band:
                continue
            if ladder == "T3" and v.meta.instrument == target.meta.instrument:
                continue
            ts = self.tokenize(
                v,
                centre,
                self.half,
                token_arcsec=self.token_arcsec,
                value_scale=self.value_scale,
                epoch0=self.epoch0,
                with_values=True,
                values=self.values,
            )
            if ts is not None and ts.n > 0:
                out.append(ts)
        return out

    def build(
        self,
        centre: np.ndarray,
        target: ExposureView,
        *,
        ladder: str = "T1",
        select_half: float,
        half_open: bool = False,
        region: Any = None,
        with_target_values: bool = True,
        exclude_half: float | None = None,
    ) -> WindowRecord | None:
        """One window. With `exclude_half` (block holdout) the target's own view joins the
        context with the block max(|offset|) <= exclude_half removed."""
        if exclude_half is not None and exclude_half < select_half:
            raise ValueError("the excluded block must cover the scored block")
        tgt = tokenize_crop(
            target,
            centre,
            self.half,
            token_arcsec=self.token_arcsec,
            value_scale=self.value_scale,
            epoch0=self.epoch0,
            with_values=with_target_values,
            values=self.values,
            select_half=select_half,
            half_open=half_open,
            region=region,
        )
        if tgt is None or not tgt.pix_mask.any():
            return None
        ctx = self.context_for(centre, target, ladder)
        target_frame = -1  # the context frame holding the target's own view, if any
        if exclude_half is not None:
            # The target's own view, block removed, through the same context tokenizer.
            own = self.tokenize(
                target,
                centre,
                self.half,
                token_arcsec=self.token_arcsec,
                value_scale=self.value_scale,
                epoch0=self.epoch0,
                with_values=True,
                exclude_half=exclude_half,
                values=self.values,
            )
            if own is not None and own.n > 0:
                ctx = [own] + ctx
                target_frame = 0
        if not ctx:
            return None
        if ladder == "T1" and not any(
            t.view.meta.band == target.meta.band for t in ctx
        ):
            return None
        return WindowRecord(
            centre=np.asarray(centre, dtype=np.float64),
            target=tgt,
            context=ctx,
            provenance={
                "target": target.name,
                "context": [t.view.name for t in ctx],
                "ladder": ladder,
                "exclude_half": exclude_half,
                "target_frame": target_frame,
            },
        )


class WindowSampler:
    """Draws training or tuning windows: uniform sky centres, then a target, then its context."""

    def __init__(
        self,
        target_pool: list[ExposureView],
        builder: WindowBuilder,
        task: Task,
        *,
        seed: int = 0,
        centre_ok: Any = None,
        chunk_arcsec: float | None = None,
        per_chunk: int = 1,
        chunk_streams: int = 1,
    ) -> None:
        """`centre_ok(centre, half) -> bool` restricts windows, e.g. to lie wholly inside the
        sky cells of one split.

        Locality (`chunk_arcsec`, `per_chunk`): an accepted window's centre anchors the sky
        square of side `chunk_arcsec` (on a fixed grid) that holds it, and the next
        `per_chunk - 1` windows are drawn uniformly inside that square, under the same rules,
        before a new anchor is drawn from the whole footprint. The anchor is uniform over the
        usable footprint, so its square is chosen in proportion to the usable area it holds,
        and every window stays uniform over the footprint; consecutive windows then read the
        same few coadd blocks. A square that yields no window in `max_tries` draws is left
        early (it then holds almost no usable area). With `chunk_streams` = K > 1, K squares
        are open at once and consecutive windows take turns among them, so a batch of B
        windows spans min(B, K) squares instead of about B / per_chunk; each stream is the
        process above, so windows stay uniform, and the block cache must hold K squares."""
        if not target_pool:
            raise ValueError("empty target pool")
        if chunk_arcsec is not None and chunk_arcsec <= 0:
            raise ValueError("chunk_arcsec must be positive")
        self.chunk = None if chunk_arcsec is None else float(chunk_arcsec)
        self.per_chunk = max(1, int(per_chunk))
        self._chunk_lo: np.ndarray | None = None
        self._chunk_left = 0
        self._chunk_queue: list[np.ndarray] = []
        self.chunk_streams = max(1, int(chunk_streams))
        self._streams = [(None, 0, []) for _ in range(self.chunk_streams)]
        self._stream = 0
        self.centre_ok = centre_ok
        self.targets = list(target_pool)
        self.builder = builder
        self.task = task
        self.rng = np.random.default_rng(seed)
        area = np.array([v.area_arcsec2 for v in self.targets], dtype=np.float64)
        self._p_area = area / area.sum()
        self._queue: list[np.ndarray] = []
        # Tangent-plane boxes of the detectors, padded for curved edges of distorted WCSs:
        # the exact test runs only on detectors whose box holds the point, so a pool of
        # thousands of coadd patches costs a handful of WCS calls per point.
        cs = np.stack([v.corners_sky for v in self.targets])
        self._lo = cs.min(axis=1) - self.BOX_PAD_ARCSEC
        self._hi = cs.max(axis=1) + self.BOX_PAD_ARCSEC

    BOX_PAD_ARCSEC = 10.0

    def _in_boxes(self, r: np.ndarray) -> np.ndarray:
        """(N, n_targets) True where a point lies in a detector's padded box."""
        return np.all(
            (r[:, None, :] >= self._lo[None]) & (r[:, None, :] <= self._hi[None]),
            axis=-1,
        )

    def coverage(self, r: np.ndarray) -> np.ndarray:
        """Number of target-pool detectors containing each sky offset (exact WCS)."""
        cnt = np.zeros(r.shape[0], dtype=np.int64)
        inb = self._in_boxes(r)
        for t in np.flatnonzero(inb.any(axis=0)):
            sel = np.flatnonzero(inb[:, t])
            cnt[sel] += self.targets[t].contains(r[sel])
        return cnt

    def _refill(self, n: int = 256) -> None:
        idx = self.rng.choice(len(self.targets), size=n, p=self._p_area)
        r = np.empty((n, 2), dtype=np.float64)
        for k in np.unique(idx):
            sel = np.flatnonzero(idx == k)
            v = self.targets[k]
            iy = self.rng.uniform(-0.5, v.H - 0.5, size=sel.size)
            ix = self.rng.uniform(-0.5, v.W - 0.5, size=sel.size)
            r[sel] = v.pix_to_sky(np.clip(iy, 0, v.H - 1), np.clip(ix, 0, v.W - 1))
        cnt = np.maximum(self.coverage(r), 1)
        acc = self.rng.uniform(size=n) < 1.0 / cnt
        self._queue.extend(list(r[acc]))

    def next_centre(self) -> np.ndarray:
        while not self._queue:
            self._refill()
        return self._queue.pop()

    def _refill_chunk(self, n: int = 64) -> None:
        """Uniform points of the footprint inside the current chunk square. Proposals are
        uniform in the square already, so every point on a detector is kept, whatever its
        coverage (the 1 / coverage acceptance belongs to `_refill`, whose proposals are
        area-weighted detectors); points off every detector are dropped."""
        assert self._chunk_lo is not None and self.chunk is not None
        r = self._chunk_lo + self.rng.uniform(0.0, self.chunk, size=(n, 2))
        self._chunk_queue.extend(list(r[self.coverage(r) > 0]))

    def _next_in_chunk(self) -> np.ndarray:
        for _ in range(64):
            if self._chunk_queue:
                return self._chunk_queue.pop()
            self._refill_chunk()
        raise RuntimeError("chunk square holds no footprint")

    def _accepted(self, c: np.ndarray, in_chunk: bool) -> None:
        if self.chunk is None or self.per_chunk == 1:
            return
        if in_chunk:
            self._chunk_left -= 1
        else:
            self._chunk_lo = np.floor(c / self.chunk) * self.chunk
            self._chunk_left = self.per_chunk - 1
            self._chunk_queue.clear()

    # Rejection draws per window before giving up. Exact at any value; split-restricted
    # sampling on small sky cells (synthetic fields) accepts only a few per cent of draws.
    MAX_TRIES = 4000

    def sample(self, max_tries: int | None = None) -> WindowRecord:
        if self.chunk is None or self.chunk_streams == 1:
            return self._sample_one(max_tries)
        k = self._stream
        self._chunk_lo, self._chunk_left, self._chunk_queue = self._streams[k]
        try:
            return self._sample_one(max_tries)
        finally:
            self._streams[k] = (self._chunk_lo, self._chunk_left, self._chunk_queue)
            self._stream = (k + 1) % self.chunk_streams

    def _sample_one(self, max_tries: int | None = None) -> WindowRecord:
        max_tries = self.MAX_TRIES if max_tries is None else max_tries
        b = self.builder
        sel_half, exclude = scored_halves(self.task, b)
        in_chunk = self.chunk is not None and self._chunk_left > 0
        for _ in range(max_tries):
            c = self._next_in_chunk() if in_chunk else self.next_centre()
            if self.centre_ok is not None and not self.centre_ok(c, b.half):
                continue
            near = np.flatnonzero(self._in_boxes(c[None, :])[0])
            covering = [
                self.targets[t]
                for t in near
                if bool(self.targets[t].contains(c[None, :])[0])
            ]
            if not covering:
                continue
            tgt = covering[int(self.rng.integers(len(covering)))]
            rec = b.build(
                c,
                tgt,
                ladder=self.task.ladder,
                select_half=sel_half,
                exclude_half=exclude,
            )
            if rec is not None:
                self._accepted(c, in_chunk)
                return rec
        if in_chunk:
            self._chunk_left = 0  # leave a square with almost no usable area
            return self._sample_one(max_tries)
        raise RuntimeError(
            f"no usable window in {max_tries} draws; check pools and ladder"
        )

    def sample_batch(self, batch_size: int) -> WindowBatch:
        return collate([self.sample() for _ in range(batch_size)], self.builder)

    def usable_area(self, n: int = 20000, seed: int = 12345) -> float:
        """Monte Carlo area [arcsec^2] of the footprint where `centre_ok` holds: uniform
        points of the union of the target footprints (area-weighted detector, then
        acceptance 1 / coverage, as `next_centre` draws them), with the union's area
        sum(area) * E[1 / coverage]. A separate generator leaves the sampler's draws as
        they are. Windows that fail for other reasons (masked context) are not counted. A filter
        with `many(centres, half)` (`SkySplit.centre_ok`) is evaluated for all points at once."""
        rng = np.random.default_rng(seed)
        area = np.array([v.area_arcsec2 for v in self.targets], dtype=np.float64)
        idx = rng.choice(len(self.targets), size=n, p=self._p_area)
        r = np.empty((n, 2), dtype=np.float64)
        for k in np.unique(idx):
            sel = np.flatnonzero(idx == k)
            v = self.targets[k]
            iy = rng.uniform(-0.5, v.H - 0.5, size=sel.size)
            ix = rng.uniform(-0.5, v.W - 0.5, size=sel.size)
            r[sel] = v.pix_to_sky(np.clip(iy, 0, v.H - 1), np.clip(ix, 0, v.W - 1))
        inv = 1.0 / np.maximum(self.coverage(r), 1)
        union = float(area.sum() * inv.mean())
        if self.centre_ok is None:
            return union
        many = getattr(self.centre_ok, "many", None)
        if many is not None:
            ok = np.asarray(many(r, self.builder.half), dtype=bool)
        else:
            ok = np.array([bool(self.centre_ok(c, self.builder.half)) for c in r])
        # Points are drawn with density proportional to coverage; weight by 1 / coverage.
        return union * float((ok * inv).sum() / inv.sum())


class MixtureSampler:
    """Windows from several fields, each with its own sampler (and tangent plane): a field is
    drawn with probability proportional to its weight, the usable area of its footprint, so
    window centres stay uniform over the union of the fields. With locality, a field is kept
    for `per_chunk` consecutive windows, so a run of windows stays in one sky square."""

    def __init__(
        self,
        samplers: list[WindowSampler],
        weights: list[float],
        *,
        seed: int = 0,
        per_chunk: int = 1,
    ):
        w = np.asarray(weights, dtype=np.float64)
        if len(samplers) != len(w) or not len(w) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("one non-negative weight per sampler, not all zero")
        self.samplers = list(samplers)
        self.p = w / w.sum()
        self.rng = np.random.default_rng(seed)
        self.per_chunk = max(1, int(per_chunk))
        self._k, self._left = 0, 0
        self.counts = np.zeros(len(w), dtype=np.int64)
        self.builder = samplers[0].builder

    def sample(self) -> WindowRecord:
        if self._left == 0:
            self._k = int(self.rng.choice(len(self.p), p=self.p))
            self._left = self.per_chunk
        self._left -= 1
        self.counts[self._k] += 1
        return self.samplers[self._k].sample()

    def sample_batch(self, batch_size: int) -> WindowBatch:
        return collate([self.sample() for _ in range(batch_size)], self.builder)


def scored_halves(task: Task, builder: "WindowBuilder") -> tuple[float, float | None]:
    """Half-side of the scored square and of the excluded block (None without block holdout)."""
    if task.holdout == "block":
        sel = task.block_half_arcsec
        excl = sel + task.block_guard_arcsec
        if sel + task.loss_margin_arcsec > builder.half + 1e-9:
            raise ValueError(
                "held-out block plus the loss margin is larger than the window"
            )
        return sel, excl
    return max(builder.half - task.loss_margin_arcsec, 0.5 * builder.token_arcsec), None


def pack_context(contexts: list[list[TokenSet]], P: int | None = None) -> ContextTokens:
    """Pad and stack the context token sets of several windows (float32 tensors); `P` is the
    padded pixel count per token (default: the largest in the contexts)."""
    B = len(contexts)
    N = max(sum(t.n for t in ctx) for ctx in contexts)
    if P is None:
        P = max(max(t.pix.shape[1] for t in ctx) for ctx in contexts)
    cpix = np.zeros((B, N, P, N_PIX_FEATURES), np.float32)
    cpm = np.zeros((B, N, P), bool)
    cmeta = np.zeros((B, N, N_META_FEATURES), np.float32)
    cinst = np.zeros((B, N), np.int64)
    cpos = np.zeros((B, N, 2), np.float32)
    cframe = np.full((B, N), -1, np.int64)
    cmask = np.zeros((B, N), bool)
    d_ext = next(
        (t.feat.shape[1] for ctx in contexts for t in ctx if t.feat is not None), 0
    )
    cfeat = np.zeros((B, N, d_ext), np.float32) if d_ext else None
    for b, ctx in enumerate(contexts):
        k = 0
        for f, t in enumerate(ctx):
            n, p = t.n, t.pix.shape[1]
            cpix[b, k : k + n, :p] = t.pix
            cpm[b, k : k + n, :p] = t.pix_mask
            cmeta[b, k : k + n] = t.meta
            cinst[b, k : k + n] = instrument_id(t.view.meta.instrument)
            cpos[b, k : k + n] = t.pos
            cframe[b, k : k + n] = f
            cmask[b, k : k + n] = True
            if cfeat is not None:
                if t.feat is None:
                    raise ValueError("mixing external and native tokens in one batch")
                cfeat[b, k : k + n] = t.feat
            k += n
    T = torch.from_numpy
    return ContextTokens(
        pix=T(cpix),
        pix_mask=T(cpm),
        meta=T(cmeta),
        inst=T(cinst),
        pos=T(cpos),
        frame=T(cframe),
        mask=T(cmask),
        feat=None if cfeat is None else T(cfeat),
    )


def collate(
    records: list[WindowRecord], builder: WindowBuilder, *, with_target_pix: bool = True
) -> WindowBatch:
    """Pad and stack window records into a `WindowBatch` (float32 tensors)."""
    B = len(records)
    P = max(max(t.pix.shape[1] for t in r.context) for r in records)
    M = max(r.target.n for r in records)
    Pq = max(r.target.pix.shape[1] for r in records)
    P = max(P, Pq)

    qmeta = np.zeros((B, M, N_META_FEATURES), np.float32)
    qinst = np.zeros((B, M), np.int64)
    qpos = np.zeros((B, M, 2), np.float32)
    qmask = np.zeros((B, M), bool)
    qoff = np.zeros((B, M, P, 2), np.float32)
    qpm = np.zeros((B, M, P), bool)
    ty = np.zeros((B, M, P), np.float32)
    tv0 = np.ones((B, M, P), np.float32)
    tpix = np.zeros((B, M, P, N_PIX_FEATURES), np.float32)
    tyx = np.full((B, M, P, 2), -1, np.int64)
    law = np.zeros((B, 4), np.float32)
    vt = getattr(builder, "values", None)
    vparam = np.zeros((B, 3), np.float32) if vt is not None else None

    for b, r in enumerate(records):
        t = r.target
        m, p = t.n, t.pix.shape[1]
        qmeta[b, :m] = t.meta
        qinst[b, :m] = instrument_id(t.view.meta.instrument)
        qpos[b, :m] = t.pos
        qmask[b, :m] = True
        qoff[b, :m, :p] = t.pix_off
        qpm[b, :m, :p] = t.pix_mask
        ty[b, :m, :p] = t.y
        tv0[b, :m, :p] = t.var0
        tpix[b, :m, :p] = t.pix
        tyx[b, :m, :p] = t.pix_yx
        vl = t.view.var_law
        law[b] = [
            vl["var0_level"],
            vl["gain_inv"],
            vl["model_err_frac"],
            vl["var0_photon"],
        ]
        if vparam is not None:
            vparam[b] = vt.params(t.view)

    T = torch.from_numpy
    batch = WindowBatch(
        context=pack_context([r.context for r in records], P),
        queries=TargetQueries(
            meta=T(qmeta),
            inst=T(qinst),
            pos=T(qpos),
            mask=T(qmask),
            pix_off=T(qoff),
            pix_mask=T(qpm),
            frame=torch.tensor(
                [int(r.provenance.get("target_frame", -1)) for r in records],
                dtype=torch.int64,
            ),
            vparam=None if vparam is None else T(vparam),
        ),
        targets=TargetValues(
            y=T(ty),
            var0=T(tv0),
            pix_mask=T(qpm.copy()),
            var0_level=T(law[:, 0].copy()),
            gain_inv=T(law[:, 1].copy()),
            model_err_frac=T(law[:, 2].copy()),
            var0_photon=T(law[:, 3].copy()),
            pix=T(tpix) if with_target_pix else None,
        ),
        window_arcsec=builder.window_arcsec,
        token_arcsec=builder.token_arcsec,
        value_scale=builder.value_scale,
        tgt_pix_yx=T(tyx),
        provenance=[
            dict(r.provenance, centre=[float(x) for x in r.centre]) for r in records
        ],
    )
    return batch


INSTRUMENTS: tuple[str, ...] = (
    "UNKNOWN",
    "NIRCAM",
    "WFC3_IR",
    "MIRI",
    "NIRISS",
    "ACS",
    "WFC3_UVIS",
    "SPHEREX",
    "EUCLID",
)


def instrument_id(name: str) -> int:
    n = str(name).upper()
    return INSTRUMENTS.index(n) if n in INSTRUMENTS else 0


def epoch_reference(views: list[ExposureView]) -> float:
    return float(np.median([v.epoch_yr for v in views])) if views else 0.0


def tiles_for_pixels(
    view: ExposureView, iy: np.ndarray, ix: np.ndarray, stride_arcsec: float
) -> list[np.ndarray]:
    """Centres of sky-aligned tiles of side `stride_arcsec` that own the given pixels.

    Each pixel belongs to exactly one tile, the one whose half-open square
    [c - s/2, c + s/2) contains its sky offset, so no pixel is predicted twice.
    """
    iy, ix = np.asarray(iy), np.asarray(ix)
    if iy.size == 0:
        return []
    r = view.pix_to_sky(iy, ix)
    s = float(stride_arcsec)
    cells = np.unique(np.floor(r / s).astype(np.int64), axis=0)
    return [(cell.astype(np.float64) + 0.5) * s for cell in cells]


def window_tiles(
    view: ExposureView, region: np.ndarray, stride_arcsec: float
) -> list[np.ndarray]:
    """`tiles_for_pixels` over the True pixels of a full-detector boolean region."""
    iy, ix = np.nonzero(region)
    return tiles_for_pixels(view, iy, ix, stride_arcsec)


def window_half_for_stride(stride_arcsec: float, margin_arcsec: float) -> float:
    return 0.5 * stride_arcsec + margin_arcsec


def check_finite(x: float, what: str) -> float:
    if not math.isfinite(x):
        raise ValueError(f"{what} is not finite")
    return x
