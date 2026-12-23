"""Embedding port of the wide track: frozen sky latents at sky positions.

A position's window is centred on it and holds every view that covers it, with nothing
excluded: this is the representation that probes read after training, with labels the
encoder never saw. Positions come from a table of (ra, dec), such as a spectroscopic
compilation, or from a regular grid over the cells of one split. Pooled features:

  centre  latent items, softmax weights exp(-|pos|^2 / 2 s^2) with s the latent cell size
  mean    plain mean of the latent items over the window
  tokens  final token states of all views, the same weights with s the token size

Controls on the same positions, through the same probes:

  random  the same architecture with untrained weights (`--random-init`)
  ext     a frozen external backbone (`--external`): its token features pooled per band with
          the `tokens` weights and concatenated in band order (zeros and a coverage flag
          where a band is missing)
  ap      per-band aperture fluxes measured on the coadd pixels, always written

Aperture fluxes: circular apertures of fixed radius on each band's coadd that covers the
position (the view where it lies farthest from the detector edges, which is the patch that
owns it when patches overlap). Pixel weights are the fraction of an 8 x 8 sub-pixel grid
inside the circle, mapped to the sky with the local WCS Jacobian. `ap_frac` is the valid
share of the aperture's weight; the flux is the valid weighted sum divided by it, so with
`ap_frac` = 1 it is the plain sum. Probes choose the `ap_frac` they accept. The apertures are
not PSF matched: colours carry the band-to-band seeing difference, as fixed-aperture colours
always do.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from ssl_coadds import (
    format_read_stats,
    heartbeat,
    merge_read_stats,
    read_stats,
    reset_read_stats,
)
from ssl_contracts import ContextTokens
from ssl_geometry import ExposureView
from ssl_models import latent_grid
from ssl_regions import SkySplit, radec_to_tangent, tangent_to_radec
from ssl_sampler import TokenSet, WindowBuilder, pack_context

POOLS = ("centre", "mean", "tokens")
AP_SUB = 8  # sub-pixel grid per axis of the aperture weights


def band_key(v: ExposureView) -> str:
    return f"{v.meta.instrument}_{v.meta.band}"


def band_order(views: Iterable[ExposureView]) -> list[str]:
    """Band keys sorted by bandpass centre (then name)."""
    cen: dict[str, float] = {}
    for v in views:
        lo, hi = v.meta.band_edges_um
        cen.setdefault(band_key(v), 0.5 * (float(lo) + float(hi)))
    return sorted(cen, key=lambda k: (cen[k], k))


# ------------------------------------------------------------------------------------------
# Positions


@dataclass
class Positions:
    r: np.ndarray  # (N, 2) tangent-plane offsets [arcsec]
    ra: np.ndarray  # (N,) deg
    dec: np.ndarray  # (N,) deg
    ids: np.ndarray | None = None
    columns: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.r)

    def subset(self, keep: np.ndarray) -> "Positions":
        return Positions(
            r=self.r[keep],
            ra=self.ra[keep],
            dec=self.dec[keep],
            ids=None if self.ids is None else self.ids[keep],
            columns={k: v[keep] for k, v in self.columns.items()},
        )


def read_table(path: str, columns: list[str], *, hdu: int = 1) -> dict[str, np.ndarray]:
    """Columns of a Parquet, CSV or FITS table (FITS through torchfits)."""
    import pyarrow as pa

    p = str(path)
    low = p.lower()
    if low.endswith((".parquet", ".pq")):
        import pyarrow.parquet as pq

        t = pq.read_table(p, columns=columns)
    elif low.endswith((".csv", ".csv.gz", ".txt")):
        import pyarrow.csv as pcsv

        t = pcsv.read_csv(p).select(columns)
    elif low.endswith((".fits", ".fit", ".fits.gz", ".fz")):
        import torchfits

        d = torchfits.read(p, hdu=hdu, columns=columns)
        t = torchfits.to_arrow(d, decode_bytes=True)
    else:
        raise ValueError(f"{p}: unknown table format (parquet, csv or fits)")
    missing = [c for c in columns if c not in t.column_names]
    if missing:
        raise ValueError(f"{p}: missing columns {missing}")
    out: dict[str, np.ndarray] = {}
    for c in columns:
        col = t.column(c)
        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            out[c] = np.asarray(col.to_pylist(), dtype=object)
        else:
            out[c] = np.asarray(
                col.to_numpy(zero_copy_only=False), dtype=np.float64
            ).ravel()
    return out


def table_positions(
    path: str,
    ra0_deg: float,
    dec0_deg: float,
    *,
    ra_col: str = "ra",
    dec_col: str = "dec",
    id_col: str | None = None,
    keep_cols: Iterable[str] = (),
    hdu: int = 1,
) -> Positions:
    keep = [c for c in keep_cols if c]
    cols = [ra_col, dec_col] + ([id_col] if id_col else []) + keep
    d = read_table(path, list(dict.fromkeys(cols)), hdu=hdu)
    ra, dec = d[ra_col].astype(np.float64), d[dec_col].astype(np.float64)
    ok = np.isfinite(ra) & np.isfinite(dec)
    r = radec_to_tangent(
        np.where(ok, ra, 0.0), np.where(ok, dec, 0.0), ra0_deg, dec0_deg
    )
    r[~ok] = np.nan
    return Positions(
        r=r,
        ra=ra,
        dec=dec,
        ids=d[id_col] if id_col else None,
        columns={c: d[c] for c in keep},
    )


def grid_positions(
    views: list[ExposureView],
    split: SkySplit,
    which: str,
    step_arcsec: float,
    ra0_deg: float,
    dec0_deg: float,
    *,
    jitter: bool = True,
    seed: int = 0,
) -> Positions:
    """A square lattice of step `step_arcsec` on the field tangent plane, anchored at the
    origin, kept where a view covers it and its cell belongs to one of the comma-separated
    splits `which` (`all` keeps every split). With `jitter`, each point moves uniformly
    within its lattice cell: a fixed step against the pixel grid would otherwise make the
    sub-pixel phase of the windows a smooth function of position, which a position probe
    reads as a leak."""
    cs = np.concatenate([v.corners_sky for v in views])
    lo = np.floor(cs.min(axis=0) / step_arcsec) * step_arcsec
    hi = np.ceil(cs.max(axis=0) / step_arcsec) * step_arcsec
    gx = np.arange(lo[0], hi[0] + 0.5 * step_arcsec, step_arcsec)
    gy = np.arange(lo[1], hi[1] + 0.5 * step_arcsec, step_arcsec)
    XX, YY = np.meshgrid(gx, gy)
    r = np.stack([XX.ravel(), YY.ravel()], axis=-1)
    if jitter:
        rng = np.random.default_rng(seed)
        r = r + rng.uniform(-0.5, 0.5, r.shape) * step_arcsec
    cov = np.zeros(len(r), bool)
    for v in views:
        bb = (r >= v.corners_sky.min(0)) & (r <= v.corners_sky.max(0))
        m = np.flatnonzero(bb.all(axis=1) & ~cov)
        if len(m):
            cov[m] |= v.contains(r[m])
    r = r[cov]
    if which != "all":
        want = [split.names.index(w) for w in which.split(",") if w]
        k = split.split_index_of_cells(split.cells_of_offsets(r))
        r = r[np.isin(k, want)]
    ra, dec = tangent_to_radec(r, ra0_deg, dec0_deg)
    return Positions(r=r, ra=ra, dec=dec)


# ------------------------------------------------------------------------------------------
# Latents


def locality_order(r: np.ndarray) -> np.ndarray:
    """Indices of the sky offsets r (N, 2) in Z order (Morton order on a 2^16 grid over
    their bounding box), so consecutive positions are near each other at every scale and
    reuse the same pixel blocks. Rows with a non-finite offset come last."""
    r = np.asarray(r, dtype=np.float64).reshape(-1, 2)
    ok = np.all(np.isfinite(r), axis=1)
    code = np.full(len(r), np.iinfo(np.uint64).max, dtype=np.uint64)
    if ok.any():
        lo = r[ok].min(axis=0)
        span = np.maximum(r[ok].max(axis=0) - lo, 1e-300)
        q = np.clip(((r[ok] - lo) / span * 65535.0).round(), 0, 65535).astype(np.uint64)

        def spread(v: np.ndarray) -> np.ndarray:
            v = (v | (v << np.uint64(8))) & np.uint64(0x00FF00FF)
            v = (v | (v << np.uint64(4))) & np.uint64(0x0F0F0F0F)
            v = (v | (v << np.uint64(2))) & np.uint64(0x33333333)
            return (v | (v << np.uint64(1))) & np.uint64(0x55555555)

        code[ok] = spread(q[:, 0]) | (spread(q[:, 1]) << np.uint64(1))
    return np.argsort(code, kind="stable")


def reading_order(views: list[ExposureView], r: np.ndarray) -> np.ndarray:
    """Indices of the sky offsets r (N, 2) in the order the coadds' pixel blocks are laid
    out: bands of the smallest block height over the views (a strip of full rows for
    row-tiled planes, in arcsec), top to bottom, and along x within a band, alternating
    direction. Consecutive positions then fall in the same full-width strips and, along a
    band, in the same square blocks. Views without blocks (in memory) give `locality_order`.
    Rows with a non-finite offset come last."""
    r = np.asarray(r, dtype=np.float64).reshape(-1, 2)
    hs = [
        float(v.spec.block_hw[0]) * v.pix_scale_arcsec
        for v in views
        if getattr(v, "lazy", False) and hasattr(v.spec, "block_hw")
    ]
    if not hs:
        return locality_order(r)
    ok = np.all(np.isfinite(r), axis=1)
    band = np.zeros(len(r))
    x = np.zeros(len(r))
    if ok.any():
        band[ok] = np.floor((r[ok, 1] - r[ok, 1].min()) / min(hs))
        x[ok] = np.where(band[ok] % 2 == 0, r[ok, 0], -r[ok, 0])
    return np.lexsort((x, band, (~ok).astype(np.int8)))


class _ChunkStream(torch.utils.data.IterableDataset):
    """Runs of positions in reading order: the order is cut into one contiguous share
    per worker (each worker's block cache then serves neighbours), read in chunks."""

    def __init__(self, fn, shares: list[np.ndarray], chunk: int) -> None:
        super().__init__()
        self.fn, self.shares, self.chunk = fn, shares, max(1, int(chunk))

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        shares = self.shares if wi is None else self.shares[wi.id :: wi.num_workers]
        for sh in shares:
            for s in range(0, len(sh), self.chunk):
                yield self.fn(sh[s : s + self.chunk])


def _worker_init(_: int) -> None:
    """A window-building worker: one torch thread, its own read counters."""
    torch.set_num_threads(1)
    reset_read_stats()


def _as_is(x):
    """Worker results pass unchanged (no numpy-to-tensor conversion, so token arrays
    are pickled with the result rather than sent as shared-memory tensors)."""
    return x


def context_at(
    builder: WindowBuilder, centre: np.ndarray, drop_bands: Iterable[str] = ()
) -> list[TokenSet]:
    """Tokens of every view covering the window centred on `centre`, except dropped band
    keys (`instrument_band`) or bare band names."""
    drop = set(drop_bands)
    out = []
    for i in builder.candidates(centre):
        v = builder.pool[i]
        if v.meta.band in drop or band_key(v) in drop:
            continue
        ts = builder.tokenize(
            v,
            centre,
            builder.half,
            token_arcsec=builder.token_arcsec,
            value_scale=builder.value_scale,
            epoch0=builder.epoch0,
            with_values=True,
            values=getattr(builder, "values", None),
        )
        if ts is not None and ts.n > 0:
            out.append(ts)
    return out


def _ctx_to(ctx: ContextTokens, device: str) -> ContextTokens:
    return ContextTokens(
        **{
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in vars(ctx).items()
        }
    )


def _softmax_pool(
    feat: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor, sigma: float
) -> torch.Tensor:
    """Masked softmax of -|pos|^2 / 2 sigma^2 over items: a Gaussian centred on the window
    centre, normalised over the items that exist."""
    logit = -(pos.double() ** 2).sum(-1) / (2.0 * sigma**2)
    logit = logit.masked_fill(~mask, -math.inf)
    w = torch.softmax(logit, dim=-1).to(feat.dtype)
    return (w[..., None] * feat).sum(-2)


@torch.no_grad()
def embed_positions(
    encoder: torch.nn.Module,
    builder: WindowBuilder,
    centres: np.ndarray,
    *,
    batch_size: int = 32,
    device: str = "cpu",
    drop_bands: Iterable[str] = (),
    pools: Iterable[str] = POOLS,
    log_every: int = 0,
    max_pairs: float | None = None,
    log_seconds: float = 0.0,
    workers: int = 0,
    chunk: int = 32,
    extra=None,
    report: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Pooled encoder features (N, D) per pool, with `valid`, `n_frames` and `n_tokens`.
    Positions with no covering view stay invalid with NaN features.

    Positions are visited in `reading_order`, so neighbours share pixel blocks; the
    outputs keep the input order. Windows are read and tokenized `chunk` positions at a
    time, by `workers` forked processes when > 0 (each takes one contiguous share of the
    order), while this process runs the model. `extra(r) -> (per_position, constants)`, if
    given, is computed for each chunk's offsets in the same place (aperture fluxes, say)
    and returned with the features. With `log_seconds`, a progress line (positions done,
    seconds spent building windows, summed over workers, and running the model, the read
    counters of `ssl_coadds.read_stats` summed over processes) is printed at most that
    often, and once at the end; `report` receives the totals.

    A batch holds at most `batch_size` positions and, with `max_pairs`, at most that many
    padded token pairs (n_positions * longest context**2, the size of a masked attention);
    a batch that still runs out of device memory is split in halves and the pair budget
    lowered to theirs, as in `ssl_predict.predict_exposure`. Positions are encoded
    independently, so batching never changes the features."""
    pools = tuple(pools)
    bad = set(pools) - set(POOLS)
    if bad:
        raise ValueError(f"unknown pools {sorted(bad)}")
    encoder.to(device).eval()
    C = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    N = len(C)
    D = int(encoder.dim)
    out = {f"feat_{p}": np.full((N, D), np.nan, np.float32) for p in pools}
    valid = np.zeros(N, bool)
    n_frames = np.zeros(N, np.int32)
    n_tokens = np.zeros(N, np.int32)
    s_lat = encoder.window_arcsec / encoder.latent_side
    lat_pos = latent_grid(encoder.latent_side, encoder.window_arcsec, device)
    L = int(encoder.latent_side) ** 2
    st = {"max_pairs": max_pairs or None, "n_oom": 0, "done": 0}
    tm = {"read": 0.0, "model": 0.0, "t0": time.perf_counter(), "last": 0.0, "seen": 0}

    def progress(final: bool = False) -> None:
        now = time.perf_counter()
        if not final and (not log_seconds or now - tm["last"] < log_seconds):
            return
        tm["last"] = now
        el = now - tm["t0"]
        print(
            f"embedding: {st['done']} of {N} positions embedded ({tm['seen']} visited)"
            f" in {el:.0f} s, building {tm['read']:.0f} s, model {tm['model']:.0f} s;"
            f" {format_read_stats(tm.get('stats') or read_stats())}",
            flush=True,
        )

    def pairs(items: list) -> float:
        return len(items) * float(max(n_tokens[i] for i, _ in items) + L) ** 2

    def run(items: list) -> None:
        idx = [i for i, _ in items]
        ctx = _ctx_to(pack_context([c for _, c in items]), device)
        lat = encoder(ctx)
        B = len(idx)
        if "centre" in pools:
            m = torch.ones(B, lat_pos.shape[0], dtype=torch.bool, device=device)
            f = _softmax_pool(lat.feat, lat_pos[None].expand(B, -1, -1), m, s_lat)
            out["feat_centre"][idx] = f.float().cpu().numpy()
        if "mean" in pools:
            out["feat_mean"][idx] = lat.feat.mean(1).float().cpu().numpy()
        if "tokens" in pools:
            f = _softmax_pool(lat.tokens, ctx.pos, ctx.mask, builder.token_arcsec)
            out["feat_tokens"][idx] = f.float().cpu().numpy()
        valid[idx] = True

    def flush(items: list) -> None:
        todo = [list(items)] if items else []
        items.clear()
        t0 = time.perf_counter()
        while todo:
            it = todo.pop()
            try:
                run(it)
                st["done"] += len(it)
                continue
            except torch.OutOfMemoryError:
                if len(it) == 1:
                    raise
            # Outside the handler, so the failed batch's tensors are released first.
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            h = len(it) // 2
            st["n_oom"] += 1
            st["max_pairs"] = min(
                st["max_pairs"] or math.inf, max(h, len(it) - h) * pairs(it) / len(it)
            )
            todo += [it[h:], it[:h]]
        tm["model"] += time.perf_counter() - t0
        if log_every:
            n_flush = st.setdefault("n_flush", 0) + 1
            st["n_flush"] = n_flush
            if n_flush % log_every == 0:
                print(
                    f"embedded {st['done']} positions, {tm['seen']} of {N} visited",
                    flush=True,
                )

    vid = {id(v): k for k, v in enumerate(builder.pool)}

    def build(idx: np.ndarray):
        """Contexts of a chunk (token sets carry their view's pool index, not the view,
        so they cross processes light) and the chunk's extra arrays."""
        t0 = time.perf_counter()
        items = []
        for i in idx:
            i = int(i)
            if not np.all(np.isfinite(C[i])):
                continue
            ctx = context_at(builder, C[i], drop_bands)
            if ctx:
                items.append(
                    (i, [(vid[id(t.view)], replace(t, view=None)) for t in ctx])
                )
            heartbeat()
        ex = extra(C[idx]) if extra is not None else None
        return idx, items, ex, time.perf_counter() - t0, os.getpid(), read_stats()

    order = reading_order(builder.pool, C)
    if workers > 0 and N > 0:
        shares = [sh for sh in np.array_split(order, workers) if len(sh)]
        stream = torch.utils.data.DataLoader(
            _ChunkStream(build, shares, chunk),
            batch_size=None,
            num_workers=len(shares),
            collate_fn=_as_is,
            multiprocessing_context="fork",
            worker_init_fn=_worker_init,
            prefetch_factor=2,
            in_order=False,
        )
    else:
        stream = (build(order[s : s + chunk]) for s in range(0, N, max(1, chunk)))
    stats: dict[int, dict[str, Any]] = {}
    ex_pos: dict[str, np.ndarray] = {}
    ex_const: dict[str, Any] = {}
    pending: list = []
    for idx, items, ex, dt, pid, rs in stream:
        tm["read"] += dt
        tm["seen"] += len(idx)
        stats[pid] = rs
        tm["stats"] = merge_read_stats(stats.values())
        if ex is not None:
            per_pos, const = ex
            for key, v in per_pos.items():
                v = np.asarray(v)
                if key not in ex_pos:
                    ex_pos[key] = np.zeros((N, *v.shape[1:]), v.dtype)
                    if v.dtype.kind == "f":
                        ex_pos[key][:] = np.nan
                ex_pos[key][idx] = v
            ex_const.update(const)
        for i_pos, tv in items:
            ctx = [replace(t, view=builder.pool[k]) for k, t in tv]
            n_frames[i_pos] = len(ctx)
            n_tokens[i_pos] = sum(t.n for t in ctx)
            item = (i_pos, ctx)
            if (
                pending
                and st["max_pairs"]
                and pairs(pending + [item]) > st["max_pairs"]
            ):
                flush(pending)
            pending.append(item)
            if len(pending) >= batch_size:
                flush(pending)
        heartbeat()
        progress()
    flush(pending)
    if log_seconds:
        progress(final=True)
    if report is not None:
        report.update(
            build_seconds=tm["read"],
            model_seconds=tm["model"],
            seconds=time.perf_counter() - tm["t0"],
            workers=int(workers),
            reads=tm.get("stats", merge_read_stats([read_stats()])),
        )
    if st["n_oom"]:
        print(
            f"embedding: {st['n_oom']} out-of-memory splits, pair budget "
            f"{st['max_pairs']:.3g}",
            flush=True,
        )
    return {
        **out,
        **ex_pos,
        **ex_const,
        "valid": valid,
        "n_frames": n_frames,
        "n_tokens": n_tokens,
    }


def embed_external(
    builder: WindowBuilder,
    centres: np.ndarray,
    bands: list[str],
    *,
    log_every: int = 0,
) -> dict[str, np.ndarray]:
    """Features of a frozen external backbone (the builder's tokenizer must be an
    `ExternalTokenizer`), pooled per band around the position and concatenated in `bands`
    order, with weights of the backbone's token footprint. `ext_cover` (N, n_bands) marks
    the bands that contributed."""
    C = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    N, nb = len(C), len(bands)
    # Pool over the backbone's own token footprint.
    patch = int(getattr(builder.tokenize, "patch", 0))
    d = None
    feats: np.ndarray | None = None
    cover = np.zeros((N, nb), bool)
    for i in range(N):
        if not np.all(np.isfinite(C[i])):
            continue
        for t in context_at(builder, C[i]):
            if t.feat is None:
                raise ValueError("the builder's tokenizer gives no external features")
            k = bands.index(band_key(t.view))
            if cover[i, k]:
                continue  # the first covering view of a band wins (pool order)
            if feats is None:
                d = t.feat.shape[1]
                feats = np.zeros((N, nb * d), np.float32)
            pos = torch.as_tensor(t.pos, dtype=torch.float64)
            f = _softmax_pool(
                torch.as_tensor(t.feat, dtype=torch.float64),
                pos,
                torch.ones(len(pos), dtype=torch.bool),
                patch * t.view.pix_scale_arcsec if patch else builder.token_arcsec,
            )
            feats[i, k * d : (k + 1) * d] = f.numpy()
            cover[i, k] = True
        if log_every and (i + 1) % log_every == 0:
            print(f"external {i + 1}/{N}", flush=True)
    if feats is None:
        feats = np.zeros((N, 0), np.float32)
    return {"feat_ext": feats, "ext_cover": cover, "valid": cover.any(axis=1)}


# ------------------------------------------------------------------------------------------
# Aperture fluxes


def _owner(views: list[ExposureView], r: np.ndarray) -> np.ndarray:
    """Index of the view covering each position farthest from its detector edges, -1 if
    none covers it."""
    best = np.full(len(r), -1, np.int64)
    margin = np.full(len(r), -np.inf)
    ok = np.all(np.isfinite(r), axis=1)
    for j, v in enumerate(views):
        bb = ok & np.all((r >= v.corners_sky.min(0)) & (r <= v.corners_sky.max(0)), 1)
        m = np.flatnonzero(bb)
        if not len(m):
            continue
        p = v.sky_to_pix(r[m])
        e = np.minimum.reduce(
            [p[:, 0] + 0.5, v.W - 0.5 - p[:, 0], p[:, 1] + 0.5, v.H - 0.5 - p[:, 1]]
        )
        better = (e >= 0) & (e > margin[m])
        best[m[better]] = j
        margin[m[better]] = e[better]
    return best


def aperture_weights(
    p: np.ndarray,
    Jinv: np.ndarray,
    radius_arcsec: float,
    y0: int,
    x0: int,
    h: int,
    w: int,
) -> np.ndarray:
    """Weights (h, w) of the pixels of box [y0, y0+h) x [x0, x0+w): the share of an
    `AP_SUB`^2 sub-pixel grid within `radius_arcsec` of pixel position p = (x, y), with
    sky offsets from the local inverse Jacobian `Jinv` (arcsec per pixel)."""
    s = (np.arange(AP_SUB) + 0.5) / AP_SUB - 0.5
    ys = (np.arange(y0, y0 + h)[:, None] + s[None, :]).ravel() - p[1]
    xs = (np.arange(x0, x0 + w)[:, None] + s[None, :]).ravel() - p[0]
    DX, DY = np.meshgrid(xs, ys)
    ox = Jinv[0, 0] * DX + Jinv[0, 1] * DY
    oy = Jinv[1, 0] * DX + Jinv[1, 1] * DY
    inside = (ox**2 + oy**2) <= radius_arcsec**2
    return inside.reshape(h, AP_SUB, w, AP_SUB).mean(axis=(1, 3))


def aperture_fluxes(
    views: list[ExposureView],
    r: np.ndarray,
    radii_arcsec: Iterable[float],
    bands: list[str] | None = None,
) -> dict[str, Any]:
    """Aperture flux, error and valid share (N, n_bands, n_radii) in the views' units."""
    radii = [float(x) for x in radii_arcsec]
    bands = bands or band_order(views)
    r = np.asarray(r, dtype=np.float64).reshape(-1, 2)
    N, nb, nr = len(r), len(bands), len(radii)
    flux = np.full((N, nb, nr), np.nan)
    err = np.full((N, nb, nr), np.nan)
    frac = np.zeros((N, nb, nr))
    rmax = max(radii)
    order = reading_order(views, r)
    for k, b in enumerate(bands):
        vs = [v for v in views if band_key(v) == b]
        own = _owner(vs, r)
        for j, v in enumerate(vs):
            for i in order[own[order] == j]:
                p = v.sky_to_pix(r[i][None])[0]
                J = v.jacobian_at(r[i])  # pixel per arcsec
                Jinv = np.linalg.inv(J)
                ext = rmax * float(np.linalg.norm(J, 2)) + 1.0
                ya, yb = int(math.floor(p[1] - ext)), int(math.ceil(p[1] + ext)) + 1
                xa, xb = int(math.floor(p[0] - ext)), int(math.ceil(p[0] + ext)) + 1
                h, w = yb - ya, xb - xa
                Y = np.zeros((h, w))
                OK = np.zeros((h, w), bool)
                V = np.ones((h, w))
                cy0, cy1, cx0, cx1 = max(ya, 0), min(yb, v.H), max(xa, 0), min(xb, v.W)
                if cy1 > cy0 and cx1 > cx0:
                    yv, ok, vv = v.read_box(cy0, cy1, cx0, cx1)
                    sl = (slice(cy0 - ya, cy1 - ya), slice(cx0 - xa, cx1 - xa))
                    Y[sl], OK[sl], V[sl] = yv, ok, vv
                for q, rad in enumerate(radii):
                    W = aperture_weights(p, Jinv, rad, ya, xa, h, w)
                    tot = W.sum()
                    wv = np.where(OK, W, 0.0)
                    f = wv.sum() / tot if tot > 0 else 0.0
                    frac[i, k, q] = f
                    if f > 0:
                        flux[i, k, q] = float((wv * np.where(OK, Y, 0.0)).sum()) / f
                        err[i, k, q] = (
                            math.sqrt(float((wv**2 * np.where(OK, V, 0.0)).sum())) / f
                        )
    return {
        "ap_flux": flux,
        "ap_err": err,
        "ap_frac": frac,
        "ap_radii": np.asarray(radii),
        "bands": np.asarray(bands),
    }


# ------------------------------------------------------------------------------------------
# Output


def write_embedding(
    path: str | Path,
    pos: Positions,
    split: SkySplit,
    arrays: dict[str, np.ndarray],
    provenance: dict[str, Any],
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok = np.all(np.isfinite(pos.r), axis=1)
    cells = np.full(len(pos), -1, np.int64)
    sidx = np.full(len(pos), -1, np.int64)
    if ok.any():
        cells[ok] = split.cells_of_offsets(pos.r[ok])
        sidx[ok] = split.split_index_of_cells(cells[ok])
    extra = {f"col_{k}": v for k, v in pos.columns.items()}
    if pos.ids is not None:
        extra["ids"] = pos.ids
    np.savez(
        p,
        r=pos.r,
        ra=pos.ra,
        dec=pos.dec,
        cell=cells,
        split=sidx,
        split_names=np.asarray(split.names),
        provenance=json.dumps(provenance, default=str),
        **extra,
        **arrays,
    )
    return p


def load_embedding(path: str | Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    d["provenance"] = json.loads(str(d["provenance"]))
    d["split_names"] = [str(s) for s in d["split_names"]]
    return d
