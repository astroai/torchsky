"""Command line of the self-supervised track (phase S1).

Subcommands:
  coadd      resampled inverse-variance coadd of the scored exposures (control)
  train      train an encoder + pixel decoder (completion), or pretrain a latent objective and
             score it through the pixel decoder on a frozen encoder
  predict    write one prediction file per scored exposure from a checkpoint
  synthetic  end-to-end smoke run on the synthetic field (coadd, train, predict, bridge)

Data rules (Protocol v2): context comes from `train` only and never from the target's unit;
the scored exposures are those of `--score-split` (default `tune`, the set the bridge has
used so far) that have a saved v3 prediction; `untouched` needs `--allow-untouched`. Early
stopping uses an inner slice of `train` units, so a score is never selected on itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _p in (
    _HERE,
    _HERE.parent / "stage_s2_union",
    _HERE.parent / "stage_s1_bridge",
    _HERE.parent / "protocol_v2",
    _HERE.parent / "test2_solver",
    _HERE.parent / "test1_f6",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ssl_contracts import Task  # noqa: E402
from ssl_controls import coadd_control  # noqa: E402
from ssl_geometry import ExposureMeta, ExposureView, dataset_value_scale  # noqa: E402
from ssl_models import (  # noqa: E402
    CompletionModel,
    ExternalTokenizer,
    LatentObjective,
    PixelDecoder,
    TokenPredictor,
    build_encoder,
    load_external_backbone,
)
from ssl_predict import (  # noqa: E402
    fit_level_offset,
    frame_map_to_v3,
    predict_exposure,
    write_prediction_npz,
)
from ssl_sampler import WindowBuilder, WindowSampler, epoch_reference  # noqa: E402
from ssl_train import TrainConfig, make_tune_batches, train_completion, train_latent  # noqa: E402

# ------------------------------------------------------------------------------------------
# Data


def inner_units(units: list[str], frac: float, seed: int) -> set[str]:
    """Deterministic slice of exchangeable units (by hash) used for early stopping."""
    ranked = sorted(
        units, key=lambda u: hashlib.sha256(f"{seed}:{u}".encode()).hexdigest()
    )
    k = max(1, int(round(frac * len(ranked))))
    return set(ranked[:k])


def _bbox(spec: Any) -> np.ndarray:
    H, W = np.asarray(spec.y).shape
    c = np.asarray(
        spec.wcs.pixel_to_sky(
            np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float64)
        )
    )
    return np.r_[c.min(axis=0), c.max(axis=0)]


def choose_reference(specs: list[Any], names: list[str], splits: list[str]) -> int:
    """The train exposure overlapping the most other train exposures (ties: first by name).

    Depends on the train split only, so every subcommand registers against the same one.
    """
    idx = [i for i, s in enumerate(splits) if s == "train"]
    bb = {i: _bbox(specs[i]) for i in idx}

    def n_overlap(i: int) -> int:
        a = bb[i]
        return sum(
            1
            for j in idx
            if j != i
            and a[0] <= bb[j][2]
            and bb[j][0] <= a[2]
            and a[1] <= bb[j][3]
            and bb[j][1] <= a[3]
        )

    return min(idx, key=lambda i: (-n_overlap(i), names[i]))


def load_real_views(
    splits_path: str,
    *,
    want_splits: set[str],
    psflib_dir: str | None,
    bands: set[str] | None,
    register: str = "xcorr",
    register_ref: str = "",
    device: str = "cpu",
    report_dir: str | None = None,
    store_dtype: str = "float32",
    log=print,
) -> list[ExposureView]:
    """Load exposures of the wanted splits; optionally register their WCS by cross-correlation.

    Registration (`register="xcorr"`) uses the stage-one routine `register_exposures_xcorr`:
    every exposure gets a tangent-plane shift against one train reference, found from its own
    pixels. For a held-out exposure that is two numbers from its data, the same rule the bridge
    has used to place held-out exposures; it applies to every method alike.
    """
    from space_loaders import load_space_exposure
    from spherex_joint_operator import SPACE_FILTER_EDGES_UM

    sp = json.load(open(splits_path))
    split_of = {r: s for s, roots in sp["splits"].items() for r in roots}
    if register != "none":
        want_splits = set(want_splits) | {"train"}  # the reference is a train exposure
    specs, metas = [], []
    for e in sp["exposures"]:
        root = str(e["rootname"])
        split = split_of.get(root, "")
        if split not in want_splits or (bands and e["filter"] not in bands):
            continue
        unit = str(sp["exposure_unit"][root])
        t0 = time.perf_counter()
        specs.append(
            load_space_exposure(
                e["path"], psflib_dir=psflib_dir, unit_key=unit, store_dtype=store_dtype
            )
        )
        metas.append(
            ExposureMeta(
                name=root,
                instrument=str(e["instrument"]).upper(),
                band=str(e["filter"]).upper(),
                band_edges_um=tuple(SPACE_FILTER_EDGES_UM[str(e["filter"]).upper()]),
                unit=unit,
                split=split,
            )
        )
        log(
            f"loaded {root} {metas[-1].instrument}/{metas[-1].band} {split} in {time.perf_counter() - t0:.1f}s"
        )
    if register == "xcorr" and len(specs) > 1:
        from real_loader import register_exposures_xcorr

        names = [m.name for m in metas]
        ref = (
            names.index(register_ref)
            if register_ref
            else choose_reference(specs, names, [m.split for m in metas])
        )
        reps = register_exposures_xcorr(
            specs, ref_idx=ref, search_radius_arcsec=3.5, device=device
        )
        for m, r in zip(metas, reps):
            r["rootname"], r["split"] = m.name, m.split
        n_ok = sum(1 for r in reps if r.get("ok"))
        log(f"registered {n_ok}/{len(reps)} exposures against {names[ref]}")
        if report_dir:
            Path(report_dir).mkdir(parents=True, exist_ok=True)
            (Path(report_dir) / "registration.json").write_text(
                json.dumps(
                    {"reference": names[ref], "exposures": reps},
                    indent=1,
                    default=float,
                )
            )
    elif register not in ("none", "xcorr"):
        raise ValueError(f"unknown registration {register!r}")
    return [ExposureView(s, m) for s, m in zip(specs, metas)]


def _load(a: argparse.Namespace, want: set[str]) -> list[ExposureView]:
    return load_real_views(
        a.splits,
        want_splits=want,
        psflib_dir=a.psflib_dir,
        bands=_bands(a),
        register=a.register,
        register_ref=a.register_ref,
        device=a.device,
        report_dir=a.out,
    )


def load_v3(xpred_dir: str | None) -> dict[str, Any]:
    if not xpred_dir:
        return {}
    from v3_v7_bridge import load_v3_xpred_dir

    return load_v3_xpred_dir(xpred_dir)


def scored_targets(
    views: list[ExposureView], v3: dict[str, Any], split: str
) -> list[ExposureView]:
    out = [v for v in views if v.meta.split == split and (not v3 or v.name in v3)]
    if not out:
        raise SystemExit(f"no {split} exposure with a v3 prediction to score")
    return out


def write_one(
    out_dir: Path,
    view: ExposureView,
    pred,
    v3: dict[str, Any],
    level_rule: str,
    prov: dict[str, Any],
    log=print,
) -> dict[str, Any]:
    window = frame = None
    if view.name in v3:
        r = v3[view.name]
        frame = frame_map_to_v3(view, r)
        window = (r.y0, r.x0, r.shape[0], r.shape[1])
    off = fit_level_offset(view, pred) if level_rule == "fit" else 0.0
    p = write_prediction_npz(
        out_dir / f"{view.name}.npz",
        pred,
        window=window,
        frame=frame,
        level_offset=off,
        provenance=prov,
    )
    info = {"file": str(p), "level_offset": off, "n_valid": int(pred.valid.sum())}
    if frame is not None:
        info.update(
            frame_a=frame.a,
            frame_b=frame.b,
            frame_rms_rel=frame.rms_rel,
            err2_over_var0=frame.err2_over_var0,
        )
        r = v3[view.name]
        ys, xs = slice(r.y0, r.y0 + r.shape[0]), slice(r.x0, r.x0 + r.shape[1])
        info["v3_valid_covered"] = float(
            (pred.valid[ys, xs] & r.valid).sum() / max(r.valid.sum(), 1)
        )
    log(f"wrote {p.name}: {json.dumps(info)}")
    return info


# ------------------------------------------------------------------------------------------
# Model construction and checkpoints


def model_kwargs(a: argparse.Namespace, d_ext: int) -> dict[str, Any]:
    return dict(
        encoder=a.encoder,
        dim=a.dim,
        depth=a.depth,
        heads=a.heads,
        latent_side=a.latent_side,
        dec_depth=a.dec_depth,
        window=a.window,
        token=a.token,
        d_ext=d_ext,
    )


def build_model(kw: dict[str, Any]) -> CompletionModel:
    enc = build_encoder(
        kw["encoder"],
        dim=kw["dim"],
        depth=kw["depth"],
        heads=kw["heads"],
        latent_side=kw["latent_side"],
        window_arcsec=kw["window"],
        token_arcsec=kw["token"],
        d_ext=kw["d_ext"],
    )
    dec = PixelDecoder(
        kw["dim"], depth=kw["dec_depth"], heads=kw["heads"], window_arcsec=kw["window"]
    )
    return CompletionModel(enc, dec)


class WindowStream(torch.utils.data.IterableDataset):
    """Endless batches from a sampler built in each worker with its own seed."""

    def __init__(self, make_sampler, batch_size: int, seed: int):
        self.make_sampler, self.bs, self.seed = make_sampler, batch_size, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        s = self.make_sampler(self.seed + (wi.id if wi else 0) * 1_000_003)
        while True:
            yield s.sample_batch(self.bs)


def batch_source(make_sampler, batch_size: int, seed: int, workers: int):
    if workers <= 0:
        s = make_sampler(seed)
        return s.sample_batch
    dl = torch.utils.data.DataLoader(
        WindowStream(make_sampler, batch_size, seed),
        batch_size=None,
        num_workers=workers,
        persistent_workers=True,
        prefetch_factor=4,
    )
    it = iter(dl)
    return lambda _bs: next(it)


# ------------------------------------------------------------------------------------------
# Subcommands


def make_builder(
    context: list[ExposureView],
    a: argparse.Namespace,
    value_scale: float,
    epoch0: float,
    tokenizer=None,
    values=None,
) -> WindowBuilder:
    return WindowBuilder(
        context,
        window_arcsec=a.window,
        token_arcsec=a.token,
        value_scale=value_scale,
        epoch0=epoch0,
        context_tokenizer=tokenizer,
        values=values,
    )


def cmd_coadd(
    a: argparse.Namespace,
    views: list[ExposureView] | None = None,
    v3: dict | None = None,
) -> dict[str, Any]:
    v3 = load_v3(a.v3_xpred) if v3 is None else v3
    views = views if views is not None else _load(a, {"train", a.score_split})
    train = [v for v in views if v.meta.split == "train"]
    out = Path(a.out)
    rep = {}
    for t in scored_targets(views, v3, a.score_split):
        t0 = time.perf_counter()
        pred = coadd_control(t, train)
        rep[t.name] = write_one(
            out,
            t,
            pred,
            v3,
            a.level_rule,
            {"method": "coadd", "level_rule": a.level_rule},
            log=print,
        )
        rep[t.name]["seconds"] = time.perf_counter() - t0
    (out / "coadd_report.json").write_text(json.dumps(rep, indent=1))
    return rep


def _bands(a: argparse.Namespace) -> set[str] | None:
    return (
        {b.strip().upper() for b in a.bands.split(",")}
        if getattr(a, "bands", "")
        else None
    )


def cmd_train(a: argparse.Namespace, views: list[ExposureView] | None = None) -> Path:
    torch.manual_seed(a.seed)
    views = views if views is not None else _load(a, {"train"})
    train = [v for v in views if v.meta.split == "train"]
    inner = inner_units(sorted({v.meta.unit for v in train}), a.inner_frac, a.seed)
    fit_targets = [v for v in train if v.meta.unit not in inner]
    stop_targets = [v for v in train if v.meta.unit in inner]
    value_scale = dataset_value_scale(train)
    epoch0 = epoch_reference(train)
    tok = None
    d_ext = 0
    if a.external != "none":
        bb, patch, d_ext = load_external_backbone(a.external, device=a.device)
        tok = ExternalTokenizer(bb, patch=patch, d=d_ext, device=a.device)
    task = Task(ladder=a.ladder, objective=a.objective, loss_margin_arcsec=a.margin)
    builder = make_builder(train, a, value_scale, epoch0, tok)
    target_builder = builder

    def make_sampler(seed: int) -> WindowSampler:
        return WindowSampler(fit_targets, builder, task, seed=seed)

    stop_sampler = WindowSampler(
        stop_targets,
        target_builder,
        Task(ladder=a.ladder, loss_margin_arcsec=a.margin),
        seed=a.seed + 7,
    )
    tune_b = make_tune_batches(
        stop_sampler.sample_batch, a.n_stop_batches, a.batch_size
    )
    cfg = TrainConfig(
        steps=a.steps,
        batch_size=a.batch_size,
        lr=a.lr,
        warmup=a.warmup,
        eval_every=a.eval_every,
        patience=a.patience,
        seed=a.seed,
        device=a.device,
        bf16=a.bf16,
        log_every=a.log_every,
    )
    kw = model_kwargs(a, d_ext)
    model = build_model(kw)
    src = batch_source(
        make_sampler, a.batch_size, a.seed, 0 if tok is not None else a.workers
    )
    report: dict[str, Any] = {
        "n_fit_targets": len(fit_targets),
        "n_stop_targets": len(stop_targets),
        "inner_units": sorted(inner),
    }
    if a.objective == "latent":
        obj = LatentObjective(
            model.encoder,
            TokenPredictor(
                a.dim, depth=a.dec_depth, heads=a.heads, window_arcsec=a.window
            ),
            ema=a.ema,
        )
        report["latent"] = train_latent(obj, src, cfg, tune_batches=tune_b)
        model.encoder = obj.student
        dcfg = TrainConfig(**{**cfg.as_dict(), "steps": a.decoder_steps})
        report["decoder"] = train_completion(
            model, src, tune_b, dcfg, train_encoder=False
        )
    else:
        report["completion"] = train_completion(
            model, src, tune_b, cfg, train_encoder=not a.freeze_encoder
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "model.pt"
    torch.save(
        {
            "model_kwargs": kw,
            "state_dict": model.state_dict(),
            "value_scale": value_scale,
            "epoch0": epoch0,
            "margin": a.margin,
            "ladder": a.ladder,
            "objective": a.objective,
            "external": a.external,
            "args": vars(a),
        },
        ck,
    )
    rep = {
        k: (
            v
            if not isinstance(v, dict)
            else {kk: vv for kk, vv in v.items() if kk != "state"}
        )
        for k, v in report.items()
    }
    (out / "train_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"saved {ck}")
    return ck


def cmd_predict(
    a: argparse.Namespace,
    views: list[ExposureView] | None = None,
    v3: dict | None = None,
) -> dict[str, Any]:
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    kw = ck["model_kwargs"]
    model = build_model(kw)
    model.load_state_dict(ck["state_dict"])
    v3 = load_v3(a.v3_xpred) if v3 is None else v3
    views = views if views is not None else _load(a, {"train", a.score_split})
    train = [v for v in views if v.meta.split == "train"]
    tok = None
    if ck["external"] != "none":
        bb, patch, d = load_external_backbone(ck["external"], device=a.device)
        tok = ExternalTokenizer(bb, patch=patch, d=d, device=a.device)
    ns = argparse.Namespace(window=kw["window"], token=kw["token"])
    builder = make_builder(train, ns, ck["value_scale"], ck["epoch0"], tok)
    stride = kw["window"] - 2.0 * ck["margin"]
    out = Path(a.out)
    rep = {}
    label = a.label or Path(a.ckpt).parent.name
    for t in scored_targets(views, v3, a.score_split):
        t0 = time.perf_counter()
        _sync(a.device)
        pred = predict_exposure(
            model,
            t,
            builder,
            stride_arcsec=stride,
            ladder=ck["ladder"],
            batch_size=a.batch_size,
            device=a.device,
        )
        _sync(a.device)
        dt = time.perf_counter() - t0
        prov = {
            "method": label,
            "ckpt": str(a.ckpt),
            "level_rule": a.level_rule,
            "stride_arcsec": stride,
        }
        rep[t.name] = write_one(out, t, pred, v3, a.level_rule, prov)
        rep[t.name].update(
            seconds=dt,
            n_tiles=pred.n_tiles,
            n_tiles_without_context=pred.n_tiles_without_context,
            device=a.device,
        )
    (out / "predict_report.json").write_text(json.dumps(rep, indent=1))
    return rep


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def cmd_synthetic(a: argparse.Namespace) -> dict[str, Any]:
    """Smoke run on the synthetic field; an oracle (the noise-free truth) stands in for v3."""
    from ssl_synth import law_variance_np, make_field_views
    from v3_v7_bridge import (
        _load_v7_pred_dir,
        format_bridge_markdown,
        load_v3_xpred_dir,
        score_v3_vs_v7_protocol_v2,
    )

    _, views = make_field_views(
        seed=a.seed, n_units_per_band=4, splits=("train", "train", "train", "tune")
    )
    out = Path(a.out)
    tune = [v for v in views if v.meta.split == "tune"]
    xd = out / "oracle" / "xpred"
    xd.mkdir(parents=True, exist_ok=True)
    for t in tune:
        err = np.sqrt(t.var0)
        np.savez(
            xd / f"{t.name}.npz",
            data=t.y,
            err=err,
            valid=t.mask,
            model=t.spec.truth,
            sigma=np.sqrt(law_variance_np(t.spec, t.spec.truth)),
            band=np.array(t.meta.band),
            instrument=np.array(t.meta.instrument),
            group=np.array(t.meta.unit),
            y0=np.int64(0),
            x0=np.int64(0),
        )
    v3 = load_v3_xpred_dir(xd)
    a.out = str(out / "coadd")
    cmd_coadd(a, views=views, v3=v3)
    a.out = str(out / "ssl")
    ck = cmd_train(a, views=views)
    a.ckpt, a.out = str(ck), str(out / "ssl_pred")
    cmd_predict(a, views=views, v3=v3)
    rep = score_v3_vs_v7_protocol_v2(
        {"oracle": v3},
        {
            "coadd": _load_v7_pred_dir(out / "coadd"),
            "ssl": _load_v7_pred_dir(out / "ssl_pred"),
        },
        reference_method="coadd",
        snr_reference_method="oracle",
        n_boot=200,
    )
    (out / "bridge_synthetic.json").write_text(json.dumps(rep, indent=1, default=str))
    md = format_bridge_markdown(
        rep, title="Synthetic smoke run (oracle = noise-free truth)"
    )
    (out / "bridge_synthetic.md").write_text(md)
    print(md)
    return rep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--splits",
            default=str(_HERE.parent / "protocol_v2" / "splits_v2_SMACS.json"),
        )
        p.add_argument("--psflib-dir", default=None)
        p.add_argument(
            "--bands", default="", help="comma-separated filters to load (default all)"
        )
        p.add_argument(
            "--v3-xpred",
            default="",
            help="saved v3 xpred dir: scored exposures and windows",
        )
        p.add_argument("--score-split", default="tune", choices=["tune", "untouched"])
        p.add_argument("--allow-untouched", action="store_true")
        p.add_argument(
            "--level-rule",
            default="none",
            choices=["none", "fit"],
            help="open question 2: target sky level",
        )
        p.add_argument(
            "--register",
            default="xcorr",
            choices=["none", "xcorr"],
            help="per-exposure WCS shift by cross-correlation",
        )
        p.add_argument(
            "--register-ref",
            default="",
            help="rootname of the registration reference (default: chosen from train)",
        )
        p.add_argument("--out", required=True)
        p.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--batch-size", type=int, default=8)

    def model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--objective", default="completion", choices=["completion", "latent"]
        )
        p.add_argument("--encoder", default="plain", choices=["plain", "alternating"])
        p.add_argument(
            "--external",
            default="none",
            help="none | stub | a Hugging Face model id (frozen)",
        )
        p.add_argument("--freeze-encoder", action="store_true")
        p.add_argument("--ladder", default="T1", choices=["T1", "T2", "T3"])
        p.add_argument("--window", type=float, default=2.4, help="window side [arcsec]")
        p.add_argument(
            "--token", type=float, default=0.126, help="token footprint [arcsec]"
        )
        p.add_argument(
            "--margin", type=float, default=0.4, help="unscored window margin [arcsec]"
        )
        p.add_argument("--dim", type=int, default=256)
        p.add_argument("--depth", type=int, default=6)
        p.add_argument("--heads", type=int, default=8)
        p.add_argument("--latent-side", type=int, default=8)
        p.add_argument("--dec-depth", type=int, default=2)
        p.add_argument("--steps", type=int, default=20000)
        p.add_argument("--decoder-steps", type=int, default=5000)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--warmup", type=int, default=500)
        p.add_argument("--eval-every", type=int, default=500)
        p.add_argument("--patience", type=int, default=6)
        p.add_argument(
            "--inner-frac",
            type=float,
            default=0.15,
            help="train units held for early stopping",
        )
        p.add_argument("--n-stop-batches", type=int, default=16)
        p.add_argument("--ema", type=float, default=0.996)
        p.add_argument("--bf16", action="store_true")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--log-every", type=int, default=50)

    p = sub.add_parser("coadd")
    common(p)
    p = sub.add_parser("train")
    common(p)
    model_args(p)
    p = sub.add_parser("predict")
    common(p)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--label", default="")
    p = sub.add_parser("synthetic")
    common(p)
    model_args(p)
    p.add_argument("--label", default="ssl")
    a = ap.parse_args(argv)
    if getattr(a, "score_split", "tune") == "untouched" and not a.allow_untouched:
        raise SystemExit(
            "the untouched split is sealed; pass --allow-untouched only for the final score"
        )
    {
        "coadd": cmd_coadd,
        "train": cmd_train,
        "predict": cmd_predict,
        "synthetic": cmd_synthetic,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
