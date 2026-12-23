"""Training loops of the self-supervised track.

- `train_completion`: encoder + pixel decoder on the completion loss (Gaussian NLL, or CRPS,
  under the target's noise law plus the model variance), early stopping on a fixed set of
  tune windows.
  With `train_encoder=False` it trains the decoder alone on a frozen encoder, which is how a
  latent-objective encoder or an external model is scored ("through the standard decoder").
- `train_latent`: student encoder + predictor on the dense latent loss with an EMA teacher.

Throughput is reported as windows per second of the training step on the chosen device
(GPU-seconds on CUDA), with the sampler's CPU time reported apart; on CUDA the reports also
carry the peak memory and the largest padded context length met.

- `fit_batch_size`: the largest batch size whose measured training peak fits a share of the
  device memory (GPU slices differ in size; the choice is measured, not assumed).
"""

from __future__ import annotations

import copy
import gc
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
from ssl_contracts import WindowBatch
from ssl_models import CompletionModel, LatentObjective, feature_spread
from ssl_objectives import (
    completion_crps,
    completion_nll,
    dense_latent_l1,
    gaussian_crps,
    predictive_variance,
    sigreg,
)


LOSSES = ("nll", "crps")


@dataclass
class TrainConfig:
    steps: int = 20000
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup: int = 500
    grad_clip: float = 1.0
    eval_every: int = 500
    # Early stopping: stop after `patience` evaluations without a gain of `min_delta` per pixel
    # (nats for the NLL, data units for the CRPS) in the tune score of the training loss; the
    # best state is kept. patience 0 trains the whole schedule and still keeps the best state:
    # the pilot's tune scores fell only as its cosine learning rate decayed, which a long
    # schedule reaches long after a short patience has run out.
    patience: int = 6
    min_delta: float = 1e-4
    n_tune_batches: int = 16
    seed: int = 0
    device: str = "cpu"
    bf16: bool = False
    ema: float = 0.996
    context_weight: float = 0.5
    k_layers: int = 2
    log_every: int = 50
    # Training loss of completion models: "nll" (Gaussian NLL, or its beta-NLL form with
    # nll_beta > 0) or "crps" (Gaussian CRPS). Early stopping uses the tune NLL for "nll" and
    # the tune CRPS for "crps": each run selects on the proper score it trains.
    loss: str = "nll"
    nll_beta: float = 0.0
    # Latent objective only: weight of LeJEPA's SIGReg on the student's context tokens
    # (0: off, the plain EMA-teacher objective), its number of random projections and the
    # number of valid tokens it tests per step (a fresh random subset: the statistic scales
    # with the rows tested, so a fixed count keeps the weight independent of the batch's
    # token count, at LeJEPA's scale of a few thousand embeddings, and bounds its memory).
    sigreg: float = 0.0
    sigreg_slices: int = 1024
    sigreg_rows: int = 2048
    # Completion loss "nll" only: train on the Gaussian CRPS for the first crps_warmup steps,
    # then on the NLL. The NLL's gradient on a pixel's mean scales as 1 / V, so a model can
    # sit in a state that explains bright pixels by a wide variance and stops learning their
    # means (W1 value sweep, 13-14 Dec: 5 of 8 runs held an input-independent prediction for
    # 3000 steps); the CRPS's gradients are bounded and do not shrink with V (Gneiting and
    # Raftery 2007; see `completion_crps`). It is the mean warm-up of mean-variance networks
    # (Sluijterman et al. 2024) with a proper score in place of the squared error. Tune
    # evaluations stay on the NLL, and patience counts only after the warm-up.
    crps_warmup: int = 0

    def __post_init__(self) -> None:
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {self.loss!r}")
        if not (math.isfinite(self.sigreg) and self.sigreg >= 0.0):
            raise ValueError(f"sigreg must be finite and >= 0, got {self.sigreg}")
        if self.sigreg_slices < 1:
            raise ValueError(f"sigreg_slices must be >= 1, got {self.sigreg_slices}")
        if self.sigreg_rows < 2:
            raise ValueError(f"sigreg_rows must be >= 2, got {self.sigreg_rows}")
        if self.crps_warmup < 0:
            raise ValueError(f"crps_warmup must be >= 0, got {self.crps_warmup}")
        if self.crps_warmup and self.loss != "nll":
            raise ValueError(
                f"crps_warmup applies to the nll loss only, not {self.loss!r}"
            )
        if self.loss != "nll" and self.nll_beta != 0.0:
            raise ValueError(
                f"nll_beta applies to the nll loss only, not {self.loss!r}"
            )

    @property
    def select_on(self) -> str:
        """Tune score that early stopping and the kept state use."""
        return "crps" if self.loss == "crps" else "nll"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / max(cfg.warmup, 1)
    t = (step - cfg.warmup) / max(cfg.steps - cfg.warmup, 1)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))


def make_tune_batches(
    sample_batch: Callable[[int], WindowBatch], n: int, batch_size: int
) -> list[WindowBatch]:
    """A fixed set of tune windows, drawn once so every evaluation sees the same pixels."""
    return [sample_batch(batch_size) for _ in range(n)]


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _autocast(cfg: TrainConfig) -> Any:
    if cfg.bf16 and cfg.device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def _reset_peak(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)


def device_memory(device: str) -> dict[str, float]:
    """Peak allocated and reserved memory since the last reset, and the device total [GB];
    empty off CUDA."""
    if not device.startswith("cuda"):
        return {}
    return {
        "peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
        "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9,
        "total_gb": torch.cuda.mem_get_info(device)[1] / 1e9,
    }


def completion_loss(
    model: CompletionModel,
    batch: WindowBatch,
    cfg: TrainConfig,
    step: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Completion training loss of one batch already on the device (the NLL or its beta-NLL
    form with `cfg.nll_beta`, or the CRPS, by `cfg.loss`; the CRPS at a `step` before
    `cfg.crps_warmup`), and its pixel count."""
    with _autocast(cfg):
        pred, _ = model(batch.context, batch.queries, batch.value_scale)
    pred.mean, pred.var_model = pred.mean.float(), pred.var_model.float()
    if cfg.loss == "crps" or (step is not None and step < cfg.crps_warmup):
        return completion_crps(batch.targets, pred)
    return completion_nll(batch.targets, pred, beta=cfg.nll_beta)


def fit_batch_size(
    run_trial: Callable[[int], dict[str, Any]],
    candidates: list[int],
    budget_bytes: float,
) -> dict[str, Any]:
    """The largest of `candidates` whose measured peak fits `budget_bytes`.

    Candidates are tried in ascending order; `run_trial(b)` returns the measured
    `peak_bytes` (reserved), `base_bytes` (model and optimizer state, no batch) and
    `peak_allocated_bytes`, or `oom=True`. The search stops at the first trial that runs out of
    memory or exceeds the budget, and before a trial whose peak, extrapolated linearly in the
    batch size from the last one (`base + (peak - base) b / b_last`, an upper bound when the
    activations grow at most linearly), would exceed it. `chosen` is None when even the
    smallest candidate does not fit."""
    trials: list[dict[str, Any]] = []
    chosen = None
    for b in sorted(set(int(c) for c in candidates)):
        if b <= 0:
            raise ValueError(f"batch sizes must be positive, got {b}")
        if chosen is not None:
            last = trials[-1]
            pred = last["base_bytes"] + (last["peak_bytes"] - last["base_bytes"]) * (
                b / last["batch"]
            )
            if pred > budget_bytes:
                trials.append({"batch": b, "skipped": True, "predicted_bytes": pred})
                break
        t = {"batch": b, **run_trial(b)}
        trials.append(t)
        if t.get("oom") or t["peak_bytes"] > budget_bytes:
            break
        chosen = b
    return {"chosen": chosen, "budget_bytes": float(budget_bytes), "trials": trials}


class CudaMemory:
    """The CUDA memory counters `batch_trial` reads (a stand-in replaces them in tests)."""

    def __init__(self, device: str):
        self.device = device

    def sync(self) -> None:
        torch.cuda.synchronize(self.device)

    def allocated(self) -> float:
        return float(torch.cuda.memory_allocated(self.device))

    def reset_peak(self) -> None:
        torch.cuda.reset_peak_memory_stats(self.device)

    def peak_reserved(self) -> float:
        return float(torch.cuda.max_memory_reserved(self.device))

    def peak_allocated(self) -> float:
        return float(torch.cuda.max_memory_allocated(self.device))

    def release(self) -> None:
        torch.cuda.empty_cache()


def batch_trial(
    model: CompletionModel,
    sample_batch: Callable[[int], WindowBatch],
    cfg: TrainConfig,
    *,
    steps: int = 3,
    memory: CudaMemory | None = None,
) -> Callable[[int], dict[str, Any]]:
    """A `run_trial` for `fit_batch_size`: `steps` completion steps at batch size b on a copy
    of `model` (the model itself is left untouched). The first step allocates the optimizer
    state; parameters, gradients and that state are the base, and the peak is measured over
    the other steps."""
    if steps < 2:
        raise ValueError("the batch fit needs at least 2 steps")
    if memory is None:
        if not cfg.device.startswith("cuda"):
            raise ValueError("the batch fit measures CUDA memory")
        memory = CudaMemory(cfg.device)
    dev = cfg.device

    def run(b: int) -> dict[str, Any]:
        m = opt = batch = loss = None
        out: dict[str, Any] = {"context_tokens": 0}
        try:
            m = copy.deepcopy(model).to(dev).train()
            params = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
            t_step = 0.0
            for i in range(steps):
                if i == 1:
                    memory.sync()
                    out["base_bytes"] = memory.allocated()
                    memory.reset_peak()
                batch = sample_batch(b).to(dev)
                out["context_tokens"] = max(
                    out["context_tokens"], int(batch.context.mask.shape[1])
                )
                memory.sync()
                t0 = time.perf_counter()
                loss, _ = completion_loss(m, batch, cfg)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss = batch = None
                memory.sync()
                if i >= 1:
                    t_step += time.perf_counter() - t0
            out["peak_bytes"] = memory.peak_reserved()
            out["peak_allocated_bytes"] = memory.peak_allocated()
            out["windows_per_device_second"] = b * (steps - 1) / max(t_step, 1e-9)
        except torch.OutOfMemoryError:
            out = {"oom": True, "context_tokens": out["context_tokens"]}
        finally:
            m = opt = batch = loss = None
            gc.collect()
            memory.release()
        return out

    return run


@torch.no_grad()
def evaluate_completion(
    model: CompletionModel, batches: list[WindowBatch], cfg: TrainConfig
) -> dict[str, float]:
    """Pixel-weighted mean NLL and CRPS over fixed windows (lower is better for both).

    Also how the mean NLL splits: its median over pixels, and the share of pixels beyond 5
    sigma (|y - mean| / sqrt(V) > 5) with their share of the summed NLL, which tells a few
    badly predicted pixels from a uniformly poor fit. And both scores per bin of the observed
    signal to noise |y| / sqrt(var0) (`snr_bins`, edges `SNR_EDGES`): the pixel mean is
    dominated by faint sky, the bins show the sources. Bins on the observed value select on
    noise too, the same for every model, so they rank models but are not Protocol v2's
    classes (which bin on the reference prediction)."""
    model.eval()
    s_nll, s_crps, n_tot = 0.0, 0.0, 0
    per_pix, tail, crps_pix, snr_pix = [], [], [], []
    for b in batches:
        b = b.to(cfg.device)
        with _autocast(cfg):
            pred, _ = model(b.context, b.queries, b.value_scale)
        pred.mean, pred.var_model = pred.mean.float(), pred.var_model.float()
        nll, n = completion_nll(b.targets, pred)
        V = predictive_variance(b.targets, pred)
        m = b.targets.pix_mask
        crps = gaussian_crps(b.targets.y, pred.mean, V)[m]
        Vc = torch.clamp(V, min=1e-30)
        r = (b.targets.y.to(Vc.dtype) - pred.mean)[m]
        per_pix.append((0.5 * (torch.log(2.0 * math.pi * Vc[m]) + r * r / Vc[m])).cpu())
        tail.append((r.abs() > 5.0 * torch.sqrt(Vc[m])).cpu())
        crps_pix.append(crps.double().cpu())
        snr_pix.append(
            (b.targets.y.abs() / torch.sqrt(torch.clamp(b.targets.var0, min=1e-30)))[m]
            .double()
            .cpu()
        )
        s_nll += float(nll) * int(n)
        s_crps += float(crps.sum())
        n_tot += int(n)
    model.train()
    out = {
        "nll": s_nll / max(n_tot, 1),
        "crps": s_crps / max(n_tot, 1),
        "n_pix": n_tot,
    }
    if n_tot:
        v, t = torch.cat(per_pix).double(), torch.cat(tail)
        out.update(
            nll_median=float(v.median()),
            frac_beyond_5sigma=float(t.double().mean()),
            nll_share_beyond_5sigma=float(v[t].sum() / v.sum())
            if v.sum()
            else math.nan,
        )
        c, snr = torch.cat(crps_pix), torch.cat(snr_pix)
        bins = {}
        for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:]):
            k = (snr >= lo) & (snr < hi)
            n_k = int(k.sum())
            bins[snr_bin_label(lo, hi)] = {
                "n_pix": n_k,
                "nll": float(v[k].mean()) if n_k else math.nan,
                "crps": float(c[k].mean()) if n_k else math.nan,
            }
        out["snr_bins"] = bins
    return out


# Edges of the observed signal-to-noise bins of `evaluate_completion`.
SNR_EDGES: tuple[float, ...] = (0.0, 1.0, 5.0, 20.0, 100.0, math.inf)


def snr_bin_label(lo: float, hi: float) -> str:
    return f">={lo:g}" if math.isinf(hi) else f"{lo:g}-{hi:g}"


def snr_summary(ev: dict[str, Any]) -> str:
    """One log fragment: NLL per observed-SNR bin."""
    bins = ev.get("snr_bins") or {}
    return " ".join(f"{k}:{d['nll']:.3g}" for k, d in bins.items() if d["n_pix"])


def train_completion(
    model: CompletionModel,
    sample_batch: Callable[[int], WindowBatch],
    tune_batches: list[WindowBatch],
    cfg: TrainConfig,
    *,
    train_encoder: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    model.to(cfg.device).train()
    if not train_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sel = cfg.select_on
    best: dict[str, Any] = {
        "score": math.inf,
        "nll": math.inf,
        "step": -1,
        "state": None,
    }
    hist: list[dict[str, float]] = []
    bad = 0
    t_step = t_sample = 0.0
    n_win = 0
    max_tokens = 0
    _reset_peak(cfg.device)
    for step in range(cfg.steps):
        t0 = time.perf_counter()
        batch = sample_batch(cfg.batch_size)
        t1 = time.perf_counter()
        t_sample += t1 - t0
        batch = batch.to(cfg.device)
        max_tokens = max(max_tokens, int(batch.context.mask.shape[1]))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        _sync(cfg.device)
        t2 = time.perf_counter()
        if cfg.crps_warmup and step == cfg.crps_warmup:
            log(f"step {step}: crps warm-up done, training on the nll")
        loss, n = completion_loss(model, batch, cfg, step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        _sync(cfg.device)
        t_step += time.perf_counter() - t2
        n_win += batch.targets.y.shape[0]
        if step % cfg.log_every == 0:
            log(
                f"step {step} loss {float(loss.detach()):.4f} n_pix {int(n)} grad {float(gn):.3f} lr {lr_at(step, cfg):.2e}"
                f" sample {t_sample:.0f} s compute {t_step:.0f} s"
            )
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            ev = evaluate_completion(model, tune_batches, cfg)
            ev.update(step=step + 1, train_loss=float(loss.detach()))
            hist.append(ev)
            log(
                f"eval step {step + 1}: tune nll {ev['nll']:.5f} crps {ev['crps']:.5g}"
                f" (median nll {ev.get('nll_median', math.nan):.3f}; "
                f"{ev.get('frac_beyond_5sigma', math.nan):.2%} of pixels beyond 5 sigma "
                f"hold {ev.get('nll_share_beyond_5sigma', math.nan):.0%} of the nll;"
                f" nll by snr {snr_summary(ev)})"
            )
            if ev[sel] < best["score"] - cfg.min_delta:
                best = {
                    "score": ev[sel],
                    "nll": ev["nll"],
                    "step": step + 1,
                    "state": {
                        k: v.detach().clone() for k, v in model.state_dict().items()
                    },
                }
                bad = 0
            elif step + 1 > cfg.crps_warmup:
                bad += 1
                if cfg.patience > 0 and bad >= cfg.patience:
                    log(f"early stop at step {step + 1}; best step {best['step']}")
                    break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return {
        "history": hist,
        "best_step": best["step"],
        "best_tune_nll": best["nll"],
        "select_on": sel,
        "crps_warmup": cfg.crps_warmup,
        "best_tune_score": best["score"],
        "windows": n_win,
        "step_seconds": t_step,
        "sample_seconds": t_sample,
        "windows_per_device_second": n_win / max(t_step, 1e-9),
        "max_context_tokens": max_tokens,
        "memory": device_memory(cfg.device),
        "device": cfg.device,
        "config": cfg.as_dict(),
    }


def train_latent(
    obj: LatentObjective,
    sample_batch: Callable[[int], WindowBatch],
    cfg: TrainConfig,
    *,
    tune_batches: list[WindowBatch] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Dense latent pretraining for `cfg.steps` steps (no early stopping: the score is the
    decoder's tune NLL afterwards). With tune windows, each evaluation logs the tune latent
    loss and collapse diagnostics (`feature_spread`) of the student's context tokens and
    of the teacher's context and target features. `cfg.sigreg > 0` adds LeJEPA's SIGReg of
    the student's valid context tokens to the loss."""
    torch.manual_seed(cfg.seed)
    obj.to(cfg.device).train()
    params = [p for p in obj.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    hist: list[dict[str, Any]] = []
    t_step = t_sample = 0.0
    n_win = 0
    _reset_peak(cfg.device)
    for step in range(cfg.steps):
        t0 = time.perf_counter()
        batch = sample_batch(cfg.batch_size)
        t_sample += time.perf_counter() - t0
        batch = batch.to(cfg.device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        _sync(cfg.device)
        t1 = time.perf_counter()
        with _autocast(cfg):
            out = obj(batch.context, batch.queries, batch.targets)
        loss = dense_latent_l1(
            out["pred_tgt"].float(),
            out["target_tgt"].float(),
            out["mask_tgt"],
            out["pred_ctx"].float(),
            out["target_ctx"].float(),
            out["mask_ctx"],
            context_weight=cfg.context_weight,
        )
        reg = None
        if cfg.sigreg > 0.0:
            # New directions and a new subset of the valid context tokens every step.
            rows = _row_subset(
                out["student_ctx"][out["mask_ctx"]],
                cfg.sigreg_rows,
                cfg.seed * 1_000_003 + step,
            )
            reg = sigreg(
                rows.float(), cfg.sigreg_slices, seed=cfg.seed * 1_000_003 + step
            )
            loss = loss + cfg.sigreg * reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        m = obj.momentum(step, cfg.steps)
        obj.update_teacher(m)
        _sync(cfg.device)
        t_step += time.perf_counter() - t1
        n_win += batch.targets.y.shape[0]
        if step % cfg.log_every == 0:
            log(
                f"latent step {step} loss {float(loss.detach()):.4f} ema {m:.5f}"
                + ("" if reg is None else f" sigreg {float(reg.detach()):.3f}")
            )
        if tune_batches and ((step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps):
            ev = evaluate_latent(obj, tune_batches, cfg)
            ev.update(step=step + 1, train_loss=float(loss.detach()), momentum=m)
            hist.append(ev)
            log(
                f"latent eval step {step + 1}: tune l1 {ev['tune_latent_l1']:.4f}"
                f" eff. rank student {ev['student_ctx'].get('effective_rank', math.nan):.1f}"
                f" teacher {ev['teacher_tgt'].get('effective_rank', math.nan):.1f}"
                f" sigreg student {ev.get('student_sigreg', math.nan):.2f}"
            )
    return {
        "history": hist,
        "windows": n_win,
        "step_seconds": t_step,
        "sample_seconds": t_sample,
        "windows_per_device_second": n_win / max(t_step, 1e-9),
        "memory": device_memory(cfg.device),
        "device": cfg.device,
        "config": cfg.as_dict(),
    }


@torch.no_grad()
def evaluate_latent(
    obj: LatentObjective, tune_batches: list[WindowBatch], cfg: TrainConfig
) -> dict[str, Any]:
    """Tune latent L1 and collapse diagnostics of the student's context tokens and the
    teacher's context and target features (valid tokens of all tune windows)."""
    was = obj.training
    obj.eval()
    tl: list[float] = []
    rows: dict[str, list[torch.Tensor]] = {
        "student_ctx": [],
        "teacher_ctx": [],
        "teacher_tgt": [],
    }
    try:
        for b in tune_batches:
            b = b.to(cfg.device)
            with _autocast(cfg):
                o = obj(b.context, b.queries, b.targets)
            tl.append(
                float(
                    dense_latent_l1(
                        o["pred_tgt"].float(), o["target_tgt"].float(), o["mask_tgt"]
                    )
                )
            )
            if o["student_ctx"] is not None:
                rows["student_ctx"].append(
                    o["student_ctx"][o["mask_ctx"]].float().cpu()
                )
            rows["teacher_ctx"].append(o["target_ctx"][o["mask_ctx"]].float().cpu())
            rows["teacher_tgt"].append(o["target_tgt"][o["mask_tgt"]].float().cpu())
    finally:
        obj.train(was)
    out: dict[str, Any] = {"tune_latent_l1": sum(tl) / len(tl)}
    for k, v in rows.items():
        out[k] = feature_spread(torch.cat(v, 0)) if v else {}
    if rows["student_ctx"]:
        # Distance of the student's tokens from N(0, I) on fixed directions and a fixed row
        # subset of the training size (every model and step alike, so values compare): about
        # 1.06 at the target, of the order of the rows tested when collapsed.
        x = _row_subset(torch.cat(rows["student_ctx"], 0), cfg.sigreg_rows, 12345)
        if x.shape[0] >= 2:
            out["student_sigreg"] = float(sigreg(x, cfg.sigreg_slices, seed=12345))
    return out


def _row_subset(x: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """At most `n` rows of `x`, a seeded uniform random subset without replacement."""
    if x.shape[0] <= n:
        return x
    g = torch.Generator(device=x.device).manual_seed(int(seed))
    return x[torch.randperm(x.shape[0], generator=g, device=x.device)[:n]]
