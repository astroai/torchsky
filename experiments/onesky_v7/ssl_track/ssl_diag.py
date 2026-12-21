"""Diagnostics of a trained completion model's decoder on fixed windows (read only).

The W1 value sweeps (13-15 Dec) left most models in a state where about 1.5 % of the pixels
sit beyond 5 sigma, the tune NLL stays near 16-25 and runs that differ only in the value
transform's softening give near-identical numbers, while gradient norms reach 1e4. This
module measures, per bin of observed signal to noise |y| / sqrt(var0) (`SNR_EDGES`, as in
the tune evaluations), what such a model does:

- fit: the mean NLL, the share of pixels beyond 5 sigma, the predicted flux over the observed
  flux (sum of means over sum of values) and the R^2 of the values by the means;
- input dependence: the same numbers with every context value set to zero (blank sky; the
  other features unchanged), and the median change of the mean in noise units. A model whose
  sources survive a blank context does not read its input for them;
- widths: the median model sigma over the noise sigma, and the median |y - mean| / sqrt(V);
- output head: quantiles of the two head outputs (z0 of the mean, z1 of the width) and the
  share of pixels whose z0 lies where tanh is flat (|z0| > 2 ASINH_CLAMP);
- gradients of the NLL: each bin's share of the squared gradient on z0 and on z1 (which
  pixels drive the updates), and the gradient norm of each module (which layers take them);
- inputs: quantiles of the context's value and log inverse variance features.

Everything runs in float32 in eval mode and changes no parameter.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch

from ssl_contracts import WindowBatch
from ssl_models import ASINH_CLAMP, CompletionModel
from ssl_objectives import completion_nll, predictive_variance
from ssl_train import SNR_EDGES, snr_bin_label


def blank_context(b: WindowBatch) -> WindowBatch:
    """The batch with every context value feature at zero (blank sky)."""
    pix = b.context.pix.clone()
    pix[..., 0] = 0.0
    return dataclasses.replace(b, context=dataclasses.replace(b.context, pix=pix))


def _q(x: torch.Tensor, qs=(0.01, 0.5, 0.99)) -> dict[str, float]:
    if x.numel() == 0:
        return {f"q{int(100 * q)}": math.nan for q in qs} | {"max_abs": math.nan}
    x = x.double()
    if x.numel() > 2_000_000:
        x = x[
            torch.randperm(x.numel(), generator=torch.Generator().manual_seed(0))[
                :2_000_000
            ]
        ]
    out = {f"q{int(100 * q)}": float(torch.quantile(x, q)) for q in qs}
    out["max_abs"] = float(x.abs().max())
    return out


def _module_of(name: str) -> str:
    parts = name.split(".")[:-1]
    # keep block indices (encoder.blocks.3) but not the layers inside a block
    keep = []
    for p in parts:
        keep.append(p)
        if p.isdigit():
            break
    return ".".join(keep) or name


def decoder_diagnostics(
    model: CompletionModel,
    batches: list[WindowBatch],
    *,
    device: str = "cpu",
    edges: tuple[float, ...] = SNR_EDGES,
    top_modules: int = 8,
) -> dict[str, Any]:
    model = model.to(device).float().eval()
    head = model.decoder.head[-1]
    cols: dict[str, list[torch.Tensor]] = {
        k: []
        for k in (
            "y",
            "mu",
            "mu_blank",
            "var0",
            "V",
            "vm",
            "nll",
            "nll_blank",
            "z0",
            "z1",
            "g0",
            "g1",
        )
    }
    ctx_val, ctx_ivar = [], []
    per_batch = []
    mod_norms: dict[str, list[float]] = {}
    for b in batches:
        b = b.to(device)
        cap: dict[str, torch.Tensor] = {}

        def hook(_m, _i, o):
            o.retain_grad()
            cap["z"] = o

        h = head.register_forward_hook(hook)
        try:
            pred, _ = model(b.context, b.queries, b.value_scale)
        finally:
            h.remove()
        t = b.targets
        m = t.pix_mask
        loss, n = completion_nll(t, pred)
        model.zero_grad(set_to_none=True)
        loss.backward()
        sq: dict[str, float] = {}
        for name, p in model.named_parameters():
            if p.grad is not None:
                k = _module_of(name)
                sq[k] = sq.get(k, 0.0) + float(p.grad.double().pow(2).sum())
        for k, v in sq.items():
            mod_norms.setdefault(k, []).append(math.sqrt(v))
        z = cap["z"]
        gz = z.grad if z.grad is not None else torch.zeros_like(z)
        with torch.no_grad():
            V = predictive_variance(t, pred)
            Vc = torch.clamp(V, min=1e-30)
            r = t.y.to(Vc.dtype) - pred.mean
            nll = 0.5 * (torch.log(2.0 * math.pi * Vc) + r * r / Vc)
            bb = blank_context(b)
            pb, _ = model(bb.context, bb.queries, bb.value_scale)
            Vb = torch.clamp(predictive_variance(t, pb), min=1e-30)
            rb = t.y.to(Vb.dtype) - pb.mean
            nll_b = 0.5 * (torch.log(2.0 * math.pi * Vb) + rb * rb / Vb)
        per_batch.append(
            {
                "nll": float(loss.detach()),
                "n_pix": int(n),
                "max_pixel_nll": float(nll[m].max()) if int(n) else math.nan,
                "grad_norm": math.sqrt(sum(sq.values())),
            }
        )
        for k, v in (
            ("y", t.y),
            ("mu", pred.mean),
            ("mu_blank", pb.mean),
            ("var0", t.var0),
            ("V", V),
            ("vm", pred.var_model),
            ("nll", nll),
            ("nll_blank", nll_b),
            ("z0", z[..., 0]),
            ("z1", z[..., 1]),
            ("g0", gz[..., 0]),
            ("g1", gz[..., 1]),
        ):
            cols[k].append(v.detach()[m].double().cpu())
        cm = b.context.pix_mask
        ctx_val.append(b.context.pix[..., 0][cm].detach().float().cpu())
        ctx_ivar.append(b.context.pix[..., 1][cm].detach().float().cpu())
    model.zero_grad(set_to_none=True)
    c = {
        k: torch.cat(v) if v else torch.zeros(0, dtype=torch.float64)
        for k, v in cols.items()
    }
    s0 = torch.sqrt(torch.clamp(c["var0"], min=1e-30))
    snr = c["y"].abs() / s0
    g0s, g1s = c["g0"].pow(2), c["g1"].pow(2)
    g0t, g1t = float(g0s.sum()), float(g1s.sum())
    bins: dict[str, Any] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (snr >= lo) & (snr < hi)
        nk = int(k.sum())
        if nk == 0:
            bins[snr_bin_label(lo, hi)] = {"n_pix": 0}
            continue
        y, mu, mub = c["y"][k], c["mu"][k], c["mu_blank"][k]
        ss = float(((y - y.mean()) ** 2).sum())
        sy = float(y.sum())
        z = (y - mu).abs() / torch.sqrt(torch.clamp(c["V"][k], min=1e-30))
        bins[snr_bin_label(lo, hi)] = {
            "n_pix": nk,
            "nll": float(c["nll"][k].mean()),
            "nll_blank": float(c["nll_blank"][k].mean()),
            "frac_beyond_5sigma": float((z > 5).double().mean()),
            "flux_ratio": float(mu.sum()) / sy if sy else math.nan,
            "flux_ratio_blank": float(mub.sum()) / sy if sy else math.nan,
            "r2": 1.0 - float(((y - mu) ** 2).sum()) / ss if ss else math.nan,
            "r2_blank": 1.0 - float(((y - mub) ** 2).sum()) / ss if ss else math.nan,
            "median_dmean_blank_sigma": float(((mu - mub).abs() / s0[k]).median()),
            "median_model_sigma_over_noise": float(
                (torch.sqrt(torch.clamp(c["vm"][k], min=0)) / s0[k]).median()
            ),
            "median_abs_z": float(z.median()),
            "grad_share_z0": float(g0s[k].sum()) / g0t if g0t else math.nan,
            "grad_share_z1": float(g1s[k].sum()) / g1t if g1t else math.nan,
        }
    gn = [p["grad_norm"] for p in per_batch]
    mods = {k: sorted(v)[len(v) // 2] for k, v in mod_norms.items()}
    top = sorted(mods.items(), key=lambda kv: -kv[1])[:top_modules]
    n_tot = sum(p["n_pix"] for p in per_batch)
    return {
        "n_windows": sum(int(b.targets.y.shape[0]) for b in batches),
        "n_pix": n_tot,
        "nll": sum(p["nll"] * p["n_pix"] for p in per_batch) / max(n_tot, 1),
        "nll_blank": float(c["nll_blank"].mean()) if n_tot else math.nan,
        "per_batch": per_batch,
        "grad_norm_median": sorted(gn)[len(gn) // 2] if gn else math.nan,
        "grad_norm_max": max(gn) if gn else math.nan,
        "grad_norm_by_module_median": dict(top),
        "z0": _q(c["z0"]),
        "z1": _q(c["z1"]),
        "frac_z0_saturated": float((c["z0"].abs() > 2.0 * ASINH_CLAMP).double().mean())
        if n_tot
        else math.nan,
        "context_value": _q(torch.cat(ctx_val)) if ctx_val else {},
        "context_log_ivar": _q(torch.cat(ctx_ivar)) if ctx_ivar else {},
        "bins": bins,
    }


def diagnostics_markdown(rows: dict[str, dict[str, Any]]) -> str:
    """One summary table over models, then a per-bin table for each."""

    def f(x: Any, fmt: str = ".3g") -> str:
        return (
            "n/a"
            if x is None or (isinstance(x, float) and not math.isfinite(x))
            else format(x, fmt)
        )

    out = [
        "# Decoder diagnostics",
        "",
        "Fixed tune windows; float32, eval mode. Bins of observed |y| / sigma_noise. "
        "'blank' = every context value set to zero (other features kept): a model whose "
        "numbers do not change there does not read its input. Gradient shares are each "
        "bin's part of the squared NLL gradient on the head's mean output z0.",
        "",
        "| model | NLL | NLL blank | flux ratio >=20 (blank) | R2 >=20 (blank) | z0 grad share >=100 | grad norm median / max | |z0| max | z0 saturated |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for lab, d in rows.items():
        hi = [
            b
            for k, b in d["bins"].items()
            if k.startswith(("20", "100")) and b.get("n_pix")
        ]
        n_hi = sum(b["n_pix"] for b in hi)

        def wmean(key: str) -> float:
            if not n_hi:
                return math.nan
            return sum(b[key] * b["n_pix"] for b in hi) / n_hi

        top = [b for k, b in d["bins"].items() if k.startswith("100")]
        out.append(
            f"| {lab} | {f(d['nll'], '.3f')} | {f(d['nll_blank'], '.3f')} | "
            f"{f(wmean('flux_ratio'))} ({f(wmean('flux_ratio_blank'))}) | "
            f"{f(wmean('r2'))} ({f(wmean('r2_blank'))}) | "
            f"{f(top[0].get('grad_share_z0') if top else math.nan)} | "
            f"{f(d['grad_norm_median'])} / {f(d['grad_norm_max'])} | "
            f"{f(d['z0']['max_abs'])} | {f(d['frac_z0_saturated'])} |"
        )
    for lab, d in rows.items():
        out += [
            "",
            f"## {lab}",
            "",
            f"z0 q1/q50/q99 {f(d['z0']['q1'])} / {f(d['z0']['q50'])} / {f(d['z0']['q99'])}; "
            f"z1 q1/q50/q99 {f(d['z1']['q1'])} / {f(d['z1']['q50'])} / {f(d['z1']['q99'])}; "
            f"context value q1/q50/q99/max {f(d['context_value'].get('q1'))} / "
            f"{f(d['context_value'].get('q50'))} / {f(d['context_value'].get('q99'))} / "
            f"{f(d['context_value'].get('max_abs'))}; log ivar q1/q99 "
            f"{f(d['context_log_ivar'].get('q1'))} / {f(d['context_log_ivar'].get('q99'))}.",
            "",
            "Largest gradient norms (median over batches): "
            + ", ".join(
                f"{k} {f(v)}" for k, v in d["grad_norm_by_module_median"].items()
            )
            + ".",
            "",
            "| SNR bin | pixels | NLL | NLL blank | >5 sigma | flux ratio | blank | R2 | blank | "
            "median dmean blank [sigma] | model/noise sigma | median abs z | z0 grad share | z1 grad share |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for k, b in d["bins"].items():
            if not b.get("n_pix"):
                out.append(f"| {k} | 0 |" + " |" * 12)
                continue
            out.append(
                f"| {k} | {b['n_pix']} | {f(b['nll'], '.3f')} | {f(b['nll_blank'], '.3f')} | "
                f"{f(b['frac_beyond_5sigma'], '.2%')} | {f(b['flux_ratio'])} | "
                f"{f(b['flux_ratio_blank'])} | {f(b['r2'])} | {f(b['r2_blank'])} | "
                f"{f(b['median_dmean_blank_sigma'])} | "
                f"{f(b['median_model_sigma_over_noise'])} | {f(b['median_abs_z'])} | "
                f"{f(b['grad_share_z0'])} | {f(b['grad_share_z1'])} |"
            )
    return "\n".join(out)
