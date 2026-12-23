"""A one-page Markdown digest of a wide-survey run directory: the numbers to read first, with
their intervals, taken from the JSON reports the launcher writes. Nothing is recomputed, and a
missing report is listed as missing.

Read with care: a run trains one seed, and Protocol v2 claims no difference between methods
below the seed range, so the intervals here are over sky cells (or boxes, or injections)
only.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _load(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text()) if p.exists() else None


def _g(x: Any, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    x = float(x)
    if not np.isfinite(x):
        return "n/a"
    return f"{x:.{nd}g}"


def _ci(lo: Any, hi: Any) -> str:
    return f"[{_g(lo)}, {_g(hi)}]"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(r) + " |" for r in rows),
        "",
    ]


def train_section(out: Path) -> list[str]:
    """Every trained model of the run: `<dir>/train_report.json`."""
    reps = sorted(out.glob("*/train_report.json"))
    if not reps:
        return ["## Training", "", "missing: no */train_report.json", ""]
    rows, lines = [], ["## Training", ""]
    for path in reps:
        rep = json.loads(path.read_text())
        for key in ("completion", "latent", "decoder"):
            r = rep.get(key)
            if not r:
                continue
            busy = float(r.get("step_seconds", 0.0))
            wait = float(r.get("sample_seconds", 0.0))
            rows.append(
                [
                    path.parent.name,
                    key,
                    str(r.get("windows", "n/a")),
                    _g(r.get("windows_per_device_second")),
                    _g(wait / (busy + wait)) if busy + wait > 0 else "n/a",
                    str(r.get("best_step", "n/a")),
                    _g(r.get("best_tune_nll"), 5),
                    f"{r.get('select_on', 'nll')} {_g(r.get('best_tune_score', r.get('best_tune_nll')), 5)}",
                ]
            )
        fields = rep.get("fields") or {}
        if len(fields) > 1:
            lines.append(
                f"{path.parent.name}: fields "
                + ", ".join(
                    f"{f} ({_g(r.get('usable_deg2', {}).get('train'))} deg² usable train)"
                    for f, r in fields.items()
                )
                + "."
            )
        bc = rep.get("block_cache_main")
        if bc:
            lines.append(
                f"{path.parent.name}: block cache of the main process, hit rate "
                f"{_g(bc.get('hit_rate'))}, {_g(bc.get('mb'))} MB."
            )
    if len(lines) > 2:
        lines.append("")
    return lines + _table(
        [
            "model",
            "stage",
            "windows",
            "windows / device s",
            "share of time sampling",
            "best step",
            "best tune NLL",
            "selected on",
        ],
        rows,
    )


def score_section(
    out: Path, sub: str = "score", title: str = "Scores (tune cells, identical pixels)"
) -> list[str]:
    rep = _load(out / sub / "score_report.json")
    if rep is None:
        return [f"## {title}", "", f"missing: {sub}/score_report.json", ""]
    ref = rep["reference_method"]
    lines = [
        f"## {title}",
        "",
        f"Reference {ref}; {rep.get('n_units')} sky cells, {rep.get('n_files')} boxes; "
        "SNR classes on the reference prediction; rare events quarantined.",
        "",
    ]
    rows = []
    common = rep.get("common_variance", {}).get("classes_rare_quarantined", {})
    for cls, c in rep["classes_rare_quarantined"].items():
        for m, r in c.get("methods", {}).items():
            lpd, chi = r["mean_lpd_nats_per_datum"], r["reduced_chi2_per_dof"]
            d = r.get("delta_lpd_minus_ref")
            dc = common.get(cls, {}).get("methods", {}).get(m, {})
            dc = dc.get("delta_lpd_minus_ref")
            rows.append(
                [
                    cls,
                    str(c.get("n_data")),
                    m,
                    f"{_g(lpd['value'], 4)} {_ci(lpd['lo'], lpd['hi'])}",
                    f"{_g(d['value'])} {_ci(d['lo'], d['hi'])}" if d else "",
                    f"{_g(dc['value'])} {_ci(dc['lo'], dc['hi'])}" if dc else "",
                    f"{_g(chi['value'])} {_ci(chi['lo'], chi['hi'])}",
                    _g(r.get("pull_nmad")),
                ]
            )
    lines += _table(
        [
            "SNR class",
            "pixels",
            "method",
            "LPD / pixel",
            "ΔLPD vs ref",
            "ΔLPD, data variance only",
            "χ²/dof",
            "pull NMAD",
        ],
        rows,
    )
    crps = rep.get("crps", {}).get("classes_rare_quarantined", {})
    rows = []
    for cls, c in crps.items():
        for m, r in c.get("methods", {}).items():
            mc = r["mean_crps"]
            d = r.get("delta_crps_minus_ref")
            q = r.get("crps_ratio_to_ref")
            rows.append(
                [
                    cls,
                    m,
                    f"{_g(mc['value'], 4)} {_ci(mc['lo'], mc['hi'])}",
                    f"{_g(d['value'])} {_ci(d['lo'], d['hi'])}" if d else "",
                    f"{_g(q['value'])} {_ci(q['lo'], q['hi'])}" if q else "",
                ]
            )
    if rows:
        lines += [
            "Per-pixel CRPS on the same pixels (nJy; lower is better; reported, never gated):",
            "",
        ]
        lines += _table(
            ["SNR class", "method", "CRPS", "ΔCRPS vs ref", "CRPS / ref"], rows
        )
    for name, g in rep.get("seed_range", {}).items():
        rows = []
        for cls, r in g.items():
            if cls == "members":
                continue
            m = r.get("methods", {}).get(name)
            if m is None:
                rows.append([cls, r.get("verdict", ""), "", ""])
                continue
            rows.append(
                [
                    cls,
                    m["verdict"].replace("_", " "),
                    _g(m["delta_vs_baseline"]),
                    _g(m["seed_range"]),
                ]
            )
        lines += [
            f"Seed range of {name} ({', '.join(g['members'])}) against {ref}, on LPD:",
            "",
        ]
        lines += _table(
            ["SNR class", "verdict", "ΔLPD (seed mean)", "seed range"], rows
        )
    sp = rep.get("residual_spectrum")
    if sp and sp.get("n_boxes"):
        k = np.asarray(sp["k_cycles_per_arcsec"])
        pick = sorted({0, len(k) // 2, len(k) - 2, len(k) - 1})
        rows = []
        for m, r in sp["methods"].items():
            if "ratio_to_reference" not in r:
                continue
            lo, hi = r["ratio_ci68"]
            rows.append(
                [m]
                + [
                    f"{_g(r['ratio_to_reference'][i])} {_ci(lo[i], hi[i])}"
                    for i in pick
                ]
            )
        lines += [
            f"Residual power over the reference's, by angular frequency "
            f"({sp['n_boxes']} boxes; below 1 is less residual):",
            "",
        ]
        lines += _table(["method"] + [f"{_g(k[i])} cycles/arcsec" for i in pick], rows)
    return lines


def cost_section(out: Path) -> list[str]:
    """Measured prediction cost per square degree of predicted sky (reads, windows and
    network together), from the predict reports."""
    rows = []
    for path in sorted(out.glob("pred*/predict_report_*.json")):
        rep = json.loads(path.read_text())
        files = rep.get("files", {}).values()
        sec = sum(float(f["seconds"]) for f in files)
        deg2 = sum(
            f["n_valid"] * f["pix_arcsec"] ** 2 / 3600.0**2
            for f in files
            if "pix_arcsec" in f
        )
        dev = sorted({f.get("device", "?") for f in files})
        rows.append(
            [
                path.stem.removeprefix("predict_report_"),
                ",".join(dev),
                _g(sec),
                _g(deg2),
                _g(sec / 3600.0 / deg2) if deg2 > 0 else "n/a",
            ]
        )
    if not rows:
        return []
    return [
        "## Prediction cost (gate G4)",
        "",
        *_table(
            ["method", "device", "seconds", "deg² predicted", "hours / deg²"], rows
        ),
    ]


def inject_section(out: Path) -> list[str]:
    rep = _load(out / "inject" / "inject_report.json")
    if rep is None:
        return ["## Injections", "", "missing: inject/inject_report.json", ""]
    lines = [
        "## Injections (recovered / injected aperture flux; 1 recovers, 0 is blind)",
        "",
    ]
    for band, b in rep.get("bands", {}).items():
        summ = b["summary"]
        mags = [r["mag"] for r in next(iter(summ.values()))["by_mag"]]
        rows = []
        for m in b["methods"]:
            s = summ[m]
            a = s["all"]
            cells = [
                m,
                str(a.get("n", 0)),
                f"{_g(a.get('median'))} {_ci(*a.get('median_ci68', [None, None]))}",
            ]
            cells += [_g(r.get("median")) for r in s["by_mag"]]
            rows.append(cells)
        lines += [f"Band {band}, {b['n_measured']} measured:", ""]
        lines += _table(
            ["method", "n", "median"] + [f"mag {a:g}-{b_:g}" for a, b_ in mags], rows
        )
        tails = b.get("residual_tails")
        if tails:
            rows = []
            for m, r in tails["methods"].items():
                a = r["all"]
                if not a.get("n"):
                    continue
                rows.append(
                    [m, str(a["n"]), _g(a["median_z"])]
                    + [
                        f"{_g(a[f'{w}_{k}sigma'])} {_ci(*a[f'{w}_{k}sigma_ci68'])}"
                        for w in ("invented", "missed")
                        for k in ("3", "5")
                    ]
                )
            lines += [
                "Before injection, (predicted - observed) aperture flux over its noise at "
                "the same positions (an exact mean gives 0.0013 beyond 3 sigma each side):",
                "",
            ]
            lines += _table(
                [
                    "method",
                    "n",
                    "median z",
                    "invented >3σ",
                    "invented >5σ",
                    "missed >3σ",
                    "missed >5σ",
                ],
                rows,
            )
    return lines


def leak_section(out: Path) -> list[str]:
    rep = _load(out / "probes" / "leak.json")
    if rep is None:
        return ["## Position leak", "", "missing: probes/leak.json", ""]
    rows = [
        [s, _g(r["r2"]), _g(r["r2_shuffled"]), _g(r["lambda"])]
        for s, r in rep["r2"].items()
    ]
    return [
        "## Position leak (tangent-plane position from features; compare with the "
        "untrained control)",
        "",
        f"{rep['n_fit']} fit, {rep['n_score']} scored positions.",
        "",
        *_table(["features", "R²", "R² shuffled", "λ"], rows),
    ]


def field_section(out: Path) -> list[str]:
    """Field identity from features (only runs with more than one field)."""
    rep = _load(out / "probes" / "field.json")
    if rep is None:
        return []
    n = ", ".join(f"{f} {rep['n_score'][f]}" for f in rep["fields"])
    rows = [
        [
            s,
            _g(r["auc"]),
            _g(r.get("auc_null_mean")),
            _g(r.get("auc_null_q95")),
            _g(r.get("p_value")),
        ]
        for s, r in rep["auc"].items()
    ]
    return [
        "## Field identity (macro AUC of naming the field; 0.5 is blind; compare with the "
        "untrained control and aperture magnitudes)",
        "",
        f"Bands {', '.join(rep['bands'])}; scored positions: {n}.",
        "",
        *_table(["features", "AUC", "null mean", "null 95%", "p"], rows),
    ]


def specz_section(
    out: Path,
    name: str = "specz.json",
    title: str = "Redshift probe (tune-cell objects; CRPS of ln(1+z), lower is better)",
) -> list[str]:
    rep = _load(out / "probes" / name)
    if rep is None:
        if name != "specz.json":
            return []
        return ["## Redshift probe", "", "missing (no redshift table, or not run)", ""]
    if rep.get("status") == "underpowered":
        sel = rep.get("selection", {})
        kept = ", ".join(f"{k} {v}" for k, v in sel.get("kept_score", {}).items())
        return [
            f"## {title}",
            "",
            f"Underpowered, not scored: {rep['n_fit']} fit and {rep['n_score']} score "
            f"objects with every feature set"
            + (f" (score rows {sel['score_rows']}, kept by {kept})" if kept else "")
            + ".",
            "",
        ]
    bands = rep.get("aperture_bands")
    lines = [
        f"## {title}",
        "",
        f"{rep['n_fit']} fit and {rep['n_score']} scored objects in "
        f"{rep['n_score_cells']} cells; label prior CRPS {_g(rep['prior']['crps'])}."
        + (f" Aperture bands: {', '.join(bands)}." if bands else ""),
        "",
    ]
    for key, b in rep.items():
        if not key.startswith("bootstrap_"):
            continue
        rows = []
        for m, r in b["methods"].items():
            c = r["crps"]
            diff = next((v for k, v in r.items() if k.startswith("minus_")), None)
            rows.append(
                [
                    m,
                    f"{_g(c['50'])} {_ci(c['16'], c['84'])}",
                    f"{_g(diff['crps']['50'])} {_ci(diff['crps']['16'], diff['crps']['84'])}"
                    if diff
                    else "",
                    _g(r["nmad"]["50"]),
                    _g(r["outlier_frac"]["50"]),
                    _g(r["pit_ks"]["50"]),
                ]
            )
        lines += _table(
            ["probe", "CRPS", "minus reference", "NMAD", "outliers", "PIT KS"], rows
        )
    curves: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for c in rep.get("curves", []):
        if "crps" in c:
            curves[c["method"]][int(c["n_labels"])].append(float(c["crps"]))
    if curves:
        sizes = sorted({n for v in curves.values() for n in v})
        rows = [
            [m] + [_g(np.median(v[n])) if n in v else "" for n in sizes]
            for m, v in curves.items()
        ]
        lines += ["Label efficiency (median CRPS over repeats):", ""]
        lines += _table(["probe"] + [str(n) for n in sizes], rows)
    lines += points_lines(rep.get("points"))
    return lines


def points_lines(pt: dict[str, Any] | None) -> list[str]:
    """Probes beside published photo-z on the objects that have them all."""
    if not pt:
        return []
    lines = [
        f"Published photo-z on the same objects: {pt['n_with_all_points']} of "
        f"{pt['n_score']} scored objects have every one. NMAD, outliers and bias are like "
        "for like; a point estimate's CRPS has no spread to earn, so it favours the probes; "
        "cover68 of a catalogue is from its published 68 % interval.",
        "",
    ]
    if "error" in pt:
        return lines + [pt["error"], ""]
    for key, b in pt.items():
        if not key.startswith("bootstrap_"):
            continue
        rows = []
        for m, r in b["methods"].items():
            diff = next((v for k, v in r.items() if k.startswith("minus_")), None)

            def dcol(k: str) -> str:
                if not diff:
                    return "reference"
                d = diff[k]
                return f"{_g(d['50'])} {_ci(d['16'], d['84'])}"

            rows.append(
                [
                    m,
                    f"{_g(r['nmad']['50'])} {_ci(r['nmad']['16'], r['nmad']['84'])}",
                    dcol("nmad"),
                    _g(r["outlier_frac"]["50"]),
                    dcol("outlier_frac"),
                    _g(r["bias"]["50"]),
                    _g(r["cover68"]["50"]),
                    _g(r["crps"]["50"]),
                ]
            )
        lines += _table(
            [
                key.removeprefix("bootstrap_"),
                "NMAD",
                "minus reference",
                "outliers",
                "minus reference",
                "bias",
                "cover68",
                "CRPS",
            ],
            rows,
        )
    return lines


def digest(out: str | Path) -> str:
    out = Path(out)
    lines = [
        f"# Wide-survey run digest: {out.name}",
        "",
        "One trained seed: intervals are over sky cells, boxes or injections, not seeds.",
        "",
    ]
    lines += train_section(out)
    lines += score_section(out)
    for d in sorted(out.glob("score_unseen_*")):
        f = d.name.removeprefix("score_unseen_")
        lines += score_section(
            out, d.name, f"Unseen field {f} (tune cells; the models never saw it)"
        )
    for sec in (
        cost_section,
        inject_section,
        leak_section,
        field_section,
        specz_section,
    ):
        lines += sec(out)
    lines += specz_section(
        out,
        "specz_holdout.json",
        "Redshift probe scored on the holdout surveys (independent of the fitted "
        "catalogue; tune-cell objects)",
    )
    return "\n".join(lines)


def sweep_digest(sweep_dir: str | Path) -> tuple[str, list[dict[str, Any]]]:
    """Markdown table and rows of a sweep: one trained model per folder of `sweep_dir` (the
    launcher's SWEEP), each at its best tune step: the tune NLL and CRPS (pixel means, data
    units, the same tune windows for every model), the NLL per observed-SNR bin, and the
    share of pixels beyond 5 sigma. Lower is better; rows sorted on the tune NLL."""
    d = Path(sweep_dir)
    rows: list[dict[str, Any]] = []
    bins: list[str] = []
    for rp in sorted(d.glob("*/train_report.json")):
        rep = _load(rp) or {}
        tr = rep.get("completion") or rep.get("decoder") or {}
        hist = tr.get("history") or []
        best = next((h for h in hist if h.get("step") == tr.get("best_step")), None)
        if best is None:
            continue
        sb = best.get("snr_bins") or {}
        for k in sb:
            if k not in bins:
                bins.append(k)
        spec = (rep.get("values") or {}).get("spec") or {}
        rows.append(
            {
                "label": rp.parent.name,
                "values": spec,
                "best_step": best["step"],
                "steps": len(hist) and hist[-1]["step"],
                "nll": best["nll"],
                "crps": best["crps"],
                "frac_beyond_5sigma": best.get("frac_beyond_5sigma"),
                "snr_bins": {k: v.get("nll") for k, v in sb.items()},
                "snr_crps": {k: v.get("crps") for k, v in sb.items()},
                "snr_n": {k: v.get("n_pix") for k, v in sb.items()},
            }
        )
    rows.sort(key=lambda r: r["nll"])
    lines = [
        f"# Value-transform sweep: {d}",
        "",
        "Each model at its best tune step; the same tune windows for all. NLL and CRPS are "
        "pixel means in data units (lower is better); the NLL per bin of observed |y| / sigma "
        "ranks models on faint sky and on sources apart.",
        "",
    ]
    head = ["model", "transform", "best step", "tune NLL", "tune CRPS", ">5 sigma"]
    head += [f"NLL {b}" for b in bins]
    tab = []
    for r in rows:
        v = r["values"]
        tf = (
            f"{v.get('anchor', 'global')} k={v.get('k', 1.0):g}"
            + (" arcsec2" if v.get("units") == "arcsec2" else "")
            + (" +Poisson" if v.get("poisson") else "")
        )
        tab.append(
            [
                r["label"],
                tf,
                f"{r['best_step']} of {r['steps']}",
                _g(r["nll"], 5),
                _g(r["crps"], 4),
                "n/a"
                if r["frac_beyond_5sigma"] is None
                else f"{100 * float(r['frac_beyond_5sigma']):.3f} %",
                *[_g(r["snr_bins"].get(b), 4) for b in bins],
            ]
        )
    lines += _table(head, tab)
    if rows:
        n = rows[0]["snr_n"]
        lines += [
            "",
            "Pixels per bin: " + ", ".join(f"{b} {n.get(b, 0)}" for b in bins),
        ]
    return "\n".join(lines), rows
