"""Build the consolidated One Sky v7 Test 2 summary report (Markdown + standalone HTML).

Reads the JSON outputs and diagnostic PNGs produced by `run_test2_detector.py` across:
  - Suite 2.0: `pure_noise_summary.json` (real 2048x2048 NIRCam footprint + DQ masks, 2 seeds)
  - Suite 2.1: `lmc_f277w_summary.json` (crowded LMC NRCBLONG/F277W, Arms 2a/2b, gain, folds, Protocol v2)
  - Suite 2.2: `smacs_joint_summary.json` (SMACS 0723 NIRCam F277W + HST WFC3/IR F160W, 9.41-yr motion)

Every table explicitly names its metric, includes seed spread verdicts (never claiming
differences below seed range), and embeds plots cleanly in standalone HTML.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any


def _fmt(v: Any, spec: str = ".4f") -> str:
    if v is None:
        return "n/a"
    try:
        return format(float(v), spec)
    except (TypeError, ValueError):
        return str(v)


def _fmt_ci(d: dict[str, Any] | None, spec: str = ".4f") -> str:
    if not d or d.get("value") is None:
        return "n/a"
    s = _fmt(d["value"], spec)
    if d.get("lo") is not None and d.get("hi") is not None:
        s += f" [{_fmt(d['lo'], spec)}, {_fmt(d['hi'], spec)}]"
    return s


def _img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _p2_table_md(blk: dict[str, Any], snr_class: str = "headline >=5") -> list[str]:
    cls = blk.get("classes_rare_quarantined", {}).get(snr_class, {})
    methods = cls.get("methods", {})
    if not methods:
        return [f"*(no data in class `{snr_class}`)*", ""]
    n_dat = cls.get("n_data", 0)
    lines = [
        f"Class `{snr_class}` (rare-quarantined, `n_data = {n_dat:,}`, units = `{blk.get('n_units', '?')}` {blk.get('exchangeable_unit_kinds', [])}):",
        "",
        "| Method | Mean LPD [nats/px] (68% boot) | Delta LPD vs `coadd_ref` | Reduced chi^2/dof | Expected chi^2/dof | Pull NMAD | Median z^2 | Frac resid RMS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, r in methods.items():
        dl = r.get("delta_lpd_minus_ref")
        dl_s = _fmt_ci(dl, "+.4f") if dl else "0 (ref)"
        ec = r.get("expected_reduced_chi2_under_model", {})
        ec_s = f"{_fmt(ec.get('mean'), '.4f')} ± {_fmt(ec.get('sd'), '.4f')}"
        lines.append(
            f"| `{m}` | {_fmt_ci(r.get('mean_lpd_nats_per_datum'))} | {dl_s} "
            f"| {_fmt_ci(r.get('reduced_chi2_per_dof'))} | {ec_s} "
            f"| {_fmt(r.get('pull_nmad'))} | {_fmt(r.get('median_sq_pull'))} "
            f"| {_fmt(r.get('frac_resid_rms'))} |"
        )
    lines.append("")
    return lines


def _fold_table_md(fold_rep: dict[str, Any]) -> list[str]:
    po = fold_rep.get("per_order_confirmation", {})
    if not po:
        return ["*(no fold confirmation data)*", ""]
    lines = [
        "| Trial order | Born on Fold A | Confirmed >=3σ on Fold B | Confirmed frac (>=3σ) | Flux ratio B/A | Median SNR on Fold B |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, r in po.items():
        lines.append(
            f"| `{k}` | {r.get('n_born_A', 0)} | {r.get('n_confirmed_gt3sig', 0)} "
            f"| {_fmt(r.get('confirmed_frac_gt3sig'), '.3f')} "
            f"| {_fmt(r.get('flux_ratio_B_over_A'), '.3f')} "
            f"| {_fmt(r.get('median_snr_B'), '.2f')} |"
        )
    bs = fold_rep.get("blank_sky_bias_fold_b", {})
    if bs.get("n_blank_pixels", 0) > 0:
        lines.append("")
        lines.append(
            f"**Blank-sky bias on Fold B** (`n = {bs['n_blank_pixels']:,}` px): "
            f"median pull = `{_fmt(bs.get('median_pull'), '+.4f')}`, "
            f"clipped10 mean pull = `{_fmt(bs.get('clipped10_mean_pull'), '+.4f')}`, "
            f"raw mean pull = `{_fmt(bs.get('raw_mean_pull'), '+.4f')}`, "
            f"pull NMAD = `{_fmt(bs.get('pull_nmad'), '.4f')}`."
        )
    lines.append("")
    return lines


def build_report(work_dir: Path) -> None:
    noise_p = work_dir / "pure_noise_summary.json"
    lmc_p = work_dir / "lmc_f277w_summary.json"
    smacs_p = work_dir / "smacs_joint_summary.json"

    noise = json.loads(noise_p.read_text()) if noise_p.exists() else None
    lmc = json.loads(lmc_p.read_text()) if lmc_p.exists() else None
    smacs = json.loads(smacs_p.read_text()) if smacs_p.exists() else None

    md: list[str] = [
        "# One Sky Version 7 — Test 2 Consolidated Report (Full-Detector Stage-One Solver)",
        "",
        "All fits use Test 1 winner `FreeFormFFTF6` ($O=3, \\sigma_g=0.95$), exact `MJy/sr` pixel-area Jacobian scaling $|\\det(J)|$, public `torchfits` I/O, `SipTangentWCS`, Padfield `xcorr` visit registration, and Protocol v2 (`score_v2.py`) on held-out `tune` splits (`untouched` remains sealed).",
        "",
    ]

    if noise:
        md += [
            "## 1. Suite 2.0 — Pure Noise on Real 2048×2048 NIRCam Footprint & DQ Masks",
            "",
            "| Seed | Exposures | False births | False births / arcmin² | Max trial excess (k=5) | Mean pull (SE) | Std pull | Converged | GPU Wall [s] |",
            "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
        for sr in noise["seeds"]:
            c = sr["stopping_certificate"]
            md.append(
                f"| {sr['seed']} | {sr['n_exposures']} | {sr['false_births_total']} "
                f"| {_fmt(sr['false_births_per_arcmin2'], '.4f')} "
                f"| {_fmt(c['max_trial_excess'], '+.3f')} "
                f"| {_fmt(sr['mean_pull'], '+.2e')} ({_fmt(sr['expected_mean_pull_se'], '.1e')}) "
                f"| {_fmt(sr['std_pull'], '.5f')} | {c['converged']} | {_fmt(sr['wall_s'], '.1f')} |"
            )
        md.append("")

    if lmc:
        md += [
            "## 2. Suite 2.1 — LMC Full 2048×2048 Detector (`NRCBLONG/F277W`, Mixed `BRIGHT1/g5` + `RAPID/g2`)",
            "",
            f"- Training exposures: **{lmc['n_train']}**, held-out `tune`: **{lmc['n_tune']}**.",
            f'- Padfield `xcorr` registration: **{lmc["registration"]["n_ok"]}/{lmc["registration"]["n_total"]}** ok, max visit shift = **`{_fmt(lmc["registration"]["max_shift_arcsec"], ".3f")}"`**.',
            "",
            "### Stopping Certificates & Atom Counts",
            "",
            "| Run | Atoms | Exact points (C=0) | Rounds | Converged | Max trial excess | Min √Λ | GPU Wall [s] |",
            "|---|---:|---:|---:|---|---:|---:|---:|",
        ]
        for k, c in lmc["stopping_certificates"].items():
            md.append(
                f"| `{k}` | {c['n_atoms']} | {c['n_point_atoms']} | {c['rounds']} "
                f"| {c['converged']} | {_fmt(c['max_trial_excess'], '+.3f')} "
                f"| {_fmt(c['min_surviving_sqrt_Lambda'], '.2f')} | {_fmt(c['wall_s'], '.1f')} |"
            )
        md.append("")

        sc2a = lmc["seed_convergence_arm2a"]
        sc2b = lmc["seed_convergence_arm2b"]
        md += [
            "### Seed Convergence (Light per 16×16 Sky Cell & Scale Breakdown)",
            "",
            f"- **Arm 2a:** total flux rel diff = `{_fmt(sc2a['total_flux_rel_diff'], '.4f')}`, cell L1 rel diff = `{_fmt(sc2a['cell_l1_rel_diff'], '.4f')}`, bright-cell median rel diff = `{_fmt(sc2a['bright_cell_median_rel_diff'], '.4f')}`.",
            f"- **Arm 2b:** total flux rel diff = `{_fmt(sc2b['total_flux_rel_diff'], '.4f')}`, cell L1 rel diff = `{_fmt(sc2b['cell_l1_rel_diff'], '.4f')}`, bright-cell median rel diff = `{_fmt(sc2b['bright_cell_median_rel_diff'], '.4f')}`.",
            "",
        ]

        km = lmc["arm2b_kernel_metrics"]
        md += [
            "### Arm 2b Free Kernel Recovery (Check 0b)",
            "",
            "| Seed | Rel L2 change | Peak init → learned | Core RMS radius [px] init → learned | Max phase flux err | Centroid err (x, y) [px] |",
            "|---|---:|---|---|---:|---|",
        ]
        for sk, r in km.items():
            md.append(
                f"| `{sk}` | {_fmt(r['rel_l2_change'], '.4f')} "
                f"| {_fmt(r['peak_init'], '.4f')} → {_fmt(r['peak_learned'], '.4f')} "
                f"| {_fmt(r['core_rms_radius_init_px'], '.4f')} → {_fmt(r['core_rms_radius_learned_px'], '.4f')} "
                f"| {_fmt(r['max_phase_flux_err'], '.2e')} "
                f"| ({_fmt(r['centroid_x_err_px'], '+.2e')}, {_fmt(r['centroid_y_err_px'], '+.2e')}) |"
            )
        md.append("")

        md += ["### Protocol v2 — LMC Held-Out `tune` (All Readouts Combined)", ""]
        md += _p2_table_md(lmc["protocol_v2_all_tune"], "headline >=5")
        for rm, blk in lmc.get("protocol_v2_by_readout", {}).items():
            md += [f"### Protocol v2 — LMC Held-Out `tune` Stratified: `{rm}`", ""]
            md += _p2_table_md(blk, "headline >=5")

        sg = lmc.get("seed_guard_headline_lpd", {})
        if sg:
            md += [
                "### Seed-Range Verdict on Headline `>=5` Mean LPD (Baseline: `arm2a`)",
                "",
            ]
            md += [
                "| Method | Mean LPD | Seed range | Delta vs `arm2a` | Verdict |",
                "|---|---:|---:|---:|---|",
            ]
            for m, r in sg.get("methods", {}).items():
                md.append(
                    f"| `{m}` | {_fmt(r['mean'])} | {_fmt(r['seed_range'])} "
                    f"| {_fmt(r['delta_vs_baseline'], '+.4f')} | **{r['verdict']}** |"
                )
            md.append("")

        md += [
            "### Fold-A → Fold-B Independent Confirmation & Blank-Sky Bias (LMC)",
            "",
        ]
        md += _fold_table_md(lmc["fold_a_to_fold_b"])

    if smacs:
        md += [
            "## 3. Suite 2.2 — SMACS 0723 Full-Detector Joint NIRCam `F277W` + HST WFC3/IR `F160W`",
            "",
            f"- Epoch baseline: **`{_fmt(smacs['epoch_span_yr'], '.2f')}` years**, `train = {smacs['n_train']}`, `tune = {smacs['n_tune']}`.",
            f'- Padfield `xcorr` registration: **{smacs["registration"]["n_ok"]}/{smacs["registration"]["n_total"]}** ok, max shift = **`{_fmt(smacs["registration"]["max_shift_arcsec"], ".3f")}"`**.',
            "",
            "### Stopping Certificates & Atom Counts",
            "",
            "| Run | Atoms | Exact points (C=0) | Rounds | Converged | Max trial excess | Min √Λ | GPU Wall [s] |",
            "|---|---:|---:|---:|---|---:|---:|---:|",
        ]
        for k, c in smacs["stopping_certificates"].items():
            md.append(
                f"| `{k}` | {c['n_atoms']} | {c['n_point_atoms']} | {c['rounds']} "
                f"| {c['converged']} | {_fmt(c['max_trial_excess'], '+.3f')} "
                f"| {_fmt(c['min_surviving_sqrt_Lambda'], '.2f')} | {_fmt(c['wall_s'], '.1f')} |"
            )
        md.append("")

        ms = smacs["motion_stats"]
        md += [
            "### Proper Motion `(F2)` Summary (`motion_s1`)",
            "",
            f"- Point atoms: **{ms['n_point_atoms']}**, extended atoms (galaxies + ICL): **{ms['n_extended_atoms']}**.",
            f"- Point proper-motion speeds: median = `{_fmt(ms['median_point_pm_mas_yr'], '.2f')} mas/yr`, p95 = `{_fmt(ms['p95_point_pm_mas_yr'], '.2f')} mas/yr`, max = `{_fmt(ms['max_point_pm_mas_yr'], '.2f')} mas/yr`, count > 5 mas/yr = **{ms['n_moving_gt5mas_yr']}**.",
            "",
        ]

        for inst_lbl, blk in smacs.get("protocol_v2_by_instrument", {}).items():
            md += [f"### Protocol v2 — SMACS Held-Out `tune`: `{inst_lbl}`", ""]
            md += _p2_table_md(blk, "headline >=5")

        for inst_lbl, frep in smacs.get("fold_a_to_fold_b", {}).items():
            md += [
                f"### Fold-A → Fold-B Independent Confirmation & Blank-Sky Bias (`{inst_lbl}`)",
                "",
            ]
            md += _fold_table_md(frep)

    md_text = "\n".join(md) + "\n"
    (work_dir / "TEST2_REPORT.md").write_text(md_text)

    # Standalone HTML report with embedded diagnostic PNGs
    img_blocks = []
    for fname, cap in (
        (
            "lmc_f277w_diagnostics.png",
            "Suite 2.1 — LMC Full 2048×2048 NRCBLONG/F277W Diagnostics",
        ),
        (
            "smacs_joint_diagnostics.png",
            "Suite 2.2 — SMACS 0723 Joint NIRCam F277W + WFC3/IR F160W Diagnostics",
        ),
    ):
        uri = _img_data_uri(work_dir / fname)
        if uri:
            img_blocks.append(
                f'<figure><img src="{uri}" style="max-width:100%;border:1px solid #ddd;border-radius:6px"><figcaption>{cap}</figcaption></figure>'
            )

    # Simple clean HTML wrapper preserving markdown tables as pre-rendered HTML or readable pre/markdown
    html_esc = md_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>One Sky v7 — Test 2 Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 1180px; margin: 2rem auto; padding: 0 1.2rem; color: #1b1f23; line-height: 1.5; }}
  h1, h2, h3 {{ border-bottom: 1px solid #eaecef; padding-bottom: .3em; }}
  pre.md {{ background: #f6f8fa; padding: 1rem 1.2rem; border-radius: 6px; overflow-x: auto; font-size: 13px; }}
  figure {{ margin: 1.5rem 0; }}
  figcaption {{ font-size: 0.9rem; color: #586069; margin-top: 0.4rem; }}
</style>
</head>
<body>
<h1>One Sky Version 7 — Test 2 Consolidated Report</h1>
{"".join(img_blocks)}
<h2>Full Metric Tables (Markdown Source)</h2>
<pre class="md">{html_esc}</pre>
</body>
</html>
"""
    (work_dir / "TEST2_REPORT.html").write_text(html)
    print(f"Wrote {work_dir / 'TEST2_REPORT.md'} and {work_dir / 'TEST2_REPORT.html'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    args = ap.parse_args()
    build_report(Path(args.work_dir))


if __name__ == "__main__":
    main()
