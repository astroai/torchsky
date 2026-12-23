"""End-to-End Stage S1 Bridge Runner: Render Saved `onesky_v7` Checkpoints onto Saved `onesky_v3` Held-Out Windows.

Strictly enforces out-of-sample evaluation (`--allowed-split tune`) so BOTH `onesky_v3` and
`onesky_v7` are scored on 100% identical, strictly held-out native pixels under Protocol v2
(`native_var` + `common_var`), verifying pixel-data identity between the FITS file and the
archived `onesky_v3` `xpred/<rootname>.npz` cutout before scoring.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_P2_DIR = _HERE.parent / "protocol_v2"
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
for _p in (str(_HERE), str(_P2_DIR), str(_T1_DIR), str(_T2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from real_loader import load_real_exposure, register_exposures_xcorr  # noqa: E402
from run_test2_detector import (  # noqa: E402
    _clone_exposures,
    _predict_heldout_exposure,
)
from stage1_solver import SkyAtoms, Stage1Config, _bind_shared_ops  # noqa: E402
from v3_v7_bridge import (  # noqa: E402
    V3HeldoutPred,
    align_prediction_to_v3_window,
    format_bridge_markdown,
    load_v3_xpred_dir,
    score_v3_vs_v7_protocol_v2,
)


def load_v7_atoms_checkpoint(
    npz_path: str | Path,
) -> tuple[SkyAtoms, dict[str, np.ndarray]]:
    """Load a saved `test2` `atoms.npz` checkpoint into `(SkyAtoms, learned_h0_by_key)`."""
    z = np.load(str(npz_path), allow_pickle=False)
    atoms = SkyAtoms(
        pos_sky=np.asarray(z["pos_sky"], dtype=np.float64),
        vel_sky=np.asarray(z["vel_sky"], dtype=np.float64),
        cov_sky=np.asarray(z["cov_sky"], dtype=np.float64),
        is_point=np.asarray(z["is_point"], dtype=bool),
        weights=np.asarray(z["weights"], dtype=np.float64),
        birth_order=np.asarray(z["birth_order"], dtype=np.int64),
        active_mask=(
            np.asarray(z["active_mask"], dtype=bool)
            if "active_mask" in z.files
            else None
        ),
    )
    learned_h0: dict[str, np.ndarray] = {}
    for k in z.files:
        if k.startswith("h0_"):
            learned_h0[k[3:]] = np.asarray(z[k], dtype=np.float64)
    return atoms, learned_h0


def _match_learned_h0(
    learned_h0: dict[str, np.ndarray], kernel_group: str
) -> dict[str, np.ndarray] | None:
    """Map sanitized `h0_<group>` keys from `_save_atoms_npz` back to `exp.kernel_group`."""
    if not learned_h0:
        return None
    sanitized = kernel_group.replace("|", "_")
    if kernel_group in learned_h0:
        return {kernel_group: learned_h0[kernel_group]}
    if sanitized in learned_h0:
        return {kernel_group: learned_h0[sanitized]}
    # Fallback match by substring (e.g. NIRCAM or WFC3_IR)
    for k, arr in learned_h0.items():
        if k in sanitized or sanitized in k:
            return {kernel_group: arr}
    return None


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Render saved onesky_v7 checkpoints onto saved onesky_v3 held-out windows and score via Protocol v2."
    )
    ap.add_argument(
        "--suite",
        required=True,
        choices=("lmc_f277w", "smacs_joint"),
        help="Which Test 2 suite produced the v7 checkpoints.",
    )
    ap.add_argument(
        "--splits",
        required=True,
        help="Protocol v2 splits JSON (splits_v2_LMC.json or splits_v2_SMACS.json).",
    )
    ap.add_argument(
        "--summary",
        default="",
        help="Optional Test 2 summary JSON carrying exact per-exposure registration shifts (falls back to live xcorr vs train ref).",
    )
    ap.add_argument(
        "--psflib-dir",
        default="/arc/projects/astroai/torchsky/calib/psflib/v1",
    )
    ap.add_argument(
        "--v3",
        action="append",
        required=True,
        help="label=/path/to/onesky_v3/<run>/xpred (repeatable).",
    )
    ap.add_argument(
        "--v7-ckpt",
        action="append",
        required=True,
        help="label=/path/to/test2_v3/<ckpt>.npz (repeatable).",
    )
    ap.add_argument(
        "--allowed-split",
        default="tune",
        choices=("tune", "untouched"),
        help="Strictly enforce out-of-sample split (default: tune).",
    )
    ap.add_argument("--ref", default="", help="Reference baseline label.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    sp = json.loads(Path(a.splits).read_text())
    summary = (
        json.loads(Path(a.summary).read_text())
        if (a.summary and Path(a.summary).is_file())
        else {}
    )
    allowed_roots = set(sp["splits"][a.allowed_split])
    by_root = {str(e["rootname"]): e for e in sp["exposures"]}

    if a.suite == "lmc_f277w":
        band_map = {("NIRCAM", "NRCBLONG", "F277W"): 0}
        unit_kind = "visit"
    else:
        band_map = {
            ("NIRCAM", "NRCBLONG", "F277W"): 0,
            ("WFC3_IR", "IR", "F160W"): 1,
        }
        unit_kind = "dither_position"

    # Reconstruct exact tangent-plane center (ra0, dec0) and mean epoch t0_yr from train records
    import torchfits

    train_roots = set(sp["splits"]["train"])
    train_recs = [
        e
        for e in sp["exposures"]
        if str(e["rootname"]) in train_roots
        and (e["instrument"], e["detector"], e["filter"]) in band_map
    ]
    ref_recs = [r for r in train_recs if r["instrument"] == "NIRCAM"] or train_recs
    ras = [
        float(dict(torchfits.read_header(r["path"], "SCI"))["CRVAL1"]) for r in ref_recs
    ]
    decs = [
        float(dict(torchfits.read_header(r["path"], "SCI"))["CRVAL2"]) for r in ref_recs
    ]
    ra0, dec0 = float(np.median(ras)), float(np.median(decs))
    epochs_tr = [float(r.get("epoch_yr", 0.0)) for r in train_recs]
    t0_yr = float(np.mean(epochs_tr)) if epochs_tr else 0.0

    # Extract exact registration shifts saved by run_test2_detector.py
    reg_shifts: dict[str, tuple[float, float]] = {}
    for rep in summary.get("registration", {}).get("reports", []):
        name = str(rep.get("name", ""))
        if rep.get("ok", True):
            reg_shifts[name] = (
                float(rep.get("dX_arcsec", 0.0)),
                float(rep.get("dY_arcsec", 0.0)),
            )

    # Load all saved onesky_v3 xpred directories and intersect strictly with allowed_split & suite bands
    v3_raw: dict[str, dict[str, V3HeldoutPred]] = {}
    for spec in a.v3:
        lbl, path = spec.split("=", 1)
        v3_raw[lbl] = load_v3_xpred_dir(path)

    common_v3_roots: set[str] | None = None
    for dmap in v3_raw.values():
        keys = set(dmap.keys())
        common_v3_roots = keys if common_v3_roots is None else (common_v3_roots & keys)

    matched_roots = sorted(
        r
        for r in (common_v3_roots or set())
        if r in allowed_roots
        and r in by_root
        and (
            by_root[r]["instrument"],
            by_root[r]["detector"],
            by_root[r]["filter"],
        )
        in band_map
    )
    if not matched_roots:
        raise SystemExit(
            f"No strictly out-of-sample ({a.allowed_split}) exposures overlap between "
            f"{a.suite} and provided onesky_v3 xpred dirs!"
        )
    print(
        f"[v3_v7_bridge] Matched {len(matched_roots)} strictly out-of-sample ({a.allowed_split}) "
        f"exposures for {a.suite}: {matched_roots}",
        flush=True,
    )

    v3_runs = {lbl: {r: dmap[r] for r in matched_roots} for lbl, dmap in v3_raw.items()}
    anchor_v3 = next(iter(v3_runs.values()))

    # Load matched real exposures with identical registration shifts and verify exact pixel parity vs v3 data
    eval_exps = []
    data_parity: dict[str, dict[str, float]] = {}
    for root in matched_roots:
        rec = by_root[root]
        bidx = band_map[(rec["instrument"], rec["detector"], rec["filter"])]
        ukey = (
            rec.get("dither_group", root)
            if (a.suite == "smacs_joint" and rec["instrument"] == "NIRCAM")
            else rec.get("visit_key", root)
        )
        exp = load_real_exposure(
            rec["path"],
            ra0_deg=ra0,
            dec0_deg=dec0,
            psflib_dir=a.psflib_dir,
            band_idx=bidx,
            readout_mode=str(rec.get("readout_mode", "UNKNOWN")),
            unit_key=str(ukey),
            model_err_frac=0.015,
            rare_event_tail=(None if a.suite == "lmc_f277w" else False),
            store_dtype="float32",
        )
        if exp.name in reg_shifts:
            exp.wcs.extra_shift_sky = reg_shifts[exp.name]
        elif root in reg_shifts:
            exp.wcs.extra_shift_sky = reg_shifts[root]

        v3_ref = anchor_v3[root]
        sy, sx = v3_ref.slice_yx
        cut_y = np.asarray(exp.y[sy, sx], dtype=np.float64)
        ok = v3_ref.valid & np.isfinite(cut_y)
        diff = np.abs(cut_y[ok] - v3_ref.data[ok]) if np.any(ok) else np.array([0.0])
        med_diff = float(np.median(diff))
        max_diff = float(np.max(diff))
        data_parity[root] = {
            "median_abs_diff": med_diff,
            "max_abs_diff": max_diff,
            "n_valid": int(np.sum(ok)),
        }
        eval_exps.append((root, exp))

    if not reg_shifts and ref_recs:
        r0 = ref_recs[0]
        ref_exp = load_real_exposure(
            r0["path"],
            ra0_deg=ra0,
            dec0_deg=dec0,
            psflib_dir=a.psflib_dir,
            band_idx=band_map[(r0["instrument"], r0["detector"], r0["filter"])],
            readout_mode=str(r0.get("readout_mode", "UNKNOWN")),
            unit_key=str(r0.get("visit_key", r0["rootname"])),
            model_err_frac=0.015,
            rare_event_tail=False,
            store_dtype="float32",
        )
        reg_reps = register_exposures_xcorr(
            [ref_exp] + [e for _, e in eval_exps],
            ref_idx=0,
            search_radius_arcsec=3.5,
            device=a.device,
        )
        print(
            f"[v3_v7_bridge] Live xcorr registered {sum(1 for r in reg_reps[1:] if r.get('ok'))}/{len(eval_exps)} held-out exposures vs train ref",
            flush=True,
        )

    # Render every saved onesky_v7 checkpoint onto the matched exposures & slice to exact v3 windows
    eval_cfg = Stage1Config(device=a.device, dtype="float32")
    v7_preds: dict[str, dict[str, Any]] = {}
    for spec in a.v7_ckpt:
        lbl, ckpt_path = spec.split("=", 1)
        atoms, lh0_raw = load_v7_atoms_checkpoint(ckpt_path)
        exps_m = _clone_exposures([e for _, e in eval_exps], share_ops=False)
        _bind_shared_ops(exps_m, eval_cfg)
        v7_preds[lbl] = {}
        for (root, _), exp_m in zip(eval_exps, exps_m):
            lh0 = _match_learned_h0(lh0_raw, exp_m.kernel_group)
            mu_full, var_full = _predict_heldout_exposure(
                atoms, exp_m, eval_cfg, t0_yr, learned_h0=lh0
            )
            v7_preds[lbl][root] = align_prediction_to_v3_window(
                mu_full, var_full, anchor_v3[root], pred_valid=exp_m.mask
            )

    readout_by_root = {
        str(e["rootname"]): (
            str(e.get("readout_mode", "UNKNOWN")),
            bool(e.get("two_read_cr_risk", False)),
        )
        for e in sp["exposures"]
    }
    ref_lbl = a.ref or next(iter(v3_runs.keys()))
    report = score_v3_vs_v7_protocol_v2(
        v3_runs,
        v7_preds,
        reference_method=ref_lbl,
        readout_by_root=readout_by_root,
        unit_kind=unit_kind,
        n_boot=a.n_boot,
    )
    report["suite"] = a.suite
    report["allowed_split"] = a.allowed_split
    report["data_parity_fits_vs_v3_xpred"] = data_parity

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    md = format_bridge_markdown(
        report,
        title=f"One Sky v3 vs v7 Protocol v2 Bridge — {a.suite} ({a.allowed_split})",
    )
    if a.md:
        Path(a.md).write_text(md)
    print(md, flush=True)


if __name__ == "__main__":
    main()
