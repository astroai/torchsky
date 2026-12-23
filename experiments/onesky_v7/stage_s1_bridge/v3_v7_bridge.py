"""Stage S1 Protocol v2 Bridge: Head-to-Head `onesky_v3` vs `onesky_v7` on Identical Held-Out Pixels.

Reads saved `onesky_v3` held-out exposure predictions (`xpred/<rootname>.npz`, keys:
`data, err, valid, model, sigma, band, instrument, group, y0, x0`) and evaluates `onesky_v3`
and `onesky_v7` predictions on 100% IDENTICAL native pixels under Protocol v2 (`score_v2.py`):
  - Exact sub-window alignment `[y0:y0+h, x0:x0+w]` from full-detector `onesky_v7` predictions.
  - Strict common valid-pixel mask intersection across all compared methods.
  - Frozen common reference SNR classes (`<1`, `1-5`, `5-20`, `20-50`, `50-200`, `>200`, `headline >=5`)
    using a frozen baseline prediction (NEVER `data/err`).
  - Dual variance reporting:
      1. `native_var`: each method scored with its own predictive variance (`sigma_v3^2` vs `var_v7`),
         testing full probabilistic calibration (`mean_lpd` + `reduced_chi2`).
      2. `common_var`: all methods scored under identical frozen protocol variance (`err^2` or
         reference `sigma^2`), isolating pure mean-prediction accuracy without variance gaming.
  - Rare-event quarantine (`has_rare_tail=True` on 2-read ramps) + unquarantined comparison +
    paired visit/dither bootstrap CIs + per-(instrument, filter) breakdown.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_P2_DIR = _HERE.parent / "protocol_v2"
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
for _p in (str(_P2_DIR), str(_T1_DIR), str(_T2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from score_v2 import ExposureDatum, MethodPrediction, score_exposures  # noqa: E402


@dataclass(frozen=True)
class V3HeldoutPred:
    """One saved `onesky_v3` held-out prediction slice loaded from `xpred/<rootname>.npz`."""

    rootname: str
    data: np.ndarray  # (h, w) float64 observed native pixels
    err: np.ndarray  # (h, w) float64 pipeline uncertainty
    valid: np.ndarray  # (h, w) bool mask
    model: np.ndarray  # (h, w) float64 v3 predicted mean
    sigma: np.ndarray  # (h, w) float64 v3 predicted noise scale
    band: str
    instrument: str
    group: str
    y0: int
    x0: int

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.data.shape[0]), int(self.data.shape[1]))

    @property
    def slice_yx(self) -> tuple[slice, slice]:
        h, w = self.shape
        return (slice(self.y0, self.y0 + h), slice(self.x0, self.x0 + w))


def load_v3_xpred(npz_path: str | Path) -> V3HeldoutPred:
    """Load one saved `onesky_v3` `xpred/<rootname>.npz` prediction file."""
    p = Path(npz_path)
    z = np.load(str(p), allow_pickle=False)
    required = (
        "data",
        "err",
        "valid",
        "model",
        "sigma",
        "band",
        "instrument",
        "group",
        "y0",
        "x0",
    )
    missing = [k for k in required if k not in z.files]
    if missing:
        raise ValueError(f"{p.name} missing expected onesky_v3 xpred keys: {missing}")

    data = np.asarray(z["data"], dtype=np.float64)
    err = np.asarray(z["err"], dtype=np.float64)
    valid = np.asarray(z["valid"], dtype=bool)
    model = np.asarray(z["model"], dtype=np.float64)
    sigma = np.asarray(z["sigma"], dtype=np.float64)
    ok = (
        valid
        & np.isfinite(data)
        & np.isfinite(err)
        & (err > 0.0)
        & np.isfinite(model)
        & np.isfinite(sigma)
        & (sigma > 0.0)
    )
    return V3HeldoutPred(
        rootname=p.stem,
        data=np.where(ok, data, 0.0),
        err=np.where(ok, err, 1.0),
        valid=ok,
        model=np.where(ok, model, 0.0),
        sigma=np.where(ok, sigma, 1.0),
        band=str(z["band"].item() if z["band"].ndim == 0 else z["band"]),
        instrument=str(
            z["instrument"].item() if z["instrument"].ndim == 0 else z["instrument"]
        ),
        group=str(z["group"].item() if z["group"].ndim == 0 else z["group"]),
        y0=int(z["y0"].item() if z["y0"].ndim == 0 else z["y0"]),
        x0=int(z["x0"].item() if z["x0"].ndim == 0 else z["x0"]),
    )


def load_v3_xpred_dir(xpred_dir: str | Path) -> dict[str, V3HeldoutPred]:
    """Load all `<rootname>.npz` files from a saved `onesky_v3/<run>/xpred/` directory."""
    d = Path(xpred_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"v3 xpred directory not found: {d}")
    out: dict[str, V3HeldoutPred] = {}
    for p in sorted(d.glob("*.npz")):
        rec = load_v3_xpred(p)
        out[rec.rootname] = rec
    return out


def align_prediction_to_v3_window(
    pred_mean: np.ndarray,
    pred_var: np.ndarray | None,
    v3_ref: V3HeldoutPred,
    pred_valid: np.ndarray | None = None,
) -> MethodPrediction:
    """Slice a full-detector (or already-cropped) `onesky_v7` prediction onto `v3_ref`'s exact box."""
    h, w = v3_ref.shape
    arr_m = np.asarray(pred_mean, dtype=np.float64)
    if arr_m.shape == (h, w):
        m_cut = arr_m
        v_cut = None if pred_var is None else np.asarray(pred_var, dtype=np.float64)
        ok_cut = None if pred_valid is None else np.asarray(pred_valid, dtype=bool)
    else:
        sy, sx = v3_ref.slice_yx
        if sy.stop > arr_m.shape[0] or sx.stop > arr_m.shape[1]:
            raise ValueError(
                f"Prediction shape {arr_m.shape} too small for v3 window "
                f"y=[{sy.start}:{sy.stop}], x=[{sx.start}:{sx.stop}] on {v3_ref.rootname}"
            )
        m_cut = arr_m[sy, sx]
        v_cut = (
            None if pred_var is None else np.asarray(pred_var, dtype=np.float64)[sy, sx]
        )
        ok_cut = (
            None if pred_valid is None else np.asarray(pred_valid, dtype=bool)[sy, sx]
        )
    return MethodPrediction(mean=m_cut, valid=ok_cut, var=v_cut)


def score_v3_vs_v7_protocol_v2(
    v3_runs: dict[str, dict[str, V3HeldoutPred]],
    v7_predictions: dict[
        str, dict[str, tuple[np.ndarray, np.ndarray | None] | MethodPrediction]
    ],
    *,
    reference_method: str,
    readout_by_root: dict[str, tuple[str, bool]] | None = None,
    unit_kind: str = "dither_position",
    n_boot: int = 1000,
    seed: int = 0,
    snr_reference_method: str | None = None,
) -> dict[str, Any]:
    """Score saved `onesky_v3` runs and `onesky_v7` runs head-to-head on identical held-out pixels.

    Parameters
    ----------
    v3_runs:
        Mapping `{method_label: {rootname: V3HeldoutPred}}`. At least one v3 run must provide
        the observed data/err/valid/window metadata.
    v7_predictions:
        Mapping `{method_label: {rootname: (mean, var) or MethodPrediction}}`. Arrays may be
        full-detector (automatically sliced via `[y0:y0+h, x0:x0+w]`) or pre-sliced.
    reference_method:
        Label of the baseline method for the paired deltas, and the frozen SNR reference unless
        `snr_reference_method` is given.
    snr_reference_method:
        Optional label of the method whose mean and sigma fix the SNR classes, so the classes
        can stay on one model (e.g. v3) while deltas are taken against another (e.g. a control).
    readout_by_root:
        Optional `{rootname: (readout_mode, has_rare_tail)}` from Protocol v2 header audit.
    """
    if not v3_runs:
        raise ValueError("v3_runs must contain at least one saved onesky_v3 run.")
    all_method_names = list(v3_runs.keys()) + list(v7_predictions.keys())
    if reference_method not in all_method_names:
        raise ValueError(
            f"reference_method {reference_method!r} not in methods {all_method_names}"
        )
    snr_ref = snr_reference_method or reference_method
    if snr_ref not in all_method_names:
        raise ValueError(
            f"snr_reference_method {snr_ref!r} not in methods {all_method_names}"
        )

    # Intersect common held-out exposure rootnames across ALL methods
    common_roots: set[str] | None = None
    for dmap in v3_runs.values():
        keys = set(dmap.keys())
        common_roots = keys if common_roots is None else (common_roots & keys)
    for dmap in v7_predictions.values():
        keys = set(dmap.keys())
        common_roots = keys if common_roots is None else (common_roots & keys)
    roots = sorted(common_roots or set())
    if not roots:
        raise ValueError(
            "No overlapping held-out exposure rootnames across v3 and v7 runs."
        )

    anchor_v3 = v3_runs[snr_ref] if snr_ref in v3_runs else next(iter(v3_runs.values()))
    rmap = readout_by_root or {}

    data_items: list[ExposureDatum] = []
    preds_native: dict[str, dict[str, MethodPrediction]] = {
        m: {} for m in all_method_names
    }
    preds_common: dict[str, dict[str, MethodPrediction]] = {
        m: {} for m in all_method_names
    }

    for root in roots:
        ref = anchor_v3[root]
        rmode, has_rare = rmap.get(root, ("UNKNOWN", False))
        # Frozen common SNR reference: the SNR method's model (v3 or v7)
        if snr_ref in v3_runs:
            ref_model = v3_runs[snr_ref][root].model
            ref_sigma = v3_runs[snr_ref][root].sigma
        else:
            raw_r = v7_predictions[snr_ref][root]
            mp_r = (
                raw_r
                if isinstance(raw_r, MethodPrediction)
                else align_prediction_to_v3_window(raw_r[0], raw_r[1], ref)
            )
            ref_model = mp_r.mean
            ref_sigma = (
                np.sqrt(np.maximum(mp_r.var, 1e-30))
                if mp_r.var is not None
                else ref.err
            )

        data_items.append(
            ExposureDatum(
                name=root,
                unit_id=ref.group or root,
                unit_kind=unit_kind,
                instrument=ref.instrument,
                band=ref.band,
                data_kind="gaussian_image",
                data=ref.data,
                valid=ref.valid,
                ref_model=ref_model,
                ref_sigma=ref_sigma,
                readout_mode=rmode,
                has_rare_tail=bool(has_rare),
            )
        )

        common_var = ref.err * ref.err
        for m, v3_map in v3_runs.items():
            rec = v3_map[root]
            preds_native[m][root] = MethodPrediction(
                mean=rec.model, valid=rec.valid, var=rec.sigma * rec.sigma
            )
            preds_common[m][root] = MethodPrediction(
                mean=rec.model, valid=rec.valid, var=common_var
            )

        for m, v7_map in v7_predictions.items():
            raw = v7_map[root]
            mp = (
                raw
                if isinstance(raw, MethodPrediction)
                else align_prediction_to_v3_window(raw[0], raw[1], ref)
            )
            preds_native[m][root] = mp
            preds_common[m][root] = MethodPrediction(
                mean=mp.mean, valid=mp.valid, var=common_var
            )

    overall_native = score_exposures(
        data_items,
        preds_native,
        reference_method=reference_method,
        n_boot=n_boot,
        seed=seed,
    )
    overall_common = score_exposures(
        data_items,
        preds_common,
        reference_method=reference_method,
        n_boot=n_boot,
        seed=seed,
    )

    # Per-(instrument, band) breakdown
    by_ib: dict[tuple[str, str], list[ExposureDatum]] = collections.defaultdict(list)
    for d in data_items:
        by_ib[(d.instrument, d.band)].append(d)

    per_band: dict[str, Any] = {}
    for (inst, band), subset in sorted(by_ib.items()):
        sub_names = {d.name for d in subset}
        sub_nat = {
            m: {k: v for k, v in pm.items() if k in sub_names}
            for m, pm in preds_native.items()
        }
        sub_com = {
            m: {k: v for k, v in pm.items() if k in sub_names}
            for m, pm in preds_common.items()
        }
        per_band[f"{inst}/{band}"] = {
            "n_exposures": len(subset),
            "native_var": score_exposures(
                subset,
                sub_nat,
                reference_method=reference_method,
                n_boot=n_boot,
                seed=seed,
            ),
            "common_var": score_exposures(
                subset,
                sub_com,
                reference_method=reference_method,
                n_boot=n_boot,
                seed=seed,
            ),
        }

    return {
        "bridge": "onesky_v3_vs_v7_protocol_v2",
        "reference_method": reference_method,
        "snr_reference_method": snr_ref,
        "methods": all_method_names,
        "n_common_exposures": len(roots),
        "common_roots": roots,
        "overall_native_var": overall_native,
        "overall_common_var": overall_common,
        "by_instrument_band": per_band,
    }


def format_bridge_markdown(
    report: dict[str, Any], title: str = "One Sky v3 vs v7 Protocol v2 Bridge"
) -> str:
    """Format a compact Markdown table comparing methods on headline & faint SNR classes."""
    ref = report["reference_method"]
    methods = report["methods"]
    lines = [
        f"# {title}",
        "",
        f"Common held-out exposures: **{report['n_common_exposures']}** | Reference baseline: `{ref}`",
        "",
    ]
    for mode_label, key in (
        ("Native Predictive Variance (Full Calibration)", "overall_native_var"),
        ("Common Protocol Variance (Pure Mean Accuracy)", "overall_common_var"),
    ):
        lines += [
            f"## {mode_label}",
            "",
            "| SNR Class | Method | N pix | mean_lpd | delta_lpd vs ref | red_chi2 | pull_nmad |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        classes = report[key]["classes_rare_quarantined"]
        for cls in ("<1", "1-5", "5-20", "20-50", "50-200", ">200", "headline >=5"):
            c = classes.get(cls, {})
            if not c or c.get("n_data", 0) == 0:
                continue
            for m in methods:
                ms = c["methods"][m]
                lpd = ms["mean_lpd_nats_per_datum"]["value"]
                chi2 = ms["reduced_chi2_per_dof"]["value"]
                nmad = ms["pull_nmad"]
                if m == ref:
                    dl_s = "0.0000 (ref)"
                else:
                    dl = ms["delta_lpd_minus_ref"]
                    dl_s = f"{dl['value']:+.4f}"
                    if dl["lo"] is not None and dl["hi"] is not None:
                        dl_s += f" [{dl['lo']:+.4f}, {dl['hi']:+.4f}]"
                lines.append(
                    f"| {cls} | `{m}` | {c['n_data']} | {lpd:.4f} | {dl_s} | {chi2:.3f} | {nmad:.3f} |"
                )
        lines.append("")
    return "\n".join(lines)


def _load_v7_pred_dir(
    pred_dir: str | Path,
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Load saved `onesky_v7` per-exposure prediction `.npz` files (`mean` or `model`, optional `var`/`sigma`)."""
    out: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for p in sorted(Path(pred_dir).glob("*.npz")):
        z = np.load(str(p), allow_pickle=False)
        mean = np.asarray(
            z["mean"] if "mean" in z.files else z["model"], dtype=np.float64
        )
        var = None
        if "var" in z.files:
            var = np.asarray(z["var"], dtype=np.float64)
        elif "sigma" in z.files:
            s = np.asarray(z["sigma"], dtype=np.float64)
            var = s * s
        out[p.stem] = (mean, var)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Score saved onesky_v3 xpred predictions vs onesky_v7 predictions on identical pixels."
    )
    ap.add_argument(
        "--v3",
        action="append",
        required=True,
        help="label=/path/to/onesky_v3/<run>/xpred (repeatable).",
    )
    ap.add_argument(
        "--v7",
        action="append",
        default=[],
        help="label=/path/to/onesky_v7_preds_dir (repeatable).",
    )
    ap.add_argument("--ref", default="", help="Reference baseline method label.")
    ap.add_argument(
        "--snr-ref",
        default="",
        help="Method fixing the SNR classes (default: --ref).",
    )
    ap.add_argument(
        "--splits",
        default="",
        help="Optional Protocol v2 splits JSON for readout-mode flags.",
    )
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    v3_runs: dict[str, dict[str, V3HeldoutPred]] = {}
    for spec in a.v3:
        lbl, path = spec.split("=", 1)
        v3_runs[lbl] = load_v3_xpred_dir(path)

    v7_preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None]]] = {}
    for spec in a.v7:
        lbl, path = spec.split("=", 1)
        v7_preds[lbl] = _load_v7_pred_dir(path)

    readout_by_root: dict[str, tuple[str, bool]] = {}
    if a.splits:
        sp = json.load(open(a.splits))
        for e in sp.get("exposures", []):
            readout_by_root[str(e["rootname"])] = (
                str(e.get("readout_mode", "UNKNOWN")),
                bool(e.get("two_read_cr_risk", False)),
            )

    ref = a.ref or next(iter(v3_runs.keys()))
    report = score_v3_vs_v7_protocol_v2(
        v3_runs,
        v7_preds,
        reference_method=ref,
        readout_by_root=readout_by_root,
        n_boot=a.n_boot,
        snr_reference_method=a.snr_ref or None,
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    md = format_bridge_markdown(report)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)
    print(md)


if __name__ == "__main__":
    main()
