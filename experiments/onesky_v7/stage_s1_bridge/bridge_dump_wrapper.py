"""Run `run_v3_v7_bridge.py` unchanged and save the pixel arrays it scores.

The scoring script writes class totals only. This wrapper replaces nothing in the scoring: it
intercepts the call to `score_v3_vs_v7_protocol_v2`, writes its inputs to the file named by the
environment variable `BRIDGE_DUMP`, and then calls the original function. It also prints the
report of the registration of the held-out exposures and, for each exposure loaded, the numbers
of its variance law. With the pixels saved, the table can be recomputed outside the scorer and
residual images can be looked at.

Usage (same arguments as `run_v3_v7_bridge.py`):
    BRIDGE_DUMP=/path/pixels.npz python bridge_dump_wrapper.py --suite smacs_joint ...
"""

from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

SEP = "--"


def collect_arrays(
    v3_runs: dict[str, dict[str, Any]], v7_predictions: dict[str, dict[str, Any]]
) -> dict[str, np.ndarray]:
    """Flatten the scorer's inputs into named arrays (`kind--label--rootname--field`)."""
    out: dict[str, np.ndarray] = {}
    for lbl, by_root in v3_runs.items():
        for root, rec in by_root.items():
            for field in ("data", "err", "valid", "model", "sigma"):
                out[SEP.join(("v3", lbl, root, field))] = np.asarray(
                    getattr(rec, field)
                )
            out[SEP.join(("v3", lbl, root, "y0x0"))] = np.array(
                [int(rec.y0), int(rec.x0)], dtype=np.int64
            )
            out[SEP.join(("v3", lbl, root, "meta"))] = np.array(
                [str(rec.instrument), str(rec.band), str(rec.group)]
            )
    for lbl, by_root in v7_predictions.items():
        for root, mp in by_root.items():
            out[SEP.join(("v7", lbl, root, "mean"))] = np.asarray(mp.mean)
            if mp.var is not None:
                out[SEP.join(("v7", lbl, root, "var"))] = np.asarray(mp.var)
            if mp.valid is not None:
                out[SEP.join(("v7", lbl, root, "valid"))] = np.asarray(mp.valid)
    return out


def main() -> None:
    import real_loader
    import v3_v7_bridge

    dump_path = os.environ.get("BRIDGE_DUMP", "")
    orig_score = v3_v7_bridge.score_v3_vs_v7_protocol_v2
    orig_register = real_loader.register_exposures_xcorr

    def score_and_dump(v3_runs: Any, v7_predictions: Any, **kw: Any) -> Any:
        if dump_path:
            try:
                arrays = collect_arrays(v3_runs, v7_predictions)
                np.savez_compressed(dump_path, **arrays)
                print(
                    f"[dump] wrote {len(arrays)} arrays to {dump_path}",
                    flush=True,
                )
            except Exception as exc:  # the scoring must run whatever happens here
                print(f"[dump] FAILED, scoring continues: {exc!r}", flush=True)
        return orig_score(v3_runs, v7_predictions, **kw)

    def register_and_report(exposures: Any, *args: Any, **kw: Any) -> Any:
        reports = orig_register(exposures, *args, **kw)
        try:
            for exp, rep in zip(exposures, reports):
                print(
                    f"[registration] {getattr(exp, 'name', '?')}: "
                    f"{json.dumps(rep, default=str)}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[registration] report FAILED: {exc!r}", flush=True)
        return reports

    orig_load = real_loader.load_real_exposure

    def load_and_report(*args: Any, **kw: Any) -> Any:
        exp = orig_load(*args, **kw)
        try:
            level = float(getattr(exp, "var0_level", float("nan")))
            photon = float(getattr(exp, "var0_photon", float("nan")))
            rec = {
                "name": exp.name,
                "gain_inv": float(exp.gain_inv),
                "model_err_frac": float(exp.model_err_frac),
                "var0_level": level,
                "var0_photon": photon,
                "photon_over_level": (photon / level) if level > 0.0 else None,
                "median_var0": float(np.median(exp.var0[exp.mask])),
                "median_y": float(np.median(exp.y[exp.mask])),
            }
            print(f"[variance] {json.dumps(rec)}", flush=True)
        except Exception as exc:
            print(f"[variance] report FAILED: {exc!r}", flush=True)
        return exp

    v3_v7_bridge.score_v3_vs_v7_protocol_v2 = score_and_dump
    real_loader.register_exposures_xcorr = register_and_report
    real_loader.load_real_exposure = load_and_report

    target = _HERE / "run_v3_v7_bridge.py"
    sys.argv = [str(target)] + sys.argv[1:]
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
