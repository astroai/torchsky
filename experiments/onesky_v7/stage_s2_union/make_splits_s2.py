"""Stage S2 Multi-Space Protocol v2 Splitter with Frozen Deep JWST Benchmark Lock.

Builds three-way (`train` / `tune` / `untouched`) + nested three-fold (`fold_C` / `fold_A` / `fold_B`)
splits across all 7 Stage S2 space instruments while **preserving the exact frozen deep benchmark**
from `protocol_v2/splits_v2_SMACS.json` (`NIRCAM` ERO 2736 + `WFC3_IR`) bit-for-bit!

Why this lock is essential for the Depth-Preservation ("Do No Harm") Gate:
  Every `Deep-Only` vs `Deep + Shallow` experiment MUST evaluate on the EXACT SAME held-out deep
  JWST NIRCam `tune` and `untouched` exposures (and use the exact same `fold_A`/`fold_B`/`fold_C`
  partitions), while new shallow/multi-wavelength instruments (`MIRI`, `NIRISS`, `NIRCam 4043/6882/12774`,
  `ACS_WFC`, `WFC3_UVIS`, `SPHEREX`, `SPITZER_IRAC`, `GALEX`) receive their own leak-free visit/AOR
  splits alongside them.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path
from typing import Any

_P2_DIR = str(Path(__file__).resolve().parent.parent / "protocol_v2")
if _P2_DIR not in sys.path:
    sys.path.insert(0, _P2_DIR)

from make_splits_v2 import build_splits_v2  # noqa: E402


def build_splits_s2(
    audit_rows: list[dict[str, Any]],
    *,
    field: str = "SMACS_S2_UNION",
    locked_splits: dict[str, Any] | None = None,
    seed: int = 20261128,
    frac_tune: float = 0.2,
    frac_untouched: float = 0.2,
    min_visits_for_visit_split: int = 5,
    require_target_overlap: bool = True,
) -> dict[str, Any]:
    """Build Stage S2 splits, preserving `locked_splits` assignments verbatim."""
    # Filter to valid science exposures
    imaging_rows: list[dict[str, Any]] = []
    wfss_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []

    for r in audit_rows:
        if r.get("product_role") != "science" or not r.get("wcs_ok"):
            excluded_rows.append(r)
            continue
        if require_target_overlap and not r.get("overlaps_target"):
            excluded_rows.append(r)
            continue
        if r.get("obs_mode") == "wfss":
            wfss_rows.append(r)
        else:
            imaging_rows.append(r)

    # Extract locked rootname -> split/fold assignments
    locked_split_of: dict[str, str] = {}
    locked_fold_of: dict[str, str] = {}
    locked_unit_of: dict[str, str] = {}
    if locked_splits is not None:
        for sp_name in ("train", "tune", "untouched"):
            for root in locked_splits.get("splits", {}).get(sp_name, []):
                locked_split_of[str(root)] = sp_name
        for f_name in ("fold_C", "fold_A", "fold_B"):
            for root in locked_splits.get("measurement_folds", {}).get(f_name, []):
                locked_fold_of[str(root)] = f_name
        for k, v in locked_splits.get("exposure_unit", {}).items():
            locked_unit_of[str(k)] = str(v)

    locked_imaging: list[dict[str, Any]] = []
    new_imaging: list[dict[str, Any]] = []
    seen_roots: set[str] = set()
    for r in imaging_rows:
        root = str(r["rootname"])
        if root in seen_roots:
            continue
        seen_roots.add(root)
        if root in locked_split_of:
            locked_imaging.append(dict(r))
        else:
            new_imaging.append(dict(r))

    # Split new (non-locked) imaging/LVF/Poisson exposures with Protocol v2 rules
    new_res = (
        build_splits_v2(
            new_imaging,
            field=field,
            seed=seed,
            frac_tune=frac_tune,
            frac_untouched=frac_untouched,
            min_visits_for_visit_split=min_visits_for_visit_split,
        )
        if new_imaging
        else {
            "warnings": [],
            "strata": {},
            "splits": {"train": [], "tune": [], "untouched": []},
            "measurement_folds": {"fold_C": [], "fold_A": [], "fold_B": []},
            "exposure_unit": {},
            "exposures": [],
        }
    )

    # Split WFSS exposures separately so slitless spectra never mix into direct imaging
    wfss_res = (
        build_splits_v2(
            wfss_rows,
            field=f"{field}_WFSS",
            seed=seed + 17,
            frac_tune=frac_tune,
            frac_untouched=frac_untouched,
            min_visits_for_visit_split=min_visits_for_visit_split,
        )
        if wfss_rows
        else None
    )

    # Merge locked deep benchmark + new S2 exposures cleanly
    splits: dict[str, list[str]] = {
        k: list(new_res["splits"][k]) for k in ("train", "tune", "untouched")
    }
    folds: dict[str, list[str]] = {
        k: list(new_res["measurement_folds"][k]) for k in ("fold_C", "fold_A", "fold_B")
    }
    exposure_unit: dict[str, str] = dict(new_res["exposure_unit"])
    locked_roots_present: list[str] = []

    for r in locked_imaging:
        root = str(r["rootname"])
        locked_roots_present.append(root)
        sp_name = locked_split_of[root]
        splits[sp_name].append(root)
        if root in locked_fold_of:
            folds[locked_fold_of[root]].append(root)
        if root in locked_unit_of:
            exposure_unit[root] = locked_unit_of[root]
        else:
            exposure_unit[root] = (
                f"{r['instrument']}|{r['filter']}|visit:{r.get('visit_key', root)}"
            )

    for k in splits:
        splits[k] = sorted(splits[k])
    for k in folds:
        folds[k] = sorted(folds[k])

    # Strict disjointness & completeness assertions
    tr_s, tu_s, un_s = (
        set(splits["train"]),
        set(splits["tune"]),
        set(splits["untouched"]),
    )
    assert not (tr_s & tu_s) and not (tr_s & un_s) and not (tu_s & un_s), (
        "Exposure leakage across train/tune/untouched!"
    )
    fc_s, fa_s, fb_s = set(folds["fold_C"]), set(folds["fold_A"]), set(folds["fold_B"])
    assert not (fc_s & fa_s) and not (fc_s & fb_s) and not (fa_s & fb_s), (
        "Exposure leakage across folds A/B/C!"
    )
    assert (fc_s | fa_s | fb_s) == tr_s, "Folds A/B/C must partition train!"

    # Verify locked benchmark integrity for every locked root present in the audit
    if locked_splits is not None and locked_roots_present:
        lp = set(locked_roots_present)
        for sp_name in ("train", "tune", "untouched"):
            expected = set(locked_splits["splits"][sp_name]) & lp
            actual = set(splits[sp_name]) & lp
            assert actual == expected, f"Locked {sp_name} benchmark drift!"

    all_exposures = sorted(
        locked_imaging + list(new_res["exposures"]),
        key=lambda x: (
            str(x.get("instrument")),
            str(x.get("filter")),
            str(x["rootname"]),
        ),
    )

    # Instrument summary breakdown
    by_inst: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"train": 0, "tune": 0, "untouched": 0, "total": 0}
    )
    for r in all_exposures:
        root = str(r["rootname"])
        inst = str(r.get("instrument", "UNKNOWN"))
        by_inst[inst]["total"] += 1
        if root in tr_s:
            by_inst[inst]["train"] += 1
        elif root in tu_s:
            by_inst[inst]["tune"] += 1
        elif root in un_s:
            by_inst[inst]["untouched"] += 1

    return {
        "protocol": "v2_stage_s2_union",
        "field": field,
        "seed": seed,
        "locked_deep_benchmark": {
            "applied": locked_splits is not None,
            "n_locked_roots_preserved": len(locked_roots_present),
            "locked_roots": sorted(locked_roots_present),
        },
        "warnings": list(new_res["warnings"]),
        "by_instrument": dict(sorted(by_inst.items())),
        "strata_new": new_res["strata"],
        "splits": splits,
        "measurement_folds": folds,
        "counts": {
            "n_exposures": len(all_exposures),
            "n_train": len(splits["train"]),
            "n_tune": len(splits["tune"]),
            "n_untouched": len(splits["untouched"]),
            "n_fold_C": len(folds["fold_C"]),
            "n_fold_A": len(folds["fold_A"]),
            "n_fold_B": len(folds["fold_B"]),
            "n_wfss": len(wfss_rows),
            "n_excluded": len(excluded_rows),
        },
        "exposure_unit": exposure_unit,
        "exposures": all_exposures,
        "wfss_splits": wfss_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build Stage S2 multi-space Protocol v2 splits preserving frozen deep JWST benchmark."
    )
    ap.add_argument(
        "--audit", required=True, help="JSON output from audit_headers_s2.py."
    )
    ap.add_argument(
        "--lock-splits",
        default="",
        help="Frozen Protocol v2 splits JSON (e.g. splits_v2_SMACS.json) to lock verbatim.",
    )
    ap.add_argument("--field", default="SMACS_S2_UNION")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--frac-tune", type=float, default=0.2)
    ap.add_argument("--frac-untouched", type=float, default=0.2)
    ap.add_argument("--min-visits", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    audit = json.load(open(a.audit))
    locked = json.load(open(a.lock_splits)) if a.lock_splits else None
    res = build_splits_s2(
        audit["rows"],
        field=a.field,
        locked_splits=locked,
        seed=a.seed,
        frac_tune=a.frac_tune,
        frac_untouched=a.frac_untouched,
        min_visits_for_visit_split=a.min_visits,
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"Wrote {a.out}: counts={res['counts']}")
    for inst, c in res["by_instrument"].items():
        print(
            f"  {inst:14s}: total={c['total']:4d} train={c['train']:4d} tune={c['tune']:3d} untouched={c['untouched']:3d}"
        )


if __name__ == "__main__":
    main()
