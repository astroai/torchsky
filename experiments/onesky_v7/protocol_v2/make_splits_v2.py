"""Protocol v2 deterministic three-way splits (train / tune / untouched) and nested three-fold
measurement splits (fold_A / fold_B / fold_C) for onesky.md §§2.7 and 2.17.

Key properties:
- Exchangeable unit is a whole VISIT wherever a (instrument, filter) stratum has >= min_visits_for_visit_split
  (default 5: at least 3 train, 1 tune, 1 untouched). Otherwise falls back to DITHER_POSITION and explicitly
  records unit_kind='dither_position' and a warning (e.g. SMACS NIRCam has 1 visit, 9 dithers).
- Stratifies by readout mode (READPATT/NGROUPS) when header-audit metadata is supplied, preventing 2-read
  exposures from silently dominating tune/untouched (as in LMC v1).
- Nests the three Section 2.17 folds (fold_A, fold_B, fold_C) inside `train`, choosing fold_A and fold_B
  to maximize orientation (PA_V3) and dither separation so their uneven-coverage windows differ.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from typing import Any

import numpy as np


def _readout_lookup(header_audit: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Map rootname/filename -> readout metadata from audit_headers.py or check0a.json."""
    out: dict[str, dict[str, Any]] = {}
    if not header_audit:
        return out
    for r in header_audit.get("rows", []):
        cards = r.get("cards") or {}
        if "readout_mode" in r:
            rmode = str(r["readout_mode"])
            ng = r.get("ngroups")
            risk = bool(r.get("two_read_cr_risk", ng is not None and int(ng) <= 2))
        else:
            patt = cards.get("READPATT")
            ng = cards.get("NGROUPS")
            rmode = (
                f"{patt}/g{int(ng)}"
                if patt is not None and ng is not None
                else "UNKNOWN"
            )
            risk = ng is not None and int(ng) <= 2
        info = {
            "readout_mode": rmode,
            "ngroups": ng,
            "two_read_cr_risk": risk,
            "pa_v3": r.get("pa_v3")
            if r.get("pa_v3") is not None
            else r.get("orientat"),
        }
        for key_name in ("root", "name", "file"):
            val = r.get(key_name)
            if not val:
                continue
            s = str(val)
            out[s] = info
            for suf in ("_cal.fits", "_rate.fits", "_flt.fits", ".fits"):
                if s.endswith(suf):
                    out[s[: -len(suf)]] = info
    return out


def _unit_key_for_exposure(exp: dict[str, Any], unit_kind: str) -> str:
    inst = str(exp.get("instrument", "NIRCAM"))
    filt = str(exp.get("filter", exp.get("band", "UNKNOWN")))
    if unit_kind == "visit":
        vkey = exp.get("visit_key") or (
            f"{exp.get('program', '')}{exp.get('observation', '')}{exp.get('visit', '')}"
            if exp.get("visit") is not None
            else exp.get("dither_group")
        )
        return f"{inst}|{filt}|visit:{vkey}"
    dkey = exp.get("dither_group") or exp.get("rootname")
    return f"{inst}|{filt}|dither:{dkey}"


def _angle_distance_deg(a: float, b: float) -> float:
    d = abs((a - b + 180.0) % 360.0 - 180.0)
    return min(d, 180.0 - d)


def _split_three_way_list(
    units: list[str],
    rng: np.random.Generator,
    frac_tune: float,
    frac_untouched: float,
) -> tuple[list[str], list[str], list[str]]:
    """Split a list of >=1 units into (train, tune, untouched) deterministically."""
    n = len(units)
    order = list(units)
    rng.shuffle(order)
    if n < 3:
        # Too few units to populate all three sets cleanly; keep all in train and flag at caller.
        return sorted(order), [], []
    n_un = max(1, int(round(n * frac_untouched)))
    n_tu = max(1, int(round(n * frac_tune)))
    while n - n_un - n_tu < max(1, n // 2):
        if n_tu > 1:
            n_tu -= 1
        elif n_un > 1:
            n_un -= 1
        else:
            break
    untouched = sorted(order[:n_un])
    tune = sorted(order[n_un : n_un + n_tu])
    train = sorted(order[n_un + n_tu :])
    return train, tune, untouched


def _assign_measurement_folds(
    train_units: list[str],
    unit_pa: dict[str, float | None],
    rng: np.random.Generator,
) -> tuple[list[str], list[str], list[str]]:
    """Partition `train_units` into (fold_C, fold_A, fold_B) for onesky.md §2.17.

    Fold C gets ~40% (non-linear fit); folds A and B split the rest (~30% each), sorted by
    roll angle PA_V3 where available so A and B draw from opposite halves of orientation space
    (reducing shared uneven-window bias in cross-products).
    """
    n = len(train_units)
    if n < 3:
        return sorted(train_units), [], []
    n_c = max(1, int(round(n * 0.4)))
    if n - n_c < 2:
        n_c = n - 2
    pool = list(train_units)
    rng.shuffle(pool)
    fold_c = sorted(pool[:n_c])
    rem = pool[n_c:]

    # Partition remaining units into A and B maximizing orientation separation when PA_V3 exists.
    with_pa = [
        u
        for u in rem
        if unit_pa.get(u) is not None and math.isfinite(float(unit_pa[u]))
    ]
    without_pa = [u for u in rem if u not in set(with_pa)]
    with_pa.sort(key=lambda u: float(unit_pa[u]))  # type: ignore[arg-type]

    half = len(with_pa) // 2
    fold_a = list(with_pa[:half])
    fold_b = list(with_pa[half:])
    for idx, u in enumerate(without_pa):
        (fold_a if idx % 2 == 0 else fold_b).append(u)
    return sorted(fold_c), sorted(fold_a), sorted(fold_b)


def build_splits_v2(
    exposures: list[dict[str, Any]],
    *,
    field: str,
    seed: int = 20261127,
    header_audit: dict[str, Any] | None = None,
    frac_tune: float = 0.2,
    frac_untouched: float = 0.2,
    min_visits_for_visit_split: int = 5,
    exclude_roots: set[str] | None = None,
) -> dict[str, Any]:
    """Build Protocol v2 three-way splits and nested §2.17 measurement folds."""
    rng = np.random.default_rng(seed)
    rmap = _readout_lookup(header_audit)
    excl = exclude_roots or set()

    enriched: list[dict[str, Any]] = []
    for e in exposures:
        root = str(e["rootname"])
        if root in excl:
            continue
        rec = dict(e)
        info = rmap.get(root) or rmap.get(str(e.get("file", ""))) or {}
        rec["instrument"] = str(e.get("instrument", "NIRCAM"))
        rec["filter"] = str(e.get("filter", e.get("band", "UNKNOWN")))
        rec["readout_mode"] = str(
            e.get("readout_mode") or info.get("readout_mode") or "UNKNOWN"
        )
        rec["ngroups"] = (
            e.get("ngroups") if e.get("ngroups") is not None else info.get("ngroups")
        )
        rec["two_read_cr_risk"] = bool(
            e.get("two_read_cr_risk", info.get("two_read_cr_risk", False))
        )
        if rec.get("pa_v3") is None and info.get("pa_v3") is not None:
            rec["pa_v3"] = info["pa_v3"]
        enriched.append(rec)

    # Group exposures by (instrument, filter) to decide visit vs dither_position exchangeable unit.
    by_if: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in enriched:
        by_if[(rec["instrument"], rec["filter"])].append(rec)

    stratum_reports: dict[str, Any] = {}
    warnings: list[str] = []
    train_roots: list[str] = []
    tune_roots: list[str] = []
    untouched_roots: list[str] = []
    fold_c_roots: list[str] = []
    fold_a_roots: list[str] = []
    fold_b_roots: list[str] = []
    unit_assignment: dict[str, str] = {}
    exposure_unit: dict[str, str] = {}

    for (inst, filt), items in sorted(by_if.items()):
        visit_keys = sorted({_unit_key_for_exposure(x, "visit") for x in items})
        dither_keys = sorted(
            {_unit_key_for_exposure(x, "dither_position") for x in items}
        )
        if len(visit_keys) >= min_visits_for_visit_split:
            unit_kind = "visit"
        elif len(dither_keys) > len(visit_keys):
            unit_kind = "dither_position"
            warnings.append(
                f"{inst}/{filt}: only {len(visit_keys)} visit(s) (< {min_visits_for_visit_split}); "
                f"falling back to exchangeable unit 'dither_position' ({len(dither_keys)} positions). "
                "Held-out scores here do NOT test visit-to-visit variation."
            )
        else:
            unit_kind = "visit"
            warnings.append(
                f"{inst}/{filt}: only {len(visit_keys)} visit(s) (< {min_visits_for_visit_split}) "
                "with 1 dither group per visit; keeping 'visit' unit with limited bootstrap power."
            )

        # Group items by exchangeable unit, and determine each unit's readout stratum and mean PA_V3.
        by_unit: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for x in items:
            uk = _unit_key_for_exposure(x, unit_kind)
            by_unit[uk].append(x)
            exposure_unit[x["rootname"]] = uk

        unit_rmode: dict[str, str] = {}
        unit_rclass: dict[str, str] = {}
        unit_pa: dict[str, float | None] = {}
        for uk, uitems in by_unit.items():
            modes = collections.Counter(x["readout_mode"] for x in uitems)
            unit_rmode[uk] = modes.most_common(1)[0][0]
            has_2read = any(bool(x.get("two_read_cr_risk")) for x in uitems)
            unit_rclass[uk] = "2read_cr_risk" if has_2read else "multi_read"
            pas = [
                float(x["pa_v3"])
                for x in uitems
                if x.get("pa_v3") is not None and math.isfinite(float(x["pa_v3"]))
            ]
            unit_pa[uk] = float(np.mean(pas)) if pas else None

        # Stratify by exact readout_mode whenever every mode has >= 3 units (e.g. LMC BRIGHT1/g5
        # vs RAPID/g2); otherwise group by risk class (2read_cr_risk vs multi_read) so multi-NSAMP
        # instruments like HST WFC3/IR still populate train/tune/untouched cleanly.
        exact_counts = collections.Counter(unit_rmode.values())
        use_exact_rmode = all(c >= 3 for c in exact_counts.values())
        unit_strat = unit_rmode if use_exact_rmode else unit_rclass
        by_rmode: dict[str, list[str]] = collections.defaultdict(list)
        for uk in sorted(by_unit):
            by_rmode[unit_strat[uk]].append(uk)

        s_train_u: list[str] = []
        s_tune_u: list[str] = []
        s_un_u: list[str] = []
        rmode_summary: dict[str, Any] = {}
        for rmode, ulist in sorted(by_rmode.items()):
            tr_u, tu_u, un_u = _split_three_way_list(
                ulist, rng, frac_tune, frac_untouched
            )
            if len(ulist) < 3:
                warnings.append(
                    f"{inst}/{filt} readout={rmode}: only {len(ulist)} {unit_kind}(s); kept in train only."
                )
            s_train_u.extend(tr_u)
            s_tune_u.extend(tu_u)
            s_un_u.extend(un_u)
            rmode_summary[rmode] = {
                "n_units": len(ulist),
                "n_train_units": len(tr_u),
                "n_tune_units": len(tu_u),
                "n_untouched_units": len(un_u),
            }

        # Build nested measurement folds inside train units (stratified by readout stratum).
        s_fc_u: list[str] = []
        s_fa_u: list[str] = []
        s_fb_u: list[str] = []
        for rmode in sorted(by_rmode):
            tr_rm = [u for u in s_train_u if unit_strat[u] == rmode]
            fc_u, fa_u, fb_u = _assign_measurement_folds(tr_rm, unit_pa, rng)
            s_fc_u.extend(fc_u)
            s_fa_u.extend(fa_u)
            s_fb_u.extend(fb_u)

        for uk in s_train_u:
            unit_assignment[uk] = "train"
            train_roots.extend(x["rootname"] for x in by_unit[uk])
        for uk in s_tune_u:
            unit_assignment[uk] = "tune"
            tune_roots.extend(x["rootname"] for x in by_unit[uk])
        for uk in s_un_u:
            unit_assignment[uk] = "untouched"
            untouched_roots.extend(x["rootname"] for x in by_unit[uk])
        for uk in s_fc_u:
            fold_c_roots.extend(x["rootname"] for x in by_unit[uk])
        for uk in s_fa_u:
            fold_a_roots.extend(x["rootname"] for x in by_unit[uk])
        for uk in s_fb_u:
            fold_b_roots.extend(x["rootname"] for x in by_unit[uk])

        pa_a = [unit_pa[u] for u in s_fa_u if unit_pa.get(u) is not None]
        pa_b = [unit_pa[u] for u in s_fb_u if unit_pa.get(u) is not None]
        pa_sep = (
            float(np.mean([_angle_distance_deg(a, b) for a in pa_a for b in pa_b]))  # type: ignore[arg-type]
            if (pa_a and pa_b)
            else None
        )

        stratum_reports[f"{inst}|{filt}"] = {
            "instrument": inst,
            "filter": filt,
            "unit_kind": unit_kind,
            "n_visits": len(visit_keys),
            "n_dither_positions": len(dither_keys),
            "n_units_total": len(by_unit),
            "n_train_units": len(s_train_u),
            "n_tune_units": len(s_tune_u),
            "n_untouched_units": len(s_un_u),
            "n_fold_C_units": len(s_fc_u),
            "n_fold_A_units": len(s_fa_u),
            "n_fold_B_units": len(s_fb_u),
            "fold_AB_mean_pa_sep_deg": pa_sep,
            "by_readout_mode": rmode_summary,
        }

    # Strict disjointness checks
    tr_s, tu_s, un_s = set(train_roots), set(tune_roots), set(untouched_roots)
    assert not (tr_s & tu_s) and not (tr_s & un_s) and not (tu_s & un_s), (
        "Exposure leakage across train/tune/untouched!"
    )
    fc_s, fa_s, fb_s = set(fold_c_roots), set(fold_a_roots), set(fold_b_roots)
    assert not (fc_s & fa_s) and not (fc_s & fb_s) and not (fa_s & fb_s), (
        "Exposure leakage across folds A/B/C!"
    )
    assert (fc_s | fa_s | fb_s) == tr_s, "Folds A/B/C must partition train!"

    return {
        "protocol": "v2",
        "field": field,
        "seed": seed,
        "frac_tune": frac_tune,
        "frac_untouched": frac_untouched,
        "min_visits_for_visit_split": min_visits_for_visit_split,
        "header_audit_supplied": header_audit is not None,
        "warnings": warnings,
        "strata": stratum_reports,
        "splits": {
            "train": sorted(train_roots),
            "tune": sorted(tune_roots),
            "untouched": sorted(untouched_roots),
        },
        "measurement_folds": {
            "fold_C": sorted(fold_c_roots),
            "fold_A": sorted(fold_a_roots),
            "fold_B": sorted(fold_b_roots),
        },
        "counts": {
            "n_exposures": len(enriched),
            "n_train": len(train_roots),
            "n_tune": len(tune_roots),
            "n_untouched": len(untouched_roots),
            "n_fold_C": len(fold_c_roots),
            "n_fold_A": len(fold_a_roots),
            "n_fold_B": len(fold_b_roots),
        },
        "exposure_unit": exposure_unit,
        "exposures": enriched,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build Protocol v2 three-way + three-fold splits."
    )
    ap.add_argument(
        "--in-splits", required=True, help="Input exposure manifest or v1 splits JSON."
    )
    ap.add_argument(
        "--headers",
        default="",
        help="Optional audit_headers.py or check0a.json output.",
    )
    ap.add_argument("--field", default="", help="Field name override.")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--frac-tune", type=float, default=0.2)
    ap.add_argument("--frac-untouched", type=float, default=0.2)
    ap.add_argument("--min-visits", type=int, default=5)
    ap.add_argument("--out", required=True, help="Output Protocol v2 split JSON.")
    a = ap.parse_args()

    src = json.load(open(a.in_splits))
    hdr = json.load(open(a.headers)) if a.headers else None
    field = a.field or str(src.get("field", "UNKNOWN"))
    res = build_splits_v2(
        src["exposures"],
        field=field,
        seed=a.seed,
        header_audit=hdr,
        frac_tune=a.frac_tune,
        frac_untouched=a.frac_untouched,
        min_visits_for_visit_split=a.min_visits,
    )
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"Wrote {a.out}: counts={res['counts']}")
    for w in res["warnings"]:
        print("  WARNING:", w)


if __name__ == "__main__":
    main()
