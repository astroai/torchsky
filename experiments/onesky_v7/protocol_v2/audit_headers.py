"""Header audit for Protocol v2 using public torchfits APIs (never astropy.io.fits).

Reads primary + science (+ optional error/DQ) FITS headers for every exposure of a field
before splits are built or any fit is scored. Flags mixed readout modes (e.g. 2-read vs
5-read ramps) and unit conventions (MJy/sr vs counts, pixel solid angle PIXAR_SR).

Usage:
    python audit_headers.py --splits splits.json --out headers_SMACS.json --md headers_SMACS.md
    python audit_headers.py --glob "/path/to/*_cal.fits" --out headers.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
from typing import Any

import numpy as np

PRIMARY_CARDS = (
    "INSTRUME",
    "DETECTOR",
    "FILTER",
    "PUPIL",
    "READPATT",
    "NGROUPS",
    "NINTS",
    "NFRAMES",
    "GROUPGAP",
    "TFRAME",
    "TGROUP",
    "EFFEXPTM",
    "EFFINTTM",
    "EXPTIME",
    "SUBARRAY",
    "DATE-OBS",
    "TIME-OBS",
    "EXPSTART",
    "EXP_TYPE",
    "VISIT_ID",
    "PROGRAM",
    "OBSERVTN",
    "VISIT",
    "TARGPROP",
    "TARGNAME",
    "CAL_VER",
    "CRDS_CTX",
    # JWST dither metadata
    "PATTTYPE",
    "PATT_NUM",
    "NUMDTHPT",
    "XOFFSET",
    "YOFFSET",
    # HST WFC3/IR readout & visit metadata
    "SAMP_SEQ",
    "NSAMP",
    "PROPOSID",
    "LINENUM",
    "ROOTNAME",
    "ASN_ID",
    "POSTARG1",
    "POSTARG2",
    "PA_V3",
)

SCI_CARDS = (
    "BUNIT",
    "PHOTMJSR",
    "PIXAR_SR",
    "PIXAR_A2",
    "PHOTFLAM",
    "PHOTFNU",
    "PHOTPLAM",
    "PA_V3",
    "PA_APER",
    "ORIENTAT",
    "NAXIS1",
    "NAXIS2",
    "CTYPE1",
    "CTYPE2",
    "CRVAL1",
    "CRVAL2",
    "CRPIX1",
    "CRPIX2",
    "CD1_1",
    "CD1_2",
    "CD2_1",
    "CD2_2",
    "PC1_1",
    "PC1_2",
    "PC2_1",
    "PC2_2",
    "CDELT1",
    "CDELT2",
)


def _clean_card(val: Any) -> Any:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace").strip()
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (np.floating, float)):
        return None if not np.isfinite(val) else float(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def _resolve_hdu_index(path: str, names: tuple[str, ...]) -> int | None:
    import torchfits

    for name in names:
        try:
            _ = torchfits.read_header(path, name)
            return name  # type: ignore[return-value]
        except Exception:
            continue
    return None


def _read_header_dict(path: str, hdu: int | str) -> dict[str, Any]:
    import torchfits

    raw = torchfits.read_header(path, hdu)
    return {str(k).upper(): _clean_card(v) for k, v in dict(raw).items()}


def readout_mode_key(cards: dict[str, Any]) -> str:
    """Canonical readout-mode tag separating 2-read ramps from multi-read ramps (JWST & HST)."""
    patt = cards.get("READPATT")
    ng = cards.get("NGROUPS")
    ni = cards.get("NINTS")
    if patt is not None or ng is not None:
        parts = [str(patt or "?")]
        if ng is not None:
            parts.append(f"g{int(ng)}")
        if ni is not None and int(ni) > 1:
            parts.append(f"i{int(ni)}")
        return "/".join(parts)
    samp_seq = cards.get("SAMP_SEQ")
    nsamp = cards.get("NSAMP")
    if samp_seq is not None or nsamp is not None:
        parts = [str(samp_seq or "?")]
        if nsamp is not None:
            parts.append(f"ns{int(nsamp)}")
        return "/".join(parts)
    return "UNKNOWN"


def audit_file(path: str, check_data: bool = False) -> dict[str, Any]:
    """Read primary + SCI headers (and optional quick pixel-validity stats) via torchfits."""
    import torchfits

    h0 = _read_header_dict(path, 0)
    sci_hdu = _resolve_hdu_index(path, ("SCI",))
    if sci_hdu is None:
        # Single-HDU or unnamed extension: try HDU 1 if present, else HDU 0
        try:
            h1 = _read_header_dict(path, 1)
            sci_hdu_used: int | str = 1 if ("NAXIS1" in h1 or "BUNIT" in h1) else 0
            if sci_hdu_used == 0:
                h1 = h0
        except Exception:
            h1 = h0
            sci_hdu_used = 0
    else:
        h1 = _read_header_dict(path, sci_hdu)
        sci_hdu_used = sci_hdu

    cards0 = {k: h0.get(k) for k in PRIMARY_CARDS if k in h0}
    cards1 = {k: h1.get(k) for k in SCI_CARDS if k in h1}
    merged = {**cards1, **cards0}
    rmode = readout_mode_key(cards0)
    ngroups = cards0.get("NGROUPS")
    nsamp = cards0.get("NSAMP")
    n_reads = (
        int(ngroups)
        if ngroups is not None
        else (int(nsamp) if nsamp is not None else None)
    )
    two_read_unflagged_cr_risk = n_reads is not None and n_reads <= 2
    visit_id = merged.get("VISIT_ID") or (
        str(merged["ROOTNAME"])[:6] if merged.get("ROOTNAME") else None
    )

    rec: dict[str, Any] = {
        "file": os.path.basename(path),
        "path": path,
        "sci_hdu": sci_hdu_used,
        "instrument": merged.get("INSTRUME") or "UNKNOWN",
        "detector": merged.get("DETECTOR") or "UNKNOWN",
        "filter": merged.get("FILTER") or "UNKNOWN",
        "readout_mode": rmode,
        "ngroups": n_reads,
        "two_read_cr_risk": bool(two_read_unflagged_cr_risk),
        "exptime_s": merged.get("EFFEXPTM") or merged.get("EXPTIME"),
        "bunit": cards1.get("BUNIT") or h0.get("BUNIT"),
        "pixar_sr": cards1.get("PIXAR_SR"),
        "pa_v3": cards1.get("PA_V3")
        if cards1.get("PA_V3") is not None
        else h0.get("PA_V3"),
        "orientat": cards1.get("ORIENTAT"),
        "mjd": merged.get("EXPSTART"),
        "visit_id": visit_id,
        "shape": [cards1.get("NAXIS2"), cards1.get("NAXIS1")],
        "cards": cards0,
        "sci_cards": cards1,
    }

    if check_data:
        arr = np.asarray(torchfits.read_tensor(path, sci_hdu_used))
        rec["shape"] = list(arr.shape)
        rec["finite_frac"] = float(np.isfinite(arr).mean()) if arr.size else 0.0
        dq_hdu = _resolve_hdu_index(path, ("DQ",))
        if dq_hdu is not None:
            dq = np.asarray(torchfits.read_tensor(path, dq_hdu))
            rec["dq_nonzero_frac"] = float((dq != 0).mean()) if dq.size else 0.0
    return rec


def summarize_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Group exposures by (instrument, filter, readout_mode, bunit) and surface warnings."""
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = (
        collections.defaultdict(list)
    )
    for r in rows:
        key = (
            str(r.get("instrument", "?")),
            str(r.get("filter", "?")),
            str(r.get("readout_mode", "?")),
            str(r.get("bunit", "?")),
        )
        groups[key].append(r)

    strata = []
    warnings = []
    by_inst_filt: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for (inst, filt, rmode, bunit), items in sorted(groups.items()):
        by_inst_filt[(inst, filt)].add(rmode)
        exptimes = [x["exptime_s"] for x in items if x.get("exptime_s") is not None]
        visits = {str(x.get("visit_id")) for x in items if x.get("visit_id")}
        strata.append(
            {
                "instrument": inst,
                "filter": filt,
                "readout_mode": rmode,
                "bunit": bunit,
                "n_exposures": len(items),
                "n_visits": len(visits),
                "two_read_cr_risk": any(x.get("two_read_cr_risk") for x in items),
                "exptime_s_min": float(min(exptimes)) if exptimes else None,
                "exptime_s_max": float(max(exptimes)) if exptimes else None,
            }
        )
        if any(x.get("two_read_cr_risk") for x in items):
            warnings.append(
                f"{inst}/{filt} has {len(items)} exposures in {rmode} (<=2 groups: unflagged cosmic-ray hits expected; "
                "stratify splits and enable rare-event quarantine)."
            )
        if bunit and "SR" in bunit.upper():
            warnings.append(
                f"{inst}/{filt} uses surface-brightness units ({bunit}): account for pixel solid angle Omega_pix "
                "(PIXAR_SR / WCS Jacobian) so pixel area is not double-counted."
            )

    for (inst, filt), modes in sorted(by_inst_filt.items()):
        if len(modes) > 1:
            warnings.append(
                f"{inst}/{filt} mixes multiple readout modes: {sorted(modes)}."
            )

    return {
        "n_exposures": len(rows),
        "strata": strata,
        "warnings": sorted(set(warnings)),
        "rows": rows,
    }


def format_markdown(
    summary: dict[str, Any], title: str = "Header Audit Summary"
) -> str:
    lines = [
        f"# {title}",
        "",
        f"Total exposures audited: **{summary['n_exposures']}**",
        "",
        "| Instrument | Filter | Readout mode | BUNIT | Exposures | Visits | Exptime [s] | 2-read CR risk |",
        "|---|---|---|---|---:|---:|---|---|",
    ]
    for s in summary["strata"]:
        et = (
            f"{s['exptime_s_min']:.1f}"
            if s["exptime_s_min"] is not None
            and s["exptime_s_min"] == s["exptime_s_max"]
            else (
                f"{s['exptime_s_min']:.1f}–{s['exptime_s_max']:.1f}"
                if s["exptime_s_min"] is not None
                else "—"
            )
        )
        risk = "YES" if s["two_read_cr_risk"] else "no"
        lines.append(
            f"| {s['instrument']} | {s['filter']} | {s['readout_mode']} | {s['bunit']} | "
            f"{s['n_exposures']} | {s['n_visits']} | {et} | {risk} |"
        )
    if summary["warnings"]:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in summary["warnings"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Audit FITS headers via torchfits before Protocol v2 splitting."
    )
    ap.add_argument(
        "--splits",
        default="",
        help="Existing split JSON listing exposures with 'path'.",
    )
    ap.add_argument(
        "--glob", dest="pattern", default="", help="Glob pattern of FITS files."
    )
    ap.add_argument(
        "--check-data",
        action="store_true",
        help="Also read SCI/DQ tensors for finite/flagged fractions.",
    )
    ap.add_argument("--out", required=True, help="Output JSON path.")
    ap.add_argument("--md", default="", help="Optional Markdown table output path.")
    a = ap.parse_args()

    paths: list[str] = []
    if a.splits:
        sp = json.load(open(a.splits))
        paths.extend(e["path"] for e in sp.get("exposures", []) if e.get("path"))
    if a.pattern:
        paths.extend(sorted(glob.glob(a.pattern)))
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("No FITS paths found from --splits / --glob.")

    rows = []
    n_tot = len(paths)
    for idx, p in enumerate(paths, start=1):
        rows.append(audit_file(p, check_data=a.check_data))
        if idx % 100 == 0 or idx == n_tot:
            print(f"[audit_headers] {idx}/{n_tot} files audited", flush=True)
    summary = summarize_audit(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1)
    md = format_markdown(summary)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)
    print(md)


if __name__ == "__main__":
    main()
