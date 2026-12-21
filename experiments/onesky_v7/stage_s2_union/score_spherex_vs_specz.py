"""Blind external spectroscopic redshift scorer for Stage S2 real JWST + SPHEREx LVF fits.

Matches atoms recovered blindly by `run_stage_s2_spherex_real.py` (which uses ZERO redshift or
catalogue priors!) against external MUSE + JWST NIRSpec/NIRISS spectroscopic redshifts from NED
(`smacs0723_specz_ned_truth.json`) within a strict positional tolerance (`<= 0.8"`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def score_spherex_atoms_against_specz(
    fit_json: dict[str, Any],
    truth_json: dict[str, Any],
    *,
    max_sep_arcsec: float = 0.8,
) -> dict[str, Any]:
    """Cross-match blindly fitted atoms `(x_arcsec, y_arcsec, z_hat)` to external spec-z truth."""
    atoms = fit_json.get("fitted_atoms", [])
    truths = truth_json.get("objects", [])
    matches: list[dict[str, Any]] = []
    used_truth: set[int] = set()

    for a in atoms:
        ax, ay = float(a["x_arcsec"]), float(a["y_arcsec"])
        best_j = -1
        best_d = max_sep_arcsec
        for j, t in enumerate(truths):
            if j in used_truth:
                continue
            d = math.hypot(ax - float(t["x_arcsec"]), ay - float(t["y_arcsec"]))
            if d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_truth.add(best_j)
            t = truths[best_j]
            zt = float(t["z"])
            zh = float(a["z_hat"])
            dz_norm = abs(zh - zt) / (1.0 + max(zt, 0.0))
            matches.append(
                {
                    "atom_idx": int(a["idx"]),
                    "sep_arcsec": best_d,
                    "x_arcsec": ax,
                    "y_arcsec": ay,
                    "z_hat": zh,
                    "z_spec": zt,
                    "dz_over_1pz": dz_norm,
                    "zflag": t.get("zflag"),
                    "prefname": t.get("prefname"),
                }
            )

    dzs = [m["dz_over_1pz"] for m in matches]
    gal_matches = [m for m in matches if m["z_spec"] > 0.05]
    gal_dzs = [m["dz_over_1pz"] for m in gal_matches]
    return {
        "n_fitted_atoms": len(atoms),
        "n_matched_specz": len(matches),
        "n_matched_galaxies": len(gal_matches),
        "median_dz_over_1pz_all": float(np.median(dzs)) if dzs else None,
        "median_dz_over_1pz_galaxies": float(np.median(gal_dzs)) if gal_dzs else None,
        "frac_within_0p05_all": float(np.mean([d < 0.05 for d in dzs]))
        if dzs
        else None,
        "frac_within_0p10_all": float(np.mean([d < 0.10 for d in dzs]))
        if dzs
        else None,
        "matches": matches,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True, help="stage_s2_spherex_real.json")
    ap.add_argument("--truth", required=True, help="smacs0723_specz_ned_truth.json")
    ap.add_argument("--max-sep", type=float, default=0.8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = score_spherex_atoms_against_specz(
        json.loads(Path(a.fit).read_text()),
        json.loads(Path(a.truth).read_text()),
        max_sep_arcsec=a.max_sep,
    )
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
