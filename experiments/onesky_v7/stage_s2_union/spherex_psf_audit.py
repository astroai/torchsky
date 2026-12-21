"""The SPHEREx PSF each SMACS exposure is fitted with, per detector and product version (One Sky v7 track A,
after run A2d; ROADMAP_AND_HANDOFF.md 5.15).

A2d's geometry check found the detector-6 (4.4-5.0 um) data broader than their model PSF by +14.6 +- 0.4
arcsec^2 (variance per axis), the other detectors within ~0.5. This reads, for every SPHEREx exposure of the
splits file, the PSF the loader takes (`space_loaders._load_spherex_bundled_psf`: the bundled QR2 'PSF'
cube, the QR3 'EPSF' table, or the 6.2" Gaussian fallback when a file has neither) and prints its size per
detector, PSF format and Level-2 version: second moments (variance per axis, the pixel box included, as the
renderer uses it), the FWHM of the half-maximum area and the 50 % / 80 % encircled-energy radii, in arcsec.

Reads headers and the small PSF extensions of the cutouts on CANFAR; writes one JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from typing import Any

import numpy as np

from space_loaders import SpherexExposureBundle, load_space_exposure, read_header_upper


def kernel_size(modes0: np.ndarray, oversample: int) -> dict[str, float]:
    """Moments and radii of one oversampled ePSF, in native pixels (centre sample at M // 2)."""
    k = np.asarray(modes0, np.float64)
    m = k.shape[0]
    c = (np.arange(m) - m // 2) / float(oversample)
    yy, xx = np.meshgrid(c, c, indexing="ij")
    w = k / k.sum()
    mx, my = float((w * xx).sum()), float((w * yy).sum())
    sxx = float((w * (xx - mx) ** 2).sum())
    syy = float((w * (yy - my) ** 2).sum())
    sxy = float((w * (xx - mx) * (yy - my)).sum())
    r = np.hypot(xx - mx, yy - my).ravel()
    order = np.argsort(r)
    ee = np.cumsum(w.ravel()[order])
    r50 = float(r[order][np.searchsorted(ee, 0.5)])
    r80 = float(r[order][min(np.searchsorted(ee, 0.8), r.size - 1)])
    half_area = float((k >= 0.5 * k.max()).sum()) / oversample**2
    return {
        "var_x": sxx,
        "var_y": syy,
        "cov_xy": sxy,
        "var_mean": 0.5 * (sxx + syy),
        "fwhm_area": 2.0 * math.sqrt(half_area / math.pi),
        "r50": r50,
        "r80": r80,
        "box_half": (m // 2) / float(oversample),
    }


def pixel_scale_arcsec(h1: dict[str, Any]) -> float:
    if "CD1_1" in h1:
        det = float(h1["CD1_1"]) * float(h1.get("CD2_2", 0.0)) - float(
            h1.get("CD1_2", 0.0)
        ) * float(h1.get("CD2_1", 0.0))
        return math.sqrt(abs(det)) * 3600.0
    p11 = float(h1.get("PC1_1", 1.0))
    p22 = float(h1.get("PC2_2", 1.0))
    p12 = float(h1.get("PC1_2", 0.0))
    p21 = float(h1.get("PC2_1", 0.0))
    return (
        math.sqrt(
            abs(
                (p11 * p22 - p12 * p21)
                * float(h1.get("CDELT1", 1.0))
                * float(h1.get("CDELT2", 1.0))
            )
        )
        * 3600.0
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sp = json.load(open(a.splits))
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for r in sp["exposures"]:
        if r["instrument"] != "SPHEREX":
            continue
        split = (
            "train"
            if r["rootname"] in set(sp["splits"]["train"])
            else ("tune" if r["rootname"] in set(sp["splits"]["tune"]) else "other")
        )
        try:
            b = load_space_exposure(r["path"], band_idx=0, store_dtype="float32")
        except Exception as exc:  # noqa: BLE001 (report and go on)
            rows.append(
                {"path": r["path"], "error": f"{type(exc).__name__}: {exc}"[:200]}
            )
            continue
        if not isinstance(b, SpherexExposureBundle):
            continue
        h1 = read_header_upper(r["path"], 1)
        pix = pixel_scale_arcsec(h1)
        basis = b.exposure.basis
        ks = kernel_size(np.asarray(basis.modes)[0], int(basis.oversample))
        ver = re.search(r"l2b-v(\d+)", r["path"])
        rows.append(
            {
                "name": r["path"].rsplit("/", 1)[-1],
                "split": split,
                "detector": int(b.detector),
                "version": int(ver.group(1)) if ver else -1,
                "psf_format": b.psf_format,
                "psf_name": basis.name,
                "oversample": int(basis.oversample),
                "pixel_integrated": bool(basis.pixel_integrated),
                "pix_arcsec": pix,
                "lam_um": float(np.nanmedian(b.lam_map_um)),
                **{
                    k: v * (pix**2 if k.startswith(("var", "cov")) else pix)
                    for k, v in ks.items()
                },
            }
        )
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if "error" not in r:
            groups[(r["detector"], r["psf_format"], r["version"])].append(r)
    summary = []
    for key in sorted(groups):
        g = groups[key]

        def med(k: str) -> float:
            return float(np.median([x[k] for x in g]))

        s = {
            "detector": key[0],
            "psf_format": key[1],
            "version": key[2],
            "n": len(g),
            "n_train": sum(x["split"] == "train" for x in g),
            "lam_um": med("lam_um"),
            "var_mean_arcsec2": med("var_mean"),
            "var_spread_arcsec2": float(
                np.percentile([x["var_mean"] for x in g], 90)
                - np.percentile([x["var_mean"] for x in g], 10)
            ),
            "fwhm_area_arcsec": med("fwhm_area"),
            "r50_arcsec": med("r50"),
            "r80_arcsec": med("r80"),
            "box_half_arcsec": med("box_half"),
            "oversample": g[0]["oversample"],
            "pixel_integrated": g[0]["pixel_integrated"],
        }
        summary.append(s)
        print(
            f"[psf] D{s['detector']} {s['psf_format']} v{s['version']}: n {s['n']} (train {s['n_train']}), lambda "
            f"{s['lam_um']:.2f} um, variance/axis {s['var_mean_arcsec2']:.3g} arcsec2 (10-90% spread "
            f'{s["var_spread_arcsec2"]:.2g}), FWHM {s["fwhm_area_arcsec"]:.2f}", r50 {s["r50_arcsec"]:.2f}", r80 '
            f'{s["r80_arcsec"]:.2f}", kernel half-box {s["box_half_arcsec"]:.1f}", O={s["oversample"]}',
            flush=True,
        )
    errs = [r for r in rows if "error" in r]
    for r in errs[:10]:
        print(f"[psf] error {r['path']}: {r['error']}", flush=True)
    print(
        f"[psf] {len(rows) - len(errs)} exposures read, {len(errs)} errors, {time.perf_counter() - t0:.0f}s",
        flush=True,
    )
    with open(a.out, "w") as f:
        json.dump({"summary": summary, "exposures": rows}, f, indent=1)
    print(f"[psf] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
