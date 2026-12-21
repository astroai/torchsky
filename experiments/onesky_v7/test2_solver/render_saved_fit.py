"""Render a saved SMACS stage-one fit on full detectors: data, model, variance, atoms, metrics.

Nothing is fitted but one level per exposure (as for a held-out prediction). Exposures are
placed as the fit job placed them before fitting (cross-correlation against the first NIRCam
training exposure); the shifts a fit then gave its exposures are applied when the fit record
holds them (`--fit-record`), otherwise they are not known and the residuals of compact sources
carry that displacement.

Outputs in --out-dir:
  metrics.json            one record per exposure (training and held out): pixels, level,
                          reduced chi-square overall and by class of the model's own signal over
                          noise, pull NMAD, share of the chi-square in the worst 0.1% of pixels,
                          and a linear fit of the residual on the model's gradient (displacement)
  <rootname>.npz          for the exposures named by --dump: data, model, variance, mask, and the
                          atoms in detector pixels (place, size, point or not, weight)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (
    str(_HERE),
    str(_HERE.parent / "test1_f6"),
    str(_HERE.parent / "protocol_v2"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from real_loader import load_real_exposure, register_exposures_xcorr  # noqa: E402
from run_test2_detector import (  # noqa: E402
    _predict_heldout_exposure,
    _select_split_records,
)
from stage1_solver import (  # noqa: E402
    SkyAtoms,
    Stage1Config,
    _atoms_to_detector,
    _bind_shared_ops,
)

BINS = (
    ("<1", -math.inf, 1.0),
    ("1-5", 1.0, 5.0),
    ("5-20", 5.0, 20.0),
    ("20-50", 20.0, 50.0),
    ("50-200", 50.0, 200.0),
    (">200", 200.0, math.inf),
)


def load_atoms(path: str) -> SkyAtoms:
    z = np.load(path, allow_pickle=False)
    return SkyAtoms(
        pos_sky=np.asarray(z["pos_sky"], dtype=np.float64),
        vel_sky=np.asarray(z["vel_sky"], dtype=np.float64),
        cov_sky=np.asarray(z["cov_sky"], dtype=np.float64),
        is_point=np.asarray(z["is_point"], dtype=bool),
        weights=np.asarray(z["weights"], dtype=np.float64),
        birth_order=np.asarray(z["birth_order"], dtype=np.int64),
        active_mask=np.asarray(z["active_mask"], dtype=bool)
        if "active_mask" in z.files
        else None,
        birth_round=np.asarray(z["birth_round"], dtype=np.int64)
        if "birth_round" in z.files
        else None,
    )


def exposure_metrics(y, mu, var, mask, level) -> dict:
    ok = mask & np.isfinite(y) & np.isfinite(mu) & np.isfinite(var) & (var > 0)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0}
    r = (y - mu)[ok]
    v = var[ok]
    z = r / np.sqrt(v)
    z2 = z * z
    snr = ((mu - level) / np.sqrt(var))[ok]
    k = max(1, int(round(0.001 * n)))
    out = {
        "n": n,
        "red_chi2": float(z2.mean()),
        "pull_nmad": float(1.4826 * np.median(np.abs(z - np.median(z)))),
        "pull_median": float(np.median(z)),
        "mean_lpd": float(np.mean(-0.5 * (np.log(2.0 * math.pi * v) + z2))),
        "top_0p1pct_share": float(np.sort(z2)[-k:].sum() / z2.sum()),
        "frac_abs_pull_gt5": float(np.mean(np.abs(z) > 5.0)),
        "classes": {},
    }
    for label, lo, hi in BINS:
        sel = (snr >= lo) & (snr < hi)
        m = int(sel.sum())
        if m == 0:
            continue
        zz = z[sel]
        out["classes"][label] = {
            "n": m,
            "red_chi2": float(np.mean(zz * zz)),
            "pull_nmad": float(1.4826 * np.median(np.abs(zz - np.median(zz)))),
            "mean_pull": float(np.mean(zz)),
        }
    # displacement of the model against the data, from one weighted linear fit
    gy, gx = np.gradient(mu)
    cols = np.stack([gx[ok], gy[ok], np.ones(n)], axis=1)
    sw = 1.0 / np.sqrt(v)
    coef, *_ = np.linalg.lstsq(cols * sw[:, None], r * sw, rcond=None)
    r2 = r - cols @ coef
    out["shift_pix"] = [float(-coef[0]), float(-coef[1])]
    out["shift_pix_norm"] = float(math.hypot(coef[0], coef[1]))
    out["red_chi2_after_shift_and_level"] = float(np.mean(r2 * r2 / v))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits-smacs", required=True)
    ap.add_argument("--psflib-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fit-record", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--dump", action="append", default=[], help="rootname to dump (repeatable)"
    )
    ap.add_argument(
        "--dump-auto",
        action="store_true",
        help="dump 2 NIRCam and 1 WFC3 training exposures and 1 held out of each",
    )
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, recs, f2s, _ = _select_split_records(
        a.splits_smacs,
        targets=[("NIRCAM", "NRCBLONG", "F277W"), ("WFC3_IR", "IR", "F160W")],
    )
    key = lambda r: (0 if r["instrument"] == "NIRCAM" else 1, r["rootname"])  # noqa: E731
    train = sorted([r for r in recs if f2s.get(r["rootname"]) == "train"], key=key)
    tune = sorted([r for r in recs if f2s.get(r["rootname"]) == "tune"], key=key)

    import torchfits

    jw = [r for r in train if r["instrument"] == "NIRCAM"]
    ra0 = float(
        np.median(
            [float(dict(torchfits.read_header(r["path"], "SCI"))["CRVAL1"]) for r in jw]
        )
    )
    dec0 = float(
        np.median(
            [float(dict(torchfits.read_header(r["path"], "SCI"))["CRVAL2"]) for r in jw]
        )
    )

    def load(r):
        return load_real_exposure(
            r["path"],
            ra0_deg=ra0,
            dec0_deg=dec0,
            psflib_dir=a.psflib_dir,
            band_idx=0 if r["instrument"] == "NIRCAM" else 1,
            readout_mode=r["readout_mode"],
            unit_key=r["dither_group"]
            if r["instrument"] == "NIRCAM"
            else r["visit_key"],
            model_err_frac=0.015,
            rare_event_tail=False,
            store_dtype="float32",
        )

    t0 = time.perf_counter()
    exps = [load(r) for r in train + tune]
    split_of = ["train"] * len(train) + ["tune"] * len(tune)
    recs_all = train + tune
    print(
        f"[render] loaded {len(train)} train + {len(tune)} tune exposures in {time.perf_counter() - t0:.0f}s",
        flush=True,
    )

    reg = register_exposures_xcorr(
        exps,
        ref_idx=0,
        search_radius_arcsec=3.5,
        grid_pix_arcsec=0.063,
        device=a.device,
    )
    print(
        f"[render] registered {sum(1 for r in reg if r['ok'])}/{len(reg)}", flush=True
    )

    frame = "cross-correlation only (the shifts of the fit are not known)"
    if a.fit_record and Path(a.fit_record).is_file():
        rec = json.loads(Path(a.fit_record).read_text())
        fit_shifts = rec.get("train_shifts_fit_arcsec", {})
        held = {
            str(r["name"]): r for r in rec.get("registration", {}).get("reports", [])
        }
        n_set = 0
        for e in exps:
            if e.name in fit_shifts:
                e.wcs.extra_shift_sky = tuple(float(v) for v in fit_shifts[e.name])
                n_set += 1
            elif e.name in held and held[e.name].get("ok"):
                e.wcs.extra_shift_sky = (
                    float(held[e.name]["dX_arcsec"]),
                    float(held[e.name]["dY_arcsec"]),
                )
                n_set += 1
        frame = f"the frame of the fit ({n_set} of {len(exps)} exposures placed from its record)"
    print(f"[render] placement: {frame}", flush=True)

    atoms = load_atoms(a.ckpt)
    t0_yr = float(np.mean([e.epoch_yr for e, s in zip(exps, split_of) if s == "train"]))
    cfg = Stage1Config(device=a.device, dtype="float32")
    _bind_shared_ops(exps, cfg)

    dump = set(a.dump)
    if a.dump_auto:

        def pick(split, inst, k):
            return [
                r["rootname"]
                for r, s in zip(recs_all, split_of)
                if s == split and r["instrument"] == inst
            ][:k]

        dump |= set(
            pick("train", "NIRCAM", 2)
            + pick("train", "WFC3_IR", 1)
            + pick("tune", "NIRCAM", 1)
            + pick("tune", "WFC3_IR", 1)
        )

    metrics = {
        "ckpt": a.ckpt,
        "placement": frame,
        "n_atoms": int(atoms.n_atoms),
        "n_point_atoms": int(atoms.is_point.sum()),
        "exposures": [],
    }
    for e, r, s, rg in zip(exps, recs_all, split_of, reg):
        t1 = time.perf_counter()
        mu, var = _predict_heldout_exposure(atoms, e, cfg, t0_yr)
        y = np.asarray(e.y, dtype=np.float64)
        # the level of the prediction: the model where no atom shines (atoms are non-negative)
        level = float(np.min(mu[e.mask])) if np.any(e.mask) else 0.0
        m = exposure_metrics(y, mu, var, e.mask, level)
        m.update(
            rootname=r["rootname"],
            split=s,
            instrument=r["instrument"],
            filter=r["filter"],
            shape=list(y.shape),
            registration_ok=bool(rg.get("ok", False)),
            shift_arcsec=[float(v) for v in e.wcs.extra_shift_sky],
            pix_scale_arcsec=float(e.wcs.pix_scale_arcsec),
            gain_inv=float(e.gain_inv),
            var0_level=float(e.var0_level),
            var0_median=float(np.median(e.var0[e.mask])),
            model_level=level,
            render_s=time.perf_counter() - t1,
        )
        metrics["exposures"].append(m)
        print(
            f"[render] {s:5s} {r['instrument']:8s} {r['rootname']:42s} n={m['n']:8d} chi2/N={m['red_chi2']:10.2f}"
            f" nmad={m['pull_nmad']:.2f} top0.1%={100 * m['top_0p1pct_share']:.0f}% shift={m['shift_pix_norm']:.3f}px",
            flush=True,
        )
        if r["rootname"] in dump:
            p_xy, c_det, _, f_fac = _atoms_to_detector(atoms, e, t0_yr)
            sig = np.sqrt(np.maximum(0.5 * (c_det[:, 0, 0] + c_det[:, 1, 1]), 0.0))
            np.savez_compressed(
                str(out_dir / f"{r['rootname']}.npz"),
                y=y.astype(np.float32),
                mu=mu.astype(np.float32),
                var=var.astype(np.float32),
                mask=e.mask,
                atom_xy=p_xy.astype(np.float32),
                atom_sigma_pix=sig.astype(np.float32),
                atom_is_point=atoms.is_point,
                atom_weight=(atoms.weights[:, e.band_idx] * f_fac).astype(np.float32),
                atom_birth_order=atoms.birth_order,
                atom_birth_round=(
                    atoms.birth_round
                    if atoms.birth_round is not None
                    else np.zeros(atoms.n_atoms, dtype=np.int64)
                ),
                level=np.float32(level),
            )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"[render] wrote {out_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
