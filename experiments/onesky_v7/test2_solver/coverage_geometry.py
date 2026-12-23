"""Coverage of the two-camera geometry fit over independent noise draws.

The small synthetic coverage study of CROSS_INSTRUMENT_OPERATOR.md section 6
on the fixture of test_fit_geometry.py (two cameras, six training visits,
affine camera B, a moving variable, a faint companion and two extended
sources, independently integrated truth). Each draw adds fresh Gaussian noise
to every training pixel and refits sky positions, fluxes, pedestals and the
camera-B affine. One scalar per science family is preassigned, plus one joint
region:

* astrometry: companion-primary separation |r5 - r4| in mas
* photometry: companion-to-primary flux ratio f5 / f4
* extended: extended-source flux relative to an anchor, f7 / f0
* calibration: the 6-vector (translation, affine - I) of camera B, chi2(6)

Standardized errors use the Gauss-Newton joint covariance and the delta
method at the fitted values. Coverage counts at 68.27 % and 95 % carry exact
Clopper-Pearson 95 % intervals. Failed fits count as missed intervals; the
conditional counts over converged fits are reported too.

    pixi run -e test -- python experiments/onesky_v7/test2_solver/coverage_geometry.py \\
        --draws 256 --workers 2 --out /tmp/coverage.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

FAMILIES = ("astrometry_mas", "photometry_ratio", "extended_ratio")
CATASTROPHIC_Z = 5.0


def _contrasts(fit, order):
    """Scalars and their gradients in covariance order, at the fitted values."""
    index = {label: i for i, label in enumerate(order)}
    positions = fit.sky.position.numpy()
    flux = fit.photometry.coefficients.numpy()
    out = {}
    delta = positions[5] - positions[4]
    separation = float(np.hypot(*delta))
    grad = np.zeros(len(order))
    for axis, name in enumerate("xy"):
        grad[index[f"position[5].{name}_arcsec"]] = delta[axis] / separation
        grad[index[f"position[4].{name}_arcsec"]] = -delta[axis] / separation
    out["astrometry_mas"] = (1e3 * separation, 1e3 * grad)
    for name, (top, bottom) in (
        ("photometry_ratio", (5, 4)),
        ("extended_ratio", (7, 0)),
    ):
        grad = np.zeros(len(order))
        grad[index[f"flux[{top}]"]] = 1 / flux[bottom]
        grad[index[f"flux[{bottom}]"]] = -flux[top] / flux[bottom] ** 2
        out[name] = (float(flux[top] / flux[bottom]), grad)
    return out


def _truth(atoms, flux):
    delta = atoms.pos_sky[5] - atoms.pos_sky[4]
    return {
        "astrometry_mas": 1e3 * float(np.hypot(*delta)),
        "photometry_ratio": float(flux[5] / flux[4]),
        "extended_ratio": float(flux[7] / flux[0]),
    }


def run_draw(seed_state: list[int]) -> dict:
    import torch

    torch.set_num_threads(1)
    from fit_geometry import fit_geometry
    from test_fit_geometry import (
        CAMERA_AFFINE,
        CAMERA_SHIFT,
        IDENTITY,
        TRUE_FLUX,
        _fixture,
        _training,
    )

    atoms, sky, visits, _ = _fixture()
    rng = np.random.default_rng(np.random.SeedSequence(seed_state))
    training = []
    for visit in _training(visits):
        exposure = visit.exposure
        image = exposure.y + rng.normal(size=exposure.y.shape) * np.sqrt(exposure.var0)
        training.append(replace(visit, exposure=replace(exposure, y=image)))
    start = time.perf_counter()
    record: dict = {"seed": seed_state}
    try:
        fit = fit_geometry(sky, training, reference="a", mode="affine")
    except (RuntimeError, ValueError) as error:  # counted as missed intervals
        record.update(
            failed=True, reason=str(error), wall_s=time.perf_counter() - start
        )
        return record
    record["wall_s"] = time.perf_counter() - start
    if fit.joint_covariance is None:
        record.update(failed=True, reason="rank-deficient joint covariance")
        return record
    covariance = fit.joint_covariance.numpy()
    truth = _truth(atoms, TRUE_FLUX)
    record["failed"] = False
    for name, (value, grad) in _contrasts(fit, fit.covariance_order).items():
        sd = math.sqrt(float(grad @ covariance @ grad))
        record[name] = {
            "value": value,
            "truth": truth[name],
            "sd": sd,
            "z": (value - truth[name]) / sd,
        }
    camera = np.concatenate(
        [fit.translations["b"].numpy(), (fit.affine["b"].numpy() - IDENTITY).ravel()]
    )
    truth_camera = np.concatenate([CAMERA_SHIFT, (CAMERA_AFFINE - IDENTITY).ravel()])
    error = camera - truth_camera
    block = covariance[-6:, -6:]
    record["calibration"] = {
        "chi2": float(error @ np.linalg.solve(block, error)),
        "z": (error / np.sqrt(np.diag(block))).tolist(),
    }
    return record


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    from scipy.stats import beta

    alpha = 1 - level
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


def summarize(records: list[dict]) -> dict:
    from scipy.stats import chi2, norm

    n = len(records)
    ok = [r for r in records if not r["failed"]]
    summary: dict = {"draws": n, "failed": n - len(ok)}
    levels = {"68": norm.ppf(0.5 + 0.6827 / 2), "95": norm.ppf(0.975)}
    for name in FAMILIES:
        z = np.array([r[name]["z"] for r in ok])
        entry = {
            "signed_bias_z": float(z.mean()),
            "bias_se": float(z.std(ddof=1) / math.sqrt(len(z))),
            "rms_z": float(np.sqrt(np.mean(z**2))),
            "catastrophic": int(np.sum(np.abs(z) > CATASTROPHIC_Z)) + (n - len(ok)),
            "median_sd": float(np.median([r[name]["sd"] for r in ok])),
            "rms_error": float(
                np.sqrt(
                    np.mean([(r[name]["value"] - r[name]["truth"]) ** 2 for r in ok])
                )
            ),
        }
        for label, cut in levels.items():
            k = int(np.sum(np.abs(z) <= cut))
            entry[f"cover_{label}"] = {
                "count": k,
                "of": n,
                "interval": clopper_pearson(k, n),
                "conditional": [k, len(ok)],
            }
        summary[name] = entry
    distance = np.array([r["calibration"]["chi2"] for r in ok])
    calib = {
        "rms_z": np.sqrt(
            np.mean(np.square([r["calibration"]["z"] for r in ok]), axis=0)
        ).tolist()
    }
    for label, q in (("68", 0.6827), ("95", 0.95)):
        k = int(np.sum(distance <= chi2.ppf(q, df=6)))
        calib[f"cover_{label}"] = {
            "count": k,
            "of": n,
            "interval": clopper_pearson(k, n),
            "conditional": [k, len(ok)],
        }
    summary["calibration_region"] = calib
    summary["median_fit_s"] = float(np.median([r["wall_s"] for r in records]))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--draws", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    seeds = [
        list(s.generate_state(4))
        for s in np.random.SeedSequence(args.seed).spawn(args.draws)
    ]
    seeds = [[int(v) for v in s] for s in seeds]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_draw, seeds))
    summary = summarize(records)
    summary["seed"] = args.seed
    summary["wall_s"] = time.perf_counter() - start
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(
            json.dumps({"summary": summary, "records": records}, indent=1)
        )


if __name__ == "__main__":
    main()
