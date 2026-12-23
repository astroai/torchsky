"""CLI revision of the frozen ACS engineering fit; installed subject only.

The 2026-10-18 first real results were produced by the separately preserved
frozen runner. This CLI revision has its own recorded source identity.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy import linalg, ndimage, optimize, special
import torch
import torchfits
import torchsky
from torchsky.map.operators import epsf


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(value):
    value = np.ascontiguousarray(value)
    return {
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "sha256_c_order_bytes": hashlib.sha256(value.tobytes()).hexdigest(),
    }


def dump(output_dir, name, value):
    (output_dir / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def coordinates(shape, origin):
    y, x = np.indices(shape)
    return np.stack((x + origin[0], y + origin[1]), axis=-1).astype(np.float64)


def masks(data, err, dq, xy):
    keep = (dq == 0) & np.isfinite(data) & np.isfinite(err) & (err > 0)
    fold = (xy[..., 0].astype(np.int64) + 2 * xy[..., 1].astype(np.int64)) % 5 != 0
    return keep, keep & fold, keep & ~fold


def proposals(data, err, dq, origin):
    xy = coordinates(data.shape, origin)
    _, train, _ = masks(data, err, dq, xy)
    weight = np.zeros_like(data)
    weight[train] = 1 / err[train] ** 2
    background = np.sum(weight[train] * data[train]) / weight[train].sum()
    offsets = torch.tensor(coordinates((9, 9), (-4, -4)))
    kernel = epsf.GaussianPixelResponse(torch.tensor(1.0))(offsets).numpy()
    centered = np.zeros_like(data)
    centered[train] = weight[train] * (data[train] - background)
    numerator = ndimage.correlate(centered, kernel, mode="constant", cval=0)
    denom2 = ndimage.correlate(weight, kernel**2, mode="constant", cval=0)
    score = np.full_like(data, -np.inf)
    np.divide(numerator, np.sqrt(denom2), out=score, where=denom2 > 0)
    footprint = np.ones((25, 25), dtype=bool)
    footprint[12, 12] = False
    other_max = ndimage.maximum_filter(
        score, footprint=footprint, mode="constant", cval=-np.inf
    )
    local = np.isfinite(score) & (score > other_max)
    local[:10] = local[-10:] = False
    local[:, :10] = local[:, -10:] = False
    yy, xx = np.nonzero(local)
    order = np.lexsort((xx, yy, -score[yy, xx]))[:6]
    rows = [
        {
            "rank": i + 1,
            "peak_xy": [int(xx[j] + origin[0]), int(yy[j] + origin[1])],
            "proposal_score": float(score[yy[j], xx[j]]),
        }
        for i, j in enumerate(order)
    ]
    return rows, float(background), int(train.sum())


def fit_stamp(data, err, dq, xy, peak):
    keep, train, audit = masks(data, err, dq, xy)
    offsets = xy - np.array(peak)
    basis = np.concatenate((np.ones((*data.shape, 1)), offsets), axis=-1)
    variance = err**2
    stamp = epsf.NativePixelStamp(
        torch.tensor(data),
        torch.tensor(variance),
        torch.tensor(xy),
        torch.tensor(train),
    )
    bt = torch.tensor(basis)
    ntrain = int(train.sum())
    initial = np.r_[peak, 0.0, 0.0].astype(np.float64)
    bounds = [(peak[0] - 2, peak[0] + 2), (peak[1] - 2, peak[1] + 2)] + [
        (np.log(0.3), np.log(5.0))
    ] * 2

    def evaluate(parameters):
        p = torch.tensor(parameters, requires_grad=True)
        fit = epsf.profile_native_star(
            stamp, epsf.GaussianPixelResponse(p[2:].exp()), p[:2], background_basis=bt
        )
        objective = 0.5 * fit.chi2 / ntrain
        (gradient,) = torch.autograd.grad(objective, p)
        return float(objective.detach()), gradient.detach().numpy()

    result = optimize.minimize(
        evaluate,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 200, "maxls": 30, "gtol": 1e-7, "ftol": 1e-12},
    )
    objective, gradient = evaluate(result.x)
    p = torch.tensor(result.x)
    response = epsf.GaussianPixelResponse(p[2:].exp())
    fit = epsf.profile_native_star(stamp, response, p[:2], background_basis=bt)
    prediction = fit.prediction.detach().numpy()
    profile = response(torch.tensor(xy) - p[:2]).detach().numpy()
    coefficient = np.r_[
        float(fit.flux.detach()), fit.background_coefficients.detach().numpy()
    ]
    whitened_bg = basis[train] / err[train, None]
    baseline_coeff = linalg.lstsq(whitened_bg, data[train] / err[train])[0]
    baseline = basis @ baseline_coeff

    def metrics(model, selection):
        residual = data[selection] - model[selection]
        standardized = residual / err[selection]
        return {
            "count": int(selection.sum()),
            "chi2": float(np.sum(standardized**2)),
            "residual_mean_electrons": float(residual.mean()),
            "residual_rms_electrons": float(np.sqrt(np.mean(residual**2))),
            "standardized_residual_mean": float(standardized.mean()),
            "standardized_residual_rms": float(np.sqrt(np.mean(standardized**2))),
        }

    delta = xy - result.x[:2]
    sigma = np.exp(result.x[2:])
    reference_response = np.prod(
        special.ndtr((delta + 0.5) / sigma) - special.ndtr((delta - 0.5) / sigma),
        axis=-1,
    )
    response_error = float(np.max(np.abs(reference_response - profile)))
    np.testing.assert_allclose(profile, reference_response, rtol=0, atol=2e-15)
    design = np.concatenate((reference_response[..., None], basis), axis=-1)
    reference_coeff = linalg.lstsq(
        design[train] / err[train, None], data[train] / err[train]
    )[0]
    np.testing.assert_allclose(coefficient, reference_coeff, rtol=1e-9, atol=1e-7)
    bound_hits = [
        {
            "parameter": ["centroid_x", "centroid_y", "log_sigma_x", "log_sigma_y"][i],
            "side": side,
        }
        for i, (lo, hi) in enumerate(bounds)
        for side, value in [("lower", lo), ("upper", hi)]
        if abs(result.x[i] - value) <= 1e-8
    ]
    report = {
        "centroid_xy": result.x[:2].tolist(),
        "sigma_xy_pixels": sigma.tolist(),
        "flux_electrons": coefficient[0],
        "affine_background_electrons": coefficient[1:].tolist(),
        "background_basis": "[1, global_x-peak_x, global_y-peak_y]",
        "linear_conditional_covariance": fit.conditional_covariance.detach()
        .numpy()
        .tolist(),
        "conditional_covariance_limit": "known diagonal ERR^2 conditional on final shape/centroid; excludes nonlinear, selection, calibration and CTE correlations",
        "retained_response": float(fit.retained_response.detach()),
        "training_valid_response": float(fit.valid_response.detach()),
        "optimizer": {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "iterations": int(result.nit),
            "evaluations": int(result.nfev),
            "objective": objective,
            "actual_gradient": gradient.tolist(),
            "actual_gradient_inf_norm": float(np.max(np.abs(gradient))),
            "bounds": bounds,
            "bound_hits": bound_hits,
            "parameters": result.x.tolist(),
        },
        "masked_count": int((~keep).sum()),
        "train": metrics(prediction, train),
        "audit": metrics(prediction, audit),
        "baseline_background_coefficients": baseline_coeff.tolist(),
        "baseline_train": metrics(baseline, train),
        "baseline_audit": metrics(baseline, audit),
        "independent_parity": {
            "response_max_absolute_error": response_error,
            "linear_max_absolute_error": float(
                np.max(np.abs(reference_coeff - coefficient))
            ),
        },
    }
    report["audit_chi2_improvement_over_background_only"] = (
        report["baseline_audit"]["chi2"] - report["audit"]["chi2"]
    )
    arrays = {
        "data_electrons": data,
        "err_electrons": err,
        "dq": dq,
        "pixel_xy": xy,
        "model_electrons": prediction,
        "residual_electrons": data - prediction,
        "standardized_residual": np.divide(
            data - prediction, err, out=np.full_like(data, np.nan), where=err > 0
        ),
        "background_only_model_electrons": baseline,
        "response": profile,
        "engineering_keep": keep,
        "train_mask": train,
        "audit_mask": audit,
    }
    report["array_hashes"] = {k: array_hash(v) for k, v in arrays.items()}
    return report, arrays


def selftest(output_dir):
    xy = coordinates((61, 61), (1980, 1280))
    peak = [2010, 1310]
    centroid = np.array(peak) + [0.23, -0.31]
    sigma = np.array([1.17, 0.86])
    delta = xy - centroid
    independent_profile = np.prod(
        special.ndtr((delta + 0.5) / sigma) - special.ndtr((delta - 0.5) / sigma),
        axis=-1,
    )
    data = (
        5000 * independent_profile
        + 8
        + 0.02 * (xy[..., 0] - peak[0])
        - 0.03 * (xy[..., 1] - peak[1])
    )
    err = np.full_like(data, 2.0)
    dq = np.zeros_like(data, dtype=np.int16)
    candidates, _, _ = proposals(data, err, dq, (1980, 1280))
    assert candidates[0]["peak_xy"] == peak
    cut = np.s_[20:41, 20:41]
    report, _ = fit_stamp(data[cut], err[cut], dq[cut], xy[cut], peak)
    assert report["optimizer"]["success"], report["optimizer"]
    np.testing.assert_allclose(report["centroid_xy"], centroid, rtol=0, atol=1e-5)
    np.testing.assert_allclose(report["sigma_xy_pixels"], sigma, rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        [report["flux_electrons"], *report["affine_background_electrons"]],
        [5000, 8, 0.02, -0.03],
        rtol=0,
        atol=0.001,
    )
    _, _, audit = masks(data, err, dq, xy)
    changed = data.copy()
    changed[audit] += (
        100000 + np.random.default_rng(729).normal(size=audit.sum()) * 10000
    )
    changed_candidates, _, _ = proposals(changed, err, dq, (1980, 1280))
    assert candidates == changed_candidates, "audit perturbation changed proposals"
    changed_report, _ = fit_stamp(changed[cut], err[cut], dq[cut], xy[cut], peak)
    for key in [
        "centroid_xy",
        "sigma_xy_pixels",
        "flux_electrons",
        "affine_background_electrons",
        "optimizer",
    ]:
        assert report[key] == changed_report[key], f"audit perturbation changed {key}"
    value = {
        "passed": True,
        "recovery": report,
        "audit_perturbation_invariant": True,
        "proposal_rows": candidates,
        "generated_by": "independent scipy.special.ndtr pixel integral",
    }
    dump(output_dir, "selftest.json", value)
    return {"passed": True, "audit_perturbation_invariant": True}


def subject_identity(protocol_path):
    core = Path(inspect.getfile(epsf)).resolve()
    repo = Path(
        subprocess.check_output(
            ["git", "-C", str(core.parent), "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    status = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    )
    return {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "torchsky_path": torchsky.__file__,
        "torchsky_version": importlib.metadata.version("torchsky"),
        "torchfits_path": torchfits.__file__,
        "torchfits_version": importlib.metadata.version("torchfits"),
        "torch_version": torch.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "matplotlib_version": importlib.metadata.version("matplotlib"),
        "core_epsf_path": str(core),
        "core_epsf_sha256": file_hash(core),
        "source_repo": str(repo),
        "source_head": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_dirty": bool(status.strip()),
        "source_git_status": status,
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": file_hash(__file__),
        "protocol_path": str(protocol_path),
        "protocol_sha256": file_hash(protocol_path),
        "runner_revision": "CLI revision; not the frozen source that produced the first real pass",
        "pixi_manifest_sha256": file_hash(repo / "pixi.toml"),
        "pixi_lock_sha256": file_hash(repo / "pixi.lock"),
        "cpu_threads": torch.get_num_threads(),
        "dtype": "float64",
        "device": "cpu",
    }


def montage(output_dir, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(rows),
        3,
        figsize=(12, 3.4 * len(rows)),
        squeeze=False,
        constrained_layout=True,
    )
    electrons_cmap = plt.get_cmap("viridis").copy()
    electrons_cmap.set_bad("0.6")
    residual_cmap = plt.get_cmap("RdBu_r").copy()
    residual_cmap.set_bad("0.6")
    for index, row in enumerate(rows):
        if "failure" in row:
            for ax in axes[index]:
                ax.text(0.05, 0.5, f"rank {row['rank']}: {row['failure']}", wrap=True)
                ax.set_axis_off()
            continue
        with np.load(output_dir / row["arrays_file"]) as arrays:
            keep = arrays["engineering_keep"]
            xy = arrays["pixel_xy"]
            data, model = arrays["data_electrons"], arrays["model_electrons"]
            vmin, vmax = np.nanmin(data[keep]), np.nanmax(data[keep])
            extent = [
                xy[0, 0, 0] - 0.5,
                xy[0, -1, 0] + 0.5,
                xy[0, 0, 1] - 0.5,
                xy[-1, 0, 1] + 0.5,
            ]
            residual = arrays["standardized_residual"]
            residual_limit = max(1.0, float(np.max(np.abs(residual[keep]))))
            for col, values in enumerate([data, model, residual]):
                ax = axes[index, col]
                im = ax.imshow(
                    np.ma.array(values, mask=~keep),
                    origin="lower",
                    extent=extent,
                    cmap=electrons_cmap if col < 2 else residual_cmap,
                    vmin=vmin if col < 2 else -residual_limit,
                    vmax=vmax if col < 2 else residual_limit,
                )
                ax.set_title(
                    f"rank {row['rank']} "
                    + [
                        "SCI (electrons)",
                        "Gaussian + affine (electrons)",
                        "residual / ERR (dimensionless)",
                    ][col]
                )
                ax.set_xlabel("detector x (zero-based pixel)")
                ax.set_ylabel("detector y (zero-based pixel)")
                fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(
        "ACS engineering compact candidates: native SCI/ERR/DQ EXTVER=2; DQ!=0 gray\ntraining fold only fit; unconfirmed source identities; Gaussian response uncalibrated"
    )
    fig.savefig(output_dir / "montage.png", dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh output directory for this invocation.",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path(__file__)
        .resolve()
        .with_name("first_acs_native_fit_protocol_2026-10-18.json"),
        help="Frozen dated engineering protocol JSON.",
    )
    parser.add_argument(
        "--selftest-only",
        action="store_true",
        help="Run synthetic recovery/audit isolation without opening or hashing real FITS input.",
    )
    return parser.parse_args(argv)


def load_validated_protocol(protocol_path):
    """Accept the fixed dated recipe, with only the real input path relocated."""
    default_path = (
        Path(__file__)
        .resolve()
        .with_name("first_acs_native_fit_protocol_2026-10-18.json")
    )
    frozen = json.loads(default_path.read_text())
    protocol = json.loads(protocol_path.read_text())

    def differences(actual, expected, path=()):
        if path == ("input", "path"):
            return []
        if type(actual) is not type(expected):
            return [".".join(path) or "<root>"]
        if isinstance(expected, dict) and isinstance(actual, dict):
            changed = []
            for key in sorted(actual.keys() | expected.keys()):
                field = (*path, key)
                if key not in actual or key not in expected:
                    changed.append(".".join(field))
                else:
                    changed.extend(differences(actual[key], expected[key], field))
            return changed
        if isinstance(expected, list):
            if len(actual) != len(expected):
                return [".".join(path)]
            return [
                field
                for i, (a, e) in enumerate(zip(actual, expected, strict=True))
                for field in differences(a, e, (*path, str(i)))
            ]
        return [] if actual == expected else [".".join(path) or "<root>"]

    changed = differences(protocol, frozen)
    if changed:
        raise ValueError(
            "Unsupported protocol modifications: "
            + ", ".join(changed)
            + "; only input.path relocation is supported by this fixed recipe."
        )
    if not isinstance(protocol["input"]["path"], str) or not protocol["input"]["path"]:
        raise ValueError("Protocol input.path must be a nonempty path string.")
    return protocol


def main(argv=None):
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    protocol = load_validated_protocol(protocol_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise RuntimeError(
            "Output directory must be empty; preserve previous invocation artifacts"
        )
    os.environ["MPLCONFIGDIR"] = str(output_dir / "mplconfig")
    os.environ["PYTHONNOUSERSITE"] = "1"
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    started = datetime.now(timezone.utc).isoformat()
    identity = subject_identity(protocol_path)
    identity["output_dir"] = str(output_dir)
    identity["execution_mode"] = (
        "selftest-only" if args.selftest_only else "real-engineering-pass"
    )
    dump(output_dir, "subject.json", identity)
    synthetic = selftest(output_dir)
    if args.selftest_only:
        print(
            json.dumps(
                {
                    "selftest": synthetic,
                    "output_dir": str(output_dir),
                    "real_input_accessed": False,
                    "training_ready": False,
                },
                indent=2,
            )
        )
        return
    source = Path(protocol["input"]["path"])
    assert source.stat().st_size == protocol["input"]["bytes"]
    assert file_hash(source) == protocol["input"]["sha256"]
    dump(
        output_dir,
        "real_attempt_started.json",
        {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": identity["protocol_sha256"],
            "runner_sha256": identity["runner_sha256"],
        },
    )
    inventory = []
    selected = {}
    with torchfits.open(str(source)) as hdus:
        for i in range(len(hdus)):
            header = dict(hdus[i].header)
            row = {
                "ordinal": i,
                "EXTNAME": header.get("EXTNAME"),
                "EXTVER": header.get("EXTVER"),
                "CCDCHIP": header.get("CCDCHIP"),
                "BUNIT": header.get("BUNIT"),
                "NAXIS1": header.get("NAXIS1"),
                "NAXIS2": header.get("NAXIS2"),
            }
            inventory.append(row)
            if str(header.get("EXTVER")) == "2" and header.get("EXTNAME") in [
                "SCI",
                "ERR",
                "DQ",
            ]:
                assert header["EXTNAME"] not in selected, "duplicate extension identity"
                selected[header["EXTNAME"]] = row
    assert set(selected) == {"SCI", "ERR", "DQ"}
    assert str(selected["SCI"]["CCDCHIP"]) == "1"
    assert str(selected["SCI"]["BUNIT"]).strip().upper() == "ELECTRONS"
    x1, y1, x2, y2 = protocol["roi_xy_halfopen"]
    roi = {
        name: torchfits.read_subset(str(source), row["ordinal"], x1, y1, x2, y2)
        .numpy()
        .copy()
        for name, row in selected.items()
    }
    assert all(value.shape == (512, 512) for value in roi.values())
    data, err, dq = (
        roi["SCI"].astype(np.float64),
        roi["ERR"].astype(np.float64),
        roi["DQ"],
    )
    np.savez_compressed(output_dir / "roi.npz", **roi)
    candidates, background, train_count = proposals(data, err, dq, (x1, y1))
    dump(
        output_dir,
        "frozen_candidates.json",
        {
            "candidates": candidates,
            "weighted_flat_background_electrons": background,
            "training_count": train_count,
            "protocol_sha256": identity["protocol_sha256"],
        },
    )
    rows = []
    for candidate in candidates:
        row = dict(candidate)
        px, py = candidate["peak_xy"]
        ys, xs = slice(py - y1 - 10, py - y1 + 11), slice(px - x1 - 10, px - x1 + 11)
        try:
            result, arrays = fit_stamp(
                data[ys, xs],
                err[ys, xs],
                dq[ys, xs],
                coordinates((21, 21), (px - 10, py - 10)),
                (px, py),
            )
            name = f"candidate_{row['rank']:02d}.npz"
            np.savez_compressed(output_dir / name, **arrays)
            row.update(result)
            row["arrays_file"] = name
        except Exception as exc:
            row["failure"] = f"{type(exc).__name__}: {exc}"
            row["traceback"] = traceback.format_exc()
            np.savez_compressed(
                output_dir / f"candidate_{row['rank']:02d}_failed_data.npz",
                data_electrons=data[ys, xs],
                err_electrons=err[ys, xs],
                dq=dq[ys, xs],
            )
        dump(output_dir, f"candidate_{row['rank']:02d}.json", row)
        rows.append(row)
    report = {
        "protocol_id": protocol["protocol_id"],
        "training_ready": False,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "subject": identity,
        "selftest": synthetic,
        "input": protocol["input"],
        "roi_xy_halfopen": protocol["roi_xy_halfopen"],
        "inventory": inventory,
        "selected": selected,
        "roi_array_hashes": {k: array_hash(v) for k, v in roi.items()},
        "roi_training_count": train_count,
        "proposal_background_electrons": background,
        "candidate_count": len(rows),
        "candidates": rows,
        "limits": protocol["limits"],
    }
    dump(output_dir, "real_result.json", report)
    montage(output_dir, rows)
    products = {
        p.name: {"bytes": p.stat().st_size, "sha256": file_hash(p)}
        for p in output_dir.iterdir()
        if p.is_file() and p.name != "products.json"
    }
    dump(output_dir, "products.json", products)
    print(
        json.dumps(
            {
                "candidate_count": len(rows),
                "training_ready": False,
                "rows": [
                    {
                        k: row.get(k)
                        for k in [
                            "rank",
                            "peak_xy",
                            "flux_electrons",
                            "sigma_xy_pixels",
                            "audit_chi2_improvement_over_background_only",
                            "failure",
                        ]
                    }
                    for row in rows
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
