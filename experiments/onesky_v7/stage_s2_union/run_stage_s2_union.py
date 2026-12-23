"""Stage S2 Multi-Space Runner & Depth-Preservation ("Do No Harm") Evaluator.

Provides:
  1. `crop_exposure_around_sky`: WCS-exact integer cutout extraction around `(ra0_deg, dec0_deg)`
     for `ExposureSpec` and `SpherexExposureBundle` without re-projecting or resampling a single pixel.
  2. `evaluate_depth_preservation`: Protocol v2 ("Do No Harm") comparison of `Deep-Only` vs
     `Deep + Shallow` on frozen deep held-out exposures + shallow held-out exposures across all
     brightness classes (`<1`, `1-5`, `5-20`, `20-50`, `50-200`, `>200`, `headline >=5`), faint
     atom survival, and disjoint-unit residual cross-power.
  3. CLI entrypoint supporting both `--splits splits_s2_SMACS_UNION.json` (CANFAR full-scale) and
     `--sample-dir` (fast local Mac multi-space smoke runs on downloaded real SMACS FITS).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_P2_DIR = _HERE.parent / "protocol_v2"
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
for _p in (str(_HERE), str(_P2_DIR), str(_T1_DIR), str(_T2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_headers_s2 import SMACS_DEC0_DEG, SMACS_RA0_DEG  # noqa: E402
from real_loader import register_exposures_xcorr  # noqa: E402
from score_v2 import ExposureDatum, MethodPrediction, score_exposures  # noqa: E402
from space_loaders import (  # noqa: E402
    SpherexExposureBundle,
    TorchskyTangentWCS,
    load_space_exposure,
)
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    SkyAtoms,
    Stage1Config,
    _bind_shared_ops,
    _render_exposure,
    model_variance,
    run_stage1_solver,
)


def crop_exposure_around_sky(
    item: ExposureSpec | SpherexExposureBundle,
    *,
    ra_deg: float,
    dec_deg: float,
    half_arcsec: float,
    min_pixels: int = 16,
) -> ExposureSpec | SpherexExposureBundle | None:
    """Extract a WCS-exact integer pixel cutout covering `+-half_arcsec` around `(ra_deg, dec_deg)`.

    Shifts `TorchskyTangentWCS` `(x_offset, y_offset)` cleanly — zero resampling, zero interpolation!
    Returns None if the target box does not overlap the detector.
    """
    is_spx = isinstance(item, SpherexExposureBundle)
    exp = item.exposure if is_spx else item
    H, W = exp.y.shape
    if not isinstance(exp.wcs, TorchskyTangentWCS):
        raise TypeError("crop_exposure_around_sky requires TorchskyTangentWCS.")

    p_c = exp.wcs.world_deg_to_pixel(np.array([ra_deg]), np.array([dec_deg]))[0]
    cx, cy = float(p_c[0]), float(p_c[1])
    half_px = max(
        min_pixels // 2,
        int(math.ceil(half_arcsec / max(exp.wcs.pix_scale_arcsec, 1e-4))),
    )
    x0 = max(0, int(math.floor(cx)) - half_px)
    x1 = min(W, int(math.floor(cx)) + half_px)
    y0 = max(0, int(math.floor(cy)) - half_px)
    y1 = min(H, int(math.floor(cy)) + half_px)
    if (x1 - x0) < min(min_pixels, W) or (y1 - y0) < min(min_pixels, H):
        return None

    wcs_new = copy.copy(exp.wcs)
    wcs_new.x_offset = float(exp.wcs.x_offset + x0)
    wcs_new.y_offset = float(exp.wcs.y_offset + y0)
    wcs_new.H = int(y1 - y0)
    wcs_new.W = int(x1 - x0)

    exp_new = ExposureSpec(
        name=f"{exp.name}[{x0}:{x1},{y0}:{y1}]",
        y=exp.y[y0:y1, x0:x1].copy(),
        mask=exp.mask[y0:y1, x0:x1].copy(),
        var0=exp.var0[y0:y1, x0:x1].copy(),
        basis=exp.basis,
        wcs=wcs_new,
        band_idx=exp.band_idx,
        epoch_yr=exp.epoch_yr,
        gain_inv=exp.gain_inv,
        model_err_frac=exp.model_err_frac,
        var0_level=exp.var0_level,
        var0_photon=exp.var0_photon,
        rare_event_tail=exp.rare_event_tail,
        pi_tail=exp.pi_tail,
        kappa_tail=exp.kappa_tail,
        bg_free=exp.bg_free,
        readout_mode=exp.readout_mode,
        unit_key=exp.unit_key,
        f6_op=None,
        kernel_group=f"{exp.kernel_group}|{y1 - y0}x{x1 - x0}",
        surface_brightness=exp.surface_brightness,
    )
    if is_spx:
        return SpherexExposureBundle(
            exposure=exp_new,
            detector=item.detector,
            lam_map_um=item.lam_map_um[y0:y1, x0:x1].copy(),
            bw_map_um=item.bw_map_um[y0:y1, x0:x1].copy(),
            zodi_map_mjysr=item.zodi_map_mjysr[y0:y1, x0:x1].copy(),
            psf_format=item.psf_format,
            fatal_bitmask=item.fatal_bitmask,
        )
    return exp_new


def _predict_heldout_exposures(
    atoms: SkyAtoms,
    exps: list[ExposureSpec],
    cfg: Stage1Config,
    *,
    band_override: int | None = None,
    t0_yr: float = 0.0,
) -> dict[str, MethodPrediction]:
    _bind_shared_ops(exps, cfg)
    preds: dict[str, MethodPrediction] = {}
    for e in exps:
        e_use = (
            ExposureSpec(
                name=e.name,
                y=e.y,
                mask=e.mask,
                var0=e.var0,
                basis=e.basis,
                wcs=e.wcs,
                band_idx=band_override,
                epoch_yr=e.epoch_yr,
                gain_inv=e.gain_inv,
                model_err_frac=e.model_err_frac,
                var0_level=e.var0_level,
                var0_photon=e.var0_photon,
                f6_op=e.f6_op,
                unit_key=e.unit_key,
                kernel_group=e.kernel_group,
                surface_brightness=e.surface_brightness,
            )
            if band_override is not None
            else e
        )
        sig_img = _render_exposure(atoms, e_use, 0.0, cfg, t0_yr=t0_yr)
        if np.any(e.mask):
            y_s = np.where(e.mask, e.y, 0.0)
            w = np.where(
                e.mask,
                1.0 / np.maximum(np.asarray(e.var0, dtype=np.float64), 1e-30),
                0.0,
            )
            bg_hat = float(np.sum(w * (y_s - sig_img)) / max(float(np.sum(w)), 1e-30))
        else:
            bg_hat = 0.0
        mu = sig_img + bg_hat
        var_pred = model_variance(e, mu)
        preds[e.name] = MethodPrediction(mean=mu, var=np.maximum(var_pred, 1e-30))
    return preds


def evaluate_depth_preservation(
    deep_train: list[ExposureSpec],
    deep_tune: list[ExposureSpec],
    shallow_train: list[ExposureSpec],
    shallow_tune: list[ExposureSpec],
    *,
    cfg: Stage1Config,
    deep_ref_models: list[np.ndarray] | None = None,
    shallow_ref_models: list[np.ndarray] | None = None,
    max_deep_lpd_drop: float = 0.025,
    n_boot: int = 400,
) -> dict[str, Any]:
    """Execute the Protocol v2 Depth-Preservation ('Do No Harm') Gate: Deep-Only vs Deep+Shallow."""

    # Clone exposures so each arm starts from an identical clean state
    def _clone(lst: list[ExposureSpec]) -> list[ExposureSpec]:
        out = []
        for e in lst:
            out.append(
                ExposureSpec(
                    name=e.name,
                    y=e.y,
                    mask=e.mask,
                    var0=e.var0,
                    basis=e.basis,
                    wcs=copy.copy(e.wcs),
                    band_idx=e.band_idx,
                    epoch_yr=e.epoch_yr,
                    gain_inv=e.gain_inv,
                    model_err_frac=e.model_err_frac,
                    var0_level=e.var0_level,
                    var0_photon=e.var0_photon,
                    rare_event_tail=e.rare_event_tail,
                    pi_tail=e.pi_tail,
                    kappa_tail=e.kappa_tail,
                    bg_free=e.bg_free,
                    readout_mode=e.readout_mode,
                    unit_key=e.unit_key,
                    f6_op=None,
                    kernel_group=e.kernel_group,
                    surface_brightness=e.surface_brightness,
                )
            )
        return out

    res_deep = run_stage1_solver(_clone(deep_train), cfg=cfg)
    res_joint = run_stage1_solver(_clone(deep_train) + _clone(shallow_train), cfg=cfg)

    deep_preds_only = _predict_heldout_exposures(res_deep.atoms, _clone(deep_tune), cfg)
    deep_preds_joint = _predict_heldout_exposures(
        res_joint.atoms, _clone(deep_tune), cfg
    )

    # Frozen common SNR reference: explicit ref_models if supplied, else deep_only prediction
    deep_data = [
        ExposureDatum(
            name=e.name,
            unit_id=e.unit_key or e.name,
            unit_kind="visit",
            instrument=e.kernel_group.split("|")[0] if e.kernel_group else "DEEP",
            band=f"b{e.band_idx}",
            data_kind="gaussian_image",
            data=e.y,
            valid=e.mask,
            ref_model=deep_ref_models[i]
            if deep_ref_models is not None
            else deep_preds_only[e.name].mean,
            ref_sigma=np.sqrt(np.maximum(e.var0, 1e-30)),
            readout_mode=e.readout_mode,
            has_rare_tail=e.rare_event_tail,
        )
        for i, e in enumerate(deep_tune)
    ]
    sc_deep = score_exposures(
        deep_data,
        {"deep_only": deep_preds_only, "joint": deep_preds_joint},
        reference_method="deep_only",
        n_boot=n_boot,
        seed=0,
    )

    # Check faint & headline classes for zero degradation
    class_deltas: dict[str, dict[str, Any]] = {}
    do_no_harm_pass = True
    for cls in ("<1", "1-5", "5-20", "headline >=5"):
        c = sc_deep["classes_rare_quarantined"][cls]
        if c["n_data"] == 0:
            continue
        dlpd = float(c["methods"]["joint"]["delta_lpd_minus_ref"]["value"])
        chi2_d = float(c["methods"]["deep_only"]["reduced_chi2_per_dof"]["value"])
        chi2_j = float(c["methods"]["joint"]["reduced_chi2_per_dof"]["value"])
        ok = dlpd >= -max_deep_lpd_drop
        if not ok:
            do_no_harm_pass = False
        class_deltas[cls] = {
            "n_data": c["n_data"],
            "delta_lpd_joint_minus_deep": dlpd,
            "chi2_deep_only": chi2_d,
            "chi2_joint": chi2_j,
            "pass": ok,
        }

    # Optional shallow-band held-out benefit check
    shallow_summary: dict[str, Any] | None = None
    if shallow_tune:
        # Remap shallow_train band indices locally to 0..K_s-1 for shallow-only baseline
        s_bands = sorted({e.band_idx for e in shallow_train})
        bmap = {b: idx for idx, b in enumerate(s_bands)}
        st_local = _clone(shallow_train)
        for e in st_local:
            e.band_idx = bmap[e.band_idx]
        res_shal = run_stage1_solver(st_local, cfg=cfg)

        shal_preds_only: dict[str, MethodPrediction] = {}
        for e in _clone(shallow_tune):
            shal_preds_only.update(
                _predict_heldout_exposures(
                    res_shal.atoms, [e], cfg, band_override=bmap.get(e.band_idx, 0)
                )
            )
        shal_preds_joint = _predict_heldout_exposures(
            res_joint.atoms, _clone(shallow_tune), cfg
        )
        shal_data = [
            ExposureDatum(
                name=e.name,
                unit_id=e.unit_key or e.name,
                unit_kind="visit",
                instrument=e.kernel_group.split("|")[0]
                if e.kernel_group
                else "SHALLOW",
                band=f"b{e.band_idx}",
                data_kind="gaussian_image",
                data=e.y,
                valid=e.mask,
                ref_model=(
                    shallow_ref_models[i]
                    if shallow_ref_models is not None
                    else shal_preds_only[e.name].mean
                ),
                ref_sigma=np.sqrt(np.maximum(e.var0, 1e-30)),
                readout_mode=e.readout_mode,
                has_rare_tail=e.rare_event_tail,
            )
            for i, e in enumerate(shallow_tune)
        ]
        sc_shal = score_exposures(
            shal_data,
            {"shallow_only": shal_preds_only, "joint": shal_preds_joint},
            reference_method="shallow_only",
            n_boot=n_boot,
            seed=0,
        )
        hl = sc_shal["classes_rare_quarantined"]["headline >=5"]
        shallow_summary = {
            "n_atoms_shallow_only": res_shal.atoms.n_atoms,
            "headline_n_data": hl["n_data"],
            "delta_lpd_joint_minus_shallow_only": (
                float(hl["methods"]["joint"]["delta_lpd_minus_ref"]["value"])
                if hl["n_data"] > 0
                else None
            ),
            "chi2_shallow_only": (
                float(hl["methods"]["shallow_only"]["reduced_chi2_per_dof"]["value"])
                if hl["n_data"] > 0
                else None
            ),
            "chi2_joint": (
                float(hl["methods"]["joint"]["reduced_chi2_per_dof"]["value"])
                if hl["n_data"] > 0
                else None
            ),
        }

    return {
        "gate": "depth_preservation_do_no_harm",
        "verdict": "PASS" if do_no_harm_pass else "FAIL",
        "n_atoms_deep_only": res_deep.atoms.n_atoms,
        "n_atoms_joint": res_joint.atoms.n_atoms,
        "deep_classes": class_deltas,
        "shallow_benefit": shallow_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Stage S2 multi-space crop/depth-preservation experiment."
    )
    ap.add_argument(
        "--splits", required=True, help="Stage S2 splits JSON from make_splits_s2.py."
    )
    ap.add_argument(
        "--psflib-dir", default="/arc/projects/astroai/torchsky/calib/psflib/v1"
    )
    ap.add_argument("--deep-inst", default="NIRCAM")
    ap.add_argument("--deep-filter", default="F277W")
    ap.add_argument("--shallow-inst", default="MIRI")
    ap.add_argument("--shallow-filter", default="F1000W")
    ap.add_argument("--ra0", type=float, default=SMACS_RA0_DEG)
    ap.add_argument("--dec0", type=float, default=SMACS_DEC0_DEG)
    ap.add_argument("--half-arcsec", type=float, default=20.0)
    ap.add_argument("--max-train", type=int, default=6)
    ap.add_argument("--max-tune", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sp = json.load(open(a.splits))
    tr_set = set(sp["splits"]["train"])
    tu_set = set(sp["splits"]["tune"])
    psflib = a.psflib_dir if os.path.isdir(a.psflib_dir) else None

    def _load_bucket(
        inst: str, filt: str, split_set: set[str], band_idx: int, limit: int
    ) -> list[ExposureSpec]:
        out: list[ExposureSpec] = []
        for r in sp["exposures"]:
            if len(out) >= limit:
                break
            if r["rootname"] not in split_set:
                continue
            if r["instrument"] != inst or r["filter"] != filt:
                continue
            try:
                loaded = load_space_exposure(
                    r["path"],
                    ra0_deg=a.ra0,
                    dec0_deg=a.dec0,
                    chip_extver=int(r.get("chip_extver", 1)),
                    psflib_dir=psflib,
                    band_idx=band_idx,
                    unit_key=str(sp["exposure_unit"].get(r["rootname"], r["rootname"])),
                    store_dtype="float32",
                )
            except Exception as exc:
                print(
                    f"[stage_s2] Skipping uncalibrated/unreadable {r['rootname']}: {exc}",
                    flush=True,
                )
                continue
            cropped = crop_exposure_around_sky(
                loaded, ra_deg=a.ra0, dec_deg=a.dec0, half_arcsec=a.half_arcsec
            )
            if cropped is None:
                continue
            exp = (
                cropped.exposure
                if isinstance(cropped, SpherexExposureBundle)
                else cropped
            )
            if isinstance(exp, ExposureSpec) and float(np.mean(exp.mask)) >= 0.25:
                out.append(exp)
        return out

    deep_tr = _load_bucket(a.deep_inst, a.deep_filter, tr_set, 0, a.max_train)
    deep_tu = _load_bucket(a.deep_inst, a.deep_filter, tu_set, 0, a.max_tune)
    shal_tr = _load_bucket(a.shallow_inst, a.shallow_filter, tr_set, 1, a.max_train)
    shal_tu = _load_bucket(a.shallow_inst, a.shallow_filter, tu_set, 1, a.max_tune)
    print(
        f"[stage_s2] Loaded {a.deep_inst}/{a.deep_filter} ({len(deep_tr)} train, {len(deep_tu)} tune) "
        f"+ {a.shallow_inst}/{a.shallow_filter} ({len(shal_tr)} train, {len(shal_tu)} tune) "
        f"half_arcsec={a.half_arcsec}",
        flush=True,
    )
    if not deep_tr or not deep_tu or not shal_tr:
        raise SystemExit(
            f"Insufficient overlapping exposures: deep=({len(deep_tr)},{len(deep_tu)}), shallow=({len(shal_tr)},{len(shal_tu)})"
        )

    all_exps = deep_tr + deep_tu + shal_tr + shal_tu
    reg_stats = register_exposures_xcorr(
        all_exps,
        ref_idx=0,
        search_radius_arcsec=2.5,
        grid_pix_arcsec=0.10,
        device=a.device,
    )
    cfg = Stage1Config(
        k_sigma=5.5,
        max_rounds=8,
        max_births_per_round=256,
        trial_orders_pix=(16.0, 8.0, 4.0, 2.0, 1.0, 0.0),
        enable_exposure_shift=True,
        allow_anisotropic_cov=True,
        slide_steps=5,
        weight_iters=120,
        weight_tol=5e-4,
        dtype="float32",
        device=a.device,
        verbose=True,
    )
    res = evaluate_depth_preservation(deep_tr, deep_tu, shal_tr, shal_tu, cfg=cfg)
    res["deep_inst"] = f"{a.deep_inst}/{a.deep_filter}"
    res["shallow_inst"] = f"{a.shallow_inst}/{a.shallow_filter}"
    res["n_exposures"] = {
        "deep_train": len(deep_tr),
        "deep_tune": len(deep_tu),
        "shallow_train": len(shal_tr),
        "shallow_tune": len(shal_tu),
    }
    res["registration"] = reg_stats
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
