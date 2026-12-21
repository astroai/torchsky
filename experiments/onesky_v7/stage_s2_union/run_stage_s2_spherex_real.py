"""Stage S2 Real-Data Runner: Joint JWST Broadband + Real SPHEREx Level-2 LVF Spectral Deblending.

Executes a strictly out-of-sample real multi-instrument spectral benchmark on SMACS 0723 using
`splits_s2_SMACS_UNION.json`:
  1. Loads WCS-exact core cutouts (`+-half_arcsec`) of sharp JWST NIRCam (`F090W, F150W, F277W, F444W`)
     and MIRI (`F1000W`) `train` exposures (strictly holding out UNSEEN `F200W` `tune` exposures!).
  2. Runs Stage One (`run_stage1_solver`) on sharp JWST to pin exact sub-pixel positions & elliptical
     shapes of the brightest SMACS core galaxies and stars (no catalogue prior!).
  3. Loads real SPHEREx Level-2 LVF cutouts (`train` and held-out `tune`, spanning D1-D6 `0.75-5.0 um`)
     with their official bundled QR2/QR3 ePSFs and exact per-pixel `WCS-WAVE` wavelength maps, masking
     each SPHEREx cutout to the interior JWST-pinned box so unmodelled outskirts never bias `bg_e`.
  4. Runs `fit_joint_broadband_and_spherex_lvf` jointly across JWST broadband + spatially-varying SPHEREx
     LVF exposures to infer `(z_n, tau_n, w_{nk} >= 0)` per pinned SMACS source.
  5. Evaluates strictly out-of-sample on:
     - Held-out real SPHEREx LVF `tune` exposures (reduced chi^2/N & pull NMAD vs constant-bg null)
     - Held-out UNSEEN JWST NIRCam `F200W` `tune` exposures (zero `F200W` training data!)
     - Recovered redshift distribution (checking cluster member recovery near z_SMACS = 0.390).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_P2_DIR = _HERE.parent / "protocol_v2"
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
_T3_DIR = _HERE.parent / "test3_spectra"
for _p in (str(_HERE), str(_P2_DIR), str(_T1_DIR), str(_T2_DIR), str(_T3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_headers_s2 import SMACS_DEC0_DEG, SMACS_RA0_DEG  # noqa: E402
from real_loader import register_exposures_xcorr  # noqa: E402
from run_stage_s2_union import crop_exposure_around_sky  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402,F401
from space_loaders import SpherexExposureBundle, load_space_exposure  # noqa: E402
from spherex_joint_operator import (  # noqa: E402
    fit_joint_broadband_and_spherex_lvf,
    make_shared_ln_lambda_grid,
    predict_exposure_from_spectral_fit,
)
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    SkyAtoms,
    Stage1Config,
    run_stage1_solver,
)


def mask_exposure_to_sky_box(exp: ExposureSpec, half_arcsec: float) -> ExposureSpec:
    """Restrict `exp.mask` strictly to pixels whose sky centers fall inside `|x|, |y| <= half_arcsec`."""
    H, W = exp.y.shape
    yy, xx = np.mgrid[0:H, 0:W]
    sky = exp.wcs.pixel_to_sky(
        np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float64)
    )
    inside = (
        (np.abs(sky[:, 0]) <= half_arcsec) & (np.abs(sky[:, 1]) <= half_arcsec)
    ).reshape(H, W)
    exp.mask = exp.mask & inside
    return exp


def select_top_flux_atoms(atoms: SkyAtoms, max_atoms: int) -> SkyAtoms:
    """Keep the `max_atoms` brightest atoms (by summed multi-band flux) for compact spectral deblending."""
    if atoms.n_atoms <= max_atoms:
        return atoms.copy()
    score = np.sum(np.maximum(atoms.weights, 0.0), axis=1)
    idx = np.argsort(-score)[:max_atoms]
    return SkyAtoms(
        pos_sky=atoms.pos_sky[idx].copy(),
        vel_sky=atoms.vel_sky[idx].copy(),
        cov_sky=atoms.cov_sky[idx].copy(),
        is_point=atoms.is_point[idx].copy(),
        weights=atoms.weights[idx].copy(),
        birth_order=atoms.birth_order[idx].copy(),
        active_mask=None
        if atoms.active_mask is None
        else atoms.active_mask[idx].copy(),
    )


def load_s2_spherex_inputs(
    sp: dict[str, Any],
    *,
    ra0: float,
    dec0: float,
    half_arcsec: float,
    psflib: str | None,
    bb_margin_arcsec: float = 0.0,
    max_bb_per_filter: int,
    max_spx_per_det: int,
    max_spx_tune_per_det: int,
) -> tuple[
    list[tuple[ExposureSpec, str]],
    list[ExposureSpec],
    list[ExposureSpec],
    list[SpherexExposureBundle],
    list[SpherexExposureBundle],
]:
    """Load the SMACS core cutouts of one split file: JWST/MIRI train broadband (with filter names), the same
    as Stage-One inputs, unseen F200W tune, SPHEREx LVF train and tune (masked to the JWST-pinned box).

    `bb_margin_arcsec` widens the broadband cutouts beyond the scored box, so Stage One also pins the sources
    just outside it whose light reaches the box's SPHEREx pixels; the SPHEREx masks keep `half_arcsec`."""
    tr_set = set(sp["splits"]["train"])
    tu_set = set(sp["splits"]["tune"])
    obs_bb_specs = [
        ("NIRCAM", "F090W"),
        ("NIRCAM", "F150W"),
        ("NIRCAM", "F277W"),
        ("NIRCAM", "F444W"),
        ("MIRI", "F1000W"),
    ]
    held_bb_spec = ("NIRCAM", "F200W")

    def _load_bb(
        inst: str, filt: str, split_s: set[str], bidx: int, limit: int
    ) -> list[ExposureSpec]:
        out: list[ExposureSpec] = []
        for r in sp["exposures"]:
            if len(out) >= limit:
                break
            if (
                r["rootname"] not in split_s
                or r["instrument"] != inst
                or r["filter"] != filt
            ):
                continue
            loaded = load_space_exposure(
                r["path"],
                ra0_deg=ra0,
                dec0_deg=dec0,
                chip_extver=int(r.get("chip_extver", 1)),
                psflib_dir=psflib,
                band_idx=bidx,
                unit_key=str(sp["exposure_unit"].get(r["rootname"], r["rootname"])),
                store_dtype="float32",
            )
            cropped = crop_exposure_around_sky(
                loaded,
                ra_deg=ra0,
                dec_deg=dec0,
                half_arcsec=half_arcsec + bb_margin_arcsec,
            )
            if (
                isinstance(cropped, ExposureSpec)
                and float(np.mean(cropped.mask)) >= 0.40
            ):
                out.append(cropped)
        return out

    bb_train: list[tuple[ExposureSpec, str]] = []
    stage1_exps: list[ExposureSpec] = []
    for fi, (inst, filt) in enumerate(obs_bb_specs):
        loaded_f = _load_bb(inst, filt, tr_set, fi, max_bb_per_filter)
        for e in loaded_f:
            bb_train.append((e, filt))
            stage1_exps.append(e)
    bb_held_f200 = _load_bb(held_bb_spec[0], held_bb_spec[1], tu_set, 0, 3)

    # Load real SPHEREx LVF cutouts across all 6 detectors (D1..D6: 0.75-5.0 um)
    def _load_spx(split_s: set[str], per_det: int) -> list[SpherexExposureBundle]:
        out: list[SpherexExposureBundle] = []
        counts: dict[str, int] = {}
        for r in sp["exposures"]:
            if r["rootname"] not in split_s or r["instrument"] != "SPHEREX":
                continue
            f = str(r["filter"])
            if counts.get(f, 0) >= per_det:
                continue
            loaded = load_space_exposure(
                r["path"],
                ra0_deg=ra0,
                dec0_deg=dec0,
                band_idx=0,
                unit_key=str(sp["exposure_unit"].get(r["rootname"], r["rootname"])),
                store_dtype="float32",
            )
            if not isinstance(loaded, SpherexExposureBundle):
                continue
            # Crop to 16x16 (~+-48") for clean FFT padding, then mask strictly to JWST-pinned box!
            cropped = crop_exposure_around_sky(
                loaded,
                ra_deg=ra0,
                dec_deg=dec0,
                half_arcsec=max(48.0, half_arcsec + 24.0),
                min_pixels=12,
            )
            if not isinstance(cropped, SpherexExposureBundle):
                continue
            mask_exposure_to_sky_box(cropped.exposure, half_arcsec=half_arcsec - 1.5)
            if int(np.sum(cropped.exposure.mask)) >= 8:
                out.append(cropped)
                counts[f] = counts.get(f, 0) + 1
        return out

    spx_train = _load_spx(tr_set, max_spx_per_det)
    spx_tune = _load_spx(tu_set, max_spx_tune_per_det)
    return bb_train, stage1_exps, bb_held_f200, spx_train, spx_tune


def register_and_pin(
    stage1_exps: list[ExposureSpec],
    bb_held: list[ExposureSpec],
    *,
    max_atoms: int,
    device: str,
    max_rounds: int = 6,
    max_births_per_round: int | None = 64,
) -> tuple[Any, Any, SkyAtoms]:
    """Register the sharp broadband exposures (held-out ones too) and pin the brightest atoms by Stage One
    (`max_births_per_round=None`: no cap, the criterion stops births; defaults are the 28 Nov settings)."""
    # 1. Register sharp broadband exposures (including held-out F200W) to ref_idx=0
    reg_bb = register_exposures_xcorr(
        stage1_exps + bb_held,
        ref_idx=0,
        search_radius_arcsec=2.5,
        grid_pix_arcsec=0.063,
        device=device,
    )

    # 2. Pin sub-pixel positions & shapes from sharp JWST Stage-One (zero catalogue prior!)
    cfg_s1 = Stage1Config(
        k_sigma=6.0,
        max_rounds=max_rounds,
        max_births_per_round=max_births_per_round,
        trial_orders_pix=(8.0, 4.0, 2.0, 1.0, 0.0),
        enable_exposure_shift=True,
        allow_anisotropic_cov=True,
        slide_steps=5,
        weight_iters=100,
        dtype="float32",
        device=device,
        verbose=True,
    )
    res_s1 = run_stage1_solver(stage1_exps, cfg=cfg_s1)
    pinned = select_top_flux_atoms(res_s1.atoms, max_atoms)
    return reg_bb, res_s1, pinned


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Real SMACS 0723 JWST broadband + spatially-varying SPHEREx LVF spectral deblending."
    )
    ap.add_argument("--splits", required=True, help="splits_s2_SMACS_UNION.json")
    ap.add_argument(
        "--psflib-dir", default="/arc/projects/astroai/torchsky/calib/psflib/v1"
    )
    ap.add_argument("--ra0", type=float, default=SMACS_RA0_DEG)
    ap.add_argument("--dec0", type=float, default=SMACS_DEC0_DEG)
    ap.add_argument("--half-arcsec", type=float, default=16.0)
    ap.add_argument("--max-bb-per-filter", type=int, default=3)
    ap.add_argument("--max-spx-per-det", type=int, default=8)
    ap.add_argument("--max-spx-tune-per-det", type=int, default=3)
    ap.add_argument("--max-atoms", type=int, default=18)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t_all = time.perf_counter()
    sp = json.loads(Path(a.splits).read_text())
    psflib = a.psflib_dir if os.path.isdir(a.psflib_dir) else None

    bb_train, stage1_exps, bb_held_f200, spx_train, spx_tune = load_s2_spherex_inputs(
        sp,
        ra0=a.ra0,
        dec0=a.dec0,
        half_arcsec=a.half_arcsec,
        psflib=psflib,
        max_bb_per_filter=a.max_bb_per_filter,
        max_spx_per_det=a.max_spx_per_det,
        max_spx_tune_per_det=a.max_spx_tune_per_det,
    )
    print(
        f"[s2_spherex] Loaded {len(bb_train)} JWST/MIRI train + {len(bb_held_f200)} unseen F200W tune "
        f"+ {len(spx_train)} SPHEREx train + {len(spx_tune)} SPHEREx tune cutouts",
        flush=True,
    )
    if not stage1_exps or not spx_train:
        raise SystemExit("Insufficient overlapping JWST or SPHEREx cutouts.")

    reg_bb, res_s1, pinned = register_and_pin(
        stage1_exps, bb_held_f200, max_atoms=a.max_atoms, device=a.device
    )
    print(
        f"[s2_spherex] Stage-1 found {res_s1.atoms.n_atoms} atoms -> kept top {pinned.n_atoms} for joint spectral fit",
        flush=True,
    )

    # 3. Joint spatially-varying SPHEREx LVF + JWST/MIRI broadband spectral deblending!
    ln_lam, d_ln_lam = make_shared_ln_lambda_grid(
        lam_min_um=0.72, lam_max_um=11.5, n_grid=1024, dtype=torch.float64, device="cpu"
    )
    ref_rest = torch.linspace(
        math.log(0.72) - math.log(3.6), math.log(11.5), 64, dtype=torch.float64
    )
    spec_model = make_smacs_four_latent_spectral_model(
        dtype=torch.float64, device="cpu"
    )

    fit = fit_joint_broadband_and_spherex_lvf(
        spec_model,
        pinned,
        bb_train,
        spx_train,
        ln_lam=ln_lam,
        d_ln_lam=d_ln_lam,
        ref_rest_ln_grid=ref_rest,
        z_grid=np.linspace(-0.02, 2.5, 101),
        tau_grid=np.array([0.0, 0.3, 0.7, 1.2], dtype=np.float64),
        n_sweeps=2,
        n_polish=15,
        device=a.device,
    )
    z_hat = fit["z_hat"]
    tau_hat = fit["tau_hat"]
    w_hat = fit["w_hat"]

    # 4. Evaluate strictly out-of-sample on held-out SPHEREx LVF tune cutouts
    spx_eval: list[dict[str, Any]] = []
    for b_h in spx_tune:
        pred_h, bg_h = predict_exposure_from_spectral_fit(
            spec_model,
            pinned,
            z_hat,
            tau_hat,
            w_hat,
            b_h,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest_ln_grid=fit["ref_rest_ln_grid"],
            profile_background=True,
            device=a.device,
        )
        e = b_h.exposure
        ok = e.mask
        w_pix = 1.0 / np.maximum(np.asarray(e.var0[ok], dtype=np.float64), 1e-30)
        y_ok = np.asarray(e.y[ok], dtype=np.float64)
        bg_null = float(np.sum(w_pix * y_ok) / max(float(np.sum(w_pix)), 1e-30))
        chi2_mod = float(np.mean(w_pix * (y_ok - pred_h[ok]) ** 2))
        chi2_null = float(np.mean(w_pix * (y_ok - bg_null) ** 2))
        pulls = (y_ok - pred_h[ok]) * np.sqrt(w_pix)
        nmad = float(1.4826 * np.median(np.abs(pulls - np.median(pulls))))
        spx_eval.append(
            {
                "name": e.name,
                "detector": b_h.detector,
                "lam_med_um": float(np.median(b_h.lam_map_um[ok])),
                "n_pix": int(np.sum(ok)),
                "chi2_model": chi2_mod,
                "chi2_bg_null": chi2_null,
                "pull_nmad": nmad,
            }
        )

    # 5. Evaluate strictly out-of-sample on UNSEEN JWST NIRCam F200W tune exposures!
    f200_eval: list[dict[str, Any]] = []
    for e_h in bb_held_f200:
        pred_h, bg_h = predict_exposure_from_spectral_fit(
            spec_model,
            pinned,
            z_hat,
            tau_hat,
            w_hat,
            e_h,
            filter_name="F200W",
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest_ln_grid=fit["ref_rest_ln_grid"],
            profile_background=True,
            device=a.device,
        )
        ok = e_h.mask
        w_pix = 1.0 / np.maximum(np.asarray(e_h.var0[ok], dtype=np.float64), 1e-30)
        y_ok = np.asarray(e_h.y[ok], dtype=np.float64)
        bg_null = float(np.sum(w_pix * y_ok) / max(float(np.sum(w_pix)), 1e-30))
        chi2_mod = float(np.mean(w_pix * (y_ok - pred_h[ok]) ** 2))
        chi2_null = float(np.mean(w_pix * (y_ok - bg_null) ** 2))
        f200_eval.append(
            {
                "name": e_h.name,
                "n_pix": int(np.sum(ok)),
                "chi2_model": chi2_mod,
                "chi2_bg_null": chi2_null,
                "chi2_reduction_factor": chi2_null / max(chi2_mod, 1e-12),
            }
        )

    out_obj = {
        "experiment": "stage_s2_real_jwst_spherex_lvf",
        "ra0_deg": a.ra0,
        "dec0_deg": a.dec0,
        "half_arcsec": a.half_arcsec,
        "n_broadband_train": len(bb_train),
        "n_spherex_train": len(spx_train),
        "n_spherex_tune": len(spx_tune),
        "n_f200_unseen_tune": len(bb_held_f200),
        "n_stage1_atoms": res_s1.atoms.n_atoms,
        "n_fitted_atoms": pinned.n_atoms,
        "registration_bb": reg_bb,
        "fitted_atoms": [
            {
                "idx": int(i),
                "x_arcsec": float(pinned.pos_sky[i, 0]),
                "y_arcsec": float(pinned.pos_sky[i, 1]),
                "is_point": bool(pinned.is_point[i]),
                "z_hat": float(z_hat[i]),
                "tau_hat": float(tau_hat[i]),
                "w_lat": [float(v) for v in w_hat[i]],
            }
            for i in range(pinned.n_atoms)
        ],
        "spherex_tune_summary": {
            "median_chi2_model": float(np.median([x["chi2_model"] for x in spx_eval]))
            if spx_eval
            else None,
            "median_chi2_bg_null": float(
                np.median([x["chi2_bg_null"] for x in spx_eval])
            )
            if spx_eval
            else None,
            "median_pull_nmad": float(np.median([x["pull_nmad"] for x in spx_eval]))
            if spx_eval
            else None,
            "exposures": spx_eval,
        },
        "unseen_f200w_tune_summary": {
            "median_chi2_model": float(np.median([x["chi2_model"] for x in f200_eval]))
            if f200_eval
            else None,
            "median_chi2_bg_null": float(
                np.median([x["chi2_bg_null"] for x in f200_eval])
            )
            if f200_eval
            else None,
            "exposures": f200_eval,
        },
        "wall_s": time.perf_counter() - t_all,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    Path(a.out).write_text(json.dumps(out_obj, indent=1))
    print(
        f"[s2_spherex] DONE in {out_obj['wall_s']:.1f}s | "
        f"SPHEREx tune chi2: {out_obj['spherex_tune_summary']['median_chi2_model']} vs null {out_obj['spherex_tune_summary']['median_chi2_bg_null']} | "
        f"Unseen F200W chi2: {out_obj['unseen_f200w_tune_summary']['median_chi2_model']} vs null {out_obj['unseen_f200w_tune_summary']['median_chi2_bg_null']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
