"""Stage S2 track B: learned continuous rest-frame spectra on real SMACS 0723 imaging alone (JWST + HST), no SPHEREx.

The question: do spectra learned from the imaging predict filters they never saw better than the four frozen
hand-typed templates? Every arm fits the same atoms with the same exact background-profiled likelihood
(`learned_rest_frame.fit_population`) on the same training exposures:

  frozen            the four hand-typed templates
  learned           shared rest-frame densities learned with every atom's (z, tau, w); shift gauge held by the
                    penalty against the hand-typed feature positions (blind: no spec-z)
  learned_anchored  learned with the gauge fixed by NED spec-z anchors, cross-fitted over folds; held-out scores
                    from refits of every atom without anchors on each fold's templates (fold means)

Training: the JWST broadband exposures of track A (NIRCam F090W F150W F277W F444W, MIRI F1000W; Stage One runs
on them alone and is shared with track A through `--stage1-cache`) plus the HST bands of `--train-bands`.
Held out: whole filters the fit never sees, NIRCam F200W (track A's unseen tune exposures) and the bands of
`--heldout-bands`, taken from the splits in `--heldout-splits` order (a filter never trained on is unseen in
any split). HST exposures are registered to Stage One's reference exposure by cross-correlation; one whose
registration fails is dropped and recorded, as is one the loader refuses (e.g. no PHOTFLAM).

Scoreboard per arm (`scoreboard` in the JSON, `[scoreboard]` lines in the log): per held-out filter, ln(model /
free flux) median and NMAD over the atoms it measures at S/N >= 20 (the spectra alone: the free fluxes carry the
same morphology error for every arm) and the pixel reduced chi2 against its constant-background null; spec-z
(galaxies, cluster; the anchored arm cross-fitted).

Group (filter) names: JWST filters keep their bare names (F200W), as in track A; HST filters are qualified by
instrument (ACS_WFC_F606W, WFC3_IR_F125W) and find `acs_wfc_f606w.par`, `wfc3_ir_f125w.par` in `filter_curves/`.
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
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_headers_s2 import SMACS_DEC0_DEG, SMACS_RA0_DEG  # noqa: E402
from learned_rest_frame import (  # noqa: E402
    LearnedRestFrameSpectra,
    PopulationFitConfig,
    WhitenedSystem,
    cross_fit_anchored,
    fit_population,
    heldout_flux_ratios,
    profile_nuisance,
    system_chi2,
)
from real_loader import register_exposures_xcorr  # noqa: E402
from run_stage_s2_spherex_learned import (  # noqa: E402
    _STAGE1_KEYS,
    build_normal_eqs,
    heldout_pixel_chi2,
    load_stage1,
    save_stage1,
    stage1_fit_quality,
)
from run_stage_s2_spherex_real import (  # noqa: E402
    load_s2_spherex_inputs,
    register_and_pin,
)
from run_stage_s2_union import crop_exposure_around_sky  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402
from space_loaders import load_space_exposure  # noqa: E402
from specz_xmatch import match_atoms_to_specz, redshift_scores  # noqa: E402
from spherex_joint_operator import (  # noqa: E402
    FILTER_CURVE_DIR,
    make_shared_ln_lambda_grid,
)
from stage1_solver import ExposureSpec  # noqa: E402

JWST_INSTRUMENTS = ("NIRCAM", "MIRI", "NIRISS")
TRAIN_BANDS = (
    "ACS_WFC:F435W",
    "ACS_WFC:F814W",
    "WFC3_IR:F105W",
    "WFC3_IR:F140W",
    "WFC3_IR:F160W",
)
HELDOUT_BANDS = ("ACS_WFC:F606W", "WFC3_IR:F125W")


def band_group(inst: str, filt: str) -> str:
    """The filter's group name: bare for JWST (F200W), instrument-qualified otherwise (ACS_WFC_F606W)."""
    inst, filt = inst.upper(), filt.upper()
    return filt if inst in JWST_INSTRUMENTS else f"{inst}_{filt}"


def parse_band(spec: str) -> tuple[str, str]:
    """'ACS_WFC:F606W' -> ('ACS_WFC', 'F606W')."""
    inst, sep, filt = spec.partition(":")
    if not sep or not inst or not filt:
        raise SystemExit(f"band {spec!r} is not INSTRUMENT:FILTER")
    return inst.upper(), filt.upper()


def load_band(
    sp: dict[str, Any],
    inst: str,
    filt: str,
    splits: tuple[str, ...],
    limit: int,
    *,
    ra0: float,
    dec0: float,
    half_arcsec: float,
    psflib: str | None,
    min_cover: float = 0.40,
) -> tuple[list[tuple[ExposureSpec, str]], list[dict[str, str]]]:
    """Up to `limit` cutouts of one (instrument, filter) from the given splits, in that order, each with its
    split, and the exposures skipped with the reason (loader refusal, no overlap, under `min_cover` valid)."""
    out: list[tuple[ExposureSpec, str]] = []
    skipped: list[dict[str, str]] = []
    for split in splits:
        roots = set(sp["splits"].get(split, []))
        for r in sp["exposures"]:
            if len(out) >= limit:
                return out, skipped
            if (
                r["rootname"] not in roots
                or str(r["instrument"]).upper() != inst
                or str(r["filter"]).upper() != filt
            ):
                continue
            try:
                loaded = load_space_exposure(
                    r["path"],
                    ra0_deg=ra0,
                    dec0_deg=dec0,
                    chip_extver=int(r.get("chip_extver", 1)),
                    psflib_dir=psflib,
                    band_idx=0,
                    unit_key=str(
                        sp.get("exposure_unit", {}).get(r["rootname"], r["rootname"])
                    ),
                    store_dtype="float32",
                )
            except (ValueError, OSError, KeyError) as exc:
                skipped.append({"rootname": r["rootname"], "reason": str(exc)[:200]})
                continue
            cropped = crop_exposure_around_sky(
                loaded, ra_deg=ra0, dec_deg=dec0, half_arcsec=half_arcsec
            )
            if not isinstance(cropped, ExposureSpec):
                skipped.append({"rootname": r["rootname"], "reason": "no overlap"})
                continue
            cover = float(np.mean(cropped.mask))
            if cover < min_cover:
                skipped.append(
                    {"rootname": r["rootname"], "reason": f"valid fraction {cover:.2f}"}
                )
                continue
            out.append((cropped, split))
    return out, skipped


def render_columns(atoms, exp, device: str) -> torch.Tensor:
    """Unit-flux columns of every atom on the cutout, (N, H*W) in float32, on `device` when they take less
    than half its free memory, else in host memory."""
    from candidate_b_freeform import FreeFormFFTF6
    from stage1_solver import _atoms_to_detector

    H, W = exp.y.shape
    op = exp.f6_op or FreeFormFFTF6(exp.basis, H, W, device=device)
    p_xy, C_det, _, f_fac = _atoms_to_detector(atoms, exp, 0.0)
    store = op.device
    if store.type == "cuda":
        free, _ = torch.cuda.mem_get_info(store)
        if atoms.n_atoms * H * W * 4 > 0.5 * free:
            store = torch.device("cpu")
    M = torch.empty((atoms.n_atoms, H * W), dtype=torch.float32, device=store)
    S1 = torch.zeros((1, op.Q1), device=op.device, dtype=op.dtype)
    S1[0, 0] = 1.0
    with torch.no_grad():
        for n in range(atoms.n_atoms):
            img = op.forward(
                torch.as_tensor(p_xy[n : n + 1], device=op.device, dtype=op.dtype),
                torch.as_tensor(C_det[n : n + 1], device=op.device, dtype=op.dtype),
                S1,
            )
            M[n] = (img.reshape(-1) * float(f_fac[n])).to(store, torch.float32)
    exp.f6_op = None
    return M


def robust_variance(
    atoms,
    exp,
    device: str,
    huber_k: float,
    max_iter: int = 20,
    tol: float = 1e-3,
    chunk: int = 1 << 18,
) -> dict[str, float]:
    """Replace the exposure's constant sky variance by its full variance law at its free-flux model
    (`stage1_solver.model_variance`: source photon noise and the loader's fractional model error, as Stage
    One uses) divided by Huber weights min(1, k / |pull|), from an iteratively reweighted free-flux fit (atom
    fluxes and a constant background; shapes fixed) run until the weights move by less than `tol`; then
    frozen for every later fit.

    The spectral normal equations otherwise weigh every pixel by the sky variance alone, so bright cores
    count at S/N far above their photon noise, and pixels no atom explains (a star saturated in JWST, hence
    without an atom, but recovered in HST; unflagged cosmic rays in single ACS exposures) pull the fluxes and
    the background quadratically. Huber's k = 1.345 keeps 95 % efficiency for Gaussian pulls. The fit is
    iterated because a single least-squares pass lets such pixels bias the background, and with it every
    pull. Returns the free-flux reduced chi2 under the sky variance (first pass), the variance law and the
    robust variance, the down-weighted pixel fraction and the iterations used."""
    from stage1_solver import model_variance

    ok = np.asarray(exp.mask, bool)
    okf = ok.ravel()
    y = np.asarray(exp.y, np.float64)
    yf = torch.as_tensor(y.ravel()[okf])
    v_sky = np.asarray(exp.var0, np.float64)
    M = render_columns(atoms, exp, device)
    dev = M.device
    idx = torch.as_tensor(np.flatnonzero(okf), device=dev)
    A = torch.cat([M[:, idx], torch.ones((1, idx.numel()), dtype=M.dtype, device=dev)])
    del M
    yd = yf.to(dev)
    V = v_sky.ravel()[okf].copy()
    wt = np.ones_like(V)
    out: dict[str, float] = {}
    for it in range(max_iter + 1):
        w = torch.as_tensor(wt / V, device=dev)
        G = torch.zeros((A.shape[0], A.shape[0]), dtype=torch.float64, device=dev)
        b = torch.zeros((A.shape[0],), dtype=torch.float64, device=dev)
        for c0 in range(0, A.shape[1], chunk):
            Ac = A[:, c0 : c0 + chunk].to(torch.float64)
            Aw = Ac * w[None, c0 : c0 + chunk]
            G += Aw @ Ac.T
            b += Aw @ yd[c0 : c0 + chunk]
        f = torch.linalg.lstsq(G.cpu(), b.cpu()).solution.to(dev)
        mu_ok = (
            torch.cat(
                [
                    f @ A[:, c0 : c0 + chunk].to(torch.float64)
                    for c0 in range(0, A.shape[1], chunk)
                ]
            )
            .cpu()
            .numpy()
        )
        r = y.ravel()[okf] - mu_ok
        if it == 0:
            out["rchi2_sky_var"] = float(np.mean(r * r / v_sky.ravel()[okf]))
        mu = np.zeros(y.size)
        mu[okf] = mu_ok
        V = model_variance(exp, mu.reshape(y.shape), v_sky).ravel()[okf]
        pull = np.abs(r) / np.sqrt(np.maximum(V, 1e-30))
        new_wt = np.minimum(1.0, huber_k / np.maximum(pull, 1e-30))
        moved = float(np.max(np.abs(new_wt - wt)))
        wt = new_wt
        if moved < tol:
            break
    out["rchi2_model_var"] = float(np.mean(pull**2))
    out["rchi2_robust"] = float(np.mean(wt * pull**2))
    out["frac_downweighted"] = float(np.mean(wt < 1.0))
    out["iterations"] = it
    v_new = v_sky.copy().ravel()
    v_new[okf] = V / wt
    exp.var0 = v_new.reshape(y.shape).astype(np.asarray(exp.var0).dtype)
    return out


def register_to_reference(
    ref: ExposureSpec, exps: list[ExposureSpec], device: str
) -> tuple[list[ExposureSpec], list[dict[str, Any]]]:
    """Cross-correlate each exposure against Stage One's reference exposure (its current sky frame, Stage One's
    shift included) and keep those that register; the reports cover all of them."""
    if not exps:
        return [], []
    reps = register_exposures_xcorr(
        [ref] + exps,
        ref_idx=0,
        search_radius_arcsec=2.5,
        grid_pix_arcsec=0.063,
        device=device,
    )[1:]
    kept = [e for e, r in zip(exps, reps) if r.get("ok")]
    return kept, reps


def scoreboard(arms: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each arm's headline numbers: per held-out filter the flux-ratio median / NMAD and pixel chi2 (with its
    null); spec-z of galaxies and cluster; the training chi2."""

    def sz(d: dict[str, Any] | None) -> dict[str, Any]:
        d = d or {}
        return {
            k: {
                f: d.get(k, {}).get(f)
                for f in ("n", "median_dz", "nmad", "outlier_frac_0p15")
            }
            for k in ("galaxies", "cluster")
        }

    board = {}
    for arm, rec in arms.items():
        by_f = rec["heldout_pixels"]["broadband_by_filter"]
        board[arm] = {
            "heldout": {
                f: {
                    **{
                        k: rec["heldout_flux_ratio"].get(f, {}).get(k)
                        for k in ("n", "median_ln_ratio", "nmad_ln_ratio")
                    },
                    "pixel_chi2": by_f.get(f, {}).get("median_chi2"),
                    "pixel_null": by_f.get(f, {}).get("median_null"),
                }
                for f in sorted(set(by_f) | set(rec["heldout_flux_ratio"]))
            },
            "specz": sz(rec.get("specz")),
            "train_chi2_whitened": rec["train_chi2_whitened"],
        }
    return board


def scoreboard_lines(board: dict[str, dict[str, Any]]) -> list[str]:
    """One line per held-out filter (every arm side by side), then one spec-z line per arm."""

    def f(v: Any, fmt: str = ".3g") -> str:
        return "-" if v is None else format(v, fmt)

    lines = []
    filters = sorted({k for r in board.values() for k in r["heldout"]})
    for flt in filters:
        cells = []
        for arm, r in board.items():
            v = r["heldout"].get(flt, {})
            cells.append(
                f"{arm} ln(model/free) {f(v.get('median_ln_ratio'))}/{f(v.get('nmad_ln_ratio'))} "
                f"(n {f(v.get('n'), '.0f')}), pixel chi2 {f(v.get('pixel_chi2'))} (null {f(v.get('pixel_null'))})"
            )
        lines.append(f"held-out {flt}: " + "; ".join(cells))
    for arm, r in board.items():
        g, c = r["specz"]["galaxies"], r["specz"]["cluster"]
        lines.append(
            f"{arm}: spec-z galaxies n {f(g['n'], '.0f')} nmad {f(g['nmad'])} outliers "
            f"{f(g['outlier_frac_0p15'])} bias {f(g['median_dz'])}; cluster n {f(c['n'], '.0f')} "
            f"nmad {f(c['nmad'])} bias {f(c['median_dz'])}; train chi2 {f(r['train_chi2_whitened'])}"
        )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", required=True)
    ap.add_argument(
        "--psflib-dir", default="/arc/projects/astroai/torchsky/calib/psflib/v1"
    )
    ap.add_argument("--truth", default="", help="NED spec-z JSON")
    ap.add_argument("--ra0", type=float, default=SMACS_RA0_DEG)
    ap.add_argument("--dec0", type=float, default=SMACS_DEC0_DEG)
    ap.add_argument("--half-arcsec", type=float, default=16.0)
    ap.add_argument("--max-bb-per-filter", type=int, default=3)
    ap.add_argument("--max-atoms", type=int, default=0, help="0: every Stage-One atom")
    ap.add_argument("--bb-margin-arcsec", type=float, default=8.0)
    ap.add_argument("--s1-rounds", type=int, default=12)
    ap.add_argument("--s1-births", type=int, default=0, help="0: no cap")
    ap.add_argument(
        "--stage1-cache",
        default="",
        help="Stage One npz (run_stage_s2_spherex_learned.save_stage1): loaded when it exists, written "
        "otherwise; the same file serves track A",
    )
    ap.add_argument(
        "--train-bands",
        nargs="*",
        default=list(TRAIN_BANDS),
        help="non-JWST INSTRUMENT:FILTER bands trained on, beside track A's JWST filters",
    )
    ap.add_argument(
        "--heldout-bands",
        nargs="*",
        default=list(HELDOUT_BANDS),
        help="INSTRUMENT:FILTER bands never trained on, scored beside NIRCam F200W",
    )
    ap.add_argument(
        "--heldout-splits", nargs="+", default=["tune", "untouched", "train"]
    )
    ap.add_argument(
        "--max-per-band",
        type=int,
        default=3,
        help="exposures (chips) per train or held-out band",
    )
    ap.add_argument(
        "--lam-min-um",
        type=float,
        default=0.35,
        help="bluest observed wavelength of the grid",
    )
    ap.add_argument(
        "--arms", nargs="+", default=["frozen", "learned", "learned_anchored"]
    )
    ap.add_argument("--parameterization", choices=["direct", "field"], default="direct")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--start", choices=["zero", "deblended"], default="deblended")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--roughness", type=float, default=1.0)
    ap.add_argument("--gauge", type=float, default=10.0)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--match-radius", type=float, default=0.8)
    ap.add_argument("--filter-curves", default="measured")
    ap.add_argument(
        "--shape-modes", nargs="*", default=[], choices=["shift", "cov", "size2"]
    )
    ap.add_argument("--shape-iters", type=int, default=0)
    ap.add_argument(
        "--huber-k",
        type=float,
        default=0.0,
        help="> 0: every broadband exposure's variance becomes its variance law at its free-flux model over "
        "Huber weights with this k (frozen; `robust_variance`); 0 keeps the sky variance",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_all = time.perf_counter()
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    curve_dir = (
        FILTER_CURVE_DIR if a.filter_curves == "measured" else Path(a.filter_curves)
    )
    sp = json.loads(Path(a.splits).read_text())
    psflib = a.psflib_dir if os.path.isdir(a.psflib_dir) else None

    # JWST: exactly track A's broadband inputs (no SPHEREx), so Stage One and its cache are shared
    bb_train, stage1_exps, bb_f200, _, _ = load_s2_spherex_inputs(
        sp,
        ra0=a.ra0,
        dec0=a.dec0,
        half_arcsec=a.half_arcsec,
        psflib=psflib,
        bb_margin_arcsec=a.bb_margin_arcsec,
        max_bb_per_filter=a.max_bb_per_filter,
        max_spx_per_det=0,
        max_spx_tune_per_det=0,
    )
    if not stage1_exps:
        raise SystemExit("no overlapping JWST training cutouts")
    trained = {band_group(*parse_band(b)) for b in a.train_bands}
    held_groups = {band_group(*parse_band(b)) for b in a.heldout_bands}
    both = trained & (held_groups | {"F200W"})
    if both:
        raise SystemExit(f"bands both trained and held out: {sorted(both)}")
    load_kw = dict(
        ra0=a.ra0,
        dec0=a.dec0,
        half_arcsec=a.half_arcsec + a.bb_margin_arcsec,
        psflib=psflib,
    )
    inputs: dict[str, Any] = {"skipped": {}, "loaded": {}}
    extra_train: list[tuple[ExposureSpec, str]] = []
    extra_held: list[tuple[ExposureSpec, str]] = []
    for bands, splits, dest in (
        (a.train_bands, ("train",), extra_train),
        (a.heldout_bands, tuple(a.heldout_splits), extra_held),
    ):
        for b in bands:
            inst, filt = parse_band(b)
            g = band_group(inst, filt)
            got, skipped = load_band(sp, inst, filt, splits, a.max_per_band, **load_kw)
            inputs["loaded"][g] = [[e.name, s] for e, s in got]
            if skipped:
                inputs["skipped"][g] = skipped
            dest.extend((e, g) for e, _ in got)
            print(
                f"[imaging] {g}: {len(got)} cutouts from {list(splits)}, {len(skipped)} skipped",
                flush=True,
            )
    if not extra_train:
        raise SystemExit(
            "no non-JWST training band loaded: this would be a JWST-only run"
        )

    s1_key = {k: getattr(a, k) for k in _STAGE1_KEYS}
    shifted = stage1_exps + bb_f200
    if a.stage1_cache and os.path.exists(a.stage1_cache):
        atoms, reg_bb, s1, n_stage1 = load_stage1(a.stage1_cache, shifted, s1_key)
        print(f"[imaging] Stage One loaded from {a.stage1_cache}", flush=True)
    else:
        reg_bb, res_s1, atoms = register_and_pin(
            stage1_exps,
            bb_f200,
            max_atoms=a.max_atoms if a.max_atoms > 0 else 10**9,
            device=dev,
            max_rounds=a.s1_rounds,
            max_births_per_round=a.s1_births if a.s1_births > 0 else None,
        )
        cert = res_s1.stopping_certificate or {}
        n_stage1 = res_s1.atoms.n_atoms
        s1 = {
            "converged": bool(res_s1.converged),
            "rounds": int(res_s1.rounds),
            "stop_reason": cert.get("stop_reason"),
            "wall_s": float(res_s1.wall_s),
            "exposures": stage1_fit_quality(stage1_exps, res_s1.models),
        }
        if a.stage1_cache:
            save_stage1(a.stage1_cache, atoms, shifted, reg_bb, s1, n_stage1, s1_key)
            print(f"[imaging] Stage One saved to {a.stage1_cache}", flush=True)
    print(
        f"[imaging] Stage One: {n_stage1} atoms, kept {atoms.n_atoms}; median broadband reduced chi2 "
        f"{np.median([r['chi2_model'] for r in s1['exposures']]):.2f}",
        flush=True,
    )

    # HST onto Stage One's frame; an exposure that does not register is dropped, not fitted misaligned
    extra = extra_train + extra_held
    kept, reg_extra = register_to_reference(stage1_exps[0], [e for e, _ in extra], dev)
    kept_names = {e.name for e in kept}
    dropped = [e.name for e, _ in extra if e.name not in kept_names]
    if dropped:
        print(f"[imaging] dropped (registration failed): {dropped}", flush=True)
    extra_train = [(e, g) for e, g in extra_train if e.name in kept_names]
    extra_held = [(e, g) for e, g in extra_held if e.name in kept_names]
    if not extra_train:
        raise SystemExit("no non-JWST training exposure registered")
    train_bb = list(bb_train) + extra_train
    held_bb = [(e, "F200W") for e in bb_f200] + extra_held
    print(
        f"[imaging] train {len(train_bb)} exposures in "
        f"{sorted({g for _, g in train_bb})}; held out {len(held_bb)} in {sorted({g for _, g in held_bb})}",
        flush=True,
    )
    robust: dict[str, Any] = {}
    if a.huber_k > 0:
        t0 = time.perf_counter()
        for e, g in train_bb + held_bb:
            robust[e.name] = {"group": g, **robust_variance(atoms, e, dev, a.huber_k)}
        for g in sorted({r["group"] for r in robust.values()}):
            rows = [r for r in robust.values() if r["group"] == g]
            print(
                f"[robust] {g}: free-flux rchi2 sky variance {np.median([r['rchi2_sky_var'] for r in rows]):.4g}"
                f" -> variance law {np.median([r['rchi2_model_var'] for r in rows]):.4g} -> Huber "
                f"{np.median([r['rchi2_robust'] for r in rows]):.4g}; down-weighted "
                f"{np.median([r['frac_downweighted'] for r in rows]):.3%}",
                flush=True,
            )
        print(f"[robust] k {a.huber_k}: {time.perf_counter() - t0:.0f} s", flush=True)

    lam_max = 11.5
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=a.lam_min_um,
        lam_max_um=lam_max,
        n_grid=1024,
        dtype=torch.float64,
        device=dev,
    )
    ref_rest = torch.linspace(
        math.log(a.lam_min_um) - math.log(3.6),
        math.log(lam_max),
        64,
        dtype=torch.float64,
        device=dev,
    )
    shape_modes = tuple(a.shape_modes)
    t0 = time.perf_counter()
    tr_eqs = build_normal_eqs(
        atoms,
        train_bb,
        [],
        ln_lam,
        d_ln,
        dev,
        curve_dir,
        shape_modes,
        shape_iters=a.shape_iters,
    )
    support_leak = max(
        (float(getattr(eq, "support_leak_max", 0.0)) for eq in tr_eqs), default=0.0
    )
    ho_eqs = build_normal_eqs(
        atoms,
        held_bb,
        [],
        ln_lam,
        d_ln,
        dev,
        curve_dir,
        shape_modes,
        shape_iters=a.shape_iters,
    )
    if shape_modes:
        tr_eqs = profile_nuisance(tr_eqs)
        ho_eqs = profile_nuisance(ho_eqs)
    tr_sys = WhitenedSystem.from_normal_eqs(tr_eqs, d_ln, device=dev)
    ho_sys = WhitenedSystem.from_normal_eqs(ho_eqs, d_ln, device=dev)
    free_fit = [
        {
            "name": eq.name,
            "group": eq.group,
            "chi2_free": eq.chi2_free,
            "dof_free": eq.dof_free,
        }
        for eq in tr_eqs + ho_eqs
    ]
    for g in sorted({r["group"] for r in free_fit}):
        rows = [r for r in free_fit if r["group"] == g and r["dof_free"] > 0]
        if rows:
            print(
                f"[imaging] free-flux reduced chi2 {g}: "
                f"{sum(r['chi2_free'] for r in rows) / sum(r['dof_free'] for r in rows):.3g}",
                flush=True,
            )
    print(
        f"[imaging] normal equations: train {tr_sys.n_exp} / held-out {ho_sys.n_exp} "
        f"({time.perf_counter() - t0:.0f} s, max support leak {support_leak:.1e})",
        flush=True,
    )

    matches: dict[int, dict[str, float]] = {}
    if a.truth:
        matches = match_atoms_to_specz(
            atoms.pos_sky,
            json.loads(Path(a.truth).read_text()),
            ra0_deg=a.ra0,
            dec0_deg=a.dec0,
            radius_arcsec=a.match_radius,
        )
        print(f"[imaging] {len(matches)} atoms have a spec-z", flush=True)

    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref_rest)
    common = dict(
        rounds=a.rounds, polish_steps=a.steps, roughness=a.roughness, start=a.start
    )

    def hand() -> Any:
        return make_smacs_four_latent_spectral_model(dtype=torch.float64, device=dev)

    def learned_model() -> LearnedRestFrameSpectra:
        return LearnedRestFrameSpectra.from_templates(
            hand(), parameterization=a.parameterization
        )

    def score(model, fit) -> dict[str, Any]:
        return {
            "train_chi2_whitened": float(fit["chi2_train_total"]),
            "heldout_chi2_whitened": system_chi2(
                model, ho_sys, fit["z"], fit["tau"], fit["w"], **kw
            )
            .cpu()
            .numpy()
            .tolist(),
            "heldout_pixels": heldout_pixel_chi2(
                model, atoms, fit, held_bb, ln_lam, d_ln, ref_rest, dev, curve_dir
            ),
            "heldout_flux_ratio": heldout_flux_ratios(model, ho_sys, ho_eqs, fit, **kw),
        }

    def fold_mean(rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Fold means of the scores the scoreboard reads (per-filter medians averaged)."""
        out_m: dict[str, Any] = {
            "train_chi2_whitened": float(
                np.mean([r["train_chi2_whitened"] for r in rows])
            ),
            "heldout_chi2_whitened": np.mean(
                [r["heldout_chi2_whitened"] for r in rows], 0
            ).tolist(),
            "heldout_flux_ratio": {
                g: {
                    k: float(np.mean([r["heldout_flux_ratio"][g][k] for r in rows]))
                    for k in rows[0]["heldout_flux_ratio"][g]
                }
                for g in rows[0]["heldout_flux_ratio"]
            },
        }
        by_f = rows[0]["heldout_pixels"]["broadband_by_filter"]
        out_m["heldout_pixels"] = {
            "broadband_by_filter": {
                f: {
                    k: float(
                        np.mean(
                            [
                                r["heldout_pixels"]["broadband_by_filter"][f][k]
                                for r in rows
                            ]
                        )
                    )
                    for k in by_f[f]
                }
                for f in by_f
            },
            "fold_mean_of": len(rows),
        }
        return out_m

    u_grid = torch.linspace(
        math.log(0.1), math.log(12.0), 1200, dtype=torch.float64, device=dev
    )
    densities: dict[str, np.ndarray] = {"u": u_grid.cpu().numpy()}
    out: dict[str, Any] = {
        "experiment": "stage_s2_imaging_learned_rest_frame",
        "args": vars(a),
        "inputs": inputs,
        "registration_extra": reg_extra,
        "dropped_registration": dropped,
        "n_stage1_atoms": n_stage1,
        "stage1": s1,
        "n_atoms": atoms.n_atoms,
        "registration_bb": reg_bb,
        "train_exposures": tr_sys.names,
        "heldout_exposures": ho_sys.names,
        "n_specz_matched": len(matches),
        "free_flux_fit": free_fit,
        "shape_modes": list(shape_modes),
        "shape_iters": a.shape_iters,
        "shape_mode_support_leak_max": support_leak,
        "robust_variance": robust,
        "arms": {},
    }

    for arm in a.arms:
        t_arm = time.perf_counter()
        print(f"[imaging] === arm {arm} ===", flush=True)
        rec: dict[str, Any] = {}
        if arm == "frozen":
            model = hand()
            fit = fit_population(
                model,
                tr_sys,
                cfg=PopulationFitConfig(learn_templates=False, **common),
                **kw,
            )
            z_scored = fit["z"]
        elif arm == "learned":
            model = learned_model()
            fit = fit_population(
                model,
                tr_sys,
                cfg=PopulationFitConfig(learn_templates=True, gauge=a.gauge, **common),
                **kw,
            )
            z_scored = fit["z"]
        elif arm == "learned_anchored":
            known = {i: m["z_spec"] for i, m in matches.items()}
            if len(known) < 2 * a.folds:
                print(f"[imaging] skip {arm}: {len(known)} spec-z matches", flush=True)
                continue
            cf = cross_fit_anchored(
                learned_model,
                tr_sys,
                known,
                cfg=PopulationFitConfig(learn_templates=True, gauge=0.0, **common),
                n_folds=a.folds,
                **kw,
            )
            z_scored = cf["z"]
            refits = [
                fit_population(
                    f["model"],
                    tr_sys,
                    cfg=PopulationFitConfig(learn_templates=False, **common),
                    **kw,
                )
                for f in cf["fits"]
            ]
            fold_scores = [score(f["model"], r) for f, r in zip(cf["fits"], refits)]
            rec.update(fold_mean(fold_scores))
            rec["scores_by_fold"] = fold_scores
            fit, model = refits[0], cf["fits"][0]["model"]
            rec["folds"] = [
                {"anchors": sorted(f["anchors"]), "train_chi2": f["chi2_train_total"]}
                for f in cf["fits"]
            ]
            for fi, f in enumerate(cf["fits"]):
                with torch.no_grad():
                    densities[f"{arm}_fold{fi}"] = (
                        f["model"].rest_density(u_grid).cpu().numpy()
                    )
        else:
            raise SystemExit(f"unknown arm {arm}")
        if "heldout_pixels" not in rec:
            rec.update(score(model, fit))
        with torch.no_grad():
            src = (
                model
                if isinstance(model, LearnedRestFrameSpectra)
                else LearnedRestFrameSpectra.from_templates(model)
            )
            densities[arm] = src.rest_density(u_grid).cpu().numpy()
        zs = z_scored.detach().cpu().numpy()
        if matches:
            # the anchored arm's z of each matched atom comes from the fold that did not anchor it
            rec["specz"] = redshift_scores(
                {i: float(zs[i]) for i in range(atoms.n_atoms)}, matches
            )
        rec["atoms"] = [
            {
                "idx": i,
                "x_arcsec": float(atoms.pos_sky[i, 0]),
                "y_arcsec": float(atoms.pos_sky[i, 1]),
                "z_hat": float(zs[i]),
                "tau_hat": float(fit["tau"][i]),
                "w_lat": [float(v) for v in fit["w"][i]],
            }
            for i in range(atoms.n_atoms)
        ]
        rec["history"] = fit["history"]
        rec["wall_s"] = time.perf_counter() - t_arm
        out["arms"][arm] = rec
        out["scoreboard"] = scoreboard(out["arms"])
        out["wall_s"] = time.perf_counter() - t_all
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
        np.savez(a.out + ".templates.npz", **densities)
        print(f"[imaging] {arm} done in {rec['wall_s']:.0f}s", flush=True)

    for line in scoreboard_lines(out.get("scoreboard", {})):
        print(f"[scoreboard] {line}", flush=True)
    print(
        f"[imaging] DONE in {time.perf_counter() - t_all:.0f}s -> {a.out}", flush=True
    )


if __name__ == "__main__":
    main()
