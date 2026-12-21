"""Stage S2: learned continuous rest-frame spectra on real SMACS 0723 JWST + SPHEREx LVF exposures.

Same inputs and splits as `run_stage_s2_spherex_real.py` (train JWST/MIRI broadband + SPHEREx LVF train
cutouts; scored on held-out SPHEREx tune cutouts, unseen F200W and NED spec-z). Three arms on the same pinned
atoms and the same exact background-profiled likelihood (`learned_rest_frame.fit_population`):

  frozen            the four hand-typed templates (the 28 Nov baseline, refitted with this algorithm)
  learned           shared continuous rest-frame densities learned with every atom's (z, tau, w); gauge held by
                    the shift penalty against the hand-typed feature positions (blind: no spec-z used)
  learned_anchored  learned, with the gauge fixed by spec-z anchors; cross-fitted over folds so every scored
                    redshift comes from a fit that never saw it. Its pixel and held-out scores come from refits
                    of every atom without any anchor on each fold's learned templates (fold means), so the arms
                    are compared on fits that use no spec-z

The blind `learned` arm cannot place the continuum features: a shift of a line-free continuum in ln(lambda)
trades exactly against ln(1+z), so its shift gauge holds them at the hand-typed positions (biased ones
included). It is a control for how much the shapes alone improve the fit; only spec-z anchors (or a physical
continuum prior) can move the features.

Broadband transmissions are the measured JWST system throughputs in `filter_curves/` (`--filter-curves`).

`--fit-data spherex` trains every arm on the SPHEREx training exposures alone: Stage One's JWST atoms fix the
positions and shapes, and every JWST exposure (the training filters and the unseen F200W) is scored as held out,
so the learned spectra are tested where galaxy shapes barely matter (SPHEREx pixels are 6.2"). `--stage1-cache`
saves Stage One (atoms and every broadband exposure's registration shift) and reloads it instead of rerunning.
Each arm's headline numbers go to `scoreboard` in the JSON and to the log: held-out SPHEREx pixel chi2, held-out
broadband ln(model / free flux), and spec-z scores.

Writes `<out>` (JSON: per-arm held-out pixel chi2, whitened held-out chi2, spec-z scores, fit history),
`<out>.templates.npz` (rest densities per arm) and, when matplotlib is present, `<out>.templates.png`.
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
from learned_rest_frame import (  # noqa: E402
    LearnedRestFrameSpectra,
    PopulationFitConfig,
    WhitenedSystem,
    cross_fit_anchored,
    estimate_flux_floor,
    fit_population,
    heldout_flux_ratios,
    profile_nuisance,
    system_chi2,
)
from run_stage_s2_spherex_real import (  # noqa: E402
    load_s2_spherex_inputs,
    register_and_pin,
)
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402
from space_loaders import SpherexExposureBundle  # noqa: E402
from specz_xmatch import match_atoms_to_specz, redshift_scores  # noqa: E402
from spherex_joint_operator import (  # noqa: E402
    FILTER_CURVE_DIR,
    build_broadband_bandpass_set,
    build_spherex_atom_lvf_trans,
    make_shared_ln_lambda_grid,
    predict_exposure_from_spectral_fit,
)


def normal_eq_torch(
    atoms,
    exp,
    trans_nl,
    *,
    kind: str,
    device: str,
    chunk: int = 1 << 18,
    work_bytes: float = 2e9,
    columns_frac: float = 0.5,
    group: str = "",
):
    """Background-profiled normal equations of one exposure: the algebra of `build_exposure_normal_eq`, with
    the unit-flux columns rendered and reduced on `device`.

    The columns are kept in the renderer's precision (N x pixels, 4 bytes each in float32: 700 atoms over a
    1550^2 JWST cutout is 6.7 GB) and every product is accumulated in float64 over pixel chunks. Profiling
    the constant background uses the exact identity G = M^T W M - (M^T w)(w^T M) / sum(w) (and the same for
    b), so the columns are never modified.

    Memory is bounded before anything is allocated: the columns stay on the device only when they take less
    than `columns_frac` of its free memory (else they are kept in host memory and streamed chunk by chunk),
    and the pixel chunk is shrunk so that its two float64 copies take at most `work_bytes`. The 5 Dec v2
    run, with 3,200 atoms, ran out of GPU memory without these bounds."""
    from candidate_b_freeform import FreeFormFFTF6
    from spherex_joint_operator import ExposureNormalEq
    from stage1_solver import _atoms_to_detector

    H, W = exp.y.shape
    N = atoms.n_atoms
    op = exp.f6_op or FreeFormFFTF6(exp.basis, H, W, device=device)
    exp.f6_op = op
    p_xy, C_det, _, f_fac = _atoms_to_detector(atoms, exp, 0.0)
    f64 = torch.float64
    dev = op.device
    valid = torch.as_tensor(np.asarray(exp.mask, bool).ravel(), device=dev)
    var = torch.as_tensor(np.asarray(exp.var0, np.float64).ravel(), device=dev)
    w = torch.where(valid, 1.0 / var.clamp(min=1e-30), torch.zeros_like(var))
    y = torch.as_tensor(np.asarray(exp.y, np.float64).ravel(), device=dev)
    y = torch.where(valid, y, torch.zeros_like(y))
    P = H * W
    elem = torch.finfo(op.dtype).bits // 8
    col_dev = dev
    if dev.type == "cuda":
        free, _ = torch.cuda.mem_get_info(dev)
        if N * P * elem > columns_frac * free:
            col_dev = torch.device("cpu")
    chunk = int(max(1024, min(chunk, work_bytes // max(2 * 8 * N, 1))))
    M = torch.empty((N, P), dtype=op.dtype, device=col_dev)
    S1 = torch.zeros((1, op.Q1), device=dev, dtype=op.dtype)
    S1[0, 0] = 1.0
    with torch.no_grad():
        for n in range(N):
            img = op.forward(
                torch.as_tensor(p_xy[n : n + 1], device=dev, dtype=op.dtype),
                torch.as_tensor(C_det[n : n + 1], device=dev, dtype=op.dtype),
                S1,
            )
            M[n] = (img.reshape(-1) * float(f_fac[n])).to(col_dev)
        G = torch.zeros((N, N), dtype=f64, device=dev)
        b = torch.zeros((N,), dtype=f64, device=dev)
        mw = torch.zeros((N,), dtype=f64, device=dev)
        for c0 in range(0, P, chunk):
            Mc = M[:, c0 : c0 + chunk].to(dev, f64)
            WMc = Mc * w[None, c0 : c0 + chunk]
            G += WMc @ Mc.T
            b += WMc @ y[c0 : c0 + chunk]
            mw += WMc.sum(1)
        del M
        ws = float(w.sum())
        yWy = float((w * y * y).sum())
        if exp.bg_free and ws > 1e-30:
            G -= torch.outer(mw, mw) / ws
            b -= mw * (float((w * y).sum()) / ws)
            yWy -= float((w * y).sum()) ** 2 / ws
    G_np = 0.5 * (G + G.T).cpu().numpy()
    b_np = b.cpu().numpy()
    ev, U = np.linalg.eigh(G_np)
    ev_max = float(ev.max()) if ev.size else 0.0
    if ev_max > 1e-24:
        keep = ev > 1e-12 * ev_max
        sq = np.sqrt(ev[keep])
        L_fac = sq[:, None] * U[:, keep].T
        y_tgt = (U[:, keep].T @ b_np) / sq
    else:
        L_fac = np.zeros((0, N))
        y_tgt = np.zeros((0,))
    return ExposureNormalEq(
        name=exp.name,
        kind=kind,
        G=G_np,
        b=b_np,
        trans_nl=trans_nl,
        L_factor=L_fac,
        y_target=y_tgt,
        chi2_free=yWy - float(y_tgt @ y_tgt),
        dof_free=int(valid.sum()) - int(bool(exp.bg_free)) - int(L_fac.shape[0]),
        group=group,
        n_pix=int(valid.sum()),
    )


def build_normal_eqs(
    atoms,
    bb,
    spx,
    ln_lam,
    d_ln_lam,
    device: str,
    curve_dir=None,
    shape_modes: tuple[str, ...] = (),
    shape_iters: int = 0,
) -> list[Any]:
    """Background-profiled normal equations of broadband [(exposure, filter)] and SPHEREx bundles.

    With `shape_modes`, each broadband atom's shape modes are nuisance columns
    (`shape_mode_normal_eqs.normal_eq_shape_modes`): each exposure's `G`, `b` profile them for that exposure
    alone, and `learned_rest_frame.profile_nuisance` shares them over a filter's exposures. SPHEREx pixels do
    not resolve the shapes and get none.

    With `shape_iters` > 0 each filter's atom shapes are first refitted by up to that many Gauss-Newton steps
    on the filter's exposures (`shape_mode_normal_eqs.gauss_newton_shapes`, template-free), so the modes
    expand about each atom's own shape in that filter. A step that raises the filter's free-flux chi2 (modes
    shared) is undone and the next one halved."""
    N = atoms.n_atoms
    eqs = []
    filters = sorted({f.upper() for _, f in bb})
    bp = (
        build_broadband_bandpass_set(
            filters, ln_lam=ln_lam, d_ln_lam=d_ln_lam, curve_dir=curve_dir
        )
        if filters
        else None
    )
    if shape_iters > 0 and not shape_modes:
        raise ValueError("shape_iters needs shape_modes")
    atoms_by_filter = {f: atoms for f in filters}
    if shape_iters > 0:
        from shape_mode_normal_eqs import gauss_newton_shapes, normal_eq_shape_modes

        from learned_rest_frame import profile_nuisance

        for f in filters:
            t = bp.trans[filters.index(f)][None, :].expand(N, -1).contiguous()
            group = [exp for exp, g in bb if g.upper() == f]
            a, best, scale = atoms, None, 1.0
            for it in range(shape_iters + 1):
                eqs_f = [
                    normal_eq_shape_modes(
                        a,
                        exp,
                        t,
                        kind="broadband",
                        device=device,
                        modes=tuple(shape_modes),
                        group=f,
                    )
                    for exp in group
                ]
                (m,) = profile_nuisance(eqs_f)
                rchi2 = m.chi2_free / max(m.dof_free, 1)
                if best is not None and m.chi2_free > best[1]:
                    print(
                        f"[shapes] {f} step {it}: free rchi2 {rchi2:.4g} > {best[1] / max(m.dof_free, 1):.4g}, "
                        f"undone; step x{0.5 * scale:g}",
                        flush=True,
                    )
                    a, eqs_f, scale = best[0], best[2], 0.5 * scale
                else:
                    best = (a, m.chi2_free, eqs_f)
                    print(f"[shapes] {f} step {it}: free rchi2 {rchi2:.4g}", flush=True)
                if it == shape_iters:
                    break
                a, info = gauss_newton_shapes(a, eqs_f, step_scale=scale)
                print(f"[shapes] {f} step {it} -> {it + 1}: {info}", flush=True)
            for exp in group:
                exp.f6_op = None
            atoms_by_filter[f] = best[0]
    for exp, f in bb:
        t = bp.trans[filters.index(f.upper())][None, :].expand(N, -1).contiguous()
        if shape_modes:
            from shape_mode_normal_eqs import normal_eq_shape_modes

            eqs.append(
                normal_eq_shape_modes(
                    atoms_by_filter[f.upper()],
                    exp,
                    t,
                    kind="broadband",
                    device=device,
                    modes=tuple(shape_modes),
                    group=f.upper(),
                )
            )
        else:
            eqs.append(
                normal_eq_torch(
                    atoms, exp, t, kind="broadband", device=device, group=f.upper()
                )
            )
        exp.f6_op = (
            None  # the operator of a large cutout holds GPU memory; rebuilt on demand
        )
    for b in spx:
        t, _, _ = build_spherex_atom_lvf_trans(
            b, atoms.pos_sky, ln_lam, d_ln_lam, vel_sky=atoms.vel_sky
        )
        eqs.append(
            normal_eq_torch(
                atoms,
                b.exposure,
                t,
                kind="spherex_lvf",
                device=device,
                group="spherex_lvf",
            )
        )
    return eqs


def heldout_pixel_chi2(
    model, atoms, fit, targets, ln_lam, d_ln_lam, ref_rest, device, curve_dir=None
) -> dict[str, Any]:
    """Reduced chi2 per held-out exposure on its pixels (background profiled), vs a constant-background null."""
    rows = []
    z = fit["z"].detach().cpu().numpy()
    tau = fit["tau"].detach().cpu().numpy()
    w = fit["w"].detach().cpu().numpy()
    for tgt, fname in targets:
        pred, _ = predict_exposure_from_spectral_fit(
            model,
            atoms,
            z,
            tau,
            w,
            tgt,
            filter_name=fname,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest_ln_grid=ref_rest,
            profile_background=True,
            device=device,
            curve_dir=curve_dir,
        )
        e = tgt.exposure if isinstance(tgt, SpherexExposureBundle) else tgt
        ok = e.mask
        wp = 1.0 / np.maximum(np.asarray(e.var0[ok], np.float64), 1e-30)
        y = np.asarray(e.y[ok], np.float64)
        null = float(np.sum(wp * y) / max(float(np.sum(wp)), 1e-30))
        pulls = (y - pred[ok]) * np.sqrt(wp)
        rows.append(
            {
                "name": e.name,
                "kind": "spherex_lvf"
                if isinstance(tgt, SpherexExposureBundle)
                else "broadband",
                "filter": None if isinstance(tgt, SpherexExposureBundle) else fname,
                "n_pix": int(ok.sum()),
                "chi2_model": float(np.mean(pulls**2)),
                "chi2_bg_null": float(np.mean(wp * (y - null) ** 2)),
                "pull_nmad": float(
                    1.4826 * np.median(np.abs(pulls - np.median(pulls)))
                ),
            }
        )

    def med(kind: str, key: str, filt: str | None = None) -> float | None:
        v = [
            r[key]
            for r in rows
            if r["kind"] == kind and (filt is None or r["filter"] == filt)
        ]
        return float(np.median(v)) if v else None

    filters = sorted({r["filter"] for r in rows if r["kind"] == "broadband"})
    return {
        "spherex_median_chi2": med("spherex_lvf", "chi2_model"),
        "spherex_median_null": med("spherex_lvf", "chi2_bg_null"),
        "f200w_median_chi2": med("broadband", "chi2_model", "F200W"),
        "f200w_median_null": med("broadband", "chi2_bg_null", "F200W"),
        "broadband_median_chi2": med("broadband", "chi2_model"),
        "broadband_median_null": med("broadband", "chi2_bg_null"),
        "broadband_by_filter": {
            f: {
                "median_chi2": med("broadband", "chi2_model", f),
                "median_null": med("broadband", "chi2_bg_null", f),
            }
            for f in filters
        },
        "exposures": rows,
    }


def stage1_fit_quality(exposures, models) -> list[dict[str, Any]]:
    """Reduced chi2 of Stage One's model of each of its exposures, on the unmasked pixels."""
    rows = []
    for e, m in zip(exposures, models):
        ok = np.asarray(e.mask, bool)
        wp = 1.0 / np.maximum(np.asarray(e.var0, np.float64)[ok], 1e-30)
        r = np.asarray(e.y, np.float64)[ok] - np.asarray(m, np.float64)[ok]
        rows.append(
            {
                "name": e.name,
                "n_pix": int(ok.sum()),
                "chi2_model": float(np.mean(wp * r * r)),
            }
        )
    return rows


def scoreboard_row(rec: dict[str, Any]) -> dict[str, Any]:
    """An arm's headline numbers: held-out SPHEREx pixel chi2 (and its constant-background null), held-out
    broadband ln(model / free flux) per filter, and spec-z scores (the anchored arm's from cross-fitted fits)."""
    hp = rec["heldout_pixels"]

    def sz(d: dict[str, Any] | None) -> dict[str, Any]:
        d = d or {}
        return {
            k: {
                f: d.get(k, {}).get(f)
                for f in ("n", "median_dz", "nmad", "outlier_frac_0p15")
            }
            for k in ("galaxies", "cluster")
        }

    row = {
        "heldout_spherex_chi2": hp["spherex_median_chi2"],
        "heldout_spherex_null": hp["spherex_median_null"],
        "heldout_flux_ln_ratio": rec["heldout_flux_ratio"],
        "specz": sz(rec.get("specz")),
        "train_chi2_whitened": rec["train_chi2_whitened"],
    }
    if "specz_refit" in rec:
        row["specz_refit"] = sz(rec["specz_refit"])
    return row


def scoreboard_lines(board: dict[str, dict[str, Any]]) -> list[str]:
    """One line per arm, then one per held-out broadband filter (NMAD of ln(model / free flux))."""

    def f(v: Any, fmt: str = ".3g") -> str:
        return "-" if v is None else format(v, fmt)

    lines = []
    for arm, r in board.items():
        g, c = r["specz"]["galaxies"], r["specz"]["cluster"]
        lines.append(
            f"{arm}: SPHEREx held-out chi2 {f(r['heldout_spherex_chi2'])} (null {f(r['heldout_spherex_null'])}); "
            f"spec-z galaxies n {f(g['n'], '.0f')} nmad {f(g['nmad'])} outliers {f(g['outlier_frac_0p15'])} "
            f"bias {f(g['median_dz'])}; cluster n {f(c['n'], '.0f')} nmad {f(c['nmad'])} bias {f(c['median_dz'])}"
        )
    filters = sorted({k for r in board.values() for k in r["heldout_flux_ln_ratio"]})
    for flt in filters:
        cells = []
        for arm, r in board.items():
            v = r["heldout_flux_ln_ratio"].get(flt, {})
            cells.append(
                f"{arm} {f(v.get('median_ln_ratio'))}/{f(v.get('nmad_ln_ratio'))} (n {f(v.get('n'), '.0f')})"
            )
        lines.append(f"{flt} ln(model/free) median/nmad: " + "; ".join(cells))
    return lines


_STAGE1_KEYS = (
    "splits",
    "ra0",
    "dec0",
    "half_arcsec",
    "max_bb_per_filter",
    "bb_margin_arcsec",
    "max_atoms",
    "s1_rounds",
    "s1_births",
)


def save_stage1(path, atoms, exposures, reg_bb, s1, n_stage1, key) -> None:
    """Stage One's kept atoms, every broadband exposure's sky shift (registration and Stage One's own), its
    summary and the arguments it depends on, to one npz."""
    meta = {
        "key": key,
        "reg_bb": reg_bb,
        "s1": s1,
        "n_stage1": int(n_stage1),
        "shifts": {
            e.name: list(getattr(e.wcs, "extra_shift_sky", (0.0, 0.0)))
            for e in exposures
        },
    }
    arr = {
        k: getattr(atoms, k)
        for k in ("pos_sky", "vel_sky", "cov_sky", "is_point", "weights", "birth_order")
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, meta=np.array(json.dumps(meta, default=float)), **arr)


def load_stage1(path, exposures, key):
    """Inverse of `save_stage1`: fails closed when the arguments or the exposures differ."""
    from stage1_solver import SkyAtoms

    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    want = json.loads(json.dumps(key, default=float))
    if meta["key"] != want:
        raise SystemExit(f"{path} was made with {meta['key']}, this run has {want}")
    names = [e.name for e in exposures]
    if sorted(meta["shifts"]) != sorted(names):
        raise SystemExit(f"{path} holds other exposures than this run's")
    for e in exposures:
        e.wcs.extra_shift_sky = tuple(float(v) for v in meta["shifts"][e.name])
    atoms = SkyAtoms(
        pos_sky=d["pos_sky"],
        vel_sky=d["vel_sky"],
        cov_sky=d["cov_sky"],
        is_point=d["is_point"],
        weights=d["weights"],
        birth_order=d["birth_order"],
    )
    return atoms, meta["reg_bb"], meta["s1"], int(meta["n_stage1"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", required=True)
    ap.add_argument(
        "--psflib-dir", default="/arc/projects/astroai/torchsky/calib/psflib/v1"
    )
    ap.add_argument(
        "--truth", default="", help="NED spec-z JSON (smacs0723_specz_ned_truth.json)"
    )
    ap.add_argument("--ra0", type=float, default=SMACS_RA0_DEG)
    ap.add_argument("--dec0", type=float, default=SMACS_DEC0_DEG)
    ap.add_argument("--half-arcsec", type=float, default=16.0)
    ap.add_argument("--max-bb-per-filter", type=int, default=3)
    ap.add_argument("--max-spx-per-det", type=int, default=16)
    ap.add_argument("--max-spx-tune-per-det", type=int, default=4)
    ap.add_argument("--max-atoms", type=int, default=0, help="0: every Stage-One atom")
    ap.add_argument(
        "--bb-margin-arcsec",
        type=float,
        default=8.0,
        help="broadband cutouts (Stage One) extend this far beyond the scored box",
    )
    ap.add_argument("--s1-rounds", type=int, default=12)
    ap.add_argument(
        "--s1-births", type=int, default=0, help="births per Stage-One round, 0: no cap"
    )
    ap.add_argument(
        "--arms", nargs="+", default=["frozen", "learned", "learned_anchored"]
    )
    ap.add_argument("--parameterization", choices=["direct", "field"], default="direct")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument(
        "--start",
        choices=["zero", "deblended"],
        default="zero",
        help="where every population fit starts: all atoms at zero flux, or each atom from its own "
        "deblended fluxes with all neighbours free (learned_rest_frame.deblended_start)",
    )
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--roughness", type=float, default=1.0)
    ap.add_argument("--gauge", type=float, default=10.0)
    ap.add_argument(
        "--anchor-warmup",
        type=int,
        default=2,
        help="anchored arm: rounds in which only anchored atoms shape the templates",
    )
    ap.add_argument(
        "--anchor-gauge",
        type=float,
        default=0.0,
        help="anchored arm: shift-gauge weight registered on the templates when the warmup ends (0 = off)",
    )
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--match-radius", type=float, default=0.8)
    ap.add_argument(
        "--filter-curves",
        default="measured",
        help="'measured' (filter_curves/ next to the scripts), 'tophat', or a directory of throughput files",
    )
    ap.add_argument(
        "--discrepancy",
        action="store_true",
        help="weigh each filter / instrument by its free-flux reduced chi2 (model-discrepancy variance)",
    )
    ap.add_argument(
        "--flux-floor",
        default="0",
        help="fractional flux error per broadband filter, shared by its exposures and marginalised in the "
        "training likelihood: a number; 'ml' (maximum likelihood, alternated with frozen-template fits, for "
        "every arm); 'ml-arm' (the learned arms estimate their own, alternated with learned fits)",
    )
    ap.add_argument(
        "--learned-floor-init",
        choices=["frozen", "eps0"],
        default="frozen",
        help="ml-arm: start the learned arms' floor estimate from the frozen arm's floor, or from 0.1 as the "
        "frozen arm does (the frozen floor also absorbs the hand templates' mismatch)",
    )
    ap.add_argument(
        "--shape-modes",
        nargs="*",
        default=[],
        choices=["shift", "cov", "size2"],
        help="per-atom shape modes profiled in every broadband filter (shared by its exposures): position "
        "(shift), intrinsic covariance (cov), second-order size (size2); the scene model fits each atom's "
        "shape per filter, so morphology errors stay out of its fluxes",
    )
    ap.add_argument(
        "--shape-iters",
        type=int,
        default=0,
        help="Gauss-Newton steps that refit each atom's shape per broadband filter before the shape modes are "
        "taken (template-free; needs --shape-modes)",
    )
    ap.add_argument(
        "--fit-data",
        choices=["all", "spherex"],
        default="all",
        help="'all': train on the broadband and SPHEREx training exposures; 'spherex': train on SPHEREx alone "
        "(Stage One's JWST atoms fix positions and shapes) and score every JWST exposure as held out",
    )
    ap.add_argument(
        "--stage1-cache",
        default="",
        help="npz of Stage One's atoms and broadband exposure shifts: loaded when it exists (Stage One is "
        "skipped), written after Stage One otherwise",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_all = time.perf_counter()
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"

    if a.filter_curves == "tophat":
        curve_dir = None
    elif a.filter_curves == "measured":
        curve_dir = FILTER_CURVE_DIR
    else:
        curve_dir = Path(a.filter_curves)
    sp = json.loads(Path(a.splits).read_text())
    psflib = a.psflib_dir if os.path.isdir(a.psflib_dir) else None
    bb_train, stage1_exps, bb_f200, spx_train, spx_tune = load_s2_spherex_inputs(
        sp,
        ra0=a.ra0,
        dec0=a.dec0,
        half_arcsec=a.half_arcsec,
        psflib=psflib,
        bb_margin_arcsec=a.bb_margin_arcsec,
        max_bb_per_filter=a.max_bb_per_filter,
        max_spx_per_det=a.max_spx_per_det,
        max_spx_tune_per_det=a.max_spx_tune_per_det,
    )
    print(
        f"[learned] {len(bb_train)} broadband train, {len(bb_f200)} F200W unseen, {len(spx_train)} SPHEREx train, "
        f"{len(spx_tune)} SPHEREx tune",
        flush=True,
    )
    if not stage1_exps or not spx_train:
        raise SystemExit("Insufficient overlapping JWST or SPHEREx cutouts.")
    s1_key = {k: getattr(a, k) for k in _STAGE1_KEYS}
    shifted = stage1_exps + bb_f200  # the exposures registration and Stage One move
    if a.stage1_cache and os.path.exists(a.stage1_cache):
        atoms, reg_bb, s1, n_stage1 = load_stage1(a.stage1_cache, shifted, s1_key)
        print(
            f"[learned] Stage One loaded from {a.stage1_cache}: {atoms.n_atoms} atoms",
            flush=True,
        )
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
            # Stage One's own pixel fit (free flux per band): the floor the spectral fit can reach on these
            # pixels
            "exposures": stage1_fit_quality(stage1_exps, res_s1.models),
        }
        if a.stage1_cache:
            save_stage1(a.stage1_cache, atoms, shifted, reg_bb, s1, n_stage1, s1_key)
            print(f"[learned] Stage One saved to {a.stage1_cache}", flush=True)
    print(
        f"[learned] Stage One converged={s1['converged']} after {s1['rounds']} rounds; median broadband "
        f"reduced chi2 {np.median([r['chi2_model'] for r in s1['exposures']]):.2f}",
        flush=True,
    )
    print(f"[learned] Stage One: {n_stage1} atoms, kept {atoms.n_atoms}", flush=True)
    # training and held-out broadband: under --fit-data spherex every JWST exposure is held out
    bb_fit = list(bb_train) if a.fit_data == "all" else []
    bb_held = [(e, "F200W") for e in bb_f200]
    if a.fit_data == "spherex":
        bb_held = list(bb_train) + bb_held

    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.72, lam_max_um=11.5, n_grid=1024, dtype=torch.float64, device=dev
    )
    ref_rest = torch.linspace(
        math.log(0.72) - math.log(3.6),
        math.log(11.5),
        64,
        dtype=torch.float64,
        device=dev,
    )
    t0 = time.perf_counter()
    shape_modes = tuple(a.shape_modes)
    tr_eqs = build_normal_eqs(
        atoms,
        bb_fit,
        spx_train,
        ln_lam,
        d_ln,
        dev,
        curve_dir,
        shape_modes if bb_fit else (),
        shape_iters=a.shape_iters if bb_fit else 0,
    )
    support_leak = max(
        (float(getattr(eq, "support_leak_max", 0.0)) for eq in tr_eqs), default=0.0
    )
    if shape_modes and bb_fit:
        # each filter's shape modes shared by its exposures and profiled exactly: one equation per filter
        tr_eqs = profile_nuisance(tr_eqs)
        print(
            f"[learned] shape modes {list(shape_modes)} profiled per filter "
            f"({time.perf_counter() - t0:.0f} s, max support leak {support_leak:.1e})",
            flush=True,
        )
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref_rest)
    common = dict(
        rounds=a.rounds, polish_steps=a.steps, roughness=a.roughness, start=a.start
    )
    floors: dict[str, Any] = {}
    floor_traces: dict[str, list[dict[str, float]]] = {}
    if a.flux_floor in ("ml", "ml-arm"):
        frozen0 = make_smacs_four_latent_spectral_model(dtype=torch.float64, device=dev)
        floors["frozen"], floor_traces["frozen"] = estimate_flux_floor(
            tr_eqs,
            lambda s: fit_population(
                frozen0,
                s,
                cfg=PopulationFitConfig(learn_templates=False, **common),
                **kw,
            ),
            frozen0,
            device=dev,
            discrepancy=a.discrepancy,
            **kw,
        )
        print(
            f"[learned] flux floor (ML, frozen): {json.dumps(floor_traces['frozen'])}",
            flush=True,
        )
    else:
        floors["frozen"] = float(a.flux_floor)
    tr_sys = WhitenedSystem.from_normal_eqs(
        tr_eqs,
        d_ln,
        device=dev,
        discrepancy=a.discrepancy,
        flux_floor=floors["frozen"],
    )
    # free-flux reduced chi2 per exposure: the floor any spectral model can reach on its pixels
    free_fit = [
        {
            "name": eq.name,
            "group": eq.group,
            "chi2_free": eq.chi2_free,
            "dof_free": eq.dof_free,
        }
        for eq in tr_eqs
    ]
    groups = sorted({r["group"] for r in free_fit})
    for g in groups:
        rows = [r for r in free_fit if r["group"] == g and r["dof_free"] > 0]
        if rows:
            print(
                f"[learned] free-flux reduced chi2 {g}: "
                f"{sum(r['chi2_free'] for r in rows) / sum(r['dof_free'] for r in rows):.3g}",
                flush=True,
            )
    ho_eqs = build_normal_eqs(
        atoms,
        bb_held,
        spx_tune,
        ln_lam,
        d_ln,
        dev,
        curve_dir,
        shape_modes,
        shape_iters=a.shape_iters,
    )
    if shape_modes:
        ho_eqs = profile_nuisance(ho_eqs)
    ho_sys = WhitenedSystem.from_normal_eqs(ho_eqs, d_ln, device=dev)
    print(
        f"[learned] normal equations: train {tr_sys.n_exp} exposures / {tr_sys.L.shape[0]} rows, held-out "
        f"{ho_sys.n_exp} ({time.perf_counter() - t0:.0f}s)",
        flush=True,
    )
    heldout_targets = [(b, None) for b in spx_tune] + bb_held
    train_targets = [(b, None) for b in spx_train] + bb_fit

    matches: dict[int, dict[str, float]] = {}
    if a.truth:
        truth = json.loads(Path(a.truth).read_text())
        matches = match_atoms_to_specz(
            atoms.pos_sky,
            truth,
            ra0_deg=a.ra0,
            dec0_deg=a.dec0,
            radius_arcsec=a.match_radius,
        )
        print(
            f'[learned] xmatcher: {len(matches)} of {atoms.n_atoms} atoms have a spec-z within {a.match_radius}"',
            flush=True,
        )

    def hand() -> Any:
        return make_smacs_four_latent_spectral_model(dtype=torch.float64, device=dev)

    def learned_model() -> LearnedRestFrameSpectra:
        return LearnedRestFrameSpectra.from_templates(
            hand(), parameterization=a.parameterization
        )

    u_grid = torch.linspace(
        math.log(0.1), math.log(12.0), 1200, dtype=torch.float64, device=dev
    )
    densities: dict[str, np.ndarray] = {"u": u_grid.cpu().numpy()}
    out: dict[str, Any] = {
        "experiment": "stage_s2_spherex_learned_rest_frame",
        "args": vars(a),
        "n_stage1_atoms": n_stage1,
        "fit_data": a.fit_data,
        "stage1": s1,
        "n_atoms": atoms.n_atoms,
        "registration_bb": reg_bb,
        "train_exposures": tr_sys.names,
        "heldout_exposures": ho_sys.names,
        "n_specz_matched": len(matches),
        "free_flux_fit": free_fit,
        "discrepancy": bool(a.discrepancy),
        "var_scale": dict(zip(tr_sys.names, tr_sys.var_scale.cpu().numpy().tolist())),
        "flux_floor": floors,
        "flux_floor_trace": floor_traces,
        "shape_modes": list(shape_modes),
        "shape_iters": a.shape_iters,
        "start": a.start,
        "shape_mode_support_leak_max": support_leak,
        "arms": {},
    }

    def score(model, fit) -> dict[str, Any]:
        """Train and held-out scores of one fit: whitened chi2 and per-exposure pixel chi2."""
        return {
            "train_chi2_whitened": fit["chi2_train_total"],
            "heldout_chi2_whitened": system_chi2(
                model, ho_sys, fit["z"], fit["tau"], fit["w"], **kw
            )
            .cpu()
            .numpy()
            .tolist(),
            "heldout_pixels": heldout_pixel_chi2(
                model,
                atoms,
                fit,
                heldout_targets,
                ln_lam,
                d_ln,
                ref_rest,
                dev,
                curve_dir,
            ),
            # unseen F200W fluxes against its free fluxes: the spectra alone, without the morphology misfit
            "heldout_flux_ratio": heldout_flux_ratios(model, ho_sys, ho_eqs, fit, **kw),
            # the same on the training pixels: how far the scene model is from the noise where it was fitted
            "train_pixels": heldout_pixel_chi2(
                model, atoms, fit, train_targets, ln_lam, d_ln, ref_rest, dev, curve_dir
            ),
        }

    def mean_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Fold means of the scores (medians averaged; per-exposure lists averaged element-wise)."""
        out_m: dict[str, Any] = {
            "train_chi2_whitened": float(
                np.mean([r["train_chi2_whitened"] for r in rows])
            ),
            "heldout_chi2_whitened": np.mean(
                [r["heldout_chi2_whitened"] for r in rows], 0
            ).tolist(),
        }
        out_m["heldout_flux_ratio"] = {
            g: {
                k: float(np.mean([r["heldout_flux_ratio"][g][k] for r in rows]))
                for k in rows[0]["heldout_flux_ratio"][g]
            }
            for g in rows[0]["heldout_flux_ratio"]
        }
        for key in ("heldout_pixels", "train_pixels"):
            first = rows[0][key]
            out_m[key] = {
                k: (
                    float(np.mean([r[key][k] for r in rows]))
                    if first[k] is not None
                    and k != "exposures"
                    and not isinstance(first[k], dict)
                    else first[k]
                )
                for k in first
            }
            out_m[key]["broadband_by_filter"] = {
                f: {
                    kk: float(
                        np.mean([r[key]["broadband_by_filter"][f][kk] for r in rows])
                    )
                    for kk in first["broadband_by_filter"][f]
                }
                for f in first["broadband_by_filter"]
            }
            out_m[key]["fold_mean_of"] = len(rows)
        return out_m

    out["filter_curves"] = str(curve_dir) if curve_dir is not None else "tophat"

    def learned_system(model: LearnedRestFrameSpectra) -> WhitenedSystem:
        """Training system of the learned arms. Under 'ml-arm' the flux floor is estimated by alternating
        with fits of the learned model itself (warm-started in place) from the frozen floor or from 0.1
        (`--learned-floor-init`), once; the
        anchored arm reuses it (anchors fix the gauge, not how closely the spectra can match the fluxes)."""
        if a.flux_floor != "ml-arm":
            return tr_sys
        if "learned" not in floors:
            floors["learned"], floor_traces["learned"] = estimate_flux_floor(
                tr_eqs,
                lambda s: fit_population(
                    model,
                    s,
                    cfg=PopulationFitConfig(
                        learn_templates=True, gauge=a.gauge, **common
                    ),
                    **kw,
                ),
                model,
                eps0=floors["frozen"] if a.learned_floor_init == "frozen" else 0.1,
                device=dev,
                discrepancy=a.discrepancy,
                **kw,
            )
            print(
                f"[learned] flux floor (ML, learned): {json.dumps(floor_traces['learned'])}",
                flush=True,
            )
        return WhitenedSystem.from_normal_eqs(
            tr_eqs,
            d_ln,
            device=dev,
            discrepancy=a.discrepancy,
            flux_floor=floors["learned"],
        )

    for arm in a.arms:
        t_arm = time.perf_counter()
        print(f"[learned] === arm {arm} ===", flush=True)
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
            arm_sys = learned_system(model)
            fit = fit_population(
                model,
                arm_sys,
                cfg=PopulationFitConfig(learn_templates=True, gauge=a.gauge, **common),
                **kw,
            )
            z_scored = fit["z"]
        elif arm == "learned_anchored":
            known = {i: m["z_spec"] for i, m in matches.items()}
            if len(known) < 2 * a.folds:
                print(
                    f"[learned] skip {arm}: {len(known)} spec-z matches is too few for {a.folds} folds",
                    flush=True,
                )
                continue
            arm_sys = learned_system(learned_model())
            cf = cross_fit_anchored(
                learned_model,
                arm_sys,
                known,
                cfg=PopulationFitConfig(
                    learn_templates=True,
                    gauge=0.0,
                    anchor_warmup=a.anchor_warmup,
                    anchor_gauge=a.anchor_gauge,
                    **common,
                ),
                n_folds=a.folds,
                **kw,
            )
            z_scored = cf["z"]
            # every atom refitted without any anchor on each fold's learned templates: the held-out and
            # pixel scores then use no spec-z, like the other arms
            refits = [
                fit_population(
                    f["model"],
                    arm_sys,
                    cfg=PopulationFitConfig(learn_templates=False, **common),
                    **kw,
                )
                for f in cf["fits"]
            ]
            fold_scores = [score(f["model"], r) for f, r in zip(cf["fits"], refits)]
            rec.update(mean_scores(fold_scores))
            rec["scores_by_fold"] = fold_scores
            fit, model = refits[0], cf["fits"][0]["model"]
            if matches:
                # each matched atom's redshift from the refit of the fold that did not anchor it
                z_ref = {}
                for i in matches:
                    for f, r in zip(cf["fits"], refits):
                        if i not in f["anchors"]:
                            z_ref[i] = float(r["z"][i])
                            break
                rec["specz_refit"] = redshift_scores(z_ref, matches)
            rec["folds"] = [
                {
                    "anchors": sorted(f["anchors"]),
                    "train_chi2": f["chi2_train_total"],
                    "history": f["history"],
                }
                for f in cf["fits"]
            ]
            for fi, f in enumerate(cf["fits"]):
                with torch.no_grad():
                    densities[f"{arm}_fold{fi}"] = (
                        f["model"].rest_density(u_grid).cpu().numpy()
                    )
        else:
            raise SystemExit(f"unknown arm {arm}")
        with torch.no_grad():
            if isinstance(model, LearnedRestFrameSpectra):
                densities[arm] = model.rest_density(u_grid).cpu().numpy()
            else:
                densities[arm] = (
                    LearnedRestFrameSpectra.from_templates(model)
                    .rest_density(u_grid)
                    .cpu()
                    .numpy()
                )
        rec["flux_floor"] = floors[
            "learned" if arm != "frozen" and "learned" in floors else "frozen"
        ]
        if "heldout_pixels" not in rec:
            rec.update(score(model, fit))
        zs = z_scored.detach().cpu().numpy()
        rec["atoms"] = [
            {
                "idx": i,
                "x_arcsec": float(atoms.pos_sky[i, 0]),
                "y_arcsec": float(atoms.pos_sky[i, 1]),
                "is_point": bool(atoms.is_point[i]),
                "z_hat": float(zs[i]),
                "tau_hat": float(fit["tau"][i]),
                "w_lat": [float(v) for v in fit["w"][i]],
            }
            for i in range(atoms.n_atoms)
        ]
        if matches:
            rec["specz"] = redshift_scores(
                {i: float(zs[i]) for i in range(atoms.n_atoms)}, matches
            )
        rec["history"] = fit["history"]
        rec["wall_s"] = time.perf_counter() - t_arm
        out["arms"][arm] = rec
        out.setdefault("scoreboard", {})[arm] = scoreboard_row(rec)
        hp = rec["heldout_pixels"]
        sz = rec.get("specz", {})
        print(
            f"[learned] {arm}: SPHEREx tune chi2 {hp['spherex_median_chi2']} (null {hp['spherex_median_null']}), "
            f"F200W {hp['f200w_median_chi2']} (null {hp['f200w_median_null']}), spec-z galaxies {sz.get('galaxies')}, "
            f"cluster {sz.get('cluster')}, F200W ln(model/free flux) {rec['heldout_flux_ratio'].get('F200W')}, "
            f"{rec['wall_s']:.0f}s",
            flush=True,
        )
        # write as we go: a later arm failing keeps the earlier ones
        out["wall_s"] = time.perf_counter() - t_all
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
        np.savez(a.out + ".templates.npz", **densities)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        lam = np.exp(densities["u"])
        arms = [k for k in densities if k != "u" and "_fold" not in k]
        fig, axes = plt.subplots(
            densities[arms[0]].shape[0], 1, figsize=(8, 9), sharex=True
        )
        for k_lat, ax in enumerate(np.atleast_1d(axes)):
            for arm in arms:
                ax.plot(lam, densities[arm][k_lat], label=arm, lw=1)
            ax.axvline(1.6, color="0.7", lw=0.6, ls=":")
            ax.set_xscale("log")
            ax.set_ylabel(f"template {k_lat}")
        np.atleast_1d(axes)[0].legend(fontsize=7)
        np.atleast_1d(axes)[-1].set_xlabel("rest wavelength [um]")
        fig.tight_layout()
        fig.savefig(a.out + ".templates.png", dpi=130)
    except Exception as exc:  # the figure is optional
        print(f"[learned] no figure: {exc}", flush=True)
    for line in scoreboard_lines(out.get("scoreboard", {})):
        print(f"[scoreboard] {line}", flush=True)
    print(
        f"[learned] DONE in {time.perf_counter() - t_all:.0f}s -> {a.out}", flush=True
    )


if __name__ == "__main__":
    main()
