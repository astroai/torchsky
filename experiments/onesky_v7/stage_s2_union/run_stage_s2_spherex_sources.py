"""Stage S2, track A run A2: learned vs frozen rest-frame spectra fitted to SPHEREx alone, on the sources
SPHEREx can measure (ROADMAP_AND_HANDOFF.md 5.14).

A1 (`run_stage_s2_spherex_learned.py --fit-data spherex`) fitted every one of Stage One's 616 JWST atoms to 96
SPHEREx exposures: ~2,000 whitened rows for 616 sources with a redshift, brightness and spectral shape each.
A2 reuses A1's Stage One (`--stage1-cache`, required: same loader arguments) and changes three things:

  sources    only the atoms SPHEREx measures (`spherex_sources.select_measurable`: predicted S/N >=
             `--spx-min-snr` over the training exposures from their JWST free fluxes, every kept neighbour
             free); every other atom's light is one faint-light image per SPHEREx exposure with a free
             amplitude, profiled exactly with the background (`spherex_sources.reduce_to_atoms`)
  data       every SPHEREx exposure of the splits (`--max-spx-per-det`, `--max-spx-tune-per-det`)
  redshifts  each kept atom's redshift likelihood on the grid (`learned_rest_frame.redshift_profiles`), so
             every redshift has an interval and the spec-z scores report how often it holds the truth

Arms as in A1 (frozen, learned, learned_anchored with cross-fitted spec-z anchors), trained on the SPHEREx
training exposures alone. Scored on the held-out SPHEREx tune exposures (pixel chi2 per pixel against the
background + faint-light null), every JWST filter (ln(model / free flux) of the kept atoms; JWST resolves the
other atoms, which keep their own free fluxes there) and spec-z (point and interval scores).

Run A2b (handoff 5.15) adds three options, all off by default so A2 reproduces:

  --exposure-weights moderated  each SPHEREx exposure's variances scaled by its own free-flux reduced chi2,
             shrunk to the population (`spherex_sources.moderated_variance_scales`); the held-out exposures
             take the training prior. Training, redshift intervals and the weighted held-out score use them.
  --bound-tau  every atom's attenuation tau stays within the grid (`PopulationFitConfig.tau_max`)
  --profile-dz  z spacing of the redshift profiles (default: the fit grid's 0.02), from the lower z bound

Run A2d adds `--selection a2d` (the predicted S/N profiles the faint light as the fit does, and SPHEREx must
detect each kept atom: matched-filter S/N >= `--spx-min-snr` on the training exposures, `measured_snr`;
atoms that fail join the faint light and the selection reruns) and `--geometry-check`
(`spherex_geometry.geometry_check`: per SPHEREx exposure, the shift and PSF broadening that best fit its
pixels against the JWST positions; `[geometry]` lines).

Run A2c adds `--diag` (`spherex_diag.source_diagnostics`): per kept atom and arm, its SPHEREx free-flux
spectrum against JWST's prediction, the fit and the best fit at its spec-z, with the chi2 between them
(`[diag]` lines, `<out>.diag.json`, `<out>.diag_<arm>.png`), and every atom's redshift profile.

Writes `<out>` (JSON with `scoreboard`, `selection`, per-arm scores and per-atom redshift intervals) and
`<out>.templates.npz`; the `[scoreboard]` log lines hold the headline numbers.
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
for _d in (
    _HERE,
    _HERE.parent / "protocol_v2",
    _HERE.parent / "test1_f6",
    _HERE.parent / "test2_solver",
    _HERE.parent / "test3_spectra",
):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from audit_headers_s2 import SMACS_DEC0_DEG, SMACS_RA0_DEG  # noqa: E402
from learned_rest_frame import (  # noqa: E402
    LearnedRestFrameSpectra,
    PopulationFitConfig,
    WhitenedSystem,
    cross_fit_anchored,
    fit_population,
    heldout_flux_ratios,
    merge_broadband_groups,
    redshift_profiles,
)
from run_stage_s2_spherex_learned import (  # noqa: E402
    _STAGE1_KEYS,
    build_normal_eqs,
    load_stage1,
)
from run_stage_s2_spherex_real import load_s2_spherex_inputs  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402
from specz_xmatch import (  # noqa: E402
    match_atoms_to_specz,
    redshift_interval_scores,
    redshift_scores,
)
from spherex_diag import plot_diagnostics, source_diagnostics  # noqa: E402
from spherex_joint_operator import FILTER_CURVE_DIR, make_shared_ln_lambda_grid  # noqa: E402
from spherex_geometry import geometry_check, summarise_geometry  # noqa: E402
from spherex_sources import (  # noqa: E402
    broadband_free_fluxes,
    interpolation_error_fraction,
    measured_snr,
    moderated_variance_scales,
    pixel_chi2,
    predicted_fluxes_and_variance,
    predicted_spherex_fluxes,
    reduce_to_atoms,
    reduce_with_priors,
    select_measurable,
)


def subset_atoms(atoms, keep: np.ndarray):
    """The atoms `keep` of a SkyAtoms, in that order."""
    from stage1_solver import SkyAtoms

    return SkyAtoms(
        pos_sky=atoms.pos_sky[keep],
        vel_sky=atoms.vel_sky[keep],
        cov_sky=atoms.cov_sky[keep],
        is_point=atoms.is_point[keep],
        weights=atoms.weights[keep],
        birth_order=atoms.birth_order[keep],
    )


def _fmt(v: Any, spec: str = ".3g") -> str:
    return (
        "n/a"
        if v is None or (isinstance(v, float) and not math.isfinite(v))
        else format(v, spec)
    )


def scoreboard_row(rec: dict[str, Any]) -> dict[str, Any]:
    """An arm's headline numbers."""
    hp, tp = rec["heldout_spherex"], rec["train_spherex"]
    row = {
        "spherex_heldout_chi2": hp["spherex_median_chi2"],
        "spherex_heldout_null": hp["spherex_median_null"],
        "spherex_train_chi2": tp["spherex_median_chi2"],
        "spherex_heldout_dchi2": hp.get("spherex_dchi2_weighted"),
        "spherex_heldout_npix": hp.get("spherex_n_pix"),
        "n_zero_flux": rec.get("n_zero_flux"),
        "jwst_ln_ratio": rec["jwst_flux_ratio"],
        "specz": {k: rec["specz"][k] for k in ("galaxies", "cluster")},
        "specz_interval": {
            k: rec["specz_interval"][k] for k in ("galaxies", "cluster")
        },
    }
    if "specz_refit" in rec:
        row["specz_refit"] = {k: rec["specz_refit"][k] for k in ("galaxies", "cluster")}
    return row


def scoreboard_lines(board: dict[str, dict[str, Any]]) -> list[str]:
    """Plain lines of the scoreboard: per arm SPHEREx chi2 and spec-z, then JWST per filter."""
    lines = []
    for arm, r in board.items():
        parts = [
            f"{arm}: SPHEREx held-out chi2 {_fmt(r['spherex_heldout_chi2'])} (null "
            f"{_fmt(r['spherex_heldout_null'])}; train {_fmt(r['spherex_train_chi2'])}), "
            f"summed dchi2 vs null {_fmt(r.get('spherex_heldout_dchi2'), '+.4g')} over "
            f"{_fmt(r.get('spherex_heldout_npix'), '.0f')} px; atoms at zero flux "
            f"{_fmt(r.get('n_zero_flux'), '.0f')}"
        ]
        for k in ("galaxies", "cluster"):
            s, iv = r["specz"].get(k, {}), r["specz_interval"].get(k, {})
            if not s.get("n"):
                parts.append(f"{k} n=0")
                continue
            parts.append(
                f"{k} n={s['n']:.0f} bias {_fmt(s['median_dz'], '+.3f')} NMAD {_fmt(s['nmad'], '.3f')} "
                f"outliers {_fmt(s['outlier_frac_0p15'], '.2f')} | in 68% {_fmt(iv.get('coverage_68'), '.2f')} "
                f"in 95% {_fmt(iv.get('coverage_95'), '.2f')} sigma {_fmt(iv.get('median_sigma'), '.3f')}"
            )
        lines.append("; ".join(parts))
        for f, v in sorted(r["jwst_ln_ratio"].items()):
            lines.append(
                f"{arm} {f}: ln(model/free) {_fmt(v.get('median_ln_ratio'), '+.2f')} "
                f"NMAD {_fmt(v.get('nmad_ln_ratio'), '.2f')} (n {v.get('n', 0):.0f})"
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
    ap.add_argument("--bb-margin-arcsec", type=float, default=8.0)
    ap.add_argument(
        "--max-spx-per-det", type=int, default=10**6, help="default: every one"
    )
    ap.add_argument(
        "--max-spx-tune-per-det", type=int, default=10**6, help="default: every one"
    )
    # Stage One's arguments: only to check that the cache was made with them
    ap.add_argument("--max-atoms", type=int, default=0)
    ap.add_argument("--s1-rounds", type=int, default=12)
    ap.add_argument("--s1-births", type=int, default=64)
    ap.add_argument(
        "--stage1-cache",
        required=True,
        help="Stage One npz of a run with the same loader args",
    )
    ap.add_argument(
        "--spx-min-snr",
        type=float,
        default=5.0,
        help="predicted SPHEREx S/N a kept atom keeps with every kept neighbour free (spherex_sources)",
    )
    ap.add_argument(
        "--arms", nargs="+", default=["frozen", "learned", "learned_anchored"]
    )
    ap.add_argument("--parameterization", choices=["direct", "field"], default="direct")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--start", choices=["zero", "deblended"], default="deblended")
    ap.add_argument("--roughness", type=float, default=1.0)
    ap.add_argument("--gauge", type=float, default=10.0)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument(
        "--exposure-weights",
        choices=["none", "moderated"],
        default="none",
        help="moderated: scale each SPHEREx exposure's variances by its shrunk free-flux reduced chi2 (A2b)",
    )
    ap.add_argument(
        "--bound-tau",
        action="store_true",
        help="keep every atom's attenuation tau within the grid in the polish (A2b)",
    )
    ap.add_argument(
        "--profile-dz",
        type=float,
        default=0.0,
        help="z spacing of the redshift profiles (0: the fit grid)",
    )
    ap.add_argument(
        "--selection",
        choices=["a2", "a2d"],
        default="a2",
        help="a2d: predicted S/N with the faint light profiled, and SPHEREx must detect each kept atom",
    )
    ap.add_argument(
        "--neighbours",
        choices=["faint", "prior"],
        default="faint",
        help="atoms not kept: one faint-light image with a free amplitude per exposure (A2), or each "
        "marginalised with a Gaussian prior on its flux from the JWST photometry (A3)",
    )
    ap.add_argument(
        "--geometry-check",
        action="store_true",
        help="fit a shift and PSF broadening per SPHEREx exposure against the JWST positions (A2d)",
    )
    ap.add_argument(
        "--diag",
        action="store_true",
        help="per-source spectra against JWST and the fits at z_hat and z_spec (A2c)",
    )
    ap.add_argument("--match-radius", type=float, default=0.8)
    ap.add_argument("--filter-curves", default="measured")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_all = time.perf_counter()
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    curve_dir = {"tophat": None, "measured": FILTER_CURVE_DIR}.get(
        a.filter_curves, Path(a.filter_curves)
    )

    if not os.path.exists(a.stage1_cache):
        raise SystemExit(f"{a.stage1_cache} missing: A2 reuses a Stage One made by A1")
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
        f"[sources] {len(bb_train)} JWST train-split + {len(bb_f200)} F200W exposures (all held out), "
        f"{len(spx_train)} SPHEREx train, {len(spx_tune)} SPHEREx tune",
        flush=True,
    )
    if not spx_train or not spx_tune:
        raise SystemExit("no SPHEREx training or held-out exposures")
    s1_key = {k: getattr(a, k) for k in _STAGE1_KEYS}
    atoms, reg_bb, s1, n_stage1 = load_stage1(
        a.stage1_cache, stage1_exps + bb_f200, s1_key
    )
    print(f"[sources] Stage One loaded: {atoms.n_atoms} atoms", flush=True)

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
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref_rest)
    t0 = time.perf_counter()
    bb_held = list(bb_train) + [(e, "F200W") for e in bb_f200]
    bb_eqs = build_normal_eqs(atoms, bb_held, [], ln_lam, d_ln, dev, curve_dir)
    spx_tr_eqs = build_normal_eqs(atoms, [], spx_train, ln_lam, d_ln, dev, curve_dir)
    spx_ho_eqs = build_normal_eqs(atoms, [], spx_tune, ln_lam, d_ln, dev, curve_dir)
    print(
        f"[sources] normal equations of all atoms ({time.perf_counter() - t0:.0f}s)",
        flush=True,
    )

    # which atoms SPHEREx measures, from their JWST free fluxes and the SPHEREx noise model
    free = broadband_free_fluxes(bb_eqs, ln_lam, d_ln)
    prior = a.neighbours == "prior"
    var_tr = var_ho = None
    interp: dict[str, Any] = {}
    if prior:
        # A3: each neighbour's SPHEREx flux ~ N(pred, var) from the JWST filters that see it; the
        # interpolation error from leave-one-filter-out cross-validation on JWST (no SPHEREx pixel)
        interp = interpolation_error_fraction(free)
        pred_tr, var_tr = predicted_fluxes_and_variance(
            spx_tr_eqs, free, ln_lam, d_ln, frac=interp["delta"]
        )
        pred_ho, var_ho = predicted_fluxes_and_variance(
            spx_ho_eqs, free, ln_lam, d_ln, frac=interp["delta"]
        )
        print(
            f"[sources] flux priors: interpolation error fraction {interp['delta']:.3g} from "
            f"{interp['n']} leave-one-filter-out JWST residuals (median z^2 at 0: "
            f"{_fmt(interp.get('median_z2_at_zero'))}); atoms no filter sees: "
            f"{int(np.isinf(var_tr).all(1).sum())}",
            flush=True,
        )
    else:
        pred_tr = predicted_spherex_fluxes(spx_tr_eqs, free, ln_lam, d_ln)
        pred_ho = predicted_spherex_fluxes(spx_ho_eqs, free, ln_lam, d_ln)

    def _reduce(eq: Any, kept: np.ndarray, pred: np.ndarray, var: Any, e: int) -> Any:
        if prior:
            return reduce_with_priors(eq, kept, pred[:, e], var[:, e])
        return reduce_to_atoms(eq, kept, pred[:, e])

    G_tr = [eq.G for eq in spx_tr_eqs]
    excluded = np.zeros(0, dtype=np.int64)
    for it in range(20):
        sel = select_measurable(
            G_tr,
            pred_tr,
            min_snr=a.spx_min_snr,
            device=dev,
            faint=a.selection == "a2d" and not prior,
            exclude=excluded,
            L_list=[eq.L_factor for eq in spx_tr_eqs] if prior else None,
            prior_var=var_tr,
        )
        keep = sel["keep"]
        print(
            f"[sources] {sel['n_candidates']} atoms with isolated predicted S/N >= {a.spx_min_snr:g}; kept "
            f"{keep.size} (S/N with kept neighbours free: median {_fmt(float(np.median(sel['snr'])) if keep.size else None)}, "
            f"min {_fmt(float(sel['snr'].min()) if keep.size else None)})",
            flush=True,
        )
        if keep.size == 0:
            raise SystemExit("no atom is measurable in the SPHEREx training exposures")
        if a.selection != "a2d":
            break
        # A2d: SPHEREx itself must detect each kept atom (matched filter with its predicted spectrum, faint
        # light and background profiled, training exposures only, exposure scales as the fit will use them)
        tr_try = [
            _reduce(eq, keep, pred_tr, var_tr, e) for e, eq in enumerate(spx_tr_eqs)
        ]
        sc_try = {eq.name: 1.0 for eq in tr_try}
        if a.exposure_weights == "moderated":
            v_try, _ = moderated_variance_scales(
                [eq.chi2_free for eq in tr_try], [eq.dof_free for eq in tr_try]
            )
            sc_try = {eq.name: float(v) for eq, v in zip(tr_try, v_try)}
        t_meas = measured_snr(tr_try, pred_tr[keep], scales=sc_try)
        sel["measured_snr"] = t_meas
        bad = keep[t_meas < a.spx_min_snr]
        print(
            f"[sources] selection pass {it}: measured SPHEREx S/N of the kept atoms "
            + ", ".join(f"{int(n)}:{v:.1f}" for n, v in zip(keep, t_meas))
            + (f"; dropped {bad.tolist()}" if bad.size else "; all detected"),
            flush=True,
        )
        if bad.size == 0:
            break
        excluded = np.union1d(excluded, bad)
    else:
        raise SystemExit("the selection did not settle in 20 passes")

    tr_eqs = [_reduce(eq, keep, pred_tr, var_tr, e) for e, eq in enumerate(spx_tr_eqs)]
    ho_spx = [_reduce(eq, keep, pred_ho, var_ho, e) for e, eq in enumerate(spx_ho_eqs)]
    ho_bb = [reduce_to_atoms(eq, keep) for eq in merge_broadband_groups(bb_eqs)]
    # pixel scores need the unscaled systems; the fit sees each exposure at its own variance scale
    tr_raw = WhitenedSystem.from_normal_eqs(tr_eqs, d_ln, device=dev)
    ho_spx_sys = WhitenedSystem.from_normal_eqs(ho_spx, d_ln, device=dev)
    ho_bb_sys = WhitenedSystem.from_normal_eqs(ho_bb, d_ln, device=dev)
    weights: dict[str, Any] = {"mode": a.exposure_weights}
    sc_tr = {eq.name: 1.0 for eq in tr_eqs}
    sc_ho = {eq.name: 1.0 for eq in ho_spx}
    tr_sys = tr_raw
    if a.exposure_weights == "moderated":
        v_tr, prior = moderated_variance_scales(
            [eq.chi2_free for eq in tr_eqs], [eq.dof_free for eq in tr_eqs]
        )
        v_ho, _ = moderated_variance_scales(
            [eq.chi2_free for eq in ho_spx], [eq.dof_free for eq in ho_spx], prior=prior
        )
        sc_tr = {eq.name: float(v) for eq, v in zip(tr_eqs, v_tr)}
        sc_ho = {eq.name: float(v) for eq, v in zip(ho_spx, v_ho)}
        tr_sys = WhitenedSystem.from_normal_eqs(
            tr_eqs, d_ln, device=dev, var_scale=v_tr
        )
        top = sorted(sc_tr.items(), key=lambda kv: -kv[1])[:3]
        weights.update(
            prior_d0=prior[0],
            prior_s0sq=prior[1],
            train_scale_quantiles=np.percentile(
                v_tr, [0, 25, 50, 75, 95, 100]
            ).tolist(),
            heldout_scale_quantiles=np.percentile(
                v_ho, [0, 25, 50, 75, 95, 100]
            ).tolist(),
        )
        print(
            f"[sources] moderated exposure scales: prior d0 {prior[0]:.3g}, s0^2 {prior[1]:.3g}; train median "
            f"{np.median(v_tr):.3g}, largest "
            + ", ".join(f"{n.split('_spx')[0]} {v:.3g}" for n, v in top)
            + f"; held-out median {np.median(v_ho):.3g}, max {np.max(v_ho):.3g}",
            flush=True,
        )
    geometry = None
    if a.geometry_check:
        t_g = time.perf_counter()
        g_tr = geometry_check(atoms, spx_train, keep, pred_tr, scales=sc_tr, device=dev)
        g_ho = geometry_check(atoms, spx_tune, keep, pred_ho, scales=sc_ho, device=dev)
        rows_g = g_tr["exposures"] + g_ho["exposures"]
        geometry = {"exposures": rows_g, "summary": summarise_geometry(rows_g)}
        for det, sm in geometry["summary"].items():
            if not sm.get("n"):
                continue
            print(
                f"[geometry] {det}: n {sm['n']}, median shift {_fmt(sm['median_shift_arcsec'][0], '+.2f')} +- "
                f"{_fmt(sm['median_shift_err_arcsec'][0], '.2f')}, {_fmt(sm['median_shift_arcsec'][1], '+.2f')} +- "
                f"{_fmt(sm['median_shift_err_arcsec'][1], '.2f')} arcsec (random effects {_fmt(sm['re_shift_arcsec'][0], '+.2f')}, "
                f"{_fmt(sm['re_shift_arcsec'][1], '+.2f')}; scatter {_fmt(sm['re_shift_tau_arcsec'][0], '.2f')}, "
                f"{_fmt(sm['re_shift_tau_arcsec'][1], '.2f')}); PSF broadening median {_fmt(sm['median_eps_arcsec2'], '+.2f')} +- "
                f"{_fmt(sm['median_eps_err_arcsec2'], '.2f')} arcsec^2 (random effects {_fmt(sm['re_eps_arcsec2'], '+.2f')} +- "
                f"{_fmt(sm['re_eps_sigma_arcsec2'], '.2f')}); chi2 gained {_fmt(sm['dchi2_scaled_sum'], '.4g')} "
                f"(expected {sm['dchi2_expected']:.0f})",
                flush=True,
            )
        print(f"[geometry] done in {time.perf_counter() - t_g:.0f}s", flush=True)
    K = make_smacs_four_latent_spectral_model(dtype=torch.float64, device=dev).K
    n_rows = int(tr_sys.L.shape[0])
    n_unknown = int(keep.size) * (K + 2)
    print(
        f"[sources] SPHEREx training: {tr_sys.n_exp} exposures, {n_rows} whitened rows for {keep.size} atoms "
        f"x {K + 2} parameters = {n_unknown} (A1: ~2010 rows for 616 atoms); held out {ho_spx_sys.n_exp} "
        f"SPHEREx, {ho_bb_sys.n_exp} JWST filters",
        flush=True,
    )
    sub = subset_atoms(atoms, keep)
    matches: dict[int, dict[str, float]] = {}
    n_match_all = 0
    if a.truth:
        truth = json.loads(Path(a.truth).read_text())
        mk = dict(ra0_deg=a.ra0, dec0_deg=a.dec0, radius_arcsec=a.match_radius)
        matches = match_atoms_to_specz(sub.pos_sky, truth, **mk)
        n_match_all = len(match_atoms_to_specz(atoms.pos_sky, truth, **mk))
        print(
            f"[sources] spec-z: {len(matches)} of the {keep.size} kept atoms ({n_match_all} of all "
            f"{atoms.n_atoms})",
            flush=True,
        )

    def hand():
        return make_smacs_four_latent_spectral_model(dtype=torch.float64, device=dev)

    def learned_model() -> LearnedRestFrameSpectra:
        return LearnedRestFrameSpectra.from_templates(
            hand(), parameterization=a.parameterization
        )

    cfg_grid = PopulationFitConfig()
    common = dict(
        rounds=a.rounds,
        polish_steps=a.steps,
        roughness=a.roughness,
        start=a.start,
        tau_max=float(np.max(cfg_grid.tau_grid)) if a.bound_tau else None,
    )
    z_prof = cfg_grid.z_grid
    if a.profile_dz > 0:
        # from the polish's lower z bound, so a fit below the sweep grid (z ~ -0.05) lies inside the profile
        lo = min(float(cfg_grid.z_grid[0]), float(cfg_grid.z_bounds[0]))
        hi = float(cfg_grid.z_grid[-1])
        z_prof = np.linspace(lo, hi, int(round((hi - lo) / a.profile_dz)) + 1)
    prof_kw = dict(z_grid=z_prof, tau_grid=cfg_grid.tau_grid, **kw)

    def score(model, fit) -> dict[str, Any]:
        return {
            "train_chi2_whitened": fit["chi2_train_total"],
            "heldout_spherex": pixel_chi2(
                model, ho_spx_sys, ho_spx, fit, var_scale=sc_ho, **kw
            ),
            "train_spherex": pixel_chi2(
                model, tr_raw, tr_eqs, fit, var_scale=sc_tr, **kw
            ),
            "jwst_flux_ratio": heldout_flux_ratios(model, ho_bb_sys, ho_bb, fit, **kw),
        }

    def mean_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Fold means of the headline scores (the per-exposure rows of the first fold)."""
        out_m = dict(rows[0])
        out_m["train_chi2_whitened"] = float(
            np.mean([r["train_chi2_whitened"] for r in rows])
        )
        for key in ("heldout_spherex", "train_spherex"):
            out_m[key] = dict(rows[0][key])
            for k in (
                "spherex_median_chi2",
                "spherex_median_null",
                "spherex_dchi2_raw",
                "spherex_dchi2_weighted",
            ):
                out_m[key][k] = float(np.mean([r[key][k] for r in rows]))
        out_m["jwst_flux_ratio"] = {
            g: {
                k: float(np.mean([r["jwst_flux_ratio"][g][k] for r in rows]))
                for k in rows[0]["jwst_flux_ratio"][g]
            }
            for g in rows[0]["jwst_flux_ratio"]
        }
        return out_m

    u_grid = torch.linspace(
        math.log(0.1), math.log(12.0), 1200, dtype=torch.float64, device=dev
    )
    densities: dict[str, np.ndarray] = {"u": u_grid.cpu().numpy()}
    out: dict[str, Any] = {
        "experiment": "stage_s2_spherex_sources",
        "args": vars(a),
        "n_stage1_atoms": n_stage1,
        "stage1": s1,
        "registration_bb": reg_bb,
        "selection": {
            "min_snr": sel["min_snr"],
            "n_candidates": sel["n_candidates"],
            "keep": keep.tolist(),
            "snr": sel["snr"].tolist(),
            "iso_snr": sel["iso_snr"].tolist(),
            "mode": a.selection,
            "measured_snr": (
                sel["measured_snr"].tolist() if "measured_snr" in sel else None
            ),
            "excluded": excluded.tolist(),
            "neighbours": a.neighbours,
            "interpolation_error": {
                k: v
                for k, v in interp.items()
                if k in ("delta", "n", "median_z2_at_zero")
            },
        },
        "geometry": geometry,
        "train_rows": n_rows,
        "train_unknowns": n_unknown,
        "train_exposures": tr_sys.names,
        "heldout_exposures": ho_spx_sys.names + ho_bb_sys.names,
        "n_specz_matched": len(matches),
        "n_specz_matched_all_atoms": n_match_all,
        "free_flux_fit": [
            {
                "name": eq.name,
                "chi2_free": eq.chi2_free,
                "dof_free": eq.dof_free,
                "n_pix": eq.n_pix,
                "var_scale": sc_tr[eq.name],
            }
            for eq in tr_eqs
        ],
        "heldout_free_flux_fit": [
            {
                "name": eq.name,
                "chi2_free": eq.chi2_free,
                "dof_free": eq.dof_free,
                "n_pix": eq.n_pix,
                "var_scale": sc_ho[eq.name],
            }
            for eq in ho_spx
        ],
        "exposure_weights": weights,
        "profile_z_grid": [float(z_prof[0]), float(z_prof[-1]), int(z_prof.size)],
        "tau_max": common["tau_max"],
        "arms": {},
    }
    diag_out: dict[str, Any] = {}
    for arm in a.arms:
        t_arm = time.perf_counter()
        print(f"[sources] === arm {arm} ===", flush=True)
        rec: dict[str, Any] = {}
        if arm in ("frozen", "learned"):
            model = hand() if arm == "frozen" else learned_model()
            fit = fit_population(
                model,
                tr_sys,
                cfg=PopulationFitConfig(
                    learn_templates=arm == "learned", gauge=a.gauge, **common
                ),
                **kw,
            )
            z_scored = fit["z"].detach().cpu().numpy()
            prof = redshift_profiles(model, tr_sys, fit, **prof_kw)
            quant = prof["quantiles"]
            rec.update(score(model, fit))
            if a.diag:
                rec["z_profile_dchi2"] = prof["dchi2"].round(3).tolist()
        elif arm == "learned_anchored":
            known = {i: m["z_spec"] for i, m in matches.items()}
            if len(known) < 2 * a.folds:
                print(
                    f"[sources] skip {arm}: {len(known)} spec-z matches for {a.folds} folds",
                    flush=True,
                )
                continue
            cf = cross_fit_anchored(
                learned_model,
                tr_sys,
                known,
                cfg=PopulationFitConfig(learn_templates=True, gauge=0.0, **common),
                n_folds=a.folds,
                **kw,
            )
            z_scored = cf["z"].detach().cpu().numpy()
            # each atom's interval from the fold fit that did not anchor it (fold 0 for unmatched atoms)
            profs_full = [
                redshift_profiles(f["model"], tr_sys, f, **prof_kw) for f in cf["fits"]
            ]
            profs = [p["quantiles"] for p in profs_full]
            quant = profs[0].copy()
            dch = profs_full[0]["dchi2"].copy()
            for i, fo in cf["fold_of"].items():
                quant[i] = profs[fo][i]
                dch[i] = profs_full[fo]["dchi2"][i]
            if a.diag:
                rec["z_profile_dchi2"] = dch.round(3).tolist()
            # held-out and pixel scores from refits without any anchor on each fold's templates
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
            rec.update(mean_scores(fold_scores))
            rec["scores_by_fold"] = [
                {k: s[k] for k in ("train_chi2_whitened", "jwst_flux_ratio")}
                | {
                    k: {
                        kk: s[k][kk]
                        for kk in (
                            "spherex_median_chi2",
                            "spherex_median_null",
                            "spherex_dchi2_weighted",
                        )
                    }
                    for k in ("heldout_spherex", "train_spherex")
                }
                for s in fold_scores
            ]
            z_ref = {}
            for i in matches:
                for f, r in zip(cf["fits"], refits):
                    if i not in f["anchors"]:
                        z_ref[i] = float(r["z"][i])
                        break
            rec["specz_refit"] = redshift_scores(z_ref, matches)
            rec["folds"] = [
                {"anchors": sorted(f["anchors"]), "train_chi2": f["chi2_train_total"]}
                for f in cf["fits"]
            ]
            fit, model = refits[0], cf["fits"][0]["model"]
        else:
            raise SystemExit(f"unknown arm {arm}")
        with torch.no_grad():
            m = (
                model
                if isinstance(model, LearnedRestFrameSpectra)
                else LearnedRestFrameSpectra.from_templates(model)
            )
            densities[arm] = m.rest_density(u_grid).cpu().numpy()
        rec["n_zero_flux"] = int((fit["w"].sum(1) <= 0).sum())
        if a.diag:
            # anchored arm: the fold-0 templates and their refit without anchors (as its scores)
            dg = source_diagnostics(
                model,
                fit,
                train_sys=tr_sys,
                spx_systems=[tr_raw, ho_spx_sys],
                spx_eqs=[tr_eqs, ho_spx],
                spx_scales=[sc_tr, sc_ho],
                spx_pred=[pred_tr[keep], pred_ho[keep]],
                bb_sys=ho_bb_sys,
                bb_free=free,
                atoms_global=keep,
                z_spec={i: m["z_spec"] for i, m in matches.items()},
                tau_grid=cfg_grid.tau_grid,
                **kw,
            )
            diag_out[arm] = {str(int(keep[i])): d for i, d in dg.items()}
            plot_diagnostics(dg, f"{a.out}.diag_{arm}.png", title=f"A2 sources, {arm}")
            for i, d in sorted(dg.items(), key=lambda kv: -sel["snr"][kv[0]]):
                sj = d["spherex_vs_jwst"]
                print(
                    f"[diag] {arm} atom {d['atom']}: z_hat {d['z_hat']:.3f} tau {d['tau_hat']:.2f}"
                    + (
                        f"; z_spec {d['z_spec']:.3f} tau {d['tau_specz']:.2f} dchi2 {d['dchi2_specz']:+.1f}"
                        if "z_spec" in d
                        else ""
                    )
                    + f"; SPHEREx/JWST flux {_fmt(sj['ratio_weighted'])} chi2/bin "
                    f"{_fmt(sj['chi2_per_bin'])} S/N {_fmt(sj['snr_total'])}",
                    flush=True,
                )
            Path(a.out + ".diag.json").write_text(json.dumps(diag_out, default=float))
        rec["specz"] = redshift_scores(
            {i: float(z_scored[i]) for i in range(keep.size)}, matches
        )
        rec["specz_interval"] = redshift_interval_scores(
            {i: tuple(quant[i]) for i in range(keep.size)}, matches
        )
        rec["atoms"] = [
            {
                "idx": int(keep[i]),
                "x_arcsec": float(sub.pos_sky[i, 0]),
                "y_arcsec": float(sub.pos_sky[i, 1]),
                "is_point": bool(sub.is_point[i]),
                "snr_pred": float(sel["snr"][i]),
                "z_hat": float(z_scored[i]),
                "z_q": [float(v) for v in quant[i]],
                "tau_hat": float(fit["tau"][i]),
                "w_lat": [float(v) for v in fit["w"][i]],
                "z_spec": matches[i]["z_spec"] if i in matches else None,
            }
            for i in range(keep.size)
        ]
        rec["wall_s"] = time.perf_counter() - t_arm
        out["arms"][arm] = rec
        out.setdefault("scoreboard", {})[arm] = scoreboard_row(rec)
        print(f"[sources] {arm} done in {rec['wall_s']:.0f}s", flush=True)
        out["wall_s"] = time.perf_counter() - t_all
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
        np.savez(a.out + ".templates.npz", **densities)

    for line in scoreboard_lines(out.get("scoreboard", {})):
        print(f"[scoreboard] {line}", flush=True)
    print(
        f"[sources] DONE in {time.perf_counter() - t_all:.0f}s -> {a.out}", flush=True
    )


if __name__ == "__main__":
    main()
