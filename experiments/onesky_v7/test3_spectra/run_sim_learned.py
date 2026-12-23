"""Frozen hand-typed templates vs learned continuous rest-frame spectra on a simulated blended field.

    pixi run -e test -- python experiments/onesky_v7/test3_spectra/run_sim_learned.py --out /tmp/sim.json

Prints and writes: redshift bias and scatter (cluster members, all galaxies), outliers, held-out chi2 (unseen
F200W and held-out SPHEREx exposures) for both fits and for the truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from typing import Any
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from learned_rest_frame import (  # noqa: E402
    LearnedRestFrameSpectra,
    _grid_bandpass,
    atom_responses,
    batched_nnls_quadratic,
    dust_colour_change,
    cross_fit_anchored,
    PopulationFitConfig,
    WhitenedSystem,
    RobustFluxErrors,
    estimate_flux_floor,
    estimate_robust_flux_errors,
    fit_flux_floor,
    fit_population,
    group_model_fluxes,
    select_roughness,
    heldout_flux_ratios,
    profile_nuisance,
    system_chi2,
)
from sim_rest_frame import make_sim_field  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402


def redshift_metrics(
    z_hat: np.ndarray, z_true: np.ndarray, sel: np.ndarray
) -> dict[str, float]:
    d = (z_hat[sel] - z_true[sel]) / (1.0 + z_true[sel])
    if d.size == 0:
        return {}
    return {
        "n": int(d.size),
        "median_dz": float(np.median(d)),
        "nmad": float(1.4826 * np.median(np.abs(d - np.median(d)))),
        "outlier_frac_0p15": float(np.mean(np.abs(d) > 0.15)),
        "median_abs_dz": float(np.median(np.abs(d))),
    }


def conditional_z_profiles(
    model: Any,
    system: WhitenedSystem,
    fit: dict[str, Any],
    atoms: np.ndarray,
    z_true: np.ndarray,
    *,
    z_grid: np.ndarray,
    tau_grid: np.ndarray,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
) -> dict[str, Any]:
    """Exact training-chi2 change when one atom alone moves to each redshift, every other atom held at the fit.

    For atom n at redshift z the weights w >= 0 are re-solved exactly and the best tau on `tau_grid` taken (the
    conditional objective of `grid_sweep`), minus the atom's conditional chi2 at the fit. `profile` is (A, Z)
    on `z_grid`; `at_truth` (A,) is the change at the atom's true redshift: > 0 means these spectra prefer the
    fitted redshift over the truth (a spectra fault, not a search fault), ~0 means the data cannot tell."""
    dev, dt = system.L.device, system.L.dtype
    zz, tt = np.meshgrid(z_grid, tau_grid, indexing="ij")
    zg = torch.as_tensor(zz.ravel(), dtype=dt, device=dev)
    tg = torch.as_tensor(tt.ravel(), dtype=dt, device=dev)
    tu = torch.as_tensor(np.asarray(tau_grid, np.float64), dtype=dt, device=dev)
    gb = _grid_bandpass(ln_lam, d_ln_lam)
    z, tau, w = (fit[k].to(dev, dt) for k in ("z", "tau", "w"))
    prof = np.empty((len(atoms), len(z_grid)))
    at_truth = np.empty(len(atoms))
    with torch.no_grad():
        s_gkl, _ = model.normalized_observed_spectra(
            gb, zg, tau_atom=tg, ref_rest_ln_grid=ref_rest
        )
        S = atom_responses(model, system, z, tau, ln_lam, d_ln_lam, ref_rest)
        f = system.fluxes(S, w)
        r = system.residual(f)
        for i, n in enumerate(int(a) for a in atoms):
            Ln = system.L[:, n]
            r_minus = r - Ln * f[n, system.row_e]
            h = torch.zeros(system.n_exp, dtype=dt, device=dev).index_add(
                0, system.row_e, Ln * r_minus
            )
            d = system.gdiag[:, n]
            Sc = S[n]
            qc = float(
                w[n] @ torch.einsum("ke,e,je->kj", Sc, d, Sc) @ w[n]
                + 2.0 * torch.einsum("ke,e->k", Sc, h) @ w[n]
            )

            def best(s_gkl_n: torch.Tensor) -> torch.Tensor:
                Sg = torch.einsum("gkl,el->gke", s_gkl_n, system.wtrans[:, n])
                Q = torch.einsum("gke,e,gje->gkj", Sg, d, Sg)
                b = -torch.einsum("gke,e->gk", Sg, h)
                return batched_nnls_quadratic(Q, b)[1]

            prof[i] = (
                best(s_gkl).reshape(len(z_grid), len(tau_grid)).min(1).values - qc
            ).numpy()
            s_t, _ = model.normalized_observed_spectra(
                gb,
                torch.full((tu.numel(),), float(z_true[n]), dtype=dt, device=dev),
                tau_atom=tu,
                ref_rest_ln_grid=ref_rest,
            )
            at_truth[i] = float(best(s_t).min()) - qc
    return {
        "atoms": [int(a) for a in atoms],
        "z_grid": [float(v) for v in z_grid],
        "profile": prof.tolist(),
        "at_truth": at_truth.tolist(),
    }


def continuum_peak_um(
    model: Any, k: int = 0, lo_um: float = 0.8, hi_um: float = 3.0
) -> float | None:
    """Rest wavelength of the peak of template k's continuum density between lo_um and hi_um (the old
    population's stellar bump for k = 0: 1.6 um in the truth, ~1.4 um in the hand-typed start)."""
    if not isinstance(model, LearnedRestFrameSpectra):
        return None
    u = torch.linspace(math.log(lo_um), math.log(hi_um), 2001, dtype=torch.float64)
    with torch.no_grad():
        rho = model.rest_density(u, continuum_only=True)[k]
    return float(math.exp(float(u[int(torch.argmax(rho))])))


class FoldCache:
    """Checkpoints of each anchored cross-fit fold and of its anchor-free refit, so the folds can run in separate
    processes (each within a job time limit) and a last process, finding every fold cached, only scores.

    Files are keyed by a hash of the fit-changing arguments that differ from their defaults, so runs with
    other settings never mix and a new option (at its default) leaves earlier keys valid."""

    _RUN_ONLY = ("out", "folds", "checkpoint", "no_refit")

    def __init__(self, root: str, args: argparse.Namespace) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        defaults = vars(build_parser().parse_args([]))
        key = {
            k: v
            for k, v in sorted(vars(args).items())
            if k not in self._RUN_ONLY and (k not in defaults or v != defaults[k])
        }
        self.key = json.dumps(key, sort_keys=True, default=str)
        self.tag = hashlib.sha1(self.key.encode()).hexdigest()[:12]
        self._t0 = time.perf_counter()

    def _path(self, f: int, kind: str) -> Path:
        return self.root / f"anchored_{self.tag}_fold{f}_{kind}.pt"

    def _write(self, path: Path, obj: dict) -> None:
        obj = {**obj, "key": self.key, "wall_s": time.perf_counter() - self._t0}
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)
        self._t0 = time.perf_counter()
        print(f"[checkpoint] {path}", flush=True)

    def _read(self, path: Path) -> dict | None:
        if not path.exists():
            return None
        obj = torch.load(path, weights_only=False)
        if obj.pop("key") != self.key:
            raise ValueError(f"{path} was written with other settings")
        return obj

    def load(self, f: int, model: Any) -> dict | None:
        obj = self._read(self._path(f, "fit"))
        if obj is not None:
            model.load_state_dict(obj.pop("state"))
        return obj

    def save(self, f: int, model: Any, fit: dict) -> None:
        keep = {k: v for k, v in fit.items() if k not in ("model", "anchors")}
        self._write(self._path(f, "fit"), {**keep, "state": model.state_dict()})

    def load_refit(self, f: int) -> dict | None:
        return self._read(self._path(f, "refit"))

    def save_refit(self, f: int, fit: dict) -> None:
        self._write(self._path(f, "refit"), fit)


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    sim = make_sim_field(
        n_atoms=args.n_atoms,
        n_cluster=args.n_cluster,
        n_spx_train=args.n_spx,
        seed=args.seed,
        n_hidden=args.n_hidden,
        fit_hidden=args.fit_hidden,
        bb_shape_error=args.bb_shape_error,
        bb_snr=args.bb_snr,
        bb_size_modes=args.bb_size_modes,
        bb_size_iters=args.bb_size_iters,
    )
    if args.bb_size_modes:
        # each filter's size modes shared by its exposures, profiled exactly (one equation per filter)
        sim.train = profile_nuisance(sim.train)
        sim.heldout = profile_nuisance(sim.heldout)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    cfg_common = dict(
        rounds=args.rounds,
        polish_steps=args.steps,
        lr_template=args.lr_template,
        start=args.start,
        verbose=True,
    )
    truth_fit = {
        "z": torch.as_tensor(sim.z),
        "tau": torch.as_tensor(sim.tau),
        "w": torch.as_tensor(sim.w),
    }

    def system(eps) -> WhitenedSystem:
        """Training system with a Gaussian floor (number or per-filter dict) or Student-t errors."""
        if isinstance(eps, RobustFluxErrors):
            return WhitenedSystem.from_normal_eqs(
                sim.train,
                sim.d_ln_lam,
                discrepancy=args.discrepancy,
                flux_sd=eps.sd(),
            )
        return WhitenedSystem.from_normal_eqs(
            sim.train, sim.d_ln_lam, discrepancy=args.discrepancy, flux_floor=eps
        )

    floors: dict[str, Any] = {}
    floor_traces: dict[str, list] = {}
    mode = args.flux_floor
    robust = args.flux_nu > 0
    estimate = (
        (lambda *a, **k: estimate_robust_flux_errors(*a, nu=args.flux_nu, **k))
        if robust
        else estimate_flux_floor
    )
    if mode in ("ml", "ml-arm"):
        hand0 = make_smacs_four_latent_spectral_model()
        floors["frozen"], floor_traces["frozen"] = estimate(
            sim.train,
            lambda s: fit_population(
                hand0,
                s,
                cfg=PopulationFitConfig(learn_templates=False, **cfg_common),
                **kw,
            ),
            hand0,
            discrepancy=args.discrepancy,
            **kw,
        )
        print("flux floor (ML, frozen)", json.dumps(floor_traces["frozen"]), flush=True)
    elif mode == "oracle":
        # the error the shape mismatch actually puts on each filter's fluxes (true spectra): a reference only
        s0 = system(0.0)
        floors["frozen"] = fit_flux_floor(
            sim.train, group_model_fluxes(sim.truth, s0, sim.train, truth_fit, **kw)
        )
        print("flux floor (oracle)", json.dumps(floors["frozen"]), flush=True)
    else:
        floors["frozen"] = float(mode)
    tr = system(floors["frozen"])
    print(f"train rows {tr.L.shape[0]}", flush=True)

    def learned_system(model) -> WhitenedSystem:
        """The learned arms' training system: under 'ml-arm' the floor is estimated by alternating with
        fits of the learned model itself (warm-started in place), from the frozen floor; the anchored arm
        reuses it (anchors fix the gauge, not how closely the spectra can match the fluxes)."""
        if mode != "ml-arm":
            return tr
        if "learned" not in floors:
            floors["learned"], floor_traces["learned"] = estimate(
                sim.train,
                lambda s: fit_population(
                    model,
                    s,
                    cfg=PopulationFitConfig(
                        learn_templates=True,
                        gauge=args.gauge,
                        roughness=args.roughness,
                        **cfg_common,
                    ),
                    **kw,
                ),
                model,
                **(
                    {}
                    if args.learned_floor_init == "eps0"
                    else (
                        {"init": floors["frozen"]}
                        if robust
                        else {"eps0": floors["frozen"]}
                    )
                ),
                discrepancy=args.discrepancy,
                **kw,
            )
            print(
                "flux floor (ML, learned)",
                json.dumps(floor_traces["learned"]),
                flush=True,
            )
        return system(floors["learned"])

    free = {}
    for eq in sim.train + sim.heldout:
        c, d = free.get(eq.group, (0.0, 0))
        free[eq.group] = (c + eq.chi2_free, d + eq.dof_free)
    free_rchi2 = {g: c / d for g, (c, d) in sorted(free.items()) if d > 0}
    print("free-flux reduced chi2", json.dumps(free_rchi2), flush=True)
    ho = WhitenedSystem.from_normal_eqs(sim.heldout, sim.d_ln_lam)
    primary = (
        sim.is_primary if sim.is_primary is not None else np.ones(len(sim.z), bool)
    )
    gal = (
        ~sim.is_star & primary
    )  # scored galaxies: fitted faint neighbours are not scored
    hand_basis = LearnedRestFrameSpectra.from_templates(
        make_smacs_four_latent_spectral_model()
    )

    def colour(m: Any) -> list[float] | None:
        if not isinstance(m, LearnedRestFrameSpectra):
            return None
        return [float(v) for v in dust_colour_change(m, hand_basis, sim.ref_rest)]

    # redshift profiles of every scored galaxy, on the population fit's own grid
    prof_atoms = np.flatnonzero(gal)
    prof_cfg = PopulationFitConfig()
    prof_kw = dict(z_grid=prof_cfg.z_grid, tau_grid=prof_cfg.tau_grid)

    def held_chi2(model, fit) -> dict[str, float]:
        c = system_chi2(model, ho, fit["z"], fit["tau"], fit["w"], **kw).numpy()
        f200 = np.array([k == "broadband" for k in ho.kinds])
        ratio = heldout_flux_ratios(model, ho, sim.heldout, fit, **kw)
        return {
            "f200w": float(c[f200].sum()),
            "spherex": float(c[~f200].sum()),
            "total": float(c.sum()),
            "f200w_ln_flux_ratio_median": ratio["F200W"]["median_ln_ratio"],
            "f200w_ln_flux_ratio_nmad": ratio["F200W"]["nmad_ln_ratio"],
            "f200w_n_ratio": ratio["F200W"]["n"],
        }

    out: dict = {
        "config": vars(args),
        "free_flux_rchi2": free_rchi2,
        "flux_floor": {
            k: (v.summary() if isinstance(v, RobustFluxErrors) else v)
            for k, v in floors.items()
        },
        "flux_floor_trace": floor_traces,
    }
    out["truth"] = {
        "heldout_chi2": held_chi2(sim.truth, truth_fit),
        "train_chi2": float(system_chi2(sim.truth, tr, **truth_fit, **kw).sum()),
    }
    if args.roughness_cv and any(a != "frozen" for a in args.arms):
        # one smoothness weight for both learned arms, by cross-validation over the SPHEREx training exposures
        # on the learned arms' training system (blind learned model, gauge prior on)
        cv_sys = learned_system(
            LearnedRestFrameSpectra.from_templates(
                make_smacs_four_latent_spectral_model()
            )
        )
        args.roughness, out["roughness_cv"] = select_roughness(
            lambda: LearnedRestFrameSpectra.from_templates(
                make_smacs_four_latent_spectral_model()
            ),
            cv_sys,
            args.roughness_cv,
            cfg=PopulationFitConfig(
                learn_templates=True, gauge=args.gauge, **cfg_common
            ),
            **kw,
        )
        print(f"roughness by CV: {args.roughness:g}", flush=True)
    for label in args.arms:
        t0 = time.perf_counter()
        hand = make_smacs_four_latent_spectral_model()
        learn_cfg = PopulationFitConfig(
            learn_templates=True,
            gauge=args.gauge,
            roughness=args.roughness,
            **cfg_common,
        )
        arm_sys = tr
        if label == "frozen":
            model = hand
            fit = fit_population(
                model,
                tr,
                cfg=PopulationFitConfig(learn_templates=False, **cfg_common),
                **kw,
            )
        elif label == "oracle":
            # the true templates, frozen: what the population fit reaches when the spectra are right
            model = sim.truth
            fit = fit_population(
                model,
                tr,
                cfg=PopulationFitConfig(learn_templates=False, **cfg_common),
                **kw,
            )
        elif label in ("learned", "learned_field"):
            param = "field" if label == "learned_field" else "direct"
            model = LearnedRestFrameSpectra.from_templates(hand, parameterization=param)
            arm_sys = learned_system(model)
            fit = fit_population(model, arm_sys, cfg=learn_cfg, **kw)
        elif label == "learned_anchored":
            # spec-z known for a random fraction of the galaxies; gauge fixed by cross-fitted anchors
            rng = np.random.default_rng(args.seed + 1)
            gidx = np.flatnonzero(gal)
            known = rng.choice(
                gidx, int(round(args.known_frac * gidx.size)), replace=False
            )
            known_z = {int(i): float(sim.z[i]) for i in known}
            arm_sys = learned_system(
                LearnedRestFrameSpectra.from_templates(
                    make_smacs_four_latent_spectral_model()
                )
            )
            cache = FoldCache(args.checkpoint, args) if args.checkpoint else None
            cf = cross_fit_anchored(
                lambda: LearnedRestFrameSpectra.from_templates(
                    make_smacs_four_latent_spectral_model()
                ),
                arm_sys,
                known_z,
                cfg=PopulationFitConfig(
                    learn_templates=True,
                    gauge=0.0,
                    roughness=args.roughness,
                    anchor_warmup=args.anchor_warmup,
                    anchor_gauge=args.anchor_gauge,
                    **cfg_common,
                ),
                folds=args.folds,
                cache=cache,
                known_tau=(
                    {i: float(sim.tau[i]) for i in known_z}
                    if args.anchor_dust
                    else None
                ),
                **kw,
            )
            # held-out and train chi2 from refits of every atom without any anchor on each fold's learned
            # templates (fold means), so no arm's scores use spec-z; redshifts scored on the never-anchored folds
            refits = []
            for fd, ft in zip(cf["folds_done"], cf["fits"]):
                r = cache.load_refit(fd) if cache is not None else None
                if r is None and args.no_refit:
                    # scores on the anchored fits themselves (anchors held): redshifts are unaffected
                    r = {k: ft[k] for k in ("z", "tau", "w", "chi2_train_total")}
                    r["history"] = []
                elif r is None:
                    r = fit_population(
                        ft["model"],
                        arm_sys,
                        cfg=PopulationFitConfig(learn_templates=False, **cfg_common),
                        **kw,
                    )
                    if cache is not None:
                        cache.save_refit(fd, r)
                refits.append(r)
            n_folds = len(set(cf["fold_of"].values()))
            if len(cf["folds_done"]) < n_folds:
                print(
                    f"{label}: folds {cf['folds_done']} of {n_folds} checkpointed; run the others, then rerun "
                    "with every fold cached to score",
                    flush=True,
                )
                out[label] = {"partial": cf["folds_done"]}
                continue
            fit = dict(refits[0])
            fit["history"] = cf["fits"][0]["history"]
            fit["chi2_train_total"] = float(
                np.mean([r["chi2_train_total"] for r in refits])
            )
            model = cf["fits"][0]["model"]
            ho_folds = [held_chi2(f["model"], r) for f, r in zip(cf["fits"], refits)]
            zh = cf["z"].numpy()
            scored = np.zeros(len(zh), bool)
            scored[known] = True
            out[label] = {
                "refit": not args.no_refit,
                "cluster_scored": redshift_metrics(zh, sim.z, sim.is_cluster & scored),
                "galaxies_scored": redshift_metrics(zh, sim.z, gal & scored),
                "galaxies_unknown": redshift_metrics(zh, sim.z, gal & ~scored),
                "known": sorted(int(i) for i in known),
                "z_profiles_folds": [
                    conditional_z_profiles(
                        f["model"], arm_sys, f, prof_atoms, sim.z, **prof_kw, **kw
                    )
                    for f in cf["fits"]
                ],
                # each fold's anchored fit and its anchor-free refit, for every atom
                "z_folds": [f["z"].tolist() for f in cf["fits"]],
                "z_refits": [r["z"].tolist() for r in refits],
            }
        else:
            raise ValueError(label)
        zh = fit["z"].numpy() if label != "learned_anchored" else zh
        S_tr = system_chi2(model, arm_sys, fit["z"], fit["tau"], fit["w"], **kw).numpy()
        bb_tr = np.array([k == "broadband" for k in arm_sys.kinds])
        out.setdefault(label, {}).update(
            {
                "cluster": redshift_metrics(zh, sim.z, sim.is_cluster),
                "galaxies": redshift_metrics(zh, sim.z, gal),
                "stars_median_z": float(np.median(zh[sim.is_star]))
                if sim.is_star.any()
                else None,
                "train_chi2": fit["chi2_train_total"],
                "train_chi2_split": {
                    "broadband": float(S_tr[bb_tr].sum()),
                    "spherex": float(S_tr[~bb_tr].sum()),
                },
                "heldout_chi2": (
                    {k: float(np.mean([h[k] for h in ho_folds])) for k in ho_folds[0]}
                    if label == "learned_anchored"
                    else held_chi2(model, fit)
                ),
                "old_template_peak_um": (
                    [continuum_peak_um(f["model"]) for f in cf["fits"]]
                    if label == "learned_anchored"
                    else continuum_peak_um(model)
                ),
                # each template's reddening against the hand start, in dust-depth units (> 0: redder)
                "dust_colour_vs_hand": (
                    [colour(f["model"]) for f in cf["fits"]]
                    if label == "learned_anchored"
                    else colour(model)
                ),
                "history": fit["history"],
                # per atom, for diagnosis (the cross-fitted z for the anchored arm)
                "z": zh.tolist(),
                "z_profiles": conditional_z_profiles(
                    model, arm_sys, fit, prof_atoms, sim.z, **prof_kw, **kw
                ),
                "tau": fit["tau"].tolist(),
                "w": fit["w"].tolist(),
                "wall_s": time.perf_counter() - t0,
            }
        )
        per_atom = (
            "history",
            "wall_s",
            "z",
            "tau",
            "w",
            "known",
            "z_folds",
            "z_refits",
            "z_profiles",
            "z_profiles_folds",
        )
        show = {k: v for k, v in out[label].items() if k not in per_atom}
        print(label, json.dumps(show), flush=True)
    out["truth"]["old_template_peak_um"] = continuum_peak_um(sim.truth)
    out["truth"]["dust_colour_vs_hand"] = colour(
        LearnedRestFrameSpectra.from_templates(sim.truth)
    )
    print("truth", json.dumps(out["truth"]), flush=True)
    out["truth"].update(
        {
            "z": sim.z.tolist(),
            "tau": sim.tau.tolist(),
            "w": sim.w.tolist(),
            "is_cluster": np.flatnonzero(sim.is_cluster).tolist(),
            "is_star": np.flatnonzero(sim.is_star).tolist(),
            "scored_galaxies": np.flatnonzero(gal).tolist(),
        }
    )
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-atoms", type=int, default=30)
    ap.add_argument("--n-cluster", type=int, default=12)
    ap.add_argument("--n-spx", type=int, default=48)
    ap.add_argument(
        "--n-hidden",
        type=int,
        default=0,
        help="faint neighbours whose light is in every exposure",
    )
    ap.add_argument(
        "--fit-hidden",
        action="store_true",
        help="fit the neighbours too (default: left out of the fitted atoms)",
    )
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument(
        "--start",
        choices=["zero", "deblended"],
        default="zero",
        help="where the population fit starts: every atom at zero flux (the first sweep fits each against the "
        "others' current fluxes), or every atom from its own deblended fluxes with all neighbours free",
    )
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--gauge", type=float, default=10.0)
    ap.add_argument("--roughness", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--known-frac", type=float, default=0.5)
    ap.add_argument("--lr-template", type=float, default=0.05)
    ap.add_argument(
        "--arms", nargs="+", default=["frozen", "learned", "learned_anchored"]
    )
    ap.add_argument(
        "--bb-shape-error",
        type=float,
        default=0.0,
        help="scatter of the galaxies' size-wavelength gradients the fitted columns miss",
    )
    ap.add_argument(
        "--bb-snr",
        type=float,
        default=60.0,
        help="peak SNR of a median source in a broadband exposure",
    )
    ap.add_argument(
        "--discrepancy",
        action="store_true",
        help="weigh each filter / instrument by its free-flux reduced chi2",
    )
    ap.add_argument(
        "--flux-floor",
        default="0",
        help="fractional broadband flux error per filter marginalised in the training likelihood: "
        "a number; 'ml' (maximum likelihood alternated with frozen-template fits, every arm); 'ml-arm' "
        "(learned arms estimate their own by alternating with learned fits); 'oracle' (from the true "
        "spectra: a reference)",
    )
    ap.add_argument(
        "--flux-nu",
        type=float,
        default=0.0,
        help="> 0: Student-t flux errors per atom with this many degrees of freedom (with --flux-floor ml or "
        "ml-arm), instead of one Gaussian scale per filter",
    )
    ap.add_argument(
        "--roughness-cv",
        type=float,
        nargs="*",
        default=[],
        help="choose the learned arms' roughness from these values by 2-fold CV over SPHEREx training exposures",
    )
    ap.add_argument(
        "--learned-floor-init",
        choices=("frozen", "eps0"),
        default="frozen",
        help="ml-arm: start the learned arms' floor estimate from the frozen arm's floor, or from the default "
        "eps0 (0.1) as the frozen arm does: the frozen floor also absorbs the hand templates' mismatch",
    )
    ap.add_argument(
        "--bb-size-modes",
        type=int,
        default=0,
        choices=(0, 1, 2),
        help="per-atom size modes (derivatives of the profile in ln size, this order) profiled per filter: "
        "a scene model that fits each atom's size in every filter",
    )
    ap.add_argument(
        "--bb-size-iters",
        type=int,
        default=0,
        help="Gauss-Newton steps that refit each atom's size per filter before the size modes are taken "
        "(template-free scene-model fit; needs --bb-size-modes)",
    )
    ap.add_argument(
        "--anchor-warmup",
        type=int,
        default=2,
        help="anchored arm: rounds in which only anchored atoms shape the templates (>= --rounds: all of them)",
    )
    ap.add_argument(
        "--anchor-gauge",
        type=float,
        default=0.0,
        help="anchored arm: weight of a shift-gauge penalty registered on the templates when the warmup ends "
        "(holds the continuum features where the anchors put them; 0 = off)",
    )
    ap.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="anchored arm: run only these cross-fit folds (with --checkpoint; default all)",
    )
    ap.add_argument(
        "--checkpoint",
        default="",
        help="anchored arm: directory for per-fold checkpoints; a run finding every fold there only scores",
    )
    ap.add_argument(
        "--anchor-dust",
        action="store_true",
        help="anchored arm: the anchored galaxies' dust depths are known too (held at the truth), a test of "
        "whether the dust zero point of the templates is what the redshift anchors leave free",
    )
    ap.add_argument(
        "--no-refit",
        action="store_true",
        help="anchored arm: skip the anchor-free refits; chi2 scores then use the anchored fits (redshift "
        "scores are unchanged)",
    )
    ap.add_argument("--out", default="")
    return ap


def main() -> None:
    a = build_parser().parse_args()
    res = run(a)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
