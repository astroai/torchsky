"""Per-source diagnostics of a SPHEREx-alone rest-frame fit (One Sky v7 track A, run A2c; ROADMAP_AND_HANDOFF.md
5.15).

A2b fitted the 14 SMACS sources SPHEREx measures with frozen and learned spectra; every arm tied on held-out
SPHEREx and every arm put three of the five spec-z cluster members (z = 0.39) near z = 0 with intervals that
exclude 0.39. These functions say why, source by source, from the fit and its normal equations alone:

- `exposure_free_fluxes`: each kept atom's free flux in each SPHEREx exposure (every kept atom free, the
  faint light and background profiled) with its sigma and LVF wavelength: the atom's measured spectrum,
  independent of any spectral model.
- `binned_spectrum`: those fluxes averaged in ln(lambda) bins with weights 1 / (sigma^2 s_e) (s_e the
  exposure's variance scale), and any model fluxes averaged with the same weights, so they compare bin by bin.
- `source_diagnostics`: per atom, the SPHEREx free-flux spectrum against (a) the spectrum JWST predicts
  (its free fluxes interpolated in ln(lambda), as the source selection uses), (b) the fit at its redshift and
  (c) the best fit at its spec-z (`learned_rest_frame.conditional_atom_fit`, neighbours held), with the chi2
  between (b) and (c); and its JWST free fluxes against the fluxes both fits predict there.

Reading: SPHEREx free fluxes far from the JWST prediction point at the data (blending at 6", calibration,
wavelength maps); agreement there but a large chi2 in favour of the wrong redshift points at the spectral
model; a small chi2 says SPHEREx cannot tell the two redshifts apart at that brightness.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from learned_rest_frame import WhitenedSystem, atom_responses, conditional_atom_fit
from spherex_sources import mean_ln_lambda


def exposure_free_fluxes(
    eqs: list[Any], ln_lam: torch.Tensor, d_ln_lam: torch.Tensor
) -> dict[str, np.ndarray]:
    """(E, N) free flux, sigma and mean ln(lambda) of every atom of single-exposure normal equations `eqs`
    (minimum-norm least squares; sigma from the pseudo-inverse Fisher matrix, inf where the exposure does not
    see the atom)."""
    E, N = len(eqs), eqs[0].G.shape[0] if eqs else 0
    flux, sig, lnl = np.zeros((E, N)), np.full((E, N), np.inf), np.full((E, N), np.nan)
    for e, eq in enumerate(eqs):
        lnl[e] = mean_ln_lambda(eq.trans_nl, ln_lam, d_ln_lam)
        if eq.L_factor.shape[0] == 0:
            continue
        flux[e] = np.linalg.lstsq(eq.L_factor, eq.y_target, rcond=None)[0]
        d = np.diag(np.linalg.pinv(eq.G))
        seen = np.diag(eq.G) > 0
        sig[e, seen] = np.sqrt(np.clip(d[seen], 1e-300, None))
    return {"flux": flux, "sigma": sig, "ln_lam": lnl}


def binned_spectrum(
    ln_lam: np.ndarray,
    flux: np.ndarray,
    sigma: np.ndarray,
    edges: np.ndarray,
    *,
    scale: np.ndarray | None = None,
    models: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Inverse-variance means of `flux` (weights 1 / (sigma^2 scale)) in the ln(lambda) bins `edges`, with
    their sigma, and each array of `models` averaged with the same weights. Empty bins are NaN."""
    scale = np.ones_like(flux) if scale is None else np.asarray(scale, np.float64)
    ok = np.isfinite(ln_lam) & np.isfinite(sigma) & (sigma > 0)
    wt = np.where(ok, 1.0 / (np.where(ok, sigma, 1.0) ** 2 * scale), 0.0)
    b = np.clip(
        np.searchsorted(edges, np.where(ok, ln_lam, edges[0])) - 1, 0, len(edges) - 2
    )
    inside = ok & (ln_lam >= edges[0]) & (ln_lam < edges[-1])
    nb = len(edges) - 1
    sw = np.bincount(b[inside], wt[inside], nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        out: dict[str, Any] = {
            "ln_lam": 0.5 * (edges[1:] + edges[:-1]),
            "flux": np.bincount(b[inside], (wt * flux)[inside], nb) / sw,
            "sigma": 1.0 / np.sqrt(sw),
            "n": np.bincount(b[inside], minlength=nb),
        }
        for k, m in (models or {}).items():
            out[k] = np.bincount(b[inside], (wt * m)[inside], nb) / sw
    return out


def _atom_fluxes(
    model: Any,
    system: WhitenedSystem,
    fit: dict[str, Any],
    n: int,
    z: float,
    tau: float,
    w: np.ndarray,
    kw: dict[str, Any],
) -> np.ndarray:
    """(E,) atom n's flux in every exposure of `system` at (z, tau, w), every other atom aside."""
    zz, tt = fit["z"].clone(), fit["tau"].clone()
    zz[n], tt[n] = z, tau
    idx = torch.tensor([n], device=zz.device)
    with torch.no_grad():
        S = atom_responses(
            model, system, zz, tt, kw["ln_lam"], kw["d_ln_lam"], kw["ref_rest"], idx
        )
    wt = torch.as_tensor(np.asarray(w, np.float64), dtype=S.dtype, device=S.device)
    return (wt[:, None] * S[0]).sum(0).cpu().numpy()


def source_diagnostics(
    model: Any,
    fit: dict[str, Any],
    *,
    train_sys: WhitenedSystem,
    spx_systems: list[WhitenedSystem],
    spx_eqs: list[list[Any]],
    spx_scales: list[dict[str, float]],
    spx_pred: list[np.ndarray],
    bb_sys: WhitenedSystem,
    bb_free: dict[str, dict[str, Any]],
    atoms_global: np.ndarray,
    z_spec: dict[int, float],
    tau_grid: np.ndarray,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    n_bins: int = 24,
    lam_range_um: tuple[float, float] = (0.74, 5.1),
) -> dict[int, dict[str, Any]]:
    """Per kept atom n (index into the fit; `atoms_global[n]` its Stage-One index): its SPHEREx free-flux
    spectrum over the exposures of `spx_systems` (built from `spx_eqs`, variance scales `spx_scales`, JWST
    predictions `spx_pred[i]` (N, E_i) in their order), binned, against the JWST prediction, the fit and the
    best fit at its spec-z (`z_spec`, by fit index; conditional on the neighbours, on `train_sys`, the
    system the fit was made on); the chi2 between the two fits; JWST free fluxes per filter of `bb_sys` with
    both fits' predictions. Returns plain lists, ready for JSON."""
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln_lam, ref_rest=ref_rest)
    edges = np.linspace(
        math.log(lam_range_um[0]), math.log(lam_range_um[1]), n_bins + 1
    )
    free = [exposure_free_fluxes(eqs, ln_lam, d_ln_lam) for eqs in spx_eqs]
    pos = [{eq.name: e for e, eq in enumerate(eqs)} for eqs in spx_eqs]
    N = train_sys.n_atoms
    out: dict[int, dict[str, Any]] = {}
    for n in range(N):
        z_hat, t_hat = float(fit["z"][n]), float(fit["tau"][n])
        w_hat = fit["w"][n].detach().cpu().numpy()
        fits = {"fit": {"z": z_hat, "tau": t_hat, "w": w_hat}}
        rec: dict[str, Any] = {
            "atom": int(atoms_global[n]),
            "z_hat": z_hat,
            "tau_hat": t_hat,
        }
        if n in z_spec:
            zs = float(z_spec[n])
            c = conditional_atom_fit(
                model, train_sys, fit, n, np.array([z_hat, zs]), tau_grid=tau_grid, **kw
            )
            fits["specz"] = {"z": zs, "tau": float(c["tau"][1]), "w": c["w"][1]}
            rec.update(
                z_spec=zs,
                tau_specz=float(c["tau"][1]),
                w_specz=c["w"][1].tolist(),
                q_fit=float(c["q"][0]),
                q_specz=float(c["q"][1]),
                dchi2_specz=float(c["q"][1] - c["q"][0]),
            )
        cols: dict[str, list[np.ndarray]] = {
            k: [] for k in ("ln_lam", "flux", "sigma", "scale", "jwst_pred", *fits)
        }
        for i, sys_i in enumerate(spx_systems):
            e_idx = np.array([pos[i][nm] for nm in sys_i.names])
            cols["ln_lam"].append(free[i]["ln_lam"][e_idx, n])
            cols["flux"].append(free[i]["flux"][e_idx, n])
            cols["sigma"].append(free[i]["sigma"][e_idx, n])
            cols["scale"].append(
                np.array([spx_scales[i].get(nm, 1.0) for nm in sys_i.names])
            )
            cols["jwst_pred"].append(spx_pred[i][n, e_idx])
            for k, p in fits.items():
                cols[k].append(
                    _atom_fluxes(model, sys_i, fit, n, p["z"], p["tau"], p["w"], kw)
                )
        cat = {k: np.concatenate(v) for k, v in cols.items()}
        sp = binned_spectrum(
            cat["ln_lam"],
            cat["flux"],
            cat["sigma"],
            edges,
            scale=cat["scale"],
            models={k: cat[k] for k in ("jwst_pred", *fits)},
        )
        rec["spherex_binned"] = {k: np.asarray(v).tolist() for k, v in sp.items()}
        # agreement of the measured SPHEREx spectrum with JWST's prediction: chi2 per bin and the flux ratio
        good = np.isfinite(sp["flux"]) & np.isfinite(sp["sigma"])
        rec["spherex_vs_jwst"] = {
            "chi2_per_bin": float(
                np.mean(
                    ((sp["flux"][good] - sp["jwst_pred"][good]) / sp["sigma"][good])
                    ** 2
                )
            )
            if good.any()
            else None,
            "ratio_weighted": float(
                np.sum(sp["flux"][good] / sp["sigma"][good] ** 2)
                / np.sum(sp["jwst_pred"][good] / sp["sigma"][good] ** 2)
            )
            if good.any() and np.sum(sp["jwst_pred"][good]) > 0
            else None,
            "snr_total": float(
                np.sum(sp["flux"][good] / sp["sigma"][good] ** 2)
                / math.sqrt(np.sum(1.0 / sp["sigma"][good] ** 2))
            )
            if good.any()
            else None,
        }
        # JWST: one merged equation per filter, named by the filter (`merge_broadband_groups`)
        bb_model = {
            k: _atom_fluxes(model, bb_sys, fit, n, p["z"], p["tau"], p["w"], kw)
            for k, p in fits.items()
        }
        jw: dict[str, Any] = {}
        for e, g in enumerate(bb_sys.names):
            if g not in bb_free:
                continue
            jw[g] = {
                "ln_lam": bb_free[g]["ln_lam"],
                "free": float(bb_free[g]["flux"][atoms_global[n]]),
                "sigma": float(bb_free[g]["sigma"][atoms_global[n]]),
            } | {k: float(v[e]) for k, v in bb_model.items()}
        rec["jwst"] = jw
        out[n] = rec
    return out


def plot_diagnostics(
    diag: dict[int, dict[str, Any]], path: str, title: str = ""
) -> bool:
    """One panel per atom: binned SPHEREx free fluxes (points), JWST prediction (grey), the fit (solid) and
    the best fit at spec-z (dashed), JWST free fluxes (squares). Returns False when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    keys = sorted(diag)
    nc = 4
    nr = max(1, math.ceil(len(keys) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.2 * nr), squeeze=False)
    for ax in axes.ravel()[len(keys) :]:
        ax.axis("off")
    for ax, n in zip(axes.ravel(), keys):
        d = diag[n]
        sp = {k: np.asarray(v, dtype=float) for k, v in d["spherex_binned"].items()}
        lam = np.exp(sp["ln_lam"])
        ok = np.isfinite(sp["flux"])  # lines join the bins with data only
        ax.errorbar(
            lam[ok],
            sp["flux"][ok],
            sp["sigma"][ok],
            fmt="o",
            ms=3,
            color="k",
            label="SPHEREx free",
        )
        curves = [("jwst_pred", "-", "0.6", "JWST interp.")]
        curves.append(("fit", "-", "C0", f"fit z={d['z_hat']:.2f}"))
        if "specz" in sp:
            curves.append(
                (
                    "specz",
                    "--",
                    "C3",
                    f"z_spec={d['z_spec']:.2f} (dchi2 {d['dchi2_specz']:+.1f})",
                )
            )
        for k, ls, col, lab in curves:
            ax.plot(
                lam[ok],
                sp[k][ok],
                ls,
                color=col,
                lw=2 if k == "jwst_pred" else 1.2,
                label=lab,
            )
        jx = [math.exp(r["ln_lam"]) for r in d["jwst"].values()]
        jy = [r["free"] for r in d["jwst"].values()]
        js = [r["sigma"] for r in d["jwst"].values()]
        ax.errorbar(jx, jy, js, fmt="s", ms=4, color="C2", label="JWST free")
        # y range from the curves and the JWST fluxes: one badly measured bin must not hide the rest
        ref = np.concatenate([sp[k][ok] for k, *_ in curves] + [np.asarray(jy, float)])
        ref = ref[np.isfinite(ref)]
        if ref.size:
            lo, hi = min(0.0, float(ref.min())), float(ref.max())
            pad = 0.3 * (hi - lo if hi > lo else abs(hi) + 1e-12)
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_xscale("log")
        ax.set_title(f"atom {d['atom']}", fontsize=9)
        ax.legend(fontsize=6)
        ax.set_xlabel("lambda [um]", fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True
