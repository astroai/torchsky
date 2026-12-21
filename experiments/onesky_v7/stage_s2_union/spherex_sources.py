"""The Stage-One atoms SPHEREx can measure, and the normal equations of those atoms alone (One Sky v7 track A,
run A2; ROADMAP_AND_HANDOFF.md 5.14).

Run A1 fitted all 616 JWST atoms of the 32" SMACS box to SPHEREx: about 2,000 whitened SPHEREx rows for 616
sources, each with a redshift, a brightness and a spectral shape, so most fluxes and redshifts were not
identifiable (19 of its 43 spec-z atoms got zero flux and scored noise). As in SPHEREx's own forced photometry,
run A2 fits only the sources that a reference catalogue (here the JWST free fluxes) predicts SPHEREx measures;
the light of every other atom is one nuisance image per exposure.

- `broadband_free_fluxes`: each atom's free flux in each broadband filter (its exposures merged), its sigma,
  and the filter's mean ln(lambda).
- `predicted_spherex_fluxes`: each atom's flux in each SPHEREx exposure, interpolated linearly in ln(lambda)
  between those filters at the atom's own LVF wavelength (flat beyond the end filters). Both instruments'
  transmissions integrate to one in ln(lambda) and both images are MJy/sr, so the fluxes share a unit.
- `select_measurable`: atoms in decreasing predicted S/N; one is kept when every kept atom keeps a predicted
  S/N >= `min_snr` over the SPHEREx exposures with all kept atoms' fluxes free in each exposure. A blend
  SPHEREx cannot split keeps its brighter atom; the selection never looks at the SPHEREx pixel values.
- `reduce_to_atoms`: an exposure's normal equations for the kept atoms, every other atom profiled exactly:
  as one faint-light image with fixed relative fluxes and a free amplitude (SPHEREx), or each with its own
  free flux (broadband, which resolves them).
- `pixel_chi2`: each exposure's pixel chi2 per pixel of a fit and of the null (background and nuisances
  only) from its normal equations alone, and the summed chi2 change against the null.
- `moderated_variance_scales` (run A2b, handoff 5.15): each SPHEREx exposure's variance scale from its own
  free-flux fit, shrunk towards the population (Smyth 2004). One corrupt A2 training exposure (free-flux
  reduced chi2 184,000; the next worst 66) held 98.6 % of the training chi2 and bent every spectrum at 5 um.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import torch

from learned_rest_frame import (
    WhitenedSystem,
    _whiten,
    merge_broadband_groups,
    system_chi2,
)


def mean_ln_lambda(
    trans_nl: torch.Tensor, ln_lam: torch.Tensor, d_ln_lam: torch.Tensor
) -> np.ndarray:
    """(N,) transmission-weighted mean ln(lambda) of each atom's bandpass (NaN where it has none)."""
    t = (
        trans_nl.to(torch.float64)
        * d_ln_lam.to(trans_nl.device, torch.float64)[None, :]
    )
    s = t.sum(1)
    m = (t * ln_lam.to(trans_nl.device, torch.float64)[None, :]).sum(1) / s.clamp(
        min=1e-300
    )
    return torch.where(s > 0, m, torch.full_like(m, float("nan"))).cpu().numpy()


def broadband_free_fluxes(
    eqs: list[Any], ln_lam: torch.Tensor, d_ln_lam: torch.Tensor
) -> dict[str, dict[str, Any]]:
    """Per broadband filter (its exposures merged, `merge_broadband_groups`): every atom's free flux (least
    squares, every atom its own flux), its sigma (diagonal of the inverse Fisher matrix) and the filter's
    mean ln(lambda)."""
    out: dict[str, dict[str, Any]] = {}
    for eq in merge_broadband_groups([e for e in eqs if e.kind == "broadband"]):
        f = np.linalg.lstsq(eq.L_factor, eq.y_target, rcond=None)[0]
        sig = np.sqrt(np.clip(np.diag(np.linalg.pinv(eq.G)), 0.0, None))
        lnl = mean_ln_lambda(eq.trans_nl, ln_lam, d_ln_lam)
        out[eq.group] = {
            "flux": f,
            "sigma": sig,
            "ln_lam": float(np.nanmedian(lnl)),
            "seen": (np.diag(eq.G) > 0) & (sig > 0),
        }
    return out


def _interp_rows(xq: np.ndarray, x: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Row n of F (values at the sorted x) interpolated linearly at xq[n]; flat beyond the ends; 0 at NaN."""
    N, nf = F.shape
    if nf == 1:
        return np.where(np.isfinite(xq), F[:, 0], 0.0)
    xs = np.where(np.isfinite(xq), xq, x[0])
    j = np.clip(np.searchsorted(x, xs), 1, nf - 1)
    t = np.clip((xs - x[j - 1]) / (x[j] - x[j - 1]), 0.0, 1.0)
    r = np.arange(N)
    v = (1.0 - t) * F[r, j - 1] + t * F[r, j]
    return np.where(np.isfinite(xq), v, 0.0)


def predicted_spherex_fluxes(
    spx_eqs: list[Any],
    free: dict[str, dict[str, Any]],
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
) -> np.ndarray:
    """(N, E): each atom's predicted flux in each SPHEREx exposure, from its broadband free fluxes (negative
    ones set to zero) interpolated in ln(lambda) at the atom's LVF mean wavelength in that exposure."""
    names = sorted(free, key=lambda g: free[g]["ln_lam"])
    if not names:
        raise ValueError("no broadband free fluxes to predict SPHEREx fluxes from")
    x = np.array([free[g]["ln_lam"] for g in names])
    F = np.stack([np.clip(free[g]["flux"], 0.0, None) for g in names], 1)
    out = np.zeros((F.shape[0], len(spx_eqs)))
    for e, eq in enumerate(spx_eqs):
        out[:, e] = _interp_rows(mean_ln_lambda(eq.trans_nl, ln_lam, d_ln_lam), x, F)
    return out


def _marginal_variance(G: torch.Tensor, rel_tol: float = 1e-12) -> torch.Tensor:
    """(E, k): [G_e^+]_nn of each atom with every other atom of the block free; inf where exposure e cannot
    tell atom n apart (the atom has weight outside G_e's numerical range, as in `marginal_free_fluxes`)."""
    ev, U = torch.linalg.eigh(0.5 * (G + G.transpose(-1, -2)))
    top = ev.amax(-1, keepdim=True)
    ok = (ev > rel_tol * top) & (top > 0)
    inv = torch.where(ok, 1.0 / ev.clamp(min=1e-300), torch.zeros_like(ev))
    U2 = U * U
    var = (U2 * inv[:, None, :]).sum(-1)
    null = 1.0 - (U2 * ok[:, None, :].to(U.dtype)).sum(-1)
    seen = (null < 1e-6) & (var > 0)
    return torch.where(seen, var, torch.full_like(var, float("inf")))


def select_measurable(
    G_list: list[np.ndarray],
    pred: np.ndarray,
    *,
    min_snr: float = 5.0,
    device: str = "cpu",
    faint: bool = False,
    exclude: np.ndarray | None = None,
    L_list: list[np.ndarray] | None = None,
    prior_var: np.ndarray | None = None,
) -> dict[str, Any]:
    """Greedy forward selection of the atoms the exposures measure.

    `G_list`: each exposure's (N, N) background-profiled Fisher matrix of the atom fluxes; `pred` (N, E): the
    predicted fluxes. An atom's predicted S/N^2 is sum_e pred_ne^2 / var_ne, with var_ne its flux variance in
    exposure e when every other kept atom's flux is free there. Atoms are visited in decreasing isolated S/N
    (no other atom); one is kept when, with it, every kept atom has S/N >= `min_snr`. Uses the predicted
    fluxes and the noise model only, never the pixel values, so the scored fit sees no selection on its
    own data. `min_snr` = 5 is the usual detection threshold.

    `faint` (run A2d): the variances also profile the faint-light image of every atom not kept (fluxes
    `pred`, one free amplitude per exposure), exactly as `reduce_to_atoms(eq, keep, pred[:, e])` does for
    the fit. Without it (A2) an atom on top of many faint ones is credited with S/N it loses in the fit
    (A2c: cluster member 169, predicted S/N 7.3, measured 0.15). `exclude`: atoms never kept (they stay in
    the faint light, or among the neighbours).

    `prior_var` (N, E) with each exposure's whitened factor in `L_list` (run A3): the variances marginalise
    every atom not kept with its flux prior N(pred, prior_var), exactly as `reduce_with_priors` does for
    the fit (atoms with infinite variance profiled)."""
    N, E = pred.shape
    if len(G_list) != E:
        raise ValueError(f"{len(G_list)} Fisher matrices for {E} exposures")
    if prior_var is not None and (faint or L_list is None or len(L_list) != E):
        raise ValueError("prior_var needs L_list for every exposure and excludes faint")
    diag = np.stack([np.diag(G) for G in G_list], 1)  # (N, E)
    iso = np.sqrt(np.sum(pred * pred * diag, 1))
    cand = np.argsort(-iso, kind="stable")
    cand = cand[iso[cand] >= min_snr]
    if exclude is not None and len(exclude):
        cand = cand[~np.isin(cand, np.asarray(exclude))]
    dev = torch.device(device)
    Gc = torch.as_tensor(
        np.stack([G[np.ix_(cand, cand)] for G in G_list]),
        dtype=torch.float64,
        device=dev,
    )
    P2 = torch.as_tensor(pred[cand] ** 2, dtype=torch.float64, device=dev)  # (C, E)
    if faint:
        # G_e p_e over every atom and p_e^T G_e p_e: the faint image's Fisher terms for any kept set follow
        Gp = np.stack([G @ pred[:, e] for e, G in enumerate(G_list)])  # (E, N)
        pGp = torch.as_tensor(
            np.einsum("en,ne->e", Gp, pred), dtype=torch.float64, device=dev
        )
        Gpc = torch.as_tensor(Gp[:, cand], dtype=torch.float64, device=dev)  # (E, C)
        Pc = torch.as_tensor(pred[cand].T, dtype=torch.float64, device=dev)  # (E, C)
    if prior_var is not None:
        # per exposure: free (infinite-variance) atoms projected out, A_e = I + L V L^T over every atom with a
        # prior; a trial set t is free: Sigma_t = A_e - L_t V_t L_t^T, G_t = L_t^T Sigma_t^-1 L_t
        proj = []
        for e, L in enumerate(L_list):
            unc = np.flatnonzero(~np.isfinite(prior_var[:, e]))
            proj.append(
                _complement_basis(np.asarray(L)[:, unc], 1e-12).T @ np.asarray(L)
            )
        rmax = max(1, max(Lp.shape[0] for Lp in proj))
        A_np = np.zeros((E, rmax, rmax))
        Lc_np = np.zeros((E, rmax, cand.size))
        for e, Lp in enumerate(proj):
            v = np.where(np.isfinite(prior_var[:, e]), prior_var[:, e], 0.0)
            k = Lp.shape[0]
            A_np[e] = np.eye(rmax)
            A_np[e, :k, :k] += (Lp * v) @ Lp.T
            Lc_np[e, :k] = Lp[:, cand]
        A_pr = torch.as_tensor(A_np, dtype=torch.float64, device=dev)
        Lc_pr = torch.as_tensor(Lc_np, dtype=torch.float64, device=dev)
        Vc_pr = torch.as_tensor(
            np.nan_to_num(prior_var[cand].T, posinf=0.0),
            dtype=torch.float64,
            device=dev,
        )  # (E, C)
    kept: list[int] = []
    snr_kept = np.zeros(0)
    for i in range(cand.size):
        trial = kept + [i]
        t = torch.as_tensor(trial, device=dev)
        Gt = Gc[:, t][:, :, t]  # (E, k, k)
        if faint:
            # faint weights p_O = p with the kept atoms zeroed: g = G[K, O] p_O, c = p_O^T G[O, O] p_O
            pk = Pc[:, t]  # (E, k)
            Gkk_pk = torch.einsum("ekj,ej->ek", Gt, pk)
            g = Gpc[:, t] - Gkk_pk
            c = pGp - 2.0 * (pk * Gpc[:, t]).sum(1) + (pk * Gkk_pk).sum(1)
            pos = c > 1e-300 * pGp.abs().clamp(min=1e-300)
            upd = torch.where(
                pos[:, None, None],
                g[:, :, None] * g[:, None, :] / c.clamp(min=1e-300)[:, None, None],
                torch.zeros_like(Gt),
            )
            Gt = Gt - upd
        if prior_var is not None:
            Lt = Lc_pr[:, :, t]  # (E, r, k)
            Sig = A_pr - torch.einsum("erk,ek,esk->ers", Lt, Vc_pr[:, t], Lt)
            Gt = Lt.transpose(1, 2) @ torch.linalg.solve(Sig, Lt)
        var = _marginal_variance(Gt)  # (E, k)
        snr = torch.sqrt((P2[t].T / var).sum(0)).cpu().numpy()
        if np.all(snr >= min_snr):
            kept, snr_kept = trial, snr
    keep = cand[kept]
    order = np.argsort(keep)
    return {
        "keep": keep[order],
        "snr": snr_kept[order],
        "iso_snr": iso,
        "n_candidates": int(cand.size),
        "min_snr": float(min_snr),
    }


def measured_snr(
    eqs: list[Any],
    pred: np.ndarray,
    *,
    scales: dict[str, float] | None = None,
) -> np.ndarray:
    """(k,) each atom's matched-filter detection S/N in exposures `eqs` (normal equations of the kept atoms
    alone, `reduce_to_atoms`), with its predicted fluxes `pred` (k, E) as the filter:

        t_n = sum_e p_ne f_ne / v_ne / sqrt(sum_e p_ne^2 / v_ne),  v_ne = sigma_ne^2 s_e,

    f_ne and sigma_ne its free flux and marginal sigma in exposure e (every kept atom free, the faint light
    and background profiled), s_e the exposure's variance scale. N(0, 1) without the source; the expected
    value is the predicted S/N when the prediction is right. An atom whose predicted spectrum comes from one
    spurious JWST band (A2c: four of the six kept atoms without spec-z) has t ~ 0."""
    scales = scales or {}
    k, E = pred.shape
    if len(eqs) != E:
        raise ValueError(f"{len(eqs)} exposures for predictions of {E}")
    num, den = np.zeros(k), np.zeros(k)
    for e, eq in enumerate(eqs):
        if eq.L_factor.shape[0] == 0:
            continue
        f = np.linalg.lstsq(eq.L_factor, eq.y_target, rcond=None)[0]
        var = np.diag(np.linalg.pinv(eq.G)) * float(scales.get(eq.name, 1.0))
        seen = (np.diag(eq.G) > 0) & (var > 0)
        v = np.where(seen, var, np.inf)
        num += np.where(seen, pred[:, e] * f / v, 0.0)
        den += np.where(seen, pred[:, e] ** 2 / v, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.sqrt(den), 0.0)


def reduce_to_atoms(
    eq: Any,
    keep: np.ndarray,
    faint: np.ndarray | None = None,
    rel_tol: float = 1e-12,
) -> Any:
    """`eq` for the atoms `keep` alone, every other atom profiled exactly.

    `faint` (N,) given: the other atoms are one image, sum_d faint_d M_d (negative entries set to zero), with
    a free amplitude: G' = G_kk - g g^T / c, b' = b_k - g (b_d . p) / c with g = G_kd p, c = p^T G_dd p.
    `faint` None: each other atom has its own free flux (Schur complement on G_dd's numerical range).
    chi2_free and dof_free stay those of the free-flux fit of this exposure with the nuisances profiled
    (`chi2_free + |y|^2` is the background-profiled y^T W y of a single exposure's equations; it is not for
    the merged groups of `merge_broadband_groups`, whose chi2_free sums per-exposure fits)."""
    N = eq.G.shape[0]
    keep = np.asarray(keep, np.int64)
    drop = np.setdiff1d(np.arange(N), keep)
    c0 = float(eq.chi2_free) + float(eq.y_target @ eq.y_target)
    Gkk = eq.G[np.ix_(keep, keep)].copy()
    bk = eq.b[keep].copy()
    n_nuis = 0
    if drop.size:
        Gkd = eq.G[np.ix_(keep, drop)]
        Gdd = eq.G[np.ix_(drop, drop)]
        bd = eq.b[drop]
        if faint is None:
            ev, U = np.linalg.eigh(0.5 * (Gdd + Gdd.T))
            top = float(ev.max()) if ev.size else 0.0
            ok = ev > rel_tol * top if top > 0 else np.zeros(ev.size, bool)
            Ur, er = U[:, ok], ev[ok]
            A = Gkd @ Ur
            ud = Ur.T @ bd
            Gkk = Gkk - (A / er) @ A.T
            bk = bk - (A / er) @ ud
            c0 -= float(ud @ (ud / er))
            n_nuis = int(ok.sum())
        else:
            p = np.clip(np.asarray(faint, np.float64)[drop], 0.0, None)
            c = float(p @ Gdd @ p)
            scale = float((p * p) @ np.diag(Gdd))
            if scale > 0 and c > rel_tol * scale:
                g = Gkd @ p
                bc = float(bd @ p)
                Gkk = Gkk - np.outer(g, g) / c
                bk = bk - g * (bc / c)
                c0 -= bc * bc / c
                n_nuis = 1
    keep_t = torch.as_tensor(keep, device=eq.trans_nl.device)
    new = _whiten(eq, Gkk, bk, trans_nl=eq.trans_nl[keep_t])
    rank_old, rank_new = int(eq.L_factor.shape[0]), int(new.L_factor.shape[0])
    return dataclasses.replace(
        new,
        chi2_free=c0 - float(new.y_target @ new.y_target),
        dof_free=int(eq.dof_free) + rank_old - rank_new - n_nuis,
    )


def _interp_with_variance(
    xq: np.ndarray, x: np.ndarray, F: np.ndarray, S: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """F (values at the sorted x, sigmas S) interpolated linearly at xq, flat beyond the ends, and the
    variance of that interpolation from S alone."""
    if x.size == 1:
        return np.full(xq.shape, F[0]), np.full(xq.shape, S[0] ** 2)
    xs = np.where(np.isfinite(xq), xq, x[0])
    j = np.clip(np.searchsorted(x, xs), 1, x.size - 1)
    t = np.clip((xs - x[j - 1]) / (x[j] - x[j - 1]), 0.0, 1.0)
    p = (1.0 - t) * F[j - 1] + t * F[j]
    v = (1.0 - t) ** 2 * S[j - 1] ** 2 + t**2 * S[j] ** 2
    return p, v


def _filter_table(free: dict[str, dict[str, Any]]):
    names = sorted(free, key=lambda g: free[g]["ln_lam"])
    if not names:
        raise ValueError("no broadband free fluxes")
    x = np.array([free[g]["ln_lam"] for g in names])
    F = np.stack([np.clip(free[g]["flux"], 0.0, None) for g in names], 1)
    S = np.stack([np.asarray(free[g]["sigma"], np.float64) for g in names], 1)
    seen = np.stack(
        [np.asarray(free[g].get("seen", free[g]["sigma"] > 0), bool) for g in names], 1
    )
    return x, F, S, seen


def interpolation_error_fraction(
    free: dict[str, dict[str, Any]],
    *,
    nu: float = 4.0,
    grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """The fractional error `delta` of predicting a flux by linear interpolation in ln(lambda) between two
    broadband filters, from leave-one-filter-out cross-validation on the reference photometry itself: each
    atom's flux in every filter with a seen filter on both sides is predicted from those two, and delta
    maximises the Student-t (`nu` = 4, robust to single-band artefacts) likelihood of the residuals with
    variance sigma_j^2 + var(prediction) + (delta * prediction)^2. The held-out filter sits two gaps from
    its neighbours where a SPHEREx wavelength sits within one, so delta is conservative for SPHEREx. Uses
    no SPHEREx pixel."""
    x, F, S, seen = _filter_table(free)
    r_all, m_all, p_all = [], [], []
    for n in range(F.shape[0]):
        s = np.flatnonzero(seen[n])
        for i in range(1, s.size - 1):
            a, j, b = s[i - 1], s[i], s[i + 1]
            t = (x[j] - x[a]) / (x[b] - x[a])
            p = (1.0 - t) * F[n, a] + t * F[n, b]
            r_all.append(F[n, j] - p)
            m_all.append(
                S[n, j] ** 2 + (1.0 - t) ** 2 * S[n, a] ** 2 + t**2 * S[n, b] ** 2
            )
            p_all.append(p)
    r, m, p = map(np.asarray, (r_all, m_all, p_all))
    if grid is None:
        grid = np.concatenate([[0.0], np.geomspace(1e-3, 3.0, 120)])
    if r.size == 0:
        return {"delta": 0.0, "n": 0, "grid": grid.tolist(), "loglik": []}
    from scipy.special import gammaln

    ll = []
    for d in grid:
        v = m + (d * p) ** 2
        ok = v > 0
        z2 = r[ok] ** 2 / v[ok]
        ll.append(
            float(
                np.sum(
                    gammaln((nu + 1) / 2)
                    - gammaln(nu / 2)
                    - 0.5 * np.log(nu * np.pi * v[ok])
                    - (nu + 1) / 2 * np.log1p(z2 / nu)
                )
            )
        )
    best = int(np.argmax(ll))
    return {
        "delta": float(grid[best]),
        "n": int(r.size),
        "median_z2_at_zero": float(np.median(r**2 / np.where(m > 0, m, np.inf))),
        "grid": grid.tolist(),
        "loglik": ll,
    }


def predicted_fluxes_and_variance(
    spx_eqs: list[Any],
    free: dict[str, dict[str, Any]],
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    *,
    frac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """(N, E) each atom's predicted flux in each SPHEREx exposure and its variance: the broadband free
    fluxes interpolated in ln(lambda) over only the filters that see the atom (a filter whose footprint
    misses it has no flux for it, not zero flux), flat beyond its end filters, with variance from the
    filters' sigmas plus (`frac` * prediction)^2 for the interpolation itself
    (`interpolation_error_fraction`). An atom no filter sees gets 0 with infinite variance (free); an atom
    without transmission in an exposure gets 0 with variance 0 (it has no column there)."""
    x, F, S, seen = _filter_table(free)
    N, E = F.shape[0], len(spx_eqs)
    xq = np.stack(
        [mean_ln_lambda(eq.trans_nl, ln_lam, d_ln_lam) for eq in spx_eqs], 1
    ).reshape(N, E)
    pred = np.zeros((N, E))
    var = np.full((N, E), np.inf)
    for n in range(N):
        s = np.flatnonzero(seen[n])
        if s.size == 0:
            continue
        p, v = _interp_with_variance(xq[n], x[s], F[n, s], S[n, s])
        pred[n], var[n] = p, v + (frac * p) ** 2
    off = ~np.isfinite(xq)
    pred[off], var[off] = 0.0, 0.0
    return pred, var


def _complement_basis(A: np.ndarray, rel_tol: float) -> np.ndarray:
    """(r, r - q) orthonormal basis of the orthogonal complement of A's column space (q its rank)."""
    r = A.shape[0]
    if A.shape[1] == 0 or r == 0:
        return np.eye(r)
    U, sv, _ = np.linalg.svd(A, full_matrices=True)
    q = (
        int(np.sum(sv > math.sqrt(rel_tol) * sv.max()))
        if sv.size and sv.max() > 0
        else 0
    )
    return U[:, q:]


def reduce_with_priors(
    eq: Any,
    keep: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    rel_tol: float = 1e-12,
) -> Any:
    """`eq` for the atoms `keep` alone, every other atom d marginalised with a Gaussian prior on its flux,
    f_d ~ N(mean_d, var_d) (`predicted_fluxes_and_variance`); var_d = inf: free (profiled); 0: fixed.

    In the exposure's whitened space (||L f - y||^2 + chi2_free), y - L_d mean_d ~ N(L_k f_k, S) with
    S = I + L_d diag(var_d) L_d^T: with R R^T = S, the kept atoms see y' = R^-1 (y - L_d mean_d) and
    L_k' = R^-1 L_k, and the free atoms' directions are projected out. This is the exact marginal
    likelihood of the kept fluxes (up to a constant), between `reduce_to_atoms`'s two limits: every other
    atom free (var = inf) and the faint light fixed at its prediction (var = 0, no free amplitude). A
    neighbour can take light only within what its reference photometry allows, so a blended atom's flux
    no longer follows which neighbours are free (A2c/A2d: member 6 at 0.09x, then 2.6x its JWST flux).
    chi2_free and dof_free become those of the marginal fit (kept atoms free)."""
    from scipy.linalg import solve_triangular

    N = eq.G.shape[0]
    keep = np.asarray(keep, np.int64)
    drop = np.setdiff1d(np.arange(N), keep)
    mean = np.asarray(mean, np.float64)
    var = np.asarray(var, np.float64)
    if mean.shape != (N,) or var.shape != (N,):
        raise ValueError(f"mean and var must be ({N},)")
    if np.any(np.isnan(var[drop])) or np.any(var[drop] < 0):
        raise ValueError("prior variances must be >= 0 (inf for free)")
    fin = drop[np.isfinite(var[drop])]
    if not np.all(np.isfinite(mean[fin])):
        raise ValueError("prior means must be finite where the variance is")
    unc = drop[~np.isfinite(var[drop])]
    L = np.asarray(eq.L_factor, np.float64)
    y = np.asarray(eq.y_target, np.float64)
    r = L.shape[0]
    Ld = L[:, fin]
    R = np.linalg.cholesky(np.eye(r) + (Ld * var[fin]) @ Ld.T) if r else np.eye(0)
    yw = solve_triangular(R, y - Ld @ mean[fin], lower=True)
    Lkw = solve_triangular(R, L[:, keep], lower=True)
    n_nuis = 0
    if unc.size:
        B = _complement_basis(solve_triangular(R, L[:, unc], lower=True), rel_tol)
        n_nuis = r - B.shape[1]
        yw, Lkw = B.T @ yw, B.T @ Lkw
    c0 = float(eq.chi2_free) + float(yw @ yw)
    keep_t = torch.as_tensor(keep, device=eq.trans_nl.device)
    new = _whiten(eq, Lkw.T @ Lkw, Lkw.T @ yw, trans_nl=eq.trans_nl[keep_t])
    return dataclasses.replace(
        new,
        chi2_free=c0 - float(new.y_target @ new.y_target),
        dof_free=int(eq.dof_free) + r - int(new.L_factor.shape[0]) - n_nuis,
    )


def _trigamma_inverse(x: float) -> float:
    """y with trigamma(y) = x (Newton on 1 / trigamma, as limma's `trigammaInverse`)."""
    from scipy.special import polygamma

    if x > 1e7:
        return 1.0 / math.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = float(polygamma(1, y))
        dif = tri * (1.0 - tri / x) / float(polygamma(2, y))
        y += dif
        if -dif / y < 1e-8:
            break
    return y


def moderated_variance_scales(
    chi2: np.ndarray,
    dof: np.ndarray,
    *,
    prior: tuple[float, float] | None = None,
    floor: float = 1.0,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Per-exposure variance scales from free-flux fits, shrunk to the population (empirical Bayes).

    Exposure e's free-flux reduced chi2 s2_e = chi2_e / dof_e is a scaled chi2: s2_e ~ sigma2_e chi2_{dof_e} /
    dof_e, with sigma2_e the factor its pixel variances are off by (unflagged bad pixels, unmodelled light,
    PSF error, missing source photon noise). With the conjugate prior sigma2_e ~ s0^2 d0 / chi2_{d0}, fitted to
    all exposures by moments of log s2_e (Smyth 2004, Stat. Appl. Genet. Mol. Biol. 3:3, `fitFDist`), the
    posterior scale is (d0 s0^2 + chi2_e) / (d0 + dof_e): an exposure with few residual degrees of freedom
    keeps close to s0^2, and one whose free fit misses by orders of magnitude is down-weighted by as much,
    without a threshold. An exposure without residual degrees of freedom takes s0^2. Every scale is floored
    at `floor` (pixel noise is a lower bound: an exposure is never weighed above it).

    `prior` (d0, s0^2): use a prior fitted elsewhere (the training exposures' prior for held-out ones)
    instead of fitting one here. Returns (scales, (d0, s0^2)); d0 is inf when the scatter of log s2_e is
    no larger than chi2 sampling noise alone (then every exposure takes s0^2)."""
    from scipy.special import digamma, polygamma

    chi2 = np.asarray(chi2, np.float64)
    dof = np.asarray(dof, np.float64)
    if chi2.shape != dof.shape:
        raise ValueError("chi2 and dof differ in shape")
    ok = (dof > 0) & np.isfinite(chi2) & (chi2 > 0)
    if prior is None:
        if ok.sum() < 2:
            raise ValueError("need two exposures with residual degrees of freedom")
        d, z = dof[ok], np.log(chi2[ok] / dof[ok])
        e = z - digamma(d / 2) + np.log(d / 2)
        emean = float(e.mean())
        evar = float(e.var(ddof=1) - polygamma(1, d / 2).mean())
        if evar > 0:
            d0 = 2.0 * _trigamma_inverse(evar)
            s0 = math.exp(emean + digamma(d0 / 2) - math.log(d0 / 2))
        else:
            d0, s0 = math.inf, math.exp(emean)
    else:
        d0, s0 = float(prior[0]), float(prior[1])
        if not (d0 > 0 and s0 > 0):
            raise ValueError(f"invalid prior {prior}")
    out = np.full(chi2.shape, s0)
    if math.isfinite(d0):
        has = (dof > 0) & np.isfinite(chi2)
        out[has] = (d0 * s0 + np.maximum(chi2[has], 0.0)) / (d0 + dof[has])
    return np.maximum(out, floor), (d0, s0)


def pixel_chi2(
    model: Any,
    system: WhitenedSystem,
    eqs: list[Any],
    fit: dict[str, Any],
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    var_scale: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Per exposure of `system` (built from `eqs` without variance scaling): pixel chi2 per pixel of the fit,
    chi2_free + |L f - y|^2, and of the null (no kept atom: background and nuisances only), chi2_free + |y|^2;
    and the medians over SPHEREx and over each broadband group. Exact for single-exposure equations.

    Also the summed SPHEREx chi2 change against the null, sum_e (|L f - y|^2 - |y|^2) (negative: the fit
    explains light the null leaves), raw and, with `var_scale` (exposure name -> variance scale, e.g.
    `moderated_variance_scales`; 1 for a name it lacks), with each exposure divided by its scale."""
    if system.var_scale is not None and not torch.all(system.var_scale == 1):
        raise ValueError("pixel_chi2 needs a system without variance scaling")
    by_name = {eq.name: eq for eq in eqs}
    loss = (
        system_chi2(
            model,
            system,
            fit["z"],
            fit["tau"],
            fit["w"],
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
        )
        .cpu()
        .numpy()
    )
    var_scale = var_scale or {}
    rows = []
    for e, name in enumerate(system.names):
        eq = by_name[name]
        if eq.n_pix <= 0:
            raise ValueError(f"{name}: normal equations without a pixel count")
        yy = float(eq.y_target @ eq.y_target)
        rows.append(
            {
                "name": name,
                "kind": eq.kind,
                "group": eq.group,
                "n_pix": int(eq.n_pix),
                "chi2_model": (float(eq.chi2_free) + float(loss[e])) / eq.n_pix,
                "chi2_null": (float(eq.chi2_free) + yy) / eq.n_pix,
                "dchi2": float(loss[e]) - yy,
                "var_scale": float(var_scale.get(name, 1.0)),
            }
        )

    def med(rs: list[dict[str, Any]], key: str) -> float | None:
        return float(np.median([r[key] for r in rs])) if rs else None

    spx = [r for r in rows if r["kind"] == "spherex_lvf"]
    groups = sorted({r["group"] for r in rows if r["kind"] == "broadband"})
    return {
        "spherex_median_chi2": med(spx, "chi2_model"),
        "spherex_median_null": med(spx, "chi2_null"),
        "spherex_dchi2_raw": float(sum(r["dchi2"] for r in spx)) if spx else None,
        "spherex_dchi2_weighted": (
            float(sum(r["dchi2"] / r["var_scale"] for r in spx)) if spx else None
        ),
        "spherex_n_pix": int(sum(r["n_pix"] for r in spx)),
        "broadband_by_filter": {
            g: {
                "median_chi2": med([r for r in rows if r["group"] == g], "chi2_model"),
                "median_null": med([r for r in rows if r["group"] == g], "chi2_null"),
            }
            for g in groups
        },
        "exposures": rows,
    }
