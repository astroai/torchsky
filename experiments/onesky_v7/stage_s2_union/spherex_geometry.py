"""Is the SPHEREx scene where JWST puts it, with the right PSF width? (One Sky v7 track A, run A2d;
ROADMAP_AND_HANDOFF.md 5.15.)

A2c found SPHEREx fluxes moved between neighbouring SMACS sources (one at 1.6x its JWST flux and too blue,
two undetected) and the free-flux fit of every training exposure at a median reduced chi2 of 1.9. Both fit an
exposure whose WCS or PSF is off by a fraction of its 6.2" pixel. `geometry_check` measures that, exposure by
exposure, from the pixels:

the scene of exposure e is sum_n a_n M_n(p_n + s, C_n + eps I) + c, with a_n the kept atoms' free fluxes and the
faint light (every other atom at its predicted flux, one free amplitude), p_n and C_n the atoms' JWST
positions and shapes on the detector, c the background. Gauss-Newton on (s_x, s_y, eps) about 0, with every
amplitude and the background free at each step: the shift columns are central differences of the whole
scene, the width column a one-sided difference (a broadening; eps < 0 says the PSF model is too broad).
Each exposure gives its shift and width change with their covariance, and the chi2 gained over the
free-flux fit. With a right WCS and PSF the shifts scatter about zero within their errors and the chi2 gained
is chi2 with three degrees of freedom (times the exposure's variance scale).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def _wls(
    X: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Weighted least squares: (coefficients, covariance (pinv), chi2, rank)."""
    sw = np.sqrt(w)
    A = X * sw[:, None]
    coef, *_ = np.linalg.lstsq(A, y * sw, rcond=None)
    F = A.T @ A
    cov = np.linalg.pinv(F)
    r = y - X @ coef
    rank = int(np.linalg.matrix_rank(A))
    return coef, cov, float(np.sum(w * r * r)), rank


def geometry_check(
    atoms: Any,
    bundles: list[Any],
    keep: np.ndarray,
    faint: np.ndarray,
    *,
    scales: dict[str, float] | None = None,
    delta_pix: float = 0.05,
    eps_pix2: float = 0.05,
    steps: int = 10,
    device: str = "cpu",
) -> dict[str, Any]:
    """Per SPHEREx exposure (`bundles`, `faint` (N, E) the predicted fluxes weighting the faint light): the
    shift (dx, dy) [detector pixels] and PSF broadening eps [pixel^2] that best fit its pixels, their sigma,
    and the chi2 gained over the free-flux fit (every kept atom, the faint light and the background free).
    Up to `steps` Gauss-Newton steps on (shift, eps) jointly (eps rendered and kept >= 0; a step halved while
    it does not lower the chi2), then a last linear correction of all three with their covariance. Returns per-exposure
    rows and a summary: variance-weighted mean shift overall and per detector [arcsec], the chi2 of the
    shifts about zero and about their mean, and the summed chi2 gained against its expectation 3 E."""
    from candidate_b_freeform import FreeFormFFTF6
    from stage1_solver import _atoms_to_detector

    scales = scales or {}
    keep = np.asarray(keep)
    N = atoms.n_atoms
    others = np.setdiff1d(np.arange(N), keep)
    rows = []
    for e, b in enumerate(bundles):
        exp = b.exposure
        H, W = exp.y.shape
        op = exp.f6_op or FreeFormFFTF6(exp.basis, H, W, device=device)
        exp.f6_op = op
        dev, dt = op.device, op.dtype
        p_xy, C_det, J, f_fac = _atoms_to_detector(atoms, exp, 0.0)
        valid = np.asarray(exp.mask, bool).ravel() & np.isfinite(
            np.asarray(exp.y).ravel()
        )
        var = np.asarray(exp.var0, np.float64).ravel()
        valid &= np.isfinite(var) & (var > 0)
        w = np.where(valid, 1.0 / np.where(valid, var, 1.0), 0.0)
        y = np.where(valid, np.asarray(exp.y, np.float64).ravel(), 0.0)
        sel = np.nonzero(valid)[0]
        if sel.size < keep.size + 6:
            continue
        pix_arcsec = 1.0 / math.sqrt(float(np.median(np.abs(np.linalg.det(J)))))

        def render(idx, amp, shift=(0.0, 0.0), eps=0.0):
            if len(idx) == 0:
                return np.zeros(H * W)
            pos = torch.as_tensor(
                p_xy[idx] + np.asarray(shift)[None, :], device=dev, dtype=dt
            )
            C = C_det[idx] + eps * np.eye(2)[None]
            S = torch.zeros((len(idx), op.Q1), device=dev, dtype=dt)
            S[:, 0] = torch.as_tensor(
                np.asarray(amp) * f_fac[idx], device=dev, dtype=dt
            )
            with torch.no_grad():
                img = op.forward(pos, torch.as_tensor(C, device=dev, dtype=dt), S)
            return img.reshape(-1).double().cpu().numpy()

        p_o = np.clip(np.asarray(faint[others, e], np.float64), 0.0, None)
        use_faint = bool(others.size and p_o.sum() > 0)
        idx_all = np.concatenate([keep, others]) if use_faint else keep

        def free_fit(sh, ep):
            """Free-flux fit with the scene shifted by `sh` and broadened by `ep`: (design, coefficients,
            chi2, rank, amplitudes)."""
            cols = [render([n], [1.0], sh, ep) for n in keep]
            if use_faint:
                cols.append(render(others, p_o, sh, ep))
            X = np.stack(cols + [np.ones(H * W)], 1)[sel]
            coef, _, chi2, rank = _wls(X, y[sel], w[sel])
            amp = coef[: keep.size]
            if use_faint:
                amp = np.concatenate([amp, coef[keep.size] * p_o])
            return X, coef, chi2, rank, amp

        def derivs(sh, ep, amp):
            d = delta_pix
            return np.stack(
                [
                    (
                        render(idx_all, amp, sh + [d, 0.0], ep)
                        - render(idx_all, amp, sh - [d, 0.0], ep)
                    )
                    / (2 * d),
                    (
                        render(idx_all, amp, sh + [0.0, d], ep)
                        - render(idx_all, amp, sh - [0.0, d], ep)
                    )
                    / (2 * d),
                    (
                        render(idx_all, amp, sh, ep + eps_pix2)
                        - render(idx_all, amp, sh, ep)
                    )
                    / eps_pix2,
                ],
                1,
            )[sel]

        # Gauss-Newton on (shift, broadening) jointly, every amplitude and the background free at each step;
        # the broadening is rendered and kept >= 0 (a PSF model too broad shows as a negative last linear
        # correction); a step that does not lower the chi2 is halved (up to 6 times)
        s, ep = np.zeros(2), 0.0
        X, coef, chi2_s, rank, amp = free_fit(s, ep)
        base = (chi2_s, sel.size - rank)
        n_steps = 0
        for _ in range(max(steps, 1)):
            cg, *_ = _wls(np.concatenate([X, derivs(s, ep, amp)], 1), y[sel], w[sel])
            dv = cg[-3:].copy()
            for _h in range(7):
                ep_t = max(ep + dv[2], 0.0)
                trial = free_fit(s + dv[:2], ep_t)
                if trial[2] <= chi2_s:
                    break
                dv = 0.5 * dv
            else:
                break
            s, ep = s + dv[:2], ep_t
            X, coef, chi2_s, rank, amp = trial
            n_steps += 1
            if np.hypot(*dv[:2]) < 1e-3 and abs(dv[2]) < 1e-3:
                break
        # at the converged point: the last linear correction of (shift, broadening), with its covariance
        cg, covg, chi2_g, _ = _wls(
            np.concatenate([X, derivs(s, ep, amp)], 1), y[sel], w[sel]
        )
        s = s + cg[-3:-1]
        eps_hat = ep + float(cg[-1])
        step = n_steps
        sc = float(scales.get(exp.name, 1.0))
        cov3 = covg[-3:, -3:] * sc
        rows.append(
            {
                "name": exp.name,
                "detector": getattr(b, "detector", ""),
                "n_pix": int(sel.size),
                "dof_free": int(base[1]),
                "chi2_free": base[0],
                "chi2_geom": chi2_g,
                "dchi2_scaled": (base[0] - chi2_g) / sc,
                "scale": sc,
                "pix_arcsec": pix_arcsec,
                "dx_pix": float(s[0]),
                "dy_pix": float(s[1]),
                "sx_pix": float(math.sqrt(max(cov3[0, 0], 0.0))),
                "sy_pix": float(math.sqrt(max(cov3[1, 1], 0.0))),
                "cxy_pix2": float(cov3[0, 1]),
                "eps_pix2": eps_hat,
                "s_eps_pix2": float(math.sqrt(max(cov3[2, 2], 0.0))),
                "steps": step,
            }
        )
    return {"exposures": rows, "summary": summarise_geometry(rows)}


def _random_effects(v: np.ndarray, s: np.ndarray) -> tuple[float, float, float]:
    """DerSimonian-Laird random-effects mean of estimates v with standard errors s: (mean, its sigma, tau^2,
    the between-exposure variance). With tau^2 = 0 it is the inverse-variance mean."""
    ok = np.isfinite(v) & (s > 0)
    v, s = v[ok], s[ok]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    w = 1.0 / s**2
    m = float(np.sum(w * v) / w.sum())
    q = float(np.sum(w * (v - m) ** 2))
    c = float(w.sum() - np.sum(w**2) / w.sum())
    tau2 = max(0.0, (q - (v.size - 1)) / c) if c > 0 else 0.0
    ws = 1.0 / (s**2 + tau2)
    return float(np.sum(ws * v) / ws.sum()), float(1.0 / math.sqrt(ws.sum())), tau2


def _median_and_error(v: np.ndarray) -> tuple[float, float]:
    """Median and its large-sample standard error from the MAD (1.2533 * 1.4826 MAD / sqrt(n))."""
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    med = float(np.median(v))
    return med, float(1.2533 * 1.4826 * np.median(np.abs(v - med)) / math.sqrt(v.size))


def summarise_geometry(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Shift [arcsec, detector frame] and PSF broadening [arcsec^2], overall and per detector: medians with
    MAD errors and DerSimonian-Laird random-effects means (the estimates to quote), the inverse-variance
    means, the chi2 of the shifts about zero and about the mean, and the summed scaled chi2 gained and its
    expectation. A2d quoted the inverse-variance means, which one or two exposures with underestimated
    errors can carry: two D6 exposures held 55 % of the weight and made A2d's +14.6 arcsec^2 broadening,
    where the median of the v20-v25 exposures is -1.5; the D1 offset (+0.8, +1.2)" has median
    (+0.2, +0.2) +- 0.2."""

    def block(rs):
        ok = [
            r
            for r in rs
            if r["sx_pix"] > 0 and r["sy_pix"] > 0 and math.isfinite(r["dx_pix"])
        ]
        if not ok:
            return {"n": 0}
        a = np.array([r["pix_arcsec"] for r in ok])
        s = np.stack([[r["dx_pix"], r["dy_pix"]] for r in ok]) * a[:, None]
        cov = (
            np.stack(
                [
                    [
                        [r["sx_pix"] ** 2, r["cxy_pix2"]],
                        [r["cxy_pix2"], r["sy_pix"] ** 2],
                    ]
                    for r in ok
                ]
            )
            * (a**2)[:, None, None]
        )
        P = np.linalg.pinv(cov)
        Ptot = P.sum(0)
        mean = np.linalg.solve(Ptot, np.einsum("eij,ej->i", P, s))
        mcov = np.linalg.inv(Ptot)
        r0 = np.einsum("ei,eij,ej->", s, P, s)
        d = s - mean[None]
        rm = np.einsum("ei,eij,ej->", d, P, d)
        ea = np.array([r["eps_pix2"] for r in ok]) * a**2
        es = np.array([r["s_eps_pix2"] for r in ok]) * a**2
        we = np.where(es > 0, 1.0 / es**2, 0.0)
        sd = np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1))
        med = [_median_and_error(s[:, i]) for i in range(2)]
        re_s = [_random_effects(s[:, i], sd[:, i]) for i in range(2)]
        med_e = _median_and_error(ea)
        re_e = _random_effects(ea, es)
        return {
            "median_shift_arcsec": [m[0] for m in med],
            "median_shift_err_arcsec": [m[1] for m in med],
            "re_shift_arcsec": [r[0] for r in re_s],
            "re_shift_sigma_arcsec": [r[1] for r in re_s],
            "re_shift_tau_arcsec": [
                math.sqrt(r[2]) if math.isfinite(r[2]) else None for r in re_s
            ],
            "median_eps_arcsec2": med_e[0],
            "median_eps_err_arcsec2": med_e[1],
            "re_eps_arcsec2": re_e[0],
            "re_eps_sigma_arcsec2": re_e[1],
            "re_eps_tau2": re_e[2],
            "n": len(ok),
            "mean_shift_arcsec": mean.tolist(),
            "mean_shift_sigma_arcsec": np.sqrt(np.diag(mcov)).tolist(),
            "chi2_shift_zero": float(r0),
            "chi2_shift_mean": float(rm),
            "dof_shift": 2 * len(ok),
            "median_abs_shift_arcsec": float(np.median(np.hypot(s[:, 0], s[:, 1]))),
            "mean_eps_arcsec2": float(np.sum(we * ea) / np.sum(we))
            if we.sum() > 0
            else None,
            "mean_eps_sigma_arcsec2": float(1.0 / math.sqrt(we.sum()))
            if we.sum() > 0
            else None,
            "dchi2_scaled_sum": float(sum(r["dchi2_scaled"] for r in ok)),
            "dchi2_expected": 3.0 * len(ok),
        }

    out = {"all": block(rows)}
    for det in sorted({r["detector"] for r in rows}):
        out[det] = block([r for r in rows if r["detector"] == det])
    return out
