"""Measurement of Record (F12)-(F14) and Test 6 weak-signal harness (onesky.md §2.17, §11.1).

Implements the linear, threshold-free, catalogue-free measurement of record across arbitrary
instruments (optical/IR imaging, radio interferometers, X-ray photon counting):
- Additive unmarginalized normal equations (g, I) over exposures, tiles, and instruments
  (eliminating strictly private per-exposure nuisances locally while keeping shared nuisances
  until global Schur elimination, with §2.10 gauge constraints projected cleanly).
- Unit-free rank test & kept share (F14) via diagonal equilibration by diag(I_ss)^{1/2} and
  whitening of range(C_ss): eigenvalues lie strictly in [0, 1] and are invariant to channel units.
- Range-verified linear estimates and variances (F13), independent of the choice of g-inverse
  whenever R^T a lies in range(I_marg), and explicitly declared undetermined otherwise.
- Exact marginalized fine-to-coarse windows: w_a = a^T R I_marg^- (I_sf - I_sn I_nn^+ I_nf).
- Hierarchical quadtree spatial probes + default 3 zero-mean Haar sub-cell differences per parent.
- Three-fold (C / A / B) cross-product estimator and below-threshold weak-signal injection test.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
for _p in (str(_T1_DIR), str(_T2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage1_solver import (  # noqa: E402
    ExposureSpec,
    SkyAtoms,
    Stage1Config,
    _bind_shared_ops,
    _render_exposure,
    model_variance,
)


def _normal_pdf(t: float) -> float:
    return math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)


def _normal_cdf(t: float) -> float:
    return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))


@dataclass
class NormalEquationRecord:
    """Additive unmarginalized normal equations (g, I) for one spatial order (onesky.md §2.17).

    Strictly private per-exposure nuisances are eliminated before summing into this record;
    shared nuisances remain in (g_n, I_sn, I_nn, I_nf) so records add exactly across exposures,
    tiles, and instruments before global Schur elimination (F12).
    """

    n_sky: int
    g_s: np.ndarray  # (n_sky,) private-nuisance-eliminated sky score
    I_ss: np.ndarray  # (n_sky, n_sky) sky Fisher with ALL nuisances held (for F14)
    I_ss_priv: (
        np.ndarray
    )  # (n_sky, n_sky) sky Fisher after private elimination (for F12)
    q_s_hat: (
        np.ndarray
    )  # (n_sky,) Fold-C fit baseline (0 for probes, w_hat for Fold-C atoms)
    shared_names: list[str] = field(default_factory=list)
    g_n: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    I_sn: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    I_nn: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    I_sf: np.ndarray | None = None  # (n_sky, n_fine)
    I_nf: np.ndarray | None = None  # (n_shared, n_fine)
    n_exposures: int = 0
    n_data_used: int = 0
    n_rare_cut: int = 0

    def __post_init__(self) -> None:
        if self.I_sn.shape == (0, 0) and self.n_sky > 0 and len(self.shared_names) == 0:
            self.I_sn = np.zeros((self.n_sky, 0), dtype=np.float64)

    @classmethod
    def empty(
        cls,
        n_sky: int,
        q_s_hat: np.ndarray | None = None,
        n_fine: int | None = None,
    ) -> NormalEquationRecord:
        q0 = (
            np.zeros(n_sky, dtype=np.float64)
            if q_s_hat is None
            else np.asarray(q_s_hat, dtype=np.float64).copy()
        )
        return cls(
            n_sky=n_sky,
            g_s=np.zeros(n_sky, dtype=np.float64),
            I_ss=np.zeros((n_sky, n_sky), dtype=np.float64),
            I_ss_priv=np.zeros((n_sky, n_sky), dtype=np.float64),
            q_s_hat=q0,
            shared_names=[],
            g_n=np.zeros(0, dtype=np.float64),
            I_sn=np.zeros((n_sky, 0), dtype=np.float64),
            I_nn=np.zeros((0, 0), dtype=np.float64),
            I_sf=np.zeros((n_sky, n_fine), dtype=np.float64) if n_fine else None,
            I_nf=np.zeros((0, n_fine), dtype=np.float64) if n_fine else None,
        )

    def _align_shared(
        self, union_names: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        m = len(union_names)
        idx_map = {name: i for i, name in enumerate(union_names)}
        gn = np.zeros(m, dtype=np.float64)
        isn = np.zeros((self.n_sky, m), dtype=np.float64)
        inn = np.zeros((m, m), dtype=np.float64)
        inf = (
            np.zeros((m, self.I_nf.shape[1]), dtype=np.float64)
            if self.I_nf is not None
            else None
        )
        if self.shared_names:
            pos = np.array([idx_map[n] for n in self.shared_names], dtype=int)
            gn[pos] = self.g_n
            isn[:, pos] = self.I_sn
            inn[np.ix_(pos, pos)] = self.I_nn
            if inf is not None and self.I_nf is not None:
                inf[pos, :] = self.I_nf
        return gn, isn, inn, inf

    def __add__(self, other: NormalEquationRecord) -> NormalEquationRecord:
        if self.n_sky != other.n_sky:
            raise ValueError(f"Sky dimension mismatch: {self.n_sky} vs {other.n_sky}")
        union = list(self.shared_names)
        seen = set(union)
        for name in other.shared_names:
            if name not in seen:
                union.append(name)
                seen.add(name)
        gn1, isn1, inn1, inf1 = self._align_shared(union)
        gn2, isn2, inn2, inf2 = other._align_shared(union)
        I_sf = None
        I_nf = None
        if self.I_sf is not None and other.I_sf is not None:
            I_sf = self.I_sf + other.I_sf
            assert inf1 is not None and inf2 is not None
            I_nf = inf1 + inf2
        return NormalEquationRecord(
            n_sky=self.n_sky,
            g_s=self.g_s + other.g_s,
            I_ss=self.I_ss + other.I_ss,
            I_ss_priv=self.I_ss_priv + other.I_ss_priv,
            q_s_hat=self.q_s_hat.copy(),
            shared_names=union,
            g_n=gn1 + gn2,
            I_sn=isn1 + isn2,
            I_nn=inn1 + inn2,
            I_sf=I_sf,
            I_nf=I_nf,
            n_exposures=self.n_exposures + other.n_exposures,
            n_data_used=self.n_data_used + other.n_data_used,
            n_rare_cut=self.n_rare_cut + other.n_rare_cut,
        )


def accumulate_linear_datum(
    record: NormalEquationRecord,
    *,
    M_s: np.ndarray,
    score_vec: np.ndarray,
    W_diag: np.ndarray | None = None,
    W_blocks_2x2: np.ndarray | None = None,
    W_apply: Any | None = None,
    M_private: np.ndarray | None = None,
    M_shared: np.ndarray | None = None,
    shared_names: list[str] | None = None,
    M_fine: np.ndarray | None = None,
    n_rare_cut: int = 0,
    pinv_rcond: float = 1e-12,
) -> NormalEquationRecord:
    """Accumulate one exposure/track into an additive NormalEquationRecord (works for ALL data kinds).

    Supports:
    - Diagonal expected curvature `W_diag` (length N_d: Gaussian images, Poisson counts, circular vis).
    - Full 2x2 block expected curvature `W_blocks_2x2` (shape (N_vis, 2, 2): non-circular radio vis,
      with rows of M_s / score_vec interleaved as (2*N_vis,) real/imag pairs!).
    - General coupled expected curvature operator `W_apply(A) -> N_e^{-1} A` (correlated pixels,
      infrared ramp reads, bolometer time streams; onesky.md §2.3).
    Eliminates strictly private nuisances `M_private` locally via exact Schur complement before
    adding into the shared-nuisance record.
    """
    Ms = np.asarray(M_s, dtype=np.float64)
    sc = np.asarray(score_vec, dtype=np.float64)
    n_d, n_s = Ms.shape
    if n_s != record.n_sky:
        raise ValueError(f"M_s has {n_s} cols, expected {record.n_sky}")

    def _apply_W(A: np.ndarray) -> np.ndarray:
        if W_apply is not None:
            return np.asarray(W_apply(A), dtype=np.float64)
        if W_blocks_2x2 is not None:
            # A has shape (2*M, K); W_blocks_2x2 has shape (M, 2, 2)
            m_vis = W_blocks_2x2.shape[0]
            A2 = A.reshape(m_vis, 2, -1)
            out = np.einsum("mij,mjk->mik", W_blocks_2x2, A2)
            return out.reshape(2 * m_vis, -1)
        assert W_diag is not None
        return W_diag[:, None] * A

    # Stack u = [sky, shared_nuisance]
    s_names = list(shared_names) if shared_names else []
    if M_shared is not None and M_shared.shape[1] > 0:
        Mn = np.asarray(M_shared, dtype=np.float64)
        n_sh = Mn.shape[1]
        if len(s_names) != n_sh:
            raise ValueError("shared_names length must match M_shared columns")
        Mu = np.hstack([Ms, Mn])
    else:
        n_sh = 0
        Mu = Ms

    W_Mu = _apply_W(Mu)
    g_u = Mu.T @ sc
    I_uu = Mu.T @ W_Mu
    I_ss_held = 0.5 * (I_uu[:n_s, :n_s] + I_uu[:n_s, :n_s].T)
    I_uf = (Mu.T @ _apply_W(M_fine)) if M_fine is not None else None

    # Locally eliminate strictly private nuisances M_private (e.g. per-exposure free level b_e)
    if M_private is not None and M_private.shape[1] > 0:
        Mp = np.asarray(M_private, dtype=np.float64)
        W_Mp = _apply_W(Mp)
        I_pp = Mp.T @ W_Mp
        I_pp = 0.5 * (I_pp + I_pp.T)
        I_pp_pinv = np.linalg.pinv(I_pp, rcond=pinv_rcond)
        I_up = Mu.T @ W_Mp
        g_p = Mp.T @ sc
        g_u = g_u - I_up @ (I_pp_pinv @ g_p)
        I_uu = I_uu - I_up @ (I_pp_pinv @ I_up.T)
        if I_uf is not None and M_fine is not None:
            I_pf = Mp.T @ _apply_W(M_fine)
            I_uf = I_uf - I_up @ (I_pp_pinv @ I_pf)

    I_uu = 0.5 * (I_uu + I_uu.T)
    exp_rec = NormalEquationRecord(
        n_sky=n_s,
        g_s=g_u[:n_s],
        I_ss=I_ss_held,
        I_ss_priv=I_uu[:n_s, :n_s],
        q_s_hat=record.q_s_hat.copy(),
        shared_names=s_names,
        g_n=g_u[n_s:] if n_sh > 0 else np.zeros(0, dtype=np.float64),
        I_sn=I_uu[:n_s, n_s:] if n_sh > 0 else np.zeros((n_s, 0), dtype=np.float64),
        I_nn=I_uu[n_s:, n_s:] if n_sh > 0 else np.zeros((0, 0), dtype=np.float64),
        I_sf=I_uf[:n_s, :] if I_uf is not None else None,
        I_nf=(
            I_uf[n_s:, :]
            if (I_uf is not None and n_sh > 0)
            else (
                np.zeros((0, M_fine.shape[1]), dtype=np.float64)
                if M_fine is not None
                else None
            )
        ),
        n_exposures=1,
        n_data_used=n_d,
        n_rare_cut=n_rare_cut,
    )
    return record + exp_rec


@dataclass
class ContrastEstimate:
    """Linear estimate (F13), kept share (F14), and marginalized window for one combination a."""

    name: str
    determined: bool
    in_range_Iss: bool
    estimate: float | None
    variance: float
    std_err: float
    kept_share: float | None
    window: np.ndarray | None = None
    range_residual: float = 0.0


class MarginalizedMeasurement:
    """Global Schur-eliminated measurement (F12)-(F14) with unit-free rank test & exact windows."""

    def __init__(
        self,
        record: NormalEquationRecord,
        *,
        nuisance_constraints: np.ndarray | None = None,
        tau_rank: float = 1e-10,
        tau_kept: float = 1e-7,
        tau_range: float = 1e-12,
    ) -> None:
        self.record = record
        self.n_sky = record.n_sky
        self.q_s_hat = record.q_s_hat.copy()
        self.tau_rank = tau_rank
        self.tau_kept = tau_kept
        self.tau_range = tau_range

        I_ss = 0.5 * (record.I_ss + record.I_ss.T)
        I_ss_priv = 0.5 * (record.I_ss_priv + record.I_ss_priv.T)
        g_s = record.g_s.copy()
        I_sf = record.I_sf.copy() if record.I_sf is not None else None

        # Impose §2.10 linear gauge constraints C_con q_n = 0 by projecting onto null(C_con)
        n_sh = len(record.shared_names)
        if n_sh > 0:
            I_nn = 0.5 * (record.I_nn + record.I_nn.T)
            I_sn = record.I_sn
            g_n = record.g_n
            I_nf = record.I_nf
            if nuisance_constraints is not None and nuisance_constraints.size > 0:
                C = np.atleast_2d(np.asarray(nuisance_constraints, dtype=np.float64))
                _, s_c, vt_c = np.linalg.svd(C, full_matrices=True)
                r_c = int(
                    np.sum(s_c > 1e-12 * max(float(s_c[0]) if s_c.size else 1.0, 1.0))
                )
                Z = vt_c[r_c:].T  # (n_sh, n_free)
                I_nn_eff = Z.T @ I_nn @ Z
                I_sn_eff = I_sn @ Z
                g_n_eff = Z.T @ g_n
                I_nf_eff = (Z.T @ I_nf) if I_nf is not None else None
            else:
                I_nn_eff, I_sn_eff, g_n_eff, I_nf_eff = I_nn, I_sn, g_n, I_nf

            if I_nn_eff.shape[0] > 0:
                I_nn_eff = 0.5 * (I_nn_eff + I_nn_eff.T)
                # Scale-invariant pinv on I_nn_eff via diagonal equilibration
                dn = np.sqrt(np.maximum(np.diag(I_nn_eff), 0.0))
                act_n = dn > 0.0
                if np.any(act_n):
                    inv_dn = np.zeros_like(dn)
                    inv_dn[act_n] = 1.0 / dn[act_n]
                    C_nn = (inv_dn[:, None] * I_nn_eff) * inv_dn[None, :]
                    C_nn = 0.5 * (C_nn + C_nn.T)
                    C_nn_pinv = np.linalg.pinv(C_nn, rcond=tau_rank)
                    I_nn_pinv = (inv_dn[:, None] * C_nn_pinv) * inv_dn[None, :]
                else:
                    I_nn_pinv = np.zeros_like(I_nn_eff)
                I_marg = I_ss_priv - I_sn_eff @ I_nn_pinv @ I_sn_eff.T
                g_marg = g_s - I_sn_eff @ (I_nn_pinv @ g_n_eff)
                I_marg_sf = (
                    (I_sf - I_sn_eff @ I_nn_pinv @ I_nf_eff)
                    if (I_sf is not None and I_nf_eff is not None)
                    else None
                )
            else:
                I_marg, g_marg, I_marg_sf = I_ss_priv.copy(), g_s.copy(), I_sf
        else:
            I_marg, g_marg, I_marg_sf = I_ss_priv.copy(), g_s.copy(), I_sf

        self.I_ss = I_ss
        self.I_marg = 0.5 * (I_marg + I_marg.T)
        self.g_marg = g_marg
        self.I_marg_sf = I_marg_sf

        # Unit-free diagonal equilibration by D = diag(I_ss)^{1/2} (onesky.md §2.17)
        diag_ss = np.diag(self.I_ss)
        self.active = diag_ss > 0.0
        self.d_scale = np.sqrt(np.maximum(diag_ss, 0.0))
        self.inv_d = np.where(
            self.active, 1.0 / np.where(self.active, self.d_scale, 1.0), 0.0
        )

        idx_a = np.nonzero(self.active)[0]
        if idx_a.size == 0:
            self.kept_eigenvalues = np.zeros(0, dtype=np.float64)
            self.C_ss_pinv = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
            self.C_marg_pinv = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
            self.P_ss = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
            self.P_marg = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
            self.I_ss_pinv = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
            self.I_marg_pinv = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
            return

        # Dimensionless C_ss and C_marg on active channels
        C_ss_a = (
            self.inv_d[idx_a, None] * self.I_ss[np.ix_(idx_a, idx_a)]
        ) * self.inv_d[None, idx_a]
        C_ss_a = 0.5 * (C_ss_a + C_ss_a.T)
        C_m_a = (
            self.inv_d[idx_a, None] * self.I_marg[np.ix_(idx_a, idx_a)]
        ) * self.inv_d[None, idx_a]
        C_m_a = 0.5 * (C_m_a + C_m_a.T)

        # 1. Whiten range(C_ss)
        eval_s, evec_s = np.linalg.eigh(C_ss_a)
        keep_s = eval_s > tau_rank
        U_s = evec_s[:, keep_s]
        lam_s = eval_s[keep_s]
        W_s = U_s * (1.0 / np.sqrt(lam_s))[None, :]  # W_s^T C_ss W_s = I

        # 2. Eigenvalues of W_s^T C_marg W_s are exact unit-free kept shares in [0, 1]!
        B = W_s.T @ C_m_a @ W_s
        B = 0.5 * (B + B.T)
        gamma, V_b = np.linalg.eigh(B)
        # Clamp tiny floating-point overshoot at [-1e-12, 1+1e-12]
        gamma_clamped = np.clip(gamma, 0.0, 1.0)
        self.kept_eigenvalues = gamma_clamped

        # Build dimensionless projectors & generalized inverses
        # C_ss^+ = U_s diag(1/lam_s) U_s^T; P_ss = U_s U_s^T
        C_ss_pinv_a = (U_s * (1.0 / lam_s)[None, :]) @ U_s.T
        P_ss_a = U_s @ U_s.T

        # Kept subspace of C_marg in dimensionless coordinates:
        # C_marg = C_ss^{1/2} (V_b diag(gamma) V_b^T) C_ss^{1/2} on range(C_ss).
        # Let H = W_s V_{b,+} (satisfies H^T C_marg H = diag(gamma_+)).
        # Actually for exact orthogonal range projector P_marg in dimensionless coords,
        # range(C_marg) = span(C_ss^{1/2} V_{b,+})!
        keep_m = gamma > tau_kept
        if np.any(keep_m):
            gam_k = gamma[keep_m]
            V_k = V_b[:, keep_m]
            H_k = W_s @ V_k  # (n_a, r_m), satisfies H_k^T C_m_a H_k = diag(gam_k)
            # Generalized inverse in C-coordinates: C_m^- = H_k diag(1/gam_k) H_k^T
            # Verify: for any c in range(C_m_a) = span(C_ss^{1/2} V_k), c = U_s diag(sqrt(lam_s)) V_k alpha,
            # then C_m_a H_k diag(1/gam_k) H_k^T c = C_m_a W_s V_k diag(1/gam_k) V_k^T W_s^T U_s diag(sqrt(lam_s)) V_k alpha
            # = (U_s diag(sqrt(lam_s)) B V_k) diag(1/gam_k) alpha = U_s diag(sqrt(lam_s)) V_k alpha = c! EXACT!
            C_m_pinv_a = (H_k * (1.0 / gam_k)[None, :]) @ H_k.T
            # Orthonormal basis for range(C_m_a) in dimensionless coordinates:
            span_m = (U_s * np.sqrt(lam_s)[None, :]) @ V_k
            Q_m, _ = np.linalg.qr(span_m)
            P_m_a = Q_m @ Q_m.T
        else:
            C_m_pinv_a = np.zeros_like(C_ss_a)
            P_m_a = np.zeros_like(C_ss_a)

        # Embed back to full (n_sky, n_sky)
        self.C_ss_pinv = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
        self.C_marg_pinv = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
        self.P_ss = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
        self.P_marg = np.zeros((self.n_sky, self.n_sky), dtype=np.float64)
        self.C_ss_pinv[np.ix_(idx_a, idx_a)] = C_ss_pinv_a
        self.C_marg_pinv[np.ix_(idx_a, idx_a)] = C_m_pinv_a
        self.P_ss[np.ix_(idx_a, idx_a)] = P_ss_a
        self.P_marg[np.ix_(idx_a, idx_a)] = P_m_a

        # Map back to original sky units: I^- = D^{-1} C^- D^{-1}
        self.I_ss_pinv = (self.inv_d[:, None] * self.C_ss_pinv) * self.inv_d[None, :]
        self.I_marg_pinv = (self.inv_d[:, None] * self.C_marg_pinv) * self.inv_d[
            None, :
        ]

    def estimate_contrast(
        self,
        c_vec: np.ndarray,
        *,
        name: str = "contrast",
        R_map: np.ndarray | None = None,
    ) -> ContrastEstimate:
        """Evaluate (F13), (F14), and marginalized window for linear combination `a` (or `c = R^T a`)."""
        c = (
            np.asarray(R_map, dtype=np.float64).T @ np.asarray(c_vec, dtype=np.float64)
            if R_map is not None
            else np.asarray(c_vec, dtype=np.float64)
        )
        # Any weight on an unseen (inactive) sky channel automatically fails range(I_ss)!
        if np.any((~self.active) & (np.abs(c) > 0.0)):
            return ContrastEstimate(
                name=name,
                determined=False,
                in_range_Iss=False,
                estimate=None,
                variance=float("inf"),
                std_err=float("inf"),
                kept_share=None,
                window=None,
                range_residual=1.0,
            )

        # Equilibrated vector c_tilde = D^{-1} c (strictly unit-invariant!)
        c_tilde = self.inv_d * c
        norm2 = float(np.dot(c_tilde, c_tilde))
        if norm2 <= 1e-30:
            return ContrastEstimate(
                name=name,
                determined=True,
                in_range_Iss=True,
                estimate=0.0,
                variance=0.0,
                std_err=0.0,
                kept_share=1.0,
                window=np.zeros(self.I_marg_sf.shape[1])
                if self.I_marg_sf is not None
                else None,
                range_residual=0.0,
            )

        res_ss = c_tilde - self.P_ss @ c_tilde
        in_ss = float(np.dot(res_ss, res_ss)) <= self.tau_range * norm2
        if not in_ss:
            return ContrastEstimate(
                name=name,
                determined=False,
                in_range_Iss=False,
                estimate=None,
                variance=float("inf"),
                std_err=float("inf"),
                kept_share=None,
                window=None,
                range_residual=math.sqrt(float(np.dot(res_ss, res_ss)) / norm2),
            )

        res_m = c_tilde - self.P_marg @ c_tilde
        rel_res_m = math.sqrt(max(float(np.dot(res_m, res_m)), 0.0) / norm2)
        in_marg = float(np.dot(res_m, res_m)) <= self.tau_range * norm2
        if not in_marg:
            return ContrastEstimate(
                name=name,
                determined=False,
                in_range_Iss=True,
                estimate=None,
                variance=float("inf"),
                std_err=float("inf"),
                kept_share=0.0,
                window=None,
                range_residual=rel_res_m,
            )

        # Determined! Compute (F13), (F14), and marginalized fine-to-coarse window
        w_sol = self.I_marg_pinv @ c
        est = float(np.dot(c, self.q_s_hat) + np.dot(w_sol, self.g_marg))
        var_m = max(float(np.dot(c, w_sol)), 0.0)
        var_ss = max(float(np.dot(c, self.I_ss_pinv @ c)), 0.0)
        kept = float(np.clip(var_ss / max(var_m, 1e-30), 0.0, 1.0))
        window = (w_sol @ self.I_marg_sf) if self.I_marg_sf is not None else None
        return ContrastEstimate(
            name=name,
            determined=True,
            in_range_Iss=True,
            estimate=est,
            variance=var_m,
            std_err=math.sqrt(var_m),
            kept_share=kept,
            window=window,
            range_residual=rel_res_m,
        )


def haar_detail_contrasts(n_side: int) -> list[tuple[str, np.ndarray]]:
    """Build the default §2.17 report for an order with (n_side x n_side) cells (n_side even).

    For each parent cell (n_side/2 x n_side/2), returns the 3 zero-mean orthogonal Haar
    differences among its 4 sub-cells: horizontal (dx), vertical (dy), and diagonal (dxy).
    """
    if n_side < 2 or (n_side % 2) != 0:
        raise ValueError(f"n_side must be an even integer >= 2, got {n_side}")
    n_cells = n_side * n_side
    contrasts: list[tuple[str, np.ndarray]] = []
    for py in range(0, n_side, 2):
        for px in range(0, n_side, 2):
            i00 = py * n_side + px
            i01 = py * n_side + (px + 1)
            i10 = (py + 1) * n_side + px
            i11 = (py + 1) * n_side + (px + 1)
            for tag, signs in (
                ("hx", (-0.5, 0.5, -0.5, 0.5)),
                ("hy", (-0.5, -0.5, 0.5, 0.5)),
                ("hxy", (0.5, -0.5, -0.5, 0.5)),
            ):
                a = np.zeros(n_cells, dtype=np.float64)
                a[i00], a[i01], a[i10], a[i11] = signs
                contrasts.append((f"p{py // 2}_{px // 2}_{tag}", a))
    return contrasts


def build_quadtree_probe_matrix(
    exp: ExposureSpec,
    bounds_sky: tuple[float, float, float, float],
    n_side: int,
    cfg: Stage1Config,
) -> np.ndarray:
    """Build exact PSF-convolved probe columns M_probes (N_valid, n_side^2) for exposure `exp`.

    Each probe is a unit of arriving light spread uniformly over cell c of the (n_side x n_side)
    grid in `bounds_sky = (xmin, xmax, ymin, ymax)` [arcsec], convolved with `exp.f6_op`'s PSF!
    Uses FFT convolution of each cell's projected pixel footprint with the exposure's native
    point kernel k0 so flat cell probes are exact across arbitrary WCS rotations, dithers,
    pixel scales, and surface-brightness Jacobians.
    """
    if exp.f6_op is None:
        _bind_shared_ops([exp], cfg)
    assert exp.f6_op is not None
    op = exp.f6_op
    H, W = exp.y.shape
    xmin, xmax, ymin, ymax = bounds_sky
    dx_cell = (xmax - xmin) / n_side
    dy_cell = (ymax - ymin) / n_side
    cell_area_arcsec2 = dx_cell * dy_cell

    # Map padded pixel grid [-pad, H+pad) x [-pad, W+pad) to sky so a uniform sky over all
    # cells convolves to an EXACT constant across the entire detector (no edge flux loss!).
    pad = min(max(H // 2, 16), 32)
    Hp_grid = H + 2 * pad
    Wp_grid = W + 2 * pad
    yy, xx = np.mgrid[-pad : H + pad, -pad : W + pad]
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float64)
    sky = exp.wcs.pixel_to_sky(pts)
    ix = (
        np.floor((sky[:, 0] - xmin) / dx_cell)
        .astype(np.int32)
        .reshape(Hp_grid, Wp_grid)
    )
    iy = (
        np.floor((sky[:, 1] - ymin) / dy_cell)
        .astype(np.int32)
        .reshape(Hp_grid, Wp_grid)
    )

    # Exact native point-source PSF kernel (centered at (0, 0) in FFT wrap convention)
    cy, cx = H // 2, W // 2
    p0 = torch.tensor([[float(cx), float(cy)]], device=op.device, dtype=op.dtype)
    c0 = torch.zeros((1, 2, 2), device=op.device, dtype=op.dtype)
    s0 = torch.zeros((1, op.Q1), device=op.device, dtype=op.dtype)
    s0[0, 0] = 1.0
    k_nat = torch.roll(op.forward(p0, c0, s0), shifts=(-cy, -cx), dims=(0, 1))
    Hp = Hp_grid + 2 * pad
    Wp = Wp_grid + 2 * pad
    k_pad = torch.zeros((Hp, Wp), device=op.device, dtype=op.dtype)
    hy_p, hy_n = min((H + 1) // 2, Hp // 2), min(H // 2, Hp // 2 - 1)
    hx_p, hx_n = min((W + 1) // 2, Wp // 2), min(W // 2, Wp // 2 - 1)
    k_pad[:hy_p, :hx_p] = k_nat[:hy_p, :hx_p]
    if hx_n > 0:
        k_pad[:hy_p, -hx_n:] = k_nat[:hy_p, -hx_n:]
    if hy_n > 0:
        k_pad[-hy_n:, :hx_p] = k_nat[-hy_n:, :hx_p]
    if hy_n > 0 and hx_n > 0:
        k_pad[-hy_n:, -hx_n:] = k_nat[-hy_n:, -hx_n:]
    F_k = torch.fft.rfft2(k_pad)

    # Unit of arriving light spread uniformly over cell c:
    # - surface_brightness=True (MJy/sr): uniform SB inside cell = 1 / cell_area_arcsec2 [MJy/sr]!
    # - surface_brightness=False (flux/pix): pixel flux = pix_area / cell_area_arcsec2!
    pix_scale = float(getattr(exp.wcs, "pix_scale_arcsec", 1.0))
    amp_per_pix = (
        (1.0 / cell_area_arcsec2)
        if exp.surface_brightness
        else ((pix_scale * pix_scale) / cell_area_arcsec2)
    )

    n_cells = n_side * n_side
    valid_flat = exp.mask.ravel()
    n_valid = int(np.sum(valid_flat))
    M_out = np.zeros((n_valid, n_cells), dtype=np.float64)
    for cy_i in range(n_side):
        for cx_i in range(n_side):
            c_idx = cy_i * n_side + cx_i
            in_cell = (iy == cy_i) & (ix == cx_i)
            if not np.any(in_cell):
                continue
            buf = torch.zeros((Hp, Wp), device=op.device, dtype=op.dtype)
            buf[:Hp_grid, :Wp_grid] = torch.as_tensor(
                in_cell.astype(np.float64) * amp_per_pix,
                device=op.device,
                dtype=op.dtype,
            )
            conv = torch.fft.irfft2(torch.fft.rfft2(buf) * F_k, s=(Hp, Wp))[
                pad : pad + H, pad : pad + W
            ]
            M_out[:, c_idx] = conv.cpu().numpy().astype(np.float64).ravel()[valid_flat]
    return M_out


def accumulate_imaging_fold(
    exposures: list[ExposureSpec],
    atoms_fold_c: SkyAtoms,
    bg_fold_c: np.ndarray,
    bounds_sky: tuple[float, float, float, float],
    n_side_report: int,
    cfg: Stage1Config,
    *,
    n_side_fine: int | None = None,
    include_atoms: bool = False,
    t_rare: float = 5.0,
    shared_gain_group: bool = False,
    t0_yr: float = 0.0,
) -> NormalEquationRecord:
    """Build the additive §2.17 measurement record on one fold (A or B) holding Fold-C nonlinear fit fixed.

    - Strictly uses expected Fisher curvature W_e = 1 / V(mu_C) evaluated at Fold-C model `mu_C`.
    - Applies the upper-tail rare-event cut (`>= t_rare` sigma) ONLY on exposures with
      `exp.rare_event_tail=True`, adding back the exact truncated-normal shift + curvature factor.
    - Eliminates per-exposure free background `b_e` locally when `exp.bg_free=True`.
    - Optionally includes a shared multiplicative flux-scale nuisance per `kernel_group`
      (testing §2.10 zero-mean gain constraints) and exact fine-grid cross-info `I_sf, I_nf`.
    """
    _bind_shared_ops(exposures, cfg)
    n_probes = n_side_report * n_side_report
    n_atoms = atoms_fold_c.n_atoms if include_atoms else 0
    n_sky = n_probes + n_atoms
    q_s_hat = np.zeros(n_sky, dtype=np.float64)
    if include_atoms and n_atoms > 0:
        q_s_hat[n_probes:] = atoms_fold_c.weights[:, 0]

    n_fine = (n_side_fine * n_side_fine) if n_side_fine is not None else None
    rec = NormalEquationRecord.empty(n_sky=n_sky, q_s_hat=q_s_hat, n_fine=n_fine)

    # Exact truncated-normal mean shift and variance factor for one-sided cut Z < t_rare
    phi_t = _normal_pdf(t_rare)
    Phi_t = _normal_cdf(t_rare)
    trunc_shift = phi_t / max(
        Phi_t, 1e-30
    )  # E[Z | Z < t] = -trunc_shift -> add +trunc_shift
    trunc_var_fac = max(1.0 - t_rare * trunc_shift - trunc_shift * trunc_shift, 1e-6)

    for e_idx, exp in enumerate(exposures):
        # 1. Evaluate Fold-C prediction mu_C (with this exposure's private bg_e refitted on Fold-C sky)
        sky_c = _render_exposure(atoms_fold_c, exp, 0.0, cfg, t0_yr=t0_yr)
        if exp.bg_free:
            ok0 = exp.mask
            bg_e = (
                float(np.median(exp.y[ok0] - sky_c[ok0]))
                if np.any(ok0)
                else float(bg_fold_c[e_idx])
            )
        else:
            bg_e = float(bg_fold_c[e_idx])
        mu_c = sky_c + bg_e
        V_c = np.maximum(model_variance(exp, mu_c), 1e-30)
        sig_c = np.sqrt(V_c)

        # 2. Rare-event upper-tail cut ONLY if exp.rare_event_tail (never on Poisson/clean exposures)
        valid_e = exp.mask.copy()
        n_cut = 0
        if exp.rare_event_tail:
            z_c = (exp.y - mu_c) / sig_c
            cut = valid_e & (z_c >= t_rare)
            n_cut = int(np.sum(cut))
            valid_e = valid_e & (~cut)

        # Build probes M_s on exp.mask, then slice to kept pixels valid_e
        M_probes_mask = build_quadtree_probe_matrix(exp, bounds_sky, n_side_report, cfg)
        keep_in_mask = valid_e[exp.mask]
        M_probes = M_probes_mask[keep_in_mask]

        if include_atoms and n_atoms > 0:
            # Render each Fold-C atom's column (only used for small/medium atom counts or local blocks)
            assert exp.f6_op is not None
            op = exp.f6_op
            from stage1_solver import _atoms_to_detector

            p_xy, C_det, _, f_fac = _atoms_to_detector(atoms_fold_c, exp, t0_yr)
            M_atoms = np.zeros((int(np.sum(valid_e)), n_atoms), dtype=np.float64)
            S1 = torch.zeros((1, op.Q1), device=op.device, dtype=op.dtype)
            S1[0, 0] = 1.0
            for ai in range(n_atoms):
                col = op.forward(
                    torch.as_tensor(
                        p_xy[ai : ai + 1], device=op.device, dtype=op.dtype
                    ),
                    torch.as_tensor(
                        C_det[ai : ai + 1], device=op.device, dtype=op.dtype
                    ),
                    S1,
                ).cpu().numpy().astype(np.float64) * float(f_fac[ai])
                M_atoms[:, ai] = col[valid_e]
            M_s = np.hstack([M_probes, M_atoms])
        else:
            M_s = M_probes

        M_fine = None
        if n_side_fine is not None:
            M_fine_mask = build_quadtree_probe_matrix(exp, bounds_sky, n_side_fine, cfg)
            M_fine = M_fine_mask[keep_in_mask]

        resid = exp.y[valid_e] - mu_c[valid_e]
        V_v = V_c[valid_e]
        if exp.rare_event_tail:
            # Exact truncated-normal bias shift + expected curvature adjustment
            resid = resid + trunc_shift * np.sqrt(V_v)
            W_diag = trunc_var_fac / V_v
            score = resid / V_v
        else:
            W_diag = 1.0 / V_v
            score = resid / V_v

        M_priv = (
            np.ones((int(np.sum(valid_e)), 1), dtype=np.float64)
            if exp.bg_free
            else None
        )
        M_sh = None
        sh_names: list[str] | None = None
        if shared_gain_group:
            # Shared multiplicative gain nuisance d(mu)/d(ln g) = sky_c per kernel_group
            M_sh = sky_c[valid_e][:, None]
            sh_names = [f"gain:{exp.kernel_group or exp.basis.name}"]

        rec = accumulate_linear_datum(
            rec,
            M_s=M_s,
            score_vec=score,
            W_diag=W_diag,
            M_private=M_priv,
            M_shared=M_sh,
            shared_names=sh_names,
            M_fine=M_fine,
            n_rare_cut=n_cut,
        )
    return rec


def evaluate_three_fold_signal_recovery(
    meas_a: MarginalizedMeasurement,
    meas_b: MarginalizedMeasurement,
    contrasts: list[tuple[str, np.ndarray]],
    *,
    injected_fine: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare Fold-A & Fold-B linear estimates on determined contrasts + weak-signal recovery ratio.

    - Cross-product `sum_j (est_A_j * est_B_j) / sqrt(var_A_j * var_B_j)` has exact ZERO expectation
      under pure noise (independent folds A and B)!
    - When `injected_fine` (true injected sky pattern on the fine grid) is supplied, computes the
      exact window-filtered truth `t_j = window_j @ injected_fine` and the inverse-variance-weighted
      amplitude recovery ratio `hat_A / A_true` (must be 1.000 ± SE even 10x below noise!).
    """
    (
        est_a_list,
        est_b_list,
        var_a_list,
        var_b_list,
        kept_list,
        truth_a_list,
        truth_b_list,
    ) = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    n_det = 0
    for cname, a_vec in contrasts:
        ra = meas_a.estimate_contrast(a_vec, name=cname)
        rb = meas_b.estimate_contrast(a_vec, name=cname)
        if (
            ra.determined
            and rb.determined
            and ra.estimate is not None
            and rb.estimate is not None
        ):
            n_det += 1
            est_a_list.append(ra.estimate)
            est_b_list.append(rb.estimate)
            var_a_list.append(ra.variance)
            var_b_list.append(rb.variance)
            kept_list.append(0.5 * ((ra.kept_share or 0.0) + (rb.kept_share or 0.0)))
            if (
                injected_fine is not None
                and ra.window is not None
                and rb.window is not None
            ):
                truth_a_list.append(float(np.dot(ra.window, injected_fine)))
                truth_b_list.append(float(np.dot(rb.window, injected_fine)))

    if n_det == 0:
        return {"n_contrasts": len(contrasts), "n_determined": 0}

    ea = np.asarray(est_a_list, dtype=np.float64)
    eb = np.asarray(est_b_list, dtype=np.float64)
    va = np.asarray(var_a_list, dtype=np.float64)
    vb = np.asarray(var_b_list, dtype=np.float64)
    # Inverse-variance weighted cross-product: E[ea*eb] = 0 on pure noise; Var[ea*eb] = va*vb
    inv_v = 1.0 / np.maximum(va * vb, 1e-30)
    cross_num = float(np.sum(inv_v * ea * eb))
    cross_se = math.sqrt(float(np.sum(inv_v)))
    cross_z = cross_num / max(cross_se, 1e-30)

    out: dict[str, Any] = {
        "n_contrasts": len(contrasts),
        "n_determined": n_det,
        "median_kept_share": float(np.median(kept_list)),
        "min_kept_share": float(np.min(kept_list)),
        "cross_product_z_score": cross_z,
    }
    if injected_fine is not None and truth_a_list:
        ta = np.asarray(truth_a_list, dtype=np.float64)
        tb = np.asarray(truth_b_list, dtype=np.float64)
        # Joint A+B inverse-variance amplitude estimator: hat_A = sum(t*est/var) / sum(t^2/var)
        num = float(
            np.sum(ta * ea / np.maximum(va, 1e-30) + tb * eb / np.maximum(vb, 1e-30))
        )
        den = float(
            np.sum(
                (ta * ta) / np.maximum(va, 1e-30) + (tb * tb) / np.maximum(vb, 1e-30)
            )
        )
        if den > 1e-30:
            amp_hat = num / den
            amp_se = 1.0 / math.sqrt(den)
            out["recovered_amplitude_ratio"] = amp_hat
            out["recovered_amplitude_se"] = amp_se
            out["recovered_amplitude_z_bias"] = (amp_hat - 1.0) / amp_se
            out["injected_snr_total"] = math.sqrt(den)
    return out


def make_separable_ar1_covariance(
    H: int,
    W: int,
    *,
    rho_y: float = 0.5,
    rho_x: float = 0.5,
    sigma2: float = 1.0,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, Any]:
    """Build exact 2D separable AR(1) pixel noise covariance N_e and Cholesky inverse W_apply = N_e^{-1}.

    Models coupled pixel/ramp/resampled noise N[(y1,x1),(y2,x2)] = sigma2 * rho_y^|y1-y2| * rho_x^|x1-x2|
    restricted cleanly to valid pixels (`mask=True`). Returns `(N_valid, W_apply_fn)`.
    """
    from scipy.linalg import cho_factor, cho_solve

    iy = np.arange(H)
    ix = np.arange(W)
    Cy = float(rho_y) ** np.abs(iy[:, None] - iy[None, :])
    Cx = float(rho_x) ** np.abs(ix[:, None] - ix[None, :])
    N_full = float(sigma2) * np.kron(Cy, Cx)
    if mask is not None:
        idx = np.nonzero(np.asarray(mask, dtype=bool).ravel())[0]
        N_val = N_full[np.ix_(idx, idx)]
    else:
        N_val = N_full
    c_fac = cho_factor(N_val, lower=True)

    def _w_apply(A: np.ndarray) -> np.ndarray:
        return cho_solve(c_fac, np.asarray(A, dtype=np.float64))

    return N_val, _w_apply


def detector_nonlinearity_poly(
    mu: np.ndarray,
    c2: float = 0.0,
    c3: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Detector count-rate non-linearity map f_e(mu) = mu - c2 * mu^2 + c3 * mu^3 and derivative f'_e(mu) (§2.3)."""
    m = np.asarray(mu, dtype=np.float64)
    f_val = m - float(c2) * (m * m) + float(c3) * (m * m * m)
    df_dmu = 1.0 - 2.0 * float(c2) * m + 3.0 * float(c3) * (m * m)
    return f_val, df_dmu
