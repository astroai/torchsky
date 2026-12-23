"""Parity of the sparse pair system (pair_system.py) with the dense `WhitenedSystem` it replaces at scale."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pair_system as ps  # noqa: E402
from learned_rest_frame import WhitenedSystem, _whiten  # noqa: E402
from spherex_joint_operator import ExposureNormalEq, make_shared_ln_lambda_grid  # noqa: E402

DT = torch.float64


def _grid():
    return make_shared_ln_lambda_grid(
        lam_min_um=0.72, lam_max_um=11.5, n_grid=1024, dtype=DT, device="cpu"
    )


def _dense_trans(ln_lam, d_ln, lam_um, bw_um):
    """`build_spherex_atom_lvf_trans`'s formula."""
    ln_c = torch.as_tensor(np.log(lam_um), dtype=DT)
    sig = torch.as_tensor((bw_um / lam_um) / 2.354820045, dtype=DT).clamp(min=1e-4)
    raw = torch.exp(-0.5 * ((ln_lam[None, :] - ln_c[:, None]) / sig[:, None]) ** 2)
    return raw / (raw * d_ln[None, :]).sum(-1, keepdim=True)


def _problem(rng, N=6, E=9, blocks=None):
    """Random dense exposures: G = A^T A (a blend), b, LVF centres in 0.75-5 um with R ~ 40-130.
    `blocks`: atoms per exposure (others absent: zero rows and columns)."""
    ln_lam, d_ln = _grid()
    eqs, lvf = [], []
    for e in range(E):
        on = np.arange(N) if blocks is None else np.asarray(blocks[e])
        A = np.zeros((40, N))
        A[:, on] = rng.normal(0, 1, (40, on.size)) * rng.uniform(0.5, 3.0, on.size)
        G = A.T @ A
        b = A.T @ rng.normal(0, 1, 40) + G @ rng.uniform(0, 2, N)
        lam = rng.uniform(0.75, 5.0, N)
        R = np.where(lam > 3.8, rng.uniform(110, 130, N), rng.uniform(35, 42, N))
        bw = lam / R
        eq = ExposureNormalEq(
            name=f"e{e}",
            kind="spherex_lvf",
            G=G,
            b=b,
            trans_nl=_dense_trans(ln_lam, d_ln, lam, bw),
            L_factor=np.zeros((0, N)),
            y_target=np.zeros(0),
            chi2_free=float(rng.uniform(30, 60)),
            dof_free=40 - N,
            group="spherex_lvf",
            n_pix=40,
        )
        eqs.append(_whiten(eq, G, b))
        lvf.append((lam, bw))
    return eqs, lvf, ln_lam, d_ln


def _spectra(rng, N, K, ln_lam):
    """Smooth positive spectra on the grid, each integrating to one (like normalized_observed_spectra)."""
    x = ln_lam[None, None, :]
    mu = torch.as_tensor(rng.uniform(-0.5, 1.8, (N, K, 1)), dtype=DT)
    s = torch.exp(-0.5 * ((x - mu) / 0.4) ** 2) + 0.2 * torch.exp(
        -0.5 * ((x - mu - 0.3) / 0.02) ** 2
    )
    return s / s.sum(-1, keepdim=True)


def test_pair_system_reproduces_the_dense_whitened_loss():
    rng = np.random.default_rng(0)
    N, K = 6, 4
    eqs, lvf, ln_lam, d_ln = _problem(rng, N)
    dense = WhitenedSystem.from_normal_eqs(eqs, d_ln)
    sp = ps.from_normal_eqs(eqs, lvf)
    assert sp.n_pairs == N * len(eqs) and sp.n_rows == dense.L.shape[0]
    s = _spectra(rng, N, K, ln_lam)
    w = torch.as_tensor(rng.uniform(0, 3, (N, K)), dtype=DT)
    S_d = torch.einsum("nkl,enl->nke", s, dense.wtrans)
    S_p = ps.pair_responses(s, ln_lam, d_ln, sp.atom, sp.c, sp.sig, chunk=7)
    # pair p = (exposure e, atom n) in exposure-major order
    assert torch.allclose(
        S_p.reshape(len(eqs), N, K), S_d.permute(2, 0, 1), rtol=1e-11, atol=1e-14
    )
    f_d = dense.fluxes(S_d, w)
    f_p = sp.fluxes(S_p, w)
    assert torch.allclose(
        sp.per_exposure_loss(f_p), dense.per_exposure_loss(f_d), rtol=1e-10
    )
    assert torch.allclose(sp.gdiag().reshape(len(eqs), N), dense.gdiag, rtol=1e-10)
    # gradients flow to the spectra and the weights exactly as in the dense loss
    s1, w1 = s.clone().requires_grad_(), w.clone().requires_grad_()
    (
        dense.residual(dense.fluxes(torch.einsum("nkl,enl->nke", s1, dense.wtrans), w1))
        ** 2
    ).sum().backward()
    s2, w2 = s.clone().requires_grad_(), w.clone().requires_grad_()
    f2 = sp.fluxes(ps.pair_responses(s2, ln_lam, d_ln, sp.atom, sp.c, sp.sig), w2)
    (sp.residual(f2) ** 2).sum().backward()
    assert torch.allclose(w1.grad, w2.grad, rtol=1e-9)
    # beyond +-8 sigma the dense Gaussian is < 1.3e-14 of its peak: the window drops that much of the gradient
    tol = 1e-12 * float(s1.grad.abs().max())
    assert torch.allclose(s1.grad, s2.grad, rtol=1e-8, atol=tol)
    # variance scales as in the dense system
    v = rng.uniform(1.0, 4.0, len(eqs))
    dv = WhitenedSystem.from_normal_eqs(eqs, d_ln, var_scale=v)
    spv = sp.with_var_scale(v)
    assert torch.allclose(
        spv.per_exposure_loss(f_p), dv.per_exposure_loss(f_d), rtol=1e-10
    )
    # the grid responses of candidate spectra equal the per-pair ones
    G = ps.grid_responses(s[:2], ln_lam, d_ln, sp.c, sp.sig)
    for g in range(2):
        sel = sp.atom == g
        assert torch.allclose(G[g][:, sel].T, S_p[sel], rtol=1e-11, atol=1e-14)


def test_sparse_units_colouring_and_subsets():
    """Exposures holding only some atoms: no pair for an absent atom; atoms sharing a unit get different
    colours; a subset of exposures keeps its losses."""
    rng = np.random.default_rng(1)
    N, K = 7, 3
    blocks = [[0, 1], [2], [3, 4, 5], [6], [0, 1], [1, 2], [4], [6, 0]]
    eqs, lvf, ln_lam, d_ln = _problem(rng, N, E=len(blocks), blocks=blocks)
    units = []
    for e, (eq, on) in enumerate(zip(eqs, blocks)):
        on = np.asarray(on)
        # the dense factor restricted to the atoms present (absent atoms have zero columns)
        assert np.allclose(np.delete(eq.L_factor, on, axis=1), 0.0)
        units.append(
            {
                "exp": e,
                "atoms": on,
                "L": eq.L_factor[:, on],
                "y": eq.y_target,
                "lam_um": lvf[e][0][on],
                "bw_um": lvf[e][1][on],
            }
        )
    sp = ps.build_pair_system(units, [eq.name for eq in eqs], N)
    assert sp.n_pairs == sum(len(b) for b in blocks)
    dense = WhitenedSystem.from_normal_eqs(eqs, d_ln)
    s = _spectra(rng, N, K, ln_lam)
    w = torch.as_tensor(rng.uniform(0, 3, (N, K)), dtype=DT)
    f_d = dense.fluxes(torch.einsum("nkl,enl->nke", s, dense.wtrans), w)
    f_p = sp.fluxes(ps.pair_responses(s, ln_lam, d_ln, sp.atom, sp.c, sp.sig), w)
    assert torch.allclose(
        sp.per_exposure_loss(f_p), dense.per_exposure_loss(f_d), rtol=1e-10
    )
    cols = ps.colour_atoms(sp)
    assert sorted(np.concatenate(cols).tolist()) == list(range(N))
    for blk in blocks:
        cs = [next(k for k, c in enumerate(cols) if a in c) for a in blk]
        assert len(set(cs)) == len(cs)
    order, off = sp.atom_pairs()
    for n in range(N):
        assert torch.all(sp.atom[order[off[n] : off[n + 1]]] == n)
        assert int(off[n + 1] - off[n]) == sum(n in b for b in blocks)
    keep = np.array([0, 2, 5, 7])
    sub = sp.subset_exposures(keep)
    f_s = sub.fluxes(ps.pair_responses(s, ln_lam, d_ln, sub.atom, sub.c, sub.sig), w)
    assert torch.allclose(
        sub.per_exposure_loss(f_s), sp.per_exposure_loss(f_p)[keep], rtol=1e-12
    )
    assert sub.names == [eqs[i].name for i in keep] and sub.n_atoms == N


def test_lvf_window_holds_the_whole_gaussian():
    ln_lam, d_ln = _grid()
    c = torch.as_tensor(np.log([0.75, 0.7205, 2.0, 4.9, 11.49]), dtype=DT)
    sig = torch.as_tensor([0.0104, 0.0104, 0.012, 0.0035, 0.01], dtype=DT)
    idx, wt = ps.lvf_weights(ln_lam, d_ln, c, sig)
    full = _dense_trans(
        ln_lam, d_ln, np.exp(c.numpy()), np.exp(c.numpy()) * sig.numpy() * 2.354820045
    )
    for p in range(c.numel()):
        dense = (full[p] * d_ln).numpy()
        got = np.zeros_like(dense)
        np.add.at(got, idx[p].numpy(), wt[p].numpy())
        # a window clipped at a grid end repeats the last index with zero weight
        assert np.allclose(got, dense, atol=1e-13), p
    assert math.isclose(float(wt.sum(1).min()), 1.0, rel_tol=1e-12)
