"""A sparse whitened system for SPHEREx fits at survey scale (One Sky v7 track A at the NEP deep field;
ROADMAP_AND_HANDOFF.md 5.15).

`learned_rest_frame.WhitenedSystem` stores every atom in every exposure: L (rows, N) and the transmissions
wtrans (E, N, 1024). At SMACS (11 atoms, ~2,000 exposures) that is fine; at NEP (thousands of atoms, tens of
thousands of exposure windows, each window holding a few atoms) it is terabytes of zeros. Here only the
(atom, exposure) pairs that exist are stored:

  * a pair p is one atom in one unit (a window of one exposure around a blend group of fitted atoms, every
    other source marginalised); its LVF transmission is the Gaussian in ln(lambda) of
    `spherex_joint_operator.build_spherex_atom_lvf_trans`, kept as its centre c_p and width sigma_p;
  * the whitened rows of all units form one sparse matrix in coordinate form (row, pair, value), so
    loss = sum_rows (sum_p L[row, p] f_p - y_row)^2 with f_p = sum_k w[atom_p, k] S_p[k], whatever the
    blend sizes.

`pair_responses` evaluates S_p[k] = sum_l s[atom_p, k, l] T_p(l) d ln(lambda)_l on the shared grid exactly as
the dense code does (the same normalised Gaussian on the same grid points), restricted to the +-8 sigma window
where the Gaussian is above 1e-14 of its peak, so a pair costs ~50 grid points instead of 1024.

`colour_atoms` splits the atoms into sets that share no unit: atoms in one set have independent conditional
problems given the others, so a Gauss-Seidel sweep updates a whole set at once (one set when no fitted atoms
are blended).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

HALF_WINDOW_SIGMA = 8.0  # exp(-32) = 1.3e-14: the Gaussian beyond is below float64 resolution of its sum


@dataclass
class PairSystem:
    # pairs
    atom: torch.Tensor  # (P,) int64 atom of each pair
    c: torch.Tensor  # (P,) LVF centre ln(lambda [um])
    sig: torch.Tensor  # (P,) LVF Gaussian sigma in ln(lambda)
    pair_unit: torch.Tensor  # (P,) int64 unit of each pair
    # whitened rows, sparse: entry j is L[row_j, pair_j] = val_j
    row: torch.Tensor  # (Z,) int64
    pair: torch.Tensor  # (Z,) int64
    val: torch.Tensor  # (Z,)
    y: torch.Tensor  # (R,)
    row_unit: torch.Tensor  # (R,) int64
    unit_exp: torch.Tensor  # (U,) int64 exposure of each unit
    names: list[str]  # exposure names (E)
    n_atoms: int
    # per exposure: chi2 of the free fit (kept atoms free, nuisances profiled) and unmasked pixels, so the
    # whitened chi2 of a model is chi2_free + ||L f - y||^2 on n_pix pixels; and the variance scale its rows
    # were divided by
    chi2_free: torch.Tensor  # (E,)
    n_pix: torch.Tensor  # (E,)
    var_scale: torch.Tensor  # (E,)

    # ------------------------------------------------------------------ sizes and derived indices
    @property
    def n_pairs(self) -> int:
        return int(self.atom.numel())

    @property
    def n_rows(self) -> int:
        return int(self.y.numel())

    @property
    def n_units(self) -> int:
        return int(self.unit_exp.numel())

    @property
    def n_exp(self) -> int:
        return len(self.names)

    @property
    def row_exp(self) -> torch.Tensor:
        return self.unit_exp[self.row_unit]

    @property
    def pair_exp(self) -> torch.Tensor:
        return self.unit_exp[self.pair_unit]

    def gdiag(self) -> torch.Tensor:
        """(P,) G_pp = sum_rows L[row, p]^2: a pair's Fisher information on its own flux (others fixed)."""
        out = torch.zeros(self.n_pairs, dtype=self.val.dtype, device=self.val.device)
        return out.index_add(0, self.pair, self.val * self.val)

    def to(self, device: str | torch.device) -> PairSystem:
        kw = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in self.__dict__.items()
        }
        return PairSystem(**kw)

    # ------------------------------------------------------------------ the linear algebra
    def fluxes(self, S_pk: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """(P,) f_p = sum_k w[atom_p, k] S_p[k]."""
        return (w[self.atom] * S_pk).sum(-1)

    def residual(self, f_p: torch.Tensor) -> torch.Tensor:
        """(R,) L f - y."""
        out = torch.zeros(self.n_rows, dtype=f_p.dtype, device=f_p.device)
        return out.index_add(0, self.row, self.val * f_p[self.pair]) - self.y

    def per_exposure_loss(self, f_p: torch.Tensor) -> torch.Tensor:
        r = self.residual(f_p)
        out = torch.zeros(self.n_exp, dtype=r.dtype, device=r.device)
        return out.index_add(0, self.row_exp, r * r)

    def h(self, r: torch.Tensor) -> torch.Tensor:
        """(P,) L^T r."""
        out = torch.zeros(self.n_pairs, dtype=r.dtype, device=r.device)
        return out.index_add(0, self.pair, self.val * r[self.row])

    # ------------------------------------------------------------------ selections
    def atom_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """CSR of the pairs by atom: (order (P,), offsets (N + 1,)); atom n's pairs are order[off[n]:off[n+1]]."""
        order = torch.argsort(self.atom, stable=True)
        counts = torch.bincount(self.atom, minlength=self.n_atoms)
        off = torch.zeros(self.n_atoms + 1, dtype=torch.int64, device=self.atom.device)
        off[1:] = torch.cumsum(counts, 0)
        return order, off

    def subset_exposures(self, keep: np.ndarray) -> PairSystem:
        """The units of the exposures `keep` (indices), renumbered; atoms keep their indices."""
        dev = self.atom.device
        keep = np.asarray(keep, np.int64)
        emap = torch.full((self.n_exp,), -1, dtype=torch.int64, device=dev)
        emap[torch.as_tensor(keep, device=dev)] = torch.arange(keep.size, device=dev)
        uk = emap[self.unit_exp] >= 0
        umap = torch.full((self.n_units,), -1, dtype=torch.int64, device=dev)
        umap[uk] = torch.arange(int(uk.sum()), device=dev)
        pk = uk[self.pair_unit]
        pmap = torch.full((self.n_pairs,), -1, dtype=torch.int64, device=dev)
        pmap[pk] = torch.arange(int(pk.sum()), device=dev)
        rk = uk[self.row_unit]
        rmap = torch.full((self.n_rows,), -1, dtype=torch.int64, device=dev)
        rmap[rk] = torch.arange(int(rk.sum()), device=dev)
        zk = pk[self.pair]
        kt = torch.as_tensor(keep, device=dev)
        return PairSystem(
            atom=self.atom[pk],
            c=self.c[pk],
            sig=self.sig[pk],
            pair_unit=umap[self.pair_unit[pk]],
            row=rmap[self.row[zk]],
            pair=pmap[self.pair[zk]],
            val=self.val[zk],
            y=self.y[rk],
            row_unit=umap[self.row_unit[rk]],
            unit_exp=emap[self.unit_exp[uk]],
            names=[self.names[i] for i in keep],
            n_atoms=self.n_atoms,
            chi2_free=self.chi2_free[kt],
            n_pix=self.n_pix[kt],
            var_scale=self.var_scale[kt],
        )

    def with_var_scale(self, scale: np.ndarray | torch.Tensor) -> PairSystem:
        """The same system with each exposure's rows divided by sqrt(scale_e) (on top of none: the stored rows
        must be unscaled, var_scale all ones)."""
        if not bool(torch.all(self.var_scale == 1.0)):
            raise ValueError("rescale an unscaled system")
        s = torch.as_tensor(scale, dtype=self.val.dtype, device=self.val.device)
        if s.shape != (self.n_exp,) or not bool(torch.all(torch.isfinite(s) & (s > 0))):
            raise ValueError("var_scale must be finite, positive, one per exposure")
        rs = s[self.row_exp].rsqrt()
        kw = dict(self.__dict__)
        kw.update(val=self.val * rs[self.row], y=self.y * rs, var_scale=s)
        return PairSystem(**kw)


# ====================================================================================== construction
def build_pair_system(
    units: list[dict[str, Any]],
    names: list[str],
    n_atoms: int,
    *,
    chi2_free: np.ndarray | None = None,
    n_pix: np.ndarray | None = None,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> PairSystem:
    """From units, each {"exp": exposure index, "atoms": (m,) atom indices, "L": (r, m) whitened factor,
    "y": (r,), "lam_um": (m,), "bw_um": (m,)} with lam/bw the LVF centre and FWHM at each atom
    (`build_spherex_atom_lvf_trans`; sigma_ln = (bw / lam) / 2.3548, floored at 1e-4 like it)."""
    atom, c, sig, pu, row, pair, val, y, ru, ue = ([] for _ in range(10))
    p0 = r0 = 0
    for u, d in enumerate(units):
        a = np.asarray(d["atoms"], np.int64)
        L = np.asarray(d["L"], np.float64).reshape(-1, a.size)
        yy = np.asarray(d["y"], np.float64).reshape(-1)
        if L.shape[0] != yy.size:
            raise ValueError(f"unit {u}: L has {L.shape[0]} rows, y {yy.size}")
        if a.size and (a.min() < 0 or a.max() >= n_atoms):
            raise ValueError(f"unit {u}: atom index outside [0, {n_atoms})")
        lam = np.asarray(d["lam_um"], np.float64)
        bw = np.asarray(d["bw_um"], np.float64)
        lam = np.maximum(lam, 0.1)
        bw = np.maximum(bw, 1e-4)
        atom.append(a)
        c.append(np.log(lam))
        sig.append(np.maximum((bw / lam) / 2.354820045, 1e-4))
        pu.append(np.full(a.size, u))
        rr, pp = np.nonzero(L)
        row.append(rr + r0)
        pair.append(pp + p0)
        val.append(L[rr, pp])
        y.append(yy)
        ru.append(np.full(yy.size, u))
        ue.append(int(d["exp"]))
        p0 += a.size
        r0 += yy.size
    E = len(names)
    t = lambda x, dt=dtype: torch.as_tensor(  # noqa: E731
        np.concatenate(x) if x else np.zeros(0), dtype=dt, device=device
    )
    i64 = torch.int64
    return PairSystem(
        atom=t(atom, i64),
        c=t(c),
        sig=t(sig),
        pair_unit=t(pu, i64),
        row=t(row, i64),
        pair=t(pair, i64),
        val=t(val),
        y=t(y),
        row_unit=t(ru, i64),
        unit_exp=torch.as_tensor(np.asarray(ue, np.int64), device=device),
        names=list(names),
        n_atoms=int(n_atoms),
        chi2_free=torch.as_tensor(
            np.zeros(E) if chi2_free is None else chi2_free, dtype=dtype, device=device
        ),
        n_pix=torch.as_tensor(
            np.zeros(E) if n_pix is None else n_pix, dtype=dtype, device=device
        ),
        var_scale=torch.ones(E, dtype=dtype, device=device),
    )


def from_normal_eqs(
    eqs: list[Any],
    lvf: list[tuple[np.ndarray, np.ndarray]],
    *,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> PairSystem:
    """The pair system of dense per-exposure equations (`ExposureNormalEq`: L_factor (r, N), y_target), each
    exposure one unit holding every atom, with `lvf[e]` = (lam_um (N,), bw_um (N,)) at each atom. Exposures
    with an empty factor are dropped as `WhitenedSystem.from_normal_eqs` does; the parity tests compare the
    two."""
    keep = [i for i, eq in enumerate(eqs) if eq.L_factor.shape[0] > 0]
    N = eqs[0].G.shape[0] if eqs else 0
    units = [
        {
            "exp": j,
            "atoms": np.arange(N),
            "L": eqs[i].L_factor,
            "y": eqs[i].y_target,
            "lam_um": lvf[i][0],
            "bw_um": lvf[i][1],
        }
        for j, i in enumerate(keep)
    ]
    return build_pair_system(
        units,
        [eqs[i].name for i in keep],
        N,
        chi2_free=np.array([eqs[i].chi2_free for i in keep], np.float64),
        n_pix=np.array([getattr(eqs[i], "n_pix", 0) for i in keep], np.float64),
        dtype=dtype,
        device=device,
    )


# ====================================================================================== LVF responses
def _window(
    ln_lam: torch.Tensor, c: torch.Tensor, sig: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """First grid index of each pair's +-8 sigma window and the window length covering every pair."""
    L = ln_lam.numel()
    step = float((ln_lam[1:] - ln_lam[:-1]).min()) if L > 1 else 1.0
    lo = torch.searchsorted(ln_lam, (c - HALF_WINDOW_SIGMA * sig).contiguous())
    W = (
        int(math.ceil(2.0 * HALF_WINDOW_SIGMA * float(sig.max()) / step)) + 2
        if c.numel()
        else 1
    )
    return lo.clamp(0, max(L - 1, 0)), min(W, L)


def lvf_weights(
    ln_lam: torch.Tensor, d_ln_lam: torch.Tensor, c: torch.Tensor, sig: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(idx (P, W), wt (P, W)): grid indices of each pair's window and T_p(l) d ln(lambda)_l there, T the
    Gaussian normalised to one over the grid (as `build_spherex_atom_lvf_trans`; points beyond the grid ends
    carry zero weight)."""
    L = ln_lam.numel()
    lo, W = _window(ln_lam, c, sig)
    idx = lo[:, None] + torch.arange(W, device=c.device)[None, :]
    inside = idx < L
    idx = idx.clamp(max=L - 1)
    raw = torch.exp(-0.5 * ((ln_lam[idx] - c[:, None]) / sig[:, None]) ** 2) * inside
    wd = raw * d_ln_lam[idx]
    return idx, wd / wd.sum(1, keepdim=True).clamp(min=1e-300)


def pair_responses(
    s_nkl: torch.Tensor,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    atom: torch.Tensor,
    c: torch.Tensor,
    sig: torch.Tensor,
    *,
    chunk: int = 1 << 18,
) -> torch.Tensor:
    """(P, K): S_p[k] = sum_l s[atom_p, k, l] T_p(l) d ln(lambda)_l, chunked over pairs (differentiable in
    s_nkl)."""
    out = []
    for i in range(0, atom.numel(), chunk):
        a, cc, ss = atom[i : i + chunk], c[i : i + chunk], sig[i : i + chunk]
        idx, wt = lvf_weights(ln_lam, d_ln_lam, cc, ss)
        g = s_nkl[a[:, None], :, idx]  # (p, W, K)
        out.append(torch.einsum("pwk,pw->pk", g, wt))
    if not out:
        return torch.zeros((0, s_nkl.shape[1]), dtype=s_nkl.dtype, device=s_nkl.device)
    return torch.cat(out)


def grid_responses(
    s_gkl: torch.Tensor,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    c: torch.Tensor,
    sig: torch.Tensor,
) -> torch.Tensor:
    """(G, K, P): the responses of G candidate spectra (a (z, tau) grid) at every pair given, one window offset
    at a time (memory G x K x P)."""
    idx, wt = lvf_weights(ln_lam, d_ln_lam, c, sig)
    out = torch.zeros(
        (s_gkl.shape[0], s_gkl.shape[1], c.numel()),
        dtype=s_gkl.dtype,
        device=s_gkl.device,
    )
    for j in range(idx.shape[1]):
        out += s_gkl[:, :, idx[:, j]] * wt[:, j]
    return out


# ====================================================================================== blends
def colour_atoms(system: PairSystem) -> list[np.ndarray]:
    """Sets of atoms that share no unit (greedy colouring of the share-a-unit graph, largest degree first).
    Atoms in one set have independent conditional problems given the rest."""
    pu = system.pair_unit.cpu().numpy()
    at = system.atom.cpu().numpy()
    N = system.n_atoms
    order = np.argsort(pu, kind="stable")
    pu, at = pu[order], at[order]
    bounds = np.flatnonzero(np.diff(pu)) + 1
    nbrs: list[set[int]] = [set() for _ in range(N)]
    for grp in np.split(at, bounds):
        if grp.size > 1:
            g = set(int(x) for x in grp)
            for a in g:
                nbrs[a] |= g - {a}
    colour = np.full(N, -1, np.int64)
    for a in sorted(range(N), key=lambda i: -len(nbrs[i])):
        used = {int(colour[b]) for b in nbrs[a] if colour[b] >= 0}
        k = 0
        while k in used:
            k += 1
        colour[a] = k
    return [
        np.flatnonzero(colour == k) for k in range(int(colour.max()) + 1 if N else 0)
    ]
