"""Per-atom spectral normal equations: the whole SPHEREx likelihood of a field as one banded quadratic form in
the atoms' observed spectra on the wavelength grid (One Sky v7 track A at the NEP deep field;
ROADMAP_AND_HANDOFF.md 5.15).

A unit of a `pair_system.PairSystem` (one exposure window around a blend group of fitted atoms, every other
source and the background marginalised) constrains the fluxes f_i = t_i . x_{a_i} of its atoms, where x_a (L,)
is atom a's observed spectrum on the grid and t_i (L,) its LVF transmission times the quadrature weight
(`pair_system.lvf_weights`): ||L_u f - y_u||^2 = f^T G_u f - 2 b_u^T f + ||y_u||^2. Summed over every unit:

    chi2(x) = sum_{a, a'} x_a^T M_{aa'} x_{a'} - 2 sum_a v_a^T x_a + const,
    M_{aa'} = sum_rows sum_{i: a, j: a'} L[row, i] L[row, j] t_i t_j^T,    v_a = sum_{pairs i of a} b_i t_i.

This is exact: no binning in wavelength or position, the same Gaussian LVF on the same grid points as the dense
code. M_{aa'} is banded (each t_i spans +-8 sigma of its LVF) and nonzero only for an atom with itself and
with its blend partners, so an atom observed in 30,000 exposures costs one band of ~700 x 127 numbers instead
of 30,000 pairs: the fit's cost no longer grows with the number of visits.

Keep it in float64. Like any normal-equation form it squares the conditioning: x^T M x and 2 v^T x are each
~SNR^2 times chi2 and cancel, so chi2 keeps ~16 - 2 log10(SNR) digits (enough for Delta chi2 << 1 up to a total
SNR ~ 1e6) and the gradient 2 (M x - v) differs from the residual form's 2 L^T r in its last digits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from pair_system import PairSystem, _window, lvf_weights


@dataclass
class SpectralNormalEq:
    """chi2(x) = sum_b x_{bi_b}^T M_b x_{bj_b} - 2 sum_n v_n^T x_n + const on the grid slice [l0, l0 + L).

    Blocks 0..N-1 are the diagonal ones (bi = bj = b); off-diagonal blocks are stored in both orientations,
    so the matrix is symmetric as stored. Band layout: M_b[l, l + o - H] = band[b, l, o], D = 2 H + 1."""

    bi: torch.Tensor  # (B,) int64
    bj: torch.Tensor  # (B,) int64
    band: torch.Tensor  # (B, L, D)
    v: torch.Tensor  # (N, L)
    const: float  # sum of y^2: the whitened chi2 of x = 0
    l0: int
    n_rows: int
    n_pairs: int

    @property
    def n_atoms(self) -> int:
        return int(self.v.shape[0])

    @property
    def L(self) -> int:
        return int(self.v.shape[1])

    @property
    def H(self) -> int:
        return (int(self.band.shape[2]) - 1) // 2

    def cut(self, s: torch.Tensor) -> torch.Tensor:
        """The slice of full-grid spectra (..., 1024) this system sees."""
        return s[..., self.l0 : self.l0 + self.L]

    # ------------------------------------------------------------------ products
    def matvec(self, x: torch.Tensor, *, chunk: int = 512) -> torch.Tensor:
        """(N, L) M x."""
        out = torch.zeros_like(x)
        for i in range(0, int(self.bi.numel()), chunk):
            bi, bj = self.bi[i : i + chunk], self.bj[i : i + chunk]
            out.index_add_(0, bi, banded_mv(self.band[i : i + chunk], x[bj]))
        return out

    def diag_matvec(self, x: torch.Tensor, *, chunk: int = 512) -> torch.Tensor:
        """(N, L) M_nn x_n: every atom's own block."""
        N = self.n_atoms
        return torch.cat(
            [
                banded_mv(self.band[i : min(i + chunk, N)], x[i : i + chunk])
                for i in range(0, N, chunk)
            ]
        )

    def chi2(self, x: torch.Tensor) -> torch.Tensor:
        """The whitened chi2 summed over every row (differentiable in x; memory O(N L))."""
        return _Quadratic.apply(x, self)

    def dense_blocks(self, b: torch.Tensor) -> torch.Tensor:
        """(n, L, L) the blocks `b` as dense matrices."""
        b = torch.as_tensor(b, device=self.band.device)
        L, D, H = self.L, int(self.band.shape[2]), self.H
        cols = (
            torch.arange(L, device=b.device)[:, None]
            + torch.arange(D, device=b.device)[None, :]
            - H
        )
        ok = (cols >= 0) & (cols < L)
        rows = torch.arange(L, device=b.device)[:, None].expand(L, D)
        out = torch.zeros(
            (b.numel(), L, L), dtype=self.band.dtype, device=self.band.device
        )
        out[:, rows[ok], cols[ok]] = self.band[b][:, ok]
        return out

    def colours(self) -> list[np.ndarray]:
        """Sets of atoms that share no off-diagonal block (greedy colouring, largest degree first): atoms in
        one set have independent conditional problems given the others."""
        N = self.n_atoms
        off = (self.bi != self.bj).cpu().numpy()
        bi, bj = self.bi.cpu().numpy()[off], self.bj.cpu().numpy()[off]
        nbrs: list[list[int]] = [[] for _ in range(N)]
        for a, c in zip(bi.tolist(), bj.tolist()):
            nbrs[a].append(c)
        colour = np.full(N, -1, np.int64)
        for a in sorted(range(N), key=lambda i: -len(nbrs[i])):
            used = {int(colour[c]) for c in nbrs[a] if colour[c] >= 0}
            k = 0
            while k in used:
                k += 1
            colour[a] = k
        return [
            np.flatnonzero(colour == k)
            for k in range(int(colour.max()) + 1 if N else 0)
        ]

    def to(self, device: str | torch.device) -> SpectralNormalEq:
        kw = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in self.__dict__.items()
        }
        return SpectralNormalEq(**kw)


class _Quadratic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, sne: SpectralNormalEq) -> torch.Tensor:  # type: ignore[override]
        Mx = sne.matvec(x)
        g = Mx - sne.v
        ctx.save_for_backward(g)
        return (x * (g - sne.v)).sum() + sne.const

    @staticmethod
    def backward(ctx, go: torch.Tensor):  # type: ignore[override]
        (g,) = ctx.saved_tensors
        return 2.0 * go * g, None


def banded_mv(band: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """(B, L): y[b, l] = sum_o band[b, l, o] x[b, l + o - H], zero beyond the ends."""
    D = int(band.shape[2])
    H = (D - 1) // 2
    xp = torch.nn.functional.pad(x, (H, H))
    return (band * xp.unfold(1, D, 1)).sum(-1)


# ====================================================================================== construction
def _row_combos(
    row: torch.Tensor, start: int, stop: int, cnt: torch.Tensor, first: torch.Tensor
):
    """Entry index pairs (z1, z2) sharing a row, for the rows [start, stop) of entries sorted by row."""
    c = cnt[start:stop]
    n_pair = c * c
    rid = torch.repeat_interleave(torch.arange(start, stop, device=row.device), n_pair)
    k = torch.arange(int(n_pair.sum()), device=row.device) - torch.repeat_interleave(
        torch.cumsum(n_pair, 0) - n_pair, n_pair
    )
    cr = cnt[rid]
    return first[rid] + k // cr, first[rid] + k % cr


@dataclass
class NormalEqPlan:
    """The layout of a field's spectral normal equations: atoms, grid slice [l0, l0 + L), band half-width H,
    and the off-diagonal (blend) blocks as sorted keys a N + a' (both orientations). Plans of parts of a field
    (exposure shards) merge into one, so the equations can be summed shard by shard (`add_pairs`)."""

    n_atoms: int
    l0: int
    L: int
    H: int
    blend: torch.Tensor  # (nb,) int64, sorted

    def merge(self, other: NormalEqPlan) -> NormalEqPlan:
        if other.n_atoms != self.n_atoms:
            raise ValueError("plans of different atom sets")
        l0 = min(self.l0, other.l0)
        return NormalEqPlan(
            n_atoms=self.n_atoms,
            l0=l0,
            L=max(self.l0 + self.L, other.l0 + other.L) - l0,
            H=max(self.H, other.H),
            blend=torch.unique(
                torch.cat([self.blend, other.blend.to(self.blend.device)])
            ),
        )


def plan_normal_eq(
    system: PairSystem, ln_lam: torch.Tensor, *, budget: int = 1 << 24
) -> NormalEqPlan:
    """The layout `system`'s rows need (pass 1 of `from_pairs`): grid slice, band half-width, blend blocks."""
    dev, dt = system.val.device, system.val.dtype
    ln_lam = ln_lam.to(dev, dt)
    N, P = system.n_atoms, system.n_pairs
    Lg = int(ln_lam.numel())
    lo, W = _window(ln_lam, system.c, system.sig)
    l0 = int(lo.min()) if P else 0
    L = (min(int((lo + W).max()), Lg) - l0) if P else 1
    row, pair, cnt, first = _sorted_rows(system)
    keys, H = [], W - 1
    for r0, r1 in _chunks(torch.cumsum(cnt * cnt, 0), max(1, budget // max(W * W, 1))):
        z1, z2 = _row_combos(row, r0, r1, cnt, first)
        p, q = pair[z1], pair[z2]
        ap, aq = system.atom[p], system.atom[q]
        off = ap != aq
        if bool(off.any()):
            keys.append(torch.unique(ap[off] * N + aq[off]))
            H = max(H, W - 1 + int((lo[p[off]] - lo[q[off]]).abs().max()))
    blend = (
        torch.unique(torch.cat(keys))
        if keys
        else torch.zeros(0, dtype=torch.int64, device=dev)
    )
    return NormalEqPlan(n_atoms=N, l0=l0, L=L, H=H, blend=blend)


def empty_normal_eq(
    plan: NormalEqPlan, *, dtype: torch.dtype = torch.float64, device="cpu"
) -> SpectralNormalEq:
    """Zero equations with `plan`'s layout, to be filled by `add_pairs`."""
    N, L, D = plan.n_atoms, plan.L, 2 * plan.H + 1
    blend = plan.blend.to(device)
    return SpectralNormalEq(
        bi=torch.cat([torch.arange(N, device=device), blend // N]),
        bj=torch.cat([torch.arange(N, device=device), blend % N]),
        band=torch.zeros((N + int(blend.numel()), L, D), dtype=dtype, device=device),
        v=torch.zeros((N, L), dtype=dtype, device=device),
        const=0.0,
        l0=plan.l0,
        n_rows=0,
        n_pairs=0,
    )


def add_pairs(
    sne: SpectralNormalEq,
    system: PairSystem,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    *,
    budget: int = 1 << 24,
) -> SpectralNormalEq:
    """Add a pair system's rows to `sne` in place (pass 2 of `from_pairs`); fails if its layout does not hold
    them (plan every shard and merge the plans first)."""
    dev, dt = sne.band.device, sne.band.dtype
    system = system.to(dev) if system.val.device != dev else system
    ln_lam, d_ln_lam = ln_lam.to(dev, dt), d_ln_lam.to(dev, dt)
    N, P, L, H = sne.n_atoms, system.n_pairs, sne.L, sne.H
    D = 2 * H + 1
    if system.n_atoms != N:
        raise ValueError(f"system has {system.n_atoms} atoms, the equations {N}")
    if P == 0:
        return sne
    lo, W = _window(ln_lam, system.c, system.sig)
    if (
        int(lo.min()) < sne.l0
        or min(int((lo + W).max()), int(ln_lam.numel())) > sne.l0 + L
    ):
        raise ValueError("the system's LVF windows leave the equations' grid slice")
    row, pair, cnt, first = _sorted_rows(system)
    val = system.val[torch.argsort(system.row, stable=True)]
    blend = sne.bi[N:] * N + sne.bj[N:]
    band = sne.band.view(-1)
    for r0, r1 in _chunks(torch.cumsum(cnt * cnt, 0), max(1, budget // max(W * W, 1))):
        z1, z2 = _row_combos(row, r0, r1, cnt, first)
        p, q = pair[z1], pair[z2]
        g = val[z1] * val[z2]
        ap, aq = system.atom[p], system.atom[q]
        key = ap * N + aq
        pos = torch.searchsorted(blend, key).clamp(max=max(int(blend.numel()) - 1, 0))
        off = ap != aq
        if bool(off.any()) and (
            blend.numel() == 0 or bool((blend[pos[off]] != key[off]).any())
        ):
            raise ValueError(
                "a blend block of the system is missing from the equations' plan"
            )
        blk = torch.where(off, N + pos, ap)
        ip, wp = lvf_weights(ln_lam, d_ln_lam, system.c[p], system.sig[p])
        iq, wq = lvf_weights(ln_lam, d_ln_lam, system.c[q], system.sig[q])
        lrow = ip - sne.l0  # (C, W)
        o = iq[:, None, :] - ip[:, :, None] + H  # (C, W, W)
        if bool(((o < 0) | (o >= D)).any()):
            raise ValueError("a blend offset exceeds the equations' band")
        flat = ((blk[:, None, None] * L + lrow[:, :, None]) * D + o).reshape(-1)
        band.index_add_(
            0, flat, (g[:, None, None] * wp[:, :, None] * wq[:, None, :]).reshape(-1)
        )
    # v: b_i t_i with b = L^T y
    b_pair = system.h(system.y)
    v = sne.v.view(-1)
    pstep = max(1, budget // max(W, 1))
    for i in range(0, P, pstep):
        sl = slice(i, i + pstep)
        ip, wp = lvf_weights(ln_lam, d_ln_lam, system.c[sl], system.sig[sl])
        flat = (system.atom[sl][:, None] * L + (ip - sne.l0)).reshape(-1)
        v.index_add_(0, flat, (b_pair[sl][:, None] * wp).reshape(-1))
    sne.const += float((system.y * system.y).sum())
    sne.n_rows += system.n_rows
    sne.n_pairs += P
    return sne


def _sorted_rows(system: PairSystem):
    """Entries sorted by row (row, pair), the rows' entry counts and first entries."""
    order = torch.argsort(system.row, stable=True)
    row, pair = system.row[order], system.pair[order]
    cnt = torch.bincount(row, minlength=system.n_rows)
    return row, pair, cnt, torch.cumsum(cnt, 0) - cnt


def from_pairs(
    system: PairSystem,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    *,
    budget: int = 1 << 24,
) -> SpectralNormalEq:
    """Sum a pair system's rows into per-atom spectral normal equations (exact; see the module docstring).
    `budget` bounds the scattered entries held at once (combos x W^2). For a field read shard by shard:
    `plan_normal_eq` each shard, merge the plans, `empty_normal_eq`, then `add_pairs` each shard."""
    sne = empty_normal_eq(
        plan_normal_eq(system, ln_lam, budget=budget),
        dtype=system.val.dtype,
        device=system.val.device,
    )
    return add_pairs(sne, system, ln_lam, d_ln_lam, budget=budget)


def _chunks(cum: torch.Tensor, step: int) -> list[tuple[int, int]]:
    """Consecutive [r0, r1) ranges whose cumulative count grows by at most `step` (at least one row each)."""
    out, r0, n = [], 0, int(cum.numel())
    base = 0
    cum_np = cum.cpu().numpy()
    while r0 < n:
        r1 = int(np.searchsorted(cum_np, base + step, side="right"))
        r1 = max(r1, r0 + 1)
        out.append((r0, r1))
        base = int(cum_np[r1 - 1])
        r0 = r1
    return out


def deblended_pairs(system: PairSystem, *, rel_tol: float = 1e-12) -> PairSystem:
    """Each pair alone, its unit's other atoms free: one row per pair, sqrt(prec_p) (t_p . x_a - fhat_p), with
    (fhat, prec) its flux and profile precision in its unit (`unit_marginal_fluxes`; prec = 0 for a direction
    outside the unit's range). Summed by `from_pairs` (or shard by shard with `add_pairs`) these are the
    deblended start's equations."""
    fhat, prec = unit_marginal_fluxes(system, rel_tol=rel_tol)
    ar = torch.arange(system.n_pairs, device=system.val.device)
    sq = prec.sqrt()
    return PairSystem(
        atom=system.atom,
        c=system.c,
        sig=system.sig,
        pair_unit=ar,
        row=ar,
        pair=ar,
        val=sq,
        y=sq * fhat,
        row_unit=ar,
        unit_exp=system.pair_exp,
        names=system.names,
        n_atoms=system.n_atoms,
        chi2_free=system.chi2_free,
        n_pix=system.n_pix,
        var_scale=system.var_scale,
    )


def deblended_normal_eq(
    system: PairSystem,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    *,
    rel_tol: float = 1e-12,
    budget: int = 1 << 24,
) -> SpectralNormalEq:
    """Each atom alone, every neighbour free: sum_p prec_p (t_p . x_a - fhat_p)^2 over the atom's pairs
    (`deblended_pairs`). Diagonal blocks only: the start of `learned_rest_frame.deblended_start`, at survey
    scale."""
    return from_pairs(
        deblended_pairs(system, rel_tol=rel_tol), ln_lam, d_ln_lam, budget=budget
    )


def batched_eigh(
    A: torch.Tensor, chunk: int = 1 << 14
) -> tuple[torch.Tensor, torch.Tensor]:
    """`torch.linalg.eigh` of a batch (B, m, m) of small symmetric matrices, `chunk` at a time; 1 x 1 matrices
    directly. A chunk the device's batched solver refuses (cuSOLVER's batched syev rejected NEP run 1's unit
    batches with INVALID_VALUE on finite input) is solved on the CPU: the same decomposition."""
    if A.shape[-1] == 1:
        return A[:, :, 0].clone(), torch.ones_like(A)
    evs, Qs = [], []
    for i in range(0, A.shape[0], chunk):
        a = A[i : i + chunk]
        try:
            e, q = torch.linalg.eigh(a)
        except RuntimeError:  # torch.linalg.LinAlgError is a RuntimeError
            if a.device.type == "cpu":
                raise
            e, q = torch.linalg.eigh(a.cpu())
            e, q = e.to(a.device), q.to(a.device)
        evs.append(e)
        Qs.append(q)
    if not evs:
        return A.new_zeros(A.shape[:2]), A.new_zeros(A.shape)
    return torch.cat(evs), torch.cat(Qs)


def unit_marginal_fluxes(
    system: PairSystem, rel_tol: float = 1e-12
) -> tuple[torch.Tensor, torch.Tensor]:
    """(fhat (P,), prec (P,)): each pair's flux and profile precision in its unit with the unit's other atoms
    free: fhat_u = G_u^+ b_u, prec = 1 / [G_u^+]_ii, 0 where atom i has weight outside the range of G_u."""
    dev, dt = system.val.device, system.val.dtype
    P, U = system.n_pairs, system.n_units
    m = torch.bincount(system.pair_unit, minlength=U)
    order = torch.argsort(system.pair_unit, stable=True)
    start = torch.cumsum(m, 0) - m
    local = torch.empty(P, dtype=torch.int64, device=dev)
    local[order] = torch.arange(P, device=dev) - start[system.pair_unit[order]]
    fhat = torch.zeros(P, dtype=dt, device=dev)
    prec = torch.zeros(P, dtype=dt, device=dev)
    zu = system.row_unit[system.row]  # unit of each entry
    for mm in torch.unique(m).tolist():
        if mm == 0:
            continue
        us = torch.nonzero(m == mm).flatten()
        umap = torch.full((U,), -1, dtype=torch.int64, device=dev)
        umap[us] = torch.arange(us.numel(), device=dev)
        G = torch.zeros((us.numel(), mm, mm), dtype=dt, device=dev)
        b = torch.zeros((us.numel(), mm), dtype=dt, device=dev)
        ez = torch.nonzero(umap[zu] >= 0).flatten()
        # G = L^T L and b = L^T y unit by unit, from the entries sharing a row
        rr, pp, vv = system.row[ez], system.pair[ez], system.val[ez]
        o = torch.argsort(rr, stable=True)
        rr, pp, vv = rr[o], pp[o], vv[o]
        uu = umap[system.pair_unit[pp]]
        li = local[pp]
        b.index_put_((uu, li), vv * system.y[rr], accumulate=True)
        ur, cnt = torch.unique_consecutive(rr, return_counts=True)
        first = torch.cumsum(cnt, 0) - cnt
        z1, z2 = _row_combos(rr, 0, int(ur.numel()), cnt, first)
        G.index_put_((uu[z1], li[z1], li[z2]), vv[z1] * vv[z2], accumulate=True)
        bad = ~(torch.isfinite(G).flatten(1).all(1) & torch.isfinite(b).all(1))
        if bool(bad.any()):
            raise ValueError(
                f"{int(bad.sum())} units of {mm} atoms have non-finite normal equations"
            )
        ev, Q = batched_eigh(0.5 * (G + G.transpose(1, 2)))
        top = ev.amax(1, keepdim=True)
        ok = (ev > rel_tol * top) & (top > 0)
        inv = torch.where(ok, 1.0 / ev.clamp(min=1e-300), torch.zeros_like(ev))
        Qb = torch.einsum("uji,uj->ui", Q, b)
        fh = torch.einsum("uij,uj->ui", Q, inv * Qb)
        var = (Q * Q * inv[:, None, :]).sum(2)
        null = 1.0 - (Q * Q * ok[:, None, :]).sum(2)
        seen = (null < 1e-6) & (var > 0)
        pr = torch.where(seen, 1.0 / var.clamp(min=1e-300), torch.zeros_like(var))
        sel = torch.nonzero(umap[system.pair_unit] >= 0).flatten()
        fhat[sel] = fh[umap[system.pair_unit[sel]], local[sel]]
        prec[sel] = pr[umap[system.pair_unit[sel]], local[sel]]
    return fhat, prec
