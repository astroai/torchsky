"""Broadband normal equations whose scene model fits each atom's shape per filter: shape modes.

Each atom's unit-flux column M_n (its intrinsic Gaussian, covariance C_n, rendered through the exposure's PSF
by `FreeFormFFTF6`) gets nuisance columns, central differences of the render in

  shift   the atom's position (x, y): 2 modes
  cov     its intrinsic covariance (C00, C11, C01, additive): 3 modes; at C = 0 (a point source) they are the
          PSF's own second-moment modes, so they absorb PSF size and ellipticity errors too
  size2   the second difference along C + t I: 1 mode, for size errors too large for first order

Every render has unit flux, so every mode carries zero flux: profiling the mode amplitudes absorbs the scene
model's shape errors (colour gradients, PSF mismatch, centroid offsets) while each atom's flux stays the
amplitude of its own column. The raw blocks are returned in `nuisance` (`learned_rest_frame.NuisanceBlock`),
so a filter's exposures can share the amplitudes (`learned_rest_frame.profile_nuisance`).

Memory scales with the atoms' footprints, not with N x pixels: each column is stored on its exact support
(the renderer's placement stencil plus its compact PSF kernel; anything outside is checked to be renderer
round-off) and the normal equations are accumulated over pixel tiles from the atoms that touch each tile.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

SHAPE_MODES = {"shift": 2, "cov": 3, "size2": 1}


def n_shape_modes(modes: tuple[str, ...] | list[str]) -> int:
    bad = [m for m in modes if m not in SHAPE_MODES]
    if bad:
        raise ValueError(f"unknown shape modes {bad}; known: {sorted(SHAPE_MODES)}")
    if len(set(modes)) != len(modes):
        raise ValueError(f"repeated shape modes {list(modes)}")
    return sum(SHAPE_MODES[m] for m in modes)


def _placement_variance(op, C: torch.Tensor) -> float:
    """Smallest eigenvalue of the renderer's placement covariance C + sigma_p^2 I (native pixels^2)."""
    a = float(C[0, 0]) + op.sigma_p**2
    d = float(C[1, 1]) + op.sigma_p**2
    c = float(C[0, 1])
    return 0.5 * (a + d - math.sqrt((a - d) ** 2 + 4.0 * c * c))


def _support_half_native(op, C: torch.Tensor) -> int:
    """Half-width (native pixels) of a render's support: the placement stencil of its pyramid level plus the
    compact PSF kernel (`FreeFormFFTF6.compact_half_nat`), plus one pixel of rounding."""
    Cb = C[None]
    lvl = int(op._assign_pyramid_levels(Cb)[0])
    stride = op.strides[lvl]
    rad = op._radius_for_batch(Cb, stride)
    return int(math.ceil(rad * stride / op.O)) + int(op.compact_half_nat) + 1


def _centred_energy(op, C: np.ndarray, f_fac: float) -> float:
    """Energy (sum of squares) of an atom's flux column rendered at the cutout centre: its column's scale
    when it lies inside the cutout. A centred Gaussian keeps the most energy of any position on the cutout,
    so this bounds the in-cutout energy of the same atom anywhere."""
    dev, dt = op.device, op.dtype
    p = torch.tensor([[0.5 * (op.W - 1), 0.5 * (op.H - 1)]], device=dev, dtype=dt)
    S1 = torch.zeros((1, op.Q1), device=dev, dtype=dt)
    S1[0, 0] = 1.0
    img = op.forward(p, torch.as_tensor(C, device=dev, dtype=dt)[None], S1) * float(
        f_fac
    )
    return float((img.to(torch.float64) ** 2).sum())


def atom_mode_columns(
    op, p_xy: np.ndarray, C: np.ndarray, f_fac: float, modes: tuple[str, ...]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Full-image base render (H, W) and the mode columns of one atom, as unnormalised central differences
    (their scale is free: they are nuisance directions). Steps are a quarter of the placement variance
    (covariance) and of its square root (position), so C - h stays positive definite at C = 0."""
    dev, dt = op.device, op.dtype
    p = torch.as_tensor(p_xy, device=dev, dtype=dt)
    Ct = torch.as_tensor(C, device=dev, dtype=dt)
    S1 = torch.zeros((1, op.Q1), device=dev, dtype=dt)
    S1[0, 0] = 1.0

    def render(pp: torch.Tensor, CC: torch.Tensor) -> torch.Tensor:
        return op.forward(pp[None], CC[None], S1) * float(f_fac)

    base = render(p, Ct)
    v = _placement_variance(op, Ct)
    h_c = 0.25 * v
    h_p = 0.25 * math.sqrt(v)
    out: list[torch.Tensor] = []
    for m in modes:
        if m == "shift":
            for ax in (0, 1):
                e = torch.zeros(2, device=dev, dtype=dt)
                e[ax] = h_p
                out.append(0.5 * (render(p + e, Ct) - render(p - e, Ct)))
        elif m == "cov":
            for E in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
                dC = (
                    torch.tensor([[E[0], E[2]], [E[2], E[1]]], device=dev, dtype=dt)
                    * h_c
                )
                out.append(0.5 * (render(p, Ct + dC) - render(p, Ct - dC)))
        elif m == "size2":
            dI = torch.eye(2, device=dev, dtype=dt) * h_c
            out.append(render(p, Ct + dI) - 2.0 * base + render(p, Ct - dI))
        else:
            raise ValueError(f"unknown shape mode {m}")
    return base, out


def normal_eq_shape_modes(
    atoms,
    exp,
    trans_nl: torch.Tensor,
    *,
    kind: str,
    device: str,
    modes: tuple[str, ...] = ("shift", "cov", "size2"),
    group: str = "",
    tile: int = 128,
    columns_frac: float = 0.5,
    leak_tol: float | None = None,
) -> Any:
    """Background-profiled normal equations of one exposure with each atom's shape modes profiled for this
    exposure alone (`G`, `b`, whitened factor, free-flux chi2 and dof), and the raw blocks in `nuisance`.

    With `modes=()` it is `normal_eq_torch` computed from the atoms' supports (the parity test). A column
    with more than `leak_tol` (relative to its atom's flux column energy, as if the atom were inside the
    cutout, `_centred_energy`) of its energy outside its support fails closed. The default, 1e-6, sits above
    the renderer's own accuracy on coarse pyramid levels, whose spectral embedding rings at ~1e-4 of the
    column's amplitude outside the support (energy up to 4.4e-8 for a 0.25" atom under a sharp HST ACS PSF;
    real B1, 16 Dec, stopped on 1.8e-9 against the former 1e-9), and four decades below the ghost and wrap
    leaks the check exists for (5e-2 to 0.75 in v5 and v5.2)."""
    from candidate_b_freeform import FreeFormFFTF6
    from learned_rest_frame import NuisanceBlock
    from spherex_joint_operator import ExposureNormalEq
    from stage1_solver import _atoms_to_detector

    K = n_shape_modes(tuple(modes))
    K1 = K + 1
    H, W = exp.y.shape
    N = atoms.n_atoms
    op = exp.f6_op or FreeFormFFTF6(exp.basis, H, W, device=device)
    exp.f6_op = op
    dev = op.device
    f64 = torch.float64
    if leak_tol is None:
        leak_tol = 1e-6
    p_xy, C_det, J_det, f_fac = _atoms_to_detector(atoms, exp, 0.0)

    # supports: the render with the largest covariance a mode uses (C + 2 h I), one pixel more for shifts
    boxes = np.zeros((N, 4), np.int64)  # y0, y1, x0, x1 (clipped, half-open)
    for n in range(N):
        Cn = torch.as_tensor(C_det[n], device=dev, dtype=op.dtype)
        h_c = 0.25 * _placement_variance(op, Cn)
        r = (
            _support_half_native(
                op, Cn + 2.0 * h_c * torch.eye(2, device=dev, dtype=op.dtype)
            )
            + 1
        )
        cx, cy = int(round(float(p_xy[n, 0]))), int(round(float(p_xy[n, 1])))
        boxes[n] = (
            max(cy - r, 0),
            min(cy + r + 1, H),
            max(cx - r, 0),
            min(cx + r + 1, W),
        )
    sizes = (boxes[:, 1] - boxes[:, 0]).clip(min=0) * (boxes[:, 3] - boxes[:, 2]).clip(
        min=0
    )
    elem = torch.finfo(op.dtype).bits // 8
    store = dev
    if dev.type == "cuda":
        free, _ = torch.cuda.mem_get_info(dev)
        if float(sizes.sum()) * K1 * elem > columns_frac * free:
            store = torch.device("cpu")

    crops: list[torch.Tensor] = []
    leak_max = 0.0
    with torch.no_grad():
        for n in range(N):
            base, mcols = atom_mode_columns(
                op, p_xy[n], C_det[n], float(f_fac[n]), tuple(modes)
            )
            y0, y1, x0, x1 = (int(v) for v in boxes[n])
            stack = torch.stack([base] + mcols)  # (K1, H, W)
            tot = (stack.to(f64) ** 2).sum((1, 2))
            crop = stack[:, y0:y1, x0:x1]
            inside = (crop.to(f64) ** 2).sum((1, 2))
            # energy on the cutout outside the (clipped) support, relative to the flux column's: renderer
            # round-off only (a mode is a difference of renders, so its own energy is no scale for it). The
            # scale is the column's energy as if the atom lay inside the cutout: an atom just outside it (in
            # the renderer's padding) keeps only round-off tails on the cutout, which are no scale either
            # (real v5.2, 15 Dec: 5e-2 "leak" of such tails stopped the run)
            scale = max(float(tot[0]), _centred_energy(op, C_det[n], float(f_fac[n])))
            leak = float(((tot - inside).clamp(min=0.0) / max(scale, 1e-300)).max())
            leak_max = max(leak_max, leak)
            if leak > leak_tol:
                raise ValueError(
                    f"{exp.name}: atom {n} has {leak:.2e} of its render energy outside its support"
                )
            crops.append(crop.to(store).contiguous())

        valid = torch.as_tensor(np.asarray(exp.mask, bool), device=dev)
        var = torch.as_tensor(np.asarray(exp.var0, np.float64), device=dev)
        w_img = torch.where(valid, 1.0 / var.clamp(min=1e-30), torch.zeros_like(var))
        y_img = torch.as_tensor(np.asarray(exp.y, np.float64), device=dev)
        y_img = torch.where(valid, y_img, torch.zeros_like(y_img))

        n_col = N * K1
        G = torch.zeros((n_col, n_col), dtype=f64, device=dev)
        b = torch.zeros((n_col,), dtype=f64, device=dev)
        mw = torch.zeros((n_col,), dtype=f64, device=dev)
        # column of atom n, mode k: n (k = 0, the flux column) or N + n K + k - 1
        kk = torch.arange(K1, device=dev)
        for ty0 in range(0, H, tile):
            ty1 = min(ty0 + tile, H)
            for tx0 in range(0, W, tile):
                tx1 = min(tx0 + tile, W)
                hit = np.nonzero(
                    (boxes[:, 0] < ty1)
                    & (boxes[:, 1] > ty0)
                    & (boxes[:, 2] < tx1)
                    & (boxes[:, 3] > tx0)
                )[0]
                if hit.size == 0:
                    continue
                wt = w_img[ty0:ty1, tx0:tx1].reshape(-1)
                if float(wt.sum()) <= 0.0:
                    continue
                B = torch.zeros(
                    (hit.size, K1, ty1 - ty0, tx1 - tx0), dtype=f64, device=dev
                )
                for i, n in enumerate(hit):
                    y0, y1, x0, x1 = (int(v) for v in boxes[n])
                    oy0, oy1 = max(y0, ty0), min(y1, ty1)
                    ox0, ox1 = max(x0, tx0), min(x1, tx1)
                    B[i, :, oy0 - ty0 : oy1 - ty0, ox0 - tx0 : ox1 - tx0] = crops[n][
                        :, oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0
                    ].to(dev, f64)
                B = B.reshape(hit.size * K1, -1)
                yt = y_img[ty0:ty1, tx0:tx1].reshape(-1)
                Bw = B * wt[None, :]
                hn = torch.as_tensor(hit, device=dev)[:, None]
                cols = torch.where(
                    kk[None, :] == 0, hn, N + hn * K + kk[None, :] - 1
                ).reshape(-1)
                G[cols[:, None], cols[None, :]] += Bw @ B.T
                b[cols] += Bw @ yt
                mw[cols] += Bw.sum(1)
        ws = float(w_img.sum())
        wy = float((w_img * y_img).sum())
        yWy = float((w_img * y_img * y_img).sum())
        bg = bool(exp.bg_free) and ws > 1e-30
        if bg:
            G -= torch.outer(mw, mw) / ws
            b -= mw * (wy / ws)
            yWy -= wy * wy / ws
    G = 0.5 * (G + G.T)
    Gn = G.cpu().numpy()
    bn = b.cpu().numpy()
    nb = NuisanceBlock(
        G_ff=Gn[:N, :N].copy(),
        b_f=bn[:N].copy(),
        G_fd=Gn[:N, N:].copy(),
        G_dd=Gn[N:, N:].copy(),
        b_d=bn[N:].copy(),
        yWy=yWy,
        n_pix=int(valid.sum()),
        n_bg=int(bg),
    )
    Gp, bp, chi2, dof = nb.profile()
    ev, U = np.linalg.eigh(Gp)
    ev_max = float(ev.max()) if ev.size else 0.0
    if ev_max > 1e-24:
        keep = ev > 1e-12 * ev_max
        sq = np.sqrt(ev[keep])
        L_fac = sq[:, None] * U[:, keep].T
        y_tgt = (U[:, keep].T @ bp) / sq
    else:
        L_fac = np.zeros((0, N))
        y_tgt = np.zeros((0,))
    eq = ExposureNormalEq(
        name=exp.name,
        kind=kind,
        G=Gp,
        b=bp,
        trans_nl=trans_nl,
        L_factor=L_fac,
        y_target=y_tgt,
        chi2_free=chi2,
        dof_free=dof,
        group=group,
        nuisance=nb,
    )
    eq.support_leak_max = leak_max  # type: ignore[attr-defined]
    v_all = np.array(
        [
            _placement_variance(op, torch.as_tensor(C_det[n], dtype=op.dtype))
            for n in range(N)
        ]
    )
    # what a Gauss-Newton shape step needs to turn mode amplitudes into position and covariance changes
    eq.shape_frame = {  # type: ignore[attr-defined]
        "modes": tuple(modes),
        "h_p": 0.25 * np.sqrt(v_all),
        "h_c": 0.25 * v_all,
        "J": np.asarray(J_det, np.float64),
    }
    return eq


def gauss_newton_shapes(
    atoms,
    eqs: list[Any],
    *,
    snr_min: float = 10.0,
    max_shift_px: float = 0.5,
    max_cov_step: float = 1.5,
    step_scale: float = 1.0,
) -> tuple[Any, dict[str, float]]:
    """One Gauss-Newton step of every atom's shape in one filter: `eqs` are the filter's exposures built by
    `normal_eq_shape_modes` for `atoms` (same modes). Their blocks are summed (amplitudes shared, as in
    `learned_rest_frame.profile_nuisance`) and solved jointly with the fluxes; a mode amplitude over its
    atom's flux, times the mode's step, is the change of that parameter (shift: detector position; cov:
    detector covariance; size2 stays a nuisance). Returns the atoms with these changes mapped back to the
    sky frame through the first exposure's Jacobian, and a summary.

    Template-free: the scene model's own fit of each atom's shape in this filter, so the modes are next
    taken about the fitted shape, not about the shape fitted to other filters (a first-order expansion
    breaks down for the large colour gradients of the MIRI and short NIRCam bands). Only atoms whose free
    flux has SNR > `snr_min` move; a step moves an atom by at most `max_shift_px` and its covariance by at
    most `max_cov_step` times its placement variance (spectral norm), and covariances stay positive
    semi-definite. Point atoms (C = 0) only move. `step_scale` < 1 shortens the step (backtracking)."""
    if not eqs:
        raise ValueError("no exposures")
    fr = eqs[0].shape_frame
    modes = fr["modes"]
    if any(e.shape_frame["modes"] != modes for e in eqs):
        raise ValueError("exposures with different shape modes")
    K = n_shape_modes(modes)
    N = atoms.n_atoms
    nb = eqs[0].nuisance
    for e in eqs[1:]:
        nb = nb + e.nuisance
    flux, amp = nb.solve()
    G, _, _, _ = nb.profile()
    ev, U = np.linalg.eigh(G)
    okv = ev > 1e-12 * max(float(ev.max()), 1e-300)
    var_f = ((U[:, okv] ** 2) / ev[okv][None, :]).sum(1)
    sig_f = np.sqrt(np.maximum(var_f, 1e-300))
    move = flux > snr_min * sig_f
    A = amp.reshape(N, K) if K else np.zeros((N, 0))
    inv_f = np.where(move, 1.0 / np.where(move, flux, 1.0), 0.0)
    h_p, h_c = fr["h_p"], fr["h_c"]
    dp = np.zeros((N, 2))
    dC = np.zeros((N, 2, 2))
    k = 0
    for m in modes:
        if m == "shift":
            dp[:, 0] = A[:, k] * h_p * inv_f
            dp[:, 1] = A[:, k + 1] * h_p * inv_f
        elif m == "cov":
            c00 = A[:, k] * h_c * inv_f
            c11 = A[:, k + 1] * h_c * inv_f
            c01 = A[:, k + 2] * h_c * inv_f
            dC = np.stack([np.stack([c00, c01], -1), np.stack([c01, c11], -1)], -2)
        k += SHAPE_MODES[m]
    shift = np.linalg.norm(dp, axis=1)
    dp *= np.minimum(1.0, max_shift_px / np.maximum(shift, 1e-300))[:, None]
    v = 4.0 * h_c  # placement variance
    cnorm = np.abs(np.linalg.eigvalsh(dC)).max(-1) if N else np.zeros(0)
    dC *= np.minimum(1.0, max_cov_step * v / np.maximum(cnorm, 1e-300))[:, None, None]
    dp *= step_scale
    dC *= step_scale
    Jinv = np.linalg.inv(fr["J"])
    out = atoms.copy()
    out.pos_sky = atoms.pos_sky + np.einsum("nij,nj->ni", Jinv, dp)
    dC_sky = np.einsum("nij,njk,nlk->nil", Jinv, dC, Jinv)
    ext = ~np.asarray(atoms.is_point, bool)
    C_new = atoms.cov_sky.copy()
    C_new[ext] = atoms.cov_sky[ext] + dC_sky[ext]
    w, V = np.linalg.eigh(0.5 * (C_new + np.swapaxes(C_new, 1, 2)))
    C_new = np.einsum("nij,nj,nkj->nik", V, np.maximum(w, 0.0), V)
    C_new[~ext] = atoms.cov_sky[~ext]
    out.cov_sky = C_new
    rel = cnorm / np.maximum(v, 1e-300)
    info = {
        "n_moved": int(move.sum()),
        "median_shift_px": float(np.median(shift[move])) if move.any() else 0.0,
        "median_cov_step": float(np.median(rel[move])) if move.any() else 0.0,
        "max_cov_step": float(rel[move].max()) if move.any() else 0.0,
    }
    return out, info
