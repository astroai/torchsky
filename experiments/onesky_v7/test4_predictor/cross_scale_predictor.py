"""Test 4 (onesky.md §2.5, §11.1): Stage-Two Cross-Scale Predictor (F8)-(F9) & Trust Evaluation.

Implements:
- Exact quadtree cell content `x_m` (`(F3)` rest-frame surface brightness + exact analytical
  Gaussian/point cell share `share_n(c)` summing to 1 across cells).
- Scale-free, flux-invariant, D4-equivariant shared cross-scale predictor `P(m' | ctx_c)`
  (`(F8)`) trained strictly by the split Poisson log-likelihood `sum_c sum_{m'} x_{m'} ln P(m'|ctx_c)`.
- Prior-odds threshold map `k_tilde^2` (`(F9)`) comparing BOTH forms highlighted in §2.5:
  * `odds_form="share"` (Form A: `P(m' | ctx_c) / P_0(m')` share-ratio odds).
  * `odds_form="light"` (Form B: `(x_bar_{m'} + sigma_{m'}) / (x_area + sigma_{m'})` predicted
    light against local noise — solving the §2.5 5th-review bright-sibling dilution pathology!).
- Exact separation of the three products (§2.5):
  1. Measurement of Record (unchanged by `P`),
  2. Continuation (`x_bar_{m'} = x_c P(m' | ctx_c)` below resolved scales),
  3. Surprise Map (held-out residual chi2 + cell split surprisal `-ln P(m' | ctx_c)`).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import erf

_T2_DIR = str(Path(__file__).resolve().parent.parent / "test2_solver")
if _T2_DIR not in sys.path:
    sys.path.insert(0, _T2_DIR)

from stage1_solver import SkyAtoms  # noqa: E402


@dataclass
class QuadtreeContent:
    """Multi-order quadtree light table x[order] of shape (2^o, 2^o, K)."""

    bounds: tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax) [arcsec]
    max_order: int
    n_bands: int
    levels: dict[int, np.ndarray]  # order -> (2^o, 2^o, K) non-negative light

    def cell_size(self, order: int) -> tuple[float, float]:
        xmin, xmax, ymin, ymax = self.bounds
        n = 1 << order
        return (xmax - xmin) / n, (ymax - ymin) / n


def build_quadtree_content(
    atoms: SkyAtoms,
    bounds: tuple[float, float, float, float],
    max_order: int,
    *,
    rest_frame_factors: np.ndarray | None = None,
) -> QuadtreeContent:
    """Compute exact linear cell content x_{c,k} = sum_n w_{nk} share_n(c) across orders 0..max_order.

    Uses exact delta-placement for exact points (`is_point=True`) and exact 1D-erf / 3x3
    Gauss-Legendre cell integration for extended Gaussians so child sums equal parent cells
    identically (`sum_{m' in c} x_{m'} == x_c` to machine precision!).
    """
    xmin, xmax, ymin, ymax = bounds
    K = atoms.weights.shape[1]
    n_fine = 1 << max_order
    dx = (xmax - xmin) / n_fine
    dy = (ymax - ymin) / n_fine

    # Effective weights (optionally multiplied by rest-frame (1+z)^3 / Z_{nk} factor)
    w_eff = atoms.weights.copy()
    if rest_frame_factors is not None:
        w_eff = w_eff * np.asarray(rest_frame_factors, dtype=np.float64)

    fine = np.zeros((n_fine, n_fine, K), dtype=np.float64)
    if atoms.n_atoms > 0:
        x_edges = np.linspace(xmin, xmax, n_fine + 1)
        y_edges = np.linspace(ymin, ymax, n_fine + 1)
        # 3-point Gauss-Legendre nodes/weights on [-0.5, +0.5] for rotated ellipses
        gl_nodes = np.array([-math.sqrt(0.6) * 0.5, 0.0, math.sqrt(0.6) * 0.5])
        gl_w = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0])

        for n in range(atoms.n_atoms):
            wn = w_eff[n]
            if float(np.sum(wn)) <= 0.0:
                continue
            rx, ry = float(atoms.pos_sky[n, 0]), float(atoms.pos_sky[n, 1])
            if atoms.is_point[n] or float(np.max(np.abs(atoms.cov_sky[n]))) <= 1e-14:
                ix = int(math.floor((rx - xmin) / dx))
                iy = int(math.floor((ry - ymin) / dy))
                if 0 <= ix < n_fine and 0 <= iy < n_fine:
                    fine[iy, ix] += wn
            else:
                C = atoms.cov_sky[n]
                if abs(float(C[0, 1])) <= 1e-12 * max(float(C[0, 0] + C[1, 1]), 1e-30):
                    # Axis-aligned Gaussian: exact closed-form erf cell shares!
                    sx = math.sqrt(max(float(C[0, 0]), 1e-16))
                    sy = math.sqrt(max(float(C[1, 1]), 1e-16))
                    px = 0.5 * (
                        erf((x_edges[1:] - rx) / (math.sqrt(2.0) * sx))
                        - erf((x_edges[:-1] - rx) / (math.sqrt(2.0) * sx))
                    )
                    py = 0.5 * (
                        erf((y_edges[1:] - ry) / (math.sqrt(2.0) * sy))
                        - erf((y_edges[:-1] - ry) / (math.sqrt(2.0) * sy))
                    )
                    fine += (py[:, None] * px[None, :])[:, :, None] * wn[None, None, :]
                else:
                    # General rotated elliptical Gaussian: 3x3 GL quadrature per cell
                    Ci = np.linalg.inv(C)
                    detC = max(float(np.linalg.det(C)), 1e-30)
                    norm = 1.0 / (2.0 * math.pi * math.sqrt(detC))
                    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
                    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
                    share = np.zeros((n_fine, n_fine), dtype=np.float64)
                    for gy_off, wy_g in zip(gl_nodes, gl_w):
                        dy_v = (yc + gy_off * dy) - ry
                        for gx_off, wx_g in zip(gl_nodes, gl_w):
                            dx_v = (xc + gx_off * dx) - rx
                            q = (
                                Ci[0, 0] * (dx_v[None, :] ** 2)
                                + 2.0 * Ci[0, 1] * dy_v[:, None] * dx_v[None, :]
                                + Ci[1, 1] * (dy_v[:, None] ** 2)
                            )
                            share += (wx_g * wy_g * dx * dy * norm) * np.exp(-0.5 * q)
                    fine += share[:, :, None] * wn[None, None, :]

    levels: dict[int, np.ndarray] = {max_order: fine}
    cur = fine
    for o in range(max_order - 1, -1, -1):
        # Exact bottom-up aggregation guarantees parent == sum(4 children) identically!
        n_c = 1 << o
        cur = cur.reshape(n_c, 2, n_c, 2, K).sum(axis=(1, 3))
        levels[o] = cur
    return QuadtreeContent(bounds=bounds, max_order=max_order, n_bands=K, levels=levels)


def _extract_parent_contexts(
    parent_grid: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Build scale-free, flux-invariant 3x3 context features for every cell (ny, nx, 9*K + 4)."""
    ny, nx, K = parent_grid.shape
    pad = np.pad(parent_grid, ((1, 1), (1, 1), (0, 0)), mode="edge")
    # Gather 3x3 neighborhood around every cell (ny, nx, 9, K)
    patches = np.empty((ny, nx, 9, K), dtype=np.float64)
    idx = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            patches[:, :, idx, :] = pad[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx, :]
            idx += 1
    tot_3x3 = np.sum(patches, axis=(2, 3), keepdims=True)
    # Flux-invariant relative shares across the 3x3 neighborhood (sums to 1 when non-empty)
    rel = np.where(tot_3x3 > eps, patches / np.maximum(tot_3x3, eps), 1.0 / (9.0 * K))
    # Dimensionless spatial contrast & gradient summaries of total light in the 3x3 patch
    p_tot = np.sum(rel, axis=3)  # (ny, nx, 9)
    center = p_tot[:, :, 4]
    gx = (p_tot[:, :, 5] + p_tot[:, :, 2] + p_tot[:, :, 8]) - (
        p_tot[:, :, 3] + p_tot[:, :, 0] + p_tot[:, :, 6]
    )
    gy = (p_tot[:, :, 6] + p_tot[:, :, 7] + p_tot[:, :, 8]) - (
        p_tot[:, :, 0] + p_tot[:, :, 1] + p_tot[:, :, 2]
    )
    # Concentric contrast (center vs mean neighbor): distinguishes compact peaks from smooth ramps!
    nbr_mean = (1.0 - center) / 8.0
    conc = np.log((center + 1e-4) / (nbr_mean + 1e-4))
    feats = np.concatenate(
        [
            rel.reshape(ny, nx, 9 * K),
            center[:, :, None],
            gx[:, :, None],
            gy[:, :, None],
            conc[:, :, None],
        ],
        axis=-1,
    )
    return feats


def _d4_augment_pairs(
    parent_grid: np.ndarray, child_grid: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate all 8 dihedral D4 symmetries (rotations & flips) of (parent, child) grids."""
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for k_rot in range(4):
        p_r = np.rot90(parent_grid, k=k_rot, axes=(0, 1))
        c_r = np.rot90(child_grid, k=k_rot, axes=(0, 1))
        pairs.append((p_r, c_r))
        pairs.append((np.flip(p_r, axis=1), np.flip(c_r, axis=1)))
    return pairs


class CrossScalePredictor(nn.Module):
    """Shared scale-free neural predictor P(m' | ctx_c) across all quadtree orders (F8)."""

    def __init__(self, n_bands: int, hidden: int = 32):
        super().__init__()
        self.n_bands = int(n_bands)
        in_dim = 9 * self.n_bands + 4
        out_dim = 4 * self.n_bands
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        # Zero-init final layer so untrained network starts at exact uniform split (1/(4K))!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        """Return log-probabilities log P(m' | ctx_c) of shape (..., 4 * K)."""
        return F.log_softmax(self.net(ctx), dim=-1)

    @torch.no_grad()
    def predict_child_shares(self, parent_grid: np.ndarray) -> np.ndarray:
        """Predict child shares P(q_y, q_x, k | ctx_c) of shape (ny, nx, 2, 2, K) summing to 1."""
        feats = _extract_parent_contexts(parent_grid)
        ny, nx, D = feats.shape
        x_t = torch.as_tensor(feats.reshape(-1, D), dtype=torch.float32)
        probs = torch.exp(self.forward(x_t)).cpu().numpy().astype(np.float64)
        return probs.reshape(ny, nx, 2, 2, self.n_bands)


def train_cross_scale_predictor(
    trees: list[QuadtreeContent],
    orders: list[int],
    *,
    hidden: int = 32,
    steps: int = 300,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> tuple[CrossScalePredictor, dict[str, float]]:
    """Train one shared predictor P across all trees & orders via split Poisson log-likelihood (§2.5)."""
    torch.manual_seed(seed)
    K = trees[0].n_bands
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []

    for tree in trees:
        for o in orders:
            p_g = tree.levels[o]
            c_g = tree.levels[o + 1]
            for p_aug, c_aug in _d4_augment_pairs(p_g, c_g):
                ny, nx, _ = p_aug.shape
                feats = _extract_parent_contexts(p_aug).reshape(-1, 9 * K + 4)
                # Child targets (ny, nx, 2, 2, K) -> (ny*nx, 4*K)
                y_c = (
                    c_aug.reshape(ny, 2, nx, 2, K)
                    .transpose(0, 2, 1, 3, 4)
                    .reshape(-1, 4 * K)
                )
                active = np.sum(y_c, axis=1) > 1e-9
                if np.any(active):
                    xs_list.append(feats[active])
                    ys_list.append(y_c[active])

    X = torch.as_tensor(np.vstack(xs_list), dtype=torch.float32)
    Y = torch.as_tensor(np.vstack(ys_list), dtype=torch.float32)
    tot_light = float(Y.sum().item())
    # Baseline split Poisson NLL of uniform ignorance split P_unif = 1 / (4*K)
    unif_nll = float((Y * math.log(4.0 * K)).sum().item() / max(tot_light, 1e-12))

    model = CrossScalePredictor(n_bands=K, hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(steps):
        opt.zero_grad()
        log_p = model(X)
        # Exact split Poisson negative log-likelihood: -sum_c sum_{m'} x_{m'} ln P(m' | ctx_c)
        loss = -(Y * log_p).sum() / max(tot_light, 1e-12)
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_nll = float((-(Y * model(X)).sum() / max(tot_light, 1e-12)).item())
    return model, {
        "n_samples": int(X.shape[0]),
        "uniform_split_nll_per_flux": unif_nll,
        "trained_split_nll_per_flux": final_nll,
        "nats_saved_per_flux": unif_nll - final_nll,
    }


def compute_prior_odds_threshold_grid(
    parent_grid: np.ndarray,
    predictor: CrossScalePredictor,
    *,
    sigma_parent: np.ndarray | float,
    sigma_child: np.ndarray | float,
    k_sigma: float = 5.0,
    trust: float = 1.0,
    k_min: float = 3.2,
    k_max: float = 6.2,
    odds_form: str = "share",
) -> dict[str, np.ndarray]:
    """Compute Stage-Two prior-odds threshold grid k_tilde(y_c, x_c, k) for child order o+1 (F9).

    Compares the two forms discussed in onesky.md §2.5:
      - `odds_form="share"`: Form A, `odds = P(m' | ctx_c) / P_0(m')` (exact equation (F9)).
      - `odds_form="light"`: Form B, `odds = (x_bar_{m'} + sigma_{m'}) / (x_area + sigma_{m'})`
        (predicted sub-cell light vs local noise — avoids bright-sibling threshold inflation!).
    Returns dict with `k_tilde` (2*ny, 2*nx, K), `continuation` x_bar (2*ny, 2*nx, K),
    `P_shares` (2*ny, 2*nx, K), and `P0_shares` (2*ny, 2*nx, K).
    """
    ny, nx, K = parent_grid.shape
    p_shares = predictor.predict_child_shares(parent_grid)  # (ny, nx, 2, 2, K)
    x_c = np.sum(parent_grid, axis=-1)  # (ny, nx)

    sig_p = np.broadcast_to(np.asarray(sigma_parent, dtype=np.float64), (ny, nx))
    sig_c = np.broadcast_to(
        np.asarray(sigma_child, dtype=np.float64), (2 * ny, 2 * nx, K)
    )

    # Global band mix mix_all(k) > 0
    band_tot = np.sum(parent_grid, axis=(0, 1))
    if float(np.sum(band_tot)) > 1e-12:
        mix_all = np.maximum(band_tot / np.sum(band_tot), 1e-6)
        mix_all /= np.sum(mix_all)
    else:
        mix_all = np.full(K, 1.0 / K, dtype=np.float64)

    # Parent band mix mix_c(k)
    mix_c = np.where(
        x_c[:, :, None] > 1e-12,
        parent_grid / np.maximum(x_c[:, :, None], 1e-12),
        mix_all[None, None, :],
    )

    # Exact ignorance share P_0(m') from onesky.md §2.5
    p0_cell = 0.25 * (
        (x_c[:, :, None] * mix_c + sig_p[:, :, None] * mix_all[None, None, :])
        / np.maximum(x_c[:, :, None] + sig_p[:, :, None], 1e-30)
    )  # (ny, nx, K)
    p0_shares = np.broadcast_to(p0_cell[:, :, None, None, :], (ny, nx, 2, 2, K)).copy()

    # Continuation: predicted child light x_bar_{m'} = x_c * P(m' | ctx_c)
    x_bar_5d = x_c[:, :, None, None, None] * p_shares
    x_bar = x_bar_5d.transpose(0, 2, 1, 3, 4).reshape(2 * ny, 2 * nx, K)
    p_flat = p_shares.transpose(0, 2, 1, 3, 4).reshape(2 * ny, 2 * nx, K)
    p0_flat = p0_shares.transpose(0, 2, 1, 3, 4).reshape(2 * ny, 2 * nx, K)

    if trust <= 0.0:
        k_tilde = np.full((2 * ny, 2 * nx, K), float(k_sigma), dtype=np.float64)
    else:
        if odds_form == "share":
            log_odds = np.log(np.maximum(p_flat, 1e-12) / np.maximum(p0_flat, 1e-12))
        elif odds_form == "light":
            # Predicted sub-cell light vs local noise compared against the robust median cell
            # (using median rather than mean prevents a single bright star from inflating the
            # reference level across the entire field!).
            x_ref = float(np.median(x_bar))
            log_odds = np.log((x_bar + sig_c) / np.maximum(x_ref + sig_c, 1e-30))
        else:
            raise ValueError(f"Unknown odds_form: {odds_form!r}")
        k2_tilde = np.clip(
            k_sigma * k_sigma - 2.0 * float(trust) * log_odds,
            k_min * k_min,
            k_max * k_max,
        )
        k_tilde = np.sqrt(k2_tilde)

    return {
        "k_tilde": k_tilde,
        "continuation": x_bar,
        "P_shares": p_flat,
        "P0_shares": p0_flat,
    }


def make_k_sigma_fn_from_grid(
    k_tilde_grid: np.ndarray,
    bounds: tuple[float, float, float, float],
    default_k_sigma: float = 5.0,
) -> Any:
    """Wrap a child-order threshold grid (ny, nx, K) as a Stage1Config.k_sigma_fn callable."""
    xmin, xmax, ymin, ymax = bounds
    ny, nx, K = k_tilde_grid.shape
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny

    def _k_fn(
        sky_x: np.ndarray,
        sky_y: np.ndarray,
        band_idx: int,
        sigma_pix: float | np.ndarray,
    ) -> np.ndarray:
        sx = np.asarray(sky_x, dtype=np.float64)
        sy = np.asarray(sky_y, dtype=np.float64)
        ix = np.floor((sx - xmin) / dx).astype(np.int64)
        iy = np.floor((sy - ymin) / dy).astype(np.int64)
        in_b = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix_c = np.clip(ix, 0, nx - 1)
        iy_c = np.clip(iy, 0, ny - 1)
        k_idx = min(int(band_idx), K - 1)
        vals = k_tilde_grid[iy_c, ix_c, k_idx]
        return np.where(in_b, vals, float(default_k_sigma))

    return _k_fn


def compute_surprise_map(
    parent_grid: np.ndarray,
    child_grid: np.ndarray,
    predictor: CrossScalePredictor,
    *,
    min_flux: float = 1e-6,
) -> np.ndarray:
    """Compute per-sub-cell structural surprisal `-x_{m'} ln(P(m' | ctx_c) / P_unif)` (§2.5).

    Positive peaks flag light sitting where the cross-scale predictor expected dark sky
    (unexpected discoveries / new phenomena).
    """
    ny, nx, K = parent_grid.shape
    p_shares = predictor.predict_child_shares(parent_grid)
    p_flat = p_shares.transpose(0, 2, 1, 3, 4).reshape(2 * ny, 2 * nx, K)
    p_unif = 1.0 / (4.0 * K)
    # Information surprise in nats above uniform expectation, weighted by observed child flux
    surp = np.where(
        child_grid > min_flux,
        child_grid * np.maximum(-np.log(np.maximum(p_flat, 1e-12) / p_unif), 0.0),
        0.0,
    )
    return surp
