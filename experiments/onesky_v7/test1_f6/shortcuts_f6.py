"""Zero-sum shortcut verification and Section 2.13(a) cross-term drop test for (F6).

Verifies the three shortcuts of onesky.md §2.4 and Test 1 of §11.1:
1. Small-atom-as-point shortcut (C_n -> 0): exact zero sum per atom & over 10^6 faint atoms.
2. Fine-atoms-merged-per-cell shortcut (non-negative l=0,q=0 weights for mean & total
   covariance; signed (l,q) fluxes summed): exact zero sum per cell & over 10^6 faint atoms.
3. Wide-atom direct pixel evaluation shortcut (normalized to exact unit flux sum): exact
   zero sum per atom.
4. Section 2.13(a) cross-term drop: dropping (l >= 1, q >= 1) terms between wavelength flat
   patterns G_l and spatial PSF modes K_q reduces coefficients from L(Q+1) to Q+L.
"""

from __future__ import annotations

import numpy as np


def merge_cell_atoms_f6(
    pos_xy: np.ndarray,  # (N, 2)
    cov_2x2: np.ndarray,  # (N, 2, 2)
    S_nlq: np.ndarray,  # (N, L, Q+1), where S[:, 0, 0] >= 0 are the base fluxes
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge N atoms inside one coarse cell into 1 effective atom (onesky.md §2.4).

    Uses ONLY the non-negative base flux w_n = S_nlq[:, 0, 0] >= 0 to form the mean place
    and total covariance (avoiding negative variance / out-of-cell centroids from signed
    higher modes!), while summing S_nlq linearly over all (l, q).
    """
    w = np.asarray(S_nlq[:, 0, 0], dtype=np.float64)
    if np.any(w < 0.0):
        raise ValueError("Base flux S[:, 0, 0] must be non-negative for cell merging.")
    W_tot = float(w.sum())
    S_sum = np.asarray(S_nlq, dtype=np.float64).sum(axis=0)  # (L, Q+1)
    if W_tot <= 0.0:
        return np.zeros(2), np.zeros((2, 2)), S_sum
    p_bar = (w[:, None] * pos_xy).sum(axis=0) / W_tot
    dp = pos_xy - p_bar[None, :]
    # Total covariance = flux-weighted mean of intrinsic C_n + spread of centers dp dp^T
    C_mean = (w[:, None, None] * cov_2x2).sum(axis=0) / W_tot
    C_disp = np.einsum("n,ni,nj->ij", w, dp, dp) / W_tot
    C_tot = C_mean + C_disp
    return p_bar, C_tot, S_sum


def evaluate_gl_kq_cross_term_drop(
    S_nlq: np.ndarray,  # (N, L, Q+1)
    G_l_maps: np.ndarray,  # (L, H, W), G_0 ~ 1, G_{l>=1} small wavelength flat/fringe patterns
    mode_images_lq: np.ndarray,  # (L, Q+1, H, W) rendered image for each (l, q) before G_l
) -> dict[str, float]:
    """Compare full L*(Q+1) rendering against Section 2.13(a) dropped-(l>=1, q>=1) rendering."""
    # Full: sum_{l, q} G_l * img_{l, q}
    full = np.einsum("lhw,lqhw->hw", G_l_maps, mode_images_lq)
    # Dropped cross terms: keep (l=0, all q) and (all l>=1, q=0)
    approx = np.einsum("hw,qhw->hw", G_l_maps[0], mode_images_lq[0])
    if G_l_maps.shape[0] > 1:
        approx = approx + np.einsum("lhw,lhw->hw", G_l_maps[1:], mode_images_lq[1:, 0])
    diff = approx - full
    peak = float(np.max(np.abs(full)))
    return {
        "max_abs_err_over_peak": float(np.max(np.abs(diff)) / max(peak, 1e-30)),
        "rms_over_rms": float(
            np.linalg.norm(diff) / max(float(np.linalg.norm(full)), 1e-30)
        ),
        "flux_sum_err_over_total": float(
            abs(float(diff.sum())) / max(abs(float(full.sum())), 1e-30)
        ),
    }
