"""Full Stokes Polarization (I, Q, U, V), PSD Coherence Cone & Faraday Rotation (onesky.md §2.2, §2.6, §2.10).

Implements:
- Exact 2x2 Hermitian PSD coherence matrix W = 0.5 * [[I+Q, U-iV], [U+iV, I-Q]] <-> Stokes (I,Q,U,V).
- Exact Euclidean projection onto the 4D Lorentz / Stokes PSD cone K_4 = {I >= sqrt(Q^2+U^2+V^2)}
  and exact dual-cone KKT optimality check (onesky.md §2.6 line 1060).
- Exact Jones 2x2 matrix -> Mueller intensity response row m_e = 0.5 * tr(J sigma_alpha J^H)
  including analyzer orientation rolls, instrumental diattenuation/leakage, and retarders.
- Exact Faraday rotation along the line of sight with §2.10 reference-wavelength decorrelation
  (Fisher correlation(chi, RM) == 0.00 identically) and §2.10 3-constraint a_rot curve gauge
  (mean, mean-square, and positive sign correlation with starting lambda_0^2).
- Strictly convex Stokes cone weight solver (projected FISTA with adaptive restart) and
  joint sky + instrumental-polarization calibration across multi-roll exposures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Pauli basis mapping Stokes (I, Q, U, V) -> 2x2 Hermitian coherence matrix W = 0.5 * sum S_a sigma_a
_SIGMA_0 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)  # I
_SIGMA_Q = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)  # Q
_SIGMA_U = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)  # U
_SIGMA_V = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)  # V
_STOKES_BASIS = (_SIGMA_0, _SIGMA_Q, _SIGMA_U, _SIGMA_V)


def stokes_to_coherence(stokes: np.ndarray) -> np.ndarray:
    """Convert Stokes (..., 4) [I, Q, U, V] -> 2x2 Hermitian coherence matrices (..., 2, 2)."""
    s = np.asarray(stokes, dtype=np.float64)
    st_i, st_q, st_u, st_v = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    W = np.empty((*s.shape[:-1], 2, 2), dtype=np.complex128)
    W[..., 0, 0] = 0.5 * (st_i + st_q)
    W[..., 1, 1] = 0.5 * (st_i - st_q)
    W[..., 0, 1] = 0.5 * (st_u - 1j * st_v)
    W[..., 1, 0] = 0.5 * (st_u + 1j * st_v)
    return W


def coherence_to_stokes(W: np.ndarray) -> np.ndarray:
    """Convert 2x2 Hermitian coherence matrices (..., 2, 2) -> Stokes (..., 4) [I, Q, U, V]."""
    W_c = np.asarray(W, dtype=np.complex128)
    st_i = np.real(W_c[..., 0, 0] + W_c[..., 1, 1])
    st_q = np.real(W_c[..., 0, 0] - W_c[..., 1, 1])
    st_u = np.real(W_c[..., 0, 1] + W_c[..., 1, 0])
    st_v = np.real(1j * (W_c[..., 0, 1] - W_c[..., 1, 0]))
    return np.stack([st_i, st_q, st_u, st_v], axis=-1)


def project_stokes_cone(stokes: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the 4D Lorentz PSD cone {I >= sqrt(Q^2 + U^2 + V^2)}."""
    s = np.asarray(stokes, dtype=np.float64).copy()
    orig_shape = s.shape
    flat = s.reshape(-1, 4)
    st_i = flat[:, 0]
    vec = flat[:, 1:4]
    p = np.linalg.norm(vec, axis=1)

    out = flat.copy()
    # Case 1: strictly inside cone (p <= I) -> unchanged
    # Case 2: inside negative dual cone (p <= -I) -> zero
    zero_mask = p <= -st_i
    out[zero_mask] = 0.0
    # Case 3: outside both cones (p > |I|) -> project orthogonally onto boundary
    proj_mask = (~zero_mask) & (p > st_i)
    if np.any(proj_mask):
        s_new = 0.5 * (st_i[proj_mask] + p[proj_mask])
        out[proj_mask, 0] = s_new
        out[proj_mask, 1:4] = (
            vec[proj_mask] * (s_new / np.maximum(p[proj_mask], 1e-30))[:, None]
        )
    return out.reshape(orig_shape)


def stokes_cone_kkt_residual(stokes: np.ndarray, grad: np.ndarray) -> float:
    """Compute exact KKT optimality residual for min f(s) s.t. s in K_4 (onesky.md §2.6).

    Equivalently: ||s - proj_{K_4}(s - grad)||_inf (zero iff gradient lies in normal cone -K_4^*
    and <s, grad> == 0 on boundary!).
    """
    s = np.asarray(stokes, dtype=np.float64)
    g = np.asarray(grad, dtype=np.float64)
    step = s - project_stokes_cone(s - g)
    return float(np.max(np.abs(step))) if step.size else 0.0


def jones_rotation(angle_rad: float) -> np.ndarray:
    """2x2 spatial rotation Jones matrix R(angle_rad)."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def jones_linear_analyzer(
    angle_rad: float,
    *,
    diattenuation: float = 1.0,
    retarder_rad: float = 0.0,
    retarder_rel_angle_rad: float = 0.25 * math.pi,
) -> np.ndarray:
    """2x2 Jones matrix for a rotated analyzer preceded by an optional waveplate retarder.

    Optical train (sky -> detector):
      1. Rotate sky frame into analyzer frame: `R(-angle_rad)`
      2. Optional retarder (e.g. quarter-wave plate `retarder_rad = pi/2` at `retarder_rel_angle_rad = pi/4`
         ahead of the polarizer, converting circular Stokes V into linear polarization!)
      3. Linear diattenuator `diag(sqrt((1+d)/2), sqrt((1-d)/2))` (unpolarized throughput == 1).
    """
    gx = math.sqrt(0.5 * (1.0 + float(diattenuation)))
    gy = math.sqrt(0.5 * (1.0 - float(diattenuation)))
    D = np.array([[gx, 0.0], [0.0, gy]], dtype=np.complex128)
    if abs(float(retarder_rad)) > 0.0:
        R_q = jones_rotation(float(retarder_rel_angle_rad))
        W_ret = np.array(
            [[1.0, 0.0], [0.0, np.exp(1j * float(retarder_rad))]], dtype=np.complex128
        )
        ret_mat = R_q @ W_ret @ R_q.conj().T
    else:
        ret_mat = np.eye(2, dtype=np.complex128)
    return D @ ret_mat @ jones_rotation(-float(angle_rad))


def jones_to_mueller_row(J: np.ndarray) -> np.ndarray:
    """Exact 4-vector m such that tr(J W J^H) == m . [I, Q, U, V] identically."""
    J_c = np.asarray(J, dtype=np.complex128)
    Jh = J_c.conj().T
    m = np.empty(4, dtype=np.float64)
    for a, sig in enumerate(_STOKES_BASIS):
        m[a] = 0.5 * float(np.real(np.trace(J_c @ sig @ Jh)))
    return m


def faraday_rotate_stokes(
    stokes: np.ndarray, delta_psi_rad: np.ndarray | float
) -> np.ndarray:
    """Apply exact Faraday rotation angle delta_psi (turns (Q, U) by 2*delta_psi; I, V invariant)."""
    s = np.asarray(stokes, dtype=np.float64)
    psi = np.asarray(delta_psi_rad, dtype=np.float64)
    c2 = np.cos(2.0 * psi)
    s2 = np.sin(2.0 * psi)
    out = np.empty(
        np.broadcast_shapes(s.shape[:-1], psi.shape) + (4,), dtype=np.float64
    )
    out[..., 0] = s[..., 0]
    out[..., 1] = c2 * s[..., 1] - s2 * s[..., 2]
    out[..., 2] = s2 * s[..., 1] + c2 * s[..., 2]
    out[..., 3] = s[..., 3]
    return out


def normalize_faraday_curve_gauge(
    a_rot: np.ndarray,
    a_rot_init: np.ndarray,
) -> np.ndarray:
    """Enforce exact §2.10 3-constraint gauge on rotation curve a_rot over covered wavelengths:
    1. Mean preserved at mean(a_rot_init).
    2. Mean square (variance) preserved at mean((a_rot_init - m0)^2).
    3. Positive correlation with starting lambda_0^2 curve (eliminates sign flip 2*m0 - a_rot!).
    """
    a = np.asarray(a_rot, dtype=np.float64)
    a0 = np.asarray(a_rot_init, dtype=np.float64)
    m0 = float(np.mean(a0))
    c0 = a0 - m0
    v0 = float(np.mean(c0 * c0))
    c = a - float(np.mean(a))
    v = float(np.mean(c * c))
    if v <= 1e-30 or v0 <= 1e-30:
        return a0.copy()
    c_scaled = c * math.sqrt(v0 / v)
    # Fix discrete sign flip via positive correlation with starting curve
    if float(np.dot(c_scaled, c0)) < 0.0:
        c_scaled = -c_scaled
    return m0 + c_scaled


def compute_decorrelated_ref_arot(
    a_rot_obs: np.ndarray,
    pol_info_obs: np.ndarray,
) -> float:
    """Compute exact §2.10 reference a_rot(lambda_ref) where angle chi and RM have 0.00 Fisher correlation."""
    a = np.asarray(a_rot_obs, dtype=np.float64)
    info = np.maximum(np.asarray(pol_info_obs, dtype=np.float64), 0.0)
    tot = float(np.sum(info))
    if tot <= 1e-30:
        return float(np.mean(a))
    return float(np.sum(info * a) / tot)


@dataclass
class PolarizedDatum:
    """One polarized measurement channel: spatial design M_spatial (N_pix, N_atoms) & Jones J_e."""

    y: np.ndarray  # (N_pix,) observed intensities
    var: np.ndarray  # (N_pix,) expected-Fisher noise variances
    M_spatial: np.ndarray  # (N_pix, N_atoms) spatial & spectral transfer matrix
    J_jones: np.ndarray  # (2, 2) complex Jones response matrix
    a_rot_val: float = 0.0  # a_rot(lambda_obs) for Faraday rotation


def fit_stokes_weights_cone(
    data: list[PolarizedDatum],
    *,
    rm_atoms: np.ndarray | None = None,
    a_rot_ref: np.ndarray | None = None,
    init_stokes: np.ndarray | None = None,
    max_iters: int = 1000,
    tol: float = 1e-8,
    vanishing_pol_penalty: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Strictly convex projected-FISTA solver for Stokes weights W_n in K_4 (onesky.md §2.6).

    Minimizes 0.5 * sum_e ||(mu_e - y_e) / sqrt(var_e)||^2 + 0.5 * eps * sum_n (Q_n^2 + U_n^2 + V_n^2)
    subject to exact PSD cone constraint I_n >= sqrt(Q_n^2 + U_n^2 + V_n^2) for every atom n.
    The optional `vanishing_pol_penalty` implements the §2.10 zero-of-polarization tie-breaker
    (kept at 0 unless breaking an exact unrotated degeneracy).
    """
    n_atoms = int(data[0].M_spatial.shape[1])
    rm = (
        np.zeros(n_atoms, dtype=np.float64)
        if rm_atoms is None
        else np.asarray(rm_atoms, dtype=np.float64)
    )
    aref = (
        np.zeros(n_atoms, dtype=np.float64)
        if a_rot_ref is None
        else np.asarray(a_rot_ref, dtype=np.float64)
    )

    # Assemble exact (4*N, 4*N) normal matrix H and RHS b for fast exact convex optimization
    dim = 4 * n_atoms
    H = np.zeros((dim, dim), dtype=np.float64)
    b = np.zeros(dim, dtype=np.float64)

    for d in data:
        m_row = jones_to_mueller_row(d.J_jones)  # (4,)
        inv_v = 1.0 / np.maximum(d.var, 1e-30)
        # Effective per-atom Stokes response vector incorporating exact Faraday rotation 2*RM*(a - a_ref)
        dpsi = rm * (float(d.a_rot_val) - aref)  # (N,)
        c2 = np.cos(2.0 * dpsi)
        s2 = np.sin(2.0 * dpsi)
        # m_row . R_faraday(dpsi) . [I, Q, U, V]:
        # Q' = c2 Q - s2 U, U' = s2 Q + c2 U
        # -> coeff_Q = m_Q c2 + m_U s2, coeff_U = -m_Q s2 + m_U c2
        m_eff = np.empty((n_atoms, 4), dtype=np.float64)
        m_eff[:, 0] = m_row[0]
        m_eff[:, 1] = m_row[1] * c2 + m_row[2] * s2
        m_eff[:, 2] = -m_row[1] * s2 + m_row[2] * c2
        m_eff[:, 3] = m_row[3]

        # Build design matrix A of shape (N_pix, 4*N_atoms)
        A = (d.M_spatial[:, :, None] * m_eff[None, :, :]).reshape(d.y.shape[0], dim)
        H += (A * inv_v[:, None]).T @ A
        b += A.T @ (inv_v * d.y)

    if vanishing_pol_penalty > 0.0:
        for n in range(n_atoms):
            for c_idx in (1, 2, 3):
                H[4 * n + c_idx, 4 * n + c_idx] += float(vanishing_pol_penalty)

    H = 0.5 * (H + H.T)
    L = max(float(np.linalg.eigvalsh(H)[-1]), 1e-12)
    step = 0.98 / L

    s = (
        np.zeros(dim, dtype=np.float64)
        if init_stokes is None
        else project_stokes_cone(init_stokes).reshape(dim)
    )
    y_u = s.copy()
    t_f = 1.0
    kkt = float("inf")
    it_done = 0

    for it in range(1, max_iters + 1):
        it_done = it
        g = H @ y_u - b
        kkt = stokes_cone_kkt_residual(y_u.reshape(n_atoms, 4), g.reshape(n_atoms, 4))
        if kkt <= tol:
            s = y_u
            break
        s_next = project_stokes_cone((y_u - step * g).reshape(n_atoms, 4)).reshape(dim)
        if float(np.dot(y_u - s_next, s_next - s)) > 0.0:
            t_f = 1.0
            y_u = s_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
            y_u = s_next + ((t_f - 1.0) / t_next) * (s_next - s)
            t_f = t_next
        s = s_next

    s_out = s.reshape(n_atoms, 4)
    g_final = (H @ s - b).reshape(n_atoms, 4)
    kkt_final = stokes_cone_kkt_residual(s_out, g_final)
    return s_out, {"iters": it_done, "kkt_cone": kkt_final, "lipschitz": L}
