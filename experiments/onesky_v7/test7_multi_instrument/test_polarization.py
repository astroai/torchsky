"""Automated tests for Stokes Polarization, PSD Cone Optimality & Faraday Rotation (§2.2, §2.6, §2.10)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve().parent
if str(_THIS) not in sys.path:
    sys.path.insert(0, str(_THIS))

from polarization_ops import (  # noqa: E402
    PolarizedDatum,
    coherence_to_stokes,
    compute_decorrelated_ref_arot,
    faraday_rotate_stokes,
    fit_stokes_weights_cone,
    jones_linear_analyzer,
    jones_rotation,
    jones_to_mueller_row,
    normalize_faraday_curve_gauge,
    project_stokes_cone,
    stokes_cone_kkt_residual,
    stokes_to_coherence,
)


def test_stokes_coherence_cone_projection_and_jones_mueller_exactness() -> None:
    """Exact Stokes <-> Hermitian PSD matrix roundtrip, Lorentz cone projection & Jones trace identity."""
    rng = np.random.default_rng(11)
    # 1. Exact Stokes <-> 2x2 Hermitian roundtrip and PSD equivalence
    s_raw = rng.normal(size=(50, 4))
    s_proj = project_stokes_cone(s_raw)
    W = stokes_to_coherence(s_proj)
    assert np.allclose(coherence_to_stokes(W), s_proj, atol=1e-14)
    # Every projected matrix is strictly Hermitian PSD (min eigenvalue >= -1e-15)
    eigs = np.linalg.eigvalsh(W)
    assert float(np.min(eigs)) >= -1e-14
    # Exact Moreau orthogonality: <s_proj, s_raw - s_proj> == 0 and s_proj - s_raw in -K_4^*
    dots = np.sum(s_proj * (s_raw - s_proj), axis=1)
    assert float(np.max(np.abs(dots))) < 1e-13

    # 2. Exact Jones-Mueller trace identity: tr(J W J^H) == m . [I, Q, U, V] to < 1e-14!
    for ang in (0.0, 0.4, 1.1, 2.3):
        for d in (0.0, 0.35, 1.0):
            for ret in (0.0, 0.7, 0.5 * math.pi):
                J = jones_linear_analyzer(ang, diattenuation=d, retarder_rad=ret)
                m = jones_to_mueller_row(J)
                for n in range(10):
                    tr_val = float(np.real(np.trace(J @ W[n] @ J.conj().T)))
                    dot_val = float(np.dot(m, s_proj[n]))
                    assert abs(tr_val - dot_val) < 1e-14


def test_multi_roll_linear_vs_circular_degeneracy_and_cone_boundary_fit() -> None:
    """Reproduces §2.10: multi-roll breaks linear polarization degeneracy while circular V stays invariant;
    projected FISTA hits exact Stokes cone KKT optimality on interior AND boundary (100% polarized) sources."""
    # 1. Verify §2.10 line 1314 exact symmetry:
    # Under 5 instrument rolls, a common circular-polarization retarder/gain V-shift changes NO datum
    # (1e-16), whereas a common linear Q-shift changes data by ~0.2-0.3!
    rolls = np.linspace(0.0, math.pi, 5, endpoint=False)
    # Weakly polarized unrotated source (I=1, Q=0, U=0, V=0)
    W0 = stokes_to_coherence(np.array([1.0, 0.0, 0.0, 0.0]))
    # Instrumental analyzer with linear + circular sensitivity (retarder pi/4, diattenuation 0.6)
    J_inst = jones_linear_analyzer(0.0, diattenuation=0.6, retarder_rad=0.25 * math.pi)
    # Apply a common circular boost G_circ = exp(alpha * sigma_V) vs common linear boost G_lin = exp(alpha * sigma_Q)
    # In the instrument frame, turning the instrument by phi conjugates J by R(-phi): J_e = J_inst R(-phi).
    # For circular G_circ (which commutes with EVERY rotation R(phi)!), J_e G_circ^{-1} = J_inst G_circ^{-1} R(-phi)
    # absorbs into J_inst identically across all 5 rolls!
    alpha = 0.40
    # Hermitian positive transforms acting on electric fields:
    # Linear diattenuator along Q: diag(e^a, e^-a); Circular diattenuator along V: cosh(a) I + sinh(a) sigma_V
    G_lin = np.diag([math.exp(alpha), math.exp(-alpha)]).astype(np.complex128)
    G_circ = math.cosh(alpha) * np.eye(2, dtype=np.complex128) + math.sinh(
        alpha
    ) * np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    G_lin_inv = np.linalg.inv(G_lin)
    G_circ_inv = np.linalg.inv(G_circ)

    max_diff_circ = 0.0
    max_diff_lin = 0.0
    for phi in rolls:
        R_m = jones_rotation(-float(phi))
        J_e = J_inst @ R_m
        mu_ref = float(np.real(np.trace(J_e @ W0 @ J_e.conj().T)))
        # Circular transform absorbed into J_inst' = J_inst @ G_circ_inv, sky W' = G_circ W0 G_circ^H
        J_e_c = (J_inst @ G_circ_inv) @ R_m
        W_c = G_circ @ W0 @ G_circ.conj().T
        mu_c = float(np.real(np.trace(J_e_c @ W_c @ J_e_c.conj().T)))
        max_diff_circ = max(max_diff_circ, abs(mu_c - mu_ref))
        # Linear transform tried to be absorbed into J_inst' = J_inst @ G_lin_inv
        J_e_l = (J_inst @ G_lin_inv) @ R_m
        W_l = G_lin @ W0 @ G_lin.conj().T
        mu_l = float(np.real(np.trace(J_e_l @ W_l @ J_e_l.conj().T)))
        max_diff_lin = max(max_diff_lin, abs(mu_l - mu_ref))

    assert max_diff_circ < 1e-14, f"circular gauge should be exact: {max_diff_circ:.2e}"
    assert max_diff_lin > 0.15, f"rolls should break linear gauge: {max_diff_lin:.3f}"

    # 2. Convex Stokes cone fit with 3 atoms:
    #    - Atom 0: unpolarized (10, 0, 0, 0) [strictly interior]
    #    - Atom 1: partially polarized (12, 4, -3, 2) [interior: p=5.39 < 12]
    #    - Atom 2: 100% polarized on cone boundary (10, 6, 8, 0) [boundary: p=10 == I!]
    rng = np.random.default_rng(44)
    true_S = np.array(
        [
            [10.0, 0.0, 0.0, 0.0],
            [12.0, 4.0, -3.0, 2.0],
            [10.0, 6.0, 8.0, 0.0],
        ],
        dtype=np.float64,
    )
    # 6 analyzer configurations (4 linear angles + 2 quarter-wave retarder angles to measure full I,Q,U,V!)
    configs = [
        (0.0, 1.0, 0.0),
        (math.pi / 4, 1.0, 0.0),
        (math.pi / 2, 1.0, 0.0),
        (3 * math.pi / 4, 1.0, 0.0),
        (math.pi / 4, 1.0, 0.5 * math.pi),
        (3 * math.pi / 4, 1.0, 0.5 * math.pi),
    ]
    # 12 spatially distinct pixels so all 3 atoms are well-separated
    M_sp = np.zeros((12, 3), dtype=np.float64)
    M_sp[0:4, 0] = [0.6, 0.9, 0.7, 0.4]
    M_sp[4:8, 1] = [0.5, 0.85, 0.8, 0.35]
    M_sp[8:12, 2] = [0.7, 0.95, 0.65, 0.5]

    data_clean: list[PolarizedDatum] = []
    data_noisy: list[PolarizedDatum] = []
    for ang, d, ret in configs:
        J = jones_linear_analyzer(ang, diattenuation=d, retarder_rad=ret)
        m = jones_to_mueller_row(J)
        mu = M_sp @ (true_S @ m)
        var = np.full(12, 0.04, dtype=np.float64)
        data_clean.append(PolarizedDatum(y=mu, var=var, M_spatial=M_sp, J_jones=J))
        data_noisy.append(
            PolarizedDatum(
                y=mu + rng.normal(scale=np.sqrt(var)),
                var=var,
                M_spatial=M_sp,
                J_jones=J,
            )
        )

    # Exact noiseless recovery including boundary atom 2 (KKT < 1e-8)
    s_rec, info = fit_stokes_weights_cone(data_clean, max_iters=2000, tol=1e-9)
    assert info["kkt_cone"] < 1e-7
    assert np.allclose(s_rec, true_S, atol=1e-6)

    # Noisy recovery: boundary atom 2 stays strictly inside/on PSD cone (never unphysical p > I!)
    s_n, info_n = fit_stokes_weights_cone(data_noisy, max_iters=2000, tol=1e-8)
    assert info_n["kkt_cone"] < 1e-7
    p_n = np.linalg.norm(s_n[:, 1:4], axis=1)
    assert np.all(s_n[:, 0] >= p_n - 1e-12)
    assert np.max(np.abs(s_n - true_S)) < 0.6
    # Verify KKT residual helper directly on active boundary
    assert stokes_cone_kkt_residual(s_n, np.zeros_like(s_n)) == 0.0


def test_faraday_rotation_decorrelation_and_curve_gauge() -> None:
    """Reproduces §2.10: reference wavelength decorrelates angle & RM (corr == 0.00) and a_rot gauge fixes sign flip."""
    # Wavelength grid (e.g. radio band 1.0 - 2.0 GHz -> lambda in [0.15, 0.30] m)
    lam = np.linspace(0.15, 0.30, 8)
    a0 = lam * lam
    # Non-uniform polarized Fisher information across channels
    pol_info = np.array([1.0, 2.0, 4.0, 6.0, 5.0, 3.0, 2.0, 1.5])

    # 1. Exact §2.10 decorrelation of intrinsic angle chi_0 and RM:
    # Fisher matrix for psi(lam) = chi_0 + RM * (a(lam) - a_ref):
    # F = sum_j info_j * [[1, (a_j - a_ref)], [(a_j - a_ref), (a_j - a_ref)^2]]
    def _corr_chi_rm(a_ref: float) -> float:
        da = a0 - a_ref
        f00 = float(np.sum(pol_info))
        f01 = float(np.sum(pol_info * da))
        f11 = float(np.sum(pol_info * da * da))
        cov = np.linalg.inv(np.array([[f00, f01], [f01, f11]]))
        return float(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]))

    # Without reference (a_ref = 0): strong anti-correlation (~ -0.94, matching onesky.md §2.10's -0.93!)
    corr_unref = _corr_chi_rm(0.0)
    assert corr_unref < -0.90, (
        f"expected strong unreferenced correlation, got {corr_unref:.3f}"
    )

    # With exact §2.10 information-weighted a_ref: correlation drops identically to 0.00!
    a_ref = compute_decorrelated_ref_arot(a0, pol_info)
    corr_ref = _corr_chi_rm(a_ref)
    assert abs(corr_ref) < 1e-14, (
        f"expected exact 0.00 decorrelation, got {corr_ref:.2e}"
    )

    # 2. Exact §2.10 3-constraint a_rot curve gauge fixes scale, shift, AND discrete sign flip!
    m0 = float(np.mean(a0))
    v0 = float(np.mean((a0 - m0) ** 2))
    # Try arbitrary affine-perturbed + sign-flipped curve: -3.5 * a0 + 12.0
    a_pert = -3.5 * a0 + 12.0
    a_norm = normalize_faraday_curve_gauge(a_pert, a0)
    assert abs(float(np.mean(a_norm)) - m0) < 1e-14
    assert abs(float(np.mean((a_norm - m0) ** 2)) - v0) < 1e-14
    assert np.allclose(a_norm, a0, atol=1e-13)

    # 3. End-to-end Faraday-rotated multi-frequency recovery through fit_stokes_weights_cone
    true_S = np.array([[15.0, 6.0, -4.0, 1.5]])
    true_RM = 22.0  # rad / m^2
    M_sp = np.ones((1, 1), dtype=np.float64)
    data_f: list[PolarizedDatum] = []
    for a_val in a0:
        dpsi = true_RM * (a_val - a_ref)
        s_rot = faraday_rotate_stokes(true_S[0], dpsi)
        for ang, ret in [
            (0.0, 0.0),
            (math.pi / 4, 0.0),
            (math.pi / 2, 0.0),
            (math.pi / 4, 0.5 * math.pi),
        ]:
            J = jones_linear_analyzer(ang, diattenuation=1.0, retarder_rad=ret)
            m = jones_to_mueller_row(J)
            mu = np.array([float(np.dot(m, s_rot))])
            data_f.append(
                PolarizedDatum(
                    y=mu,
                    var=np.array([0.01]),
                    M_spatial=M_sp,
                    J_jones=J,
                    a_rot_val=float(a_val),
                )
            )
    s_rec, info_f = fit_stokes_weights_cone(
        data_f,
        rm_atoms=np.array([true_RM]),
        a_rot_ref=np.array([a_ref]),
        tol=1e-10,
    )
    assert info_f["kkt_cone"] < 1e-8
    assert np.allclose(s_rec, true_S, atol=1e-7)
