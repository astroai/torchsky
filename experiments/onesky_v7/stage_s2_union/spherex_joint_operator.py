"""Exact Spatially-Varying SPHEREx LVF + Multi-Space Broadband Spectral Operator (Stage S2 / Test 3).

Bridges real Stage S2 loaded exposures (`space_loaders.py`: JWST NIRCam/MIRI/NIRISS, HST
ACS/UVIS/WFC3-IR, Spitzer IRAC, and SPHEREx Level-2 QR2/QR3 cutouts with per-pixel `WCS-WAVE`
tables and bundled ePSFs) directly to `RestFrameSpectralModel` (`test3_spectra/rest_frame_spectra.py`).

Key physical distinction from simplified uniform-channel models:
  In a real SPHEREx Level-2 LVF exposure e, wavelength and bandpass width vary continuously across
  the detector: (lambda_e(x, y), bw_e(x, y)). Two sources inside the same 10' cutout sit at
  DIFFERENT wavelengths in the SAME exposure! This operator evaluates each atom's EXACT local LVF
  passband at its sub-pixel detector coordinate (x_{e,n}, y_{e,n}), integrates the differentiable
  rest-frame latent spectrum over that local passband, and solves jointly across broadband +
  SPHEREx exposures via exact background-profiled normal equations (Schur marginal init +
  coordinate sweeps + pairwise swaps + L-BFGS-B autograd polish + exact NNLS).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
_T3_DIR = _HERE.parent / "test3_spectra"
for _p in (str(_HERE), str(_T1_DIR), str(_T2_DIR), str(_T3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from rest_frame_spectra import BandpassSet, RestFrameSpectralModel  # noqa: E402
from space_loaders import SpherexExposureBundle  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    SkyAtoms,
    _atoms_to_detector,
)

# Approximate half-power bandpass edges [um] for Stage S2 space filters (fallback when SVO cache absent)
SPACE_FILTER_EDGES_UM: dict[str, tuple[float, float]] = {
    # GALEX
    "FUV": (0.135, 0.178),
    "NUV": (0.177, 0.283),
    # HST ACS / WFC3-UVIS / WFPC2
    "F435W": (0.370, 0.488),
    "F475W": (0.398, 0.555),
    "F555W": (0.458, 0.621),
    "F606W": (0.470, 0.718),
    "F814W": (0.702, 0.955),
    # HST WFC3/IR
    "F105W": (0.901, 1.208),
    "F110W": (0.899, 1.410),
    "F125W": (1.093, 1.405),
    "F140W": (1.192, 1.600),
    "F153M": (1.498, 1.568),
    "F160W": (1.386, 1.691),
    # JWST NIRCam & NIRISS
    "F070W": (0.624, 0.781),
    "F090W": (0.795, 1.005),
    "F115W": (1.013, 1.282),
    "F140M": (1.331, 1.479),
    "F150W": (1.331, 1.668),
    "F162M": (1.542, 1.712),
    "F182M": (1.722, 1.968),
    "F200W": (1.755, 2.227),
    "F210M": (1.992, 2.201),
    "F250M": (2.412, 2.595),
    "F277W": (2.423, 3.132),
    "F300M": (2.831, 3.157),
    "F335M": (3.177, 3.537),
    "F356W": (3.135, 3.981),
    "F410M": (3.866, 4.302),
    "F430M": (4.167, 4.398),
    "F444W": (3.881, 4.982),
    "F460M": (4.515, 4.747),
    "F480M": (4.662, 4.982),
    # Spitzer IRAC
    "IRAC_CH1": (3.180, 3.930),
    "IRAC_CH2": (3.960, 5.010),
    # JWST MIRI
    "F560W": (5.05, 6.17),
    "F770W": (6.58, 8.69),
    "F1000W": (9.02, 10.89),
    "F1130W": (10.95, 11.67),
    "F1280W": (11.59, 14.12),
    "F1500W": (13.53, 16.64),
    "F1800W": (16.52, 19.50),
    "F2100W": (18.48, 23.16),
}


def make_shared_ln_lambda_grid(
    *,
    lam_min_um: float = 0.12,
    lam_max_um: float = 22.0,
    n_grid: int = 1024,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(ln_lam, d_ln_lam)` quadrature grid spanning UV through MIRI (0.12 - 22 um)."""
    dev = torch.device(device)
    ln_lo, ln_hi = math.log(lam_min_um), math.log(lam_max_um)
    ln_lam = torch.linspace(ln_lo, ln_hi, n_grid, device=dev, dtype=dtype)
    dl = (ln_hi - ln_lo) / max(n_grid - 1, 1)
    d_ln = torch.full((n_grid,), dl, device=dev, dtype=dtype)
    d_ln[0] *= 0.5
    d_ln[-1] *= 0.5
    return ln_lam, d_ln


# Measured system throughputs (photon-to-electron, filter x optics x QE) shipped with the lab scripts: in
# `filter_curves/` of the checkout, or next to the scripts once staged flat for a CANFAR job
FILTER_CURVE_DIR = (
    _HERE / "filter_curves" if (_HERE / "filter_curves").is_dir() else _HERE
)


def find_filter_curve(name: str, curve_dir: str | Path) -> Path:
    """The throughput file of filter `name` in `curve_dir` (`jwst_f200w.par`, `F200W.txt`, ...; an
    instrument-qualified name such as `WFC3_IR_F105W` finds `wfc3_ir_f105w.par`); fails closed when there is
    none, so a fit never mixes measured curves with top-hat stand-ins silently."""
    d = Path(curve_dir)
    for cand in (
        f"jwst_{name.lower()}.par",
        f"{name.lower()}.par",
        f"{name.upper()}.txt",
        f"{name.lower()}.txt",
        f"{name.upper()}.dat",
    ):
        if (d / cand).is_file():
            return d / cand
    raise FileNotFoundError(f"no throughput curve for filter {name!r} in {d}")


def tabulated_bandpass_on_grid(
    wavelength_um: torch.Tensor, throughput: torch.Tensor, ln_lam: torch.Tensor
) -> torch.Tensor:
    """Photon-counting throughput T(lambda) sampled on the ln(lambda) grid (linear in lambda, zero outside the
    tabulated range). Normalised later in d ln(lambda): for a source given as f_nu (I_nu), a photon-counting
    detector measures sum f_nu T d ln(lambda) / sum T d ln(lambda), the convention of the top-hat rows."""
    wl = torch.as_tensor(wavelength_um, dtype=torch.float64).reshape(-1)
    tr = torch.as_tensor(throughput, dtype=torch.float64).reshape(-1).clamp(min=0.0)
    lam = torch.exp(ln_lam.detach().to("cpu", torch.float64))
    out = torch.from_numpy(
        np.interp(lam.numpy(), wl.numpy(), tr.numpy(), left=0.0, right=0.0)
    )
    return out.to(device=ln_lam.device, dtype=ln_lam.dtype)


def build_broadband_bandpass_set(
    filter_names: list[str],
    *,
    ln_lam: torch.Tensor | None = None,
    d_ln_lam: torch.Tensor | None = None,
    n_grid: int = 1024,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
    curve_dir: str | Path | None = None,
) -> BandpassSet:
    """Unit-normalised broadband transmissions on a shared ln(lambda) grid.

    `curve_dir`: measured throughput curves, read with `torchsky.filter_profiles` (every filter must have one).
    None keeps the smooth top-hats between the half-power edges of `SPACE_FILTER_EDGES_UM`, whose wrong edge
    shapes a learned rest-frame spectrum can absorb as spurious features."""
    if ln_lam is None or d_ln_lam is None:
        ln_lam, d_ln_lam = make_shared_ln_lambda_grid(
            n_grid=n_grid, dtype=dtype, device=device
        )
    rows = []
    for name in filter_names:
        key = name.upper()
        if curve_dir is not None:
            from torchsky.filter_profiles import bandpass_from_transmission_file

            spec = bandpass_from_transmission_file(
                find_filter_curve(key, curve_dir),
                band_name=key,
                wavelength_unit="angstrom",
            )
            t = tabulated_bandpass_on_grid(
                spec["transmission_wavelength"].to(torch.float64) * 1e-4,
                spec["transmission_throughput"],
                ln_lam,
            )
            if float((t * d_ln_lam).sum()) <= 0.0:
                raise ValueError(
                    f"filter {key} has no throughput on the ln(lambda) grid"
                )
        else:
            if key not in SPACE_FILTER_EDGES_UM:
                raise ValueError(
                    f"Unknown filter {name!r}; supported filters: {sorted(SPACE_FILTER_EDGES_UM)}"
                )
            a_um, b_um = SPACE_FILTER_EDGES_UM[key]
            la, lb = math.log(a_um), math.log(b_um)
            edge = 0.015 * max(lb - la, 1e-3)
            t = torch.sigmoid((ln_lam - la) / edge) * torch.sigmoid(
                (lb - ln_lam) / edge
            )
        t = t / (t * d_ln_lam).sum().clamp(min=1e-30)
        rows.append(t)
    return BandpassSet(
        ln_lam=ln_lam,
        d_ln_lam=d_ln_lam,
        trans=torch.stack(rows, dim=0),
        names=list(filter_names),
    )


def _bilinear_sample_2d(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Clamped bilinear interpolation on 2D array `arr[y, x]` at float coordinates `(x, y)`."""
    H, W = arr.shape
    xc = np.clip(np.asarray(x, dtype=np.float64), 0.0, float(W - 1))
    yc = np.clip(np.asarray(y, dtype=np.float64), 0.0, float(H - 1))
    x0 = np.clip(np.floor(xc).astype(np.int64), 0, max(W - 2, 0))
    y0 = np.clip(np.floor(yc).astype(np.int64), 0, max(H - 2, 0))
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    tx = xc - x0
    ty = yc - y0
    return (
        arr[y0, x0] * (1.0 - tx) * (1.0 - ty)
        + arr[y0, x1] * tx * (1.0 - ty)
        + arr[y1, x0] * (1.0 - tx) * ty
        + arr[y1, x1] * tx * ty
    )


def build_spherex_atom_lvf_trans(
    bundle: SpherexExposureBundle,
    pos_sky: np.ndarray,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    *,
    vel_sky: np.ndarray | None = None,
    t0_yr: float = 0.0,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Evaluate exact per-atom Gaussian LVF transmission curves at each atom's detector pixel.

    Returns
    -------
    trans_nl : torch.Tensor (N, L)
        Unit-normalized LVF transmission G_{e,n}(ln lambda) for each atom n at its sub-pixel
        location (x_{e,n}, y_{e,n}) in `bundle`.
    lam_atom_um : np.ndarray (N,)
        Local LVF central wavelength [um] at each atom's pixel.
    bw_atom_um : np.ndarray (N,)
        Local LVF bandpass FWHM [um] at each atom's pixel.
    """
    r = np.asarray(pos_sky, dtype=np.float64)
    if vel_sky is not None:
        r = r + np.asarray(vel_sky, dtype=np.float64) * (
            bundle.exposure.epoch_yr - t0_yr
        )
    p_xy = bundle.exposure.wcs.sky_to_pixel(r)
    lam_um = np.maximum(
        _bilinear_sample_2d(bundle.lam_map_um, p_xy[:, 0], p_xy[:, 1]), 0.1
    )
    bw_um = np.maximum(
        _bilinear_sample_2d(bundle.bw_map_um, p_xy[:, 0], p_xy[:, 1]), 1e-4
    )

    ln_c = torch.as_tensor(np.log(lam_um), device=ln_lam.device, dtype=ln_lam.dtype)
    # Fractional FWHM = bw / lam -> Gaussian sigma in ln(lambda) = (bw / lam) / (2*sqrt(2*ln 2))
    sig_ln = torch.as_tensor(
        (bw_um / lam_um) / 2.354820045, device=ln_lam.device, dtype=ln_lam.dtype
    ).clamp(min=1e-4)
    diff = ln_lam[None, :] - ln_c[:, None]  # (N, L)
    raw = torch.exp(-0.5 * (diff / sig_ln[:, None]) ** 2)
    norms = (raw * d_ln_lam[None, :]).sum(dim=-1, keepdim=True).clamp(min=1e-30)
    return raw / norms, lam_um, bw_um


@dataclass
class ExposureNormalEq:
    """Background-profiled flux-space normal equations for one broadband or SPHEREx exposure."""

    name: str
    kind: str  # 'broadband' or 'spherex_lvf'
    G: np.ndarray  # (N, N) M^T W_perp M
    b: np.ndarray  # (N,)   M^T W_perp y
    trans_nl: torch.Tensor  # (N, L) per-atom bandpass transmission G_{e,n}(ln lambda)
    # Low-rank whitened factor L_e (r_e, N) and target y_e (r_e,) such that ||L_e f - y_e||^2 == f^T G f - 2 b^T f + const
    L_factor: np.ndarray
    y_target: np.ndarray
    # free-flux fit of this exposure alone (every atom its own flux): residual chi2 and degrees of freedom,
    # and the group whose variance scale it shares (`learned_rest_frame.discrepancy_scales`)
    chi2_free: float = float("nan")
    dof_free: int = 0
    group: str = ""
    # raw normal-equation blocks when each atom has shape-mode nuisance columns
    # (`learned_rest_frame.NuisanceBlock`; merged per filter by `learned_rest_frame.profile_nuisance`)
    nuisance: Any = None
    # unmasked pixels of the exposure (0: not recorded), for chi2 per pixel from the normal equations
    n_pix: int = 0


def build_exposure_normal_eq(
    atoms: SkyAtoms,
    exp: ExposureSpec,
    trans_nl: torch.Tensor,
    *,
    kind: str = "broadband",
    t0_yr: float = 0.0,
    device: str = "cpu",
) -> ExposureNormalEq:
    """Compute exact background-profiled flux-space normal equations `(G, b, L, y)` for one exposure."""
    H, W = exp.y.shape
    N = atoms.n_atoms
    op = exp.f6_op or FreeFormFFTF6(exp.basis, H, W, device=device)
    exp.f6_op = op

    p_xy, C_det, _, f_fac = _atoms_to_detector(atoms, exp, t0_yr)
    valid = np.asarray(exp.mask, dtype=bool)
    w_pix = np.where(
        valid, 1.0 / np.maximum(np.asarray(exp.var0, dtype=np.float64), 1e-30), 0.0
    )
    y_pix = np.where(valid, np.asarray(exp.y, dtype=np.float64), 0.0)

    # Render unit-flux column M[:, n] for each atom (exact F6 + Jacobian |det J| for surface_brightness)
    M_cols = np.zeros((H * W, N), dtype=np.float64)
    S1 = torch.zeros((1, op.Q1), device=op.device, dtype=op.dtype)
    S1[0, 0] = 1.0
    for n in range(N):
        img_n = op.forward(
            torch.as_tensor(p_xy[n : n + 1], device=op.device, dtype=op.dtype),
            torch.as_tensor(C_det[n : n + 1], device=op.device, dtype=op.dtype),
            S1,
        ).cpu().numpy().ravel().astype(np.float64) * float(f_fac[n])
        M_cols[:, n] = img_n

    wv = w_pix.ravel()
    yv = y_pix.ravel()
    # Exact analytical background profiling: project out constant pedestal 1 under metric W
    if exp.bg_free and float(wv.sum()) > 1e-30:
        w_sum = float(wv.sum())
        y_bar = float(np.dot(wv, yv)) / w_sum
        m_bar = (wv[:, None] * M_cols).sum(axis=0) / w_sum  # (N,)
        M_eff = M_cols - m_bar[None, :]
        y_eff = yv - y_bar
    else:
        M_eff = M_cols
        y_eff = yv

    WM = M_eff * wv[:, None]
    G = 0.5 * ((M_eff.T @ WM) + (M_eff.T @ WM).T)
    b = WM.T @ y_eff

    ev, U = np.linalg.eigh(G)
    ev_max = float(np.max(ev)) if ev.size else 0.0
    if ev_max > 1e-24:
        keep = ev > 1e-12 * ev_max
        sq = np.sqrt(ev[keep])
        L_fac = sq[:, None] * U[:, keep].T
        y_tgt = (U[:, keep].T @ b) / sq
    else:
        L_fac = np.zeros((0, N), dtype=np.float64)
        y_tgt = np.zeros((0,), dtype=np.float64)

    return ExposureNormalEq(
        name=exp.name,
        kind=kind,
        G=G,
        b=b,
        trans_nl=trans_nl,
        L_factor=L_fac,
        y_target=y_tgt,
    )


def fit_joint_broadband_and_spherex_lvf(
    model: RestFrameSpectralModel,
    atoms: SkyAtoms,
    broadband_exps: list[tuple[ExposureSpec, str]],
    spherex_bundles: list[SpherexExposureBundle],
    *,
    ln_lam: torch.Tensor | None = None,
    d_ln_lam: torch.Tensor | None = None,
    ref_rest_ln_grid: torch.Tensor | None = None,
    z_grid: np.ndarray | None = None,
    tau_grid: np.ndarray | None = None,
    n_sweeps: int = 3,
    n_polish: int = 20,
    t0_yr: float = 0.0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Jointly fit `(z_n, tau_n, w_{nk} >= 0)` across broadband + spatially-varying SPHEREx LVF cutouts.

    Each SPHEREx exposure uses the EXACT per-atom local LVF passband `(lam_e(x_n, y_n), bw_e(x_n, y_n))`
    evaluated from its real `WCS-WAVE` map rather than approximating the cutout with one flat wavelength!
    """
    from scipy.optimize import minimize, nnls

    N = atoms.n_atoms
    K = model.K
    if ln_lam is None or d_ln_lam is None:
        ln_lam, d_ln_lam = make_shared_ln_lambda_grid(
            dtype=model.comb_centers.dtype, device=str(model.comb_centers.device)
        )
    if z_grid is None:
        z_grid = np.linspace(-0.02, 2.5, 127)
    if tau_grid is None:
        tau_grid = np.array([0.0, 0.4, 0.8, 1.4], dtype=np.float64)

    # 1. Build exact background-profiled normal equations for every broadband + SPHEREx exposure
    unique_filters = sorted({f.upper() for _, f in broadband_exps})
    bb_bp = (
        build_broadband_bandpass_set(unique_filters, ln_lam=ln_lam, d_ln_lam=d_ln_lam)
        if unique_filters
        else None
    )
    f_to_idx = {nm.upper(): i for i, nm in enumerate(unique_filters)}

    eqs: list[ExposureNormalEq] = []
    for exp, fname in broadband_exps:
        assert bb_bp is not None
        t_row = bb_bp.trans[f_to_idx[fname.upper()]]  # (L,)
        t_nl = t_row[None, :].expand(N, -1).contiguous()
        eqs.append(
            build_exposure_normal_eq(
                atoms, exp, t_nl, kind="broadband", t0_yr=t0_yr, device=device
            )
        )

    for bundle in spherex_bundles:
        t_nl, _, _ = build_spherex_atom_lvf_trans(
            bundle, atoms.pos_sky, ln_lam, d_ln_lam, vel_sky=atoms.vel_sky, t0_yr=t0_yr
        )
        eqs.append(
            build_exposure_normal_eq(
                atoms,
                bundle.exposure,
                t_nl,
                kind="spherex_lvf",
                t0_yr=t0_yr,
                device=device,
            )
        )

    active_eqs = [eq for eq in eqs if eq.L_factor.shape[0] > 0]
    if not active_eqs:
        raise ValueError("No informative exposures with positive Fisher curvature.")

    E = len(active_eqs)
    # trans_enl: (E, N, L) per-exposure, per-atom transmission curves!
    trans_enl = torch.stack([eq.trans_nl for eq in active_eqs], dim=0)  # (E, N, L)
    y_all = np.concatenate([eq.y_target for eq in active_eqs], axis=0)
    L_stack = np.concatenate([eq.L_factor for eq in active_eqs], axis=0)  # (n_rows, N)
    eq_of_row = np.concatenate(
        [
            np.full(eq.L_factor.shape[0], ei, dtype=np.int64)
            for ei, eq in enumerate(active_eqs)
        ]
    )
    n_rows = int(y_all.shape[0])

    # Dummy BandpassSet wrapper carrying the shared ln_lam grid for RestFrameSpectralModel
    grid_bp = BandpassSet(
        ln_lam=ln_lam,
        d_ln_lam=d_ln_lam,
        trans=torch.ones((1, ln_lam.numel()), device=ln_lam.device, dtype=ln_lam.dtype),
        names=["_grid"],
    )

    # 2. Precompute per-atom response table S_atom_grid[n, gi, k, e] on (z_grid x tau_grid)
    zz_m, tt_m = np.meshgrid(z_grid, tau_grid, indexing="ij")
    z_flat = zz_m.ravel()
    t_flat = tt_m.ravel()
    n_grid = z_flat.size
    if ref_rest_ln_grid is None:
        ref_rest_t = torch.linspace(
            float(ln_lam[0].item() - math.log1p(max(float(np.max(z_grid)), -0.99))),
            float(ln_lam[-1].item() - math.log1p(max(float(np.min(z_grid)), -0.99))),
            64,
            device=ln_lam.device,
            dtype=ln_lam.dtype,
        )
    else:
        ref_rest_t = ref_rest_ln_grid.to(device=ln_lam.device, dtype=ln_lam.dtype)
    with torch.no_grad():
        s_gkl, _ = model.normalized_observed_spectra(
            grid_bp,
            torch.as_tensor(z_flat, device=ln_lam.device, dtype=ln_lam.dtype),
            tau_atom=torch.as_tensor(t_flat, device=ln_lam.device, dtype=ln_lam.dtype),
            ref_rest_ln_grid=ref_rest_t,
        )  # (G, K, L)
        # S_grid_ngke[n, g, k, e] = sum_l s_gkl[g, k, l] * trans_enl[e, n, l] * d_ln[l]
        w_enl = trans_enl * d_ln_lam[None, None, :]  # (E, N, L)
        S_ngke = (
            torch.einsum("gkl,enl->ngke", s_gkl, w_enl).cpu().numpy().astype(np.float64)
        )

    def _build_design(cur_idx: np.ndarray) -> np.ndarray:
        # S_cur[n, k, e] = S_ngke[n, cur_idx[n], k, e]
        S_nke = np.stack([S_ngke[n, cur_idx[n]] for n in range(N)], axis=0)
        S_rnk = np.transpose(S_nke[:, :, eq_of_row], (2, 0, 1))
        return (L_stack[:, :, None] * S_rnk).reshape(n_rows, N * K)

    def _solve_w_and_loss(cur_idx: np.ndarray) -> tuple[np.ndarray, float]:
        w_vec, rn = nnls(_build_design(cur_idx), y_all)
        return w_vec.reshape(N, K), float(rn * rn)

    # 3. Schur-complement marginal initialization (exact §2.7 marginal precision I_marg)
    cur_idx = np.zeros(N, dtype=np.int64)
    f_marg = np.zeros((E, N), dtype=np.float64)
    prec_marg = np.zeros((E, N), dtype=np.float64)
    for ei, eq in enumerate(active_eqs):
        Gc = eq.G
        g_diag = np.diag(Gc)
        if float(np.max(g_diag)) <= 1e-24:
            continue
        ev, U = np.linalg.eigh(Gc)
        if float(np.min(ev)) > 1e-8 * float(np.max(ev)):
            G_inv = (U / ev[None, :]) @ U.T
            f_c = G_inv @ eq.b
            inv_d = np.diag(G_inv)
            ok_c = (inv_d > 1e-30) & (g_diag > 1e-24)
            imarg = np.where(ok_c, 1.0 / np.maximum(inv_d, 1e-30), 0.0)
            kept = ok_c & ((imarg / np.maximum(g_diag, 1e-30)) > 1e-4)
            f_marg[ei, kept] = f_c[kept]
            prec_marg[ei, kept] = imarg[kept]

    for n in range(N):
        ok_n = prec_marg[:, n] > 1e-24
        if not np.any(ok_n):
            g_diag_n = np.array([eq.G[n, n] for eq in active_eqs])
            b_n = np.array([eq.b[n] for eq in active_eqs])
            ok_n = g_diag_n > 1e-24
            if np.any(ok_n):
                f_marg[ok_n, n] = b_n[ok_n] / g_diag_n[ok_n]
                prec_marg[ok_n, n] = g_diag_n[ok_n]
        if np.any(ok_n):
            yn = f_marg[ok_n, n]
            isig = np.sqrt(prec_marg[ok_n, n])
            best_c2 = float("inf")
            for gi in range(n_grid):
                A_n = S_ngke[n, gi][:, ok_n].T * isig[:, None]
                _, rn = nnls(A_n, yn * isig)
                if rn * rn < best_c2:
                    best_c2 = float(rn * rn)
                    cur_idx[n] = gi

    cur_w, cur_loss = _solve_w_and_loss(cur_idx)

    # 4. Coordinate sweeps + pairwise swap escape
    for _ in range(n_sweeps):
        improved = False
        for n in range(N):
            best_gi = int(cur_idx[n])
            best_loss = cur_loss
            best_w = cur_w
            A_work = _build_design(cur_idx)
            Ln = L_stack[:, n : n + 1]
            c0, c1 = n * K, (n + 1) * K
            S_n_rows = np.transpose(
                S_ngke[n][:, :, eq_of_row], (0, 2, 1)
            )  # (G, n_rows, K)
            for gi in range(n_grid):
                A_work[:, c0:c1] = Ln * S_n_rows[gi]
                w_vec, rn = nnls(A_work, y_all)
                loss_tr = float(rn * rn)
                if loss_tr < best_loss - 1e-9:
                    best_loss = loss_tr
                    best_gi = gi
                    best_w = w_vec.reshape(N, K)
            if best_gi != int(cur_idx[n]):
                cur_idx[n] = best_gi
                cur_w = best_w
                cur_loss = best_loss
                improved = True

        for i in range(N):
            for j in range(i + 1, N):
                if cur_idx[i] == cur_idx[j]:
                    continue
                sw = cur_idx.copy()
                sw[i], sw[j] = cur_idx[j], cur_idx[i]
                w_sw, loss_sw = _solve_w_and_loss(sw)
                if loss_sw < cur_loss - 1e-9:
                    cur_idx = sw
                    cur_w = w_sw
                    cur_loss = loss_sw
                    improved = True
        if not improved:
            break

    # 5. Differentiable L-BFGS-B continuous polish of (z_n, tau_n) + alternating NNLS
    z_cur = z_flat[cur_idx].astype(np.float64).copy()
    t_cur = np.maximum(t_flat[cur_idx].astype(np.float64).copy(), 0.0)
    if n_polish > 0:
        L_tensors = [
            torch.as_tensor(eq.L_factor, device=ln_lam.device, dtype=ln_lam.dtype)
            for eq in active_eqs
        ]
        y_tensors = [
            torch.as_tensor(eq.y_target, device=ln_lam.device, dtype=ln_lam.dtype)
            for eq in active_eqs
        ]
        w_enl_t = trans_enl * d_ln_lam[None, None, :]
        n_outer = max(1, min(3, n_polish // 5))
        max_fev = max(6, n_polish // n_outer)
        bounds = [(-0.9, 15.0)] * N + [(0.0, 20.0)] * N

        for _ in range(n_outer):
            w_t = torch.as_tensor(cur_w, device=ln_lam.device, dtype=ln_lam.dtype)

            def _val_and_grad(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
                zp = torch.tensor(
                    x_vec[:N],
                    device=ln_lam.device,
                    dtype=ln_lam.dtype,
                    requires_grad=True,
                )
                tp = torch.tensor(
                    x_vec[N:],
                    device=ln_lam.device,
                    dtype=ln_lam.dtype,
                    requires_grad=True,
                )
                s_nkl, _ = model.normalized_observed_spectra(
                    grid_bp, zp, tau_atom=tp, ref_rest_ln_grid=ref_rest_t
                )
                # S_nke[n, k, e] = sum_l s_nkl[n, k, l] * w_enl_t[e, n, l]
                S_nke = torch.einsum("nkl,enl->nke", s_nkl, w_enl_t)
                f_ne = torch.einsum("nk,nke->ne", w_t, S_nke)
                loss_t = torch.tensor(0.0, device=ln_lam.device, dtype=ln_lam.dtype)
                for ei, (Lc_t, yc_t) in enumerate(zip(L_tensors, y_tensors)):
                    rc = Lc_t @ f_ne[:, ei] - yc_t
                    loss_t = loss_t + torch.sum(rc * rc)
                loss_t.backward()
                assert zp.grad is not None and tp.grad is not None
                g = np.concatenate(
                    [
                        zp.grad.detach().cpu().numpy().astype(np.float64),
                        tp.grad.detach().cpu().numpy().astype(np.float64),
                    ]
                )
                return float(loss_t.detach().item()), g

            res_opt = minimize(
                _val_and_grad,
                np.concatenate([z_cur, t_cur]),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": max_fev, "ftol": 1e-12, "gtol": 1e-8},
            )
            z_cur = res_opt.x[:N].copy()
            t_cur = np.maximum(res_opt.x[N:].copy(), 0.0)
            with torch.no_grad():
                s_nkl, _ = model.normalized_observed_spectra(
                    grid_bp,
                    torch.as_tensor(z_cur, device=ln_lam.device, dtype=ln_lam.dtype),
                    tau_atom=torch.as_tensor(
                        t_cur, device=ln_lam.device, dtype=ln_lam.dtype
                    ),
                    ref_rest_ln_grid=ref_rest_t,
                )
                S_nke_np = torch.einsum("nkl,enl->nke", s_nkl, w_enl_t).cpu().numpy()
            S_rnk = np.transpose(S_nke_np[:, :, eq_of_row], (2, 0, 1))
            A_pol = (L_stack[:, :, None] * S_rnk).reshape(n_rows, N * K)
            w_vec, rn = nnls(A_pol, y_all)
            cur_w = w_vec.reshape(N, K)
            cur_loss = float(rn * rn)

    return {
        "z_hat": z_cur,
        "tau_hat": t_cur,
        "w_hat": cur_w,
        "loss": cur_loss,
        "ref_rest_ln_grid": ref_rest_t.detach().clone(),
        "n_exposures_used": E,
        "n_broadband": sum(1 for eq in active_eqs if eq.kind == "broadband"),
        "n_spherex": sum(1 for eq in active_eqs if eq.kind == "spherex_lvf"),
    }


def predict_exposure_from_spectral_fit(
    model: RestFrameSpectralModel,
    atoms: SkyAtoms,
    z_hat: np.ndarray,
    tau_hat: np.ndarray,
    w_hat: np.ndarray,
    target: ExposureSpec | SpherexExposureBundle,
    *,
    filter_name: str | None = None,
    ln_lam: torch.Tensor | None = None,
    d_ln_lam: torch.Tensor | None = None,
    ref_rest_ln_grid: torch.Tensor | None = None,
    profile_background: bool = True,
    t0_yr: float = 0.0,
    device: str = "cpu",
    curve_dir: str | Path | None = None,
) -> tuple[np.ndarray, float]:
    """Predict a held-out broadband OR SPHEREx LVF exposure directly from fitted `(z, tau, w)`
    (`curve_dir`: measured broadband throughputs, see `build_broadband_bandpass_set`)."""
    if ln_lam is None or d_ln_lam is None:
        ln_lam, d_ln_lam = make_shared_ln_lambda_grid(
            dtype=model.comb_centers.dtype, device=str(model.comb_centers.device)
        )
    grid_bp = BandpassSet(
        ln_lam=ln_lam,
        d_ln_lam=d_ln_lam,
        trans=torch.ones((1, ln_lam.numel()), device=ln_lam.device, dtype=ln_lam.dtype),
        names=["_grid"],
    )
    N = atoms.n_atoms
    if isinstance(target, SpherexExposureBundle):
        exp = target.exposure
        trans_nl, _, _ = build_spherex_atom_lvf_trans(
            target, atoms.pos_sky, ln_lam, d_ln_lam, vel_sky=atoms.vel_sky, t0_yr=t0_yr
        )
    else:
        exp = target
        if not filter_name:
            raise ValueError(
                "filter_name is required when predicting a broadband ExposureSpec."
            )
        bb_bp = build_broadband_bandpass_set(
            [filter_name], ln_lam=ln_lam, d_ln_lam=d_ln_lam, curve_dir=curve_dir
        )
        trans_nl = bb_bp.trans[0:1].expand(N, -1).contiguous()

    with torch.no_grad():
        s_nkl, _ = model.normalized_observed_spectra(
            grid_bp,
            torch.as_tensor(z_hat, device=ln_lam.device, dtype=ln_lam.dtype),
            tau_atom=torch.as_tensor(tau_hat, device=ln_lam.device, dtype=ln_lam.dtype),
            ref_rest_ln_grid=ref_rest_ln_grid,
        )
        S_nk = torch.einsum("nkl,nl,l->nk", s_nkl, trans_nl, d_ln_lam).cpu().numpy()
    flux_n = np.einsum("nk,nk->n", w_hat, S_nk)

    H, W = exp.y.shape
    op = exp.f6_op or FreeFormFFTF6(exp.basis, H, W, device=device)
    exp.f6_op = op
    p_xy, C_det, _, f_fac = _atoms_to_detector(atoms, exp, t0_yr)
    S_mat = np.zeros((N, op.Q1), dtype=np.float64)
    S_mat[:, 0] = flux_n * f_fac
    sig_img = (
        op.forward(
            torch.as_tensor(p_xy, device=op.device, dtype=op.dtype),
            torch.as_tensor(C_det, device=op.device, dtype=op.dtype),
            torch.as_tensor(S_mat, device=op.device, dtype=op.dtype),
        )
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    if profile_background and np.any(exp.mask):
        w = np.where(
            exp.mask,
            1.0 / np.maximum(np.asarray(exp.var0, dtype=np.float64), 1e-30),
            0.0,
        )
        bg_hat = float(np.sum(w * (exp.y - sig_img)) / max(float(np.sum(w)), 1e-30))
    else:
        bg_hat = 0.0
    return sig_img + bg_hat, bg_hat
