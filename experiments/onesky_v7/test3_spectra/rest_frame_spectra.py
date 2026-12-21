"""Rest-Frame Spectral Latents (F1), Attenuation Path Depth, and SPHEREx LVF Bandpass Engine (Test 3).

Implements onesky.md §2.2 (F1), §2.3 (F4/F6), and §2.10 conventions:
- Common rest-frame spectral latents s_k(ln lambda_0) >= 0 as a non-negative Gaussian comb
  spanning broad continua and narrow line elements (differing only by width d_j).
- Exact analytical shift ln(1+z_n) and velocity spread sigma_{z,n} convolution in ln(lambda).
- Common attenuation curve a(ln lambda_0) >= 0 normalized over the observed rest-wavelength
  domain D_rest (min = 0, mean = 1 per §2.10).
- Exact v7 path depth tau_n^{path}(ln lambda):
    tau_n * a(ln lambda - ln(1+z_n))
    + T_0(r_n) * a(ln lambda)                        [observer layer, signed, zero area mean]
    + sum_{z' < z_n} T(r_n, z') * a(ln lambda - ln(1+z')) * d ln(1+z')  [strictly z' < z_n!]
- Arriving-light normalization Z_{nk} inside observed wavelength domain D so weights w_{nk}
  measure arriving photons inside D (never extrapolating unobserved wavelengths or unattenuated flux).
- Smooth bandpass & SPHEREx Linear Variable Filter (LVF) pixel-varying bandpass integrator
  S_{nk}(band_i) = int G_i(lambda) s_{nk}(ln lambda) d ln lambda, differentiable w.r.t.
  (z_n, sigma_{z,n}, tau_n, T_0, T, s_{kj}, a).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class BandpassSet:
    """Collection of instrument bandpasses / SPHEREx LVF channels on a shared ln(lambda) grid."""

    ln_lam: (
        torch.Tensor
    )  # (L,) log(lambda_um) quadrature grid spanning observed domain D
    d_ln_lam: torch.Tensor  # (L,) trapezoidal integration weights
    trans: (
        torch.Tensor
    )  # (C, L) non-negative bandpass transmission G_c(lambda) (normalized or raw)
    names: list[str]

    @property
    def n_channels(self) -> int:
        return int(self.trans.shape[0])

    @property
    def domain_ln_lam(self) -> tuple[float, float]:
        return float(self.ln_lam[0].item()), float(self.ln_lam[-1].item())


def make_spherex_lvf_bandpasses(
    *,
    lam_min_um: float = 0.75,
    lam_max_um: float = 5.0,
    n_channels: int = 102,
    resolving_power: float = 41.0,
    n_grid: int = 1024,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> BandpassSet:
    """Construct a realistic SPHEREx-like 102-channel R=41 LVF bandpass set covering 0.75-5.0 um."""
    dev = torch.device(device)
    ln_min = math.log(lam_min_um)
    ln_max = math.log(lam_max_um)
    ln_grid = torch.linspace(ln_min, ln_max, n_grid, device=dev, dtype=dtype)
    dl = (ln_max - ln_min) / max(n_grid - 1, 1)
    d_ln = torch.full((n_grid,), dl, device=dev, dtype=dtype)
    d_ln[0] *= 0.5
    d_ln[-1] *= 0.5

    centers = torch.linspace(
        ln_min + 0.01, ln_max - 0.01, n_channels, device=dev, dtype=dtype
    )
    # Gaussian LVF profile with FWHM = 1 / R in ln(lambda) -> sigma = 1 / (2.35482 * R)
    sig_ln = 1.0 / (2.354820045 * resolving_power)
    diff = ln_grid[None, :] - centers[:, None]
    raw = torch.exp(-0.5 * (diff / sig_ln) ** 2)
    # Normalize each channel to unit integral in d ln(lambda) so flat spectrum gives 1
    norms = (raw * d_ln[None, :]).sum(dim=1, keepdim=True).clamp(min=1e-30)
    trans = raw / norms
    names = [f"SPX_{i:03d}_{math.exp(float(c)):.3f}um" for i, c in enumerate(centers)]
    return BandpassSet(ln_lam=ln_grid, d_ln_lam=d_ln, trans=trans, names=names)


def make_broadband_filter_set(
    band_edges_um: list[tuple[str, float, float]],
    *,
    n_grid: int = 1024,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> BandpassSet:
    """Construct smooth top-hat broad-band imaging filters (e.g., JWST NIRCam F090W..F444W)."""
    dev = torch.device(device)
    lam_lo = min(a for _, a, _ in band_edges_um) * 0.92
    lam_hi = max(b for _, _, b in band_edges_um) * 1.08
    ln_grid = torch.linspace(
        math.log(lam_lo), math.log(lam_hi), n_grid, device=dev, dtype=dtype
    )
    dl = (math.log(lam_hi) - math.log(lam_lo)) / max(n_grid - 1, 1)
    d_ln = torch.full((n_grid,), dl, device=dev, dtype=dtype)
    d_ln[0] *= 0.5
    d_ln[-1] *= 0.5

    rows = []
    names = []
    for nm, a_um, b_um in band_edges_um:
        la, lb = math.log(a_um), math.log(b_um)
        edge = 0.015 * (lb - la)
        t = torch.sigmoid((ln_grid - la) / edge) * torch.sigmoid((lb - ln_grid) / edge)
        t = t / (t * d_ln).sum().clamp(min=1e-30)
        rows.append(t)
        names.append(nm)
    return BandpassSet(
        ln_lam=ln_grid, d_ln_lam=d_ln, trans=torch.stack(rows, dim=0), names=names
    )


class RestFrameSpectralModel(torch.nn.Module):
    """Differentiable rest-frame Gaussian-comb latents + common attenuation curve (onesky.md §2.2 F1)."""

    def __init__(
        self,
        n_latents: int,
        comb_centers_ln: torch.Tensor,  # (J,) rest ln(lambda_0 [um]) centers
        comb_widths_ln: torch.Tensor,  # (J,) rest widths d_j in ln(lambda_0)
        atten_knots_ln: torch.Tensor
        | None = None,  # (M_a,) rest ln(lambda_0) knots for curve a
        *,
        init_latent_logits: torch.Tensor | None = None,
        init_atten_raw: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.K = int(n_latents)
        self.register_buffer(
            "comb_centers", comb_centers_ln.to(device=dev, dtype=dtype)
        )
        self.register_buffer("comb_widths", comb_widths_ln.to(device=dev, dtype=dtype))
        self.J = int(comb_centers_ln.numel())

        if init_latent_logits is None:
            logits = torch.zeros((self.K, self.J), device=dev, dtype=dtype)
        else:
            logits = init_latent_logits.to(device=dev, dtype=dtype).clone()
        self.latent_logits = torch.nn.Parameter(logits)

        if atten_knots_ln is None:
            atten_knots_ln = torch.linspace(
                float(comb_centers_ln.min().item()) - 0.5,
                float(comb_centers_ln.max().item()) + 0.5,
                32,
                device=dev,
                dtype=dtype,
            )
        self.register_buffer("atten_knots", atten_knots_ln.to(device=dev, dtype=dtype))
        if init_atten_raw is None:
            # Smooth power-law-like start a(lam) ~ lam^-1.3 (just a start, not a constraint!)
            raw_a = torch.exp(-1.3 * self.atten_knots)
            raw_a = raw_a - raw_a.min() + 0.05
            init_atten_raw = torch.log(torch.expm1(raw_a).clamp(min=1e-6))
        self.atten_raw = torch.nn.Parameter(
            init_atten_raw.to(device=dev, dtype=dtype).clone()
        )

    def latent_comb_weights(self) -> torch.Tensor:
        """Non-negative comb weights s_{kj} >= 0 summing to 1 per latent k."""
        return F.softmax(self.latent_logits, dim=-1)  # (K, J)

    def eval_attenuation_curve(
        self,
        ln_lam0: torch.Tensor,
        *,
        ref_rest_ln_grid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate common attenuation curve a(ln lambda_0) >= 0 normalized over observed rest wavelengths.

        Section 2.10 convention: min(a) == 0 and mean(a) == 1 over `ref_rest_ln_grid`
        (or over `atten_knots` if omitted) — never tied to a fixed 0.55 um wavelength!
        """
        a_knots = F.softplus(self.atten_raw)
        # Linear interpolation on uniform knot grid
        k0 = self.atten_knots[0]
        k1 = self.atten_knots[-1]
        M = self.atten_knots.numel()

        def _interp(x: torch.Tensor) -> torch.Tensor:
            t = ((x - k0) / (k1 - k0).clamp(min=1e-12) * (M - 1)).clamp(
                0.0, float(M - 1) - 1e-9
            )
            i0 = torch.floor(t).long()
            i1 = (i0 + 1).clamp(max=M - 1)
            frac = t - i0.to(x.dtype)
            return a_knots[i0] * (1.0 - frac) + a_knots[i1] * frac

        ref_g = self.atten_knots if ref_rest_ln_grid is None else ref_rest_ln_grid
        a_ref = _interp(ref_g)
        a_min = a_ref.min()
        a_mean = (a_ref - a_min).mean().clamp(min=1e-12)
        val = (_interp(ln_lam0) - a_min).clamp(min=0.0) / a_mean
        return val

    def path_optical_depth(
        self,
        ln_lam: torch.Tensor,  # (L,)
        z_atom: torch.Tensor,  # (N,) signed redshift z_n > -1
        tau_atom: torch.Tensor,  # (N,) >= 0 intrinsic depth
        *,
        T0_observer: torch.Tensor
        | None = None,  # (N,) signed observer layer (zero area mean!)
        fg_z_layers: torch.Tensor
        | None = None,  # (Z_fg,) foreground layer redshifts z'
        fg_T_layers: torch.Tensor
        | None = None,  # (N, Z_fg) >= 0 foreground depth * d ln(1+z')
        ref_rest_ln_grid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact v7 path optical depth tau_n^{path}(ln lambda) (onesky.md §2.2).

        Strictly separates signed observer layer T_0(r_n) from foreground layers at strictly
        smaller shift (z' < z_n), so blue-shifted atoms (z_n < 0) NEVER suffer negative-depth
        amplification and foreground ordering is invariant to relabelling the zero of redshift!
        """
        N = z_atom.shape[0]
        L = ln_lam.shape[0]
        shift_n = torch.log1p(z_atom.clamp(min=-0.99))  # (N,)
        # 1. Intrinsic depth at atom's own redshift
        rest_n = ln_lam[None, :] - shift_n[:, None]  # (N, L)
        tau_path = tau_atom.clamp(min=0.0)[:, None] * self.eval_attenuation_curve(
            rest_n, ref_rest_ln_grid=ref_rest_ln_grid
        )

        # 2. Observer layer T_0(r_n) * a(ln lambda) (signed, zero area mean per §2.10)
        if T0_observer is not None:
            a_obs = self.eval_attenuation_curve(
                ln_lam, ref_rest_ln_grid=ref_rest_ln_grid
            )  # (L,)
            tau_path = tau_path + T0_observer[:, None] * a_obs[None, :]

        # 3. Foreground-in-shift integral strictly over z' < z_n (negative shifts included!)
        if (
            fg_z_layers is not None
            and fg_T_layers is not None
            and fg_z_layers.numel() > 0
        ):
            shift_fg = torch.log1p(fg_z_layers.clamp(min=-0.99))  # (Z_fg,)
            # Indicator: layer z' lies in front of atom n iff shift_fg < shift_n strictly!
            in_front = (shift_fg[None, :] < shift_n[:, None]).to(
                ln_lam.dtype
            )  # (N, Z_fg)
            rest_fg = ln_lam[None, :] - shift_fg[:, None]  # (Z_fg, L)
            a_fg = self.eval_attenuation_curve(
                rest_fg, ref_rest_ln_grid=ref_rest_ln_grid
            )  # (Z_fg, L)
            eff_T = fg_T_layers.clamp(min=0.0) * in_front  # (N, Z_fg)
            tau_path = tau_path + eff_T @ a_fg

        assert tau_path.shape == (N, L)
        return tau_path

    def normalized_observed_spectra(
        self,
        bandpasses: BandpassSet,
        z_atom: torch.Tensor,  # (N,)
        sigma_z: torch.Tensor | None = None,  # (N,) >= 0 velocity spread in ln(lambda)
        tau_atom: torch.Tensor | None = None,  # (N,) >= 0
        *,
        T0_observer: torch.Tensor | None = None,
        fg_z_layers: torch.Tensor | None = None,
        fg_T_layers: torch.Tensor | None = None,
        ref_rest_ln_grid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute arriving-light-normalized spectra s_{nk}(ln lambda) (N, K, L) and Z_{nk} (N, K).

        Every s_{nk} satisfies int_D s_{nk}(ln lambda) d ln lambda == 1.0 identically!
        """
        ln_lam = bandpasses.ln_lam  # (L,)
        d_ln = bandpasses.d_ln_lam  # (L,)
        if sigma_z is None:
            sigma_z = torch.zeros_like(z_atom)
        if tau_atom is None:
            tau_atom = torch.zeros_like(z_atom)

        shift_n = torch.log1p(z_atom.clamp(min=-0.99))  # (N,)
        # Exact closed-form shift & Gaussian spread on the rest-frame comb:
        # center_{n,j} = comb_centers[j] + shift_n[n]
        # var_{n,j}    = comb_widths[j]^2 + sigma_z[n]^2
        mu_nj = self.comb_centers[None, :] + shift_n[:, None]  # (N, J)
        var_nj = (self.comb_widths[None, :] ** 2) + (sigma_z[:, None] ** 2)  # (N, J)
        inv_std = torch.rsqrt(var_nj.clamp(min=1e-12))
        diff = ln_lam[None, None, :] - mu_nj[:, :, None]  # (N, J, L)
        gauss = (inv_std[:, :, None] / math.sqrt(2.0 * math.pi)) * torch.exp(
            -0.5 * (diff * inv_std[:, :, None]) ** 2
        )  # (N, J, L)

        s_kj = self.latent_comb_weights()  # (K, J)
        raw_nkl = torch.einsum("kj,njl->nkl", s_kj, gauss)  # (N, K, L)

        # Reference rest-wavelength range observed by this dataset for §2.10 curve normalization
        if ref_rest_ln_grid is None:
            ref_rest = torch.linspace(
                float(ln_lam[0].item() - shift_n.max().item()),
                float(ln_lam[-1].item() - shift_n.min().item()),
                64,
                device=ln_lam.device,
                dtype=ln_lam.dtype,
            )
        else:
            ref_rest = ref_rest_ln_grid.to(device=ln_lam.device, dtype=ln_lam.dtype)
        tau_path = self.path_optical_depth(
            ln_lam,
            z_atom,
            tau_atom,
            T0_observer=T0_observer,
            fg_z_layers=fg_z_layers,
            fg_T_layers=fg_T_layers,
            ref_rest_ln_grid=ref_rest,
        )  # (N, L)
        att_nkl = raw_nkl * torch.exp(-tau_path)[:, None, :]  # (N, K, L)
        Z_nk = (att_nkl * d_ln[None, None, :]).sum(dim=-1).clamp(min=1e-30)  # (N, K)
        s_nk = att_nkl / Z_nk[:, :, None]
        return s_nk, Z_nk

    def channel_response(
        self,
        bandpasses: BandpassSet,
        z_atom: torch.Tensor,
        sigma_z: torch.Tensor | None = None,
        tau_atom: torch.Tensor | None = None,
        *,
        T0_observer: torch.Tensor | None = None,
        fg_z_layers: torch.Tensor | None = None,
        fg_T_layers: torch.Tensor | None = None,
        ref_rest_ln_grid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate s_{nk}(ln lambda) over every bandpass/LVF channel -> S_{n,k,c} (N, K, C)."""
        s_nk, _ = self.normalized_observed_spectra(
            bandpasses,
            z_atom,
            sigma_z,
            tau_atom,
            T0_observer=T0_observer,
            fg_z_layers=fg_z_layers,
            fg_T_layers=fg_T_layers,
            ref_rest_ln_grid=ref_rest_ln_grid,
        )
        # S_{n,k,c} = sum_l s_{nk}(l) * G_c(l) * d_ln_l
        return torch.einsum(
            "nkl,cl,l->nkc", s_nk, bandpasses.trans, bandpasses.d_ln_lam
        )


def fit_atom_redshift_and_weights(
    model: RestFrameSpectralModel,
    bandpasses: BandpassSet,
    y_obs: np.ndarray,  # (C,) observed channel fluxes for one atom
    var_obs: np.ndarray,  # (C,) channel variances
    *,
    z_grid: np.ndarray | None = None,
    n_polish: int = 20,
) -> dict[str, Any]:
    """Coarse-grid + gradient polish fit of (z_n, w_{nk} >= 0) against fixed common latents (F1)."""
    from scipy.optimize import nnls

    if z_grid is None:
        z_grid = np.linspace(-0.02, 2.0, 203)
    inv_sig = 1.0 / np.sqrt(np.maximum(var_obs, 1e-30))
    y_w = y_obs * inv_sig

    with torch.no_grad():
        zt = torch.as_tensor(
            z_grid, dtype=bandpasses.ln_lam.dtype, device=bandpasses.ln_lam.device
        )
        S_grid = model.channel_response(bandpasses, zt).cpu().numpy()  # (G, K, C)

    best_chi2 = float("inf")
    best_z = 0.0
    best_w = np.zeros(model.K, dtype=np.float64)
    for gi, zv in enumerate(z_grid):
        A = S_grid[gi].T * inv_sig[:, None]  # (C, K)
        w_hat, rnorm = nnls(A, y_w)
        c2 = float(rnorm * rnorm)
        if c2 < best_chi2:
            best_chi2 = c2
            best_z = float(zv)
            best_w = w_hat

    # Continuous differentiable polish of z_n holding w_hat (with alternating NNLS)
    z_param = torch.tensor([best_z], dtype=bandpasses.ln_lam.dtype, requires_grad=True)
    y_t = torch.as_tensor(y_obs, dtype=bandpasses.ln_lam.dtype)
    iv_t = torch.as_tensor(
        1.0 / np.maximum(var_obs, 1e-30), dtype=bandpasses.ln_lam.dtype
    )
    opt = torch.optim.Adam([z_param], lr=5e-3)
    w_t = torch.as_tensor(best_w, dtype=bandpasses.ln_lam.dtype)
    for step in range(n_polish):
        opt.zero_grad()
        S_z = model.channel_response(bandpasses, z_param)[0]  # (K, C)
        mu = w_t @ S_z
        loss = torch.sum(iv_t * (y_t - mu) ** 2)
        loss.backward()
        opt.step()
        if (step + 1) % 5 == 0:
            with torch.no_grad():
                A = (
                    model.channel_response(bandpasses, z_param)[0].cpu().numpy().T
                    * inv_sig[:, None]
                )
                best_w, rnorm = nnls(A, y_w)
                w_t = torch.as_tensor(best_w, dtype=bandpasses.ln_lam.dtype)
                best_chi2 = float(rnorm * rnorm)

    return {
        "z_hat": float(z_param.detach().item()),
        "w_hat": best_w,
        "chi2": best_chi2,
    }


def fit_joint_blend_redshifts_and_weights(
    model: RestFrameSpectralModel,
    bandpasses: BandpassSet,
    G_channels: np.ndarray,  # (C, N, N) flux-space Fisher matrices M_e^T W_e M_e
    b_channels: np.ndarray,  # (C, N) flux-space RHS M_e^T W_e (y_e - bg_e)
    *,
    z_grid: np.ndarray | None = None,
    tau_grid: np.ndarray | None = None,
    n_sweeps: int = 3,
    n_polish: int = 25,
) -> dict[str, Any]:
    """Exact flux-space joint (z_n, tau_n, w_{nk} >= 0) deblending across blended instruments (§2.6 Slide).

    Uses exact low-rank spectral whitening of each channel's normal matrix G_c = L_c^T L_c
    (works cleanly even when rank(G_c) < N, e.g. multiple JWST galaxies inside ONE SPHEREx pixel!)
    so the exact pixel-space log-likelihood of the entire blend is evaluated in microseconds.
    """
    from scipy.optimize import nnls

    G_c = np.asarray(G_channels, dtype=np.float64)
    b_c = np.asarray(b_channels, dtype=np.float64)
    C, N, _ = G_c.shape
    K = model.K

    if z_grid is None:
        z_grid = np.linspace(-0.02, 2.5, 127)
    if tau_grid is None:
        tau_grid = np.array([0.0, 0.4, 0.8, 1.4], dtype=np.float64)

    # Precompute exact whitened factors L_c (r_c, N) and targets y_eff_c (r_c,) per channel
    L_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    ch_idx_list: list[int] = []
    for c in range(C):
        Gc = 0.5 * (G_c[c] + G_c[c].T)
        ev, U = np.linalg.eigh(Gc)
        ev_max = float(np.max(ev)) if ev.size else 0.0
        if ev_max <= 1e-24:
            continue
        keep = ev > 1e-12 * ev_max
        sq = np.sqrt(ev[keep])
        Lc = sq[:, None] * U[:, keep].T  # (r_c, N)
        yc = (U[:, keep].T @ b_c[c]) / sq  # (r_c,)
        L_list.append(Lc)
        y_list.append(yc)
        ch_idx_list.append(c)

    y_all = np.concatenate(y_list, axis=0)
    L_stack = np.concatenate(L_list, axis=0)  # (n_rows, N)
    ch_of_row = np.concatenate(
        [np.full(Lc.shape[0], c, dtype=np.int64) for Lc, c in zip(L_list, ch_idx_list)]
    )
    n_rows = int(y_all.shape[0])

    # Precompute channel response table S_table (Gz*Gt, K, C) once!
    zz_mesh, tt_mesh = np.meshgrid(z_grid, tau_grid, indexing="ij")
    z_flat = zz_mesh.ravel()
    t_flat = tt_mesh.ravel()
    with torch.no_grad():
        S_flat = (
            model.channel_response(
                bandpasses,
                torch.as_tensor(z_flat, dtype=bandpasses.ln_lam.dtype),
                tau_atom=torch.as_tensor(t_flat, dtype=bandpasses.ln_lam.dtype),
            )
            .cpu()
            .numpy()
        )  # (Gz*Gt, K, C)
    n_grid = S_flat.shape[0]
    # Pre-gather per-row spectral basis: S_flat_rows[gi, r, k] = S_flat[gi, k, ch_of_row[r]]
    S_flat_rows = np.transpose(
        S_flat[:, :, ch_of_row], (0, 2, 1)
    )  # (n_grid, n_rows, K)

    def _build_design(S_nkc: np.ndarray) -> np.ndarray:
        # S_nkc[:, :, ch_of_row] -> (N, K, n_rows); transpose -> (n_rows, N, K)
        S_rnk = np.transpose(S_nkc[:, :, ch_of_row], (2, 0, 1))
        return (L_stack[:, :, None] * S_rnk).reshape(n_rows, N * K)

    def _solve_w_and_loss(S_nkc: np.ndarray) -> tuple[np.ndarray, float]:
        w_vec, rnorm = nnls(_build_design(S_nkc), y_all)
        return w_vec.reshape(N, K), float(rnorm * rnorm)

    # Initialize each atom from its exact Schur-complement marginal estimate (onesky.md §2.7):
    # f_hat_{c,n} = (G_c^{-1} b_c)_n with exact marginal precision I_marg_{c,n} = 1 / (G_c^{-1})_{nn}
    # (only on channels where I_marg / G_nn > 1e-4, avoiding blended-sum bias in coarse instruments!)
    cur_idx = np.zeros(N, dtype=np.int64)
    f_marg = np.zeros((C, N), dtype=np.float64)
    prec_marg = np.zeros((C, N), dtype=np.float64)
    for c in range(C):
        Gc = 0.5 * (G_c[c] + G_c[c].T)
        g_diag = np.diag(Gc)
        if float(np.max(g_diag)) <= 1e-24:
            continue
        ev, U = np.linalg.eigh(Gc)
        ev_max = float(np.max(ev))
        if float(np.min(ev)) > 1e-8 * ev_max:
            G_inv = (U / ev[None, :]) @ U.T
            f_c = G_inv @ b_c[c]
            inv_d = np.diag(G_inv)
            ok_c = (inv_d > 1e-30) & (g_diag > 1e-24)
            imarg = np.where(ok_c, 1.0 / np.maximum(inv_d, 1e-30), 0.0)
            kept = ok_c & ((imarg / np.maximum(g_diag, 1e-30)) > 1e-4)
            f_marg[c, kept] = f_c[kept]
            prec_marg[c, kept] = imarg[kept]

    for n in range(N):
        ok_n = prec_marg[:, n] > 1e-24
        if not np.any(ok_n):
            ok_n = G_c[:, n, n] > 1e-24
            if np.any(ok_n):
                f_marg[ok_n, n] = b_c[ok_n, n] / G_c[ok_n, n, n]
                prec_marg[ok_n, n] = G_c[ok_n, n, n]
        if np.any(ok_n):
            y_n = f_marg[ok_n, n]
            inv_s = np.sqrt(prec_marg[ok_n, n])
            best_c2 = float("inf")
            for gi in range(n_grid):
                A_n = S_flat[gi][:, ok_n].T * inv_s[:, None]
                _, rn = nnls(A_n, y_n * inv_s)
                if rn * rn < best_c2:
                    best_c2 = float(rn * rn)
                    cur_idx[n] = gi

    cur_S = S_flat[cur_idx]  # (N, K, C)
    cur_w, cur_loss = _solve_w_and_loss(cur_S)

    # Coordinate sweeps + exact pairwise swap moves over atoms in the blend:
    # Pairwise swaps eliminate permutation local minima when two blended atoms start swapped!
    for _ in range(n_sweeps):
        improved = False
        for n in range(N):
            best_gi = int(cur_idx[n])
            best_loss = cur_loss
            best_w = cur_w
            A_work = _build_design(cur_S)
            Ln = L_stack[:, n : n + 1]  # (n_rows, 1)
            c0, c1 = n * K, (n + 1) * K
            for gi in range(n_grid):
                A_work[:, c0:c1] = Ln * S_flat_rows[gi]
                w_vec, rn = nnls(A_work, y_all)
                loss_tr = float(rn * rn)
                if loss_tr < best_loss - 1e-9:
                    best_loss = loss_tr
                    best_gi = gi
                    best_w = w_vec.reshape(N, K)
            if best_gi != int(cur_idx[n]):
                cur_idx[n] = best_gi
                cur_S[n] = S_flat[best_gi]
                cur_w = best_w
                cur_loss = best_loss
                improved = True

        # Pairwise swap check across all atom pairs in the blend
        for i in range(N):
            for j in range(i + 1, N):
                if cur_idx[i] == cur_idx[j]:
                    continue
                sw_idx = cur_idx.copy()
                sw_idx[i], sw_idx[j] = cur_idx[j], cur_idx[i]
                sw_S = S_flat[sw_idx]
                w_sw, loss_sw = _solve_w_and_loss(sw_S)
                if loss_sw < cur_loss - 1e-9:
                    cur_idx = sw_idx
                    cur_S = sw_S
                    cur_w = w_sw
                    cur_loss = loss_sw
                    improved = True
        if not improved:
            break

    # Continuous differentiable polish of (z_n, tau_n) with L-BFGS-B + alternating exact NNLS weights
    if n_polish > 0:
        from scipy.optimize import minimize

        z_cur = z_flat[cur_idx].astype(np.float64).copy()
        t_cur = np.maximum(t_flat[cur_idx].astype(np.float64).copy(), 0.0)
        L_tensors = [
            torch.as_tensor(Lc, dtype=bandpasses.ln_lam.dtype) for Lc in L_list
        ]
        y_tensors = [
            torch.as_tensor(yc, dtype=bandpasses.ln_lam.dtype) for yc in y_list
        ]
        n_outer = max(1, min(4, n_polish // 5))
        max_fev = max(8, n_polish // n_outer)
        bounds = [(-0.9, 15.0)] * N + [(0.0, 20.0)] * N

        for _ in range(n_outer):
            w_t = torch.as_tensor(cur_w, dtype=bandpasses.ln_lam.dtype)

            def _val_and_grad(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
                zp = torch.tensor(
                    x_vec[:N], dtype=bandpasses.ln_lam.dtype, requires_grad=True
                )
                tp = torch.tensor(
                    x_vec[N:], dtype=bandpasses.ln_lam.dtype, requires_grad=True
                )
                S_cur = model.channel_response(bandpasses, zp, tau_atom=tp)
                f_nc = torch.einsum("nk,nkc->nc", w_t, S_cur)
                loss_t = torch.tensor(0.0, dtype=bandpasses.ln_lam.dtype)
                for Lc_t, yc_t, c in zip(L_tensors, y_tensors, ch_idx_list):
                    r_c = Lc_t @ f_nc[:, c] - yc_t
                    loss_t = loss_t + torch.sum(r_c * r_c)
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
                S_np = (
                    model.channel_response(
                        bandpasses,
                        torch.as_tensor(z_cur, dtype=bandpasses.ln_lam.dtype),
                        tau_atom=torch.as_tensor(t_cur, dtype=bandpasses.ln_lam.dtype),
                    )
                    .cpu()
                    .numpy()
                )
            cur_w, cur_loss = _solve_w_and_loss(S_np)
    else:
        z_cur = z_flat[cur_idx].astype(np.float64).copy()
        t_cur = np.maximum(t_flat[cur_idx].astype(np.float64).copy(), 0.0)

    return {
        "z_hat": z_cur,
        "tau_hat": t_cur,
        "w_hat": cur_w,
        "loss": cur_loss,
    }
