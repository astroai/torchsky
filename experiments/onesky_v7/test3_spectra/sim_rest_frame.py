"""Simulated blended JWST broadband + SPHEREx LVF exposures for the learned rest-frame spectra (Test 3).

A field of N atoms in a +-16" box seen by sharp broadband exposures (separated sources) and by SPHEREx-like
exposures (6.2" pixels: every source blended) whose linear-variable filter puts each atom at its own
wavelength. The truth templates differ from the hand-typed starting guess in the way the 28 Nov real run
pointed to: the old-population template's stellar bump sits at 1.6 um, not ~1.35-1.45 um; the star-forming
template has other line ratios. Pixel data are drawn with Gaussian noise and a free background pedestal, and
reduced to the same background-profiled whitened normal equations as `spherex_joint_operator`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from rest_frame_spectra import BandpassSet, RestFrameSpectralModel
from learned_rest_frame import LearnedRestFrameSpectra, NuisanceBlock
from smacs_templates import make_smacs_four_latent_spectral_model

BROADBAND_EDGES_UM = {
    "F090W": (0.795, 1.005),
    "F150W": (1.331, 1.668),
    "F200W": (1.755, 2.227),
    "F277W": (2.423, 3.132),
    "F444W": (3.881, 4.982),
    "F1000W": (9.02, 10.89),
}


@dataclass
class SimNormalEq:
    """Duck-type of `spherex_joint_operator.ExposureNormalEq` (the fields the population fit reads)."""

    name: str
    kind: str
    G: np.ndarray
    b: np.ndarray
    trans_nl: torch.Tensor
    L_factor: np.ndarray
    y_target: np.ndarray
    # free-flux fit of this exposure alone (every atom its own flux): residual chi2 and degrees of freedom
    chi2_free: float = float("nan")
    dof_free: int = 0
    group: str = ""
    # raw blocks when the model has per-atom shape nuisance columns (`learned_rest_frame.profile_nuisance`)
    nuisance: NuisanceBlock | None = None


def whitened_normal_eq(
    M: np.ndarray,
    y: np.ndarray,
    var: np.ndarray,
    trans_nl: torch.Tensor,
    *,
    name: str,
    kind: str,
    bg_free: bool = True,
    group: str = "",
    D: np.ndarray | None = None,
) -> SimNormalEq:
    """Background-profiled normal equations of one exposure (same algebra as `build_exposure_normal_eq`), with
    the residual chi2 and degrees of freedom of the free-flux fit (`chi2_free`, `dof_free`).

    With nuisance columns `D` (P, K) the returned (G, b) profile their amplitudes for this exposure alone and
    `nuisance` keeps the raw blocks, so that a group's exposures can share them (`profile_nuisance`)."""
    wv = 1.0 / np.maximum(var, 1e-30)
    n_pix = int(np.count_nonzero(wv > 0))
    if bg_free:
        ws = wv.sum()
        M = M - (wv[:, None] * M).sum(0)[None, :] / ws
        y = y - float(wv @ y) / ws
        if D is not None:
            D = D - (wv[:, None] * D).sum(0)[None, :] / ws
    if D is not None:
        WD = D * wv[:, None]
        nb = NuisanceBlock(
            G_ff=M.T @ (M * wv[:, None]),
            b_f=(M * wv[:, None]).T @ y,
            G_fd=M.T @ WD,
            G_dd=D.T @ WD,
            b_d=WD.T @ y,
            yWy=float(wv @ (y * y)),
            n_pix=n_pix,
            n_bg=int(bg_free),
        )
        G, b, chi2, dof = nb.profile()
        ev, U = np.linalg.eigh(G)
        keep = ev > 1e-12 * max(float(ev.max()), 1e-300)
        sq = np.sqrt(ev[keep])
        return SimNormalEq(
            name=name,
            kind=kind,
            G=G,
            b=b,
            trans_nl=trans_nl,
            L_factor=sq[:, None] * U[:, keep].T,
            y_target=(U[:, keep].T @ b) / sq,
            chi2_free=chi2,
            dof_free=dof,
            group=group,
            nuisance=nb,
        )
    WM = M * wv[:, None]
    G = 0.5 * (M.T @ WM + WM.T @ M)
    b = WM.T @ y
    ev, U = np.linalg.eigh(G)
    keep = ev > 1e-12 * max(float(ev.max()), 1e-300)
    sq = np.sqrt(ev[keep])
    y_t = (U[:, keep].T @ b) / sq
    return SimNormalEq(
        name=name,
        kind=kind,
        G=G,
        b=b,
        trans_nl=trans_nl,
        L_factor=sq[:, None] * U[:, keep].T,
        y_target=y_t,
        chi2_free=float(wv @ (y * y) - y_t @ y_t),
        dof_free=n_pix - int(bg_free) - int(keep.sum()),
        group=group,
    )


def make_truth_templates(dtype: torch.dtype = torch.float64) -> RestFrameSpectralModel:
    """Templates the sky is drawn from: the hand-typed set mapped onto the learnable basis, with the corrections
    the real run pointed to. The old-population continuum peaks at the 1.6 um H- opacity minimum with a
    4000 A break (the hand-typed one peaks near 1.4 um), and the star-forming template has other line ratios."""
    m = LearnedRestFrameSpectra.from_templates(
        make_smacs_four_latent_spectral_model(dtype=dtype)
    )
    nc = m.n_cont
    with torch.no_grad():
        u = m.comb_centers[:nc]
        logw = m.latent_logits.clone()
        old = -0.5 * ((u - math.log(1.6)) / 0.55) ** 2 + torch.log(
            0.2 + 0.8 * torch.sigmoid((u - math.log(0.40)) / 0.03)
        )
        logw[0, :nc] = old
        logw[0, nc:] = old.max() - 9.0  # no lines in the old population
        names = m.component_names
        for line, delta in (("Ha", -1.0), ("[OIII]5008", 1.0), ("Paa", -0.5)):
            if line in names:
                logw[1, names.index(line)] += delta
        m.latent_logits.copy_(logw)
    return m


def _gauss_cols(
    px: np.ndarray, pos: np.ndarray, sigma: float | np.ndarray, pix: float
) -> np.ndarray:
    """Unit-flux Gaussian columns (P, N) of width `sigma` (scalar or per atom), pixel-integrated by midpoint."""
    d2 = ((px[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    s2 = np.broadcast_to(np.asarray(sigma, np.float64) ** 2, (pos.shape[0],))[None, :]
    return (pix * pix) * np.exp(-0.5 * d2 / s2) / (2.0 * math.pi * s2)


def _gauss_size_modes(
    px: np.ndarray, pos: np.ndarray, sigma: np.ndarray, pix: float, order: int
) -> np.ndarray:
    """Derivatives of the unit-flux Gaussian columns with respect to t = ln sigma^2, orders 1..`order`
    (P, N * order, atom-major per order): g (u - 1) and g ((u - 1)^2 - u), u = d^2 / (2 sigma^2). Each
    integrates to zero flux, so their amplitudes change an atom's size, not its flux."""
    if order not in (1, 2):
        raise ValueError("size modes of order 1 or 2")
    g = _gauss_cols(px, pos, sigma, pix)
    d2 = ((px[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    u = 0.5 * d2 / (np.asarray(sigma, np.float64) ** 2)[None, :]
    modes = [g * (u - 1.0)]
    if order == 2:
        modes.append(g * ((u - 1.0) ** 2 - u))
    return np.concatenate(modes, axis=1)


def _grid_pixels(half: float, pix: float, rng: np.random.Generator) -> np.ndarray:
    off = rng.uniform(-0.5, 0.5, 2) * pix
    c = np.arange(-half, half + 1e-9, pix)
    xx, yy = np.meshgrid(c + off[0], c + off[1], indexing="xy")
    return np.stack([xx.ravel(), yy.ravel()], -1)


@dataclass
class SimField:
    pos: np.ndarray  # (N, 2) arcsec
    z: np.ndarray
    tau: np.ndarray
    w: np.ndarray  # (N, K) true template weights (flux units)
    is_cluster: np.ndarray
    is_star: np.ndarray
    train: list[SimNormalEq]
    heldout: list[SimNormalEq]
    ln_lam: torch.Tensor
    d_ln_lam: torch.Tensor
    ref_rest: torch.Tensor
    truth: RestFrameSpectralModel
    # the atoms the scores are taken over (the faint neighbours, when fitted, are not scored)
    is_primary: np.ndarray | None = None
    # fitted Gaussian width of every fitted atom per broadband filter (with `bb_size_iters`)
    bb_sigma: dict[str, np.ndarray] | None = None


def make_sim_field(
    *,
    n_atoms: int = 30,
    n_cluster: int = 12,
    n_star: int = 3,
    n_spx_train: int = 48,
    n_spx_held: int = 12,
    bb_per_filter: int = 2,
    spx_snr: float = 8.0,
    bb_snr: float = 60.0,
    half_arcsec: float = 16.0,
    seed: int = 0,
    n_grid: int = 768,
    n_hidden: int = 0,
    fit_hidden: bool = False,
    bb_shape_error: float = 0.0,
    bb_size_modes: int = 0,
    bb_size_iters: int = 0,
) -> SimField:
    """A blended field of `n_atoms` scored sources (cluster members, stars, field galaxies) seen by broadband
    and SPHEREx-like exposures, as exact whitened normal equations.

    `n_hidden` faint neighbours (a decade fainter than the scored sources, anywhere in the box) add their light
    to every exposure. With `fit_hidden=False` they are left out of the fitted atoms, as the real 3 Dec run
    left out the Stage-One atoms below its flux cut; with `fit_hidden=True` they are fitted too (and returned
    after the scored atoms, `is_primary` False).

    `bb_shape_error` > 0 gives the galaxies sizes (0.1-0.4" Gaussian sigma) that change with wavelength in
    the broadband data, r_nb = r_n exp(g_n ln(lambda_b / 2 um)) with g_n ~ N(0, bb_shape_error), while the
    fitted columns keep each galaxy's size at 2 um: a scene model with the right mean shape but wrong colour
    gradients, so every band's free-flux fit is biased by its own factor (as the SMACS JWST fits, at reduced
    chi2 ~350). SPHEREx pixels (6") do not resolve the sizes.

    `bb_size_modes` = 1 or 2 gives every fitted atom's broadband columns size modes of that order
    (`_gauss_size_modes`) as nuisance columns: a scene model that fits each atom's size per filter.
    `bb_size_iters` > 0 first recentres each atom's size per filter by that many Gauss-Newton steps, so the
    modes expand around the fitted size, not the 2 um one (`SimField.bb_sigma` holds the fitted widths)."""
    rng = np.random.default_rng(seed)
    dt = torch.float64
    lo, hi = math.log(0.72), math.log(11.5)
    ln_lam = torch.linspace(lo, hi, n_grid, dtype=dt)
    d_ln = torch.full((n_grid,), (hi - lo) / (n_grid - 1), dtype=dt)
    d_ln[0] *= 0.5
    d_ln[-1] *= 0.5
    ref_rest = torch.linspace(lo - math.log(3.6), hi, 64, dtype=dt)
    truth = make_truth_templates(dt)
    K = truth.K

    N = n_atoms
    pos = rng.uniform(-0.8 * half_arcsec, 0.8 * half_arcsec, (N, 2))
    z = rng.uniform(0.15, 2.2, N)
    tau = rng.choice([0.0, 0.3, 0.7], N)
    w = rng.dirichlet(np.ones(K) * 0.6, N)
    is_cluster = np.zeros(N, bool)
    is_star = np.zeros(N, bool)
    is_cluster[:n_cluster] = True
    z[:n_cluster] = 0.39 + rng.normal(0, 0.004, n_cluster)
    tau[:n_cluster] = 0.0
    w[:n_cluster] = np.array([0.85, 0.05, 0.05, 0.05]) + rng.uniform(
        0, 0.05, (n_cluster, K)
    )
    s0, s1 = n_cluster, n_cluster + n_star
    is_star[s0:s1] = True
    z[s0:s1] = 0.0
    tau[s0:s1] = 0.0
    w[s0:s1] = np.array([0.0, 0.0, 0.0, 1.0])
    w = w / w.sum(1, keepdims=True)
    amp = 10 ** rng.uniform(0.0, 1.0, N)  # one decade of brightness
    w = w * amp[:, None]
    if n_hidden > 0:
        # drawn after the scored sources, so a field with neighbours has the same scored sources
        rng_h = np.random.default_rng(seed + 7919)
        pos = np.concatenate(
            [pos, rng_h.uniform(-half_arcsec, half_arcsec, (n_hidden, 2))]
        )
        z = np.concatenate([z, rng_h.uniform(0.15, 2.2, n_hidden)])
        tau = np.concatenate([tau, rng_h.choice([0.0, 0.3, 0.7], n_hidden)])
        w_h = rng_h.dirichlet(np.ones(K) * 0.6, n_hidden)
        w_h[:, 3] = 0.0  # galaxies
        w_h = (
            w_h
            / w_h.sum(1, keepdims=True)
            * 10 ** rng_h.uniform(-1.0, 0.0, n_hidden)[:, None]
        )
        w = np.concatenate([w, w_h])
        is_cluster = np.concatenate([is_cluster, np.zeros(n_hidden, bool)])
        is_star = np.concatenate([is_star, np.zeros(n_hidden, bool)])
    n_scored = N
    N = N + n_hidden
    n_fit = N if fit_hidden else n_scored
    size = np.zeros(N)
    grad = np.zeros(N)
    if bb_shape_error > 0:
        rng_s = np.random.default_rng(seed + 104729)
        size = rng_s.uniform(0.1, 0.4, N) * ~is_star
        grad = rng_s.normal(0.0, bb_shape_error, N)

    gb = BandpassSet(
        ln_lam=ln_lam,
        d_ln_lam=d_ln,
        trans=torch.ones((1, n_grid), dtype=dt),
        names=["_"],
    )
    with torch.no_grad():
        s_nkl, _ = truth.normalized_observed_spectra(
            gb,
            torch.as_tensor(z),
            tau_atom=torch.as_tensor(tau),
            ref_rest_ln_grid=ref_rest,
        )

    def flux_of(trans_nl: torch.Tensor) -> np.ndarray:
        S = torch.einsum("nkl,nl,l->nk", s_nkl, trans_nl, d_ln).numpy()
        return (w * S).sum(1)

    def bb_trans(name: str) -> torch.Tensor:
        a, b = BROADBAND_EDGES_UM[name]
        la, lb = math.log(a), math.log(b)
        e = 0.015 * (lb - la)
        t = torch.sigmoid((ln_lam - la) / e) * torch.sigmoid((lb - ln_lam) / e)
        t = t / (t * d_ln).sum()
        return t[None, :].expand(N, -1).contiguous()

    def spx_trans(rng_e: np.random.Generator) -> torch.Tensor:
        # Linear-variable filter: centre wavelength varies across the field (one detector-like ramp)
        lam_c = math.exp(rng_e.uniform(math.log(0.78), math.log(4.9)))
        grad = rng_e.uniform(-0.012, 0.012)  # d ln lambda / d arcsec
        ang = rng_e.uniform(0, 2 * math.pi)
        proj = pos[:, 0] * math.cos(ang) + pos[:, 1] * math.sin(ang)
        ln_c = math.log(lam_c) + grad * proj
        R = 41.0 if lam_c < 3.8 else 130.0
        sig = 1.0 / (2.354820045 * R)
        t = torch.exp(
            -0.5 * ((ln_lam[None, :] - torch.as_tensor(ln_c)[:, None]) / sig) ** 2
        )
        return t / (t * d_ln).sum(-1, keepdim=True)

    def draw(
        trans_nl: torch.Tensor,
        kind: str,
        rng_e: np.random.Generator,
        lam_um: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Pixel centres, data and noise sigma of one exposure, and its pixel and PSF sizes."""
        if kind == "broadband":
            pix, psf, snr = 0.5, 0.35, bb_snr
        else:
            pix, psf, snr = 6.2, 3.0, spx_snr
        px = _grid_pixels(half_arcsec, pix, rng_e)
        M = _gauss_cols(px, pos, np.sqrt(psf**2 + size**2), pix)
        M_data = M
        if kind == "broadband" and bb_shape_error > 0:
            r_b = size * np.exp(grad * math.log(lam_um / 2.0))
            M_data = _gauss_cols(px, pos, np.sqrt(psf**2 + r_b**2), pix)
        f = flux_of(trans_nl)
        # noise: a median-brightness scored source at its peak pixel has the requested SNR
        peak = float(np.median(f[:n_scored])) * float(M[:, :n_scored].max(0).mean())
        sig = max(peak / snr, 1e-12)
        bg = rng_e.normal(0.0, 5 * sig)
        y = M_data @ f + bg + rng_e.normal(0.0, sig, M.shape[0])
        return px, y, sig, pix, psf

    def build(
        trans_nl: torch.Tensor,
        kind: str,
        name: str,
        px: np.ndarray,
        y: np.ndarray,
        sig: float,
        pix: float,
        sigma_fit: np.ndarray,
    ) -> SimNormalEq:
        """Normal equations of one exposure for fitted atoms of widths `sigma_fit` (with size modes on the
        broadband exposures when asked)."""
        M = _gauss_cols(px, pos[:n_fit], sigma_fit, pix)
        D = None
        if kind == "broadband" and bb_size_modes > 0:
            D = _gauss_size_modes(px, pos[:n_fit], sigma_fit, pix, bb_size_modes)
        return whitened_normal_eq(
            M,
            y,
            np.full(M.shape[0], sig * sig),
            trans_nl[:n_fit].contiguous(),
            name=name,
            kind=kind,
            group=name.rsplit("_", 1)[0] if kind == "broadband" else kind,
            D=D,
        )

    def exposure(
        trans_nl: torch.Tensor,
        kind: str,
        name: str,
        rng_e: np.random.Generator,
        lam_um: float = 2.0,
    ) -> SimNormalEq:
        px, y, sig, pix, psf = draw(trans_nl, kind, rng_e, lam_um)
        sigma_fit = np.sqrt(psf**2 + size[:n_fit] ** 2)
        return build(trans_nl, kind, name, px, y, sig, pix, sigma_fit)

    bb_sigma: dict[str, np.ndarray] = {}

    def broadband_filter(fname: str) -> list[SimNormalEq]:
        """A filter's exposures. With `bb_size_iters` > 0, each fitted atom's size in this filter is first
        refined by Gauss-Newton steps on the filter's free-flux fit (size modes shared by its exposures):
        t = ln sigma^2 moves by (order-1 mode amplitude) / flux, at most 1 per step, for atoms of positive
        flux. Template-free: the scene model's own fit of each atom's shape per filter."""
        lam = math.sqrt(BROADBAND_EDGES_UM[fname][0] * BROADBAND_EDGES_UM[fname][1])
        trans = bb_trans(fname)
        draws = [draw(trans, "broadband", rng, lam) for _ in range(bb_per_filter)]
        psf = draws[0][4]
        t = np.log(psf**2 + size[:n_fit] ** 2)
        if bb_size_iters > 0 and bb_size_modes == 0:
            raise ValueError("bb_size_iters needs bb_size_modes")
        for _ in range(bb_size_iters):
            eqs = [
                build(
                    trans, "broadband", f"{fname}_{i}", px, y, sig, pix, np.exp(0.5 * t)
                )
                for i, (px, y, sig, pix, _) in enumerate(draws)
            ]
            nb = eqs[0].nuisance
            for e in eqs[1:]:
                nb = nb + e.nuisance
            flux, amp = nb.solve()
            step = np.where(flux > 0, amp[:n_fit] / np.where(flux > 0, flux, 1.0), 0.0)
            t = t + np.clip(step, -1.0, 1.0)
            t = np.maximum(t, math.log(0.5 * psf**2))
        bb_sigma[fname] = np.exp(0.5 * t)
        return [
            build(trans, "broadband", f"{fname}_{i}", px, y, sig, pix, np.exp(0.5 * t))
            for i, (px, y, sig, pix, _) in enumerate(draws)
        ]

    train: list[SimNormalEq] = []
    held: list[SimNormalEq] = []
    for fname in ("F090W", "F150W", "F277W", "F444W", "F1000W"):
        train.extend(broadband_filter(fname))
    held.extend(broadband_filter("F200W"))
    for i in range(n_spx_train):
        train.append(exposure(spx_trans(rng), "spherex_lvf", f"spx_train_{i}", rng))
    for i in range(n_spx_held):
        held.append(exposure(spx_trans(rng), "spherex_lvf", f"spx_held_{i}", rng))
    sl = slice(0, n_fit)
    return SimField(
        pos=pos[sl],
        z=z[sl],
        tau=tau[sl],
        w=w[sl],
        is_cluster=is_cluster[sl],
        is_star=is_star[sl],
        train=train,
        heldout=held,
        ln_lam=ln_lam,
        d_ln_lam=d_ln,
        ref_rest=ref_rest,
        truth=truth,
        is_primary=np.arange(n_fit) < n_scored,
        bb_sigma=bb_sigma,
    )
