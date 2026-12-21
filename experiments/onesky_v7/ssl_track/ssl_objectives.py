"""Losses and scores of the self-supervised track.

- `law_variance`: the Stage One variance law (F7, `stage1_solver.model_variance`) in torch,
  differentiable in the predicted mean; parity with the numpy law is a test.
- `completion_nll`: Gaussian negative log-density of the held-out pixels under
  V = law(mean) + model variance. Its negative is Protocol v2's `mean_lpd` on the same pixels;
  with an independent target exposure it is an unbiased loss for the noise-free sky. Its
  beta-NLL form (Seitzer et al. 2022) is an optional training loss.
- `gaussian_crps`: closed-form CRPS of a Gaussian, the second proper score (reported, never gated).
- `completion_crps`: its mean over the held-out pixels under the same V, an optional training
  loss (strictly proper like the NLL; its gradients on the mean and on sigma do not depend on
  the pixel's scale, so bright pixels and a few far outliers cannot dominate it).
- `dense_latent_l1`: the V-JEPA 2.1-style dense loss, on target tokens and on context tokens.
- `epps_pulley` / `sigreg`: LeJEPA's sketched isotropic Gaussian regulariser (Balestriero &
  LeCun 2025, arXiv 2511.08544): the Epps-Pulley test of N(0, 1) on random 1-D projections of
  feature rows, averaged over projections. An isotropic Gaussian has full rank, so the term
  rules out dimensional collapse without a heuristic; an optional addition to the latent loss.
"""

from __future__ import annotations

import math

import torch
from ssl_contracts import Prediction, TargetValues


def law_variance(t: TargetValues, mu: torch.Tensor) -> torch.Tensor:
    """V = var0 + gain_inv*d + (mef*d)^2 for d >= 0, minus the photon part below the level."""
    sh = (-1,) + (1,) * (mu.ndim - 1)
    level = t.var0_level.to(mu.dtype).reshape(sh)
    g = t.gain_inv.to(mu.dtype).reshape(sh)
    mef = t.model_err_frac.to(mu.dtype).reshape(sh)
    photon = t.var0_photon.to(mu.dtype).reshape(sh)
    v0 = t.var0.to(mu.dtype)
    d = mu - level
    up = torch.clamp(d, min=0.0)
    V = v0 + g * up + (mef * mef) * up * up
    has = (level > 0) & (photon > 0)
    down = torch.clamp(-d, min=0.0)
    down = torch.minimum(down, level) / torch.where(
        level > 0, level, torch.ones_like(level)
    )
    lowered = torch.where(v0 > photon, V - photon * down, V)
    return torch.where(has, lowered, V)


def predictive_variance(t: TargetValues, pred: Prediction) -> torch.Tensor:
    return law_variance(t, pred.mean) + pred.var_model


def completion_nll(
    t: TargetValues, pred: Prediction, beta: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean negative log-density over scored pixels, and the number of pixels.

    With `beta` > 0, the beta-NLL of Seitzer et al. (ICLR 2022): each pixel's NLL weighted by
    its predictive variance to the power beta, the weight detached, so pixels the model
    finds hard (bright cores, large V) keep a gradient on their mean instead of being
    explained away by a wide variance (the NLL's gradient on the mean scales as 1/V; beta = 1
    makes it that of a squared error). The weights are normalised to sum to one over the
    batch's pixels, which keeps the loss per pixel. beta = 0 is the NLL itself, the score;
    tune evaluations and early stopping always use it."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must lie in [0, 1], got {beta}")
    m = t.pix_mask
    V = torch.clamp(predictive_variance(t, pred), min=1e-30)
    r = t.y.to(V.dtype) - pred.mean
    nll = 0.5 * (torch.log(2.0 * math.pi * V) + r * r / V)
    n = m.sum()
    if beta == 0.0:
        return nll[m].sum() / torch.clamp(n, min=1), n
    w = V.detach()[m] ** beta
    return (w * nll[m]).sum() / torch.clamp(w.sum(), min=1e-30), n


def gaussian_crps(y: torch.Tensor, mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """CRPS of N(mu, var) at y, per element: sigma * (z(2Phi(z)-1) + 2phi(z) - 1/sqrt(pi))."""
    s = torch.sqrt(torch.clamp(var, min=1e-30))
    z = (y - mu) / s
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    return s * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def completion_crps(
    t: TargetValues, pred: Prediction
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean Gaussian CRPS over scored pixels under V = law(mean) + model variance, and the
    number of pixels.

    A strictly proper score (Gneiting and Raftery 2007) in the data's units, trained on
    directly as in CRPS-trained forecast networks (Rasp and Lerch 2018; ECMWF AIFS-CRPS,
    Lang et al. 2024). Per pixel, dCRPS/dmean = 1 - 2 Phi(z) and dCRPS/dsigma = 2 phi(z) -
    1/sqrt(pi) at fixed z: neither scales with V, unlike the NLL (whose mean gradient is r / V),
    and both stay bounded for a far outlier, so every pixel moves its mean at the same rate
    and a few pixels beyond 5 sigma cannot dominate the loss. The pixel average weighs pixels
    by sigma, so the loss value grows with brightness while its gradients do not."""
    m = t.pix_mask
    V = predictive_variance(t, pred)
    crps = gaussian_crps(t.y.to(V.dtype), pred.mean, V)
    n = m.sum()
    return crps[m].sum() / torch.clamp(n, min=1), n


def dense_latent_l1(
    pred_tgt: torch.Tensor,
    target_tgt: torch.Tensor,
    mask_tgt: torch.Tensor,
    pred_ctx: torch.Tensor | None = None,
    target_ctx: torch.Tensor | None = None,
    mask_ctx: torch.Tensor | None = None,
    *,
    context_weight: float = 0.5,
) -> torch.Tensor:
    """L1 between predicted and stop-gradient target features on every token.

    V-JEPA 2.1 adds a loss on the visible (context) tokens to the loss on the hidden ones; here
    it carries a constant weight `context_weight` (V-JEPA 2.1 weights by distance to the hidden
    region; the constant is the simplest member of that family and is a run parameter).
    """
    lt = (pred_tgt - target_tgt.detach()).abs().mean(-1)
    loss = lt[mask_tgt].mean()
    if (
        pred_ctx is not None
        and target_ctx is not None
        and mask_ctx is not None
        and context_weight > 0
    ):
        lc = (pred_ctx - target_ctx.detach()).abs().mean(-1)
        loss = loss + context_weight * lc[mask_ctx].mean()
    return loss


def epps_pulley(
    z: torch.Tensor, t_max: float = 3.0, n_points: int = 17
) -> torch.Tensor:
    """Epps-Pulley statistic of each column of `z` (N, S) against N(0, 1), shape (S,).

    N * integral over t of w(t) |phi_N(t) - exp(-t^2/2)|^2 with w(t) = exp(-t^2/2), phi_N the
    empirical characteristic function; the integrand is even, so the trapezoid rule runs over
    [0, t_max] with doubled weights (as in LeJEPA's reference code). Under the null it is
    O(1) whatever N; a degenerate column gives O(N).
    """
    if n_points < 3 or n_points % 2 == 0:
        raise ValueError(f"n_points must be odd and >= 3, got {n_points}")
    if z.ndim != 2 or z.shape[0] < 2:
        raise ValueError(f"need (N >= 2, S) rows, got {tuple(z.shape)}")
    t = torch.linspace(0.0, float(t_max), n_points, device=z.device, dtype=z.dtype)
    dt = float(t_max) / (n_points - 1)
    phi = torch.exp(-0.5 * t * t)
    w = torch.full_like(t, 2.0 * dt)
    w[0] = w[-1] = dt
    zt = z.unsqueeze(-1) * t
    err = (zt.cos().mean(0) - phi).square() + zt.sin().mean(0).square()
    return (err @ (w * phi)) * z.shape[0]


def sigreg(
    x: torch.Tensor,
    n_slices: int = 1024,
    *,
    seed: int = 0,
    t_max: float = 3.0,
    n_points: int = 17,
) -> torch.Tensor:
    """LeJEPA's SIGReg of feature rows `x` (N, D): the Epps-Pulley statistic of `n_slices`
    projections on random unit directions, averaged. Directions come from `seed` (pass a
    new one each step, as LeJEPA does); rows are neither centred nor scaled, so the target is
    N(0, I) itself. Differentiable in `x`."""
    if x.ndim != 2:
        raise ValueError(f"need (N, D) rows, got {tuple(x.shape)}")
    if n_slices < 1:
        raise ValueError(f"n_slices must be >= 1, got {n_slices}")
    g = torch.Generator(device=x.device).manual_seed(int(seed))
    with torch.no_grad():
        a = torch.randn(
            x.shape[1], n_slices, device=x.device, dtype=x.dtype, generator=g
        )
        a = a / a.norm(dim=0, keepdim=True)
    return epps_pulley(x @ a, t_max=t_max, n_points=n_points).mean()
