"""The state of the instrument as a function of the environment of a datum (onesky 2.10 and 2.11).

The environment of a datum of exposure e is  phi = (instrument, detector, position on the detector, wavelength, time).  One state

    s(phi) = f_x(detector, position, wavelength) + f_t(instrument, detector, time, wavelength)        in R^m

is read by three linear decoders, one per factor of the light path that may depend on those coordinates:

    kernel code          h   +=  tau_sk  W_k s(phi)                     (dh numbers)
    log throughput       gam +=  tau_sg  W_g s(phi)                     (1 number)
    geometry [arcsec]    Om  +=  tau_sd  (W_d s(phi) - its mean over the exposure's lattice and wavelength nodes)     (2 numbers)

f_x and f_t are small networks: two variance components of equation (I3), on (detector, position, wavelength) and on (instrument,
detector, time, wavelength). The decoders start at zero, so a fit starts as the model without the state. Each amplitude tau is learned by
the same damped update as the per-exposure scales (the decoded field is kept at unit root-mean-square over the training exposures, tau
carries its size), with a unit Gaussian prior on the decoded values: a factor the data do not need shrinks to zero.

Stated restrictions: the focal plane is a detector index and a position on that detector (no frame common to the detectors, so nothing ties
the optics across a detector gap); time is one number per exposure, scaled by the span of the exposures of the fit; the background and the
noise do not read the state.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ._kernel import lam_feats, mlp

N_POS, N_TIME = 3, 4


def _harmonics(x, n):
    k = torch.arange(1, n + 1, device=x.device, dtype=x.dtype)
    a = math.pi * x[..., None] * k
    return torch.cat([x[..., None], torch.sin(a), torch.cos(a)], -1)  # 1 + 2n


def pos_feats(xi):
    """Features of a normalised detector position xi (..., 2) in [-1, 1]: 2 (1 + 2 N_POS) numbers."""
    return torch.cat([_harmonics(xi[..., 0], N_POS), _harmonics(xi[..., 1], N_POS)], -1)


class InstrumentState(nn.Module):
    def __init__(self, n_det, n_inst, m=16, hidden=64, dh=16):
        super().__init__()
        self.m = int(m)
        self.det = nn.Embedding(n_det, 8)
        self.inst = nn.Embedding(n_inst, 4)
        self.f_x = mlp(8 + 2 * (1 + 2 * N_POS) + 9, hidden, self.m, 2)
        self.f_t = mlp(4 + 8 + (1 + 2 * N_TIME) + 9, hidden, self.m, 2)
        # the displacement decoder has no bias: its mean over the exposure's lattice and wavelength nodes is removed wherever it is read
        # (state_shift, state_fields), so a bias would be a gauge direction with no effect on the model, only Adam's amplified round-off
        self.head_k, self.head_g, self.head_d = (
            nn.Linear(self.m, dh),
            nn.Linear(self.m, 1),
            nn.Linear(self.m, 2, bias=False),
        )
        for h in self.heads():
            nn.init.zeros_(h.weight)
            if h.bias is not None:
                nn.init.zeros_(h.bias)

    def head(self, name: str) -> nn.Linear:
        """The linear decoder of field `name`: 's_k' kernel code, 's_g' log throughput, 's_d' displacement."""
        return {"s_k": self.head_k, "s_g": self.head_g, "s_d": self.head_d}[name]

    def heads(self) -> list[nn.Linear]:
        return [self.head_k, self.head_g, self.head_d]

    def forward(self, det, inst, t, xi, lam):
        """det, inst (n,) indices; t (n,) scaled time; xi (n, M, 2) normalised detector positions; lam (n, L) [um] -> state (n, L, M, m)."""
        n, M = xi.shape[:2]
        L = lam.shape[1]
        de, ie = self.det(det), self.inst(inst)
        lf = lam_feats(lam)  # (n, L, 9)
        x_in = torch.cat(
            [
                de[:, None, None].expand(n, L, M, -1),
                pos_feats(xi)[:, None].expand(n, L, M, -1),
                lf[:, :, None].expand(n, L, M, -1),
            ],
            -1,
        )
        t_in = torch.cat(
            [
                torch.cat([ie, de, _harmonics(t, N_TIME)], -1)[:, None].expand(
                    n, L, -1
                ),
                lf,
            ],
            -1,
        )
        return self.f_x(x_in) + self.f_t(t_in)[:, :, None]

    def decode(self, name, s):
        return self.head(name)(s)

    @torch.no_grad()
    def rescale(self, name, factor):
        """Multiply the decoded field `name` by `factor` (the amplitude tau is divided by it by the caller: the product is unchanged)."""
        h = self.head(name)
        h.weight.mul_(factor)
        if h.bias is not None:
            h.bias.mul_(factor)

    def _load_from_state_dict(self, state_dict, prefix, *a, **k):
        # saved before the displacement decoder lost its bias: that bias had no effect on the model (see __init__), so it is dropped
        state_dict.pop(prefix + "head_d.bias", None)
        super()._load_from_state_dict(state_dict, prefix, *a, **k)
