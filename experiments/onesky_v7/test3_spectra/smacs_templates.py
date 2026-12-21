"""The four hand-typed SMACS rest-frame templates used by the Stage S2 SPHEREx runs (moved from
`stage_s2_union/run_stage_s2_spherex_real.py`, unchanged). They are the starting point that
`learned_rest_frame.LearnedRestFrameSpectra.from_templates` learns from, and the frozen baseline it is scored against.
"""

from __future__ import annotations

import math

import torch

from rest_frame_spectra import RestFrameSpectralModel


def make_smacs_four_latent_spectral_model(
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> RestFrameSpectralModel:
    """Physically motivated 4-latent rest-frame comb spanning UV through MIRI (0.20-10 um rest):
    - Latent 0: Old elliptical / BCG stellar population (4000 A break + 1.6 um H- bump)
    - Latent 1: Star-forming galaxy (blue UV/optical continuum + [OII]/[OIII]/Ha/Pa-a lines)
    - Latent 2: Dusty / PAH mid-IR galaxy (red continuum + 3.3 / 6.2 / 7.7 um PAH bumps)
    - Latent 3: Foreground stellar Rayleigh-Jeans continuum (peaks 0.5-0.9 um, drops to mid-IR)
    """
    # Comb centers [um]: 6 broad continuum nodes + 4 narrow emission lines + 3 PAH mid-IR features
    centers_um = [
        0.25,
        0.45,
        0.75,
        1.25,
        1.65,
        2.60,
        4.50,
        0.3727,  # [OII]
        0.5007,  # [OIII]
        0.6563,  # H-alpha
        1.8751,  # Pa-alpha
        3.30,  # PAH 3.3 um
        7.70,  # PAH 7.7 um
    ]
    widths_ln = [
        0.35,
        0.32,
        0.32,
        0.30,
        0.26,
        0.38,
        0.45,
        0.014,
        0.014,
        0.014,
        0.016,
        0.055,
        0.095,
    ]
    comb_c = torch.tensor([math.log(c) for c in centers_um], dtype=dtype)
    comb_w = torch.tensor(widths_ln, dtype=dtype)
    # Non-negative relative comb weights per latent (normalized by softmax inside model)
    w_lat = torch.tensor(
        [
            # L0: Elliptical / BCG (strong 1.25-1.65 um stellar bump, very weak UV/lines)
            [
                0.01,
                0.08,
                0.20,
                0.28,
                0.30,
                0.09,
                0.02,
                0.002,
                0.002,
                0.003,
                0.003,
                0.005,
                0.005,
            ],
            # L1: Star-forming galaxy (blue continuum + strong emission lines)
            [
                0.18,
                0.20,
                0.14,
                0.08,
                0.06,
                0.04,
                0.02,
                0.05,
                0.08,
                0.10,
                0.03,
                0.01,
                0.01,
            ],
            # L2: Dusty / PAH mid-IR emitter
            [
                0.01,
                0.03,
                0.08,
                0.12,
                0.14,
                0.16,
                0.14,
                0.005,
                0.005,
                0.02,
                0.02,
                0.10,
                0.17,
            ],
            # L3: Foreground star (peaks 0.45-0.75 um, smooth Rayleigh-Jeans decline into IR)
            [
                0.06,
                0.28,
                0.34,
                0.18,
                0.09,
                0.03,
                0.01,
                0.001,
                0.001,
                0.002,
                0.002,
                0.002,
                0.002,
            ],
        ],
        dtype=dtype,
    )
    return RestFrameSpectralModel(
        n_latents=4,
        comb_centers_ln=comb_c,
        comb_widths_ln=comb_w,
        init_latent_logits=torch.log(w_lat.clamp(min=1e-6)),
        dtype=dtype,
        device=device,
    )
