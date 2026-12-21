"""Read-outs of the fitted response (no modelling): the kernel stamp, the throughput curve. Used by ``SkyFit.response``."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from ._render import kernel_level_values, kernel_level_values_grouped, smooth_down
from ._response import detector_corner_weights


class KernelStamp(NamedTuple):
    """A kernel sampled on a regular grid.

    Attributes:
        stamp: ``[n, n]`` float32 tensor, the kernel density per square arcsec; ``n`` is odd and the centre pixel is the kernel centre. Row index is
            along the detector rows (Y) and column index along the detector columns (X) of the detector-aligned frame the kernel is defined in.
        pitch_arcsec: the grid spacing [arcsec].
    """

    stamp: torch.Tensor
    pitch_arcsec: float


def _pair(fit, instrument: str, band: str):
    op, st = fit.operator, fit._structure
    insts, names = list(st["instrument_names"]), list(op.fset.names)
    if instrument not in insts:
        raise ValueError(f"unknown instrument {instrument!r}; the fit has {insts}")
    if band not in names:
        raise ValueError(f"unknown band {band!r}; the fit has {names}")
    ins, f = insts.index(instrument), names.index(band)
    rows = [
        i
        for i in range(op.E)
        if int(op.meta["inst"][i]) == ins and int(op.meta["filt"][i]) == f
    ]
    if not rows:
        raise ValueError(
            f"the fit has no exposure of band {band!r} with instrument {instrument!r}"
        )
    return op, ins, f, rows


def kernel_stamp(
    fit,
    instrument,
    band,
    exposure=None,
    *,
    pitch_arcsec=None,
    half_size_arcsec=None,
    detector_xy=(0.0, 0.0),
    wavelength_um=None,
) -> KernelStamp:
    """The fitted kernel (point-spread function) of an instrument and band; see ``_Response.kernel``."""
    op, ins, f, rows = _pair(fit, instrument, band)
    row = None
    if exposure is not None:
        names = fit.exposure_names
        if exposure not in names:
            raise ValueError(f"unknown exposure {exposure!r}")
        row = names.index(exposure)
        if row not in rows:
            raise ValueError(
                f"exposure {exposure!r} is not an exposure of {instrument!r} in band {band!r}"
            )
    ref = rows[0] if row is None else row
    lv = op.levels_of(rows[0] if op.psf_mode == "pivot" else ref)
    half = half_size_arcsec
    if half is None:
        half = min(lv.norm_r, lv.r_ext) if lv.norm_r > 0 else lv.r_ext
    pitch = lv.p_r if pitch_arcsec is None else pitch_arcsec
    if not (pitch > 0 and half > 0):
        raise ValueError("pitch_arcsec and half_size_arcsec must be positive")
    nh = max(1, int(round(half / pitch)))
    if len(detector_xy) != 2 or any(
        not math.isfinite(v) or abs(v) > 1 for v in detector_xy
    ):
        raise ValueError("detector_xy must be (column, row) normalized to [-1, 1]")
    if wavelength_um is not None and (
        not math.isfinite(wavelength_um) or wavelength_um <= 0
    ):
        raise ValueError("wavelength_um must be finite and positive")
    dev = op.dev
    with torch.no_grad():
        P = {k: v.detach() for k, v in op.prepare().items()}
        fi = torch.as_tensor(f, device=dev)
        ii = torch.as_tensor(ins, device=dev)
        lam = None if wavelength_um is None else op.lam.new_tensor([wavelength_um])
        h = op.kernel_codes(fi, ii, row, wavelengths=lam)[None]  # (1, Q, dh)
        if op.spatial_psf:
            assert op.codes.corner_offsets is not None
            h = h + op.codes.corner_offsets[op.e_det[ref]][:, None]
        dil = P.get("dil")
        h_flat = h.flatten(0, 1)
        if op.psf_mode == "pivot":
            _, logZ = kernel_level_values(
                op.net,
                lv,
                torch.eye(2, device=dev),
                h_flat,
                amp_free=(op.amp == "free"),
                dil=dil,
            )
        else:
            _, logZ = kernel_level_values_grouped(
                op.net,
                lv,
                op.e_R[ref][None],
                h_flat[None],
                amp_free=(op.amp == "free"),
                dil=dil,
                det_frame=op.detector_frame_levels(lv),
            )
        g = (torch.arange(-nh, nh + 1, device=dev, dtype=torch.float32)) * pitch
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        u = torch.stack([xx.reshape(-1), yy.reshape(-1)], -1)
        # kernel-centroid gauge: the finished kernel is moved by its class's offset
        if getattr(op, "kc_on", False):
            u = u - op.kc_off[op.kc_pairs.index((int(f), int(ins)))]
        v = u if dil is None else u / dil
        lg = op.net(op.net.enc(v), h_flat)
        taper = smooth_down(u.norm(dim=-1), lv.taper * lv.r_ext, lv.r_ext)
        k = taper[None] * torch.exp(lg - logZ.reshape(-1, 1))
        k = k.unflatten(0, h.shape[:2])
        if op.spatial_psf:
            weights = detector_corner_weights(h.new_tensor(detector_xy))
            k = (weights[:, None, None] * k).sum(0)
        else:
            k = k[0]
        w = op.wq[f] if lam is None else torch.ones_like(lam)
        stamp = ((w[:, None] * k).sum(0) / w.sum()).view(2 * nh + 1, 2 * nh + 1)
    return KernelStamp(stamp.float().cpu(), float(pitch))


def throughput_curve(fit, instrument, band):
    """Wavelengths [micrometre] and throughput of an instrument and band; see ``_Response.throughput``."""
    op, ins, f, _ = _pair(fit, instrument, band)
    Q = op.fset.Q
    with torch.no_grad():
        P = {k: v.detach() for k, v in op.prepare().items()}
        fi = torch.as_tensor(f, device=op.dev)
        lam = op.lam[f]
        if op.amp == "structured":
            gam = (
                op.gbar_at(
                    lam, fi.expand(Q), torch.as_tensor(ins, device=op.dev).expand(Q)
                )
                - P["m"][f]
            )
        else:
            gam = torch.zeros(Q, device=op.dev)
        T = op.T_ref[f, f * Q : (f + 1) * Q]
        return lam.float().cpu(), (T * torch.exp(gam)).float().cpu()
