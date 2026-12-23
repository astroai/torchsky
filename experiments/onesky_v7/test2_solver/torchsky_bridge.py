"""Bind a small v7 sky patch to an installed Torchsky native response.

Sky quadrature is in tangent-plane arcsec. The caller supplies the calibrated
spectral pixel response and integration measure for each visit. The lab FFT
basis stays independent, so comparing the two renderers is meaningful.
This is a bounded all-pairs reference. No inference about unmeasured PSF
support, throughput, photon conversion or covariance is made here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from torchsky.map.operators.continuous_response import (
    NativeQuadratureResponseOp,
    NativeSpectralPixelResponse,
)

from stage1_solver import ExposureSpec, LinearTangentWCS, SkyAtoms


@dataclass(frozen=True)
class SkyNodes:
    """Source geometry without visit parameters, detector pixels or a fitted SED."""

    position: Tensor
    velocity: Tensor
    epoch_yr: float
    owner: Tensor
    offset: Tensor
    mass: Tensor

    @classmethod
    def from_atoms(
        cls,
        atoms: SkyAtoms,
        *,
        epoch_yr: float,
        order: int,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> SkyNodes:
        """Exact point measures and tensor-product Gauss-Hermite extended sources.

        Order is per axis. Verify convergence on the largest object and
        narrowest response. Each atom's flux is integrated over the plane.
        Quadrature weights are fractions, never detector solid angles.
        """
        n = atoms.n_atoms
        if type(order) is not int or order < 2 or not np.isfinite(epoch_yr):
            raise ValueError("need a finite reference epoch and order >= 2")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("use float32 or float64")
        for values, shape in (
            (atoms.pos_sky, (n, 2)),
            (atoms.vel_sky, (n, 2)),
            (atoms.cov_sky, (n, 2, 2)),
            (atoms.is_point, (n,)),
        ):
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError("invalid sky geometry")
        point = atoms.is_point
        if point.dtype != np.bool_ or np.any(atoms.cov_sky[point] != 0):
            raise ValueError("point sources must have zero intrinsic covariance")
        indices = np.flatnonzero(point)
        extended = np.flatnonzero(~point)
        weights = np.ones(len(indices))
        offset = np.zeros((len(indices), 2))
        if len(extended):
            cov = np.asarray(atoms.cov_sky[extended], dtype=np.float64)
            tol = np.finfo(cov.dtype).eps * 2 * np.abs(cov).max(axis=(1, 2))
            if (np.abs(cov[:, 0, 1] - cov[:, 1, 0]) > tol).any():
                raise ValueError("intrinsic covariance must be symmetric")
            eig, axes = np.linalg.eigh(cov)
            if (eig[:, 0] < -tol).any():
                raise ValueError("intrinsic covariance must be positive semidefinite")
            # hermite_e integrates exp(-x**2/2). Divide by its total mass.
            x, w = np.polynomial.hermite_e.hermegauss(order)
            grid = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
            root = axes * np.sqrt(eig.clip(min=0))[:, None, :]
            offsets = grid @ root.transpose(0, 2, 1)
            offset = np.concatenate((offset, offsets.reshape(-1, 2)))
            weights = np.concatenate(
                (weights, np.tile(np.outer(w, w).ravel() / (2 * np.pi), len(extended)))
            )
            indices = np.concatenate((indices, np.repeat(extended, order**2)))

        def floating(x):
            return torch.tensor(x, device=device, dtype=dtype)

        return cls(
            floating(atoms.pos_sky),
            floating(atoms.vel_sky),
            epoch_yr,
            torch.tensor(indices, device=device, dtype=torch.long),
            floating(offset),
            floating(weights),
        )

    def at(self, epoch_yr: float) -> Tensor:
        """Propagate each atom in the tangent plane before projecting its nodes."""
        if not np.isfinite(epoch_yr):
            raise ValueError("nonfinite observation epoch")
        centers = self.position + (epoch_yr - self.epoch_yr) * self.velocity
        return centers[self.owner] + self.offset


@dataclass(frozen=True)
class NativeVisit:
    """Fixed geometry for a linear response, with final masking kept separate."""

    op: NativeQuadratureResponseOp
    owner: Tensor
    n_atoms: int
    mask: Tensor
    inverse_area: Tensor

    def incident(self, spectra: Tensor) -> Tensor:
        """Full pre-readout plane for [..., atom, wavelength] flux densities.

        For time-dependent collection call once per shutter node, include
        incident sky, then apply the detector to the complete sequence.
        Masked wells can still transfer light or charge to their neighbours.
        """
        if spectra.ndim < 2 or spectra.shape[-2] != self.n_atoms:
            raise ValueError("expected trailing [atom, wavelength] axes")
        values = self.op.forward(spectra.index_select(-2, self.owner))
        return values.unflatten(-1, self.mask.shape)

    def observe(self, image: Tensor) -> Tensor:
        """Convert a complete detector image to output units and mask it."""
        if image.shape[-2:] != self.mask.shape:
            raise ValueError("image shape does not match the detector")
        return torch.where(self.mask, image * self.inverse_area, 0.0)

    def forward(self, spectra: Tensor) -> Tensor:
        """Linear prediction at kept pixels, zero elsewhere."""
        return self.observe(self.incident(spectra))

    def adjoint(self, residual: Tensor) -> Tensor:
        """Euclidean transpose for the linear forward, including tied nodes."""
        node_values = self.op.adjoint(self.observe(residual).flatten(-2))
        out = node_values.new_zeros(
            (*node_values.shape[:-2], self.n_atoms, node_values.shape[-1])
        )
        return out.index_add(-2, self.owner, node_values)


def bind_visit(
    sky: SkyNodes,
    exposure: ExposureSpec,
    response: NativeSpectralPixelResponse,
    *,
    wavelength_angstrom: Tensor,
    wavelength_measure: Tensor,
    project: Callable[[Tensor], Tensor] | None = None,
    pixel_area_arcsec2: Tensor | None = None,
    source_chunk_size: int = 128,
    detector_chunk_size: int = 128,
) -> NativeVisit:
    """Bind a calibrated intensity response to metadata, never target values.

    Response coordinates are zero-based detector pixels. For band-integrated
    flux use a single wavelength with unit measure and the corresponding ePSF.
    For a spectrum per Angstrom, include wavelength widths in the measure.
    The product of response and measure must include throughput exactly once.
    For surface brightness, input flux uses output brightness times arcsec².
    Supply actual pixel areas on a distorted detector. For a trainable WCS
    provide a differentiable tensor projector in place of the lab NumPy WCS.
    """
    if (
        exposure.y.ndim != 2
        or exposure.mask.shape != exposure.y.shape
        or exposure.mask.dtype != np.bool_
    ):
        raise ValueError("expected a native image and matching boolean mask")
    h, w = exposure.y.shape
    nodes = sky.at(exposure.epoch_yr)
    affine = project is None and type(exposure.wcs) is LinearTangentWCS
    if project is not None:
        projected = project(nodes)
    elif affine:
        origin, jac = exposure.wcs.sky_to_pixel_and_jacobian(np.zeros((1, 2)))
        projected = nodes @ nodes.new_tensor(jac[0]).mT + nodes.new_tensor(origin[0])
    else:
        if nodes.requires_grad:
            raise ValueError(
                "provide a tensor projector to differentiate a non-affine WCS"
            )
        if len(nodes):
            pixels, _ = exposure.wcs.sky_to_pixel_and_jacobian(nodes.cpu().numpy())
            projected = nodes.new_tensor(pixels)
        else:
            projected = nodes
    if (
        projected.shape != nodes.shape
        or projected.dtype != nodes.dtype
        or projected.device != nodes.device
    ):
        raise ValueError("projector must preserve node shape, dtype and device")
    if exposure.surface_brightness:
        if pixel_area_arcsec2 is None:
            if not affine:
                raise ValueError("surface brightness requires detector pixel areas")
            pixel_area_arcsec2 = nodes.new_full(
                (h, w), exposure.wcs.pix_scale_arcsec**2
            )
        if (
            pixel_area_arcsec2.shape != (h, w)
            or pixel_area_arcsec2.dtype != nodes.dtype
            or pixel_area_arcsec2.device != nodes.device
            or not bool(
                (torch.isfinite(pixel_area_arcsec2) & (pixel_area_arcsec2 > 0)).all()
            )
        ):
            raise ValueError("expected positive finite native pixel areas")
        inverse_area = pixel_area_arcsec2.reciprocal()
    elif pixel_area_arcsec2 is not None:
        raise ValueError("integrated pixel counts require no area conversion")
    else:
        inverse_area = nodes.new_ones(())
    y, x = torch.meshgrid(
        torch.arange(h, device=nodes.device, dtype=nodes.dtype),
        torch.arange(w, device=nodes.device, dtype=nodes.dtype),
        indexing="ij",
    )
    op = NativeQuadratureResponseOp(
        response=response,
        source_xy=projected,
        detector_xy=torch.stack((x, y), dim=-1).reshape(-1, 2),
        wavelength_angstrom=wavelength_angstrom,
        source_measure=sky.mass,
        wavelength_measure=wavelength_measure,
        source_chunk_size=source_chunk_size,
        detector_chunk_size=detector_chunk_size,
    )
    return NativeVisit(
        op,
        sky.owner,
        len(sky.position),
        torch.tensor(exposure.mask, device=nodes.device),
        inverse_area,
    )


@dataclass(frozen=True)
class VisitData:
    """One training exposure with known diagonal precision in output units.

    spectra[k,n,l] gives the density of atom n at wavelength l for unit
    global coefficient k. A coefficient can be shared over any subset of
    visits, atoms and wavelengths. Use visit-specific columns for variability.
    """

    response: NativeVisit
    spectra: Tensor
    data: Tensor
    precision: Tensor


@dataclass(frozen=True)
class SpectralFit:
    """Signed fixed-geometry solution with one private offset per visit."""

    coefficients: Tensor
    covariance: Tensor
    offsets: Tensor
    chi2: Tensor


def fit_shared_spectra(visits: list[VisitData]) -> SpectralFit:
    """Profile a shared linear sky over ragged masked patches with block QR.

    Native designs are materialized only for this small reference problem.
    Use inputs in the same calibrated flux convention. Caller supplies the
    precision at the current model mean, frozen for this step. No visit is
    used to infer a target's sky level or throughput on another detector.
    """
    from torchsky.map.operators.stellar_photometry import profile_scene_background

    if not visits:
        raise ValueError("need at least one training exposure")
    size = max(v.response.mask.numel() for v in visits)
    designs, weights, pixels = [], [], []
    count = None
    for v in visits:
        mask = v.response.mask
        if v.data.shape != mask.shape or v.precision.shape != mask.shape:
            raise ValueError("native images and weights must match the visit")
        if v.spectra.ndim != 3 or (count is not None and v.spectra.shape[0] != count):
            raise ValueError("expected [K,N,L] with matching shared coefficient count")
        count = v.spectra.shape[0]
        design = v.response.forward(v.spectra).flatten(1)
        pad = (0, size - mask.numel())
        designs.append(torch.nn.functional.pad(design, pad).mT)
        pixels.append(torch.nn.functional.pad(v.data.flatten(), pad))
        weights.append(
            torch.nn.functional.pad(torch.where(mask, v.precision, 0.0).flatten(), pad)
        )
    y = torch.stack(pixels)
    # The primitive calls the local block 'scene' and the shared block
    # 'background'. Here only the additive detector offset is private.
    fit = profile_scene_background(
        y,
        torch.ones_like(y[..., None]),
        torch.stack(designs),
        inverse_variance=torch.stack(weights),
    )
    return SpectralFit(
        fit.background, fit.background_covariance, fit.scene[:, 0], fit.chi2
    )
