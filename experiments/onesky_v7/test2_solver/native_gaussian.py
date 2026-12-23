"""Exact Gaussian-mixture native renderer for identifiability fixtures.

A small, independent forward model for the test table in section 5 of
``psf_handoff_20261214/CROSS_INSTRUMENT_OPERATOR.md``. Every source, halo,
PSF component and diffuse blob is a bivariate Gaussian, so convolutions are
exact covariance sums and the only numerical approximation is the
Gauss-Legendre pixel integral (converged to roundoff for the widths used in
the tests). Constructed degeneracies are therefore exact nulls, not
quadrature artefacts, and their absence in a positive control is real
information.

Coordinates. Sky positions are arcsec on a common tangent plane at the sky
epoch. A registration ``r' = (I + B) r + t`` acts in the sky plane before the
exposure's linear header ``u = H r' + o`` (pixels per arcsec), then a
detector-frame shift and an optional sub-pixel phase displacement
``u_x += b sin(2 pi u_x)``. Pixel ``[y, x]`` integrates ``[x - 1/2, x + 1/2]``
by ``[y - 1/2, y + 1/2]``.

Light. Source ``s`` in band ``b`` has flux ``g_c sum_k a_sk R_bk`` with
``g_c = exp(log_gain[c])`` for the exposure's camera. Its intrinsic profile
is ``(1 - d_s) N(0, C_s) + d_s N(0, C_s + G)`` and the PSF is
``(1 - h) N(delta, Sigma) + h N(delta, Sigma + H' G H'^T)``: halo and wing
share one broad kernel ``G`` in the common angular frame, as the spec's wing
versus diffuse case requires. Diffuse light is a constant surface brightness,
a sky-plane gradient and fixed-shape Gaussian blobs, all through the gain and
the PSF. Additive detector terms are a pedestal and detector-frame gradient
per exposure and a camera template.

Parameters are named blocks with declared physical units and steps. Any
subset can be freed, element-wise, and the whitened Jacobian is formed in
those steps, ``J = L^-1 dm/dtheta D_theta``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

DTYPE = torch.float64


@dataclass(frozen=True)
class NativeExposure:
    """One native exposure: geometry keys, header, support and noise."""

    name: str
    camera: str
    band: int
    header: np.ndarray
    origin: np.ndarray
    mask: np.ndarray
    variance: np.ndarray
    epoch: float = 0.0
    frame: str = ""
    psf: str = ""
    phase: str = ""
    template: np.ndarray | None = None
    visible: np.ndarray | None = None

    @property
    def frame_key(self) -> str:
        return self.frame or self.camera

    @property
    def psf_key(self) -> str:
        return self.psf or self.camera

    @property
    def phase_key(self) -> str:
        return self.phase or self.camera

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.mask.shape)


@dataclass(frozen=True)
class SkySpec:
    """Fixed sky structure: counts, passband integrals and kernel shapes."""

    n_sources: int
    passbands: np.ndarray  # [band, coefficient] integrals R_bk
    broad: np.ndarray = field(default_factory=lambda: np.diag([0.09, 0.09]))
    blob_mean: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    blob_cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 2)))

    @property
    def n_coefficients(self) -> int:
        return int(self.passbands.shape[1])


# block name -> (unit, default step)
UNITS = {
    "position": ("arcsec", 1e-3),
    "motion": ("arcsec/yr", 1e-3),
    "amplitude": ("flux", 1.0),
    "size": ("arcsec2", 1e-4),
    "halo": ("fraction", 1e-2),
    "diffuse": ("flux/arcsec2", 1.0),
    "diffuse_gradient": ("flux/arcsec3", 1.0),
    "blob": ("flux", 1.0),
    "translation": ("arcsec", 1e-3),
    "affine": ("dimensionless", 1e-4),
    "detector_shift": ("pixel", 1e-2),
    "phase": ("pixel", 1e-2),
    "log_gain": ("dex_e", 1e-3),
    "psf_shift": ("pixel", 1e-2),
    "psf_cov": ("pixel2", 1e-2),
    "wing": ("fraction", 1e-2),
    "pedestal": ("native", 1.0),
    "plane": ("native/pixel", 1e-2),
    "template": ("native", 1.0),
}


def _symmetric(values: Tensor) -> Tensor:
    """(xx, xy, yy) -> symmetric 2x2 on the last axis."""
    xx, xy, yy = values.unbind(-1)
    return torch.stack((torch.stack((xx, xy), -1), torch.stack((xy, yy), -1)), -2)


class NativeGaussianModel:
    """Forward model, parameter table and whitened Jacobian."""

    def __init__(
        self,
        sky: SkySpec,
        exposures: list[NativeExposure],
        values: Mapping[str, np.ndarray],
        *,
        free: Mapping[str, bool | np.ndarray],
        steps: Mapping[str, float] | None = None,
        order: int = 12,
    ) -> None:
        if not exposures:
            raise ValueError("expected at least one exposure")
        self.sky = sky
        self.exposures = exposures
        self.order = order
        cameras = sorted({e.camera for e in exposures})
        frames = sorted({e.frame_key for e in exposures})
        psfs = sorted({e.psf_key for e in exposures})
        phases = sorted({e.phase_key for e in exposures})
        names = [e.name for e in exposures]
        if len(set(names)) != len(names):
            raise ValueError("exposure names must be unique")
        n, k = sky.n_sources, sky.n_coefficients
        shapes: dict[str, tuple[int, ...]] = {
            "position": (n, 2),
            "motion": (n, 2),
            "amplitude": (n, k),
            "size": (n, 3),
            "halo": (n,),
            "diffuse": (1,),
            "diffuse_gradient": (2,),
            "blob": (len(sky.blob_mean),),
        }
        for key in frames:
            shapes[f"translation:{key}"] = (2,)
            shapes[f"affine:{key}"] = (4,)
            shapes[f"detector_shift:{key}"] = (2,)
        for key in phases:
            shapes[f"phase:{key}"] = (1,)
        for camera in cameras:
            shapes[f"log_gain:{camera}"] = (1,)
            shapes[f"template:{camera}"] = (1,)
        for key in psfs:
            shapes[f"psf_shift:{key}"] = (2,)
            shapes[f"psf_cov:{key}"] = (3,)
            shapes[f"wing:{key}"] = (1,)
        for name in names:
            shapes[f"pedestal:{name}"] = (1,)
            shapes[f"plane:{name}"] = (2,)
        unknown = set(values) - set(shapes)
        if unknown:
            raise ValueError(f"unknown parameter blocks {sorted(unknown)}")
        unknown = set(free) - set(shapes)
        if unknown:
            raise ValueError(f"unknown free blocks {sorted(unknown)}")
        self.shapes = shapes
        nominal, labels, step_list, free_mask = [], [], [], []
        steps = dict(steps or {})
        for name, shape in shapes.items():
            value = np.zeros(shape) if name not in values else np.asarray(values[name])
            if value.shape != shape:
                raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} is not finite")
            chosen = free.get(name, False)
            chosen = np.broadcast_to(np.asarray(chosen, dtype=bool), shape)
            base = name.split(":")[0]
            unit, default = UNITS[base]
            step = steps.get(name, steps.get(base, default))
            nominal.append(value.ravel())
            free_mask.append(chosen.ravel())
            step_list.append(np.broadcast_to(np.asarray(step, float), shape).ravel())
            for index in np.ndindex(*shape):
                suffix = "".join(f"[{i}]" for i in index)
                labels.append(f"{name}{suffix} ({unit})")
        self.nominal = torch.tensor(np.concatenate(nominal), dtype=DTYPE)
        self.free_index = torch.tensor(np.flatnonzero(np.concatenate(free_mask)))
        all_steps = np.concatenate(step_list)
        if np.any(all_steps <= 0):
            raise ValueError("declared steps must be positive")
        self.steps = torch.tensor(all_steps[self.free_index.numpy()], dtype=DTYPE)
        self.labels = tuple(labels[i] for i in self.free_index.tolist())
        offsets, start = {}, 0
        for name, shape in shapes.items():
            size = int(np.prod(shape))
            offsets[name] = (start, start + size)
            start += size
        self.offsets = offsets
        self._grids = {}
        for exposure in exposures:
            if (
                exposure.mask.dtype != np.bool_
                or exposure.variance.shape != exposure.shape
            ):
                raise ValueError("expected a boolean mask and matching variance")
            if not exposure.mask.any():
                raise ValueError(f"exposure {exposure.name} has no retained pixels")
            kept = exposure.variance[exposure.mask]
            if not np.isfinite(kept).all() or np.any(kept <= 0):
                raise ValueError("retained pixels need positive finite variance")
            header = np.asarray(exposure.header, float)
            if header.shape != (2, 2) or abs(np.linalg.det(header)) < 1e-12:
                raise ValueError("the header must be a nonsingular 2x2 matrix")
            if (
                exposure.template is not None
                and exposure.template.shape != exposure.shape
            ):
                raise ValueError("the detector template must match the exposure")
            if exposure.band not in range(len(sky.passbands)):
                raise ValueError("unknown band")
        self.row_slices, start = {}, 0
        for exposure in exposures:
            stop = start + int(exposure.mask.sum())
            self.row_slices[exposure.name] = slice(start, stop)
            start = stop
        self.root_precision = torch.cat(
            [torch.tensor(e.variance[e.mask] ** -0.5, dtype=DTYPE) for e in exposures]
        )

    # -- parameters -----------------------------------------------------------

    def full(self, free_values: Tensor | None = None) -> Tensor:
        """Full parameter vector with ``free_values`` in the free slots."""
        if free_values is None:
            return self.nominal
        return self.nominal.index_put((self.free_index,), free_values)

    @property
    def initial(self) -> Tensor:
        return self.nominal[self.free_index]

    def block(self, full: Tensor, name: str) -> Tensor:
        start, stop = self.offsets[name]
        return full[start:stop].reshape(self.shapes[name])

    def columns(self, name: str, mask: np.ndarray | None = None) -> list[int]:
        """Free-column indices of a block, optionally element-selected."""
        start, stop = self.offsets[name]
        chosen = np.arange(start, stop).reshape(self.shapes[name])
        if mask is not None:
            chosen = chosen[np.broadcast_to(np.asarray(mask, bool), chosen.shape)]
        wanted = set(chosen.ravel().tolist())
        return [i for i, j in enumerate(self.free_index.tolist()) if j in wanted]

    def direction(self, deltas: Mapping[str, np.ndarray]) -> Tensor:
        """Free-coordinate vector in declared steps for physical block changes."""
        full = torch.zeros_like(self.nominal)
        for name, delta in deltas.items():
            start, stop = self.offsets[name]
            full[start:stop] = torch.tensor(
                np.broadcast_to(delta, self.shapes[name]), dtype=DTYPE
            ).flatten()
        fixed = torch.ones_like(full, dtype=torch.bool)
        fixed[self.free_index] = False
        if bool((full[fixed] != 0).any()):
            raise ValueError("the direction moves a fixed parameter")
        return full[self.free_index] / self.steps

    # -- rendering ------------------------------------------------------------

    def _pixel_points(self, shape: tuple[int, int]) -> tuple[Tensor, Tensor]:
        key = shape
        if key not in self._grids:
            nodes, weights = np.polynomial.legendre.leggauss(self.order)
            sub = np.stack(np.meshgrid(nodes / 2, nodes / 2), -1).reshape(-1, 2)
            w = (np.outer(weights, weights) / 4).ravel()
            y, x = np.mgrid[: shape[0], : shape[1]]
            centres = np.stack((x, y), -1).reshape(-1, 2)
            points = centres[:, None, :] + sub[None]
            self._grids[key] = (
                torch.tensor(points, dtype=DTYPE),
                torch.tensor(w, dtype=DTYPE),
            )
        return self._grids[key]

    @staticmethod
    def _integrate(
        points: Tensor, node_weights: Tensor, means: Tensor, covs: Tensor, flux: Tensor
    ) -> Tensor:
        if not len(means):
            return points.new_zeros(points.shape[0])
        det = covs[:, 0, 0] * covs[:, 1, 1] - covs[:, 0, 1] * covs[:, 1, 0]
        if not bool((det > 0).all() & (covs[:, 0, 0] > 0).all()):
            raise ValueError("a rendered covariance is not positive definite")
        inv = (
            torch.stack(
                (
                    torch.stack((covs[:, 1, 1], -covs[:, 0, 1]), -1),
                    torch.stack((-covs[:, 1, 0], covs[:, 0, 0]), -1),
                ),
                -2,
            )
            / det[:, None, None]
        )
        delta = points[None] - means[:, None, None, :]
        quad = torch.einsum("cpqi,cij,cpqj->cpq", delta, inv, delta)
        density = torch.exp(-0.5 * quad) / (2 * math.pi * det.sqrt())[:, None, None]
        return (flux[:, None] * (density @ node_weights)).sum(0)

    def render(self, full: Tensor, exposure: NativeExposure) -> Tensor:
        """Expected native signal ``[H, W]`` of one exposure."""
        frame, psf, camera = exposure.frame_key, exposure.psf_key, exposure.camera
        header = torch.tensor(exposure.header, dtype=DTYPE)
        origin = torch.tensor(exposure.origin, dtype=DTYPE)
        linear = header @ (
            torch.eye(2, dtype=DTYPE)
            + self.block(full, f"affine:{frame}").reshape(2, 2)
        )
        offset = (
            header @ self.block(full, f"translation:{frame}")
            + origin
            + self.block(full, f"detector_shift:{frame}")
        )
        phase = self.block(full, f"phase:{exposure.phase_key}")[0]
        gain = self.block(full, f"log_gain:{camera}")[0].exp()
        psf_mean = self.block(full, f"psf_shift:{psf}")
        psf_cov = _symmetric(self.block(full, f"psf_cov:{psf}"))
        wing = self.block(full, f"wing:{psf}")[0]
        broad = linear @ torch.tensor(self.sky.broad, dtype=DTYPE) @ linear.mT

        def psf_components(centres: Tensor, covs: Tensor, flux: Tensor):
            means = centres + psf_mean
            core = covs + psf_cov
            return (
                torch.cat((means, means)),
                torch.cat((core, core + broad)),
                torch.cat(((1 - wing) * flux, wing * flux)),
            )

        means, covs, fluxes = [], [], []
        n = self.sky.n_sources
        if n:
            position = self.block(full, "position") + exposure.epoch * self.block(
                full, "motion"
            )
            centres = position @ linear.mT + offset
            # Sub-pixel landing displacement along detector x (zero by default).
            shift_x = phase * torch.sin(2 * math.pi * centres[:, 0])
            centres = torch.stack((centres[:, 0] + shift_x, centres[:, 1]), -1)
            passband = torch.tensor(self.sky.passbands[exposure.band], dtype=DTYPE)
            flux = gain * (self.block(full, "amplitude") @ passband)
            if exposure.visible is not None:
                flux = flux * torch.tensor(exposure.visible, dtype=DTYPE)
            intrinsic = linear @ _symmetric(self.block(full, "size")) @ linear.mT
            halo = self.block(full, "halo")
            for part_flux, part_cov in (
                ((1 - halo) * flux, intrinsic),
                (halo * flux, intrinsic + broad),
            ):
                m, c, f = psf_components(centres, part_cov, part_flux)
                means.append(m)
                covs.append(c)
                fluxes.append(f)
        if len(self.sky.blob_mean):
            blob_centre = (
                torch.tensor(self.sky.blob_mean, dtype=DTYPE) @ linear.mT + offset
            )
            blob_cov = linear @ torch.tensor(self.sky.blob_cov, dtype=DTYPE) @ linear.mT
            m, c, f = psf_components(
                blob_centre, blob_cov, gain * self.block(full, "blob")
            )
            means.append(m)
            covs.append(c)
            fluxes.append(f)
        points, weights = self._pixel_points(exposure.shape)
        image = self._integrate(
            points,
            weights,
            torch.cat(means) if means else points.new_zeros((0, 2)),
            torch.cat(covs) if covs else points.new_zeros((0, 2, 2)),
            torch.cat(fluxes) if fluxes else points.new_zeros(0),
        )
        # Diffuse surface brightness: per-pixel solid angle 1/|det H'|.
        area = torch.linalg.det(linear).abs().reciprocal()
        centres = points.mean(1)
        sky_xy = torch.linalg.solve(linear, (centres - offset).mT).mT
        image = image + gain * area * (
            self.block(full, "diffuse")[0]
            + sky_xy @ self.block(full, "diffuse_gradient")
        )
        detector = centres - centres.new_tensor(
            [(exposure.shape[1] - 1) / 2, (exposure.shape[0] - 1) / 2]
        )
        image = (
            image
            + self.block(full, f"pedestal:{exposure.name}")[0]
            + detector @ self.block(full, f"plane:{exposure.name}")
        )
        if exposure.template is not None:
            image = image + self.block(full, f"template:{camera}")[0] * torch.tensor(
                exposure.template.ravel(), dtype=DTYPE
            )
        return image.reshape(exposure.shape)

    def images(self, free_values: Tensor | None = None) -> list[Tensor]:
        full = self.full(free_values)
        return [self.render(full, exposure) for exposure in self.exposures]

    def whitened(self, free_values: Tensor | None = None) -> Tensor:
        """Retained whitened means, concatenated over exposures."""
        full = self.full(free_values)
        rows = [self.render(full, e)[torch.from_numpy(e.mask)] for e in self.exposures]
        return torch.cat(rows) * self.root_precision

    def jacobian(self, free_values: Tensor | None = None) -> Tensor:
        """Whitened Jacobian in declared steps, ``L^-1 dm/dtheta D_theta``."""
        point = self.initial if free_values is None else free_values

        def scaled(x: Tensor) -> Tensor:
            return self.whitened(point + x * self.steps)

        zero = torch.zeros_like(point)

        def column(tangent: Tensor) -> Tensor:
            return torch.func.jvp(scaled, (zero,), (tangent,))[1]

        basis = torch.eye(len(point), dtype=DTYPE)
        return torch.func.vmap(column, chunk_size=8)(basis).mT
