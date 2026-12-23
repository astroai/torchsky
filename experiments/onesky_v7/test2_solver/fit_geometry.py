"""Fit a shared sky and relative instrument geometry on small native visits."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import torch
from scipy.optimize import least_squares, minimize
from stage1_solver import ExposureSpec, LinearTangentWCS
from torch import Tensor
from torchsky_bridge import NativeVisit, SkyNodes, SpectralFit, bind_visit

from torchsky.map.operators.continuous_response import NativeSpectralPixelResponse
from torchsky.map.operators.stellar_photometry import profile_scene_background

GeometryMode = Literal["fixed", "translation", "affine"]


@dataclass(frozen=True)
class GeometryVisit:
    """One instrument's native exposure, known response and flux design.

    The shared spectra design has shape [coefficient, atom, 1]. Calibrated
    throughput enters through the design or the pixel response, once in total.
    """

    exposure: ExposureSpec
    instrument: str
    spectra: Tensor
    response: NativeSpectralPixelResponse

    def _validate_spectra(self, sky: SkyNodes, count: int) -> None:
        if (
            not count
            or self.spectra.shape != (count, len(sky.position), 1)
            or self.spectra.dtype != sky.position.dtype
            or self.spectra.device != sky.position.device
            or not bool(self.spectra.isfinite().all())
        ):
            raise ValueError(
                "expected matching finite float64 spectra [coefficient, atom, 1]"
            )

    def bind(self, sky: SkyNodes, translation: Tensor, affine: Tensor) -> NativeVisit:
        """Apply the instrument correction in the sky plane, before the header."""
        exposure = self.exposure
        if type(exposure.wcs) is not LinearTangentWCS:
            raise ValueError("the geometry experiment requires linear tangent WCS")
        determinant = torch.linalg.det(affine)
        if not bool(torch.isfinite(determinant) & (determinant > 0)):
            raise ValueError(
                "instrument correction must preserve a nonsingular orientation"
            )
        pixel_origin, header = exposure.wcs.sky_to_pixel_and_jacobian(np.zeros((1, 2)))
        origin = sky.position.new_tensor(pixel_origin[0])
        header = sky.position.new_tensor(header[0])

        def project(nodes: Tensor) -> Tensor:
            return (nodes @ affine.mT + translation) @ header.mT + origin

        pixel_area = None
        if exposure.surface_brightness:
            pixel_area = torch.linalg.det(header @ affine).abs().reciprocal()
            pixel_area = pixel_area.expand(exposure.y.shape)
        return bind_visit(
            sky,
            exposure,
            self.response,
            wavelength_angstrom=sky.position.new_tensor([6500.0]),
            wavelength_measure=sky.position.new_ones(1),
            project=project,
            pixel_area_arcsec2=pixel_area,
        )


@dataclass(frozen=True)
class GeometryDiagnostics:
    """Information from retained native pixels and known diagonal precision.

    The geometry spectrum profiles out shared flux, visit pedestals, and sky
    positions. It uses translations in arcsec and dimensionless affine matrix
    entries. The joint spectrum uses those units, sky positions in arcsec,
    and the supplied flux and native pedestal units. Columns are unscaled.
    Rows of the null vectors are orthonormal in the stated parameter units.
    The geometry basis follows the final instrument entries of covariance_order.
    """

    geometry_singular_values: Tensor
    geometry_rank: int
    geometry_rank_tolerance: float
    geometry_null_vectors: Tensor
    joint_singular_values: Tensor
    joint_rank: int
    joint_rank_tolerance: float
    joint_null_vectors: Tensor


@dataclass(frozen=True)
class GeometryFit:
    """Reference-frame sky, camera corrections, and local joint uncertainty.

    The joint covariance uses known absolute variance and the Gauss-Newton
    linearization. Its row labels are in covariance_order. It is unavailable
    when the joint Jacobian has unsupported directions. The covariance in
    photometry is conditional on the fitted sky positions and geometry.
    """

    sky: SkyNodes
    translations: dict[str, Tensor]
    affine: dict[str, Tensor]
    photometry: SpectralFit
    joint_covariance: Tensor | None
    covariance_order: tuple[str, ...]
    diagnostics: GeometryDiagnostics

    def predict_scene(self, visit: GeometryVisit) -> Tensor:
        """Predict the masked signal from metadata and an identified fit.

        Unseen visits may respond to training null directions, so a
        rank-deficient training solution cannot make blind predictions.
        """
        if visit.instrument not in self.translations:
            raise ValueError(f"no geometry fit for instrument {visit.instrument!r}")
        if self.joint_covariance is None:
            raise ValueError(
                "rank-deficient training geometry cannot predict an unseen visit"
            )
        visit._validate_spectra(self.sky, self.photometry.coefficients.numel())
        spectral_flux = torch.einsum(
            "k,knl->nl", self.photometry.coefficients, visit.spectra
        )
        return visit.bind(
            self.sky, self.translations[visit.instrument], self.affine[visit.instrument]
        ).forward(spectral_flux)


def _spectrum(
    matrix: Tensor, *, tolerance_scale: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor, int, float]:
    """Return the left basis, complete singular spectrum, right basis and rank."""
    rows, columns = matrix.shape
    if not columns:
        return matrix, matrix.new_empty(0), matrix.new_empty((0, 0)), 0, 0.0
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=rows < columns)
    scale = singular[0] if tolerance_scale is None else tolerance_scale
    tolerance = (torch.finfo(matrix.dtype).eps * max(matrix.shape) * scale).item()
    rank = int((singular > tolerance).sum())
    singular = torch.nn.functional.pad(singular, (0, columns - singular.numel()))
    return u, singular, vh, rank, tolerance


def _project_out(design: Tensor, nuisance: Tensor) -> Tensor:
    u, _, _, rank, _ = _spectrum(nuisance)
    basis = u[:, :rank]
    return design - basis @ (basis.mT @ design)


class _GeometryModel:
    """Dense forward model and its linearization for the bounded experiment.

    The internal diagnostic entry point accepts reference=None, leaving the
    common frame free. The fit entry point requires a reference instrument.
    Nonlinear parameters are absolute positions then each free instrument's
    translation and, in affine mode, row-major perturbation to the identity.
    """

    def __init__(
        self,
        sky: SkyNodes,
        visits: list[GeometryVisit],
        *,
        reference: str | None,
        mode: GeometryMode,
    ) -> None:
        if (
            not visits
            or sky.position.ndim != 2
            or tuple(sky.position.shape[1:]) != (2,)
        ):
            raise ValueError("expected training visits and sky positions [atom, 2]")
        if sky.position.device.type != "cpu" or sky.position.dtype != torch.float64:
            raise ValueError("the bounded optimizer uses CPU float64")
        if not len(sky.position) or not bool(sky.position.isfinite().all()):
            raise ValueError("expected nonempty finite sky positions")
        if mode not in ("fixed", "translation", "affine"):
            raise ValueError(f"unknown geometry mode {mode!r}")
        if any(not isinstance(v.instrument, str) or not v.instrument for v in visits):
            raise ValueError("every visit needs an instrument name")
        self.instruments = sorted({v.instrument for v in visits})
        if reference is not None and reference not in self.instruments:
            raise ValueError("the reference instrument must have a training visit")
        self.sky = sky
        self.visits = visits
        self.free_instruments = [
            name for name in self.instruments if name != reference and mode != "fixed"
        ]
        self.mode = mode
        self.n_positions = sky.position.numel()
        self.n_coefficients = len(visits[0].spectra) if visits[0].spectra.ndim else 0
        self.n_linear = self.n_coefficients + len(visits)
        self.stride = 6 if mode == "affine" else 2
        self.initial = torch.cat(
            (
                sky.position.detach().flatten(),
                sky.position.new_zeros(self.stride * len(self.free_instruments)),
            )
        )
        self.identity = torch.eye(
            2, dtype=sky.position.dtype, device=sky.position.device
        )
        self.size = max(v.exposure.y.size for v in visits)
        pixels, weights = [], []
        for visit in visits:
            exposure = visit.exposure
            shape = exposure.y.shape
            if (
                len(shape) != 2
                or exposure.mask.shape != shape
                or exposure.var0.shape != shape
                or exposure.mask.dtype != np.bool_
            ):
                raise ValueError(
                    "expected native pixels, matching variance and boolean mask"
                )
            variance = exposure.var0[exposure.mask]
            if not np.isfinite(variance).all() or np.any(variance <= 0):
                raise ValueError("retained pixels require positive finite variance")
            visit._validate_spectra(sky, self.n_coefficients)
            precision = np.zeros(shape)
            precision[exposure.mask] = 1 / variance
            pad = (0, self.size - exposure.y.size)
            pixels.append(
                torch.nn.functional.pad(
                    sky.position.new_tensor(exposure.y).flatten(), pad
                )
            )
            weights.append(
                torch.nn.functional.pad(
                    sky.position.new_tensor(precision).flatten(), pad
                )
            )
        self.pixels = torch.stack(pixels)
        self.precision = torch.stack(weights)
        self.keep = self.precision > 0
        self.root_precision = self.precision[self.keep].sqrt()
        self.local_design = torch.ones_like(self.pixels[..., None])
        visit_ids = torch.where(self.keep)[0]
        self.whitened_pedestals = (
            torch.nn.functional.one_hot(visit_ids, num_classes=len(visits))
            * self.root_precision[:, None]
        )
        self.covariance_order = self._covariance_order()

    def _covariance_order(self) -> tuple[str, ...]:
        labels = [f"flux[{index}]" for index in range(self.n_coefficients)]
        labels.extend(f"pedestal[{index}]" for index in range(len(self.visits)))
        labels.extend(
            f"position[{atom}].{axis}_arcsec"
            for atom in range(len(self.sky.position))
            for axis in ("x", "y")
        )
        for name in self.free_instruments:
            labels.extend(f"translation[{name}].{axis}_arcsec" for axis in ("x", "y"))
            if self.mode == "affine":
                labels.extend(
                    f"affine[{name}].{entry}" for entry in ("xx", "xy", "yx", "yy")
                )
        return tuple(labels)

    def unpack(
        self, parameters: Tensor
    ) -> tuple[SkyNodes, dict[str, Tensor], dict[str, Tensor]]:
        sky = replace(self.sky, position=parameters[: self.n_positions].reshape(-1, 2))
        translations = {name: parameters.new_zeros(2) for name in self.instruments}
        affine = dict.fromkeys(self.instruments, self.identity)
        corrections = parameters[self.n_positions :].reshape(-1, self.stride)
        for name, correction in zip(self.free_instruments, corrections, strict=True):
            translations[name] = correction[:2]
            if self.mode == "affine":
                affine[name] = self.identity + correction[2:].reshape(2, 2)
        return sky, translations, affine

    def _source_design(self, parameters: Tensor) -> Tensor:
        sky, translations, affine = self.unpack(parameters)
        designs = []
        for visit in self.visits:
            name = visit.instrument
            design = visit.bind(sky, translations[name], affine[name]).forward(
                visit.spectra
            )
            pad = (0, self.size - visit.exposure.y.size)
            designs.append(torch.nn.functional.pad(design.flatten(1), pad).mT)
        return torch.stack(designs)

    def _profile(self, design: Tensor) -> SpectralFit:
        fit = profile_scene_background(
            self.pixels, self.local_design, design, inverse_variance=self.precision
        )
        return SpectralFit(
            fit.background, fit.background_covariance, fit.scene[:, 0], fit.chi2
        )

    def _residual(self, design: Tensor, fit: SpectralFit) -> Tensor:
        residual = self.pixels - design @ fit.coefficients - fit.offsets[:, None]
        return residual[self.keep] * self.root_precision

    def weighted_scene(self, parameters: Tensor, coefficients: Tensor) -> Tensor:
        """Retained, whitened source signal at fixed flux, without pedestals."""
        design = self._source_design(parameters)[self.keep]
        return (design @ coefficients) * self.root_precision

    def profiled_residual(self, parameters: Tensor) -> Tensor:
        """Retained, whitened data residual with exact flux and pedestal solves."""
        design = self._source_design(parameters)
        return self._residual(design, self._profile(design))

    def _physical_parameters(self, trial: Tensor) -> Tensor:
        """Use a rotation and positive triangular factor during affine search."""
        if self.mode != "affine":
            return trial
        cameras = trial[self.n_positions :].reshape(-1, self.stride)
        angle, log_x, upper, log_y = cameras[:, 2:].unbind(dim=-1)
        c, s = angle.cos(), angle.sin()
        scale_x, scale_y = log_x.exp(), log_y.exp()
        delta = torch.stack(
            (
                c * scale_x - 1,
                c * upper - s * scale_y,
                s * scale_x,
                s * upper + c * scale_y - 1,
            ),
            dim=-1,
        )
        cameras = torch.cat((cameras[:, :2], delta), dim=-1)
        return torch.cat((trial[: self.n_positions], cameras.flatten()))

    def _objective(self, trial: Tensor) -> Tensor:
        design = self._source_design(self._physical_parameters(trial))
        with torch.no_grad():
            fit = self._profile(design)
        # The linear normal equations eliminate the derivative of the fitted
        # coefficients from the derivative of this squared residual norm.
        return 0.5 * self._residual(design, fit).square().mean()

    def joint_jacobian(self, parameters: Tensor, coefficients: Tensor) -> Tensor:
        """Whitened derivative of the predicted signal in covariance order."""
        design = (
            self._source_design(parameters)[self.keep] * self.root_precision[:, None]
        )
        nonlinear = torch.func.jacfwd(self.weighted_scene)(parameters, coefficients)
        return torch.cat((design, self.whitened_pedestals, nonlinear), dim=1)

    def _initial_preconditioner(self) -> Tensor:
        """Scale the optimizer by the initial profiled Gauss-Newton curvature."""
        fit = self._profile(self._source_design(self.initial))
        jacobian = self.joint_jacobian(self.initial, fit.coefficients)
        linear = jacobian[:, : self.n_linear]
        physical = jacobian[:, self.n_linear :]
        chart = torch.func.jacfwd(self._physical_parameters)(self.initial)
        trial = _project_out(physical @ chart, linear)
        _, singular, right, rank, _ = _spectrum(trial)
        # Keep a unit optimizer scale in unsupported directions. The
        # preconditioner is full rank and does not add information to the fit.
        scale = singular.new_ones(len(singular))
        scale[:rank] = len(jacobian) ** 0.5 / singular[:rank]
        return right.mT * scale

    def diagnose(
        self, parameters: Tensor, coefficients: Tensor
    ) -> tuple[GeometryDiagnostics, Tensor | None]:
        jacobian = self.joint_jacobian(parameters, coefficients)
        _, singular, right, rank, tolerance = _spectrum(jacobian)
        covariance = None
        if rank == jacobian.shape[1]:
            factor = right.mT / singular
            covariance = factor @ factor.mT

        split = self.n_linear + self.n_positions
        nuisance, geometry = jacobian[:, :split], jacobian[:, split:]
        if geometry.shape[1]:
            geometry_scale = torch.linalg.matrix_norm(geometry, ord=2)
            geometry = _project_out(geometry, nuisance)
        else:
            geometry_scale = None
        _, gs, gr, geometry_rank, geometry_tolerance = _spectrum(
            geometry, tolerance_scale=geometry_scale
        )
        diagnostics = GeometryDiagnostics(
            gs,
            geometry_rank,
            geometry_tolerance,
            gr[geometry_rank:],
            singular,
            rank,
            tolerance,
            right[rank:],
        )
        return diagnostics, covariance


def fit_geometry(
    sky: SkyNodes,
    visits: list[GeometryVisit],
    *,
    reference: str,
    mode: GeometryMode = "translation",
) -> GeometryFit:
    """Profile native photometry while fitting sky positions and camera geometry.

    The reference camera defines the shared celestial frame. In fixed mode
    every camera keeps its header geometry and the sky positions are fitted.
    Otherwise each non-reference camera has one static translation and, in
    affine mode, one static matrix. Velocities, shapes and native responses are
    fixed. In affine mode the reference also sets the physical tangent-plane
    metric used by those shapes and motions. With the reference released, a
    common translation is an exact frame gauge. A change of affine frame would
    have to transform shapes and motions as well. The local solve expects an
    initial catalog close to the solution.
    """
    if not isinstance(reference, str) or not reference:
        raise ValueError("a named reference instrument is required")
    model = _GeometryModel(sky, visits, reference=reference, mode=mode)
    with torch.no_grad():
        preconditioner = model._initial_preconditioner()

    def trial_parameters(value: Tensor) -> Tensor:
        return model.initial + preconditioner @ value

    def objective(value: np.ndarray) -> tuple[float, np.ndarray]:
        coordinates = torch.from_numpy(value).requires_grad_()
        loss = model._objective(trial_parameters(coordinates))
        (gradient,) = torch.autograd.grad(loss, coordinates)
        return loss.item(), gradient.numpy()

    optimum = minimize(
        objective,
        np.zeros_like(model.initial.numpy()),
        method="BFGS",
        jac=True,
        # At this score, a unit-curvature step changes the mean objective by
        # order machine epsilon in the preconditioned coordinates.
        options={"gtol": torch.finfo(model.initial.dtype).eps ** 0.5},
    )
    if not optimum.success:
        # Near roundoff the scalar objective may lose line-search resolution
        # while its residuals still support an accurate least-squares step.
        def profiled(trial: Tensor) -> Tensor:
            return model.profiled_residual(
                model._physical_parameters(trial_parameters(trial))
            )

        profile_jacobian = torch.func.jacfwd(profiled)
        optimum = least_squares(
            lambda value: profiled(torch.from_numpy(value)).detach().numpy(),
            optimum.x,
            jac=lambda value: (
                profile_jacobian(torch.from_numpy(value)).detach().numpy()
            ),
            method="trf",
            x_scale="jac",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        if not optimum.success:
            raise RuntimeError(
                f"profiled geometry optimization failed: {optimum.message}"
            )

    parameters = model._physical_parameters(
        trial_parameters(torch.from_numpy(optimum.x))
    )
    with torch.no_grad():
        photometry = model._profile(model._source_design(parameters))
        diagnostics, covariance = model.diagnose(parameters, photometry.coefficients)
    fitted_sky, translations, affine = model.unpack(parameters)
    return GeometryFit(
        fitted_sky,
        translations,
        affine,
        photometry,
        covariance,
        model.covariance_order,
        diagnostics,
    )
