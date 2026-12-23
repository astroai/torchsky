"""Profile repeated-visit photometry with a conditioned Gaussian core and wing.

This bounded v7 experiment uses known astrometry, source shapes, bandpass
conversion and diagonal noise variance. Each visit has its own additive detector
pedestal. The nonlinear design predicts log PSF sigma in detector pixels from
metadata; the spectral design maps shared light-curve coefficients to atom flux
at that visit. Both designs must be specified independently of target pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from torch import Tensor
from torchsky.map.operators.continuous_response import AchromaticPixelResponse
from torchsky.map.operators.epsf import GaussianPixelResponse, PixelIntegratedResponse

from stage1_solver import ExposureSpec
from torchsky_bridge import (
    NativeVisit,
    SkyNodes,
    SpectralFit,
    VisitData,
    bind_visit,
    fit_shared_spectra,
)


@dataclass(frozen=True)
class GaussianWing:
    """One shared wing fraction and ratio to the core sigma."""

    width_ratio: Tensor
    logit: Tensor

    @property
    def fraction(self) -> Tensor:
        return self.logit.sigmoid()


@dataclass(frozen=True)
class CalibrationVisit:
    """Native exposure, response metadata, and band-integrated flux design.

    The response row gives log sigma in pixels at unit coefficients. Spectra
    has shape [coefficient, atom, 1] and already includes throughput. Use
    independent noise variance in the exposure, in squared image units.
    """

    exposure: ExposureSpec
    log_sigma_design: Tensor
    spectra: Tensor

    def bind(
        self,
        sky: SkyNodes,
        log_sigma_coefficients: Tensor,
        wing: GaussianWing | None = None,
    ) -> NativeVisit:
        return self._bind_log_sigma(
            sky, self.log_sigma_design @ log_sigma_coefficients, wing
        )

    def _bind_log_sigma(
        self, sky: SkyNodes, log_sigma: Tensor, wing: GaussianWing | None = None
    ) -> NativeVisit:
        sigma = log_sigma.exp()
        core = GaussianPixelResponse(sigma)
        pixel_response: PixelIntegratedResponse = core
        if wing is not None:
            tail = GaussianPixelResponse(sigma * wing.width_ratio)
            fraction = wing.fraction

            def mixture(offset_xy: Tensor) -> Tensor:
                # Both components have unit flux on the infinite plane.
                return torch.lerp(core(offset_xy), tail(offset_xy), fraction)

            pixel_response = mixture
        return bind_visit(
            sky,
            self.exposure,
            AchromaticPixelResponse(pixel_response),
            wavelength_angstrom=sigma.new_tensor([6500.0]),
            wavelength_measure=sigma.new_ones(1),
        )

    def data(
        self,
        sky: SkyNodes,
        log_sigma_coefficients: Tensor,
        wing: GaussianWing | None = None,
    ) -> VisitData:
        pixels = self.spectra.new_tensor(self.exposure.y)
        precision = self.spectra.new_tensor(self.exposure.var0).reciprocal()
        return VisitData(
            self.bind(sky, log_sigma_coefficients, wing),
            self.spectra,
            pixels,
            precision,
        )


@dataclass(frozen=True)
class CalibrationFit:
    """Photometry, PSF parameters, and a local joint Gauss-Newton covariance.

    Joint order is shared photometry, visit pedestals, then log-PSF
    coefficients, wing logit and log wing-width excess if learned. The
    covariance uses known absolute noise variance. It includes local PSF
    coupling and omits model discrepancy.
    The singular values describe the whitened Jacobian after unit-normalizing
    its columns, so the rank diagnostic is independent of parameter units.
    """

    log_sigma_coefficients: Tensor
    photometry: SpectralFit
    joint_covariance: Tensor
    singular_values: Tensor
    wing: GaussianWing | None = None

    def predict_scene(self, sky: SkyNodes, visit: CalibrationVisit) -> Tensor:
        """Use visit metadata without reading its pixels or fitting a pedestal."""
        spectrum = torch.einsum(
            "k,knl->nl", self.photometry.coefficients, visit.spectra
        )
        return visit.bind(sky, self.log_sigma_coefficients, self.wing).forward(spectrum)


def fit_response(
    sky: SkyNodes,
    visits: list[CalibrationVisit],
    initial_log_sigma: Tensor,
    *,
    learn_psf: bool = True,
    wing_width_ratio: float | None = None,
    initial_wing_fraction: float = 0.15,
    learn_wing_width: bool = False,
) -> CalibrationFit:
    """Profile fluxes and pedestals exactly at each trial PSF.

    This CPU float64 experiment is for small postage stamps. The optimizer
    uses Torch derivatives of the profiled chi-square. Invalid or unidentifiable
    fits raise instead of returning photometry with an undefined uncertainty.
    With a wing ratio, fit one shared fractional PSF mass for the wider
    component. Set learn_wing_width to infer the shared ratio from its initial
    value. The optimized ratio is one plus the exponential of a free parameter,
    which keeps the wing broader than the core.
    """
    if not visits or initial_log_sigma.ndim != 1 or not initial_log_sigma.numel():
        raise ValueError("need training visits and a vector of PSF coefficients")
    if (
        initial_log_sigma.device.type != "cpu"
        or initial_log_sigma.dtype != torch.float64
    ):
        raise ValueError("the bounded optimizer uses CPU float64")
    if not bool(initial_log_sigma.isfinite().all()):
        raise ValueError("initial PSF coefficients must be finite")
    design = torch.stack([v.log_sigma_design for v in visits])
    if design.shape != (len(visits), initial_log_sigma.numel()):
        raise ValueError("visit PSF designs must match the coefficient vector")
    if not bool(design.isfinite().all()):
        raise ValueError("visit PSF designs must be finite")
    if learn_psf and torch.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("training visits do not identify all PSF coefficients")
    for visit in visits:
        exposure = visit.exposure
        if (
            exposure.var0.shape != exposure.mask.shape
            or exposure.mask.dtype != np.bool_
        ):
            raise ValueError("visit variance and boolean mask must match")
        variance = exposure.var0[exposure.mask]
        if not np.isfinite(variance).all() or np.any(variance <= 0):
            raise ValueError("retained pixels require positive finite variance")

    parameter = initial_log_sigma.detach().clone()
    n_width = parameter.numel()
    if learn_wing_width and (wing_width_ratio is None or not learn_psf):
        raise ValueError("learning the wing width requires a learnable wing PSF")
    if wing_width_ratio is not None:
        if not np.isfinite(wing_width_ratio) or wing_width_ratio <= 1.0:
            raise ValueError("the wing width ratio must be finite and greater than one")
        if not 0.0 < initial_wing_fraction < 1.0:
            raise ValueError("the initial wing fraction must be between zero and one")
        parameter = torch.cat(
            (parameter, parameter.new_tensor([initial_wing_fraction]).logit())
        )
        if learn_wing_width:
            parameter = torch.cat(
                (parameter, parameter.new_tensor([np.log(wing_width_ratio - 1.0)]))
            )

    def get_wing(trial: Tensor) -> GaussianWing | None:
        if wing_width_ratio is None:
            return None
        ratio = (
            1.0 + trial[n_width + 1].exp()
            if learn_wing_width
            else trial.new_tensor(wing_width_ratio)
        )
        return GaussianWing(ratio, trial[n_width])

    def profile(trial: Tensor) -> SpectralFit:
        wing = get_wing(trial)
        return fit_shared_spectra(
            [visit.data(sky, trial[:n_width], wing) for visit in visits]
        )

    if learn_psf:
        n_pixels = sum(np.count_nonzero(v.exposure.mask) for v in visits)

        def objective(value: np.ndarray) -> tuple[float, np.ndarray]:
            trial = torch.tensor(value, dtype=parameter.dtype, requires_grad=True)
            loss = profile(trial).chi2.sum() / n_pixels
            (gradient,) = torch.autograd.grad(loss, trial)
            return loss.item(), gradient.numpy()

        optimum = minimize(
            objective,
            parameter.numpy(),
            method="BFGS",
            jac=True,
            options={"gtol": 1e-6},
        )
        if not optimum.success:
            raise RuntimeError(f"profiled PSF optimization failed: {optimum.message}")
        parameter = parameter.new_tensor(optimum.x)

    log_sigma = parameter[:n_width]
    wing = get_wing(parameter)
    photometry = profile(parameter)
    covariance, singular_values = _joint_covariance(
        sky,
        visits,
        log_sigma,
        photometry.coefficients,
        learn_psf=learn_psf,
        wing=wing,
        learn_wing_width=learn_wing_width,
    )
    return CalibrationFit(log_sigma, photometry, covariance, singular_values, wing)


def _joint_covariance(
    sky: SkyNodes,
    visits: list[CalibrationVisit],
    log_sigma: Tensor,
    coefficients: Tensor,
    *,
    learn_psf: bool,
    wing: GaussianWing | None,
    learn_wing_width: bool,
) -> tuple[Tensor, Tensor]:
    rows = []
    offsets = torch.eye(len(visits), dtype=log_sigma.dtype)
    for index, visit in enumerate(visits):
        data = visit.data(sky, log_sigma, wing)
        keep = data.response.mask & (data.precision > 0)
        source = data.response.forward(data.spectra)[:, keep].mT
        pedestal = offsets[index].expand(len(source), -1)
        template = [source, pedestal]
        if learn_psf:
            # Differentiate the core scale at fixed flux, then apply the
            # visit's linear design for the log scale.
            spectrum = torch.einsum("k,knl->nl", coefficients, data.spectra)

            def gaussian_scene(width: Tensor) -> Tensor:
                response = visit._bind_log_sigma(sky, width)
                return response.forward(spectrum)[keep]

            width = visit.log_sigma_design @ log_sigma
            core, derivative = torch.autograd.functional.jvp(
                gaussian_scene, width, torch.ones_like(width)
            )
            if wing is not None:
                tail_width = width + wing.width_ratio.log()
                tail, tail_derivative = torch.autograd.functional.jvp(
                    gaussian_scene, tail_width, torch.ones_like(tail_width)
                )
                fraction = wing.fraction
                derivative = torch.lerp(derivative, tail_derivative, fraction)
            template.append(derivative[:, None] * visit.log_sigma_design)
            if wing is not None:
                template.append(((tail - core) * fraction * (1 - fraction))[:, None])
                if learn_wing_width:
                    log_width_derivative = 1.0 - wing.width_ratio.reciprocal()
                    template.append(
                        (tail_derivative * fraction * log_width_derivative)[:, None]
                    )
        rows.append(torch.cat(template, dim=-1) * data.precision[keep].sqrt()[:, None])
    jacobian = torch.cat(rows)
    scales = torch.linalg.vector_norm(jacobian, dim=0)
    if bool((scales == 0).any()):
        raise ValueError("joint scene and PSF model has a zero information column")
    _, singular, vh = torch.linalg.svd(jacobian / scales, full_matrices=False)
    if (
        singular[-1]
        <= torch.finfo(singular.dtype).eps * max(jacobian.shape) * singular[0]
    ):
        raise ValueError("joint scene and PSF model is rank deficient")
    factor = vh.mT / scales[:, None] / singular
    return factor @ factor.mT, singular
