"""Independent injected truth for repeated-visit PSF and photometry recovery."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.special import expit

from fit_response import CalibrationVisit, fit_response
from stage1_solver import ExposureSpec, LinearTangentWCS, SkyAtoms
from torchsky_bridge import SkyNodes

# stage1_solver adds the adjacent Test 1 reference directory to the import path.
from psf_models import make_gaussian_optical_psf
from ref_f6 import exact_erf_pixel_gaussian_2d

DTYPE = torch.float64
EPOCH = 2020.0


def _truth():
    atoms = SkyAtoms(
        pos_sky=np.array([[-0.06, -0.06], [0.065, -0.015], [0.15, 0.18]]),
        vel_sky=np.array([[0.012, -0.006], [0.0, 0.0], [0.0, 0.0]]),
        cov_sky=np.array([np.zeros((2, 2)), np.zeros((2, 2)), np.eye(2) * 0.074**2]),
        is_point=np.array([True, True, False]),
        weights=np.zeros((3, 1)),
        birth_order=np.zeros(3, dtype=int),
    )
    log_sigma = torch.tensor([np.log(1.03), np.log(0.86), 0.18], dtype=DTYPE)
    # Primary mean and temporal amplitude, companion mean and temporal
    # amplitude, and one shared extended component. Units are integrated flux.
    flux = torch.tensor([110.0, 23.0, 48.0, -10.0, 72.0], dtype=DTYPE)
    return atoms, flux, log_sigma


def _analytic_image(atoms, wcs, epoch, width, flux):
    # Gaussian closure under convolution. The oracle integrates with SciPy's
    # erf directly, without Torchsky, source nodes, or the lab FFT.
    xy = wcs.sky_to_pixel(atoms.pos_sky + (epoch - EPOCH) * atoms.vel_sky)
    variances = width**2 + atoms.cov_sky[:, 0, 0] / wcs.pix_scale_arcsec**2
    return sum(
        total * exact_erf_pixel_gaussian_2d(wcs.H, wcs.W, x, y, var, var)
        for (x, y), var, total in zip(xy, variances, flux, strict=True)
    )


def _analytic_mixture_image(atoms, wcs, epoch, width, flux, wing_fraction, wing_ratio):
    core = _analytic_image(atoms, wcs, epoch, width, flux)
    if wing_fraction == 0:
        return core
    wing = _analytic_image(atoms, wcs, epoch, width * wing_ratio, flux)
    return (1 - wing_fraction) * core + wing_fraction * wing


def _observations(atoms, flux, log_sigma, *, wing_fraction=0.0, wing_ratio=2.5):
    rng = np.random.default_rng(102)
    focus_schedule = [-1.0, 0.85, 0.40, -0.94, 1.0, -0.11, -0.32, 0.33]
    visits, scenes, backgrounds, intrinsic_fluxes = [], [], [], []
    for index, focus in enumerate(focus_schedule):
        instrument = index % 2
        shape = (11, 13) if instrument == 0 else (13, 12)
        wcs = LinearTangentWCS(
            *shape,
            pix_scale_arcsec=(0.11, 0.14)[instrument],
            rot_rad=0.19 * index,
            shift_pix=(0.31 * np.sin(index), 0.41 * np.cos(index)),
        )
        epoch = EPOCH + 0.4 * index
        phase_primary = np.sin(1.53 * index)
        phase_companion = np.cos(1.15 * index + 0.4)
        throughput = (0.9, 0.73)[instrument]
        unit_factor = 1 / wcs.pix_scale_arcsec**2 if instrument else 1.0
        background = (1.9 + 0.45 * np.cos(1.39 * index)) * unit_factor
        variance = np.broadcast_to(
            (np.linspace(0.14, 0.23, wcs.W) * unit_factor) ** 2, shape
        ).copy()
        width = np.exp(log_sigma[instrument].item() + focus * log_sigma[2].item())
        intrinsic_flux = np.array(
            [
                flux[0] + flux[1] * phase_primary,
                flux[2] + flux[3] * phase_companion,
                flux[4],
            ]
        )
        scene = unit_factor * _analytic_mixture_image(
            atoms,
            wcs,
            epoch,
            width,
            throughput * intrinsic_flux,
            wing_fraction,
            wing_ratio,
        )
        pixels = scene + background + rng.normal(size=shape) * np.sqrt(variance)
        mask = np.ones(shape, dtype=bool)
        # Every visit has a distinct missing central pixel and one off-source
        # bad pixel. Their values and variances are unavailable to the fit.
        dx, dy = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, -1), (1, -1))[
            index
        ]
        mask[wcs.H // 2 + dy, wcs.W // 2 + dx] = False
        mask[0, index] = False
        pixels[~mask] = variance[~mask] = np.nan
        exposure = ExposureSpec(
            name=f"calibration-{index}",
            y=pixels,
            mask=mask,
            var0=variance,
            # The FFT basis is deliberately uncalibrated. The bridge uses
            # the supplied native response and has no dependency on this field.
            basis=make_gaussian_optical_psf(1.0),
            wcs=wcs,
            band_idx=instrument,
            epoch_yr=epoch,
            surface_brightness=bool(instrument),
        )
        sky_design = throughput * torch.tensor(
            [
                [1, 0, 0],
                [phase_primary, 0, 0],
                [0, 1, 0],
                [0, phase_companion, 0],
                [0, 0, 1],
            ],
            dtype=DTYPE,
        )
        width_design = torch.tensor([1 - instrument, instrument, focus], dtype=DTYPE)
        visits.append(CalibrationVisit(exposure, width_design, sky_design[..., None]))
        scenes.append(torch.tensor(scene))
        backgrounds.append(background)
        intrinsic_fluxes.append(torch.tensor(intrinsic_flux))
    return (
        visits,
        scenes,
        torch.tensor(backgrounds, dtype=DTYPE),
        torch.stack(intrinsic_fluxes),
    )


def _analytic_covariance(atoms, visits, fit, *, learn_wing_width=False):
    rows = []
    step = np.cbrt(np.finfo(np.float64).eps)
    wing_ratio = fit.wing.width_ratio.item() if fit.wing is not None else 1.0
    wing_logit = fit.wing.logit.item() if fit.wing is not None else -np.inf
    for visit, pedestal in zip(visits, np.eye(len(visits)), strict=True):
        exp = visit.exposure
        keep = exp.mask
        width = (visit.log_sigma_design @ fit.log_sigma_coefficients).exp().item()
        factor = exp.wcs.pix_scale_arcsec**-2 if exp.surface_brightness else 1.0

        def render(sigma, flux, logit=wing_logit, ratio=wing_ratio):
            return (
                factor
                * _analytic_mixture_image(
                    atoms, exp.wcs, exp.epoch_yr, sigma, flux, expit(logit), ratio
                )[keep]
            )

        spectra = visit.spectra[..., 0].numpy()
        source = np.column_stack([render(width, flux) for flux in spectra])
        flux = fit.photometry.coefficients.numpy() @ spectra
        derivative = (
            render(width * np.exp(step), flux) - render(width * np.exp(-step), flux)
        ) / (2 * step)
        psf = np.outer(derivative, visit.log_sigma_design.numpy())
        columns = [source, np.broadcast_to(pedestal, (len(source), len(visits))), psf]
        if fit.wing is not None:
            columns.append(
                (
                    render(width, flux, wing_logit + step)
                    - render(width, flux, wing_logit - step)
                )
                / (2 * step)
            )
            if learn_wing_width:
                upper = 1 + (wing_ratio - 1) * np.exp(step)
                lower = 1 + (wing_ratio - 1) * np.exp(-step)
                columns.append(
                    (
                        render(width, flux, ratio=upper)
                        - render(width, flux, ratio=lower)
                    )
                    / (2 * step)
                )
        design = np.column_stack(columns)
        rows.append(design / np.sqrt(exp.var0[keep])[:, None])
    jacobian = np.concatenate(rows)
    return np.linalg.inv(jacobian.T @ jacobian)


def test_joint_response_beats_frozen_psf_on_unseen_visits():
    atoms, flux, log_sigma = _truth()
    sky = SkyNodes.from_atoms(atoms, epoch_yr=EPOCH, order=11)
    visits, scenes, backgrounds, intrinsic_fluxes = _observations(
        atoms, flux, log_sigma
    )
    training, heldout = visits[:6], visits[6:]
    initial = log_sigma.new_tensor([np.log(0.80), np.log(1.24), 0.0])
    fixed = fit_response(sky, training, initial, learn_psf=False)
    fitted = fit_response(sky, training, initial)
    heldout_psf_design = torch.stack([v.log_sigma_design for v in heldout])

    def scores(fit):
        width = (heldout_psf_design @ fit.log_sigma_coefficients).exp()
        true_width = (heldout_psf_design @ log_sigma).exp()
        width_error = (width / true_width - 1).abs()
        scene_error, flux_error = [], []
        for index, visit in enumerate(heldout, start=6):
            exposure = visit.exposure
            mask = exposure.mask
            # Held-out predictions use metadata alone; there is no pedestal
            # fit or photometric refit on the held-out detector values.
            no_pixels = replace(
                exposure,
                y=np.full_like(exposure.y, np.nan),
                var0=np.full_like(exposure.var0, np.nan),
            )
            prediction = fit.predict_scene(sky, replace(visit, exposure=no_pixels))
            scene_error.append(
                torch.linalg.vector_norm(prediction[mask] - scenes[index][mask])
                / torch.linalg.vector_norm(scenes[index][mask])
            )
            predicted_fluxes = fit.photometry.coefficients @ visit.spectra[..., 0]
            throughput = (0.9, 0.73)[exposure.band_idx]
            flux_error.append(
                (predicted_fluxes / (throughput * intrinsic_fluxes[index]) - 1).abs()
            )
        return width_error, torch.stack(scene_error), torch.stack(flux_error)

    fixed_scores = scores(fixed)
    fitted_scores = scores(fitted)
    print(
        "frozen width, scene, component flux relative errors",
        *(x.tolist() for x in fixed_scores),
    )
    print(
        "joint width, scene, component flux relative errors",
        *(x.tolist() for x in fitted_scores),
    )
    print("joint PSF sigma coefficients", fitted.log_sigma_coefficients.tolist())
    print(
        "normalized Jacobian condition number",
        (fitted.singular_values[0] / fitted.singular_values[-1]).item(),
    )
    for fixed_error, fitted_error in zip(fixed_scores, fitted_scores, strict=True):
        assert fitted_error.max() < 0.05
        assert fitted_error.max() < 0.25 * fixed_error.max()
        assert bool((fitted_error < fixed_error).all())
    n_flux = flux.numel()
    n_linear = n_flux + len(training)
    variance = fitted.joint_covariance.diagonal()
    background_z = (
        fitted.photometry.offsets - backgrounds[: len(training)]
    ).abs() / variance[n_flux:n_linear].sqrt()
    psf_z = (fitted.log_sigma_coefficients - log_sigma).abs() / variance[
        n_linear:
    ].sqrt()
    flux_z = (fitted.photometry.coefficients - flux).abs() / variance[:n_flux].sqrt()
    assert background_z.max() < 3
    assert psf_z.max() < 3
    assert flux_z.max() < 3
    assert fitted.singular_values[-1] > 0.1 * fitted.singular_values[0]
    np.testing.assert_allclose(
        fitted.joint_covariance.numpy(),
        _analytic_covariance(atoms, training, fitted),
        rtol=1e-5,
        atol=1e-10,
    )
    # Marginalizing over learnable PSF widths cannot reduce linear flux
    # covariance under the local joint Gaussian approximation.
    torch.testing.assert_close(
        fixed.joint_covariance[:n_flux, :n_flux], fixed.photometry.covariance
    )
    increase = fitted.joint_covariance[:n_flux, :n_flux] - fitted.photometry.covariance
    assert torch.linalg.eigvalsh(increase).min() > -1e-10
    inflation = variance[:n_flux] / fitted.photometry.covariance.diagonal()
    assert inflation.max() > 1.15
    print(
        "joint flux variance inflation",
        inflation.tolist(),
    )
    print(
        "pedestal and PSF errors over marginal standard errors",
        background_z.tolist(),
        psf_z.tolist(),
    )


def test_response_rejects_unobserved_instrument():
    atoms, flux, log_sigma = _truth()
    sky = SkyNodes.from_atoms(atoms, epoch_yr=EPOCH, order=3)
    visits, *_ = _observations(atoms, flux, log_sigma)
    with pytest.raises(ValueError, match="do not identify all PSF coefficients"):
        fit_response(sky, visits[:6:2], log_sigma)


@pytest.mark.parametrize("truth_ratio", [2.5, 3.2])
def test_wing_fit_on_unseen_mixture_visits(truth_ratio):
    atoms, flux, log_sigma = _truth()
    sky = SkyNodes.from_atoms(atoms, epoch_yr=EPOCH, order=11)
    truth_fraction = 0.23
    fixed_ratio = 2.5
    visits, scenes, _, intrinsic_fluxes = _observations(
        atoms, flux, log_sigma, wing_fraction=truth_fraction, wing_ratio=truth_ratio
    )
    initial = log_sigma.new_tensor([np.log(0.95), np.log(1.0), 0.0])
    gaussian = fit_response(sky, visits[:6], initial)
    mixture = fit_response(sky, visits[:6], initial, wing_width_ratio=fixed_ratio)
    assert mixture.wing is not None
    fraction = mixture.wing.fraction.item()

    def predict(fit):
        scene_errors, flux_errors, encircled_energy_errors = [], [], []
        for index in (6, 7):
            visit = visits[index]
            exp = visit.exposure
            empty = np.full_like(exp.y, np.nan)
            heldout = replace(visit, exposure=replace(exp, y=empty, var0=empty))
            prediction = fit.predict_scene(sky, heldout)[exp.mask]
            reference = scenes[index][exp.mask]
            scene_errors.append(
                torch.linalg.vector_norm(prediction - reference)
                / torch.linalg.vector_norm(reference)
            )
            throughput = (0.9, 0.73)[exp.band_idx]
            fitted_flux = (
                fit.photometry.coefficients @ visit.spectra[..., 0]
            ) / throughput
            flux_errors.append((fitted_flux / intrinsic_fluxes[index] - 1).abs())

            def energy(width):
                radii = width.new_tensor([1.0, 2.0, 4.0])
                return -torch.expm1(-0.5 * (radii / width).square())

            true_width = (visit.log_sigma_design @ log_sigma).exp()
            expected = (1 - truth_fraction) * energy(
                true_width
            ) + truth_fraction * energy(true_width * truth_ratio)
            width = (visit.log_sigma_design @ fit.log_sigma_coefficients).exp()
            inferred = energy(width)
            if fit.wing is not None:
                f = fit.wing.fraction
                inferred = (1 - f) * inferred + f * energy(width * fit.wing.width_ratio)
            encircled_energy_errors.append((inferred - expected).abs().max())
        return (
            torch.stack(scene_errors),
            torch.stack(flux_errors),
            torch.stack(encircled_energy_errors),
        )

    gaussian_errors = predict(gaussian)
    mixture_errors = predict(mixture)
    assert bool((mixture_errors[1] < gaussian_errors[1]).all())
    print(f"true wing ratio={truth_ratio} fitted fraction={fraction:.5f}")
    for label, g, m in zip(
        (
            "scene relative L2",
            "intrinsic component relative flux",
            "max encircled-energy error",
        ),
        gaussian_errors,
        mixture_errors,
        strict=True,
    ):
        print(label, "Gaussian", g.tolist(), "core+wing", m.tolist())
        assert bool(
            (m.reshape(2, -1).amax(dim=1) < 0.65 * g.reshape(2, -1).amax(dim=1)).all()
        )
    assert mixture_errors[1].max() < 0.06
    if truth_ratio == fixed_ratio:
        assert abs(fraction - truth_fraction) < 0.04
        assert mixture_errors[1].max() < 0.03
        np.testing.assert_allclose(
            mixture.joint_covariance.numpy(),
            _analytic_covariance(atoms, visits[:6], mixture),
            rtol=1e-4,
            atol=1e-9,
        )
    else:
        learned = fit_response(
            sky,
            visits[:6],
            initial,
            wing_width_ratio=fixed_ratio,
            learn_wing_width=True,
        )
        assert learned.wing is not None
        learned_errors = predict(learned)
        for label, errors in zip(
            (
                "scene relative L2",
                "intrinsic component relative flux",
                "max encircled-energy error",
            ),
            learned_errors,
            strict=True,
        ):
            print(label, "learned wing ratio", errors.tolist())
        ratio = learned.wing.width_ratio.item()
        condition = (learned.singular_values[0] / learned.singular_values[-1]).item()
        wing_covariance = learned.joint_covariance[-2:, -2:]
        logit_se, log_excess_se = wing_covariance.diagonal().sqrt().tolist()
        print(
            f"free wing ratio={ratio:.4f} ± {(ratio - 1) * log_excess_se:.4f}: "
            f"fraction={learned.wing.fraction.item():.5f}, condition={condition:.3f}, "
            f"wing fraction/width correlation={wing_covariance[0, 1].item() / (logit_se * log_excess_se):.3f}"
        )
        assert learned.photometry.chi2.sum() < mixture.photometry.chi2.sum()
        assert abs(ratio - truth_ratio) < abs(fixed_ratio - truth_ratio)
        assert bool((learned_errors[0] < mixture_errors[0]).all())
        assert bool((learned_errors[2] < mixture_errors[2]).all())
        assert learned_errors[1].max() < mixture_errors[1].max()
        np.testing.assert_allclose(
            learned.joint_covariance.numpy(),
            _analytic_covariance(atoms, visits[:6], learned, learn_wing_width=True),
            rtol=1e-4,
            atol=1e-9,
        )
