"""A common sky observed through two cameras, with independent pixel truth."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from fit_geometry import GeometryVisit, _GeometryModel, fit_geometry
from stage1_solver import ExposureSpec, LinearTangentWCS, SkyAtoms
from torchsky_bridge import SkyNodes

from torchsky.map.operators.continuous_response import AchromaticPixelResponse
from torchsky.map.operators.epsf import GaussianPixelResponse

EPOCH = 2020.0
IDENTITY = np.eye(2)
CAMERA_SHIFT = np.array([0.036, -0.028])  # arcsec in the shared tangent plane
CAMERA_AFFINE = np.array([[1.027, -0.022], [0.018, 0.971]])
TRUE_FLUX = np.array([165.0, 142.0, 126.0, 114.0, 89.0, 23.0, 102.0, 154.0, 31.0])
N_TRAIN = 6


def _tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def _training(visits):
    return visits[:N_TRAIN]


def _atoms():
    cov = np.zeros((8, 2, 2))
    cov[6] = [[0.071**2, 0.0015], [0.0015, 0.093**2]]
    cov[7] = [[0.115**2, -0.004], [-0.004, 0.133**2]]
    return SkyAtoms(
        pos_sky=np.array(
            [
                [-0.43, -0.33],
                [0.41, -0.34],
                [-0.42, 0.38],
                [0.42, 0.41],
                [0.06, -0.11],
                [0.19, -0.065],
                [0.14, 0.26],
                [-0.215, 0.07],
            ]
        ),
        vel_sky=np.array([[0.0, 0.0]] * 4 + [[0.010, -0.006]] + [[0.0, 0.0]] * 3),
        cov_sky=cov,
        is_point=np.arange(8) < 6,
        weights=np.zeros((8, 1)),
        birth_order=np.zeros(8, dtype=int),
    )


def _psf_components(index):
    # Unequal opposite offsets give skew wings with zero integrated centroid.
    camera = index % 2
    focus = 1 + 0.09 * np.sin(index * 1.8)
    core = focus * np.array([[0.93, 1.06], [0.83, 0.98]][camera])
    center = np.array([[0.70, -0.32], [-0.45, 0.58]][camera])
    return (
        (0.82, np.zeros(2), core),
        (0.06, center, 2.2 * core),
        (0.12, -center / 2, 1.65 * core),
    )


def _pixel_response(index):
    components = [
        (weight, _tensor(offset), GaussianPixelResponse(_tensor(sigma)))
        for weight, offset, sigma in _psf_components(index)
    ]

    def response(offset):
        return sum(
            weight * kernel(offset - center) for weight, center, kernel in components
        )

    return AchromaticPixelResponse(response)


def _oracle(atoms, visit, index, flux, affine, shift, *, order=12):
    """Convolve full bivariate Gaussians, then integrate with Legendre nodes.

    This uses neither the native WCS projector nor the renderer's Hermite
    sampling of the intrinsic source and erf integration of the PSF.
    """
    exp = visit.exposure
    wcs = exp.wcs
    c, s = np.cos(wcs.rot_rad), np.sin(wcs.rot_rad)
    header = np.array([[c, -s], [s, c]]) / wcs.pix_scale_arcsec
    jac = header @ affine
    origin = np.array([wcs.W / 2, wcs.H / 2]) + wcs.shift_pix
    centers = (
        (atoms.pos_sky + (exp.epoch_yr - EPOCH) * atoms.vel_sky) @ jac.T
        + shift @ header.T
        + origin
    )
    covariances = jac @ atoms.cov_sky @ jac.T
    y, x = np.mgrid[: wcs.H, : wcs.W]
    pixel = np.stack([x, y], axis=-1)
    q, w = np.polynomial.legendre.leggauss(order)
    subpixel = np.stack(np.meshgrid(q / 2, q / 2), axis=-1).reshape(-1, 2)
    quadrature = np.outer(w, w).ravel() / 4
    image = np.zeros_like(x, dtype=float)
    for brightness, center, cov in zip(flux, centers, covariances, strict=True):
        for weight, offset, sigma in _psf_components(index):
            total_cov = cov + np.diag(sigma**2)
            delta = pixel[..., None, :] + subpixel - center - offset
            exponent = np.einsum(
                "...i,ij,...j->...", delta, np.linalg.inv(total_cov), delta
            )
            density = np.exp(-0.5 * exponent) / (
                2 * np.pi * np.sqrt(np.linalg.det(total_cov))
            )
            image += brightness * weight * (density @ quadrature)
    if exp.surface_brightness:
        image *= abs(np.linalg.det(jac))
    return image


def _fixture(*, affine=CAMERA_AFFINE):
    from psf_models import make_gaussian_optical_psf

    atoms = _atoms()
    initial = atoms.pos_sky + 0.014 * np.random.default_rng(1522).normal(size=(8, 2))
    sky = SkyNodes.from_atoms(replace(atoms, pos_sky=initial), epoch_yr=EPOCH, order=11)
    basis = make_gaussian_optical_psf(1.0)
    visits, scenes = [], []
    for index in range(8):
        camera = index % 2
        shape = ((13, 15), (15, 12))[camera]
        wcs = LinearTangentWCS(
            *shape,
            pix_scale_arcsec=(0.105, 0.133)[camera],
            rot_rad=(0.05, -0.48, 0.32, 0.45, -0.39, 0.77, 0.66, -0.64)[index],
            shift_pix=(0.58 * np.sin(1.47 * index), 0.91 * np.cos(index)),
        )
        mask = np.ones(shape, dtype=bool)
        mask[shape[0] // 2 + index % 3 - 1, shape[1] // 2] = False
        mask[0, index] = False
        if index == 3:
            mask[2:13, 8] = False  # a chip gap cutting through the useful footprint
        if index == 7:
            mask[:, :2] = False  # independently withheld footprint loss
        # Set instrumental sky/noise levels in native units without using the
        # hidden affine determinant. Only the incident scene uses true areas.
        scale = wcs.pix_scale_arcsec**-2 if camera else 1.0
        variance = np.broadcast_to(
            (scale * np.linspace(0.11, 0.18, shape[1])) ** 2, shape
        )
        exp = ExposureSpec(
            f"camera-{camera}-visit-{index}",
            np.full(shape, np.nan),
            mask,
            np.where(mask, variance, np.nan),
            basis,
            wcs,
            band_idx=camera,
            epoch_yr=EPOCH + 0.36 * index,
            surface_brightness=bool(camera),
        )
        spectra = np.vstack([np.eye(8), np.zeros(8)])
        spectra[-1, 4] = np.sin(1.41 * index)  # moving variable star
        spectra *= (0.90, 0.78)[camera]
        visit = GeometryVisit(
            exp, ("a", "b")[camera], _tensor(spectra[..., None]), _pixel_response(index)
        )
        scene = _oracle(
            atoms,
            visit,
            index,
            TRUE_FLUX @ spectra,
            affine if camera else IDENTITY,
            CAMERA_SHIFT if camera else np.zeros(2),
        )
        pixels = scene + scale * (2.2 + 0.4 * np.sin(index))
        visits.append(
            replace(visit, exposure=replace(exp, y=np.where(mask, pixels, np.nan)))
        )
        scenes.append(scene)
    return atoms, sky, visits, scenes


def _relative_position_error(atoms, fit):
    delta = fit.sky.position.numpy() - atoms.pos_sky
    pairs = np.triu_indices(len(delta), 1)
    return np.sqrt(np.mean(np.sum((delta[pairs[0]] - delta[pairs[1]]) ** 2, axis=1)))


def _heldout_errors(fit, visits, scenes):
    errors = []
    for visit, scene in zip(visits[N_TRAIN:], scenes[N_TRAIN:], strict=True):
        exp = visit.exposure
        unusable = np.full(exp.y.shape, np.nan)
        stripped = replace(visit, exposure=replace(exp, y=unusable, var0=unusable))
        keep = exp.mask
        residual = fit.predict_scene(stripped).numpy()[keep] - scene[keep]
        errors.append(np.linalg.norm(residual) / np.linalg.norm(scene[keep]))
    return np.array(errors)


def test_joint_affine_predicts_unseen_visits_against_integrated_truth():
    atoms, sky, visits, scenes = _fixture()
    training = _training(visits)
    fits = [
        fit_geometry(sky, training, reference="a", mode=mode)
        for mode in ("fixed", "translation", "affine")
    ]
    fixed, translated, affine = fits
    heldout = np.stack([_heldout_errors(fit, visits, scenes) for fit in fits])
    astrometry = np.array([_relative_position_error(atoms, fit) for fit in fits])
    flux = np.stack(
        [np.abs(fit.photometry.coefficients.numpy() / TRUE_FLUX - 1) for fit in fits]
    )
    exact_position = replace(sky, position=_tensor(atoms.pos_sky))
    model = _GeometryModel(exact_position, training, reference="a", mode="affine")
    params = torch.cat(
        [
            model.initial[:16],
            _tensor(CAMERA_SHIFT),
            _tensor(CAMERA_AFFINE - IDENTITY).flatten(),
        ]
    )
    truth_images = np.concatenate(
        [
            (scene / np.sqrt(visit.exposure.var0))[visit.exposure.mask]
            for scene, visit in zip(scenes[:N_TRAIN], training, strict=True)
        ]
    )
    oracle_convergence = 0.0
    for index, (visit, scene) in enumerate(zip(visits, scenes, strict=True)):
        higher_order = _oracle(
            atoms,
            visit,
            index,
            TRUE_FLUX @ visit.spectra[..., 0].numpy(),
            CAMERA_AFFINE if index % 2 else IDENTITY,
            CAMERA_SHIFT if index % 2 else np.zeros(2),
            order=18,
        )
        oracle_convergence = max(
            oracle_convergence, np.max(np.abs(scene - higher_order)) / np.max(scene)
        )
    discrepancy = _tensor(truth_images) - model.weighted_scene(
        params, _tensor(TRUE_FLUX)
    )
    model_error = discrepancy.abs().max().item()
    # Estimate the position, geometry and flux bias expected from evaluating
    # the exact scene with the renderer's finite source quadrature.
    jacobian = model.joint_jacobian(params, _tensor(TRUE_FLUX))
    quadrature_bias = torch.linalg.lstsq(jacobian, discrepancy).solution.numpy()
    fitted_params = np.concatenate(
        [
            affine.sky.position.numpy().ravel(),
            affine.translations["b"].numpy(),
            (affine.affine["b"].numpy() - IDENTITY).ravel(),
        ]
    )
    known_geometry_errors = []
    for visit, scene in zip(visits[N_TRAIN:], scenes[N_TRAIN:], strict=True):
        matrix, shift = (
            (CAMERA_AFFINE, CAMERA_SHIFT)
            if visit.instrument == "b"
            else (IDENTITY, np.zeros(2))
        )
        response = visit.bind(exact_position, _tensor(shift), _tensor(matrix))
        spectrum = torch.einsum("k,knl->nl", _tensor(TRUE_FLUX), visit.spectra)
        keep = visit.exposure.mask
        error = response.forward(spectrum).numpy()[keep] - scene[keep]
        known_geometry_errors.append(
            np.linalg.norm(error) / np.linalg.norm(scene[keep])
        )
    print("held-out native relative L2 (fixed/translation/affine)", heldout.tolist())
    print("pairwise astrometry RMS [arcsec]", astrometry.tolist())
    print("relative flux error (companion, extended, diffuse)", flux[:, 5:8].tolist())
    print(
        "geometry singular values (arcsec, dimensionless affine)",
        affine.diagnostics.geometry_singular_values.tolist(),
    )
    print(
        "oracle pixel convergence, max weighted renderer error",
        oracle_convergence,
        model_error,
    )
    print("known geometry renderer relative L2", known_geometry_errors)
    print(
        "absolute affine recovery error",
        np.abs(fitted_params[-4:] - params[-4:].numpy()).tolist(),
    )
    assert oracle_convergence < 1e-13
    assert model_error < 0.03  # in units of the supplied per-pixel noise sigma
    np.testing.assert_allclose(
        fitted_params - params.numpy(),
        quadrature_bias[-len(params) :],
        atol=2e-7,
        rtol=0,
    )
    np.testing.assert_allclose(
        affine.photometry.coefficients.numpy() - TRUE_FLUX,
        quadrature_bias[: len(TRUE_FLUX)],
        atol=1e-4,
        rtol=0,
    )
    assert affine.diagnostics.geometry_rank == 6
    assert affine.joint_covariance is not None
    assert np.all(heldout[2] < heldout[1])
    assert np.all(heldout[1] < heldout[0])
    assert np.all(heldout[2] < np.asarray(known_geometry_errors) + 1e-5)
    assert astrometry[2] < 1e-5
    assert np.max(flux[2]) < 1e-4
    assert np.max(flux[2, 5:8]) < np.max(flux[0, 5:8])
    assert fixed.diagnostics.geometry_rank == 0
    assert translated.diagnostics.geometry_rank == 2
    heldout_visit = visits[N_TRAIN]
    with pytest.raises(ValueError, match="spectra"):
        affine.predict_scene(replace(heldout_visit, spectra=heldout_visit.spectra[:1]))


def test_translation_gauge_and_reference_invariance():
    atoms, sky, visits, scenes = _fixture(affine=IDENTITY)
    training = _training(visits)
    left = fit_geometry(sky, training, reference="a")
    right = fit_geometry(sky, training, reference="b")
    np.testing.assert_allclose(left.sky.position, atoms.pos_sky, rtol=0, atol=1e-5)
    np.testing.assert_allclose(left.translations["b"], CAMERA_SHIFT, rtol=0, atol=1e-6)
    for visit in visits[N_TRAIN:]:
        torch.testing.assert_close(
            left.predict_scene(visit), right.predict_scene(visit), rtol=1e-7, atol=1e-5
        )
    torch.testing.assert_close(
        left.translations["b"], -right.translations["a"], rtol=0, atol=1e-7
    )
    torch.testing.assert_close(
        right.sky.position,
        left.sky.position + left.translations["b"],
        rtol=0,
        atol=1e-7,
    )
    assert _heldout_errors(right, visits, scenes).max() < 3e-4

    free = _GeometryModel(left.sky, training, reference=None, mode="translation")
    pars = free.initial.clone()
    pars[-2:] = left.translations["b"]
    jac = free.joint_jacobian(pars, left.photometry.coefficients)
    gauges = np.vstack(
        [
            np.zeros((len(TRUE_FLUX) + N_TRAIN, 2)),
            np.tile(IDENTITY, (8, 1)),
            -np.tile(IDENTITY, (2, 1)),
        ]
    )
    np.testing.assert_allclose(jac.numpy() @ gauges, 0, atol=1e-9, rtol=0)
    singular = torch.linalg.svdvals(jac)
    assert singular[-3] > 1e-3
    assert singular[-2] < 1e-9
    # Explicit finite displacement in both gauge directions preserves all retained pixels.
    delta = _tensor(gauges[len(TRUE_FLUX) + N_TRAIN :]) @ _tensor([0.12, -0.087])
    torch.testing.assert_close(
        free.weighted_scene(pars, left.photometry.coefficients),
        free.weighted_scene(pars + delta, left.photometry.coefficients),
        rtol=1e-13,
        atol=1e-11,
    )


def test_disjoint_visible_sources_have_no_relative_translation_information():
    atoms, sky, visits, _ = _fixture(affine=IDENTITY)
    sky = replace(sky, position=_tensor(atoms.pos_sky))
    training = []
    for index, visit in enumerate(_training(visits)):
        visible = (np.arange(8) < 4) if index % 2 else (np.arange(8) >= 4)
        spectra = visit.spectra * torch.tensor(visible[None, :, None])
        # Each source is observed in only one camera. Fluxes are still measured.
        # Re-express B's positions in its own frame so zero relative shift fits.
        scene = _oracle(
            atoms,
            visit,
            index,
            TRUE_FLUX @ spectra[..., 0].numpy(),
            IDENTITY,
            np.zeros(2),
        )
        exp = visit.exposure
        exposure = replace(exp, y=np.where(exp.mask, scene + 4.0, np.nan))
        training.append(replace(visit, exposure=exposure, spectra=spectra))
    fit = fit_geometry(sky, training, reference="a")
    assert fit.diagnostics.geometry_rank == 0
    assert fit.diagnostics.joint_rank == len(TRUE_FLUX) + N_TRAIN + 16
    assert fit.diagnostics.geometry_null_vectors.shape == (2, 2)
    assert fit.joint_covariance is None
    with pytest.raises(ValueError, match="rank-deficient training geometry"):
        fit.predict_scene(visits[N_TRAIN])
    print(
        "disjoint cameras geometry spectrum",
        fit.diagnostics.geometry_singular_values.tolist(),
    )


def test_geometry_derivative_includes_area_and_evaluates_field_response():
    atoms, sky, visits, _ = _fixture()
    sky = replace(sky, position=_tensor(atoms.pos_sky))
    visit = visits[1]
    parent = visit.response
    broader = AchromaticPixelResponse(GaussianPixelResponse(_tensor([2.8, 2.2])))

    def field_response(
        detector_xy, source_xy, wavelength_angstrom, *, detector_footprint
    ):
        fraction = 0.06 + 0.04 * torch.tanh((source_xy[..., 0] - 5) / 3)
        args = detector_xy, source_xy, wavelength_angstrom
        kwargs = {"detector_footprint": detector_footprint}
        return torch.lerp(parent(*args, **kwargs), broader(*args, **kwargs), fraction)

    # A known spatially varying wing plus surface-brightness units exercises
    # both coefficient motion and the affine pixel-area derivative.
    varying = replace(visit, response=field_response)
    model = _GeometryModel(sky, [visits[0], varying], reference="a", mode="affine")
    pars = model.initial.clone()
    pars[-6:] = torch.cat(
        [_tensor(CAMERA_SHIFT), _tensor(CAMERA_AFFINE - IDENTITY).flatten()]
    )
    direction = _tensor(np.random.default_rng(12).normal(size=len(pars)))
    direction /= direction.norm()
    coeff = _tensor(TRUE_FLUX)
    joint_jacobian = model.joint_jacobian(pars, coeff)
    jac = joint_jacobian[:, -len(pars) :]
    eps = 1e-6
    difference = (
        model.weighted_scene(pars + eps * direction, coeff)
        - model.weighted_scene(pars - eps * direction, coeff)
    ) / (2 * eps)
    exact = jac @ direction
    relative = (difference - exact).norm() / exact.norm()
    print(
        "spatial response and area directional derivative relative error",
        relative.item(),
    )
    assert relative < 1e-7

    residual, profile_derivative = torch.func.jvp(
        model.profiled_residual, (pars,), (direction,)
    )
    profile_difference = (
        model.profiled_residual(pars + eps * direction)
        - model.profiled_residual(pars - eps * direction)
    ) / (2 * eps)
    torch.testing.assert_close(
        profile_derivative, profile_difference, atol=2e-7, rtol=1e-7
    )
    linear = joint_jacobian[:, : len(TRUE_FLUX) + 2]
    torch.testing.assert_close(
        linear.mT @ residual, residual.new_zeros(linear.shape[1]), atol=2e-9, rtol=0
    )

    trial = pars.detach().requires_grad_()
    (gradient,) = torch.autograd.grad(model._objective(trial), trial)
    objective_difference = (
        model._objective(pars + eps * direction)
        - model._objective(pars - eps * direction)
    ) / (2 * eps)
    torch.testing.assert_close(
        gradient @ direction, objective_difference, atol=1e-7, rtol=1e-7
    )

    # Independent quadrature additionally checks affine signs and area for the
    # spatially invariant calibrated response used in the recovery experiment.
    refined_sky = SkyNodes.from_atoms(atoms, epoch_yr=EPOCH, order=17)
    base = _GeometryModel(refined_sky, [visits[0], visit], reference="a", mode="affine")
    keep = visit.exposure.mask
    scene_direction = direction[:16].numpy().reshape(-1, 2)
    affine_direction = direction[-4:].numpy().reshape(2, 2)
    shift_direction = direction[-6:-4].numpy()

    def oracle_step(step):
        scene = _oracle(
            replace(atoms, pos_sky=atoms.pos_sky + step * scene_direction),
            visit,
            1,
            TRUE_FLUX @ visit.spectra[..., 0].numpy(),
            CAMERA_AFFINE + step * affine_direction,
            CAMERA_SHIFT + step * shift_direction,
        )
        return scene[keep] / np.sqrt(visit.exposure.var0[keep])

    truth = (oracle_step(eps) - oracle_step(-eps)) / (2 * eps)
    _, refined_derivative = torch.func.jvp(
        lambda trial: base.weighted_scene(trial, coeff), (pars,), (direction,)
    )
    derivative_error = np.linalg.norm(
        refined_derivative[-len(truth) :].numpy() - truth
    ) / np.linalg.norm(truth)
    print("independent integrated affine derivative relative error", derivative_error)
    assert derivative_error < 2e-6


def test_geometry_uncertainty_on_independent_noise_draws():
    from scipy.stats import chi2

    _, sky, visits, scenes = _fixture()
    whitened_errors, region_distances = [], []
    gauge_truth = np.concatenate([CAMERA_SHIFT, (CAMERA_AFFINE - IDENTITY).ravel()])
    rng = np.random.default_rng(221214)
    for draw_index in range(16):
        training = []
        for visit in _training(visits):
            exp = visit.exposure
            image = exp.y + rng.normal(size=exp.y.shape) * np.sqrt(exp.var0)
            training.append(replace(visit, exposure=replace(exp, y=image)))

        fit = fit_geometry(sky, training, reference="a", mode="affine")
        if draw_index == 0:
            fixed = fit_geometry(sky, training, reference="a", mode="fixed")
            fixed_error = _heldout_errors(fixed, visits, scenes)
            fitted_error = _heldout_errors(fit, visits, scenes)
            print(
                "first noisy draw held-out relative L2 (fixed/affine)",
                fixed_error.tolist(),
                fitted_error.tolist(),
            )
            assert np.all(fitted_error < fixed_error)
        assert fit.joint_covariance is not None
        covariance = fit.joint_covariance.numpy()
        marginal_flux = covariance[: len(TRUE_FLUX), : len(TRUE_FLUX)]
        conditional_flux = fit.photometry.covariance.numpy()
        assert np.linalg.eigvalsh(marginal_flux - conditional_flux).min() > -1e-10
        error = (
            np.concatenate(
                [
                    fit.translations["b"].numpy(),
                    (fit.affine["b"].numpy() - IDENTITY).ravel(),
                ]
            )
            - gauge_truth
        )
        camera_cov = covariance[-6:, -6:]
        flux_error = fit.photometry.coefficients.numpy()[5:8] - TRUE_FLUX[5:8]
        whitened_errors.append(
            np.concatenate(
                [
                    error / np.sqrt(np.diag(camera_cov)),
                    flux_error / np.sqrt(np.diag(marginal_flux)[5:8]),
                ]
            )
        )
        region_distances.append(error @ np.linalg.solve(camera_cov, error))

    z = np.asarray(whitened_errors)
    in_95_region = np.count_nonzero(
        np.asarray(region_distances) <= chi2.ppf(0.95, df=6)
    )
    marginal_coverage = np.count_nonzero(np.abs(z) <= 1, axis=0)
    print("nominal 95% joint camera coverage (draws)", in_95_region, len(z))
    print(
        "nominal 68% marginal coverage by camera coefficient and selected flux",
        marginal_coverage.tolist(),
    )
    print("marginal standardized RMS", np.sqrt(np.mean(z**2, axis=0)).tolist())
    # A loose check for inconsistency with the known weights on this small,
    # seeded sample. Report raw counts rather than treating them as a precise
    # calibration estimate.
    assert in_95_region >= 12
    assert np.sqrt(np.mean(z**2, axis=0)).max() < 1.8
