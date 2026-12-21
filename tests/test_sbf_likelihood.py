"""Independent contrast-space checks of the native SBF likelihood."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import block_diag, helmert
from scipy.special import ndtr
import torch

from torchsky.catalogs import (
    CrowdedFieldExposure,
    fit_crowded_field,
    profile_crowded_field,
    surface_brightness_fluctuation_nll,
)
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp


def _exposures(width):
    xy = torch.cartesian_prod(width.new_tensor([0, 1, 2]), width.new_tensor([0, 1]))
    xy = xy.reshape(3, 2, 2)
    data = width.new_tensor([[0, 1], [-2, 2], [3, -1]])
    variance = width.new_tensor([[2, 1], [0.5, 4], [0.8, 1.5]])
    observations = []
    for index in range(2):
        mask = torch.ones_like(data, dtype=torch.bool)
        mask[1, index] = False
        stamp = NativePixelStamp(
            (data.roll(index, 0) + 10 * index).masked_fill(~mask, torch.nan),
            (variance + index).masked_fill(~mask, torch.nan),
            xy,
            mask,
        )
        offset = width.new_tensor([0.4, -0.3]) * index
        observations.append(
            CrowdedFieldExposure(
                stamp,
                GaussianPixelResponse(width + 0.2 * index),
                lambda positions, shift=offset: positions + shift,
            )
        )
    return observations


def test_joint_sbf_density_matches_unwhitened_native_contrasts():
    width = torch.tensor(0.63, dtype=torch.float64)
    positions = width.new_tensor([[-1.2, 0.2], [0.7, 0.8], [1.5, 0.4]])
    flux = width.new_tensor([25.0, 9.0, 14.0])
    trials = width.new_tensor([0, 0.3, 1.7])
    observations = _exposures(width)
    data, noise, response, projections = [], [], [], []
    for index, exposure in enumerate(observations):
        stamp = exposure.stamp
        keep = stamp.valid_mask
        data.append(stamp.data[keep].numpy())
        noise.append(stamp.variance[keep].numpy())
        delta = stamp.pixel_xy[keep].numpy()[:, None] - positions.numpy()
        delta -= index * np.array([0.4, -0.3])
        sigma = 0.63 + 0.2 * index
        response.append(
            (ndtr((delta + 0.5) / sigma) - ndtr((delta - 0.5) / sigma)).prod(-1)
        )
        projections.append(helmert(len(data[-1])))
    basis = block_diag(*projections)
    y = basis @ np.concatenate(data)
    h = np.vstack(response)
    expected = []
    for trial in trials.numpy():
        covariance = np.diag(np.concatenate(noise)) + trial * (h * flux.numpy()) @ h.T
        contrast = basis @ covariance @ basis.T
        expected.append(
            0.5
            * (
                np.linalg.slogdet(contrast)[1]
                + y @ np.linalg.solve(contrast, y)
                + len(y) * np.log(2 * np.pi)
            )
        )
    result = surface_brightness_fluctuation_nll(
        observations, positions, flux, trials, source_chunk_size=2
    )
    np.testing.assert_allclose(result.numpy(), expected, rtol=1e-12)
    for observation in observations:
        observation.stamp.data.add_(1000)
    torch.testing.assert_close(
        result[1],
        surface_brightness_fluctuation_nll(observations, positions, flux, trials[1]),
    )


def test_sbf_joint_psf_and_amplitude_gradients():
    def likelihood(width, amplitude, position, flux):
        return surface_brightness_fluctuation_nll(
            _exposures(width), position, flux, amplitude, source_chunk_size=1
        )

    inputs = [
        torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for value in (0.75, 1.2, [[0.5, 0.1], [1.9, 0.6]], [5.0, 12.0])
    ]
    assert torch.autograd.gradcheck(likelihood, tuple(inputs))


def test_sbf_rejects_invalid_flux_and_ambiguous_psf():
    amplitude = torch.tensor(0.8)
    observations = _exposures(amplitude)
    xy = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="mean_flux"):
        surface_brightness_fluctuation_nll(
            observations, xy, torch.tensor([-1.0]), amplitude
        )
    with pytest.raises(ValueError, match="fluctuation_flux"):
        surface_brightness_fluctuation_nll(
            observations, xy, torch.ones(1), amplitude * torch.nan
        )
    ensemble = replace(
        observations[0], response_alternatives=(observations[1].response,)
    )
    with pytest.raises(ValueError, match="one response"):
        surface_brightness_fluctuation_nll([ensemble], xy, torch.ones(1), amplitude)


def _reference_scene(observations, positions, cells, variance, sigma, factors=None):
    """Solve the entire unprojected GLS system in native units."""
    source, nuisance, population, pixels, noise = [], [], [], [], []
    for i, e in enumerate(observations):
        keep = e.stamp.valid_mask
        xy = e.stamp.pixel_xy[keep].numpy()
        pixels.extend(e.stamp.data[keep].tolist())
        noise.extend(e.stamp.variance[keep].tolist())

        def response(points):
            delta = xy[:, None] - points.numpy()[None] - np.array([0.4, -0.3]) * i
            s = sigma + 0.2 * i
            return (ndtr((delta + 0.5) / s) - ndtr((delta - 0.5) / s)).prod(-1)

        source.append(response(positions))
        population.append(response(cells))
        block = np.tile(np.eye(len(observations))[i], (len(xy), 1))
        if e.background_templates is not None:
            block = np.column_stack((block, e.background_templates[keep].numpy()))
        nuisance.append(block)
    h = np.vstack(population)
    cov = np.diag(noise) + (h * variance.numpy()) @ h.T
    if factors is not None:
        f = np.vstack(
            [
                m[e.stamp.valid_mask].numpy()
                for m, e in zip(factors, observations, strict=True)
            ]
        )
        cov += f @ f.T
    a = np.column_stack((np.vstack(source), np.vstack(nuisance)))
    precision_design = np.linalg.solve(cov, a)
    inv = np.linalg.inv(a.T @ precision_design)
    beta = inv @ precision_design.T @ pixels
    res = pixels - a @ beta
    return (
        beta,
        inv[: len(positions), : len(positions)],
        res @ np.linalg.solve(cov, res),
    )


@pytest.mark.parametrize("modes", [False, True])
def test_unresolved_profile_matches_native_gls_including_sky(modes):
    s = torch.tensor(0.63, dtype=torch.float64)
    observations = _exposures(s)
    if modes:
        observations = [
            replace(
                e,
                background_templates=(
                    e.stamp.pixel_xy[..., :1] + 0.3 * i * e.stamp.pixel_xy[..., 1:]
                ),
            )
            for i, e in enumerate(observations)
        ]
    cells = s.new_tensor([[-0.7, 0.8], [0.3, 0.2], [1.5, 0.9], [2.1, 0.45]])
    v = s.new_tensor([1.0, 120.0, 0.0, 40.0])
    positions = s.new_tensor([[0.1, 0.1], [1.7, 0.8]])
    expected, covariance, chi2 = _reference_scene(
        observations, positions, cells, v, float(s)
    )
    for chunk in (1, 3, 100):
        fit = profile_crowded_field(
            observations,
            positions,
            unresolved_xy=cells,
            unresolved_variance=v,
            source_chunk_size=chunk,
            return_flux_covariance=True,
        )
        parts = [fit.flux, fit.background]
        if modes:
            parts.append(fit.background_coefficients)
        np.testing.assert_allclose(
            torch.cat(parts).numpy(), expected, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(fit.flux_covariance.numpy(), covariance, rtol=1e-10)
        assert float(fit.chi2) == pytest.approx(chi2, rel=1e-11)
    old = profile_crowded_field(observations, positions)
    zero = profile_crowded_field(
        observations, positions, unresolved_xy=cells, unresolved_variance=v * 0
    )
    torch.testing.assert_close(zero.flux, old.flux)
    torch.testing.assert_close(zero.background, old.background)
    torch.testing.assert_close(zero.chi2, old.chi2)


def test_reobserving_an_unresolved_coincident_cell_does_not_average_it_away():
    s = torch.tensor(0.75, dtype=torch.float64)
    exposure = _exposures(s)[0]
    xy = s.new_tensor([[0.4, 0.2]])
    single = profile_crowded_field([exposure], xy, return_flux_covariance=True)
    for n in (1, 2, 5):
        fit = profile_crowded_field(
            [exposure] * n,
            xy,
            unresolved_xy=xy,
            unresolved_variance=s.new_tensor([58.0]),
            return_flux_covariance=True,
        )
        torch.testing.assert_close(fit.flux_covariance, single.flux_covariance / n + 58)
        torch.testing.assert_close(fit.flux, single.flux)


def test_discovery_uses_same_population_covariance_as_joint_profile():
    width = torch.tensor(0.72, dtype=torch.float64)
    obs = _exposures(width)
    cells = width.new_tensor([[0.0, 0.0], [1.2, 0.3], [2.0, 0.5]])
    v = width.new_tensor([120.0, 300.0, 10.0])
    grid = width.new_tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [2.0, 0.0]]
    )
    _, _, empty = _reference_scene(obs, grid[:0], cells, v, float(width))
    trials = [_reference_scene(obs, row[None], cells, v, float(width)) for row in grid]
    gains = [empty - c if beta[0] > 0 else 0 for beta, _, c in trials]
    best = int(np.argmax(gains))
    result = fit_crowded_field(
        obs,
        grid,
        max_sources=1,
        min_delta_chi2=1e-8,
        max_refinement_steps=0,
        candidate_batch_size=2,
        max_trial_seeds=1,
        unresolved_xy=cells,
        unresolved_variance=v,
    )
    torch.testing.assert_close(result.positions_xy, grid[[best]])
    assert result.accepted_delta_chi2.item() == pytest.approx(gains[best])
    assert result.chi2.item() == pytest.approx(trials[best][2])


def test_gradients_and_invalid_unresolved_inputs():
    s = torch.tensor(0.67, dtype=torch.float64)
    cells = s.new_tensor([[-0.5, 0.3], [1.2, 0.1]])
    v = s.new_tensor([60.0, 43.0])
    p = s.new_tensor([[1.5, 0.7]])

    def objective(s, cells, v, p):
        f = profile_crowded_field(
            _exposures(s),
            p,
            unresolved_xy=cells,
            unresolved_variance=v,
            return_flux_covariance=True,
        )
        return f.chi2, f.background, f.flux, f.flux_covariance

    assert torch.autograd.gradcheck(
        objective, tuple(x.clone().requires_grad_() for x in (s, cells, v, p))
    )
    obs = _exposures(s)
    for xy, val in (
        (None, v),
        (cells, None),
        (cells, v[:1]),
        (cells, -v),
        (cells, v.float()),
        (cells * torch.nan, v),
        (cells[:0], v[:0]),
    ):
        with pytest.raises(ValueError, match="unresolved"):
            profile_crowded_field(obs, p, unresolved_xy=xy, unresolved_variance=val)
    with pytest.raises(ValueError, match="one response"):
        profile_crowded_field(
            [replace(obs[0], response_alternatives=(obs[0].response,))],
            p,
            unresolved_xy=cells,
            unresolved_variance=v,
        )


def test_native_correlations_match_gls_with_profiles_modes_and_sky():
    s = torch.tensor(0.68, dtype=torch.float64)
    fields = _exposures(s)
    obs = [replace(e, background_templates=e.stamp.pixel_xy[..., 1:]) for e in fields]
    factors = []
    for i, e in enumerate(obs):
        x, y = e.stamp.pixel_xy.unbind(-1)
        first = (x - 1) ** 2 + 2 * i * y
        # The last two columns are linearly dependent. These are calibrated
        # covariance factors, so this is a valid model even after projection.
        f = torch.stack([first, first * 0.2, x - y + i, 2 * (x - y + i)], -1)
        factors.append(f.masked_fill(~e.stamp.valid_mask[..., None], torch.nan))
    cells = s.new_tensor([[0.2, 0.1], [1.7, 1.3]])
    variance = s.new_tensor([32.0, 12.0])
    p = s.new_tensor([[0.2, 0.8]])
    expected, cov, chi2 = _reference_scene(obs, p, cells, variance, float(s), factors)
    result = profile_crowded_field(
        obs,
        p,
        unresolved_xy=cells,
        unresolved_variance=variance,
        covariance_factors=factors,
        return_flux_covariance=True,
    )
    np.testing.assert_allclose(
        torch.cat(
            [result.flux, result.background, result.background_coefficients]
        ).numpy(),
        expected,
        atol=1e-10,
    )
    np.testing.assert_allclose(result.flux_covariance.numpy(), cov, rtol=1e-10)
    assert float(result.chi2) == pytest.approx(chi2, rel=1e-11)
    with pytest.raises(ValueError, match="one covariance factor"):
        profile_crowded_field(obs, p, covariance_factors=factors[:1])
    with pytest.raises(ValueError, match="covariance factors"):
        profile_crowded_field(
            obs, p, covariance_factors=[factors[0], factors[1][..., :1]]
        )
    with pytest.raises(ValueError, match="nonfinite"):
        profile_crowded_field(
            obs, p, covariance_factors=[factors[0] * torch.nan, factors[1]]
        )


def test_physical_and_native_population_representations_agree_in_search():
    s = torch.tensor(0.6, dtype=torch.float64)
    obs = _exposures(s)
    cells = s.new_tensor([[0.0, 0.0], [1.0, 0.7], [1.8, 0.3]])
    variance = s.new_tensor([15.0, 30.0, 60.0])
    grid = s.new_tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [2.0, 1.0]])
    factors = [
        e.response(e.stamp.pixel_xy[..., None, :] - e.reference_to_detector(cells))
        * variance.sqrt()
        for e in obs
    ]
    options = dict(min_delta_chi2=1e-8, max_sources=1, max_refinement_steps=4)
    a = fit_crowded_field(
        obs, grid, unresolved_xy=cells, unresolved_variance=variance, **options
    )
    b = fit_crowded_field(obs, grid, covariance_factors=factors, **options)
    assert len(a.flux) == 1
    for name in ("flux", "positions_xy", "chi2", "background", "accepted_delta_chi2"):
        torch.testing.assert_close(getattr(a, name), getattr(b, name))

    def scalar(scale):
        return profile_crowded_field(
            obs, grid[:1], covariance_factors=[scale * f for f in factors]
        ).chi2

    assert torch.autograd.gradcheck(scalar, (s.clone().requires_grad_(),))
