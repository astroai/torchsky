from __future__ import annotations

import torch
from conftest import assert_close_on_device

from torchsky.map.field import FieldObservation, render_field_observation
from torchsky.map.operators.background import (
    BackgroundOp,
    SpatialSkyBackgroundOp,
    apply_background_components,
    constant_background,
    fit_background_plane,
    fit_local_background_planes,
    observation_background_components,
    polynomial_background,
)
from torchsky.map.sky import MeshSkyEstimator


class _ZeroField(torch.nn.Module):
    def forward(self, ra, dec, wavelength):
        return torch.zeros_like(ra, dtype=torch.float32)


def _simple_header() -> dict:
    return {
        "NAXIS": 2,
        "NAXIS1": 4,
        "NAXIS2": 4,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": 2.0,
        "CRPIX2": 2.0,
        "CRVAL1": 180.0,
        "CRVAL2": 0.0,
        "CDELT1": -0.01,
        "CDELT2": 0.01,
    }


def test_constant_background_helper_and_combiner() -> None:
    image = torch.ones((3, 3), dtype=torch.float32)
    bg = constant_background((3, 3), value=2.5, device=image.device)
    out = apply_background_components(image, detector=bg)
    assert_close_on_device(out, torch.full((3, 3), 3.5))


def test_polynomial_background_uses_structured_coefficients() -> None:
    bg = polynomial_background(
        (3, 3),
        coeffs=torch.tensor([1.0, 2.0, -3.0], dtype=torch.float32),
        device=torch.device("cpu"),
        normalized_coordinates=False,
    )

    yy, xx = torch.meshgrid(
        torch.arange(3, dtype=torch.float32),
        torch.arange(3, dtype=torch.float32),
        indexing="ij",
    )
    assert_close_on_device(bg, 1.0 + 2.0 * xx - 3.0 * yy)


def test_fit_background_plane_recovers_structured_residual() -> None:
    yy, xx = torch.meshgrid(
        torch.arange(5, dtype=torch.float32),
        torch.arange(6, dtype=torch.float32),
        indexing="ij",
    )
    residual = 0.5 * xx - 0.25 * yy + 1.5
    mask = torch.ones_like(residual, dtype=torch.bool)

    summary = fit_background_plane(residual, mask)

    assert_close_on_device(summary.model, residual, atol=1e-5, rtol=1e-5)
    assert_close_on_device(
        summary.coeffs, torch.tensor([0.5, -0.25, 1.5]), atol=1e-5, rtol=1e-5
    )
    assert summary.detrended_rms < 1e-5
    assert summary.leakage_fraction > 0.99


def test_fit_background_plane_uses_weights_and_rejects_source_outlier() -> None:
    yy, xx = torch.meshgrid(
        torch.arange(9, dtype=torch.float32),
        torch.arange(10, dtype=torch.float32),
        indexing="ij",
    )
    truth = 0.02 * xx - 0.03 * yy + 1.2
    observed = truth.clone()
    observed[4, 5] = 100.0
    weight = torch.ones_like(observed)
    weight[:, :2] = 0.25

    summary = fit_background_plane(
        observed,
        torch.ones_like(observed, dtype=torch.bool),
        weight=weight,
        sigma_clip=4.0,
    )

    assert_close_on_device(summary.model, truth, atol=2e-5, rtol=2e-5)
    assert_close_on_device(
        summary.coeffs,
        torch.tensor([0.02, -0.03, 1.2]),
        atol=2e-5,
        rtol=2e-5,
    )


def test_local_background_planes_match_independent_weighted_fit() -> None:
    y, x = torch.meshgrid(
        torch.arange(8, dtype=torch.float64) - 3.5,
        torch.arange(9, dtype=torch.float64) - 4,
        indexing="ij",
    )
    design = torch.stack((torch.ones_like(x), x, y), dim=-1)
    truth = torch.tensor([[189.0, 0.17, -0.11], [7.1, 0.47, 0.53]], dtype=x.dtype)
    pixels = torch.einsum("hwk,bk->bhw", design, truth) + 0.02 * (x + y).sin()
    sky = torch.stack((x < 2, y > -3))
    sky[:, 2:6, 2:7] = False
    inverse_variance = (1 + 0.2 * x).expand_as(pixels).clone()
    inverse_variance[0, 0, 0] = float("nan")
    pixels[1, 1, 1] = float("inf")

    fit = fit_local_background_planes(
        pixels, sky, inverse_variance=inverse_variance, sigma_clip=None
    )

    assert fit.valid.tolist() == [True, True]
    for index in range(len(pixels)):
        support = (
            sky[index] & pixels[index].isfinite() & inverse_variance[index].isfinite()
        )
        assert int(fit.support_count[index]) == int(support.sum())
        whiten = inverse_variance[index, support].sqrt()
        matrix = design[support] * whiten[:, None]
        rhs = pixels[index, support] * whiten
        expected = torch.linalg.lstsq(matrix, rhs).solution
        covariance = torch.linalg.inv(matrix.T @ matrix)
        torch.testing.assert_close(fit.coeffs[index], expected)
        torch.testing.assert_close(fit.covariance[index], covariance)
        assert fit.covariance[index, 0, 1].abs() > 0


def test_local_background_planes_reject_outer_sources_and_ignore_core() -> None:
    axis = torch.arange(-22, 23, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    truth = torch.tensor([[542.0, 0.2, -0.13], [411.0, -0.3, 0.15]])
    design = torch.stack((torch.ones_like(x), x, y), dim=-1)
    sigma = 1 + 0.02 * y
    generator = torch.Generator().manual_seed(1844)
    pixels = torch.einsum("hwk,bk->bhw", design, truth)
    pixels += torch.randn(pixels.shape, generator=generator) * sigma
    annulus = (x.square() + y.square()).sqrt() > 15
    sky = annulus.expand_as(pixels).clone()
    pixels[:, ~annulus] += 1000
    # Compact uncatalogued neighbors near opposite edges of the two cutouts.
    outer_sources = [
        220 * (-((x - 17).square() + (y - 11).square()) / 6).exp(),
        380 * (-((x + 19).square() + (y - 15).square()) / 9).exp(),
    ]
    pixels += torch.stack(outer_sources)
    # A masked patch on one edge forces a nonzero intercept-slope covariance.
    sky[1, (x > 16) & (y < 5)] = False
    inverse_variance = sigma.square().reciprocal().expand_as(pixels)

    fit = fit_local_background_planes(pixels, sky, inverse_variance=inverse_variance)
    unclipped = fit_local_background_planes(
        pixels, sky, inverse_variance=inverse_variance, sigma_clip=None
    )

    assert fit.valid.all()
    assert (fit.support_count < unclipped.support_count).all()
    assert (fit.support_count > 1000).all()
    assert ((unclipped.coeffs[:, 0] - truth[:, 0]).abs() > 1).all()
    torch.testing.assert_close(fit.coeffs[:, 0], truth[:, 0], atol=0.10, rtol=0)
    torch.testing.assert_close(fit.coeffs[:, 1:], truth[:, 1:], atol=0.01, rtol=0)


def test_local_background_planes_fail_closed_for_unsupported_cutouts() -> None:
    pixels = torch.ones((4, 9, 9))
    sky = torch.zeros_like(pixels, dtype=torch.bool)
    sky[0] = True
    sky[1].diagonal().fill_(True)
    sky[2, 4, :3] = True
    sky[2, 5, :2] = True
    inverse_variance = torch.ones_like(pixels)
    fit = fit_local_background_planes(pixels, sky, inverse_variance=inverse_variance)
    assert fit.valid.tolist() == [True, False, False, False]
    assert fit.support_count.tolist() == [81, 9, 5, 0]
    torch.testing.assert_close(fit.coeffs[0], torch.tensor([1.0, 0.0, 0.0]))
    assert fit.coeffs[1:].isnan().all()
    assert fit.covariance[1:].isnan().all()


def test_render_field_observation_applies_background_offset() -> None:
    obs = FieldObservation(
        image=torch.zeros((4, 4), dtype=torch.float32),
        header=_simple_header(),
        wavelength=5000.0,
        background_offset=1.25,
    )
    rendered = render_field_observation(_ZeroField(), obs, num_spectral_samples=1)
    assert_close_on_device(rendered, torch.full((4, 4), 1.25))


def test_observation_background_components_separates_structured_terms() -> None:
    sky = torch.full((4, 4), 0.5)
    instrument = torch.full((4, 4), 1.0)
    detector = torch.full((4, 4), 2.0)
    obs = FieldObservation(
        image=torch.zeros((4, 4), dtype=torch.float32),
        header=_simple_header(),
        wavelength=5000.0,
        sky_background=sky,
        instrument_background=instrument,
        detector_background=detector,
        background_offset=0.25,
    )

    components = observation_background_components(
        obs,
        shape=(4, 4),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert_close_on_device(components["sky"], sky)
    assert_close_on_device(components["instrument"], instrument)
    assert_close_on_device(components["detector"], detector + 0.25)


def test_render_field_observation_applies_structured_background_components() -> None:
    yy, xx = torch.meshgrid(
        torch.arange(4, dtype=torch.float32),
        torch.arange(4, dtype=torch.float32),
        indexing="ij",
    )
    obs = FieldObservation(
        image=torch.zeros((4, 4), dtype=torch.float32),
        header=_simple_header(),
        wavelength=5000.0,
        sky_background=0.1 * xx,
        instrument_background=0.2 * yy,
        detector_background=torch.full((4, 4), 0.3),
        background_offset=0.4,
    )

    rendered = render_field_observation(_ZeroField(), obs, num_spectral_samples=1)

    assert_close_on_device(rendered, 0.1 * xx + 0.2 * yy + 0.7)


def test_field_observation_rejects_mismatched_background_shape() -> None:
    try:
        FieldObservation(
            image=torch.zeros((4, 4), dtype=torch.float32),
            header=_simple_header(),
            wavelength=5000.0,
            sky_background=torch.zeros((3, 4), dtype=torch.float32),
        )
    except ValueError as exc:
        assert "sky_background shape must match image shape" in str(exc)
    else:
        raise AssertionError("expected mismatched background shape to raise")


def test_spatial_sky_background_op_is_background_op() -> None:
    est = MeshSkyEstimator(block_size=16, statistic="median")
    op = SpatialSkyBackgroundOp(est)
    assert isinstance(op, BackgroundOp)
    assert op.name == "spatial_sky_background"
    assert not op.learned
    assert op.enabled
    assert op.background_estimator is est


def test_spatial_sky_background_op_can_estimate_sky() -> None:
    image = torch.ones((32, 32), dtype=torch.float32)
    est = MeshSkyEstimator(block_size=16, statistic="median")
    op = SpatialSkyBackgroundOp(est)
    estimator = op.background_estimator
    assert estimator is not None
    sky = estimator(image, None)
    assert sky.shape == (32, 32)
    assert torch.allclose(sky, torch.ones_like(sky), atol=1e-4)


def test_spatial_sky_background_op_can_be_disabled() -> None:
    est = MeshSkyEstimator(block_size=16, statistic="median")
    op = SpatialSkyBackgroundOp(est, name="test_bg")
    op.enabled = False
    assert not op.enabled


def test_per_exposure_sky_small_images_use_clamped_mesh() -> None:

    from torchsky.map import Observation, SkyConfig
    from torchsky.map.sky_matching import match_sky

    for n in (32, 64, 65):
        data = torch.full((n, n), 5.0)
        _, info = match_sky(
            [Observation(data=data)], config=SkyConfig(mode="per_exposure")
        )
        bg = info["backgrounds"][0]
        assert bg.shape == (n, n)
        assert torch.allclose(bg, data, atol=1e-5)
