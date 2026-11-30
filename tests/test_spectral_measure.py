"""Analytic optical windows and radio brightness contracts."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.spectral_measure import (
    GaussianBeam,
    equivalent_width,
    gaussian_beam_solid_angle,
    integrate_spectral,
    jy_per_beam_to_kelvin,
    kelvin_to_jy_per_beam,
    spectral_moments,
)
from torchsky.spectral_response import plan_spectral_rebin


def test_window_with_reversed_irregular_edges_and_absent_sample():
    edges = torch.tensor([12.0, 10.0, 7.0, 4.0], dtype=torch.float64)
    data = torch.tensor([[8.0, 3.0, 5.0], [9.0, torch.nan, 8.0]], dtype=edges.dtype)
    ivar = torch.full_like(data, 0.25)
    result = integrate_spectral(data, edges, lower=5.0, upper=11.0, ivar=ivar)
    torch.testing.assert_close(
        result.value, torch.tensor([27.0, 25.0], dtype=edges.dtype)
    )
    torch.testing.assert_close(
        result.coverage, torch.tensor([1.0, 0.5], dtype=edges.dtype)
    )
    assert result.variance is not None
    torch.testing.assert_close(
        result.variance, torch.tensor([56.0, 20.0], dtype=edges.dtype)
    )
    bin_integrals = data * edges.diff().abs()
    torch.testing.assert_close(
        integrate_spectral(
            bin_integrals, edges, lower=5.0, upper=11.0, kind="integral"
        ).value,
        result.value,
    )


def test_exact_bin_central_moments_and_discrete_channel_modes():
    edges = torch.tensor(
        [1000000001.0, 1000000002.0, 1000000005.0], dtype=torch.float64
    )
    values = torch.ones(2, dtype=edges.dtype)
    moments = spectral_moments(values, edges, lower=1000000001.5, upper=1000000004.5)
    assert moments.integral.value == 3
    assert moments.centroid == 1000000003.0
    torch.testing.assert_close(
        moments.variance, torch.tensor(9.0 / 12, dtype=edges.dtype)
    )
    centers = spectral_moments(values, edges, sampling="center")
    assert centers.centroid == 1000000003.0
    torch.testing.assert_close(centers.variance, torch.tensor(0.75, dtype=edges.dtype))
    signed = spectral_moments(torch.tensor([3.0, -1.0], dtype=edges.dtype), edges)
    assert signed.integral.value == 0 and signed.centroid.isnan()


def test_ew_and_line_integral_use_propagated_covariance():
    src = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    dst = torch.tensor([0.0, 0.5, 1.5, 2.0], dtype=src.dtype)
    plan = plan_spectral_rebin(src, dst)
    projection = plan.project(
        torch.tensor([2.0, 6.0], dtype=src.dtype), ivar=torch.ones(2, dtype=src.dtype)
    )
    integral = integrate_spectral(
        projection.values, dst, covariance=projection.covariance
    )
    assert integral.value == 8 and integral.variance == 2
    equivalent = equivalent_width(
        projection.values,
        torch.tensor(8.0, dtype=src.dtype),
        dst,
        covariance=projection.covariance,
    )
    assert equivalent.value == 1 and equivalent.variance == 2 / 64


@pytest.mark.parametrize("mode", ["rayleigh_jeans", "planck"])
def test_radio_jy_per_beam_temperature_roundtrip(mode):
    temperatures = torch.tensor(
        [0.0, 2.5, 14.0, 250.0], dtype=torch.float64, requires_grad=True
    )
    frequency = torch.tensor([1.4e9, 20.0e9, 95.0e9, 345.0e9], dtype=temperatures.dtype)
    major = torch.tensor([1.0, 0.5, 5.0, 12.0], dtype=temperatures.dtype)
    minor = major / 2
    omega = gaussian_beam_solid_angle(major, minor, unit="arcsec")
    expected = (
        (math.pi / (4 * math.log(2)))
        * torch.deg2rad(major / 3600)
        * torch.deg2rad(minor / 3600)
    )
    torch.testing.assert_close(omega, expected, atol=0, rtol=1e-14)
    flux = kelvin_to_jy_per_beam(temperatures, frequency, omega, convention=mode)
    result = jy_per_beam_to_kelvin(flux, frequency, omega, convention=mode)
    torch.testing.assert_close(result, temperatures, atol=1e-12, rtol=1e-12)
    result[1:].sum().backward()
    assert temperatures.grad is not None
    torch.testing.assert_close(temperatures.grad[1:], torch.ones_like(temperatures[1:]))


def test_brightness_against_astropy_and_signed_radio_values():
    u = pytest.importorskip("astropy.units")
    flux = torch.tensor([-1.0, 2.0], dtype=torch.float64)
    area = gaussian_beam_solid_angle(
        torch.tensor(10.0, dtype=flux.dtype),
        torch.tensor(7.0, dtype=flux.dtype),
        unit="arcsec",
    )
    frequency = 100e9
    result = jy_per_beam_to_kelvin(flux, frequency, area)
    expect = (flux.numpy() * u.Jy / u.beam).to_value(
        u.K,
        equivalencies=u.brightness_temperature(
            frequency * u.Hz, beam_area=area.item() * u.sr
        ),
    )
    torch.testing.assert_close(result, torch.from_numpy(expect))
    assert jy_per_beam_to_kelvin(flux, frequency, area, convention="planck")[0].isnan()


def test_elliptical_radio_beam_matching_has_expected_covariance():
    f64 = {"dtype": torch.float64}
    beam = GaussianBeam(
        torch.tensor(4.0, **f64), torch.tensor(2.0, **f64), torch.tensor(0.0, **f64)
    )
    target = GaussianBeam(
        torch.tensor([6.0, 4.0], **f64),
        torch.tensor([4.0, 2.0], **f64),
        torch.tensor(0.0, **f64),
    )
    jacobian = torch.diag(torch.tensor([-0.2, 0.25], **f64))
    kernel = beam.matching_kernel(target, jacobian, radius=65)
    torch.testing.assert_close(kernel.sum((-1, -2)), torch.ones(2, **f64))
    coord = torch.arange(-65, 66, **f64)
    expect_x = (4**2 - 2**2) / (8 * math.log(2) * 0.2**2)
    expect_y = (6**2 - 4**2) / (8 * math.log(2) * 0.25**2)
    torch.testing.assert_close(
        (kernel[0] * coord[None, :].square()).sum(), torch.tensor(expect_x, **f64)
    )
    torch.testing.assert_close(
        (kernel[0] * coord[:, None].square()).sum(), torch.tensor(expect_y, **f64)
    )
    assert kernel[1, 65, 65] == 1 and kernel[1].count_nonzero() == 1
    with pytest.raises(ValueError, match="positive definite"):
        target.matching_kernel(beam, jacobian, radius=2)
