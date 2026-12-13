"""Scalar free-space field, phase, evanescent and gradient contracts."""

import math

import pytest
import torch

from torchsky.map.operators.waveoptics import propagate_angular_spectrum


def test_two_oblique_modes_follow_exact_longitudinal_wavevectors():
    y, x = torch.meshgrid(
        torch.arange(9, dtype=torch.float64),
        torch.arange(16, dtype=torch.float64),
        indexing="ij",
    )
    wave = x.new_tensor(0.95e-6)
    pitch = 1.1e-6
    z = x.new_tensor(37.0e-6)
    modes = ((6, -2), (-4, 3))
    fields = []
    for nx, ny in modes:
        fields.append(torch.exp(2j * math.pi * (nx * x / 16 + ny * y / 9)))
    entrance = fields[0] + (0.23 + 0.41j) * fields[1]
    phase = []
    for nx, ny in modes:
        k = 2 * math.pi / wave.item()
        kx = 2 * math.pi * nx / (16 * pitch)
        ky = 2 * math.pi * ny / (9 * pitch)
        phase.append((math.sqrt(k * k - kx * kx - ky * ky) - k) * z)
    expected = fields[0] * torch.exp(1j * phase[0]) + (0.23 + 0.41j) * fields[
        1
    ] * torch.exp(1j * phase[1])
    torch.testing.assert_close(
        propagate_angular_spectrum(entrance, wave, z, pixel_pitch_m=pitch),
        expected,
        atol=4e-13,
        rtol=3e-13,
    )


def test_evanescent_mode_decays_and_zero_distance_preserves_all_modes():
    x = torch.arange(20, dtype=torch.float64)
    plane = torch.exp(2j * math.pi * 7 * x / len(x)).expand(10, -1)
    wave = x.new_tensor(1e-6)
    pitch = 0.28e-6
    z = 0.27 * wave
    rho = wave.item() * 7 / (len(x) * pitch)
    attenuation = math.exp(-2 * math.pi * (z / wave).item() * math.sqrt(rho**2 - 1))
    expected = plane * (attenuation * torch.exp(-2j * math.pi * z / wave))
    torch.testing.assert_close(
        propagate_angular_spectrum(plane, wave, z, pixel_pitch_m=pitch),
        expected,
        atol=4e-14,
        rtol=3e-13,
    )
    torch.testing.assert_close(
        propagate_angular_spectrum(plane, wave, z * 0, pixel_pitch_m=pitch), plane
    )


def test_single_precision_retains_small_angle_phase_over_long_path():
    x = torch.arange(64, dtype=torch.float32)
    plane = torch.exp(2j * math.pi * x / 64).expand(8, -1)
    wave = x.new_tensor(1e-6)
    z = x.new_tensor(700)
    pitch = 1e-3
    q2 = (wave.item() / (64 * pitch)) ** 2
    phase = (math.sqrt(1 - q2) - 1) * (2 * math.pi * z.item() / wave.item())
    assert abs(phase) > 0.5
    expected = plane * complex(math.cos(phase), math.sin(phase))
    torch.testing.assert_close(
        propagate_angular_spectrum(plane, wave, z, pixel_pitch_m=pitch),
        expected,
        atol=2e-6,
        rtol=2e-6,
    )


def test_gradient_through_field_distance_and_wavelength():
    g = torch.Generator().manual_seed(3)
    field = torch.randn((2, 3, 4), generator=g, dtype=torch.complex128).requires_grad_()
    wave = torch.tensor(0.91, dtype=torch.float64, requires_grad=True)
    distance = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)

    def run(values, wavelength, length):
        return propagate_angular_spectrum(
            values, wavelength, length, pixel_pitch_m=0.35
        )

    assert torch.autograd.gradcheck(run, (field, wave, distance))
    with pytest.raises(ValueError, match="distance nonnegative"):
        run(field, wave, -distance)
    with pytest.raises(ValueError, match="finite real scalar"):
        run(field, wave.float(), distance)
