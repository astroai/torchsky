"""Independent optics, sampling, propagation and gradient contracts."""

import numpy as np
import pytest
import torch
from scipy.special import j1

from torchsky.map.operators.waveoptics import fraunhofer_image


def test_circular_pupil_airy_profile_and_wavelength_scaling():
    n = 384
    axis = torch.arange(n, dtype=torch.float64) - n // 2
    pupil = ((axis.square()[:, None] + axis.square()[None]) <= 40**2).to(axis.dtype)
    pitch = 0.05
    wavelength = pupil.new_tensor(1.6e-6)
    blue = fraunhofer_image(
        pupil, torch.zeros_like(pupil), wavelength, pupil_pitch_m=pitch
    )
    red = fraunhofer_image(
        pupil, torch.zeros_like(pupil), wavelength * 2, pupil_pitch_m=pitch
    )
    torch.testing.assert_close(blue.intensity.sum(), pupil.square().sum())
    torch.testing.assert_close(blue.intensity, red.intensity)
    torch.testing.assert_close(blue.direction_x * 2, red.direction_x)
    profile = blue.intensity[n // 2, n // 2 + 1 : n // 2 + 17]
    theta = blue.direction_x[n // 2 + 1 : n // 2 + 17].numpy()
    z = np.pi * (80 * pitch) * theta / wavelength.item()
    expected = (2 * j1(z) / z) ** 2
    torch.testing.assert_close(
        profile / blue.intensity[n // 2, n // 2],
        pupil.new_tensor(expected),
        atol=0.002,
        rtol=0.01,
    )


def test_coherent_stop_rejection_orientation_and_off_axis_throughput():
    pupil = torch.ones((8, 11), dtype=torch.float64)
    wavelength = pupil.new_tensor(7e-7)
    pitch = 0.02
    mask = torch.ones_like(pupil)
    mask[4, 5] = 0
    stop = (0.6 + 0.4 * pupil).to(torch.complex128) * 0.7j

    def propagate(direction):
        return fraunhofer_image(
            pupil,
            torch.zeros_like(pupil),
            wavelength,
            pupil_pitch_m=pitch,
            source_direction_xy=direction,
            focal_plane_mask=mask,
            lyot_stop=stop,
        )

    assert propagate(pupil.new_zeros(2)).intensity.sum() < 1e-27
    companion = propagate(
        wavelength * pupil.new_tensor([2 / (11 * pitch), -1 / (8 * pitch)])
    )
    assert companion.intensity.argmax() == 3 * 11 + 7
    torch.testing.assert_close(companion.intensity.sum(), 0.7**2 * pupil.sum())


def test_batched_phase_and_gradient_through_coherent_mask():
    amplitude = torch.tensor([[0.4, 1, 0], [0.5, 0.8, 0.5]], dtype=torch.float64)
    opd = amplitude.repeat(2, 1, 1) * 1e-7
    opd.requires_grad_()
    wave = amplitude.new_tensor(1.2e-6).requires_grad_()
    mask = amplitude.to(torch.complex128) * (1 + 0.2j)

    def measure(paths, wavelength):
        return fraunhofer_image(
            amplitude,
            paths,
            wavelength,
            pupil_pitch_m=0.2,
            focal_plane_mask=mask,
            lyot_stop=amplitude,
        ).intensity

    assert measure(opd, wave).shape == opd.shape
    assert torch.autograd.gradcheck(
        measure, (opd, wave), eps=1e-12, rtol=1e-5, atol=1e-4
    )
    with pytest.raises(ValueError, match="positive scalar"):
        measure(opd, -wave)
