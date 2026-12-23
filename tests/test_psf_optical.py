"""Independent energy, geometry and differentiation checks for optical PSFs."""

import pytest
import torch

from torchsky.map.operators.epsf import IntegratedPixelResponse
from torchsky.map.operators.psf_optical import FocalPlanePSF, hybrid_psf_mass
from torchsky.map.operators.waveoptics import fraunhofer_image


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_chromatic_intensity_reaches_common_physical_pixels(dtype):
    # The square of the constant pupil's DC mode is all represented energy.
    # The red DC bin covers four times the area of the blue bin.
    pupil = torch.ones((2, 4), dtype=dtype)
    pitch_m, focal_length_m, wavelength_m = 0.005, 2.0, 600e-9
    footprint = tuple(
        pupil.new_tensor([-0.5, 0.5]) * (wavelength_m * focal_length_m / (pitch_m * n))
        for n in (pupil.shape[-1], pupil.shape[-2])
    )
    for color, expected in ((1, 0.36), (2, 0.09)):
        image = fraunhofer_image(
            pupil,
            torch.zeros_like(pupil),
            pupil.new_tensor(color * wavelength_m),
            pupil_pitch_m=pitch_m,
            focal_plane_mask=0.6 * pupil,
        )
        psf = FocalPlanePSF.from_fraunhofer(
            image, focal_length_m=focal_length_m, reference_energy=pupil.square().sum()
        )
        torch.testing.assert_close(psf.energy_yx.sum(), pupil.new_tensor(0.36))
        torch.testing.assert_close(
            psf.integrate_grid(*footprint), pupil.new_tensor([[expected]])
        )


def test_nonuniform_grid_matches_independent_rectangle_integrals():
    mass = torch.tensor([[1.0, 3, 4], [2, 5, 8]], dtype=torch.float64)
    x_edges = mass.new_tensor([-2, -1, 1, 5])
    y_edges = mass.new_tensor([-3, 0, 2])
    psf = FocalPlanePSF(torch.stack((mass, 2 * mass)), x_edges, y_edges)
    x_detector = mass.new_tensor([-3, -0.5, 1.5, 5])
    y_detector = mass.new_tensor([-4, -2, 1, 2])

    def direct(x_lo, x_hi, y_lo, y_hi):
        result = 0.0
        for iy, (y0, y1) in enumerate(zip(y_edges.tolist(), y_edges[1:].tolist())):
            for ix, (x0, x1) in enumerate(zip(x_edges.tolist(), x_edges[1:].tolist())):
                height = max(0, min(y1, y_hi) - max(y0, y_lo))
                width = max(0, min(x1, x_hi) - max(x0, x_lo))
                result += mass[iy, ix].item() * height * width / ((y1 - y0) * (x1 - x0))
        return result

    grid_expected = mass.new_tensor(
        [
            [
                direct(x0, x1, y0, y1)
                for x0, x1 in zip(x_detector.tolist(), x_detector[1:].tolist())
            ]
            for y0, y1 in zip(y_detector.tolist(), y_detector[1:].tolist())
        ]
    )
    all_pixels = psf.integrate_grid(x_detector, y_detector)
    torch.testing.assert_close(
        all_pixels, torch.stack((grid_expected, 2 * grid_expected))
    )
    torch.testing.assert_close(all_pixels.sum((-2, -1)), psf.energy_yx.sum((-2, -1)))

    centres = mass.new_tensor([[-1, 0], [4, 1], [8, 6]])
    size = mass.new_tensor([2, 1.5])
    expected = mass.new_tensor(
        [direct(x - 1, x + 1, y - 0.75, y + 0.75) for x, y in centres.tolist()]
    )
    torch.testing.assert_close(
        psf.integrate_pixels(centres, size), torch.stack((expected, 2 * expected))
    )
    assert psf.integrate_pixels(centres, size)[:, -1].count_nonzero() == 0


def test_optical_response_can_be_shifted_and_averaged_in_native_epsf():
    mass = torch.tensor([[0.8]], dtype=torch.float64)
    pitch = mass.new_tensor([0.3, 0.5])
    edges = mass.new_tensor([-0.5, 0.5])
    psf = FocalPlanePSF(mass, pitch[0] * edges, pitch[1] * edges)
    response = psf.pixel_response(pitch)
    integrated = IntegratedPixelResponse(
        (response, response),
        mass.new_tensor([[0, 0], [0.2, 0]]),
        mass.new_tensor([0.25, 0.75]),
    )
    torch.testing.assert_close(
        integrated(mass.new_tensor([[0, 0], [1, 0]])),
        mass.new_tensor([0.68, 0.12]),
    )
    torch.testing.assert_close(
        integrated(mass.new_tensor([0, 0])).reshape(()), mass.new_tensor(0.68)
    )


def test_fraunhofer_detector_pipeline_gradients():
    pupil = torch.tensor([[0.4, 1.0, 0.5], [0.7, 0.8, 0.4]], dtype=torch.float64)
    path_scale = pupil.new_tensor([[0.3, 0.2, -0.4], [0.8, -0.2, 0.1]])
    parameters = pupil.new_tensor([1.2, 1.0, 2.5, 0.7, 0.9]).requires_grad_()

    def evaluate(values):
        opd, wavelength, length, position, size = values.unbind()
        image = fraunhofer_image(
            pupil, path_scale * opd * 1e-7, wavelength * 600e-9, pupil_pitch_m=0.006
        )
        psf = FocalPlanePSF.from_fraunhofer(image, focal_length_m=length)
        return psf.integrate_pixels(
            pupil.new_tensor([[0.25, 0.31], [-0.49, 0.67]]) * position * 1e-4,
            pupil.new_tensor([0.7, 1.0]) * size * 1e-4,
        )

    assert torch.autograd.gradcheck(evaluate, (parameters,))
    assert bool(
        (
            torch.autograd.functional.jacobian(evaluate, parameters).abs().sum(0) > 0
        ).all()
    )


def test_hybrid_redistributes_positive_energy_and_is_exact_at_the_baseline():
    baseline = torch.tensor([[0.23, 0.05], [0.0, 0.28]], dtype=torch.float64)
    wing = baseline.new_tensor([[0, 0], [3, 1]])
    counts = torch.stack((baseline, torch.zeros_like(baseline)))
    zero = torch.zeros_like(baseline, requires_grad=True)
    fraction = baseline.new_tensor(0).requires_grad_()
    initial = hybrid_psf_mass(
        counts, log_tilt_yx=zero, wing_yx=wing, wing_fraction=fraction
    )
    assert torch.equal(initial, counts)
    tilt_grad, fraction_grad = torch.autograd.grad(initial[0, 0, 0], (zero, fraction))
    expected_tilt_grad = baseline[0, 0] * (
        baseline.new_tensor([[1, 0], [0, 0]]) - baseline / baseline.sum()
    )
    torch.testing.assert_close(tilt_grad, expected_tilt_grad)
    torch.testing.assert_close(fraction_grad, -baseline[0, 0])

    tilt = baseline.new_tensor([[0.2, -1.3], [1000, 0.5]])
    tilted = baseline * tilt.clamp(max=1).exp()
    tilted = tilted / tilted.sum()
    expected = (0.75 * tilted + 0.25 * wing / wing.sum()) * baseline.sum()
    actual = hybrid_psf_mass(
        counts,
        log_tilt_yx=tilt,
        wing_yx=wing,
        wing_fraction=baseline.new_tensor([0.25, 1.0]),
    )
    torch.testing.assert_close(actual[0], expected)
    torch.testing.assert_close(actual.sum((-2, -1)), counts.sum((-2, -1)))
    assert bool((actual >= 0).all())
    assert actual[0, 1, 0] > 0
    assert actual[1].count_nonzero() == 0

    psf = FocalPlanePSF(
        actual[0], baseline.new_tensor([0, 1, 2]), baseline.new_tensor([0, 1, 2])
    )
    core_only = psf.integrate_grid(
        baseline.new_tensor([0, 2]), baseline.new_tensor([0, 1])
    )
    assert core_only.item() == pytest.approx(expected[0].sum().item())
    assert core_only.item() < baseline.sum().item()


def test_hybrid_can_reweight_bins_across_large_float32_dynamic_range():
    baseline = torch.tensor([[1.0, 1e-38]], dtype=torch.float32)
    tilt = baseline.new_tensor([[0, 105]])
    reference = baseline.double() * tilt.double().exp()
    reference = (reference / reference.sum() * baseline.double().sum()).float()
    actual = hybrid_psf_mass(baseline, log_tilt_yx=tilt)
    assert actual[0, 0] > 0
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=0)


def test_optical_invalid_geometry_and_hybrid_inputs_are_rejected():
    bins = torch.ones((2, 2))
    edges = bins.new_tensor([0, 1, 2])
    with pytest.raises(ValueError, match="strictly increasing"):
        FocalPlanePSF(bins, edges.flip(0), edges)
    with pytest.raises(ValueError, match="edge counts"):
        FocalPlanePSF(bins, edges[:-1], edges)
    psf = FocalPlanePSF(bins, edges, edges)
    with pytest.raises(ValueError, match="positive"):
        psf.integrate_pixels(edges[:2], bins.new_tensor([1, 0]))
    with pytest.raises(ValueError, match="supplied together"):
        hybrid_psf_mass(bins, wing_yx=bins)
    with pytest.raises(ValueError, match="wing_fraction must be in"):
        hybrid_psf_mass(bins, wing_yx=bins, wing_fraction=bins.new_tensor(1.1))
