"""Analytic, conservation, and gradient checks for clocked CCD charge transfer."""

import math
from dataclasses import replace

import pytest
import torch

from torchsky.map.operators.charge_transfer import (
    ChargeTrapCalibration,
    ccd_charge_transfer,
)


@pytest.mark.parametrize("axis,readout_edge", [(0, "low"), (-2, "high"), (-1, "low")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_capacity_is_exact_identity(axis, readout_edge, dtype) -> None:
    charge = torch.arange(12, dtype=dtype).reshape(3, 4).requires_grad_()
    zero_species = charge.new_zeros(2)
    calibration = ChargeTrapCalibration(
        zero_species, charge.new_ones(2), charge.new_tensor([0.2, 0.4]), 0.1
    )
    result = ccd_charge_transfer(
        charge, calibration, axis=axis, readout_edge=readout_edge, overscan_pixels=2
    )
    assert torch.equal(result.image_electrons, charge)
    assert result.overscan_electrons.shape[axis] == 2
    assert result.trapped_after_electrons.shape == (3, 4, 2)
    assert result.charge_balance_electrons.ndim == 1
    for zero in (
        result.overscan_electrons,
        result.trapped_before_electrons,
        result.trapped_after_electrons,
        result.remaining_mobile_electrons,
        result.charge_balance_electrons,
    ):
        assert torch.count_nonzero(zero) == 0
    (grad,) = torch.autograd.grad(result.image_electrons.sum(), charge)
    assert torch.equal(grad, torch.ones_like(charge))


def test_single_site_impulse_has_analytic_release_tail() -> None:
    charge = torch.tensor([20.0], dtype=torch.float64)
    capacity = charge.new_tensor([3.0, 1.0])
    scale = charge.new_tensor([10.0, 5.0])
    tau = charge.new_tensor([2.0, 0.5])
    dwell = 0.2
    calibration = ChargeTrapCalibration(capacity, scale, tau, dwell)
    result = ccd_charge_transfer(charge, calibration, overscan_pixels=3)

    # The new charge fills empty traps first and cannot release on that clock.
    caught = [c * (1.0 - math.exp(-20.0 / k)) for c, k in zip([3, 1], [10, 5])]
    survival = [math.exp(-dwell / t) for t in [2, 0.5]]
    expected_tail = [
        sum(c * (1.0 - s) * s**j for c, s in zip(caught, survival)) for j in range(3)
    ]
    expected_trapped = [[c * s**3 for c, s in zip(caught, survival)]]
    torch.testing.assert_close(
        result.image_electrons, charge.new_tensor([20.0 - sum(caught)])
    )
    torch.testing.assert_close(
        result.overscan_electrons, charge.new_tensor(expected_tail)
    )
    torch.testing.assert_close(
        result.trapped_after_electrons, charge.new_tensor(expected_trapped)
    )
    torch.testing.assert_close(result.charge_balance_electrons, charge.new_zeros(()))


@pytest.mark.parametrize("readout_edge", ["low", "high"])
def test_release_at_far_site_travels_and_accounts_for_mobile_tail(readout_edge) -> None:
    charge = torch.zeros((2, 2), dtype=torch.float64)
    initial = charge.new_tensor([[[0.0], [0.0]], [[4.0], [2.0]]])
    if readout_edge == "high":
        initial = initial.flip(0)
    calibration = ChargeTrapCalibration(
        initial, charge.new_ones(1), charge.new_ones(1), math.log(2)
    )
    short = ccd_charge_transfer(
        charge,
        calibration,
        axis=0,
        readout_edge=readout_edge,
        initial_trapped_electrons=initial,
    )
    long = ccd_charge_transfer(
        charge,
        calibration,
        axis=0,
        readout_edge=readout_edge,
        overscan_pixels=2,
        initial_trapped_electrons=initial,
    )
    expected_image = charge.new_tensor([[0.0, 0.0], [2.0, 1.0]])
    expected_mobile = charge.new_tensor([[1.0, 0.5], [0.0, 0.0]])
    if readout_edge == "high":
        expected_image = expected_image.flip(0)
        expected_mobile = expected_mobile.flip(0)
    torch.testing.assert_close(short.image_electrons, expected_image)
    torch.testing.assert_close(short.remaining_mobile_electrons, expected_mobile)
    torch.testing.assert_close(short.trapped_after_electrons, initial / 4)
    torch.testing.assert_close(short.trapped_before_electrons, initial)
    assert short.overscan_electrons.shape == (0, 2)

    torch.testing.assert_close(long.image_electrons, expected_image)
    torch.testing.assert_close(
        long.overscan_electrons, charge.new_tensor([[1.0, 0.5], [0.5, 0.25]])
    )
    torch.testing.assert_close(long.remaining_mobile_electrons, expected_mobile / 4)
    torch.testing.assert_close(long.trapped_after_electrons, initial / 16)
    torch.testing.assert_close(short.charge_balance_electrons, charge.new_zeros(2))
    torch.testing.assert_close(long.charge_balance_electrons, charge.new_zeros(2))


def test_charge_limited_species_share_packet_and_scene_response_is_nonlinear() -> None:
    charge = torch.tensor([0.5], dtype=torch.float64)
    calibration = ChargeTrapCalibration(
        charge.new_tensor([2.0, 6.0]), charge.new_ones(2), charge.new_ones(2), 0.1
    )
    limited = ccd_charge_transfer(charge, calibration)
    torch.testing.assert_close(limited.image_electrons, charge.new_zeros(1))
    torch.testing.assert_close(
        limited.trapped_after_electrons, charge.new_tensor([[0.125, 0.375]])
    )
    torch.testing.assert_close(limited.charge_balance_electrons, charge.new_zeros(()))

    background = 20 * charge
    source_in_background = (
        ccd_charge_transfer(background + charge, calibration).image_electrons
        - ccd_charge_transfer(background, calibration).image_electrons
    )
    assert 0 < source_in_background.item() < charge.item()


def test_trap_state_and_calibrated_rates_are_differentiable() -> None:
    def variable(values):
        return torch.tensor(values, dtype=torch.float64, requires_grad=True)

    def simulate(charge, capacity, scale, tau, dwell, initial):
        result = ccd_charge_transfer(
            charge,
            ChargeTrapCalibration(capacity, scale, tau, dwell),
            overscan_pixels=2,
            initial_trapped_electrons=initial,
        )
        return (
            result.image_electrons,
            result.overscan_electrons,
            result.trapped_after_electrons,
            result.remaining_mobile_electrons,
        )

    assert torch.autograd.gradcheck(
        simulate,
        (
            variable([3.5, 7.0]),
            variable([0.4, 0.7]),
            variable([1.5, 2.0]),
            variable([0.3, 0.7]),
            variable(0.1),
            variable([[0.2, 0.3], [0.1, 0.4]]),
        ),
    )


@pytest.mark.parametrize("device_type", ["cuda", "mps"])
def test_optional_devices_preserve_outputs_and_gradients(device_type) -> None:
    if not torch.get_device_module(device_type).is_available():
        pytest.skip(f"{device_type} is unavailable")

    def simulate(device):
        charge = torch.tensor([3.0, 10.0, 2.0], device=device, requires_grad=True)
        calibration = ChargeTrapCalibration(
            charge.new_tensor([0.1, 0.2]),
            charge.new_tensor([0.3, 0.5]),
            charge.new_tensor([0.03, 0.13]),
            0.01,
        )
        result = ccd_charge_transfer(
            charge, calibration, readout_edge="high", overscan_pixels=4
        )
        (gradient,) = torch.autograd.grad(
            result.overscan_electrons.square().sum(), charge
        )
        return result.image_electrons, result.overscan_electrons, gradient

    for actual, expected in zip(simulate(device_type), simulate("cpu")):
        assert actual.device.type == device_type
        torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"capacity_electrons": torch.tensor([-1.0])}, "non-negative"),
        ({"capacity_electrons": torch.ones(3, 1)}, "shape"),
        (
            {"capacity_electrons": torch.ones(1, dtype=torch.float64)},
            "dtype and device",
        ),
        ({"capture_scale_electrons": torch.zeros(1)}, "positive"),
        ({"release_time_s": torch.ones(2)}, "species count"),
        ({"dwell_time_s": 0.0}, "positive"),
        ({"dwell_time_s": math.inf}, "finite"),
    ],
)
def test_invalid_calibration_fails_closed(changes, error) -> None:
    charge = torch.ones(2)
    calibration = ChargeTrapCalibration(
        torch.ones(1), torch.ones(1), torch.ones(1), 0.1
    )
    with pytest.raises(ValueError, match=error):
        ccd_charge_transfer(charge, replace(calibration, **changes))


def test_invalid_charge_saturation_and_trap_state_fail_closed() -> None:
    charge = torch.tensor([0.6], dtype=torch.float64)
    capacity = charge.new_tensor([0.8])
    calibration = ChargeTrapCalibration(
        capacity,
        charge.new_ones(1),
        charge.new_ones(1),
        math.log(2),
        full_well_electrons=1.0,
    )
    with pytest.raises(ValueError, match="full_well_electrons"):
        ccd_charge_transfer(charge.new_tensor([1.0]), calibration)
    with pytest.raises(ValueError, match="produced a packet"):
        ccd_charge_transfer(
            charge + 0.1, calibration, initial_trapped_electrons=capacity.reshape(1, 1)
        )
    with pytest.raises(ValueError, match="cannot exceed capacity"):
        ccd_charge_transfer(
            charge, calibration, initial_trapped_electrons=charge.new_ones(1, 1)
        )
    with pytest.raises(ValueError, match="non-negative"):
        ccd_charge_transfer(-charge, calibration)
