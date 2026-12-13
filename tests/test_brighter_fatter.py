"""Analytic convergence and charge invariants for CCD brighter-fatter."""

import math

import pytest
import torch

from torchsky.map.operators.brighter_fatter import (
    BrighterFatterCalibration,
    ccd_brighter_fatter,
)


def test_one_step_from_empty_and_zero_couplings_give_identity() -> None:
    rates = torch.arange(24, dtype=torch.float64).reshape(2, 2, 2, 3)
    initial = rates[0].clone() / 3
    durations = rates.new_tensor([0.1, 0.5])
    zero = ccd_brighter_fatter(
        rates,
        durations,
        BrighterFatterCalibration(0.0, 0.0),
        initial_collected_electrons=initial,
    )
    expected_arrivals = rates[0] * durations[0] + rates[1] * durations[1]
    assert torch.equal(zero.incident_electrons, expected_arrivals)
    assert torch.equal(
        zero.collected_electrons,
        initial + rates[0] * durations[0] + rates[1] * durations[1],
    )
    assert torch.equal(zero.initial_collected_electrons, initial)
    torch.testing.assert_close(zero.charge_balance_electrons, rates.new_zeros(2))

    empty = ccd_brighter_fatter(rates[:1], 0.1, BrighterFatterCalibration(0.01, 0.02))
    assert torch.equal(empty.collected_electrons, 0.1 * rates[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_existing_state_deflects_arrivals_to_physical_neighbors_only(dtype) -> None:
    state = torch.tensor([[4.0, 0.0], [0.0, 0.0]], dtype=dtype)
    rate = torch.tensor([[[10.0, 0.0], [0.0, 0.0]]], dtype=state.dtype)
    result = ccd_brighter_fatter(
        rate,
        1.0,
        BrighterFatterCalibration(0.1, 0.15),
        initial_collected_electrons=state,
    )
    diverted = -10.0 * math.expm1(-1.0)
    expected = state.new_tensor(
        [[4.0 + 10.0 * math.exp(-1.0), 0.6 * diverted], [0.4 * diverted, 0.0]]
    )
    torch.testing.assert_close(result.collected_electrons, expected)
    torch.testing.assert_close(result.charge_balance_electrons, state.new_zeros(()))
    assert (result.collected_electrons >= state).all()

    # A one-pixel detector has no open direction even at very large coupling.
    isolated = ccd_brighter_fatter(
        rate[..., :1, :1],
        1.0,
        BrighterFatterCalibration(10.0, 10.0),
        initial_collected_electrons=state[:1, :1],
    )
    assert isolated.collected_electrons.item() == 14.0


def test_finer_steps_converge_to_two_well_analytic_solution() -> None:
    rate = torch.tensor([[[10.0, 0.0]]], dtype=torch.float64)
    coupling = 0.03
    calibration = BrighterFatterCalibration(0.0, coupling)
    # Let d be the difference between stored wells for constant one-sided
    # illumination. Then d' = R(2 exp(-b*d)-1), so exp(b*d) = 2-exp(-b*R*t).
    difference = math.log(2.0 - math.exp(-coupling * 10.0)) / coupling
    truth = rate.new_tensor([[(10.0 + difference) / 2, (10.0 - difference) / 2]])
    errors = []
    for steps in [8, 32, 128]:
        prediction = ccd_brighter_fatter(
            rate.expand(steps, 1, 2), 1.0 / steps, calibration
        )
        error = (prediction.collected_electrons - truth).abs().max().item()
        errors.append(error)
    assert errors[2] < errors[1] / 3 < errors[0] / 9


def test_low_flux_correction_is_quadratic_and_adjacent_sources_interact() -> None:
    a = torch.tensor([[[20.0, 0.0]]], dtype=torch.float64).expand(4, 1, 2)
    b = torch.tensor([[[0.0, 5.0]]], dtype=a.dtype).expand_as(a)
    calibration = BrighterFatterCalibration(0.0, 0.015)

    def measure(rate):
        return ccd_brighter_fatter(rate, 0.25, calibration).collected_electrons

    first = measure(1e-4 * a)[0, 1]
    second = measure(2e-4 * a)[0, 1]
    assert first.item() > 0
    torch.testing.assert_close(second / first, a.new_tensor(4.0), rtol=1e-4, atol=0)

    cross = measure(a + b) - measure(a) - measure(b)
    assert cross[0, 0].item() > 0
    torch.testing.assert_close(cross.sum(), a.new_zeros(()))


def test_input_gradient_and_calibrated_couplings_match_finite_differences() -> None:
    def variable(value):
        return torch.tensor(value, dtype=torch.float64, requires_grad=True)

    def simulate(rate, duration, initial, row, column):
        return ccd_brighter_fatter(
            rate,
            duration,
            BrighterFatterCalibration(row, column),
            initial_collected_electrons=initial,
        ).collected_electrons

    assert torch.autograd.gradcheck(
        simulate,
        (
            variable([[[1.0, 2.0], [3.0, 4.0]], [[4.0, 3.0], [2.0, 1.0]]]),
            variable([0.1, 0.25]),
            variable([[1.0, 5.0], [6.0, 9.0]]),
            variable(0.04),
            variable(0.02),
        ),
    )


def test_equal_stored_charge_has_the_uniform_illumination_edge_derivative() -> None:
    rate = torch.full((1, 1, 2), 2.0, dtype=torch.float64)
    state = torch.full((1, 2), 4.0, dtype=rate.dtype, requires_grad=True)
    calibration = BrighterFatterCalibration(0.0, 0.15)
    result = ccd_brighter_fatter(
        rate, 1.0, calibration, initial_collected_electrons=state
    )
    (gradient,) = torch.autograd.grad(result.collected_electrons[0, 0], state)
    torch.testing.assert_close(gradient, rate.new_tensor([[0.7, 0.3]]))


def test_invalid_inputs_and_saturation_fail_closed() -> None:
    rate = torch.ones((2, 2, 3))
    calibration = BrighterFatterCalibration(0.005, 0.01, full_well_electrons=2.0)
    with pytest.raises(ValueError, match="above full_well"):
        ccd_brighter_fatter(rate, 1.0, calibration)
    with pytest.raises(ValueError, match="timestep_s must be positive"):
        ccd_brighter_fatter(rate, 0.0, calibration)
    with pytest.raises(ValueError, match="coupling must be non-negative"):
        ccd_brighter_fatter(rate, 0.5, BrighterFatterCalibration(-0.01, 0.0))
    with pytest.raises(ValueError, match="initial_collected_electrons must match"):
        ccd_brighter_fatter(rate, 0.5, calibration, initial_collected_electrons=rate)
    with pytest.raises(ValueError, match="non-negative"):
        ccd_brighter_fatter(-rate, 0.5, calibration)
