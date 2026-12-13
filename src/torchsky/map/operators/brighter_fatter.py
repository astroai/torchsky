"""Conservative nearest-neighbor charge redistribution during CCD collection."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import pad

from .detector_response import _matching, _nonnegative, _parameter


@dataclass(frozen=True)
class BrighterFatterCalibration:
    """Effective boundary couplings within the unsaturated calibration range.

    The two scalar coefficients (in inverse electrons) control deflection
    between adjacent rows and adjacent columns, respectively. They set the
    small-signal slope of the routed fraction with respect to the stored
    charge difference. A supplied `full_well_electrons` is an exclusive
    upper bound checked on the initial and accumulated charge.
    """

    row_coupling_per_electron: Tensor | float
    column_coupling_per_electron: Tensor | float
    full_well_electrons: Tensor | float | None = None


@dataclass(frozen=True)
class BrighterFatterResult:
    """Accumulated charge and its no-flux boundary ledger, in electrons.

    `incident_electrons` gives the integrated input at the nominal wells
    before redistribution. `charge_balance_electrons` has one value per
    detector image, equal to final stored charge minus initial stored and
    integrated incident charge, summed over the two detector axes.
    """

    collected_electrons: Tensor
    initial_collected_electrons: Tensor
    incident_electrons: Tensor
    charge_balance_electrons: Tensor


def _route_arrivals(
    charge: Tensor, arrivals: Tensor, row_coupling: Tensor, column_coupling: Tensor
) -> Tensor:
    row_difference = charge[..., :-1, :] - charge[..., 1:, :]
    column_difference = charge[..., :, :-1] - charge[..., :, 1:]
    zero = charge.new_zeros(())
    # The symmetric derivative of maximum at equality recovers the derivative
    # of the net edge flux under uniform incident illumination.
    # Zero padding creates no open charge-transfer channel at a detector edge.
    down = pad(torch.maximum(row_difference, zero) * row_coupling, (0, 0, 0, 1))
    up = pad(torch.maximum(-row_difference, zero) * row_coupling, (0, 0, 1, 0))
    right = pad(torch.maximum(column_difference, zero) * column_coupling, (0, 1, 0, 0))
    left = pad(torch.maximum(-column_difference, zero) * column_coupling, (1, 0, 0, 0))
    total = (down + up) + (right + left)
    # Partition the chance of any deflection among its eligible edges.
    # The Taylor remainder at machine epsilon is below rounding precision.
    tiny = total <= torch.finfo(total.dtype).eps
    denominator = torch.where(tiny, 1.0, total)
    scale = torch.where(tiny, 1.0 - 0.5 * total, -torch.expm1(-total) / denominator)
    scale = torch.where(torch.isfinite(total), scale, float("nan"))
    available = arrivals * scale
    down_received = pad((available * down)[..., :-1, :], (0, 0, 1, 0))
    up_received = pad((available * up)[..., 1:, :], (0, 0, 0, 1))
    right_received = pad((available * right)[..., :, :-1], (1, 0, 0, 0))
    left_received = pad((available * left)[..., :, 1:], (0, 1, 0, 0))
    return (
        arrivals * (-total).exp()
        + (down_received + up_received)
        + (right_received + left_received)
    )


def ccd_brighter_fatter(
    incident_electron_rate: Tensor,
    timestep_s: Tensor | float,
    calibration: BrighterFatterCalibration,
    *,
    initial_collected_electrons: Tensor | None = None,
) -> BrighterFatterResult:
    """Accumulate a scene's charge in electron units using a bounded CCD model.

    `incident_electron_rate` is nonnegative float32 or float64 with shape
    `(steps, ..., rows, columns)`. It gives electron arrivals per second in
    each nominal well, including scene and background, after converting
    photons to electrons. Supply a positive scalar duration per step or a
    vector with one duration per step. Tensor parameters match the rate
    dtype and device. Initial stored charge has the detector shape without
    the time dimension. It defaults to zero.

    At a step's start, the stored charge Q sets the deflection weight toward
    each existing neighbor, h = coupling * max(Q_here - Q_neighbor, 0).
    Newly arriving charge stays at its nominal well with fraction exp(-H),
    where H is the sum of the weights. Each neighbor receives
    (1 - exp(-H)) * h / H, or zero when H is zero. Previously stored charge
    remains in its well. This local closure enforces nonnegative collection
    and no flux across the outer boundary. Supply the complete modeled
    region, including wells that are masked in downstream analysis.

    The explicit time integration holds the state fixed during each
    interval. To resolve evolution under a steady rate, repeat those rates
    with smaller durations and check convergence. Couplings describe local
    deflection over their calibrated range. The caller supplies unsaturated
    charge and models the effects of saturation separately. The result is a
    deterministic, piecewise differentiable mean-field response conditional
    on the supplied rates and state. Marginalization over stochastic arrivals
    and flat-field covariances require a separate stochastic model.
    """
    _nonnegative(incident_electron_rate, name="incident_electron_rate")
    if incident_electron_rate.ndim < 3:
        raise ValueError(
            "incident_electron_rate must have shape (steps, ..., rows, columns)"
        )
    if incident_electron_rate.dtype not in (torch.float32, torch.float64):
        raise TypeError("incident_electron_rate must have dtype float32 or float64")
    if not isinstance(calibration, BrighterFatterCalibration):
        raise TypeError("calibration must be a BrighterFatterCalibration")

    rate0 = incident_electron_rate[0]
    scalar = rate0.new_empty(())
    row = _parameter(
        calibration.row_coupling_per_electron, scalar, name="row_coupling_per_electron"
    )
    column = _parameter(
        calibration.column_coupling_per_electron,
        scalar,
        name="column_coupling_per_electron",
    )
    if bool((row < 0) | (column < 0)):
        raise ValueError("row and column coupling must be non-negative")
    durations = _parameter(
        timestep_s,
        incident_electron_rate.new_empty((incident_electron_rate.shape[0],)),
        name="timestep_s",
    )
    if bool((durations <= 0).any()):
        raise ValueError("timestep_s must be positive")
    well = calibration.full_well_electrons
    full_well = (
        None if well is None else _parameter(well, scalar, name="full_well_electrons")
    )
    if full_well is not None and bool(full_well <= 0):
        raise ValueError("full_well_electrons must be positive")

    if initial_collected_electrons is None:
        initial = torch.zeros_like(rate0)
    else:
        initial = initial_collected_electrons
        _matching(initial, rate0, name="initial_collected_electrons")
        if bool((initial < 0).any()):
            raise ValueError("initial_collected_electrons must be non-negative")
    charge = initial
    incident = torch.zeros_like(rate0)
    for index in range(incident_electron_rate.shape[0]):
        arrivals = incident_electron_rate[index] * durations[index]
        charge = charge + _route_arrivals(charge, arrivals, row, column)
        incident = incident + arrivals

    balance = ((charge - initial) - incident).sum(dim=(-2, -1))
    if not bool(torch.isfinite(balance).all()):
        raise ValueError(
            "charge collection exceeded the finite range of the electron dtype"
        )
    # Stored charge is nondecreasing at every site, so the final charge bounds
    # all intermediate states and the initial state.
    if full_well is not None and bool((charge >= full_well).any()):
        raise ValueError("collected charge is at or above full_well_electrons")
    return BrighterFatterResult(charge, initial, incident, balance)


__all__ = [
    "BrighterFatterCalibration",
    "BrighterFatterResult",
    "ccd_brighter_fatter",
]
