"""Clocked conditional charge transport for one CCD readout axis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from .detector_response import _nonnegative


@dataclass(frozen=True)
class ChargeTrapCalibration:
    """Effective trap parameters for a single dwell and shift per clock.

    `capacity_electrons` is either a vector of capacities per site and
    species or a tensor with the input detector shape plus a trailing species
    dimension. `capture_scale_electrons` and `release_time_s` have one
    positive value per species. For a packet of charge Q, the capture
    probability for each empty trap of a species with scale K is
    `1 - exp(-Q / K)`. An occupied trap with time constant tau releases
    with probability `1 - exp(-dwell_time_s / tau)` in one clock. These
    calibrations describe the effective interaction at the chosen clocking
    and operating conditions. Fit or supply them for those conditions.

    `full_well_electrons`, when supplied, is an exclusive upper bound for
    mobile charge at every site before and after a clock. Otherwise the
    caller is responsible for supplying charge within the unsaturated
    regime, including any charge added by release. Clipping, blooming and
    electronic saturation need separate models.
    """

    capacity_electrons: Tensor
    capture_scale_electrons: Tensor
    release_time_s: Tensor
    dwell_time_s: Tensor | float
    full_well_electrons: Tensor | float | None = None


@dataclass(frozen=True)
class ChargeTransferResult:
    """Conditioned electron readout and the finite-clock charge ledger.

    `image_electrons` has the input shape and orientation.
    `overscan_electrons` replaces the readout axis with chronological
    overscan samples (possibly length zero). `trapped_before_electrons`
    and `trapped_after_electrons` give occupation at physical sites in
    the input orientation with a final species axis.
    `remaining_mobile_electrons` gives the charge still in transit at the
    physical sites after the last shift, in the input orientation.
    `charge_balance_electrons` is the total of the image, overscan and
    final mobile and trapped charge minus initial mobile and trapped charge,
    one residual per independent stream, with the readout axis removed.
    """

    image_electrons: Tensor
    overscan_electrons: Tensor
    trapped_before_electrons: Tensor
    trapped_after_electrons: Tensor
    remaining_mobile_electrons: Tensor
    charge_balance_electrons: Tensor


def _charge_parameter(value: Tensor, reference: Tensor, *, name: str) -> None:
    _nonnegative(value, name=name)
    if value.dtype != reference.dtype or value.device != reference.device:
        raise ValueError(f"{name} must match collected_electrons dtype and device")


def _positive_scalar(value: Tensor | float, reference: Tensor, *, name: str) -> Tensor:
    if isinstance(value, bool) or not isinstance(value, (Tensor, int, float)):
        raise TypeError(f"{name} must be a real scalar or a floating scalar tensor")
    scalar = value if isinstance(value, Tensor) else reference.new_tensor(value)
    if scalar.ndim != 0:
        raise ValueError(f"{name} must be scalar")
    _charge_parameter(scalar, reference, name=name)
    if bool(scalar == 0):
        raise ValueError(f"{name} must be positive")
    return scalar


def _clock_charge(
    mobile: Tensor,
    trapped: Tensor,
    capacity: Tensor,
    capture_scale: Tensor,
    release_fraction: Tensor,
    retained_fraction: Tensor,
) -> tuple[Tensor, Tensor]:
    capture_fraction = -torch.expm1(-mobile.unsqueeze(-1) / capture_scale)
    requested = (capacity - trapped) * capture_fraction
    requested_total = requested.sum(dim=-1)
    limited = requested_total > mobile
    # Share a scarce mobile packet proportionally among the requesting species.
    denominator = torch.where(limited, requested_total, 1.0)
    capture_share = torch.where(limited, mobile / denominator, 1.0)
    captured = requested * capture_share.unsqueeze(-1)
    spent = torch.where(limited, mobile, requested_total)

    released = (trapped * release_fraction).sum(dim=-1)
    # Keep rounded occupation at or below the calibrated capacity.
    occupied = torch.minimum(trapped * retained_fraction + captured, capacity)
    return (mobile - spent) + released, occupied


def ccd_charge_transfer(
    collected_electrons: Tensor,
    calibration: ChargeTrapCalibration,
    *,
    axis: int = -1,
    readout_edge: Literal["low", "high"] = "low",
    overscan_pixels: int = 0,
    initial_trapped_electrons: Tensor | None = None,
) -> ChargeTransferResult:
    """Advance deterministic conditional charge means through a CCD register.

    Provide a nonempty float32 or float64 tensor of nonnegative collected
    electrons before readout gain, noise or offsets. Each clock applies
    capture to the mobile packet and the vacancies present at its start.
    Charge released from the initial occupied traps joins that packet at
    the end of the dwell. It can be captured again at the next site.
    Newly captured charge can first be released on a subsequent clock.
    All packets then shift one site toward the output edge and a zero
    packet enters at the other edge. Every line along `axis` is independent.
    The edge packet sees one dwell, followed in read order by packets from
    successively more distant sites. Use `readout_edge="high"` for output at
    the largest index. Extra clocks yield overscan. Supply initial trap
    occupation in detector order with a trailing species axis, or omit it
    to start with empty traps.

    This is a differentiable mean-field map conditional on the supplied
    packets and trap state. Charge-limited capture is piecewise
    differentiable. Marginal means for random collected charge and trap or
    photon variance require a stochastic model. Include the physical
    charge from every well on the modeled readout path, including wells
    excluded from later analysis by a data-quality mask. Supply a physical
    charge estimate at masked wells and include the background in electron
    units. Treat separate amplifier regions as separate calls.

    For L sites per stream, S trap species and O overscan clocks, the model
    performs O((L + O) * L * S) work per stream. Independent streams share a
    batched clock loop and can be split by the caller to bound memory.
    Autograd retains intermediate states across clocks.
    """
    _nonnegative(collected_electrons, name="collected_electrons")
    if collected_electrons.dtype not in (torch.float32, torch.float64):
        raise TypeError("collected_electrons must have dtype float32 or float64")
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError("axis must be an integer")
    if not -collected_electrons.ndim <= axis < collected_electrons.ndim:
        raise ValueError("axis must select a collected_electrons dimension")
    axis %= collected_electrons.ndim
    if readout_edge not in ("low", "high"):
        raise ValueError("readout_edge must be 'low' or 'high'")
    if isinstance(overscan_pixels, bool) or not isinstance(overscan_pixels, int):
        raise TypeError("overscan_pixels must be an integer")
    if overscan_pixels < 0:
        raise ValueError("overscan_pixels must be non-negative")
    if not isinstance(calibration, ChargeTrapCalibration):
        raise TypeError("calibration must be a ChargeTrapCalibration")

    capacity = calibration.capacity_electrons
    capture_scale = calibration.capture_scale_electrons
    release_time = calibration.release_time_s
    for parameter, name in (
        (capacity, "capacity_electrons"),
        (capture_scale, "capture_scale_electrons"),
        (release_time, "release_time_s"),
    ):
        _charge_parameter(parameter, collected_electrons, name=name)
    if capacity.ndim == 0:
        raise ValueError("capacity_electrons must have a final species dimension")
    species = (capacity.shape[-1],)
    state_shape = (*collected_electrons.shape, *species)
    if capacity.shape not in (species, state_shape):
        raise ValueError(
            "capacity_electrons must have shape (species,) or input shape + (species,)"
        )
    if capture_scale.shape != species or release_time.shape != species:
        raise ValueError(
            "capture_scale_electrons and release_time_s must match the species count"
        )
    if bool(((capture_scale <= 0) | (release_time <= 0)).any()):
        raise ValueError("capture_scale_electrons and release_time_s must be positive")
    if not bool(torch.isfinite(capacity.sum(dim=-1)).all()):
        raise ValueError("capacity_electrons must sum to a finite value per site")
    dwell = _positive_scalar(
        calibration.dwell_time_s, collected_electrons, name="dwell_time_s"
    )
    well = calibration.full_well_electrons
    full_well = (
        None
        if well is None
        else _positive_scalar(well, collected_electrons, name="full_well_electrons")
    )
    if full_well is not None and bool((collected_electrons >= full_well).any()):
        raise ValueError("collected_electrons must be below full_well_electrons")

    if initial_trapped_electrons is None:
        initial_trapped_electrons = collected_electrons.new_zeros(state_shape)
    else:
        _charge_parameter(
            initial_trapped_electrons,
            collected_electrons,
            name="initial_trapped_electrons",
        )
        if initial_trapped_electrons.shape != state_shape:
            raise ValueError(
                "initial_trapped_electrons must have input shape + (species,)"
            )
        if bool((initial_trapped_electrons > capacity).any()):
            raise ValueError(
                "initial_trapped_electrons cannot exceed capacity_electrons"
            )

    mobile = collected_electrons.movedim(axis, -1)
    trapped = initial_trapped_electrons.movedim(axis, -2)
    high_edge = readout_edge == "high"
    if high_edge:
        mobile = mobile.flip(-1)
        trapped = trapped.flip(-2)
    if capacity.ndim > 1:
        capacity = capacity.movedim(axis, -2)
        if high_edge:
            capacity = capacity.flip(-2)

    release_argument = -dwell / release_time
    release_fraction = -torch.expm1(release_argument)
    retained_fraction = release_argument.exp()
    length = mobile.shape[-1]
    incoming = torch.zeros_like(mobile[..., :1])
    max_mobile = mobile.new_zeros(())
    samples = []
    for _ in range(length + overscan_pixels):
        mobile, trapped = _clock_charge(
            mobile,
            trapped,
            capacity,
            capture_scale,
            release_fraction,
            retained_fraction,
        )
        if full_well is not None:
            max_mobile = torch.maximum(max_mobile, mobile.detach().amax())
        # Retain one sample per stream without holding the whole clock buffer.
        samples.append(mobile[..., 0].clone())
        mobile = torch.cat((mobile[..., 1:], incoming), dim=-1)
    if full_well is not None and bool(max_mobile >= full_well):
        raise ValueError(
            "charge transfer produced a packet at or above full_well_electrons"
        )

    readout = torch.stack(samples, dim=-1)
    image = readout[..., :length]
    if high_edge:
        image = image.flip(-1)
        mobile = mobile.flip(-1)
        trapped = trapped.flip(-2)
    final_trapped = trapped.movedim(-2, axis)
    charge_balance = (
        (readout.sum(dim=-1) - collected_electrons.sum(dim=axis))
        + mobile.sum(dim=-1)
        + (final_trapped - initial_trapped_electrons).sum(dim=(axis, -1))
    )
    if not bool(torch.isfinite(charge_balance).all()):
        raise ValueError(
            "charge transfer exceeded the finite range of the electron dtype"
        )
    return ChargeTransferResult(
        image.movedim(-1, axis),
        readout[..., length:].movedim(-1, axis),
        initial_trapped_electrons,
        final_trapped,
        mobile.movedim(-1, axis),
        charge_balance,
    )


__all__ = [
    "ChargeTransferResult",
    "ChargeTrapCalibration",
    "ccd_charge_transfer",
]
