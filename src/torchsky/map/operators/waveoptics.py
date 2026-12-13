"""Coherent propagation on sampled free-space and Fraunhofer grids."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class FraunhoferImage:
    """Coherent focal-plane samples and their direction-cosine axes.

    `field[..., y, x]` contains the complex electric field. The last two
    axes have zero frequency at (height // 2, width // 2).
    `intensity` is the squared modulus. Integrating by summing the bins
    preserves the discrete input energy in an unobstructed propagation.
    `direction_x` and `direction_y` are dimensionless direction cosines.
    """

    field: Tensor
    direction_x: Tensor
    direction_y: Tensor

    @property
    def intensity(self) -> Tensor:
        """Return energy per discrete focal-plane bin in input energy units."""
        return self.field.abs().square()


def fraunhofer_image(
    pupil_amplitude: Tensor,
    optical_path_m: Tensor,
    wavelength_m: Tensor,
    *,
    pupil_pitch_m: float,
    source_direction_xy: Tensor | None = None,
    focal_plane_mask: Tensor | None = None,
    lyot_stop: Tensor | None = None,
) -> FraunhoferImage:
    """Propagate a scalar monochromatic point source through Fraunhofer planes.

    Give nonnegative real pupil amplitudes and optical path differences in
    metres on the same sampled square-pitch lattice. Leading axes broadcast,
    e.g. over AO residual phase screens. Use float32 or float64 throughout
    and complex64 or complex128 for complex transmissions of matching
    precision. All inputs share a device. The wavelength in metres is a
    positive scalar tensor. The pupil coordinates are centred at
    `(width // 2, height // 2)`.

    The entrance phase is `2*pi*(optical_path + x*l + y*m)/wavelength` for
    input direction cosines `(l,m)`. A centred unitary FFT gives its complex
    focal-plane field. Apply an optional focal-plane mask there. With a
    Lyot stop, propagate back to the pupil, multiply by the stop, then
    propagate again. The mask and stop are amplitude transmissions.
    Use padding on the pupil grid to resolve features at the mask plane.
    The focal grid's pitch in direction cosine is wavelength divided by
    pupil sample pitch and axis length.

    This uses scalar, sampled far-field propagation. The caller controls
    pupil sampling, aliasing, detector integration and exposure averaging.
    Average the intensities of incoherent wavelength or time samples on a
    common physical grid. No flux normalization is applied after a mask.
    """
    if pupil_amplitude.dtype not in (torch.float32, torch.float64):
        raise ValueError("pupil_amplitude must have float32 or float64 dtype")
    if pupil_amplitude.ndim < 2 or min(pupil_amplitude.shape[-2:]) < 2:
        raise ValueError("pupil_amplitude requires two nontrivial sampled axes")
    if not math.isfinite(pupil_pitch_m) or pupil_pitch_m <= 0:
        raise ValueError("pupil_pitch_m must be finite and positive")
    dtype, device = pupil_amplitude.dtype, pupil_amplitude.device
    shape = pupil_amplitude.shape[-2:]
    dims = (-2, -1)
    complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
    for tensor, name in (
        (pupil_amplitude, "pupil_amplitude"),
        (optical_path_m, "optical_path_m"),
        (wavelength_m, "wavelength_m"),
        (source_direction_xy, "source_direction_xy"),
        (focal_plane_mask, "focal_plane_mask"),
        (lyot_stop, "lyot_stop"),
    ):
        if tensor is None:
            continue
        precision = (
            (dtype, complex_dtype)
            if name in ("focal_plane_mask", "lyot_stop")
            else (dtype,)
        )
        if (
            tensor.dtype not in precision
            or tensor.device != device
            or not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError(
                f"{name} must be finite and match the pupil's device and precision"
            )
    if wavelength_m.ndim != 0 or not bool(wavelength_m > 0):
        raise ValueError("wavelength_m must be a positive scalar tensor")
    if bool((pupil_amplitude < 0).any()):
        raise ValueError("pupil_amplitude must be nonnegative")
    for tensor in (optical_path_m, focal_plane_mask, lyot_stop):
        if tensor is not None and tensor.shape[-2:] != shape:
            raise ValueError(
                "optical path, mask and stop must match the pupil's sampled grid"
            )

    opd = optical_path_m
    height, width = shape
    if source_direction_xy is not None:
        if source_direction_xy.shape[-1:] != (2,) or bool(
            (source_direction_xy.square().sum(-1) > 1).any()
        ):
            raise ValueError("source_direction_xy must contain physical (l,m) pairs")
        x = (
            torch.arange(width, dtype=dtype, device=device) - width // 2
        ) * pupil_pitch_m
        y = (
            torch.arange(height, dtype=dtype, device=device) - height // 2
        ) * pupil_pitch_m
        direction_x, direction_y = source_direction_xy.unbind(-1)
        opd = opd + (
            direction_x[..., None, None] * x + direction_y[..., None, None] * y[:, None]
        )
    phase = (2 * math.pi / wavelength_m) * opd
    if not bool(torch.isfinite(phase).all()):
        raise ValueError("pupil phase overflowed; check wavelength and path units")
    entrance = pupil_amplitude * torch.polar(torch.ones_like(phase), phase)

    def forward(value: Tensor) -> Tensor:
        uncentered = torch.fft.ifftshift(value, dim=dims)
        return torch.fft.fftshift(torch.fft.fft2(uncentered, norm="ortho"), dim=dims)

    image = forward(entrance)
    if focal_plane_mask is not None:
        image = image * focal_plane_mask
    if lyot_stop is not None:
        uncentered = torch.fft.ifftshift(image, dim=dims)
        pupil = torch.fft.fftshift(torch.fft.ifft2(uncentered, norm="ortho"), dim=dims)
        image = forward(pupil * lyot_stop)

    x = wavelength_m * torch.fft.fftshift(
        torch.fft.fftfreq(width, pupil_pitch_m, dtype=dtype, device=device)
    )
    y = wavelength_m * torch.fft.fftshift(
        torch.fft.fftfreq(height, pupil_pitch_m, dtype=dtype, device=device)
    )
    return FraunhoferImage(image, x, y)


def propagate_angular_spectrum(
    field: Tensor,
    wavelength_m: Tensor,
    distance_m: Tensor,
    *,
    pixel_pitch_m: float,
) -> Tensor:
    """Propagate a scalar monochromatic field between parallel planes.

    The last two dimensions of the complex64 or complex128 field sample a
    periodic Cartesian grid of square pitch in metres. Leading dimensions
    carry independent fields sharing the wavelength and propagation distance.
    Use positive wavelength and nonnegative distance as real scalar tensors
    matching the field's precision and device.

    The transfer factor is exp(i z (k_z - k)) with k = 2 π / wavelength
    and k_z = sqrt(k² - k_x² - k_y²) on the branch with nonnegative imaginary
    part. This solves the scalar Helmholtz equation for the represented
    Fourier modes, including evanescent decay. The common carrier exp(i k z)
    is factored out. Restore it when combining paths with different carrier
    phases in one coherent sum.

    Choose grid spacing, extent and padding for the field and propagation
    distance. Finite Fourier sampling and periodic wrap affect isolated
    beams or aperture edges. The operator is differentiable in the field,
    distance and wavelength away from grazing cutoff frequencies.
    """
    if field.dtype not in (torch.complex64, torch.complex128):
        raise ValueError("field must have complex64 or complex128 dtype")
    if field.ndim < 2 or min(field.shape[-2:]) < 2:
        raise ValueError("field requires two nontrivial sampled axes")
    if not math.isfinite(pixel_pitch_m) or pixel_pitch_m <= 0:
        raise ValueError("pixel_pitch_m must be finite and positive")
    if not bool(torch.isfinite(field).all()):
        raise ValueError("field must be finite")
    dtype, device = field.real.dtype, field.device
    for value, name in ((wavelength_m, "wavelength_m"), (distance_m, "distance_m")):
        if (
            value.ndim != 0
            or value.dtype != dtype
            or value.device != device
            or not bool(torch.isfinite(value))
        ):
            raise ValueError(f"{name} must be a finite real scalar matching the field")
    if not bool(wavelength_m > 0) or not bool(distance_m >= 0):
        raise ValueError("wavelength must be positive and distance nonnegative")

    height, width = field.shape[-2:]
    sx = wavelength_m * torch.fft.fftfreq(
        width, pixel_pitch_m, device=device, dtype=dtype
    )
    sy = wavelength_m * torch.fft.fftfreq(
        height, pixel_pitch_m, device=device, dtype=dtype
    )
    transverse = sx.square() + sy[:, None].square()
    path = (2 * math.pi) * (distance_m / wavelength_m)
    if not bool(torch.isfinite(transverse).all() & torch.isfinite(path)):
        raise ValueError("propagation frequencies or phase scale overflowed")

    propagating = transverse < 1
    evanescent = transverse > 1
    longitudinal = torch.where(
        propagating, torch.where(propagating, 1 - transverse, 1).sqrt(), 0
    )
    extinction = torch.where(
        evanescent, torch.where(evanescent, transverse - 1, 1).sqrt(), 0
    )
    # Rationalize sqrt(1-s²)-1 to preserve small angles and long paths.
    phase = -path * (transverse.clamp(max=1) / (1 + longitudinal))
    transfer = torch.polar(torch.exp(-path * extinction), phase)
    return torch.fft.ifft2(torch.fft.fft2(field) * transfer)


__all__ = ["FraunhoferImage", "fraunhofer_image", "propagate_angular_spectrum"]
