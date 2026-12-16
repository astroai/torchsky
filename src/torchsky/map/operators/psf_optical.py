"""Conservative detector integration of sampled optical PSFs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .epsf import PixelIntegratedResponse, _floating_tensor, _same_tensor_type
from .waveoptics import FraunhoferImage


def _positive_scalar(value: float | Tensor, reference: Tensor, name: str) -> Tensor:
    if isinstance(value, Tensor):
        _same_tensor_type(value, reference, name)
    else:
        value = reference.new_tensor(value)
    if value.ndim != 0 or not bool(torch.isfinite(value) & (value > 0)):
        raise ValueError(f"{name} must be a finite positive scalar")
    return value


def _bin_edges(centers: Tensor) -> Tensor:
    half_step = centers.diff() / 2
    return torch.cat(
        (
            centers[:1] - half_step[:1],
            centers[:-1] + half_step,
            centers[-1:] + half_step[-1:],
        )
    )


def _validate_edges(edges: Tensor, mass: Tensor, name: str) -> None:
    _same_tensor_type(edges, mass, name)
    if edges.ndim != 1 or edges.numel() < 2 or not bool(torch.isfinite(edges).all()):
        raise ValueError(f"{name} must be a finite 1D tensor with at least two edges")
    widths = edges.diff()
    if not bool((torch.isfinite(widths) & (widths > 0)).all()):
        raise ValueError(f"{name} must be strictly increasing with finite widths")


def _validate_mass(mass: Tensor, name: str) -> None:
    _floating_tensor(mass, name)
    if mass.ndim < 2 or min(mass.shape[-2:]) < 1:
        raise ValueError(f"{name} must have nonempty trailing (y,x) axes")
    if not bool((torch.isfinite(mass) & (mass >= 0)).all()):
        raise ValueError(f"{name} must be finite and nonnegative")


def _overlap_fractions(lo: Tensor, hi: Tensor, edges: Tensor) -> Tensor:
    # Per-bin fraction preserves the discrete energy units of the source grid.
    overlap = torch.minimum(hi[..., None], edges[1:]) - torch.maximum(
        lo[..., None], edges[:-1]
    )
    return overlap.clamp_min(0) / edges.diff()


@dataclass(frozen=True)
class FocalPlanePSF:
    """Sampled bin integrals on a rectangular focal plane in metres.

    ``energy_yx[..., y, x]`` is nonnegative energy per bin, or a fraction of a
    declared reference energy. Each bin has uniform intensity density over
    its rectangle, with zero density outside the represented grid.
    The x and y edges are shared across leading axes. Tensors are float32 or
    float64 of matching precision and device. Geometric data and energy retain
    their gradients away from coincident bin and pixel edges.

    The integration accounts for the represented energy only. Convergence
    with optical sampling and extent is the caller's responsibility. Detector
    axes are aligned with the optical coordinates, and sensitivity inside each
    queried footprint is uniform.
    """

    energy_yx: Tensor
    x_edges_m: Tensor
    y_edges_m: Tensor

    def __post_init__(self) -> None:
        _validate_mass(self.energy_yx, "energy_yx")
        _validate_edges(self.x_edges_m, self.energy_yx, "x_edges_m")
        _validate_edges(self.y_edges_m, self.energy_yx, "y_edges_m")
        if self.energy_yx.shape[-2:] != (
            self.y_edges_m.numel() - 1,
            self.x_edges_m.numel() - 1,
        ):
            raise ValueError("edge counts must match the last two energy axes")

    @classmethod
    def from_fraunhofer(
        cls,
        image: FraunhoferImage,
        *,
        focal_length_m: float | Tensor,
        reference_energy: float | Tensor | None = None,
    ) -> FocalPlanePSF:
        """Map direction cosine centres to a linear focal coordinate chart.

        In the ideal sine-coordinate mapping, x = f * direction_x and
        y = f * direction_y. Bin edges are half a sample pitch from each
        centre. Supply a focal length in metres for this separable optical
        model. The chart has no field distortion or tilted detector.

        By default the image's discrete energy units are retained. To express
        fractions per reference incident energy, divide by a supplied scalar
        in the same units, for example the unmasked entrance-pupil energy.
        The reference includes whatever collecting-area convention is used
        for the source. Optical, footprint, and mask losses are retained.
        """
        if image.field.dtype not in (torch.complex64, torch.complex128):
            raise ValueError("image.field must have complex64 or complex128 dtype")
        if image.field.ndim < 2 or min(image.field.shape[-2:]) < 2:
            raise ValueError("image.field requires two nontrivial sampled axes")
        scale = _positive_scalar(focal_length_m, image.field.real, "focal_length_m")
        for name, axis, length in (
            ("direction_x", image.direction_x, image.field.shape[-1]),
            ("direction_y", image.direction_y, image.field.shape[-2]),
        ):
            _same_tensor_type(axis, scale, name)
            if axis.shape != (length,) or not bool((axis.diff() > 0).all()):
                raise ValueError(f"{name} must be increasing and match the field axis")
        energy = image.intensity
        if reference_energy is not None:
            energy = energy / _positive_scalar(
                reference_energy, energy, "reference_energy"
            )
        return cls(
            energy,
            _bin_edges(image.direction_x * scale),
            _bin_edges(image.direction_y * scale),
        )

    def integrate_grid(self, x_edges_m: Tensor, y_edges_m: Tensor) -> Tensor:
        """Integrate over a common Cartesian grid with increasing edges in metres.

        Output replaces the last two axes with the target grid shape (y, x).
        Summation over a grid covering the whole support recovers the input
        energy. A grid covering only part of the support retains only the
        overlapping energy. Its absolute origin is the focal-chart origin.
        """
        _validate_edges(x_edges_m, self.energy_yx, "x_edges_m")
        _validate_edges(y_edges_m, self.energy_yx, "y_edges_m")
        wx = _overlap_fractions(x_edges_m[:-1], x_edges_m[1:], self.x_edges_m)
        wy = _overlap_fractions(y_edges_m[:-1], y_edges_m[1:], self.y_edges_m)
        return wy @ self.energy_yx @ wx.T

    def integrate_pixels(self, centers_xy_m: Tensor, sizes_xy_m: Tensor) -> Tensor:
        """Integrate paired axis-aligned rectangles in focal coordinates.

        Centres and positive full side lengths in metres have trailing (x,y)
        coordinates. Their leading axes broadcast to the rectangle query
        shape. Energy batch axes precede the query axes in the output.
        Rectangles can overlap or leave gaps. Use ``integrate_grid`` for large
        Cartesian sets of pixels to exploit separable geometry.
        """
        for name, value in (("centers_xy_m", centers_xy_m), ("sizes_xy_m", sizes_xy_m)):
            _same_tensor_type(value, self.energy_yx, name)
            if value.shape[-1:] != (2,) or not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must be finite with trailing shape (2,)")
        if not bool((sizes_xy_m > 0).all()):
            raise ValueError("sizes_xy_m must be positive")
        lo = centers_xy_m - sizes_xy_m / 2
        hi = centers_xy_m + sizes_xy_m / 2
        query_shape = lo.shape[:-1]
        x0, y0 = lo.reshape(-1, 2).unbind(-1)
        x1, y1 = hi.reshape(-1, 2).unbind(-1)
        wx = _overlap_fractions(x0, x1, self.x_edges_m)
        wy = _overlap_fractions(y0, y1, self.y_edges_m)
        integrated = ((self.energy_yx @ wx.T) * wy.T).sum(dim=-2)
        return integrated.reshape(self.energy_yx.shape[:-2] + query_shape)

    def pixel_response(self, pixel_size_xy_m: Tensor) -> PixelIntegratedResponse:
        """Adapt an unbatched source-centred image to the native ePSF protocol.

        Specify the positive detector pixel side lengths (x, y) in metres.
        Offsets are pixel centre minus source centre in detector pixel units.
        Each callable value includes the pixel integral and preserves energy
        units. Use a referenced energy image for response per incident flux.
        """
        _same_tensor_type(pixel_size_xy_m, self.energy_yx, "pixel_size_xy_m")
        if pixel_size_xy_m.shape != (2,) or not bool(
            (torch.isfinite(pixel_size_xy_m) & (pixel_size_xy_m > 0)).all()
        ):
            raise ValueError("pixel_size_xy_m must contain two finite positive lengths")
        if self.energy_yx.ndim != 2:
            raise ValueError("a native ePSF requires an unbatched optical image")

        def response(offset_xy: Tensor) -> Tensor:
            _same_tensor_type(offset_xy, self.energy_yx, "offset_xy")
            if offset_xy.shape[-1:] != (2,):
                raise ValueError("offset_xy must have trailing shape (2,)")
            return self.integrate_pixels(offset_xy * pixel_size_xy_m, pixel_size_xy_m)

        return response


def hybrid_psf_mass(
    baseline_yx: Tensor,
    *,
    log_tilt_yx: Tensor | None = None,
    wing_yx: Tensor | None = None,
    wing_fraction: Tensor | None = None,
) -> Tensor:
    """Redistribute represented optical energy on common, pre-pixel bins.

    An optional finite log tilt multiplies the baseline by ``exp(log_tilt_yx)``
    and rescales the result to the baseline total. Zero baseline bins define
    fixed support constraints for the tilt. A nonnegative wing template with
    positive total is normalized separately. ``wing_fraction`` in [0, 1]
    transfers that fraction of baseline energy to the wings. Zero tilt and
    zero wing fraction recover the original baseline exactly. A dark baseline
    stays dark.

    Image tensors share trailing (y,x) shape and matching precision and
    device. Leading axes and the wing fraction broadcast across images. Work
    on a common grid covering both components before cropping to native
    footprints. The baseline total refers to the supplied grid; applying this
    to a cropped baseline does not recover unrepresented light.
    """
    _validate_mass(baseline_yx, "baseline_yx")
    total = baseline_yx.sum(dim=(-2, -1), keepdim=True)
    if not bool(torch.isfinite(total).all()):
        raise ValueError("baseline total must be finite")
    if (wing_yx is None) != (wing_fraction is None):
        raise ValueError("wing_yx and wing_fraction must be supplied together")

    shape = baseline_yx.shape[-2:]
    corrected = baseline_yx
    if log_tilt_yx is not None:
        _same_tensor_type(log_tilt_yx, baseline_yx, "log_tilt_yx")
        if log_tilt_yx.shape[-2:] != shape or not bool(
            torch.isfinite(log_tilt_yx).all()
        ):
            raise ValueError("log_tilt_yx must be finite with the baseline bin shape")
        support = baseline_yx > 0
        active_tilt = log_tilt_yx.masked_fill(~support, -torch.inf)
        peak = active_tilt.amax(dim=(-2, -1), keepdim=True)
        peak = torch.where(total > 0, peak, 0)
        log_baseline = torch.where(support, baseline_yx, 1).log()
        logits = torch.where(total > 0, log_baseline + (active_tilt - peak), 0)
        log_probability = logits.flatten(-2).log_softmax(dim=-1).unflatten(-1, shape)
        # Apply the total between the factors to avoid underflow in tiny probabilities.
        root_probability = (log_probability / 2).exp()
        corrected = (root_probability * total) * root_probability
        # Keep the exact baseline value at initialization and the tilt Jacobian.
        zero_tilt = (log_tilt_yx == 0).all(dim=(-2, -1), keepdim=True)
        corrected = torch.where(
            zero_tilt,
            baseline_yx.detach() + (corrected - corrected.detach()),
            corrected,
        )

    if wing_yx is not None and wing_fraction is not None:
        _same_tensor_type(wing_yx, baseline_yx, "wing_yx")
        _same_tensor_type(wing_fraction, baseline_yx, "wing_fraction")
        _validate_mass(wing_yx, "wing_yx")
        if wing_yx.shape[-2:] != shape:
            raise ValueError("wing_yx must have the baseline bin shape")
        wing_total = wing_yx.sum(dim=(-2, -1), keepdim=True)
        if not bool((torch.isfinite(wing_total) & (wing_total > 0)).all()):
            raise ValueError("wing total must be finite and positive")
        if not bool(((wing_fraction >= 0) & (wing_fraction <= 1)).all()):
            raise ValueError("wing_fraction must be in [0, 1]")
        fraction = wing_fraction[..., None, None]
        corrected = (
            corrected * (1 - fraction) + (wing_yx / wing_total) * total * fraction
        )
    return corrected


__all__ = ["FocalPlanePSF", "hybrid_psf_mass"]
