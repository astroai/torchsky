"""Data-only neural PSFs with analytic native-pixel integration."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .epsf import _floating_tensor, _same_tensor_type, _spline_axis


class EmpiricalNeuralPSF(nn.Module):
    """Predict a continuous native-detector PSF with a small neural network.

    The network predicts nonnegative masses on a compact tensor-product basis
    of triangular splines. A softmax gives unit represented mass and the mass
    centroid defines zero offset. Each basis function is integrated
    analytically over a native unit-square pixel. A crop keeps only the mass it
    covers. The model uses pixel samples from training to learn the shape.

    `knot_shape` is in (rows, columns) order and knot spacing is
    `1 / oversampling` native pixels. The optional `detector_bounds_xy` has
    shape (2, 2), ordered as lower and upper (x, y) bounds. It scales absolute
    source coordinates to [-1, 1] for field-dependent prediction. Omit it for
    a PSF that varies only with any supplied conditions. Calibrate over the
    detector positions and conditions represented in the training data.

    Supply `wing_knot_shape` and `wing_knot_spacing` for a second grid of
    coarser spline knots in the same native coordinates. The joint softmax
    and centroid apply to both grids, allowing the wing fraction, asymmetry
    and shape to vary with the source conditions. Each grid starts with
    uniform mass over its knots by default. `initial_core_sigma` initializes
    the core knot masses from a circular Gaussian with that standard
    deviation in native pixels. With two grids the wings start with
    `initial_wing_fraction` of the total mass. Both grids have finite support.

    For a single grid, `reference_mass_yx` supplies fixed, strictly positive
    relative spline masses of shape `knot_shape` instead of a Gaussian
    initialization. The output layer learns residual logits scaled by
    `sqrt(max(reference_mass_yx) / reference_mass_yx)` before adding the log
    reference masses. This gives low-mass knots larger logit steps. Estimate
    the reference and its noise floor on calibration data only. The input
    is copied, detached, and saved with the model.

    `condition_features` sets the width of an optional per-source condition
    vector. Supply wavelength, visit or instrument variables in suitable
    numerical units, or supply an embedding from another model. The condition
    tensor participates in autograd, so an upstream encoder can be frozen or
    trained jointly. With `detector_count` greater than zero, pass a separate
    integer `detector_index` for each source. Continuous inputs such as focal
    plane position and colour predict a shared response. Each detector adds
    a zero-initialized offset in the same learned shape modes, with zero mean
    across the detector roster. A fit can shrink these offsets via
    `detector_deviation_penalty()`. To let individual detectors have
    different spatial gradients or spectral trends, set
    `detector_feature_indices` to the columns of `condition` that multiply
    additional zero-mean offsets. Scale these features before fitting.
    The response assumes uniform intrapixel sensitivity.
    """

    detector_bounds_xy: Tensor | None
    reference_mass_yx: Tensor | None
    _knots_x: Tensor
    _knots_y: Tensor
    _wing_knots_x: Tensor | None
    _wing_knots_y: Tensor | None

    def __init__(
        self,
        *,
        knot_shape: tuple[int, int] = (13, 13),
        oversampling: int = 3,
        hidden_features: int = 24,
        condition_features: int = 0,
        detector_bounds_xy: Tensor | None = None,
        wing_knot_shape: tuple[int, int] | None = None,
        wing_knot_spacing: float = 4.0,
        initial_wing_fraction: float = 0.01,
        initial_core_sigma: float | None = None,
        detector_count: int = 0,
        reference_mass_yx: Tensor | None = None,
        detector_feature_indices: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        if len(knot_shape) != 2 or any(
            type(count) is not int or count < 1 for count in knot_shape
        ):
            raise ValueError("knot_shape must be two positive integers")
        if type(oversampling) is not int or oversampling < 1:
            raise ValueError("oversampling must be a positive integer")
        if wing_knot_shape is not None:
            if len(wing_knot_shape) != 2 or any(
                type(count) is not int or count < 1 for count in wing_knot_shape
            ):
                raise ValueError("wing_knot_shape must be two positive integers")
            if (
                not math.isfinite(wing_knot_spacing)
                or wing_knot_spacing <= 1 / oversampling
            ):
                raise ValueError(
                    "wing_knot_spacing must be finite and coarser than the core"
                )
            if not 0 < initial_wing_fraction < 1:
                raise ValueError(
                    "initial_wing_fraction must be strictly between zero and one"
                )
        if type(hidden_features) is not int or hidden_features < 1:
            raise ValueError("hidden_features must be a positive integer")
        if type(condition_features) is not int or condition_features < 0:
            raise ValueError("condition_features must be a non-negative integer")
        if type(detector_count) is not int or detector_count < 0:
            raise ValueError("detector_count must be a non-negative integer")
        if (
            not isinstance(detector_feature_indices, tuple)
            or any(
                type(i) is not int or not 0 <= i < condition_features
                for i in detector_feature_indices
            )
            or len(set(detector_feature_indices)) != len(detector_feature_indices)
            or (detector_feature_indices and not detector_count)
        ):
            raise ValueError(
                "detector_feature_indices needs detectors and distinct condition columns"
            )
        if initial_core_sigma is not None and (
            not math.isfinite(initial_core_sigma) or initial_core_sigma <= 0
        ):
            raise ValueError("initial_core_sigma must be finite and positive")
        if detector_bounds_xy is not None:
            _floating_tensor(detector_bounds_xy, "detector_bounds_xy")
            if not (
                detector_bounds_xy.shape == (2, 2)
                and bool(torch.isfinite(detector_bounds_xy).all())
                and bool((detector_bounds_xy[1] > detector_bounds_xy[0]).all())
            ):
                raise ValueError(
                    "detector_bounds_xy must be finite, ordered (x, y) bounds"
                )
            detector_bounds_xy = detector_bounds_xy.detach().clone()
        factory = detector_bounds_xy
        if reference_mass_yx is not None:
            if initial_core_sigma is not None or wing_knot_shape is not None:
                raise ValueError(
                    "reference_mass_yx requires a single grid without initial_core_sigma"
                )
            _floating_tensor(reference_mass_yx, "reference_mass_yx")
            if detector_bounds_xy is not None:
                _same_tensor_type(
                    reference_mass_yx, detector_bounds_xy, "reference_mass_yx"
                )
            if (
                reference_mass_yx.shape != knot_shape
                or not bool((reference_mass_yx > 0).all())
                or not bool(
                    torch.isfinite(reference_mass_yx.max() / reference_mass_yx).all()
                )
            ):
                raise ValueError(
                    "reference_mass_yx must have knot_shape and finite positive mass ratios"
                )
            reference_mass_yx = reference_mass_yx.detach().clone()
            factory = reference_mass_yx
        self.register_buffer("reference_mass_yx", reference_mass_yx)
        self.register_buffer("detector_bounds_xy", detector_bounds_xy)
        self.knot_shape = knot_shape
        self.oversampling = oversampling
        self.condition_features = condition_features
        self.detector_count = detector_count
        self.detector_feature_indices = detector_feature_indices
        self.wing_knot_shape = wing_knot_shape
        self.wing_knot_spacing = wing_knot_spacing

        input_width = condition_features + (2 if detector_bounds_xy is not None else 0)
        self.input_layer = nn.Linear(
            max(1, input_width),
            hidden_features,
            device=None if factory is None else factory.device,
            dtype=None if factory is None else factory.dtype,
        )
        reference = self.input_layer.weight
        self._core_count = math.prod(knot_shape)
        wing_count = 0 if wing_knot_shape is None else math.prod(wing_knot_shape)
        self.output_layer = nn.Linear(
            hidden_features,
            self._core_count + wing_count,
            device=reference.device,
            dtype=reference.dtype,
        )
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        self.detector_embedding = (
            nn.Embedding(
                detector_count,
                hidden_features * (1 + len(detector_feature_indices)),
                device=reference.device,
                dtype=reference.dtype,
            )
            if detector_count
            else None
        )
        if self.detector_embedding is not None:
            nn.init.zeros_(self.detector_embedding.weight)

        def knots(count: int, inverse_spacing: float) -> Tensor:
            index = torch.arange(count, dtype=reference.dtype, device=reference.device)
            return (index - (count - 1) / 2) / inverse_spacing

        for axis, count in zip(("y", "x"), knot_shape, strict=True):
            self.register_buffer(f"_knots_{axis}", knots(count, oversampling))
        for index, axis in enumerate(("y", "x")):
            self.register_buffer(
                f"_wing_knots_{axis}",
                None
                if wing_knot_shape is None
                else knots(wing_knot_shape[index], 1 / wing_knot_spacing),
            )
        with torch.no_grad():
            bias = self.output_layer.bias
            if initial_core_sigma is not None:
                x = self._knots_x / initial_core_sigma
                y = self._knots_y / initial_core_sigma
                log_core = -0.5 * (x.square() + y[:, None].square()).flatten()
                if not bool(torch.isfinite(log_core).all()):
                    raise ValueError(
                        "initial_core_sigma is too small for the knot grid"
                    )
                bias[: self._core_count].copy_(
                    log_core.log_softmax(0) + math.log(self._core_count)
                )
            if wing_count:
                wing_bias = (
                    math.log(initial_wing_fraction)
                    - math.log1p(-initial_wing_fraction)
                    + math.log(self._core_count / wing_count)
                )
                bias[self._core_count :].fill_(wing_bias)

    def detector_deviation_penalty(self) -> Tensor:
        """Mean square detector logit coefficients over terms, detectors and knots.

        Removing each detector's constant logit mode accounts for the softmax
        normalization. The penalty is zero at initialization and for a model
        without detector offsets.
        """
        embedding = self.detector_embedding
        if embedding is None:
            return self.output_layer.weight.new_zeros(())
        centered = embedding.weight - embedding.weight.mean(dim=0)
        deviations = torch.nn.functional.linear(
            centered.reshape(-1, self.output_layer.in_features),
            self.output_layer.weight,
        )
        return (deviations - deviations.mean(dim=-1, keepdim=True)).square().mean()

    def _mass(
        self,
        source_xy: Tensor,
        condition: Tensor | None,
        detector_index: Tensor | None,
    ) -> Tensor:
        bounds = self.detector_bounds_xy
        if (condition is None) != (self.condition_features == 0):
            raise ValueError(
                "provide condition exactly when condition_features is positive"
            )
        fields = []
        if bounds is not None:
            lower, upper = bounds.unbind(dim=0)
            if bool(((source_xy < lower) | (source_xy > upper)).any()):
                raise ValueError("source_xy must be within detector_bounds_xy")
            fields.append(2 * ((source_xy - lower) / (upper - lower)) - 1)
        if condition is not None:
            _same_tensor_type(condition, source_xy, "condition")
            if (
                condition.ndim < 1
                or condition.shape[-1] != self.condition_features
                or not bool(torch.isfinite(condition).all())
            ):
                raise ValueError(
                    "condition must be finite with the configured trailing width"
                )
            fields.append(condition)
        if fields:
            batch = torch.broadcast_shapes(*(field.shape[:-1] for field in fields))
            features = torch.cat(
                [field.expand(*batch, field.shape[-1]) for field in fields], dim=-1
            )
        else:
            features = source_xy.new_ones(1)
        hidden = torch.nn.functional.silu(self.input_layer(features))
        embedding = self.detector_embedding
        if (detector_index is None) != (embedding is None):
            raise ValueError(
                "provide detector_index exactly when detector_count is positive"
            )
        if detector_index is not None and embedding is not None:
            if (
                detector_index.dtype != torch.long
                or detector_index.device != source_xy.device
                or bool(
                    (
                        (detector_index < 0) | (detector_index >= self.detector_count)
                    ).any()
                )
            ):
                raise ValueError(
                    "detector_index must be torch.long on the data device "
                    "with indices in [0, detector_count)"
                )
            offsets = embedding(detector_index) - embedding.weight.mean(dim=0)
            if self.detector_feature_indices:
                assert condition is not None
                terms = offsets.unflatten(-1, (-1, self.output_layer.in_features))
                features = condition[..., self.detector_feature_indices]
                offsets = terms[..., 0, :] + (
                    terms[..., 1:, :] * features[..., None]
                ).sum(dim=-2)
            hidden = hidden + offsets
        if self.reference_mass_yx is None:
            logits = self.output_layer(hidden)
        else:
            mass = self.reference_mass_yx.flatten()
            scale = (mass.max() / mass).sqrt()
            logits = torch.nn.functional.linear(
                hidden,
                scale[:, None] * self.output_layer.weight,
                mass.log() + scale * self.output_layer.bias,
            )
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("the empirical PSF produced nonfinite logits")
        return logits.softmax(dim=-1)

    def pixel_fractions(
        self,
        detector_xy: Tensor,
        source_xy: Tensor,
        *,
        condition: Tensor | None = None,
        detector_index: Tensor | None = None,
    ) -> Tensor:
        """Render native unit-square pixels at centres in detector (x, y) units.

        Leading axes of detector centres, source centres, conditions, and
        detector indices broadcast. For N sources with P pixels per stamp use
        centres of shape (N, P, 2), sources (N, 1, 2), optional condition
        (N, 1, C), and optional detector indices (N, 1) of dtype torch.long.
        Each pixel evaluates only basis knots intersecting its footprint.
        """
        self._check_coordinates(detector_xy, "detector_xy")
        core, wing, moment = self._components(source_xy, condition, detector_index)
        offset = (detector_xy - source_xy) + moment
        result = self._integrate_grid(core, offset, self.oversampling)
        if wing is not None:
            result = result + self._integrate_grid(
                wing, offset, 1 / self.wing_knot_spacing
            )
        return result

    def _check_coordinates(self, value: Tensor, name: str) -> None:
        reference = self.input_layer.weight
        _floating_tensor(reference, "model parameters")
        _same_tensor_type(value, reference, name)
        if (
            value.ndim < 1
            or value.shape[-1] != 2
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(f"{name} must be finite with trailing shape (2,)")

    def _components(
        self, source_xy: Tensor, condition: Tensor | None, detector_index: Tensor | None
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        self._check_coordinates(source_xy, "source_xy")
        mass = self._mass(source_xy, condition, detector_index)
        core = mass[..., : self._core_count].unflatten(-1, self.knot_shape)
        moment = self._moment(core, self._knots_x, self._knots_y)
        if self.wing_knot_shape is None:
            return core, None, moment
        assert self._wing_knots_x is not None and self._wing_knots_y is not None
        wing = mass[..., self._core_count :].unflatten(-1, self.wing_knot_shape)
        moment = moment + self._moment(wing, self._wing_knots_x, self._wing_knots_y)
        return core, wing, moment

    def pixel_grid(
        self,
        detector_x: Tensor,
        detector_y: Tensor,
        source_xy: Tensor,
        *,
        condition: Tensor | None = None,
        detector_index: Tensor | None = None,
    ) -> Tensor:
        """Integrate Cartesian stamps by contracting the two spline axes.

        Use native unit-square pixel centres of shape (..., W) and (..., H),
        source positions (..., 2), optional conditions (..., C) and detector
        indices (...). Batch dimensions broadcast. Returns (..., H, W) with
        no crop normalization. The axes factorize even for nonseparable PSFs.
        Use `pixel_fractions` for irregular point lists or sparse footprints.
        """
        for name, axis in (("detector_x", detector_x), ("detector_y", detector_y)):
            _same_tensor_type(axis, self.input_layer.weight, name)
            if (
                axis.ndim == 0
                or not axis.shape[-1]
                or not bool(torch.isfinite(axis).all())
            ):
                raise ValueError(f"{name} needs a finite nonempty pixel axis")
        core, wing, moment = self._components(source_xy, condition, detector_index)
        x = (detector_x - source_xy[..., 0:1]) + moment[..., 0:1]
        y = (detector_y - source_xy[..., 1:2]) + moment[..., 1:2]

        def weights(axis: Tensor, count: int, scale: float) -> Tensor:
            index, taps = _spline_axis(axis, count, scale)
            return taps.new_zeros((*axis.shape, count)).scatter(-1, index, taps)

        def integrate(grid: Tensor, scale: float) -> Tensor:
            rows = weights(y, grid.shape[-2], scale)
            cols = weights(x, grid.shape[-1], scale)
            return rows @ grid @ cols.mT

        result = integrate(core, self.oversampling)
        if wing is not None:
            result = result + integrate(wing, 1 / self.wing_knot_spacing)
        return result

    @staticmethod
    def _moment(mass: Tensor, knots_x: Tensor, knots_y: Tensor) -> Tensor:
        return torch.stack(
            (mass.sum(dim=-2) @ knots_x, mass.sum(dim=-1) @ knots_y), dim=-1
        )

    @staticmethod
    def _integrate_grid(mass: Tensor, offset: Tensor, inverse_spacing: float) -> Tensor:
        height, width = mass.shape[-2:]
        iy, wy = _spline_axis(offset[..., 1], height, inverse_spacing)
        ix, wx = _spline_axis(offset[..., 0], width, inverse_spacing)
        batch = mass.shape[:-2]
        n_tables = math.prod(batch)
        tables = mass.reshape(n_tables, height * width)
        table_ids = torch.arange(n_tables, device=mass.device).reshape(batch)
        table_ids = table_ids.expand(offset.shape[:-1])
        local = tables[
            table_ids[..., None, None], iy[..., :, None] * width + ix[..., None, :]
        ]
        return ((local * wx[..., None, :]).sum(dim=-1) * wy).sum(dim=-1)

    def forward(
        self,
        detector_xy: Tensor,
        source_xy: Tensor,
        *,
        condition: Tensor | None = None,
        detector_index: Tensor | None = None,
    ) -> Tensor:
        """Evaluate native pixel fractions via the torch module interface."""
        return self.pixel_fractions(
            detector_xy, source_xy, condition=condition, detector_index=detector_index
        )


__all__ = ["EmpiricalNeuralPSF"]
