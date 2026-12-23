from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from itertools import product
from math import isclose, prod
from typing import Any, Literal, overload

import torch
from torch import Tensor
from ..device import _as_tensor, _to

TabularBoundsMode = Literal["nan", "clamp"]
_MAX_PAIRWISE_ENTRIES = 1_000_000


def _as_1d_floating_tensor(value: Any, name: str, *, minimum: int = 2) -> Tensor:
    tensor = torch.as_tensor(value)
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional table")
    if tensor.shape[0] < minimum:
        raise ValueError(f"{name} must contain at least two samples")
    if tensor.is_complex():
        raise ValueError(f"{name} must be real-valued")
    if not tensor.is_floating_point():
        fd = torch.float32 if tensor.device.type == "mps" else torch.float64
        tensor = tensor.to(dtype=fd)
    if not bool(torch.isfinite(tensor).all().detach().cpu().item()):
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _strict_direction(values: Tensor, name: str) -> int:
    delta = values[1:] - values[:-1]
    if bool(torch.all(delta > 0).detach().cpu().item()):
        return 1
    if bool(torch.all(delta < 0).detach().cpu().item()):
        return -1
    raise ValueError(f"{name} must be strictly monotonic")


def _validate_fits_index(values: Tensor) -> None:
    if values.numel() < 2:
        return
    delta = torch.diff(values)
    repeated = delta == 0
    monotonic = bool(torch.all(delta >= 0) or torch.all(delta <= 0))
    invalid_repeats = bool(
        repeated[0] or repeated[-1] or torch.any(repeated[:-1] & repeated[1:])
    )
    if not monotonic or invalid_repeats:
        raise ValueError(
            "FITS -TAB pixel indices must be monotonic with only isolated interior repeats"
        )


def _optional_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    number = float(value)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(number)


def _interp1d(
    query: Tensor,
    xp: Tensor,
    fp: Tensor,
    *,
    bounds: TabularBoundsMode,
    fits_limits: bool = False,
) -> Tensor:
    if bounds not in {"nan", "clamp"}:
        raise ValueError("bounds must be 'nan' or 'clamp'")

    dtype = torch.promote_types(torch.promote_types(query.dtype, xp.dtype), fp.dtype)
    device = query.device
    x = query.to(dtype=dtype)
    grid_raw = _to(xp, device=device, dtype=dtype)
    values_raw = _to(fp, device=device, dtype=dtype)
    if bool((grid_raw[0] <= grid_raw[-1]).detach().cpu().item()):
        grid = grid_raw
        values = values_raw
    else:
        grid = torch.flip(grid_raw, dims=(0,))
        values = torch.flip(values_raw, dims=(0,))

    if grid.numel() == 1:
        out = values[0].expand_as(query)
        valid = torch.isfinite(x) & ((x - grid[0]).abs() <= 0.5)
        return torch.where(valid, out, torch.nan) if bounds == "nan" else out

    lower, upper = grid[0], grid[-1]
    if fits_limits:
        lower = lower - (grid[1] - grid[0]) / 2
        upper = upper + (grid[-1] - grid[-2]) / 2
    below = x < lower
    above = x > upper
    if bounds == "clamp":
        x_eval = torch.clamp(x, min=grid[0], max=grid[-1])
    else:
        x_eval = x

    left = torch.searchsorted(grid.contiguous(), x_eval.contiguous(), right=False)
    hi = torch.clamp(left, min=1, max=grid.shape[0] - 1)
    lo = hi - 1

    x0 = grid[lo]
    x1 = grid[hi]
    y0 = values[lo]
    y1 = values[hi]
    t = (x_eval - x0) / (x1 - x0)
    out = y0 + t * (y1 - y0)
    if fits_limits:
        right = torch.searchsorted(grid.contiguous(), x_eval.contiguous(), right=True)
        out = torch.where(right - left > 1, torch.nan, out)
    if bounds == "nan":
        out = torch.where(below | above, torch.full_like(out, torch.nan), out)
    return out


@dataclass(frozen=True)
class TabularAxis:
    """One-dimensional table-driven coordinate transform.

    The forward direction maps pixel/index coordinates to world coordinates by
    piecewise-linear interpolation. The inverse maps monotonic world coordinates
    back to pixel/index coordinates with the same interpolation rule.
    """

    pixel: Any
    world: Any
    name: str | None = None
    unit: str | None = None
    bounds: TabularBoundsMode = "nan"

    def __post_init__(self) -> None:
        self._initialize(fits_limits=False)

    def _initialize(self, *, fits_limits: bool) -> None:
        minimum = 1 if fits_limits else 2
        pixel = _as_1d_floating_tensor(self.pixel, "pixel", minimum=minimum)
        world = _as_1d_floating_tensor(self.world, "world", minimum=minimum).to(
            device=pixel.device
        )
        if pixel.shape != world.shape:
            raise ValueError("pixel and world tables must have the same shape")
        if self.bounds not in {"nan", "clamp"}:
            raise ValueError("bounds must be 'nan' or 'clamp'")
        if fits_limits:
            _validate_fits_index(pixel)
        else:
            _strict_direction(pixel, "pixel")
        object.__setattr__(self, "pixel", pixel)
        object.__setattr__(self, "world", world)
        object.__setattr__(self, "_world_direction", None)
        object.__setattr__(self, "_fits_limits", fits_limits)

    @property
    def world_direction(self) -> int:
        """Return ``1`` for increasing world values, ``-1`` for decreasing."""
        cached = getattr(self, "_world_direction", None)
        if cached is None:
            cached = _strict_direction(self.world, "world")
            object.__setattr__(self, "_world_direction", cached)
        return cached

    def to(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "TabularAxis":
        """Return a copy with tables moved to ``device`` and/or ``dtype``."""
        pixel = _to(self.pixel, device=device, dtype=dtype)
        world = _to(self.world, device=device, dtype=dtype)
        return type(self)(
            pixel, world, name=self.name, unit=self.unit, bounds=self.bounds
        )

    def pixel_to_world(
        self, pixel: Any, *, bounds: TabularBoundsMode | None = None
    ) -> Tensor:
        """Interpolate world coordinates from pixel/index coordinates."""
        query = torch.as_tensor(pixel)
        if not query.is_floating_point():
            query = query.to(dtype=self.pixel.dtype)
        return _interp1d(
            query,
            self.pixel,
            self.world,
            bounds=bounds or self.bounds,
            fits_limits=getattr(self, "_fits_limits", False),
        )

    def world_to_pixel(
        self, world: Any, *, bounds: TabularBoundsMode | None = None
    ) -> Tensor:
        """Interpolate pixel/index coordinates from monotonic world coordinates."""
        query = torch.as_tensor(world)
        if not query.is_floating_point():
            query = query.to(dtype=self.world.dtype)
        if self.world_direction > 0:
            xp = self.world
            fp = self.pixel
        else:
            xp = torch.flip(self.world, dims=(0,))
            fp = torch.flip(self.pixel, dims=(0,))
        return _interp1d(
            query,
            xp,
            fp,
            bounds=bounds or self.bounds,
            fits_limits=getattr(self, "_fits_limits", False),
        )


class _FitsTabularAxis(TabularAxis):
    def __post_init__(self) -> None:
        self._initialize(fits_limits=True)
        pixel_delta = torch.diff(self.pixel)
        world_delta = torch.diff(self.world)
        monotonic_world = bool(torch.all(world_delta > 0) or torch.all(world_delta < 0))
        unique_pixel = bool(torch.all(pixel_delta != 0))
        object.__setattr__(
            self,
            "_direct_inverse",
            monotonic_world and unique_pixel and self.pixel.numel() > 1,
        )

    def world_to_pixel(
        self, world: Any, *, bounds: TabularBoundsMode | None = None
    ) -> Tensor:
        # Reversed interpolation is valid only when both axes are strict.
        bounds_mode = bounds or self.bounds
        if bounds_mode not in {"nan", "clamp"}:
            raise ValueError("bounds must be 'nan' or 'clamp'")
        if getattr(self, "_direct_inverse"):
            return super().world_to_pixel(world, bounds=bounds)
        query = torch.as_tensor(world)
        dtype = torch.promote_types(
            query.dtype, torch.promote_types(self.pixel.dtype, self.world.dtype)
        )
        query = query.to(dtype=dtype)
        pixel = self.pixel.to(query)
        coord = self.world.to(query)
        if bounds_mode == "clamp":
            query = query.clamp(min=coord.min(), max=coord.max())
        if pixel.numel() == 1:
            return torch.where(query == coord[0], pixel[0], torch.nan)
        return _invert_piecewise_fits_axis(query, pixel, coord)


def _invert_piecewise_fits_axis(query: Tensor, pixel: Tensor, coord: Tensor) -> Tensor:
    """Invert non-monotonic/discontinuous table segments with bounded workspace."""
    pixel_step, coord_step = torch.diff(pixel), torch.diff(coord)
    lower, upper = torch.zeros_like(coord_step), torch.ones_like(coord_step)
    lower[0], upper[-1] = -0.5, 1.5
    result = []
    repeated = pixel_step == 0
    left_repeated = torch.cat((repeated.new_zeros(1), repeated[:-1]))
    right_repeated = torch.cat((repeated[1:], repeated.new_zeros(1)))
    safe_coord_step = torch.where(coord_step == 0, 1, coord_step)
    block = max(1, _MAX_PAIRWISE_ENTRIES // coord_step.numel())
    for samples in query.reshape(-1).split(block):
        fraction = (samples[:, None] - coord[:-1]) / safe_coord_step
        valid = (
            (pixel_step != 0)
            & (coord_step != 0)
            & (fraction >= lower)
            & (fraction <= upper)
        )
        candidates = torch.where(
            fraction == 1, pixel[1:], pixel[:-1] + fraction * pixel_step
        )
        # An exact lookup index on a discontinuity has no defined forward value.
        at_jump = (left_repeated & (fraction == 0)) | (right_repeated & (fraction == 1))
        valid &= ~at_jump
        flat_match = (
            (coord_step == 0) & (pixel_step != 0) & (samples[:, None] == coord[:-1])
        ).any(dim=-1)
        min_pixel = torch.where(valid, candidates, torch.inf).amin(dim=-1)
        max_pixel = torch.where(valid, candidates, -torch.inf).amax(dim=-1)
        unique = torch.isfinite(min_pixel) & (min_pixel == max_pixel) & ~flat_match
        result.append(torch.where(unique, min_pixel, torch.nan))
    return torch.cat(result).reshape_as(query)


@dataclass(frozen=True)
class TabularLookupWCS:
    """Separable multi-axis table-driven WCS transform.

    This is the torch-native execution primitive for independent lookup axes and
    separable multidimensional FITS ``-TAB`` coordinate arrays. Arbitrary coupled
    table-coordinate interpolation needs a separate multi-axis substrate.
    """

    axes: tuple[TabularAxis, ...]

    def __init__(self, axes: Any) -> None:
        axis_tuple = tuple(axes)
        if len(axis_tuple) == 0:
            raise ValueError("at least one tabular axis is required")
        if not all(isinstance(axis, TabularAxis) for axis in axis_tuple):
            raise TypeError("axes must contain only TabularAxis instances")
        object.__setattr__(self, "axes", axis_tuple)

    @property
    def pixel_n_dim(self) -> int:
        return len(self.axes)

    @property
    def world_n_dim(self) -> int:
        return len(self.axes)

    def to(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "TabularLookupWCS":
        return TabularLookupWCS(
            _to(axis, device=device, dtype=dtype) for axis in self.axes
        )

    def pixel_to_world(
        self, pixels: Any, *, bounds: TabularBoundsMode | None = None
    ) -> Tensor:
        pts = torch.as_tensor(pixels)
        if pts.shape[-1] != len(self.axes):
            raise ValueError(f"pixels last dimension must be {len(self.axes)}")
        values = [
            axis.pixel_to_world(pts[..., index], bounds=bounds)
            for index, axis in enumerate(self.axes)
        ]
        return torch.stack(values, dim=-1)

    def world_to_pixel(
        self, world: Any, *, bounds: TabularBoundsMode | None = None
    ) -> Tensor:
        pts = torch.as_tensor(world)
        if pts.shape[-1] != len(self.axes):
            raise ValueError(f"world last dimension must be {len(self.axes)}")
        values = [
            axis.world_to_pixel(pts[..., index], bounds=bounds)
            for index, axis in enumerate(self.axes)
        ]
        return torch.stack(values, dim=-1)


@dataclass(frozen=True)
class CoupledTabularLookupWCS:
    """Coupled multidimensional table lookup with multilinear interpolation.

    ``pixel_axes`` define the table-grid coordinates for each pixel dimension.
    ``world`` has shape ``(*grid_shape, world_n_dim)``. The forward transform is
    differentiable with respect to query coordinates inside each grid cell.
    Inverse lookup is unique only when ``world_n_dim >= pixel_n_dim`` and the
    query lies on the interpolated manifold. Underdetermined tables
    (``world_n_dim < pixel_n_dim``) return a nearest-seed Gauss–Newton
    particular solution (minimum-norm step); it is not the unique inverse.
    """

    pixel_axes: tuple[Tensor, ...]
    world: Tensor
    names: tuple[str | None, ...]
    units: tuple[str | None, ...]
    bounds: TabularBoundsMode = "nan"

    def __init__(
        self,
        pixel_axes: Any,
        world: Any,
        *,
        names: Any = None,
        units: Any = None,
        bounds: TabularBoundsMode = "nan",
    ) -> None:
        axis_tuple = tuple(
            _as_1d_floating_tensor(axis, f"pixel_axes[{index}]")
            for index, axis in enumerate(pixel_axes)
        )
        if len(axis_tuple) == 0:
            raise ValueError("at least one pixel axis is required")
        if bounds not in {"nan", "clamp"}:
            raise ValueError("bounds must be 'nan' or 'clamp'")
        for index, axis in enumerate(axis_tuple):
            self._validate_pixel_axis(axis, index)

        device = axis_tuple[0].device
        world_raw = torch.as_tensor(world)
        if world_raw.is_complex():
            raise ValueError("world grid must be real-valued")
        default_float = torch.float32 if device.type == "mps" else torch.float64
        dtype = world_raw.dtype if world_raw.is_floating_point() else default_float
        for axis in axis_tuple:
            dtype = torch.promote_types(dtype, axis.dtype)
        if device.type == "mps" and dtype == torch.float64:
            dtype = torch.float32
        axes = [_to(axis, device=device, dtype=dtype) for axis in axis_tuple]
        world_t = _to(world_raw, device=device, dtype=dtype)
        if world_t.ndim == len(axes):
            world_t = world_t.unsqueeze(-1)
        if world_t.ndim != len(axes) + 1:
            raise ValueError(
                "world must have shape (*grid_shape, world_n_dim) or grid_shape"
            )
        grid_shape = tuple(axis.shape[0] for axis in axes)
        if tuple(world_t.shape[:-1]) != grid_shape:
            raise ValueError(
                f"world grid shape {tuple(world_t.shape[:-1])} does not match "
                f"pixel axes {grid_shape}"
            )
        if world_t.shape[-1] < 1:
            raise ValueError("world_n_dim must be at least one")
        if not bool(torch.isfinite(world_t).all().detach().cpu().item()):
            raise ValueError("world grid must contain only finite values")

        for index, axis in enumerate(axes):
            if not bool((axis[0] <= axis[-1]).detach().cpu().item()):
                axes[index] = torch.flip(axis, dims=(0,))
                world_t = torch.flip(world_t, dims=(index,))

        world_n_dim = int(world_t.shape[-1])
        name_tuple = tuple(names) if names is not None else (None,) * world_n_dim
        unit_tuple = tuple(units) if units is not None else (None,) * world_n_dim
        if len(name_tuple) != world_n_dim:
            raise ValueError("names length must match world_n_dim")
        if len(unit_tuple) != world_n_dim:
            raise ValueError("units length must match world_n_dim")

        object.__setattr__(self, "pixel_axes", tuple(axes))
        object.__setattr__(self, "world", world_t)
        object.__setattr__(self, "names", name_tuple)
        object.__setattr__(self, "units", unit_tuple)
        object.__setattr__(self, "bounds", bounds)

    def _validate_pixel_axis(self, axis: Tensor, index: int) -> None:
        _strict_direction(axis, f"pixel_axes[{index}]")

    @property
    def pixel_n_dim(self) -> int:
        return len(self.pixel_axes)

    @property
    def world_n_dim(self) -> int:
        return int(self.world.shape[-1])

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return tuple(int(axis.shape[0]) for axis in self.pixel_axes)

    def to(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "CoupledTabularLookupWCS":
        return type(self)(
            tuple(_to(axis, device=device, dtype=dtype) for axis in self.pixel_axes),
            _to(self.world, device=device, dtype=dtype),
            names=self.names,
            units=self.units,
            bounds=self.bounds,
        )

    def pixel_to_world(
        self, pixels: Any, *, bounds: TabularBoundsMode | None = None
    ) -> Tensor:
        pts = torch.as_tensor(pixels)
        if pts.shape[-1] != len(self.pixel_axes):
            raise ValueError(f"pixels last dimension must be {len(self.pixel_axes)}")
        bounds_mode = bounds or self.bounds
        if bounds_mode not in {"nan", "clamp"}:
            raise ValueError("bounds must be 'nan' or 'clamp'")

        dtype = self.world.dtype if pts.is_floating_point() else torch.float64
        if pts.is_floating_point():
            dtype = torch.promote_types(pts.dtype, self.world.dtype)
        device = pts.device
        query = pts.to(dtype=dtype)
        axes = tuple(_to(axis, device=device, dtype=dtype) for axis in self.pixel_axes)
        values = _to(self.world, device=device, dtype=dtype)
        return _interp_multilinear(
            query,
            axes,
            values,
            bounds=bounds_mode,
            discontinuous=getattr(self, "_has_discontinuities", False),
        )

    def world_to_pixel(
        self,
        world: Any,
        *,
        bounds: TabularBoundsMode | None = None,
        max_iter: int = 20,
        tol: float = 1.0e-10,
    ) -> Tensor:
        pixels, _ = self._invert(world, bounds=bounds, max_iter=max_iter, tol=tol)
        return pixels

    def _invert(
        self,
        world: Any,
        *,
        bounds: TabularBoundsMode | None,
        max_iter: int,
        tol: float,
        domain: CoupledTabularLookupWCS | None = None,
    ) -> tuple[Tensor, Tensor]:
        pts = torch.as_tensor(world)
        if pts.shape[-1] != self.world_n_dim:
            raise ValueError(f"world last dimension must be {self.world_n_dim}")
        bounds_mode = bounds or self.bounds
        if bounds_mode not in {"nan", "clamp"}:
            raise ValueError("bounds must be 'nan' or 'clamp'")

        query_shape = tuple(pts.shape[:-1])
        dtype = self.world.dtype if pts.is_floating_point() else torch.float64
        if pts.is_floating_point():
            dtype = torch.promote_types(pts.dtype, self.world.dtype)
        device = pts.device
        target = pts.to(dtype=dtype).reshape(-1, self.world_n_dim)
        axes = tuple(_to(axis, device=device, dtype=dtype) for axis in self.pixel_axes)
        ambiguous = torch.zeros(target.shape[0], dtype=torch.bool, device=device)
        if target.shape[0] == 0:
            return torch.empty(
                (*query_shape, self.pixel_n_dim), dtype=dtype, device=device
            ), ambiguous.reshape(query_shape)

        use_global_2d = self.pixel_n_dim == 2 and self.world_n_dim >= 2
        if use_global_2d:
            out = _solve_coupled_tabular_2d_global_batch(
                self,
                target,
                axes,
                ambiguous,
                max_iter=max_iter,
                tol=tol,
                domain=domain,
            )
        else:
            world_grid = _to(self.world, device=device, dtype=dtype)
            flat_world = world_grid.reshape(-1, self.world_n_dim)
            flat_axes = _flat_grid_pixel_coordinates(axes)
            nearest = _nearest_grid_indices(target, flat_world)
            initial = flat_axes.index_select(0, nearest)
            solved = [
                _solve_coupled_tabular_point(
                    self,
                    target[row_index],
                    initial[row_index],
                    axes,
                    max_iter=max_iter,
                    tol=tol,
                    lower_bounds=None,
                    upper_bounds=None,
                )
                for row_index in range(target.shape[0])
            ]
            out = torch.stack(solved, dim=0)
        return out.reshape(*query_shape, self.pixel_n_dim), ambiguous.reshape(
            query_shape
        )


class _FitsCoupledTabularLookupWCS(CoupledTabularLookupWCS):
    """FITS -TAB lookup with optional jumps at repeated indexing values."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        cuts = tuple(
            (torch.nonzero(torch.diff(axis) == 0, as_tuple=True)[0] + 1).tolist()
            for axis in self.pixel_axes
        )
        has_discontinuities = any(cuts)
        regions = []
        if has_discontinuities:
            slices = []
            for axis, breaks in zip(self.pixel_axes, cuts):
                ends = [0, *breaks, axis.numel()]
                slices.append(
                    tuple(slice(start, end) for start, end in zip(ends, ends[1:]))
                )
            # Each disjoint region is strictly monotonic in index space and
            # reuses a view of the full coordinate cell.
            for region in product(*slices):
                regions.append(
                    CoupledTabularLookupWCS(
                        tuple(
                            axis[span] for axis, span in zip(self.pixel_axes, region)
                        ),
                        self.world[region],
                        bounds=self.bounds,
                    )
                )
        object.__setattr__(self, "_has_discontinuities", has_discontinuities)
        object.__setattr__(self, "_continuous_regions", tuple(regions))

    def _validate_pixel_axis(self, axis: Tensor, index: int) -> None:
        _validate_fits_index(axis)

    def world_to_pixel(
        self,
        world: Any,
        *,
        bounds: TabularBoundsMode | None = None,
        max_iter: int = 20,
        tol: float = 1.0e-10,
    ) -> Tensor:
        regions: tuple[CoupledTabularLookupWCS, ...] = getattr(
            self, "_continuous_regions"
        )
        if not regions:
            return super().world_to_pixel(
                world, bounds=bounds, max_iter=max_iter, tol=tol
            )

        result = count = None
        for region in regions:
            candidate, ambiguous = region._invert(
                world, bounds=bounds, max_iter=max_iter, tol=tol, domain=self
            )
            # A region's boundary is included in its strict lookup, but the
            # entire FITS transform is undefined at a repeated index.
            valid = torch.isfinite(self.pixel_to_world(candidate)).all(dim=-1)
            hits = valid.to(torch.int64) + 2 * ambiguous
            if result is None:
                count = hits
                result = candidate
            else:
                assert count is not None
                count = count + hits
                result = torch.where(valid.unsqueeze(-1), candidate, result)
        assert result is not None and count is not None
        return torch.where((count == 1).unsqueeze(-1), result, torch.nan)


def _flat_grid_pixel_coordinates(axes: tuple[Tensor, ...]) -> Tensor:
    meshes = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([mesh.reshape(-1) for mesh in meshes], dim=-1)


def _nearest_grid_indices(
    target: Tensor,
    flat_world: Tensor,
    *,
    max_pairs: int | None = None,
) -> Tensor:
    if max_pairs is None:
        max_pairs = _MAX_PAIRWISE_ENTRIES
    n_points = int(target.shape[0])
    n_grid = int(flat_world.shape[0])
    n_dimensions = max(1, int(target.shape[1]))
    nearest = torch.empty(n_points, dtype=torch.int64, device=target.device)
    target_chunk_size = min(n_points, max(1, max_pairs // n_dimensions))
    for target_start in range(0, n_points, target_chunk_size):
        target_chunk = target[target_start : target_start + target_chunk_size]
        grid_chunk_size = max(
            1, max_pairs // (int(target_chunk.shape[0]) * n_dimensions)
        )
        best_distance = torch.full(
            (target_chunk.shape[0],),
            torch.inf,
            dtype=target.dtype,
            device=target.device,
        )
        best_index = torch.zeros(
            target_chunk.shape[0], dtype=torch.int64, device=target.device
        )
        for grid_start in range(0, n_grid, grid_chunk_size):
            grid_chunk = flat_world[grid_start : grid_start + grid_chunk_size]
            distances = torch.sum(
                (target_chunk[:, None, :] - grid_chunk[None, :, :]) ** 2, dim=-1
            )
            chunk_distance, chunk_index = torch.min(distances, dim=-1)
            improve = chunk_distance < best_distance
            best_distance = torch.where(improve, chunk_distance, best_distance)
            best_index = torch.where(improve, chunk_index + grid_start, best_index)
        nearest[target_start : target_start + target_chunk.shape[0]] = best_index
    return nearest


def _solve_coupled_tabular_point(
    lookup: CoupledTabularLookupWCS,
    target: Tensor,
    initial: Tensor,
    axes: tuple[Tensor, ...],
    *,
    max_iter: int,
    tol: float,
    lower_bounds: Tensor | None,
    upper_bounds: Tensor | None,
) -> Tensor:
    current = initial.clone()
    if lower_bounds is None:
        lower = _to(
            torch.stack([axis[0] for axis in axes]),
            device=target.device,
            dtype=target.dtype,
        )
    else:
        lower = _to(lower_bounds, device=target.device, dtype=target.dtype)
    if upper_bounds is None:
        upper = _to(
            torch.stack([axis[-1] for axis in axes]),
            device=target.device,
            dtype=target.dtype,
        )
    else:
        upper = _to(upper_bounds, device=target.device, dtype=target.dtype)
    eps = _to(
        torch.stack(
            [
                torch.clamp((axis[-1] - axis[0]).abs() * 1.0e-6, min=1.0e-8)
                for axis in axes
            ]
        ),
        device=target.device,
        dtype=target.dtype,
    )
    for _ in range(max_iter):
        value = lookup.pixel_to_world(current.unsqueeze(0), bounds="clamp")[0].to(
            dtype=target.dtype
        )
        residual = value - target
        if not bool(torch.isfinite(residual).all().detach().cpu().item()):
            break
        if float(torch.linalg.vector_norm(residual).detach().cpu().item()) <= tol:
            return current
        columns = []
        for axis_index in range(len(axes)):
            perturbed = current.clone()
            step = eps[axis_index]
            if bool(
                (current[axis_index] + step > axes[axis_index][-1])
                .detach()
                .cpu()
                .item()
            ):
                step = -step
            perturbed[axis_index] = perturbed[axis_index] + step
            pvalue = lookup.pixel_to_world(perturbed.unsqueeze(0), bounds="clamp")[
                0
            ].to(dtype=target.dtype)
            columns.append((pvalue - value) / step)
        jac = torch.stack(columns, dim=-1)
        try:
            if jac.shape[0] == jac.shape[1]:
                step = torch.linalg.solve(jac, residual)
            else:
                step = torch.linalg.lstsq(jac, residual.unsqueeze(-1)).solution.squeeze(
                    -1
                )
        except RuntimeError:
            break
        if not bool(torch.isfinite(step).all().detach().cpu().item()):
            break
        current = current - step
        current = torch.minimum(torch.maximum(current, lower), upper)
    return torch.full_like(current, torch.nan)


def _solve_coupled_tabular_point_2d_global(
    lookup: CoupledTabularLookupWCS,
    target: Tensor,
    axes: tuple[Tensor, ...],
    *,
    max_iter: int,
    tol: float,
    domain: CoupledTabularLookupWCS | None,
) -> tuple[Tensor, bool]:
    x_axis, y_axis = axes
    world = _to(lookup.world, device=target.device, dtype=target.dtype)
    dtype_tol = torch.finfo(target.dtype).eps * 8
    axis_tol = _to(
        torch.stack(
            [
                torch.clamp(
                    (x_axis[-1] - x_axis[0]).abs() * max(1.0e-9, dtype_tol),
                    min=max(1.0e-10, dtype_tol),
                ),
                torch.clamp(
                    (y_axis[-1] - y_axis[0]).abs() * max(1.0e-9, dtype_tol),
                    min=max(1.0e-10, dtype_tol),
                ),
            ]
        ),
        device=target.device,
        dtype=target.dtype,
    )
    world_tol = _as_tensor(tol, device=target.device, dtype=target.dtype)
    solutions: list[Tensor] = []

    for x_index in range(x_axis.shape[0] - 1):
        for y_index in range(y_axis.shape[0] - 1):
            corners = world[
                x_index : x_index + 2,
                y_index : y_index + 2,
                :,
            ].reshape(-1, lookup.world_n_dim)
            if bool(
                torch.any(target < corners.amin(dim=0) - world_tol)
                .detach()
                .cpu()
                .item()
            ):
                continue
            if bool(
                torch.any(target > corners.amax(dim=0) + world_tol)
                .detach()
                .cpu()
                .item()
            ):
                continue

            lower = _to(
                torch.stack((x_axis[x_index], y_axis[y_index])),
                device=target.device,
                dtype=target.dtype,
            )
            upper = _to(
                torch.stack((x_axis[x_index + 1], y_axis[y_index + 1])),
                device=target.device,
                dtype=target.dtype,
            )
            initial = (lower + upper) * 0.5
            candidate = _solve_coupled_tabular_point(
                lookup,
                target,
                initial,
                axes,
                max_iter=max_iter,
                tol=tol,
                lower_bounds=lower,
                upper_bounds=upper,
            )
            if not bool(torch.isfinite(candidate).all().detach().cpu().item()):
                continue
            if bool(
                torch.any(candidate < lower - axis_tol).detach().cpu().item()
            ) or bool(torch.any(candidate > upper + axis_tol).detach().cpu().item()):
                continue
            residual = (
                lookup.pixel_to_world(candidate.unsqueeze(0), bounds="clamp")[0].to(
                    dtype=target.dtype
                )
                - target
            )
            if float(torch.linalg.vector_norm(residual).detach().cpu().item()) > tol:
                continue
            if domain is not None and not bool(
                torch.isfinite(domain.pixel_to_world(candidate)).all()
            ):
                continue
            duplicate = False
            for solution in solutions:
                if bool(
                    torch.all(torch.abs(solution - candidate) <= axis_tol)
                    .detach()
                    .cpu()
                    .item()
                ):
                    duplicate = True
                    break
            if not duplicate:
                solutions.append(candidate)
                if len(solutions) > 1:
                    return torch.full(
                        (lookup.pixel_n_dim,),
                        torch.nan,
                        dtype=target.dtype,
                        device=target.device,
                    ), True

    if len(solutions) == 1:
        return solutions[0], False
    return torch.full(
        (lookup.pixel_n_dim,),
        torch.nan,
        dtype=target.dtype,
        device=target.device,
    ), False


def _newton_coupled_tabular_batch(
    lookup: CoupledTabularLookupWCS,
    target: Tensor,
    initial: Tensor,
    axes: tuple[Tensor, ...],
    lower: Tensor,
    upper: Tensor,
    *,
    max_iter: int,
    tol: float,
) -> Tensor:
    """Gauss–Newton for N independent seeds. ``target`` is ``[N, W]``."""
    current = initial.clone()
    n_points = int(current.shape[0])
    if n_points == 0:
        return current
    eps = _to(
        torch.stack(
            [
                torch.clamp((axis[-1] - axis[0]).abs() * 1.0e-6, min=1.0e-8)
                for axis in axes
            ]
        ),
        device=target.device,
        dtype=target.dtype,
    )
    converged = torch.zeros(n_points, dtype=torch.bool, device=target.device)
    for _ in range(max_iter):
        value = lookup.pixel_to_world(current, bounds="clamp").to(dtype=target.dtype)
        residual = value - target
        finite = torch.isfinite(residual).all(dim=-1)
        residual_norm = torch.linalg.vector_norm(residual, dim=-1)
        converged = converged | (finite & (residual_norm <= tol))
        active = (~converged) & finite
        if not bool(active.any()):
            break
        columns = []
        for axis_index, axis in enumerate(axes):
            step = torch.where(
                current[:, axis_index] + eps[axis_index] > axis[-1],
                -eps[axis_index],
                eps[axis_index],
            )
            perturbed = current.clone()
            perturbed[:, axis_index] = perturbed[:, axis_index] + step
            pvalue = lookup.pixel_to_world(perturbed, bounds="clamp").to(
                dtype=target.dtype
            )
            columns.append((pvalue - value) / step.unsqueeze(-1))
        jac = torch.stack(columns, dim=-1)
        delta = torch.linalg.lstsq(jac, residual.unsqueeze(-1)).solution.squeeze(-1)
        delta = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta))
        updated = torch.minimum(torch.maximum(current - delta, lower), upper)
        current = torch.where(active.unsqueeze(-1), updated, current)
    value = lookup.pixel_to_world(current, bounds="clamp").to(dtype=target.dtype)
    residual = value - target
    ok = (
        torch.isfinite(current).all(dim=-1)
        & torch.isfinite(residual).all(dim=-1)
        & (torch.linalg.vector_norm(residual, dim=-1) <= tol)
    )
    return torch.where(ok.unsqueeze(-1), current, torch.full_like(current, torch.nan))


def _solve_coupled_tabular_partial(
    lookup: CoupledTabularLookupWCS,
    pixel: Tensor,
    world: Tensor,
    pixel_known: Tensor,
    world_known: Tensor,
    *,
    max_iter: int = 20,
    tol: float = 1.0e-10,
) -> tuple[Tensor, Tensor]:
    """Solve leftover mixed coupled rows; freeze known pixels, match known world."""
    axes = lookup.pixel_axes
    current = _to(pixel, dtype=world.dtype, device=world.device).clone()
    freeze = _to(pixel_known, dtype=torch.bool, device=world.device)
    known_w = _to(world_known, dtype=torch.bool, device=world.device)
    for axis_index, axis in enumerate(axes):
        if not bool(freeze[axis_index]):
            current[axis_index] = 0.5 * (axis[0] + axis[-1])
    lower = _to(
        torch.stack(
            [pixel[i] if bool(freeze[i]) else axis[0] for i, axis in enumerate(axes)]
        ),
        device=world.device,
        dtype=world.dtype,
    )
    upper = _to(
        torch.stack(
            [pixel[i] if bool(freeze[i]) else axis[-1] for i, axis in enumerate(axes)]
        ),
        device=world.device,
        dtype=world.dtype,
    )
    if not bool(known_w.any()) or not bool((~freeze).any()):
        got = lookup.pixel_to_world(current.unsqueeze(0), bounds="clamp")[0]
        return current, got
    free_idx = (~freeze).nonzero(as_tuple=False).reshape(-1)
    known_idx = known_w.nonzero(as_tuple=False).reshape(-1)
    eps = _to(
        torch.stack(
            [
                torch.clamp((axis[-1] - axis[0]).abs() * 1.0e-6, min=1.0e-8)
                for axis in axes
            ]
        ),
        device=world.device,
        dtype=world.dtype,
    )
    for _ in range(max_iter):
        value = lookup.pixel_to_world(current.unsqueeze(0), bounds="clamp")[0]
        residual = torch.where(known_w, value - world, torch.zeros_like(value))
        if float(torch.linalg.vector_norm(residual)) <= tol:
            break
        columns = []
        for axis_index in free_idx.tolist():
            axis = axes[axis_index]
            step = (
                -eps[axis_index]
                if current[axis_index] + eps[axis_index] > axis[-1]
                else eps[axis_index]
            )
            perturbed = current.clone()
            perturbed[axis_index] = perturbed[axis_index] + step
            pvalue = lookup.pixel_to_world(perturbed.unsqueeze(0), bounds="clamp")[0]
            columns.append((pvalue - value) / step)
        # Frozen axes as zero columns make jac rank-deficient; OpenBLAS lstsq
        # can return a zero step and leave the midpoint seed (Linux CI: 5 px).
        jac = torch.stack(columns, dim=-1).index_select(0, known_idx)
        rhs = residual.index_select(0, known_idx)
        delta_free = torch.linalg.lstsq(jac, rhs.unsqueeze(-1)).solution.reshape(-1)
        delta = torch.zeros_like(current)
        delta[free_idx] = delta_free.to(dtype=current.dtype)
        delta = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta))
        current = torch.minimum(torch.maximum(current - delta, lower), upper)
    got = lookup.pixel_to_world(current.unsqueeze(0), bounds="clamp")[0]
    return current, got


def _point_in_convex_quad_2d(
    point: Tensor,
    c00: Tensor,
    c10: Tensor,
    c11: Tensor,
    c01: Tensor,
    *,
    tol: Tensor,
) -> Tensor:
    """True when ``point`` is inside the convex quad ``c00-c10-c11-c01``."""

    def _cross(origin: Tensor, dest: Tensor) -> Tensor:
        edge = dest - origin
        delta = point - origin
        return edge[..., 0] * delta[..., 1] - edge[..., 1] * delta[..., 0]

    s0 = _cross(c00, c10)
    s1 = _cross(c10, c11)
    s2 = _cross(c11, c01)
    s3 = _cross(c01, c00)
    nonneg = (s0 >= -tol) & (s1 >= -tol) & (s2 >= -tol) & (s3 >= -tol)
    nonpos = (s0 <= tol) & (s1 <= tol) & (s2 <= tol) & (s3 <= tol)
    return nonneg | nonpos


def _solve_coupled_tabular_2d_global_batch(
    lookup: CoupledTabularLookupWCS,
    target: Tensor,
    axes: tuple[Tensor, ...],
    ambiguous: Tensor,
    *,
    max_iter: int,
    tol: float,
    domain: CoupledTabularLookupWCS | None,
) -> Tensor:
    """Unique-cell 2-D inverse for a batch of world samples."""
    x_axis, y_axis = axes
    n_points = int(target.shape[0])
    out = torch.full(
        (n_points, lookup.pixel_n_dim),
        torch.nan,
        dtype=target.dtype,
        device=target.device,
    )
    if n_points == 0:
        return out

    world = _to(lookup.world, device=target.device, dtype=target.dtype)
    world_tol = _as_tensor(tol, device=target.device, dtype=target.dtype)
    nx = int(x_axis.shape[0] - 1)
    ny = int(y_axis.shape[0] - 1)
    n_cells = nx * ny
    cell_corners: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
    cell_lo: Tensor | None = None
    cell_hi: Tensor | None = None
    if lookup.world_n_dim == 2:
        cell_corners = (
            world[:-1, :-1].reshape(n_cells, 2),
            world[1:, :-1].reshape(n_cells, 2),
            world[1:, 1:].reshape(n_cells, 2),
            world[:-1, 1:].reshape(n_cells, 2),
        )
    else:
        corners = torch.stack(
            (
                world[:-1, :-1],
                world[1:, :-1],
                world[:-1, 1:],
                world[1:, 1:],
            ),
            dim=0,
        )
        cell_lo = corners.amin(dim=0).reshape(n_cells, lookup.world_n_dim)
        cell_hi = corners.amax(dim=0).reshape(n_cells, lookup.world_n_dim)

    candidate_count = torch.zeros(n_points, dtype=torch.int64, device=target.device)
    candidate_index = torch.zeros(n_points, dtype=torch.int64, device=target.device)
    max_pairs = _MAX_PAIRWISE_ENTRIES
    n_dimensions = max(1, lookup.world_n_dim)
    target_chunk_size = min(n_points, max(1, max_pairs // n_dimensions))
    for target_start in range(0, n_points, target_chunk_size):
        target_chunk = target[target_start : target_start + target_chunk_size]
        count_chunk = candidate_count[
            target_start : target_start + target_chunk.shape[0]
        ]
        index_chunk = candidate_index[
            target_start : target_start + target_chunk.shape[0]
        ]
        cell_chunk_size = max(
            1, max_pairs // (int(target_chunk.shape[0]) * n_dimensions)
        )
        for cell_start in range(0, n_cells, cell_chunk_size):
            cell_stop = min(cell_start + cell_chunk_size, n_cells)
            if lookup.world_n_dim == 2:
                assert cell_corners is not None
                c00, c10, c11, c01 = (
                    corner[cell_start:cell_stop] for corner in cell_corners
                )
                in_cell = _point_in_convex_quad_2d(
                    target_chunk[:, None, :],
                    c00,
                    c10,
                    c11,
                    c01,
                    tol=world_tol,
                )
            else:
                assert cell_lo is not None
                assert cell_hi is not None
                in_cell = (
                    target_chunk[:, None, :] + world_tol
                    >= cell_lo[None, cell_start:cell_stop, :]
                ) & (
                    target_chunk[:, None, :] - world_tol
                    <= cell_hi[None, cell_start:cell_stop, :]
                )
                in_cell = in_cell.all(dim=-1)
            local_count = in_cell.sum(dim=-1)
            first = in_cell.to(dtype=torch.int64).argmax(dim=-1) + cell_start
            take_first = (count_chunk == 0) & (local_count > 0)
            index_chunk = torch.where(take_first, first, index_chunk)
            count_chunk = count_chunk + local_count
        candidate_count[target_start : target_start + target_chunk.shape[0]] = (
            count_chunk
        )
        candidate_index[target_start : target_start + target_chunk.shape[0]] = (
            index_chunk
        )

    unique = candidate_count == 1
    unique_idx = torch.nonzero(unique, as_tuple=False).reshape(-1)
    if unique_idx.numel() > 0:
        cell_index = candidate_index[unique_idx]
        ix = torch.div(cell_index, ny, rounding_mode="floor")
        iy = cell_index - ix * ny
        lower = torch.stack((x_axis[ix], y_axis[iy]), dim=-1)
        upper = torch.stack((x_axis[ix + 1], y_axis[iy + 1]), dim=-1)
        unique_target = target.index_select(0, unique_idx)
        solved = _newton_coupled_tabular_batch(
            lookup,
            unique_target,
            (lower + upper) * 0.5,
            axes,
            lower,
            upper,
            max_iter=max_iter,
            tol=tol,
        )
        dtype_tol = torch.finfo(target.dtype).eps * 8
        axis_tol = _to(
            torch.stack(
                [
                    torch.clamp(
                        (x_axis[-1] - x_axis[0]).abs() * max(1.0e-9, dtype_tol),
                        min=max(1.0e-10, dtype_tol),
                    ),
                    torch.clamp(
                        (y_axis[-1] - y_axis[0]).abs() * max(1.0e-9, dtype_tol),
                        min=max(1.0e-10, dtype_tol),
                    ),
                ]
            ),
            device=target.device,
            dtype=target.dtype,
        )
        in_bounds = torch.all(solved + axis_tol >= lower, dim=-1) & torch.all(
            solved - axis_tol <= upper, dim=-1
        )
        keep = torch.isfinite(solved).all(dim=-1) & in_bounds
        out[unique_idx] = torch.where(keep.unsqueeze(-1), solved, out[unique_idx])

    fallback = ~unique
    if bool(fallback.any()):
        rows = torch.nonzero(fallback, as_tuple=False).reshape(-1)
        for row_index in rows.tolist():
            solution, multiple = _solve_coupled_tabular_point_2d_global(
                lookup,
                target[row_index],
                axes,
                max_iter=max_iter,
                tol=tol,
                domain=domain,
            )
            out[row_index] = solution
            ambiguous[row_index] = multiple
    return out


def _interp_multilinear(
    query: Tensor,
    axes: tuple[Tensor, ...],
    values: Tensor,
    *,
    bounds: TabularBoundsMode,
    discontinuous: bool = False,
) -> Tensor:
    query_shape = tuple(query.shape[:-1])
    invalid = torch.zeros(query_shape, dtype=torch.bool, device=query.device)
    at_jump = torch.zeros_like(invalid) if discontinuous else None
    lows: list[Tensor] = []
    highs: list[Tensor] = []
    weights_hi: list[Tensor] = []

    for axis_index, axis in enumerate(axes):
        q = query[..., axis_index]
        below = q < axis[0]
        above = q > axis[-1]
        invalid = invalid | below | above
        if bounds == "clamp":
            q_eval = torch.clamp(q, min=axis[0], max=axis[-1])
        else:
            q_eval = q
        left = torch.searchsorted(axis.contiguous(), q_eval.contiguous(), right=False)
        if at_jump is not None:
            right = torch.searchsorted(
                axis.contiguous(), q_eval.contiguous(), right=True
            )
            at_jump = at_jump | (right - left > 1)
        hi = torch.clamp(left, min=1, max=axis.shape[0] - 1)
        lo = hi - 1
        x0 = axis[lo]
        x1 = axis[hi]
        t = (q_eval - x0) / (x1 - x0)
        lows.append(lo)
        highs.append(hi)
        weights_hi.append(t)

    grid_shape = tuple(int(axis.shape[0]) for axis in axes)
    strides: list[int] = []
    stride = 1
    for size in reversed(grid_shape[1:]):
        stride *= size
        strides.insert(0, stride)
    strides.append(1)

    flat_values = values.reshape(-1, values.shape[-1])
    out = torch.zeros(
        (*query_shape, values.shape[-1]), dtype=values.dtype, device=values.device
    )
    n_corners = 1 << len(axes)
    for corner in range(n_corners):
        flat_index = torch.zeros(query_shape, dtype=torch.int64, device=query.device)
        weight = torch.ones(query_shape, dtype=values.dtype, device=values.device)
        for axis_index, stride_value in enumerate(strides):
            use_hi = bool((corner >> axis_index) & 1)
            idx = highs[axis_index] if use_hi else lows[axis_index]
            weight_axis = (
                weights_hi[axis_index] if use_hi else (1.0 - weights_hi[axis_index])
            )
            flat_index = flat_index + idx * stride_value
            weight = weight * _to(weight_axis, dtype=values.dtype, device=values.device)
        corner_values = flat_values.index_select(0, flat_index.reshape(-1)).reshape(
            *query_shape, values.shape[-1]
        )
        out = out + corner_values * weight.unsqueeze(-1)
    if bounds == "nan":
        out = torch.where(invalid.unsqueeze(-1), torch.full_like(out, torch.nan), out)
    if at_jump is not None:
        out = torch.where(at_jump.unsqueeze(-1), torch.nan, out)
    return out


def _tab_alt_key(name: str, key: str) -> str:
    return f"{name}{key}" if key else name


def _tab_header_get(header: Mapping[str, Any], name: str, key: str) -> Any:
    alt_name = _tab_alt_key(name, key)
    if alt_name in header:
        return header[alt_name]
    if key:
        return None
    return header.get(name)


def _tab_header_naxis(header: Mapping[str, Any], key: str) -> int:
    return max(
        int(header.get("NAXIS", 0)), int(_tab_header_get(header, "WCSAXES", key) or 0)
    )


def _tab_axis_number(header: Mapping[str, Any], axis: int, key: str) -> int | None:
    card = f"PV{axis}_3"
    value = _tab_header_get(header, card, key)
    if value is None:
        # SPHEREx publishes the axis mapping as an integer-valued PS card.
        value = _tab_header_get(header, f"PS{axis}_3", key)
    return _default_tab_axis_number(_optional_int(value, card))


def _case_insensitive_column_key(keys: Any, column: str) -> Any | None:
    target = str(column).strip().upper()
    matches = [key for key in keys if str(key).strip().upper() == target]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise KeyError(f"table column {column!r} is ambiguous by case")
    return None


def _read_mapping_column(mapping: Mapping[str, Any], column: str) -> Any:
    if column in mapping:
        return mapping[column]
    key = _case_insensitive_column_key(mapping.keys(), column)
    if key is not None:
        return mapping[key]
    raise KeyError(f"table column {column!r} not found")


def _read_table_column(table: Any, column: str) -> Any:
    if isinstance(table, Mapping):
        return _read_mapping_column(table, column)
    if hasattr(table, "data"):
        data = table.data
        if isinstance(data, Mapping):
            return _read_mapping_column(data, column)
        try:
            return data[column]
        except (KeyError, TypeError):
            pass
        names = getattr(getattr(data, "dtype", None), "names", None) or getattr(
            data, "names", None
        )
        if names:
            key = _case_insensitive_column_key(names, column)
            if key is not None:
                return data[key]
    if hasattr(table, "get_column"):
        try:
            return table.get_column(column)
        except (KeyError, TypeError, ValueError):
            pass
    if hasattr(table, "keys"):
        try:
            key = _case_insensitive_column_key(table.keys(), column)
            if key is not None:
                return table[key]
        except TypeError:
            pass
    try:
        return table[column]
    except Exception as exc:  # pragma: no cover - adapter fallback
        raise KeyError(f"table column {column!r} not found") from exc


def _header_get_int(header: Mapping[str, Any], name: str, default: int) -> int:
    value = header.get(name)
    if value is None:
        return default
    return int(value)


def _table_header(table: Any) -> Mapping[str, Any] | None:
    header = getattr(table, "header", None)
    if isinstance(header, Mapping):
        return header
    return None


def _tab_coordinate_shape(table: Any, column: str) -> tuple[int, ...] | None:
    header = _table_header(table)
    if header is None:
        return None
    for number in range(1, int(header.get("TFIELDS", 0)) + 1):
        if str(header.get(f"TTYPE{number}", "")).strip().upper() != column.upper():
            continue
        raw = header.get(f"TDIM{number}")
        if raw is None:
            return None
        dimensions = tuple(
            int(size) for size in str(raw).strip().strip("()").split(",")
        )
        if any(size < 1 for size in dimensions):
            raise ValueError(f"TDIM{number} must contain positive dimensions")
        return dimensions
    return None


def _table_matches_identity(
    table: Any,
    *,
    extname: str | None,
    extver: int | None,
    extlev: int | None,
) -> bool:
    header = _table_header(table)
    if header is None:
        return extver is None and extlev is None
    if extname is not None:
        table_extname = header.get("EXTNAME")
        if table_extname is None:
            return False
        if str(table_extname).strip().upper() != extname.strip().upper():
            return False
    if extver is not None and _header_get_int(header, "EXTVER", 1) != extver:
        return False
    if extlev is not None and _header_get_int(header, "EXTLEVEL", 1) != extlev:
        return False
    return True


def _mapping_key_matches_identity(
    key: Any,
    *,
    extname: str | None,
    extver: int | None,
    extlev: int | None,
) -> bool:
    if isinstance(key, tuple):
        if not key:
            return False
        key_name = str(key[0]).strip().upper()
        if extname is not None and key_name != extname.strip().upper():
            return False
        if int(key[1] if len(key) >= 2 else 1) != extver:
            return False
        if int(key[2] if len(key) >= 3 else 1) != extlev:
            return False
        return True
    if extname is None:
        return False
    return (
        extver == 1
        and extlev == 1
        and str(key).strip().upper() == extname.strip().upper()
    )


def _resolve_tab_table(
    tables: Any,
    extname: str | None,
    *,
    extver: int | None = None,
    extlev: int | None = None,
) -> Any:
    if extname is None or extname == "":
        if extver is not None or extlev is not None:
            raise KeyError("EXTVER/EXTLEVEL require PSi_0 table extension name")
        return tables
    target = str(extname).strip().upper()
    extver = 1 if extver is None else extver
    extlev = 1 if extlev is None else extlev
    if isinstance(tables, Mapping):
        for name, table in tables.items():
            if (
                isinstance(name, str)
                and name.strip().upper() == target
                and _table_header(table) is not None
            ):
                if _table_matches_identity(
                    table, extname=None, extver=extver, extlev=extlev
                ):
                    return table
            if not _mapping_key_matches_identity(
                name, extname=target, extver=extver, extlev=extlev
            ):
                continue
            if _table_header(table) is None or _table_matches_identity(
                table, extname=None, extver=extver, extlev=extlev
            ):
                return table
    # Check if tables supports string lookup (like HDUList)
    if hasattr(tables, "__getitem__"):
        lookup_keys = [
            (extname, extver, extlev),
            (target, extver, extlev),
            (extname, extver),
            (target, extver),
            extname,
            target,
        ]
        for key in lookup_keys:
            try:
                table = tables[key]
                if _table_matches_identity(
                    table, extname=target, extver=extver, extlev=extlev
                ):
                    return table
            except (KeyError, TypeError, ValueError, IndexError):
                pass
    # If it is a sequence/list/iterable, search for matching EXTNAME
    if hasattr(tables, "__iter__") or isinstance(tables, (list, tuple)):
        if not isinstance(tables, (str, bytes, Mapping)):
            for hdu in tables:
                if _table_header(hdu) is not None and _table_matches_identity(
                    hdu, extname=target, extver=extver, extlev=extlev
                ):
                    return hdu
    # Positional lookup: HDU-list containers (e.g. torchfits.HDUList) expose
    # integer indexing and __len__ but not __iter__, so the branch above never
    # sees them. This is the public FITS boundary for real -TAB files.
    if (
        not isinstance(tables, (str, bytes, Mapping))
        and hasattr(tables, "__len__")
        and hasattr(tables, "__getitem__")
    ):
        try:
            for index in range(len(tables)):
                candidate = tables[index]
                if _table_header(candidate) is not None and _table_matches_identity(
                    candidate, extname=target, extver=extver, extlev=extlev
                ):
                    return candidate
        except (KeyError, TypeError, ValueError, IndexError):
            pass
    detail = f"table extension {extname!r}"
    detail += f" EXTVER={extver} EXTLEVEL={extlev}"
    raise KeyError(f"{detail} not found")


def _extract_separable_tab_axis(
    tensor: Tensor, name: str, tab_axis_number: int
) -> Tensor:
    if tab_axis_number < 1:
        raise ValueError(f"{name} PVi_3 tabular axis number must be >= 1")
    if tab_axis_number > tensor.ndim:
        raise ValueError(
            f"{name} PVi_3 selects tabular axis {tab_axis_number}, "
            f"but the table array has {tensor.ndim} dimension(s)"
        )
    moved = torch.movedim(tensor, tab_axis_number - 1, 0)
    flat = moved.reshape(moved.shape[0], -1)
    reference = flat[:, :1]
    if not torch.equal(flat, reference.expand_as(flat)):
        raise ValueError(
            f"{name} is a coupled multidimensional coordinate array; only "
            "separable -TAB coordinate arrays are supported by tabular_axes_from_fits"
        )
    return reference[:, 0]


def _as_tab_coordinate_array(
    value: Any, name: str, tab_axis_number: int | None = None
) -> Tensor:
    tensor = torch.as_tensor(value)
    squeezed = torch.squeeze(tensor)
    if squeezed.ndim == 0:
        return squeezed.reshape(1)
    if squeezed.ndim == 1:
        return squeezed
    if tab_axis_number is None:
        raise ValueError(
            f"{name} is multidimensional and requires PVi_3 tabular-axis mapping"
        )
    return _extract_separable_tab_axis(tensor, name, tab_axis_number)


@overload
def _default_tab_axis_number(value: int) -> int: ...
@overload
def _default_tab_axis_number(value: None) -> None: ...
def _default_tab_axis_number(value: int | None) -> int | None:
    if value is None:
        return None
    if value < 1:
        raise ValueError("PVi_3 tabular axis number must be >= 1")
    return value


def _legacy_torchsky_tab_index(
    header: Mapping[str, Any],
    table: Any,
    coord: Tensor,
    *,
    axis: int,
    key: str,
    extname: Any,
    column: str,
) -> tuple[Tensor, Tensor] | None:
    """Recognize the original TorchSky cube writer's scalar-row layout."""
    table_header = _table_header(table)
    ctype = str(_tab_header_get(header, f"CTYPE{axis}", key)).strip().upper()
    if (
        key
        or axis != 3
        or int(header.get("NAXIS3", 0)) != coord.numel()
        or str(extname).strip().upper() != "WCS-TAB"
        or ctype != f"{column.upper()}-TAB"
        or table_header is None
        or int(table_header.get("NAXIS2", 0)) != coord.numel()
        or int(table_header.get("TFIELDS", 0)) != 1
        or coord.numel() < 2
        or _tab_header_get(header, f"PV{axis}_3", key) is not None
    ):
        return None
    ref = float(header.get(f"CRVAL{axis}", 0))
    step = float(header.get(f"CDELT{axis}", 1))
    if float(header.get(f"CRPIX{axis}", 0)) != 1 or step == 0:
        return None
    if not isclose(ref, float(coord[0]), rel_tol=2e-14) or not isclose(
        step,
        float((coord[-1] - coord[0]) / (coord.numel() - 1)),
        rel_tol=2e-14,
    ):
        return None
    # The old writer stored coordinates as the intermediate WCS values. Its
    # center samples are at those affine inputs, even for a nonlinear table.
    has_cd = any(name.startswith("CD") and "_" in name for name in header)
    if has_cd:
        step = float(header.get(f"CD{axis}_{axis}", 1))
    # Form both boundary indices with the same affine expression as WCS.
    # Extrapolating an already-rounded grid can shift a boundary by one ULP
    # and reject the corresponding exact half-pixel query.
    indices = torch.arange(coord.numel() + 2, dtype=torch.float64) - 1
    indices[0] = -0.5
    indices[-1] = coord.numel() - 0.5
    coordinates = torch.cat(
        (
            coord[:1] + (coord[:1] - coord[1:2]) / 2,
            coord,
            coord[-1:] + (coord[-1:] - coord[-2:-1]) / 2,
        )
    )
    return ref + indices * step, coordinates


def _legacy_tabular_axes_from_fits(
    header: Mapping[str, Any],
    tables: Any,
    *,
    key: str = "",
) -> dict[int, TabularAxis]:
    """Build explicit ``WCS(..., tabular_axes=...)`` axes from FITS ``-TAB`` metadata.

    This implements independent one-dimensional FITS table lookup WCS plus the
    exact separable subset of multidimensional coordinate arrays selected by
    ``PVi_3``. For each ``CTYPEi`` ending in ``-TAB``, ``PSi_0`` selects a table
    by ``EXTNAME`` when ``tables`` is a mapping, ``PSi_1`` names the
    coordinate-array column, and optional ``PSi_2`` names the indexing-vector
    column. If no indexing vector is present, samples are indexed by ``1..N``.
    Multidimensional coordinate arrays must be invariant along non-selected
    dimensions; truly coupled arrays fail explicitly.
    """
    alt_key = "" if key in {"", " "} else str(key).strip().upper()
    if alt_key and (len(alt_key) != 1 or not ("A" <= alt_key <= "Z")):
        raise ValueError("alternate WCS key must be '', ' ', or one letter A-Z")

    axes: dict[int, TabularAxis] = {}
    for axis_number in range(1, _tab_header_naxis(header, alt_key) + 1):
        ctype = (
            str(_tab_header_get(header, f"CTYPE{axis_number}", alt_key) or "")
            .strip()
            .upper()
        )
        if not ctype.endswith("-TAB"):
            continue
        extname_raw = _tab_header_get(header, f"PS{axis_number}_0", alt_key)
        coord_col_raw = _tab_header_get(header, f"PS{axis_number}_1", alt_key)
        index_col_raw = _tab_header_get(header, f"PS{axis_number}_2", alt_key)
        extver = _optional_int(
            _tab_header_get(header, f"PV{axis_number}_1", alt_key),
            f"PV{axis_number}_1",
        )
        extlev = _optional_int(
            _tab_header_get(header, f"PV{axis_number}_2", alt_key),
            f"PV{axis_number}_2",
        )
        tab_axis_number = _tab_axis_number(header, axis_number, alt_key)
        if coord_col_raw is None:
            raise ValueError(
                f"CTYPE{axis_number} is '-TAB' but PS{axis_number}_1 is missing"
            )

        table = _resolve_tab_table(
            tables,
            None if extname_raw is None else str(extname_raw).strip(),
            extver=extver,
            extlev=extlev,
        )
        coord_col = str(coord_col_raw).strip()
        coord = _as_tab_coordinate_array(
            _read_table_column(table, coord_col),
            f"PS{axis_number}_1 column {coord_col!r}",
            tab_axis_number,
        )
        axis_type: type[TabularAxis] = _FitsTabularAxis
        if index_col_raw is None or str(index_col_raw).strip() == "":
            # FITS -TAB default index vector is 1..N (the table index is a
            # 1-based coordinate), not 0..N-1. The CRVAL/CDELT/CD linear
            # transform produces that index directly.
            legacy = _legacy_torchsky_tab_index(
                header,
                table,
                coord,
                axis=axis_number,
                key=alt_key,
                extname=extname_raw,
                column=coord_col,
            )
            if legacy is None:
                pixel = torch.arange(1, coord.shape[0] + 1, dtype=torch.float64)
            else:
                pixel, coord = legacy
                axis_type = TabularAxis
        else:
            index_col = str(index_col_raw).strip()
            pixel = _as_tab_coordinate_array(
                _read_table_column(table, index_col),
                f"PS{axis_number}_2 column {index_col!r}",
                tab_axis_number,
            )
        axes[axis_number] = axis_type(
            pixel,
            coord,
            name=coord_col,
            unit=str(_tab_header_get(header, f"CUNIT{axis_number}", alt_key) or "")
            or None,
        )
    return axes


def _legacy_coupled_tabular_wcs_and_axes_from_fits(
    header: Mapping[str, Any],
    tables: Any,
    *,
    key: str = "",
) -> tuple[CoupledTabularLookupWCS, tuple[int, ...], tuple[int, ...]]:
    """Build a coupled table-lookup WCS plus FITS world and table-index axes.

    World axes are the ``-TAB`` CTYPEs. Table-index (pixel) axes are the WCS
    axes that own each table dimension via ``PVi_3`` (lowest axis number per
    table dim). Inverse solving is on ``CoupledTabularLookupWCS``.
    """
    alt_key = "" if key in {"", " "} else str(key).strip().upper()
    if alt_key and (len(alt_key) != 1 or not ("A" <= alt_key <= "Z")):
        raise ValueError("alternate WCS key must be '', ' ', or one letter A-Z")

    coords: list[tuple[int, str, str | None, Tensor, int]] = []
    grid_shape: tuple[int, ...] | None = None
    pixel_axes_by_tab_axis: dict[int, Tensor] = {}

    for axis_number in range(1, _tab_header_naxis(header, alt_key) + 1):
        ctype = (
            str(_tab_header_get(header, f"CTYPE{axis_number}", alt_key) or "")
            .strip()
            .upper()
        )
        if not ctype.endswith("-TAB"):
            continue
        tab_axis_number = _tab_axis_number(header, axis_number, alt_key)
        if tab_axis_number is None:
            raise ValueError(
                "coupled FITS -TAB lookup requires PVi_3 on every tabular axis"
            )
        coord_col_raw = _tab_header_get(header, f"PS{axis_number}_1", alt_key)
        if coord_col_raw is None:
            raise ValueError(
                f"CTYPE{axis_number} is '-TAB' but PS{axis_number}_1 is missing"
            )
        extname_raw = _tab_header_get(header, f"PS{axis_number}_0", alt_key)
        index_col_raw = _tab_header_get(header, f"PS{axis_number}_2", alt_key)
        extver = _optional_int(
            _tab_header_get(header, f"PV{axis_number}_1", alt_key),
            f"PV{axis_number}_1",
        )
        extlev = _optional_int(
            _tab_header_get(header, f"PV{axis_number}_2", alt_key),
            f"PV{axis_number}_2",
        )
        table = _resolve_tab_table(
            tables,
            None if extname_raw is None else str(extname_raw).strip(),
            extver=extver,
            extlev=extlev,
        )

        coord_col = str(coord_col_raw).strip()
        coord = torch.as_tensor(_read_table_column(table, coord_col))
        coord = torch.squeeze(coord)
        if coord.ndim < 2:
            raise ValueError(
                "coupled FITS -TAB lookup requires multidimensional coordinate arrays"
            )
        if not coord.is_floating_point():
            coord = coord.to(dtype=torch.float64)
        if not bool(torch.isfinite(coord).all().detach().cpu().item()):
            raise ValueError(f"PS{axis_number}_1 column {coord_col!r} is not finite")
        shape = tuple(int(size) for size in coord.shape)
        if grid_shape is None:
            grid_shape = shape
        elif shape != grid_shape:
            raise ValueError(
                f"all coupled -TAB coordinate arrays must share shape {grid_shape}; "
                f"got {shape} for PS{axis_number}_1 column {coord_col!r}"
            )
        if tab_axis_number > len(shape):
            raise ValueError(
                f"PV{axis_number}_3 selects tabular axis {tab_axis_number}, "
                f"but coordinate array has {len(shape)} dimension(s)"
            )

        if index_col_raw is None or str(index_col_raw).strip() == "":
            pixel_axis = torch.arange(
                1, shape[tab_axis_number - 1] + 1, dtype=torch.float64
            )
        else:
            index_col = str(index_col_raw).strip()
            pixel_axis = _as_tab_coordinate_array(
                _read_table_column(table, index_col),
                f"PS{axis_number}_2 column {index_col!r}",
                tab_axis_number,
            )
        existing = pixel_axes_by_tab_axis.get(tab_axis_number)
        if existing is None:
            pixel_axes_by_tab_axis[tab_axis_number] = pixel_axis
        elif not torch.equal(existing, pixel_axis.to(dtype=existing.dtype)):
            raise ValueError(
                f"inconsistent indexing vectors for coupled -TAB table axis "
                f"{tab_axis_number}"
            )
        unit = (
            str(_tab_header_get(header, f"CUNIT{axis_number}", alt_key) or "") or None
        )
        coords.append((axis_number, coord_col, unit, coord, tab_axis_number))

    if not coords:
        raise ValueError("no FITS -TAB axes found")
    if grid_shape is None:
        raise ValueError("no multidimensional FITS -TAB coordinate arrays found")

    missing = [
        axis
        for axis in range(1, len(grid_shape) + 1)
        if axis not in pixel_axes_by_tab_axis
    ]
    if missing:
        for axis in missing:
            pixel_axes_by_tab_axis[axis] = torch.arange(
                1, grid_shape[axis - 1] + 1, dtype=torch.float64
            )

    coords.sort(key=lambda item: item[0])
    world = torch.stack([item[3] for item in coords], dim=-1)
    pixel_axes = tuple(
        pixel_axes_by_tab_axis[index] for index in range(1, len(grid_shape) + 1)
    )
    names = tuple(item[1] for item in coords)
    units = tuple(item[2] for item in coords)
    lookup = _FitsCoupledTabularLookupWCS(pixel_axes, world, names=names, units=units)
    world_axes = tuple(item[0] for item in coords)
    pixel_wcs_axes = []
    for tab_dim in range(1, len(grid_shape) + 1):
        owners = [item[0] for item in coords if item[4] == tab_dim]
        pixel_wcs_axes.append(min(owners) if owners else tab_dim)
    return lookup, world_axes, tuple(pixel_wcs_axes)


_CoupledFitsLookup = tuple[CoupledTabularLookupWCS, tuple[int, ...], tuple[int, ...]]


def _extend_fits_grid(
    axes: tuple[Tensor, ...], world: Tensor
) -> tuple[tuple[Tensor, ...], Tensor]:
    world = _as_tensor(world, dtype=torch.float64)
    padded_axes = []
    for dim, axis in enumerate(axes):
        axis = _to(axis, dtype=world.dtype, device=world.device)
        padded_axes.append(
            torch.cat(
                (
                    (axis[:1] * 3 - axis[1:2]) / 2,
                    axis,
                    (axis[-1:] * 3 - axis[-2:-1]) / 2,
                )
            )
        )
        first, second = world.narrow(dim, 0, 1), world.narrow(dim, 1, 1)
        last = world.narrow(dim, axis.numel() - 1, 1)
        penultimate = world.narrow(dim, axis.numel() - 2, 1)
        world = torch.cat(
            ((first * 3 - second) / 2, world, (last * 3 - penultimate) / 2), dim=dim
        )
    return tuple(padded_axes), world


def _load_tabular_wcs_groups_from_fits(
    header: Mapping[str, Any],
    tables: Any,
    *,
    key: str,
    require_separable: bool = False,
) -> tuple[dict[int, TabularAxis], tuple[_CoupledFitsLookup, ...]]:
    """Read Paper III shared coordinate cells and the earlier scalar-column layout."""
    key = key.strip().upper()
    if key and (len(key) != 1 or not ("A" <= key <= "Z")):
        raise ValueError("alternate WCS key must be '', ' ', or one letter A-Z")

    # Group by the FITS identity of the coordinate cell. Several independent
    # 1-D tables may share an extension without sharing the coordinate column.
    groups: dict[tuple[str, int, int, str], list[int]] = {}
    locations: dict[tuple[str, int, int, str], tuple[Any, str, tuple[int, ...]]] = {}
    for axis in range(1, _tab_header_naxis(header, key) + 1):
        if (
            not str(_tab_header_get(header, f"CTYPE{axis}", key) or "")
            .strip()
            .upper()
            .endswith("-TAB")
        ):
            continue
        extname = str(_tab_header_get(header, f"PS{axis}_0", key) or "").strip()
        column = str(_tab_header_get(header, f"PS{axis}_1", key) or "").strip()
        if not column:
            raise ValueError(f"CTYPE{axis} is '-TAB' but PS{axis}_1 is missing")
        extver = _optional_int(
            _tab_header_get(header, f"PV{axis}_1", key), f"PV{axis}_1"
        )
        extlev = _optional_int(
            _tab_header_get(header, f"PV{axis}_2", key), f"PV{axis}_2"
        )
        identity = (extname.upper(), extver or 1, extlev or 1, column.upper())
        if identity not in locations:
            table = _resolve_tab_table(tables, extname, extver=extver, extlev=extlev)
            shape = _tab_coordinate_shape(table, column)
            if not shape or len(shape) < 2 or shape[0] != len(shape) - 1:
                continue
            locations[identity] = (table, column, shape)
        groups.setdefault(identity, []).append(axis)

    remaining = dict(header)
    result: dict[int, TabularAxis] = {}
    coupled: list[_CoupledFitsLookup] = []
    for identity, world_axes in groups.items():
        table, column, shape = locations[identity]
        ndim = shape[0]
        values = torch.as_tensor(_read_table_column(table, column))
        if values.numel() != prod(shape):
            raise ValueError(
                f"-TAB coordinate column {column!r} must contain one cell matching its TDIM"
            )
        values = values.reshape(shape[::-1]).permute(*range(ndim - 1, -1, -1), ndim)
        world_to_grid = tuple(
            (_tab_axis_number(header, axis, key) or 1) - 1 for axis in world_axes
        )
        if set(world_to_grid) != set(range(ndim)) or len(world_axes) != ndim:
            raise ValueError(
                f"-TAB coordinate column {column!r} requires one WCS axis per TDIM component"
            )

        units: list[str | None] = []
        names: list[str] = []
        axes: dict[int, Tensor] = {}
        for axis, dim in zip(world_axes, world_to_grid):
            index = str(_tab_header_get(header, f"PS{axis}_2", key) or "").strip()
            pixel = (
                torch.as_tensor(_read_table_column(table, index)).reshape(-1)
                if index
                else torch.arange(1, shape[dim + 1] + 1, dtype=torch.float64)
            )
            if pixel.numel() != shape[dim + 1]:
                raise ValueError(
                    f"-TAB index column {index!r} length does not match TDIM"
                )
            axes[dim] = pixel
            units.append(
                str(_tab_header_get(header, f"CUNIT{axis}", key) or "").strip() or None
            )
            names.append(
                str(_tab_header_get(header, f"CNAME{axis}", key) or column).strip()
            )
            remaining.pop(_tab_alt_key(f"CTYPE{axis}", key))

        independent: dict[int, TabularAxis] = {}
        for axis, dim, name, unit in zip(world_axes, world_to_grid, names, units):
            component = values[..., dim].movedim(dim, 0).reshape(shape[dim + 1], -1)
            first = component[:, :1]
            if torch.equal(component, first.expand_as(component)):
                independent[axis] = _FitsTabularAxis(
                    axes[dim], first[:, 0], name=name, unit=unit
                )
        if len(independent) == ndim:
            result.update(independent)
            continue
        if require_separable:
            raise ValueError(
                f"{column!r} is a coupled multidimensional coordinate array"
            )
        values = torch.index_select(
            values, -1, torch.tensor(world_to_grid, device=values.device)
        )
        grid_dims = tuple(dim for dim in range(ndim) if axes[dim].numel() > 1)
        for dim in reversed(range(ndim)):
            if dim not in grid_dims:
                values = values.squeeze(dim)
        pixel_axes = tuple(world_axes[world_to_grid.index(dim)] for dim in grid_dims)
        grids, values = _extend_fits_grid(tuple(axes[dim] for dim in grid_dims), values)
        coupled.append(
            (
                _FitsCoupledTabularLookupWCS(grids, values, names=names, units=units),
                tuple(world_axes),
                pixel_axes,
            )
        )

    try:
        result.update(_legacy_tabular_axes_from_fits(remaining, tables, key=key))
    except ValueError as exc:
        if require_separable or "coupled multidimensional coordinate array" not in str(
            exc
        ):
            raise
        coupled.append(
            _legacy_coupled_tabular_wcs_and_axes_from_fits(remaining, tables, key=key)
        )
    return result, tuple(coupled)


def _load_tabular_wcs_from_fits(
    header: Mapping[str, Any],
    tables: Any,
    *,
    key: str,
    require_separable: bool = False,
) -> tuple[dict[int, TabularAxis], _CoupledFitsLookup | None]:
    axes, coupled = _load_tabular_wcs_groups_from_fits(
        header, tables, key=key, require_separable=require_separable
    )
    if len(coupled) > 1:
        raise ValueError("multiple coupled FITS -TAB groups require a full WCS")
    return axes, coupled[0] if coupled else None


def tabular_axes_from_fits(
    header: Mapping[str, Any],
    tables: Any,
    *,
    key: str = "",
) -> dict[int, TabularAxis]:
    """Build independent, one-based FITS ``-TAB`` coordinate lookups."""
    axes, _ = _load_tabular_wcs_from_fits(
        header, tables, key=key, require_separable=True
    )
    return axes


def coupled_tabular_wcs_and_axes_from_fits(
    header: Mapping[str, Any],
    tables: Any,
    *,
    key: str = "",
) -> _CoupledFitsLookup:
    """Build a coupled lookup plus its one-based FITS world and table-index axes."""
    _axes, coupled = _load_tabular_wcs_from_fits(header, tables, key=key)
    if coupled is None:
        return _legacy_coupled_tabular_wcs_and_axes_from_fits(header, tables, key=key)
    return coupled


def coupled_tabular_wcs_from_fits(
    header: Mapping[str, Any],
    tables: Any,
    *,
    key: str = "",
) -> CoupledTabularLookupWCS:
    """Build a forward coupled table-lookup WCS from FITS ``-TAB`` metadata."""
    lookup, _world_axes, _pixel_axes = coupled_tabular_wcs_and_axes_from_fits(
        header, tables, key=key
    )
    return lookup
