"""Memory-bounded streaming of dense and ragged groups of spectra."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class SpectralBatch:
    """A rectangular block of native spectra with a shared or per-row grid.

    Values are laid out as ``(rows, channels)``. A single edge vector stays
    shared across sub-batches. Source identifiers and quality follow the data.
    """

    values: Tensor
    edges: Tensor
    ivar: Tensor | None = None
    mask: Tensor | None = None
    dq: Tensor | None = None
    source_ids: Tensor | None = None

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[-1] < 1:
            raise ValueError(
                "batch values must have shape (rows, channels), with channels > 0"
            )
        n_row, n_chan = self.values.shape
        if self.edges.shape not in {(n_chan + 1,), (n_row, n_chan + 1)}:
            raise ValueError("edges must be shared or have one edge vector per row")
        for sample_array in (self.ivar, self.mask, self.dq):
            if sample_array is not None and sample_array.shape != self.values.shape:
                raise ValueError("ivar, mask, and dq must match value shape")
        if self.source_ids is not None and self.source_ids.shape != (n_row,):
            raise ValueError("source_ids must have one entry per row")

    def _row_arrays(self) -> tuple[Tensor, ...]:
        arrays = (self.values, self.ivar, self.mask, self.dq, self.source_ids)
        if self.edges.ndim == 2:
            arrays += (self.edges,)
        return tuple(x for x in arrays if x is not None)

    def slice(self, start: int, stop: int) -> SpectralBatch:
        """Return a view of a contiguous range of rows."""
        rows = slice(start, stop)
        return replace(
            self,
            values=self.values[rows],
            edges=self.edges if self.edges.ndim == 1 else self.edges[rows],
            ivar=None if self.ivar is None else self.ivar[rows],
            mask=None if self.mask is None else self.mask[rows],
            dq=None if self.dq is None else self.dq[rows],
            source_ids=None if self.source_ids is None else self.source_ids[rows],
        )

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> SpectralBatch:
        """Move all tensors in this block to the selected device."""

        def move(value: Tensor | None) -> Tensor | None:
            return (
                None
                if value is None
                else value.to(device=device, non_blocking=non_blocking)
            )

        return replace(
            self,
            values=self.values.to(device=device, non_blocking=non_blocking),
            edges=self.edges.to(device=device, non_blocking=non_blocking),
            ivar=move(self.ivar),
            mask=move(self.mask),
            dq=move(self.dq),
            source_ids=move(self.source_ids),
        )


def _rows_for_budget(limit: int, shared: int, per_row: int) -> int:
    if limit < 1 or per_row < 1 or shared + per_row > limit:
        raise ValueError("max_bytes is too small for one spectrum plus its workspace")
    return (limit - shared) // per_row


def iter_spectral_batches(
    batches: Iterable[SpectralBatch],
    *,
    max_bytes: int,
    workspace_bytes_per_row: int = 0,
    device: torch.device | str | None = None,
    non_blocking: bool = False,
) -> Iterator[SpectralBatch]:
    """Split lazy reader blocks into dense batches that fit a byte budget.

    The limit counts one emitted block and the specified per-row workspace.
    Choose source shard sizes to bound the reader's own storage, and include
    staging buffers in the caller's budget when prefetching. Shared edges
    are transferred at most once for each incoming block.
    """
    if max_bytes <= 0 or workspace_bytes_per_row < 0:
        raise ValueError("max_bytes must be positive and workspace nonnegative")
    for batch in batches:
        n_rows = batch.values.shape[0]
        if n_rows == 0:
            continue
        per_row = sum(
            a.numel() * a.element_size() // n_rows for a in batch._row_arrays()
        )
        shared = batch.edges.ndim == 1
        fixed = batch.edges.numel() * batch.edges.element_size() if shared else 0
        chunk = _rows_for_budget(max_bytes, fixed, per_row + workspace_bytes_per_row)
        if shared and device is not None:
            batch = replace(
                batch, edges=batch.edges.to(device=device, non_blocking=non_blocking)
            )
        for start in range(0, n_rows, chunk):
            block = batch.slice(start, start + chunk)
            yield (
                block if device is None else block.to(device, non_blocking=non_blocking)
            )


def iter_packed_spectra(  # noqa: PLR0913
    values: Tensor,
    edges: Tensor,
    offsets: Tensor,
    *,
    max_bytes: int,
    ivar: Tensor | None = None,
    mask: Tensor | None = None,
    dq: Tensor | None = None,
    source_ids: Tensor | None = None,
    workspace_bytes_per_row: int = 0,
) -> Iterator[SpectralBatch]:
    """Group packed variable-length spectra into rectangular batches.

    Offsets delimit consecutive rows in the flattened values. The edge
    vector concatenates one more coordinate per row than its sample count.
    Supply identifiers when the caller needs to restore original row order.
    Limit the size of each input shard separately from the output byte cap.
    """
    if (
        values.ndim != 1
        or edges.ndim != 1
        or offsets.ndim != 1
        or offsets.numel() < 1
        or offsets.dtype not in {torch.int32, torch.int64}
        or offsets.device != values.device
        or edges.device != values.device
    ):
        raise ValueError(
            "packed inputs must be vectors on the same device with integer offsets"
        )
    n_rows = offsets.numel() - 1
    if edges.numel() != values.numel() + n_rows:
        raise ValueError(
            "packed edges must contain one more element per row than values"
        )
    data_fields = (values, ivar, mask, dq)
    for field in data_fields[1:]:
        if field is not None and (
            field.shape != values.shape or field.device != values.device
        ):
            raise ValueError("packed quality and uncertainty must match values")
    if source_ids is not None and (
        source_ids.shape != (n_rows,) or source_ids.device != values.device
    ):
        raise ValueError(
            "source_ids must have one element per row and match the device"
        )
    if max_bytes <= 0 or workspace_bytes_per_row < 0:
        raise ValueError("max_bytes must be positive and workspace nonnegative")
    offsets = offsets.to(torch.int64)
    lengths = offsets.diff()
    if (
        int(offsets[0]) != 0
        or int(offsets[-1]) != values.numel()
        or bool((lengths <= 0).any())
    ):
        raise ValueError(
            "offsets must run from zero to the packed size with strictly positive row lengths"
        )
    sample_bytes = sum(a.element_size() for a in data_fields if a is not None)
    source_id_bytes = source_ids.element_size() if source_ids is not None else 8
    for length in lengths.unique().tolist():
        # Allow space for both temporary gather index arrays.
        per_row = (
            length * (sample_bytes + 8)
            + (length + 1) * (edges.element_size() + 8)
            + source_id_bytes
        )
        batch_rows = _rows_for_budget(max_bytes, 0, per_row + workspace_bytes_per_row)
        rows = torch.nonzero(lengths == length, as_tuple=True)[0]
        for group in rows.split(batch_rows):
            starts = offsets[group]
            sample_indices = starts[:, None] + torch.arange(
                length, device=values.device
            )
            edge_indices = (starts + group)[:, None] + torch.arange(
                length + 1, device=values.device
            )
            yield SpectralBatch(
                values=values[sample_indices],
                edges=edges[edge_indices],
                ivar=None if ivar is None else ivar[sample_indices],
                mask=None if mask is None else mask[sample_indices],
                dq=None if dq is None else dq[sample_indices],
                source_ids=group if source_ids is None else source_ids[group],
            )


__all__ = ["SpectralBatch", "iter_packed_spectra", "iter_spectral_batches"]
