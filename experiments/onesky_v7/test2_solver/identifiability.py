"""Rank, null-space and contrast checks for a whitened training Jacobian.

Implements section 4 of ``psf_handoff_20261214/CROSS_INSTRUMENT_OPERATOR.md``.
The whitened Jacobian is ``J = L^-1 dm/dtheta D_theta`` for measured covariance
``L L^T = C`` and a diagonal table of declared parameter steps ``D_theta``.
Its columns split into a target block ``S`` and a nuisance block ``N``.

* ``spectrum`` returns the complete singular spectrum of a matrix (zeros
  appended for wide matrices), its numerical rank at
  ``eps * max(m, n) * scale`` and full right range and null bases.
* ``profile_block`` projects ``S`` onto the orthogonal complement of the range
  of ``N`` and reports the projected spectrum with the tolerance taken from
  the unprojected ``||S||_2``, the null vectors and the compensating nuisance
  change ``-N^+ S v`` of each null vector.
* ``contrast_support`` asks whether a contrast with gradient ``G`` (rows are
  contrasts, columns the same scaled parameters) is identified by the
  training data: every row must annihilate the full training null basis.
* ``contrast_covariance`` is ``(G V_r S_r^-1)(G V_r S_r^-1)^T``, the local
  regular fixed-noise covariance; it refuses unsupported contrasts.
* ``first_order_bias`` predicts the contrast bias ``G J^+ d`` from a whitened
  truth-minus-model discrepancy ``d``.

Regularizers, damping, soft constraints and optimizer scaling do not belong in
``J``: only measured rows enter the rank.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Spectrum:
    """Complete singular spectrum of an ``m x n`` matrix and its bases.

    ``singular_values`` has length ``n`` (zeros appended when ``m < n``).
    ``range_left`` is ``[m, rank]``, ``range_right`` ``[n, rank]`` and
    ``null`` ``[n, n - rank]``, with orthonormal columns.
    """

    singular_values: Tensor
    rank: int
    tolerance: float
    range_left: Tensor
    range_right: Tensor
    null: Tensor

    @property
    def range_singular_values(self) -> Tensor:
        return self.singular_values[: self.rank]

    @property
    def condition(self) -> float:
        """Ratio of largest to smallest retained singular value."""
        if not self.rank:
            return float("inf")
        kept = self.range_singular_values
        return float(kept[0] / kept[-1])


def spectrum(matrix: Tensor, *, scale: float | Tensor | None = None) -> Spectrum:
    """SVD with the ``eps * max(m, n) * scale`` rank rule.

    ``scale`` defaults to the largest singular value of ``matrix``. Pass the
    norm of an unprojected block when ranking its projection.
    """
    if matrix.ndim != 2:
        raise ValueError("expected a matrix")
    rows, columns = matrix.shape
    if not columns:
        empty = matrix.new_empty((columns, 0))
        return Spectrum(
            matrix.new_empty(0), 0, 0.0, matrix.new_empty((rows, 0)), empty, empty
        )
    if not bool(matrix.isfinite().all()):
        raise ValueError("the Jacobian has non-finite entries")
    # A wide matrix needs the full right basis; a tall one already has it.
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=rows < columns)
    if scale is None:
        scale = singular[0] if singular.numel() else matrix.new_zeros(())
    scale = torch.as_tensor(scale, dtype=matrix.dtype)
    tolerance = float(torch.finfo(matrix.dtype).eps * max(rows, columns) * scale)
    rank = int((singular > tolerance).sum())
    complete = torch.nn.functional.pad(singular, (0, columns - singular.numel()))
    v = vh.mT
    return Spectrum(complete, rank, tolerance, u[:, :rank], v[:, :rank], v[:, rank:])


def project_out(design: Tensor, nuisance: Tensor) -> Tensor:
    """Remove the span of the retained left singular vectors of ``nuisance``."""
    if not nuisance.shape[1]:
        return design
    basis = spectrum(nuisance).range_left
    return design - basis @ (basis.mT @ design)


@dataclass(frozen=True)
class BlockReport:
    """Target-block information after profiling the nuisance columns.

    ``compensation[:, j]`` is the nuisance change ``-N^+ S v_j`` that keeps
    the fitted mean fixed to first order along target null vector ``v_j``.
    """

    target: tuple[int, ...]
    nuisance: tuple[int, ...]
    spectrum: Spectrum
    compensation: Tensor

    @property
    def null(self) -> Tensor:
        return self.spectrum.null


def profile_block(
    jacobian: Tensor,
    target: Sequence[int],
    nuisance: Sequence[int] | None = None,
) -> BlockReport:
    """Spectrum of the target block with the nuisance block profiled.

    ``nuisance`` defaults to every column outside ``target``. The rank
    tolerance uses the unprojected target norm, so a target direction that the
    nuisance absorbs falls below it however large the projection's own
    largest value is.
    """
    columns = jacobian.shape[1]
    target = tuple(int(index) for index in target)
    if nuisance is None:
        chosen = set(target)
        nuisance = tuple(index for index in range(columns) if index not in chosen)
    nuisance = tuple(int(index) for index in nuisance)
    if set(target) & set(nuisance):
        raise ValueError("target and nuisance columns overlap")
    block = jacobian[:, list(target)]
    other = jacobian[:, list(nuisance)]
    scale = torch.linalg.matrix_norm(block, ord=2) if block.numel() else 0.0
    projected = project_out(block, other)
    result = spectrum(projected, scale=scale)
    if other.shape[1] and result.null.shape[1]:
        compensation = -torch.linalg.pinv(other) @ (block @ result.null)
    else:
        compensation = jacobian.new_zeros((other.shape[1], result.null.shape[1]))
    return BlockReport(target, nuisance, result, compensation)


def contrast_support(
    gradient: Tensor, training: Spectrum, *, atol: float
) -> tuple[Tensor, Tensor]:
    """Return ``|G V_0|`` per contrast row and whether it is below ``atol``.

    A contrast that responds to a training null direction cannot be predicted
    from the training data, however small the training residuals are.
    """
    gradient = torch.atleast_2d(gradient)
    if gradient.shape[1] != training.null.shape[0]:
        raise ValueError("contrast gradient and Jacobian columns differ")
    if not training.null.shape[1]:
        leak = gradient.new_zeros(gradient.shape[0])
    else:
        leak = torch.linalg.vector_norm(gradient @ training.null, dim=1)
    return leak, leak <= atol


def contrast_covariance(gradient: Tensor, training: Spectrum, *, atol: float) -> Tensor:
    """Local covariance of supported contrasts, ``(G V_r S_r^-1)(...)^T``."""
    gradient = torch.atleast_2d(gradient)
    _, supported = contrast_support(gradient, training, atol=atol)
    if not bool(supported.all()):
        raise ValueError("a contrast responds to a training null direction")
    factor = gradient @ training.range_right / training.range_singular_values
    return factor @ factor.mT


def first_order_bias(
    gradient: Tensor, training: Spectrum, discrepancy: Tensor
) -> Tensor:
    """First-order contrast bias ``G J^+ d`` from a whitened discrepancy ``d``."""
    gradient = torch.atleast_2d(gradient)
    coefficients = training.range_left.mT @ discrepancy
    return gradient @ (
        training.range_right @ (coefficients / training.range_singular_values)
    )


def same_subspace(left: Tensor, right: Tensor, *, atol: float) -> bool:
    """True when two column sets span the same subspace (orthonormalized)."""
    if left.shape[1] != right.shape[1]:
        return False
    if not left.shape[1]:
        return True
    q_left = torch.linalg.qr(left).Q
    q_right = torch.linalg.qr(right).Q
    residual = q_right - q_left @ (q_left.mT @ q_right)
    return bool(torch.linalg.matrix_norm(residual, ord=2) <= atol)
