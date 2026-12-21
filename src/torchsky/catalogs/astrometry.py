"""Astrometric uncertainties, motion priors, and covariance through epoch changes.

Positions and motions live on :class:`~torchsky.catalogs.Catalog`. This module
holds their *uncertainties*: one ``(6, 6)`` covariance per row in the local
(east, north) tangent basis at the row's epoch. The order is

``(east, north, pm_east, pm_north, parallax, radial_velocity)``

in mas, mas, mas/yr, mas/yr, mas, km/s. Gaia's ``ra_error`` (mas, already
cos(dec)-scaled) is the east component. Blocks a catalogue does not measure
are NaN, never zero, so using them fails rather than silently claiming
perfect knowledge.

:func:`propagate_astrometry` moves positions to a target epoch with the
per-row router :meth:`~torchsky.coords.CatalogState.propagate`. It returns
the target-epoch position covariance ``J C J^T`` from the matching motion
Jacobian. Rows without proper motion take a :class:`MotionPrior` instead:
their position moves by ``mean * dt`` and their covariance grows by
``dt^2 * cov``. Parallax is never imputed.

The :class:`Astrometry` constructors fail closed on an invalid row.
:func:`sanitize_covariance` (and :meth:`Astrometry.from_gaia_sanitized`) repair
such rows instead, by explicit rules, and report every repair in a
:class:`CovarianceSanitizeReport`. :class:`MotionPriorAccumulator` builds the
empirical :class:`MotionPrior` of a reference catalogue too large for memory,
one batch or partition at a time.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from ..device import _as_tensor, _to
from ..sphere import healpix as _healpix
from ..wcs.catalog_state import CatalogState
from ..wcs.frames import (
    propagate_proper_motion_with_jacobian,
    propagate_space_motion_with_jacobian,
)

_F64 = torch.float64
_POS = slice(0, 2)
# Symmetry tolerance of the validator, relative to a row's largest entry; also
# the smallest eigenvalue, relative to the largest, that the float64 Cholesky
# check confirms (the sanitizer clips position blocks no lower).
_REL_TOL = 64 * torch.finfo(_F64).eps


def _rows(value: Tensor | float, n: int, device: torch.device, name: str) -> Tensor:
    t = _as_tensor(value, dtype=_F64, device=device)
    t = t.reshape(1).expand(n) if t.ndim == 0 else t.reshape(-1)
    if int(t.numel()) != n:
        raise ValueError(f"{name} must be a scalar or have one entry per row")
    return t


def _variance(sigma: Tensor) -> Tensor:
    """Variance of a 1-sigma error; a negative error gives -1, which fails validation.

    Squaring would turn a corrupt negative error into a valid-looking variance.
    NaN stays NaN (not measured).
    """
    return torch.where(sigma < 0, torch.full_like(sigma, -1.0), sigma * sigma)


@dataclass(frozen=True)
class Astrometry:
    """Per-row astrometric covariance, ``(N, 6, 6)`` float64 (see module docstring).

    ``floor_mas2`` is an optional per-catalogue ``(2, 2)`` systematic position
    covariance (mas^2), for example a survey's documented frame-tie error.
    It is added after propagation. Use the constructors; they validate.
    """

    cov: Tensor
    floor_mas2: Tensor | None = None

    def __post_init__(self) -> None:
        cov = torch.as_tensor(self.cov, dtype=_F64)
        if cov.ndim != 3 or cov.shape[1:] != (6, 6):
            raise ValueError("cov must have shape (N, 6, 6)")
        object.__setattr__(self, "cov", cov)
        if self.floor_mas2 is not None:
            floor = _as_tensor(self.floor_mas2, dtype=_F64, device=cov.device)
            if floor.shape != (2, 2) or not bool(torch.isfinite(floor).all()):
                raise ValueError("floor_mas2 must be a finite (2, 2) covariance")
            object.__setattr__(self, "floor_mas2", floor)
        _validate(cov)

    def __len__(self) -> int:
        return int(self.cov.shape[0])

    @property
    def level(self) -> Tensor:
        """Measured block per row: 2 (position), 4 (+pm), 5 (+parallax), 6 (+RV)."""
        diag = torch.diagonal(self.cov, dim1=-2, dim2=-1)
        known = torch.isfinite(diag)
        level = torch.full((len(self),), 2, dtype=torch.int8, device=self.cov.device)
        level = torch.where(known[:, 2:4].all(-1), torch.full_like(level, 4), level)
        level = torch.where(known[:, 2:5].all(-1), torch.full_like(level, 5), level)
        return torch.where(known[:, 2:6].all(-1), torch.full_like(level, 6), level)

    def position_cov(self) -> Tensor:
        """``(N, 2, 2)`` position covariance at the catalogue epoch (mas^2), floor added."""
        pos = self.cov[:, _POS, _POS]
        return pos if self.floor_mas2 is None else pos + self.floor_mas2

    @classmethod
    def _trusted(cls, cov: Tensor, floor_mas2: Tensor | None) -> Astrometry:
        """Wrap a covariance derived from a validated one (rows of it): no re-check."""
        obj = object.__new__(cls)
        object.__setattr__(obj, "cov", cov)
        object.__setattr__(obj, "floor_mas2", floor_mas2)
        return obj

    def take(self, index: Tensor) -> Astrometry:
        return Astrometry._trusted(self.cov[index], self.floor_mas2)

    def to(self, device: torch.device | str) -> Astrometry:
        if torch.device(device).type == "mps":
            raise ValueError(
                "astrometric covariances are float64; keep them on CPU or CUDA"
            )
        floor = None if self.floor_mas2 is None else self.floor_mas2.to(device)
        return Astrometry._trusted(self.cov.to(device), floor)

    # ------------------------------------------------------------ builders

    @classmethod
    def from_errors(
        cls,
        sigma_east_mas: Tensor | float,
        sigma_north_mas: Tensor | float,
        corr_east_north: Tensor | float = 0.0,
        *,
        n: int | None = None,
        floor_mas2: Tensor | None = None,
    ) -> Astrometry:
        """Position-only covariance from 1-sigma errors and their correlation.

        A negative error fails validation instead of being squared.
        """
        se = torch.as_tensor(sigma_east_mas, dtype=_F64)
        n = int(se.numel()) if n is None else n
        dev = se.device
        se = _rows(se, n, dev, "sigma_east_mas")
        sn = _rows(sigma_north_mas, n, dev, "sigma_north_mas")
        rho = _rows(corr_east_north, n, dev, "corr_east_north")
        cov = torch.full((n, 6, 6), math.nan, dtype=_F64, device=dev)
        cov[:, 0, 0] = _variance(se)
        cov[:, 1, 1] = _variance(sn)
        cov[:, 0, 1] = cov[:, 1, 0] = rho * se * sn
        return cls(cov, floor_mas2)

    @classmethod
    def from_ellipse(
        cls,
        major_mas: Tensor | float,
        minor_mas: Tensor | float,
        pa_deg: Tensor | float,
        *,
        n: int | None = None,
        floor_mas2: Tensor | None = None,
    ) -> Astrometry:
        """Position-only covariance from a 1-sigma error ellipse.

        ``pa_deg`` is the position angle of the major axis, east of north, as in
        the 2MASS ``err_maj`` / ``err_min`` / ``err_ang`` columns. A negative
        axis fails validation instead of being squared.
        """
        a = torch.as_tensor(major_mas, dtype=_F64)
        n = int(a.numel()) if n is None else n
        dev = a.device
        a = _rows(a, n, dev, "major_mas")
        b = _rows(minor_mas, n, dev, "minor_mas")
        pa = torch.deg2rad(_rows(pa_deg, n, dev, "pa_deg"))
        s, c = torch.sin(pa), torch.cos(pa)  # major axis direction (east, north)
        cov = torch.full((n, 6, 6), math.nan, dtype=_F64, device=dev)
        cov[:, 0, 0] = a * a * s * s + b * b * c * c
        cov[:, 1, 1] = a * a * c * c + b * b * s * s
        cov[:, 0, 1] = cov[:, 1, 0] = (a * a - b * b) * s * c
        negative = (a < 0) | (b < 0)
        cov[negative, 0, 0] = cov[negative, 1, 1] = -1.0
        return cls(cov, floor_mas2)

    @classmethod
    def from_gaia(
        cls,
        columns: Mapping[str, Tensor],
        *,
        astrometric_params: Tensor | None = None,
        radial_velocity_error: Tensor | None = None,
        floor_mas2: Tensor | None = None,
    ) -> Astrometry:
        """Validated :meth:`gaia_covariance` (see there for the columns).

        Raises on any invalid row; :meth:`from_gaia_sanitized` repairs them instead.
        """
        return cls(
            cls.gaia_covariance(
                columns,
                astrometric_params=astrometric_params,
                radial_velocity_error=radial_velocity_error,
            ),
            floor_mas2,
        )

    @classmethod
    def from_gaia_sanitized(
        cls,
        columns: Mapping[str, Tensor],
        *,
        astrometric_params: Tensor | None = None,
        radial_velocity_error: Tensor | None = None,
        floor_mas2: Tensor | None = None,
        min_eigenvalue_mas2: float = 1e-12,
        fallback_pos_sigma_mas: float | None = None,
    ) -> tuple[Astrometry, CovarianceSanitizeReport]:
        """:meth:`gaia_covariance` repaired by :func:`sanitize_covariance`.

        Returns the astrometry and the report of every repair; the keywords after
        ``radial_velocity_error`` are those of :func:`sanitize_covariance`.
        """
        cov = cls.gaia_covariance(
            columns,
            astrometric_params=astrometric_params,
            radial_velocity_error=radial_velocity_error,
        )
        return sanitize_covariance(
            cov,
            floor_mas2=floor_mas2,
            min_eigenvalue_mas2=min_eigenvalue_mas2,
            fallback_pos_sigma_mas=fallback_pos_sigma_mas,
        )

    @staticmethod
    def gaia_covariance(
        columns: Mapping[str, Tensor],
        *,
        astrometric_params: Tensor | None = None,
        radial_velocity_error: Tensor | None = None,
    ) -> Tensor:
        """Gaia covariance from the archive's error/correlation columns (unvalidated).

        Needs ``ra_error, dec_error, parallax_error, pmra_error, pmdec_error`` and
        the ten ``*_corr`` columns (``ra_dec_corr``, ``ra_parallax_corr``, ...).
        A row is a two-parameter solution, with a position-only block, when its
        parallax or pmra error is not finite, or when ``astrometric_params`` (per
        row: 2, 5 or 6 parameters, or the archive's ``astrometric_params_solved``
        codes 3, 31 and 95) says so; any other code raises. A six-parameter
        solution keeps the same five astrometric parameters: its pseudocolour is
        marginalised out by not reading its correlations.
        ``radial_velocity_error`` (km/s) fills the RV variance where finite;
        RV is taken as uncorrelated with the astrometry. A negative error gives
        a variance of -1, so the row fails validation or is repaired by
        :func:`sanitize_covariance`.
        """
        names = ("ra", "dec", "pmra", "pmdec", "parallax")
        slot = {"ra": 0, "dec": 1, "pmra": 2, "pmdec": 3, "parallax": 4}
        first = torch.as_tensor(columns["ra_error"], dtype=_F64).reshape(-1)
        n = int(first.numel())
        dev = first.device
        sig = {k: _rows(columns[f"{k}_error"], n, dev, f"{k}_error") for k in names}
        cov = torch.full((n, 6, 6), math.nan, dtype=_F64, device=dev)
        for k in names:
            cov[:, slot[k], slot[k]] = _variance(sig[k])
        gaia_order = ("ra", "dec", "parallax", "pmra", "pmdec")
        for i, a in enumerate(gaia_order):
            for b in gaia_order[i + 1 :]:
                rho = _rows(columns[f"{a}_{b}_corr"], n, dev, f"{a}_{b}_corr")
                value = rho * sig[a] * sig[b]
                cov[:, slot[a], slot[b]] = cov[:, slot[b], slot[a]] = value
        two_param = ~torch.isfinite(sig["parallax"]) | ~torch.isfinite(sig["pmra"])
        if astrometric_params is not None:
            two_param |= _gaia_two_parameter(astrometric_params, n, dev)
        if bool(two_param.any()):
            cov[two_param, 2:, :] = math.nan
            cov[two_param, :, 2:] = math.nan
        if radial_velocity_error is not None:
            rv = _rows(radial_velocity_error, n, dev, "radial_velocity_error")
            ok = torch.isfinite(rv) & ~two_param
            cov[ok, 5, 5] = _variance(rv[ok])
            cov[ok, 5, :5] = 0.0
            cov[ok, :5, 5] = 0.0
        return cov

    @staticmethod
    def validity(cov: Tensor) -> Tensor:
        """Per-row validity under the constructor's checks (``[N]`` bool).

        A row is valid when its position block is finite and positive definite,
        its matrix is symmetric, and every leading block its diagonal claims
        (see :attr:`level`) is finite and positive definite. Use it to drop rows
        explicitly, or :func:`sanitize_covariance` to repair them; the
        constructor raises instead.
        """
        return _row_validity(torch.as_tensor(cov, dtype=_F64))


# Gaia ``astrometric_params_solved`` codes (3: position; 31: position, parallax
# and proper motion; 95: those and the pseudocolour) and the plain counts.
_GAIA_TWO_PARAMETER_CODES = (2, 3)
_GAIA_PARAMETER_CODES = (2, 3, 5, 6, 31, 95)


def _gaia_two_parameter(codes: Tensor, n: int, device: torch.device) -> Tensor:
    t = _rows(codes, n, device, "astrometric_params")
    known = torch.zeros(n, dtype=torch.bool, device=device)
    for code in _GAIA_PARAMETER_CODES:
        known |= t == code
    if not bool(known.all()):
        raise ValueError(
            "astrometric_params must be 2, 5 or 6, or an astrometric_params_solved "
            "code (3, 31, 95)"
        )
    two = torch.zeros(n, dtype=torch.bool, device=device)
    for code in _GAIA_TWO_PARAMETER_CODES:
        two |= t == code
    return two


def _diagonal_level(cov: Tensor) -> Tensor:
    """The level each row's diagonal claims (as :attr:`Astrometry.level`), int64."""
    known = torch.isfinite(torch.diagonal(cov, dim1=-2, dim2=-1))
    level = torch.full((int(cov.shape[0]),), 2, dtype=torch.int64, device=cov.device)
    for size in (4, 5, 6):
        level = torch.where(known[:, 2:size].all(-1), size, level)
    return level


def _row_validity(cov: Tensor) -> Tensor:
    n = int(cov.shape[0])
    ok = torch.ones(n, dtype=torch.bool, device=cov.device)
    if n == 0:
        return ok
    pos = cov[:, _POS, _POS]
    ok &= torch.isfinite(pos).all(-1).all(-1)
    finite = torch.isfinite(cov)
    scale = cov.abs().nan_to_num(0.0).amax(dim=(-2, -1)).clamp(min=1e-300)
    ok &= ~((cov - cov.mT).abs().nan_to_num(0.0).amax(dim=(-2, -1)) > _REL_TOL * scale)
    # A block the diagonal claims must be complete: a NaN correlation in it would
    # otherwise skip the check below and turn every propagation of the row to NaN.
    level = _diagonal_level(cov)
    for size in (4, 5, 6):
        ok &= (level < size) | finite[:, :size, :size].all(-1).all(-1)
    for size in (2, 4, 5, 6):
        rows = finite[:, :size, :size].all(-1).all(-1)
        if not bool(rows.any()):
            continue
        _, info = torch.linalg.cholesky_ex(cov[rows][:, :size, :size])
        bad = torch.zeros_like(ok)
        bad[torch.nonzero(rows, as_tuple=True)[0]] = info != 0
        ok &= ~bad
    return ok


def _validate(cov: Tensor) -> None:
    """Fail closed: finite PD position block; symmetric, complete, PD measured blocks."""
    ok = _row_validity(cov)
    if not bool(ok.all()):
        bad = int((~ok).sum())
        pos_bad = int((~torch.isfinite(cov[:, _POS, _POS]).all(-1).all(-1)).sum())
        if pos_bad:
            raise ValueError(f"{pos_bad} row(s) lack a finite position covariance")
        raise ValueError(
            f"{bad} row(s) have a non-symmetric covariance, a measured block with "
            "missing entries, or a block that is not positive definite; "
            "Astrometry.validity(cov) marks them and sanitize_covariance repairs them"
        )


# -------------------------------------------------------------- sanitization


@dataclass(frozen=True)
class CovarianceSanitizeReport:
    """What :func:`sanitize_covariance` repaired, row by row.

    ``sanitized_mask`` (``[N]`` bool) marks every row that changed; the others
    are bit-identical to the input. One row can count under several repairs:

    - ``n_downgraded_to_2param``: rows whose diagonal claimed a proper motion and
      that keep only their position block, so :func:`propagate_astrometry`
      routes them through the :class:`MotionPrior`;
    - ``n_pos_eigen_clipped``: finite position blocks that were not positive
      definite (``|rho| >= 1`` for example), eigenvalues clipped;
    - ``n_pos_fallback_floor``: position blocks with a non-finite entry or a
      variance that is not positive, replaced by the fallback;
    - ``n_truncated``: rows that keep their proper motion but lose a parallax
      or radial-velocity block that was incomplete or not positive definite;
    - ``n_symmetrized``: rows asymmetric beyond the validator's tolerance.
    """

    n_total: int
    n_valid_unchanged: int
    n_downgraded_to_2param: int
    n_pos_eigen_clipped: int
    n_pos_fallback_floor: int
    sanitized_mask: Tensor
    n_truncated: int
    n_symmetrized: int


def sanitize_covariance(
    cov: Tensor,
    *,
    floor_mas2: Tensor | None = None,
    min_eigenvalue_mas2: float = 1e-12,
    fallback_pos_sigma_mas: float | None = None,
) -> tuple[Astrometry, CovarianceSanitizeReport]:
    """Repair the rows :meth:`Astrometry.validity` rejects, and report each repair.

    ``cov`` is ``(N, 6, 6)`` in the layout of the module docstring, for example
    from :meth:`Astrometry.gaia_covariance`. Valid rows are kept bit-identical.
    Every other row, in this order:

    1. is symmetrized, ``(C + C^T) / 2``;
    2. if its position block has a non-finite entry or a variance that is not
       positive, gets ``fallback_pos_sigma_mas**2 * I`` instead, or without it
       ``floor_mas2`` (the floor is still added on top, so such a row's position
       covariance is twice the floor), and nothing else: its motion was measured
       with the same broken position. With neither, :class:`ValueError`;
    3. if its position block is finite but not positive definite, has the
       eigenvalues clipped from below at ``max(min_eigenvalue_mas2,
       64 eps lambda_max)``, the smallest the float64 check confirms;
    4. keeps its largest leading block that is complete and positive definite
       (4: proper motion, 5: and parallax, 6: and radial velocity); the entries
       beyond it become NaN (not measured).

    Returns the :class:`Astrometry` (with ``floor_mas2``) and the
    :class:`CovarianceSanitizeReport`.
    """
    c = torch.as_tensor(cov, dtype=_F64)
    if c.ndim != 3 or c.shape[1:] != (6, 6):
        raise ValueError("cov must have shape (N, 6, 6)")
    min_eig = float(min_eigenvalue_mas2)
    if not (math.isfinite(min_eig) and min_eig > 0.0):
        raise ValueError("min_eigenvalue_mas2 must be finite and positive")
    if fallback_pos_sigma_mas is not None:
        fallback = float(fallback_pos_sigma_mas)
        if not (math.isfinite(fallback) and fallback > 0.0):
            raise ValueError("fallback_pos_sigma_mas must be finite and positive")
    dev = c.device
    floor = None
    if floor_mas2 is not None:
        floor = _as_tensor(floor_mas2, dtype=_F64, device=dev)
        if floor.shape != (2, 2) or not bool(torch.isfinite(floor).all()):
            raise ValueError("floor_mas2 must be a finite (2, 2) covariance")
    n = int(c.shape[0])
    repair = ~_row_validity(c)
    idx = torch.nonzero(repair, as_tuple=True)[0]
    k = int(idx.numel())
    if k == 0:
        return Astrometry._trusted(c, floor), CovarianceSanitizeReport(
            n, n, 0, 0, 0, repair, 0, 0
        )

    rows = c[idx]
    claimed = _diagonal_level(rows)
    finite = torch.isfinite(rows)
    both = finite & finite.mT
    asym = torch.where(both, (rows - rows.mT).abs(), 0.0).amax(dim=(-2, -1))
    scale = torch.where(finite, rows.abs(), 0.0).amax(dim=(-2, -1))
    symmetrized = asym > _REL_TOL * scale.clamp(min=1e-300)
    rows = 0.5 * (rows + rows.mT)

    pos = rows[:, _POS, _POS]
    broken = ~torch.isfinite(pos).all(-1).all(-1) | ~(
        torch.diagonal(pos, dim1=-2, dim2=-1) > 0
    ).all(-1)
    if bool(broken.any()):
        if fallback_pos_sigma_mas is not None:
            fill = fallback**2 * torch.eye(2, dtype=_F64, device=dev)
        elif floor is not None:
            if int(torch.linalg.cholesky_ex(floor)[1]) != 0:
                raise ValueError(
                    "floor_mas2 is not positive definite, so it cannot stand in for "
                    "a missing position covariance; pass fallback_pos_sigma_mas"
                )
            fill = floor
        else:
            raise ValueError(
                f"{int(broken.sum())} row(s) have no usable position covariance; "
                "pass fallback_pos_sigma_mas or floor_mas2"
            )
        rows[broken] = math.nan
        rows[broken, 0:2, 0:2] = fill

    _, info = torch.linalg.cholesky_ex(rows[:, _POS, _POS])
    clipped = info != 0
    if bool(clipped.any()):
        w, v = torch.linalg.eigh(rows[clipped][:, _POS, _POS])
        lowest = (_REL_TOL * w[:, -1:]).clamp(min=min_eig)
        w = torch.maximum(w, lowest)
        p = (v * w[:, None, :]) @ v.mT
        rows[clipped, 0:2, 0:2] = 0.5 * (p + p.mT)

    finite = torch.isfinite(rows)
    keep = torch.full((k,), 2, dtype=torch.int64, device=dev)
    alive = ~broken
    for size in (4, 5, 6):
        full = alive & finite[:, :size, :size].all(-1).all(-1)
        good = torch.zeros_like(full)
        sub = torch.nonzero(full, as_tuple=True)[0]
        if sub.numel():
            _, info = torch.linalg.cholesky_ex(rows[sub][:, :size, :size])
            good[sub] = info == 0
        keep = torch.where(good, size, keep)
        alive = good
    for size in (2, 4, 5):
        cut = keep == size
        if bool(cut.any()):
            rows[cut, size:, :] = math.nan
            rows[cut, :, size:] = math.nan

    if not bool(_row_validity(rows).all()):  # the rules above guarantee validity
        raise RuntimeError("sanitize_covariance left an invalid row; please report")
    out = c.index_put((idx,), rows)
    report = CovarianceSanitizeReport(
        n_total=n,
        n_valid_unchanged=n - k,
        n_downgraded_to_2param=int(((claimed > 2) & (keep == 2)).sum()),
        n_pos_eigen_clipped=int(clipped.sum()),
        n_pos_fallback_floor=int(broken.sum()),
        sanitized_mask=repair,
        n_truncated=int(((keep > 2) & (keep < claimed)).sum()),
        n_symmetrized=int(symmetrized.sum()),
    )
    return Astrometry._trusted(out, floor), report


# -------------------------------------------------------------- motion prior


@dataclass(frozen=True)
class MotionPrior:
    """Proper-motion distribution for rows that have no measured proper motion.

    ``mean`` is ``(C, 2)`` and ``cov`` is ``(C, 2, 2)`` (mas/yr, east/north), with one entry per
    nested HEALPix cell at ``order`` (``C = 12 * 4**order``), or ``C = 1`` for a
    constant prior. It is used only through :func:`propagate_astrometry` for
    level-2 rows (no proper motion): the position moves by ``mean * dt``
    and the position covariance grows by ``dt^2 * cov``.
    """

    mean: Tensor
    cov: Tensor
    order: int | None = None

    def __post_init__(self) -> None:
        mean = torch.as_tensor(self.mean, dtype=_F64).reshape(-1, 2)
        cov = _as_tensor(self.cov, dtype=_F64, device=mean.device).reshape(-1, 2, 2)
        expected = 1 if self.order is None else 12 * 4**self.order
        if mean.shape[0] != expected or cov.shape[0] != expected:
            raise ValueError(f"prior needs {expected} cell(s) for order {self.order}")
        if not bool(torch.isfinite(mean).all() & torch.isfinite(cov).all()):
            raise ValueError("prior mean and covariance must be finite")
        _, info = torch.linalg.cholesky_ex(
            cov + 1e-30 * torch.eye(2, dtype=_F64, device=cov.device)
        )
        if bool((info != 0).any()):
            raise ValueError("prior covariances must be positive semi-definite")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "cov", cov)

    @classmethod
    def constant(
        cls, mean_mas_yr: tuple[float, float], cov_mas2_yr2: Tensor
    ) -> MotionPrior:
        return cls(
            torch.tensor([mean_mas_yr], dtype=_F64),
            torch.as_tensor(cov_mas2_yr2, dtype=_F64)[None],
        )

    @classmethod
    def from_reference(
        cls,
        lon_deg: Tensor,
        lat_deg: Tensor,
        pm_east_mas_yr: Tensor,
        pm_north_mas_yr: Tensor,
        *,
        order: int,
        min_count: int = 32,
    ) -> MotionPrior:
        """Empirical prior: pm mean and covariance of a reference catalogue per cell.

        Cells with fewer than ``min_count`` finite rows inherit their parent's
        moments, recursively up to order 0 and then the whole sky. The pooling
        rule is explicit, and each prior rests on at least ``min_count`` stars
        whenever the sky holds that many. The covariance is the unbiased sample
        covariance of the pooled rows. Typical use: Gaia DR3 proper motions as
        the prior for a catalogue without them. For a catalogue too large for
        memory, feed it in batches to a :class:`MotionPriorAccumulator`; this
        is one batch of it.
        """
        lon = torch.as_tensor(lon_deg, dtype=_F64)
        acc = MotionPriorAccumulator(order, device=lon.device)
        acc.update(lon, lat_deg, pm_east_mas_yr, pm_north_mas_yr)
        return acc.finalize(min_count=min_count)

    def at(self, lon_deg: Tensor, lat_deg: Tensor) -> tuple[Tensor, Tensor]:
        """Per-row prior ``(mean (N, 2), cov (N, 2, 2))``."""
        if self.order is None:
            n = int(torch.as_tensor(lon_deg).numel())
            return self.mean.expand(n, 2), self.cov.expand(n, 2, 2)
        pix = _healpix.ang2pix(
            2**self.order, lon_deg, lat_deg, nest=True, lonlat=True
        ).to(torch.int64)
        return self.mean[pix], self.cov[pix]


class MotionPriorAccumulator:
    """Streaming proper-motion moments for an empirical :class:`MotionPrior`.

    Feed a reference catalogue one batch or partition at a time with
    :meth:`update`, combine accumulators filled in parallel with :meth:`merge`,
    checkpoint with :meth:`state_dict` and :meth:`from_state_dict`, and build
    the prior with :meth:`finalize`, which pools sparse cells by the rule of
    :meth:`MotionPrior.from_reference`.

    Each nested HEALPix cell at ``order`` holds its row count, mean and centred
    second moment in float64. Batches are reduced with the corrected two-pass
    algorithm and combined with the pairwise update of Chan, Golub and LeVeque
    (1983), so no raw sum of squares cancels, and the prior does not depend on
    how the rows were split, up to rounding. Memory is 56 bytes per cell
    (``12 * 4**order`` cells), like the prior it builds.
    """

    def __init__(self, order: int, *, device: torch.device | str = "cpu") -> None:
        order = _count_argument(order, "order", 0)
        dev = torch.device(device)
        if dev.type == "mps":
            raise ValueError("motion-prior moments are float64; use CPU or CUDA")
        ncell = 12 * 4**order
        self._order = order
        self._count = torch.zeros(ncell, dtype=torch.int64, device=dev)
        self._mean = torch.zeros(ncell, 2, dtype=_F64, device=dev)
        self._m2 = torch.zeros(ncell, 2, 2, dtype=_F64, device=dev)

    @property
    def order(self) -> int:
        return self._order

    @property
    def device(self) -> torch.device:
        return self._count.device

    def update(
        self,
        lon_deg: Tensor,
        lat_deg: Tensor,
        pm_east_mas_yr: Tensor,
        pm_north_mas_yr: Tensor,
    ) -> None:
        """Add reference rows; rows with any non-finite value are skipped."""
        dev = self.device
        lon = _as_tensor(lon_deg, dtype=_F64, device=dev).reshape(-1)
        lat = _as_tensor(lat_deg, dtype=_F64, device=dev).reshape(-1)
        pe = _as_tensor(pm_east_mas_yr, dtype=_F64, device=dev).reshape(-1)
        pn = _as_tensor(pm_north_mas_yr, dtype=_F64, device=dev).reshape(-1)
        n = int(lon.numel())
        if any(int(t.numel()) != n for t in (lat, pe, pn)):
            raise ValueError("lon, lat and both proper motions need one entry per row")
        ok = torch.isfinite(lon) & torch.isfinite(lat)
        ok &= torch.isfinite(pe) & torch.isfinite(pn)
        if not bool(ok.any()):
            return
        pm = torch.stack((pe[ok], pn[ok]), -1)
        pix = _healpix.ang2pix(
            2**self._order, lon[ok], lat[ok], nest=True, lonlat=True
        ).to(torch.int64)
        cells, inverse = torch.unique(pix, return_inverse=True)
        k = int(cells.numel())
        count = torch.bincount(inverse, minlength=k)
        weight = count.to(_F64)
        mean = torch.zeros(k, 2, dtype=_F64, device=dev).index_add_(0, inverse, pm)
        mean = mean / weight[:, None]
        d = pm - mean[inverse]
        resid = torch.zeros(k, 2, dtype=_F64, device=dev).index_add_(0, inverse, d)
        m2 = torch.zeros(k, 2, 2, dtype=_F64, device=dev).index_add_(
            0, inverse, d[:, :, None] * d[:, None, :]
        )
        # Corrected two-pass: remove the rounding of the first-pass mean.
        mean = mean + resid / weight[:, None]
        m2 = m2 - resid[:, :, None] * resid[:, None, :] / weight[:, None, None]
        self._combine(cells, count, mean, m2)

    def merge(self, other: MotionPriorAccumulator) -> MotionPriorAccumulator:
        """Add ``other``'s rows to this accumulator, in place; returns ``self``."""
        if not isinstance(other, MotionPriorAccumulator):
            raise TypeError("can only merge another MotionPriorAccumulator")
        if other._order != self._order:
            raise ValueError("accumulators of different orders cannot merge")
        cells = torch.nonzero(other._count > 0, as_tuple=True)[0]
        if cells.numel():
            dev = self.device
            self._combine(
                cells.to(dev),
                other._count[cells].to(dev),
                other._mean[cells].to(dev),
                other._m2[cells].to(dev),
            )
        return self

    def _combine(self, cells: Tensor, count: Tensor, mean: Tensor, m2: Tensor) -> None:
        # Chan, Golub and LeVeque: exact pairwise combination of centred moments;
        # ``cells`` are distinct and ``count`` is positive.
        n_a = self._count[cells]
        total = n_a + count
        wa, wb, wt = n_a.to(_F64), count.to(_F64), total.to(_F64)
        mean_a = self._mean[cells]
        delta = mean - mean_a
        self._mean[cells] = mean_a + delta * (wb / wt)[:, None]
        self._m2[cells] = (
            self._m2[cells]
            + m2
            + delta[:, :, None] * delta[:, None, :] * (wa * wb / wt)[:, None, None]
        )
        self._count[cells] = total

    def state_dict(self) -> dict[str, Tensor | int]:
        """Checkpoint: the order and the moments of the occupied cells (copies)."""
        cells = torch.nonzero(self._count > 0, as_tuple=True)[0]
        return {
            "order": self._order,
            "cell": cells,
            "count": self._count[cells],
            "mean": self._mean[cells],
            "m2": self._m2[cells],
        }

    @classmethod
    def from_state_dict(
        cls, state: Mapping[str, Tensor | int]
    ) -> MotionPriorAccumulator:
        """Rebuild an accumulator from :meth:`state_dict`, on its tensors' device."""
        cell = torch.as_tensor(state["cell"])
        acc = cls(_count_argument(state["order"], "order", 0), device=cell.device)
        dev = acc.device
        cell = _to(cell, device=dev, dtype=torch.int64).reshape(-1)
        count = torch.as_tensor(state["count"]).to(device=dev).reshape(-1)
        mean = _as_tensor(state["mean"], dtype=_F64, device=dev).reshape(-1, 2)
        m2 = _as_tensor(state["m2"], dtype=_F64, device=dev).reshape(-1, 2, 2)
        k = int(cell.numel())
        if int(count.numel()) != k or mean.shape[0] != k or m2.shape[0] != k:
            raise ValueError("state needs one count, mean and m2 per cell")
        if k:
            if count.is_floating_point() or bool((count <= 0).any()):
                raise ValueError("state counts must be positive integers")
            if bool((cell < 0).any() | (cell >= acc._count.numel()).any()):
                raise ValueError("state cells are outside the order's range")
            if int(torch.unique(cell).numel()) != k:
                raise ValueError("state cells must be distinct")
            if not bool(torch.isfinite(mean).all() & torch.isfinite(m2).all()):
                raise ValueError("state moments must be finite")
        acc._count[cell] = count.to(torch.int64)
        acc._mean[cell] = mean
        acc._m2[cell] = m2
        return acc

    def finalize(self, *, min_count: int = 32) -> MotionPrior:
        """The empirical prior, pooled as :meth:`MotionPrior.from_reference`.

        Cells with fewer than ``min_count`` rows (at least 2) inherit their
        parent's moments, recursively up to order 0 and then the whole sky; the
        covariance is the unbiased sample covariance of the pooled rows.
        """
        min_count = _count_argument(min_count, "min_count", 2)
        levels = [(self._count, self._mean, self._m2)]
        for _ in range(self._order):
            levels.append(_pool_moments(*levels[-1], groups=levels[-1][0].numel() // 4))
        sky_count, sky_mean, sky_m2 = _pool_moments(*levels[-1], groups=1)
        if int(sky_count[0]) < 2:
            raise ValueError(
                "the reference catalogue needs at least two finite proper motions"
            )
        dev = self.device
        ncell = int(self._count.numel())
        count = sky_count.expand(ncell).clone()
        mean = sky_mean.expand(ncell, 2).clone()
        m2 = sky_m2.expand(ncell, 2, 2).clone()
        done = torch.zeros(ncell, dtype=torch.bool, device=dev)
        own = torch.arange(ncell, device=dev)
        for depth, (c, mu, s) in enumerate(levels):
            parent = own >> (2 * depth)
            use = ~done & (c[parent] >= min_count)
            count[use], mean[use], m2[use] = (
                c[parent[use]],
                mu[parent[use]],
                s[parent[use]],
            )
            done |= use
        cov = m2 / (count - 1).to(_F64)[:, None, None]
        return MotionPrior(mean, 0.5 * (cov + cov.mT), self._order)


def _count_argument(value: object, name: str, least: int) -> int:
    """An integer argument of at least ``least`` (numpy and 0-d tensor ints too)."""
    try:
        if isinstance(value, bool):
            raise TypeError
        out = operator.index(value)  # type: ignore[call-overload]
    except TypeError:
        raise ValueError(f"{name} must be an int") from None
    if out < least:
        raise ValueError(f"{name} must be at least {least}")
    return out


def _pool_moments(
    count: Tensor, mean: Tensor, m2: Tensor, *, groups: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Pool consecutive equal-size groups of cells: exact within plus between scatter."""
    c = count.reshape(groups, -1)
    w = c.to(_F64)
    mu = mean.reshape(groups, -1, 2)
    total = c.sum(1)
    pooled = (w[:, :, None] * mu).sum(1) / total.to(_F64).clamp(min=1.0)[:, None]
    d = mu - pooled[:, None, :]
    scatter = (d[..., :, None] * d[..., None, :] * w[:, :, None, None]).sum(1)
    return total, pooled, m2.reshape(groups, -1, 2, 2).sum(1) + scatter


# --------------------------------------------------------------- propagation


def propagate_astrometry(
    state: CatalogState,
    astrometry: Astrometry,
    epoch: Tensor | float,
    *,
    motion_prior: MotionPrior | None = None,
) -> tuple[CatalogState, Tensor]:
    """Positions and ``(N, 2, 2)`` position covariance (mas^2) at ``epoch``.

    Rows are routed by the lower of their motion level
    (:meth:`CatalogState.motion_level`) and their covariance level
    (:attr:`Astrometry.level`), so a value is never propagated without its
    uncertainty:

    - 6: full space motion with the 6x6 Jacobian;
    - 4 or 5: linear angular motion with the 2x4 Jacobian (parallax unused);
    - 2: the :class:`MotionPrior` mean and ``dt^2`` times its covariance.
      Without a prior these rows must not change epoch.

    The returned covariance is in the local east/north basis at each row's new
    position, with ``Astrometry.floor_mas2`` added.
    """
    n = int(state.lon.numel())
    if len(astrometry) != n:
        raise ValueError("astrometry and state must have the same number of rows")
    dev = state.lon.device
    target = _as_tensor(epoch, dtype=_F64, device=dev)
    dt = torch.broadcast_to(
        target - _as_tensor(state.epoch, dtype=_F64, device=dev), (n,)
    )
    motion = state.motion_level()
    cov_level = astrometry.level.to(dev)
    level = torch.minimum(
        motion, torch.where(cov_level == 5, torch.full_like(cov_level, 4), cov_level)
    )
    cov = astrometry.cov.to(dev)
    out_cov = cov[:, _POS, _POS].clone()
    prior = None
    if motion_prior is not None:
        prior = motion_prior.at(state.lon, state.lat)
    capped = CatalogState(
        lon=state.lon,
        lat=state.lat,
        frame=state.frame,
        epoch=state.epoch,
        epoch_scale=state.epoch_scale,
        epoch_format=state.epoch_format,
        pm_lon_coslat_mas_yr=_mask(state.pm_lon_coslat_mas_yr, level >= 4),
        pm_lat_mas_yr=_mask(state.pm_lat_mas_yr, level >= 4),
        parallax_mas=_mask(state.parallax_mas, level == 6),
        radial_velocity_km_s=_mask(state.radial_velocity_km_s, level == 6),
        valid=state.valid,
    )
    moved = capped.propagate(
        target,
        prior_pm_mas_yr=None if prior is None else (prior[0][:, 0], prior[0][:, 1]),
    )
    moving = dt != 0
    nan = torch.full((n,), math.nan, dtype=_F64, device=dev)
    pm_e = nan if state.pm_lon_coslat_mas_yr is None else state.pm_lon_coslat_mas_yr
    pm_n = nan if state.pm_lat_mas_yr is None else state.pm_lat_mas_yr
    plx = nan if state.parallax_mas is None else state.parallax_mas
    rv = nan if state.radial_velocity_km_s is None else state.radial_velocity_km_s
    rows6 = torch.nonzero(moving & (level == 6), as_tuple=True)[0]
    if rows6.numel():
        _, jac = propagate_space_motion_with_jacobian(
            state.lon[rows6],
            state.lat[rows6],
            pm_e[rows6],
            pm_n[rows6],
            plx[rows6],
            rv[rows6],
            source_epoch_jyear=torch.broadcast_to(
                _as_tensor(state.epoch, dtype=_F64, device=dev), (n,)
            )[rows6],
            target_epoch_jyear=torch.broadcast_to(target, (n,))[rows6],
        )
        j = jac[:, :2, :]
        out_cov[rows6] = j @ cov[rows6] @ j.mT
    rows4 = torch.nonzero(moving & (level == 4), as_tuple=True)[0]
    if rows4.numel():
        _, jac = propagate_proper_motion_with_jacobian(
            state.lon[rows4],
            state.lat[rows4],
            pm_e[rows4],
            pm_n[rows4],
            source_epoch_jyear=torch.broadcast_to(
                _as_tensor(state.epoch, dtype=_F64, device=dev), (n,)
            )[rows4],
            target_epoch_jyear=torch.broadcast_to(target, (n,))[rows4],
        )
        c4 = cov[rows4, :4, :4]
        out_cov[rows4] = jac @ c4 @ jac.mT
    rows2 = torch.nonzero(moving & (level == 2), as_tuple=True)[0]
    if rows2.numel():
        assert prior is not None  # propagate() raised otherwise
        out_cov[rows2] = (
            out_cov[rows2] + (dt[rows2] ** 2)[:, None, None] * prior[1][rows2]
        )
    if astrometry.floor_mas2 is not None:
        out_cov = out_cov + astrometry.floor_mas2.to(dev)
    return moved, 0.5 * (out_cov + out_cov.mT)


def _mask(value: Tensor | None, keep: Tensor) -> Tensor | None:
    if value is None:
        return None
    return torch.where(keep, value, torch.full_like(value, math.nan))


__all__ = [
    "Astrometry",
    "CovarianceSanitizeReport",
    "MotionPrior",
    "MotionPriorAccumulator",
    "propagate_astrometry",
    "sanitize_covariance",
]
