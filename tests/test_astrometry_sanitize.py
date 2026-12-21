"""Audited covariance repair: sanitize_covariance and the Gaia builders."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.catalogs import (
    Astrometry,
    CovarianceSanitizeReport,
    MotionPrior,
    propagate_astrometry,
    sanitize_covariance,
)
from torchsky.wcs.catalog_state import CatalogState

D = torch.float64
NAMES = ("ra", "dec", "parallax", "pmra", "pmdec")


def _gaia_columns(n: int, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    cols = {
        f"{k}_error": 0.02 + 0.2 * torch.rand(n, generator=g, dtype=D) for k in NAMES
    }
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1 :]:
            cols[f"{a}_{b}_corr"] = 0.4 * (torch.rand(n, generator=g, dtype=D) - 0.5)
    return cols


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int64)  # compares NaN payloads too


def _corrupted() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Ten Gaia-like rows, one repair (or none) per row; see the expected counts."""
    cols = _gaia_columns(10)
    rv = torch.full((10,), math.nan, dtype=D)
    rv[2] = 1.0  # row 2: valid six-parameter row (with RV)
    rv[1] = -2.0  # row 1: negative RV error -> keeps its 5x5 block
    cols["pmra_pmdec_corr"][3] = 1.5  # row 3: proper-motion block not PD
    for k in ("parallax", "pmra", "pmdec"):  # row 4: two-parameter, |rho| > 1
        cols[f"{k}_error"][4] = math.nan
    cols["ra_dec_corr"][4] = 1.2
    cols["ra_error"][5] = math.nan  # row 5: no position error
    cols["dec_error"][6] = -0.1  # row 6: negative position error
    cols["parallax_pmra_corr"][7] = 1.4  # row 7: 5x5 not PD, 4x4 fine
    for k in ("parallax", "pmra", "pmdec"):  # row 8: valid two-parameter row
        cols[f"{k}_error"][8] = math.nan
    return cols, rv


def test_sanitize_counts_each_repair_and_keeps_valid_rows_bit_identical() -> None:
    cols, rv = _corrupted()
    cov = Astrometry.gaia_covariance(cols, radial_velocity_error=rv)
    cov[9, 2, 3] += 1e-9  # row 9: asymmetric beyond the validator's tolerance
    original = cov.clone()
    with pytest.raises(ValueError):
        Astrometry(cov)

    ast, rep = sanitize_covariance(cov, fallback_pos_sigma_mas=50.0)

    assert isinstance(rep, CovarianceSanitizeReport)
    assert _bits(cov).equal(_bits(original))  # the input is not modified
    assert rep.sanitized_mask.tolist() == [
        False, True, False, True, True, True, True, True, False, True,
    ]  # fmt: skip
    assert (rep.n_total, rep.n_valid_unchanged) == (10, 3)
    assert rep.n_downgraded_to_2param == 3  # rows 3, 5, 6
    assert rep.n_pos_eigen_clipped == 1  # row 4
    assert rep.n_pos_fallback_floor == 2  # rows 5, 6
    assert rep.n_truncated == 2  # rows 1 (6 -> 5) and 7 (5 -> 4)
    assert rep.n_symmetrized == 1  # row 9
    assert ast.level.tolist() == [5, 5, 6, 2, 2, 2, 2, 4, 2, 5]
    assert bool(Astrometry.validity(ast.cov).all())

    valid = ~rep.sanitized_mask
    assert _bits(ast.cov[valid]).equal(_bits(original[valid]))
    # Kept blocks are untouched; dropped ones are NaN (not measured).
    torch.testing.assert_close(ast.cov[1, :5, :5], original[1, :5, :5])
    assert torch.isnan(ast.cov[1, 5]).all() and torch.isnan(ast.cov[1, :, 5]).all()
    torch.testing.assert_close(ast.cov[7, :4, :4], original[7, :4, :4])
    assert torch.isnan(ast.cov[7, 4:]).all()
    torch.testing.assert_close(ast.cov[3, :2, :2], original[3, :2, :2])
    assert torch.isnan(ast.cov[3, 2:]).all() and torch.isnan(ast.cov[3, :, 2:]).all()
    # Broken positions take the fallback, and nothing else of the row.
    for row in (5, 6):
        torch.testing.assert_close(
            ast.cov[row, :2, :2], 2500.0 * torch.eye(2, dtype=D), rtol=0, atol=0
        )
        assert torch.isnan(ast.cov[row, 2:]).all()
    # The clipped block keeps its larger eigenpair; the other is clipped.
    sym = 0.5 * (original[4, :2, :2] + original[4, :2, :2].mT)
    w0, v0 = torch.linalg.eigh(sym)
    w1, v1 = torch.linalg.eigh(ast.cov[4, :2, :2])
    assert w0[0] < 0 < w1[0]
    torch.testing.assert_close(w1[1], w0[1])
    torch.testing.assert_close(v1[:, 1].abs(), v0[:, 1].abs())
    torch.testing.assert_close(
        ast.cov[9, 2, 3], 0.5 * (original[9, 2, 3] + original[9, 3, 2])
    )


def test_downgraded_rows_take_the_motion_prior() -> None:
    cols, rv = _corrupted()
    ast, rep = Astrometry.from_gaia_sanitized(
        cols, radial_velocity_error=rv, fallback_pos_sigma_mas=50.0
    )
    n = len(ast)
    state = CatalogState(
        lon=torch.linspace(10.0, 11.0, n, dtype=D),
        lat=torch.full((n,), 20.0, dtype=D),
        epoch=2016.0,
        pm_lon_coslat_mas_yr=torch.full((n,), 30.0, dtype=D),  # measured motions
        pm_lat_mas_yr=torch.full((n,), -20.0, dtype=D),
        parallax_mas=torch.full((n,), 2.0, dtype=D),
        radial_velocity_km_s=torch.full((n,), 10.0, dtype=D),
    )
    with pytest.raises(ValueError, match="prior"):
        propagate_astrometry(state, ast, 2000.0)  # level-2 rows need a prior
    prior_cov = torch.tensor([[25.0, 0.0], [0.0, 16.0]], dtype=D)
    prior = MotionPrior.constant((1.0, -1.0), prior_cov)
    moved, cov = propagate_astrometry(state, ast, 2000.0, motion_prior=prior)
    for row in (3, 5, 6):  # proper motion dropped: the prior carries the row
        torch.testing.assert_close(cov[row], ast.cov[row, :2, :2] + 256.0 * prior_cov)
    # A row that kept its motion propagates it, not the prior.
    assert not torch.allclose(cov[0], ast.cov[0, :2, :2] + 256.0 * prior_cov)
    assert bool(torch.isfinite(cov).all())


def test_fallback_order_and_fail_closed_without_one() -> None:
    cols, rv = _corrupted()
    cov = Astrometry.gaia_covariance(cols, radial_velocity_error=rv)
    with pytest.raises(ValueError, match="no usable position covariance"):
        sanitize_covariance(cov)
    floor = torch.tensor([[4.0, 1.0], [1.0, 9.0]], dtype=D)
    ast, rep = sanitize_covariance(cov, floor_mas2=floor)
    torch.testing.assert_close(ast.cov[5, :2, :2], floor)  # the floor stands in
    torch.testing.assert_close(ast.position_cov()[5], 2 * floor)  # and is added
    ast2, _ = sanitize_covariance(cov, floor_mas2=floor, fallback_pos_sigma_mas=7.0)
    torch.testing.assert_close(ast2.cov[5, :2, :2], 49.0 * torch.eye(2, dtype=D))
    with pytest.raises(ValueError, match="not positive definite"):
        sanitize_covariance(cov, floor_mas2=torch.zeros(2, 2, dtype=D))
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="fallback_pos_sigma_mas"):
            sanitize_covariance(cov, fallback_pos_sigma_mas=bad)
        with pytest.raises(ValueError, match="min_eigenvalue_mas2"):
            sanitize_covariance(
                cov, min_eigenvalue_mas2=bad, fallback_pos_sigma_mas=1.0
            )
    with pytest.raises(ValueError, match="shape"):
        sanitize_covariance(torch.zeros(3, 5, 5, dtype=D))


def test_strict_and_sanitized_gaia_builders_agree_on_valid_input() -> None:
    cols = _gaia_columns(6, seed=2)
    rv = torch.tensor([1.0, math.nan, 0.5, 2.0, math.nan, 3.0], dtype=D)
    strict = Astrometry.from_gaia(cols, radial_velocity_error=rv)
    ast, rep = Astrometry.from_gaia_sanitized(cols, radial_velocity_error=rv)
    assert rep.n_valid_unchanged == 6 and not bool(rep.sanitized_mask.any())
    assert _bits(ast.cov).equal(_bits(strict.cov))
    cols["pmra_pmdec_corr"][2] = 1.01  # float32-rounded correlations can do this
    with pytest.raises(ValueError, match="positive definite"):
        Astrometry.from_gaia(cols, radial_velocity_error=rv)
    ast, rep = Astrometry.from_gaia_sanitized(cols, radial_velocity_error=rv)
    assert rep.sanitized_mask.tolist() == [False, False, True, False, False, False]
    assert rep.n_downgraded_to_2param == 1 and ast.level[2] == 2


def test_gaia_parameter_codes_two_five_and_six() -> None:
    cols = _gaia_columns(6, seed=4)
    codes = torch.tensor([31, 95, 3, 5, 6, 2])
    rv = torch.tensor([1.0, 1.0, 1.0, math.nan, math.nan, math.nan], dtype=D)
    ast = Astrometry.from_gaia(cols, astrometric_params=codes, radial_velocity_error=rv)
    # Two-parameter rows keep only their position, even with finite pm errors.
    assert ast.level.tolist() == [6, 6, 2, 5, 5, 2]
    assert torch.isnan(ast.cov[[2, 5], 2:]).all()
    # Six-parameter rows: the pseudocolour is marginalised (same 5x5 block).
    plain = Astrometry.gaia_covariance(cols)
    torch.testing.assert_close(ast.cov[[1, 4], :5, :5], plain[[1, 4], :5, :5])
    for bad in ([31, 7, 3, 5, 6, 2], [31, math.nan, 3, 5, 6, 2]):
        with pytest.raises(ValueError, match="astrometric_params"):
            Astrometry.gaia_covariance(cols, astrometric_params=torch.tensor(bad))
    with pytest.raises(ValueError, match="one entry per row"):
        Astrometry.gaia_covariance(cols, astrometric_params=torch.tensor([31, 3]))


def test_negative_errors_fail_closed() -> None:
    with pytest.raises(ValueError, match="positive definite"):
        Astrometry.from_errors(torch.tensor([-1.0]), torch.tensor([1.0]))
    with pytest.raises(ValueError, match="positive definite"):
        Astrometry.from_ellipse(torch.tensor([-3.0]), torch.tensor([1.0]), 0.0)
    cols = _gaia_columns(2)
    cols["pmra_error"][1] = -0.3
    with pytest.raises(ValueError, match="positive definite"):
        Astrometry.from_gaia(cols)
    rv = torch.tensor([1.0, -1.0], dtype=D)
    with pytest.raises(ValueError, match="positive definite"):
        Astrometry.from_gaia(_gaia_columns(2), radial_velocity_error=rv)


def test_a_claimed_block_must_be_complete() -> None:
    cov = Astrometry.gaia_covariance(_gaia_columns(2))
    cov[1, 0, 3] = cov[1, 3, 0] = math.nan  # a missing correlation in the 4x4 block
    assert Astrometry.validity(cov).tolist() == [True, False]
    with pytest.raises(ValueError, match="missing entries"):
        Astrometry(cov)
    ast, rep = sanitize_covariance(cov)
    assert rep.n_downgraded_to_2param == 1 and ast.level.tolist() == [5, 2]


def test_sanitize_random_corruption_is_valid_and_idempotent() -> None:
    g = torch.Generator().manual_seed(11)
    n = 400
    a = torch.randn(n, 6, 6, generator=g, dtype=D)
    cov = a @ a.mT + 0.1 * torch.eye(6, dtype=D)
    level = torch.randint(0, 4, (n,), generator=g)
    for size, code in ((2, 0), (4, 1), (5, 2)):
        rows = level == code
        cov[rows, size:, :] = math.nan
        cov[rows, :, size:] = math.nan
    pick = torch.rand(n, 6, 6, generator=g, dtype=D)
    cov = torch.where(pick < 0.01, -cov, cov)  # sign flips: some blocks not PD
    cov = torch.where(pick > 0.995, torch.full_like(cov, math.nan), cov)
    ast, rep = sanitize_covariance(cov, fallback_pos_sigma_mas=10.0)
    assert bool(Astrometry.validity(ast.cov).all())
    assert rep.n_valid_unchanged + int(rep.sanitized_mask.sum()) == n
    assert rep.n_valid_unchanged == int(Astrometry.validity(cov).sum())
    again, rep2 = sanitize_covariance(ast.cov, fallback_pos_sigma_mas=10.0)
    assert not bool(rep2.sanitized_mask.any())
    assert _bits(again.cov).equal(_bits(ast.cov))


def test_eigen_clip_is_confirmed_for_ill_conditioned_blocks() -> None:
    # A huge, singular position block: clipping at 1e-12 alone would leave a
    # condition number float64 Cholesky cannot confirm.
    cov = torch.full((3, 6, 6), math.nan, dtype=D)
    big = 1e10
    cov[0, :2, :2] = torch.tensor([[big, big], [big, big]], dtype=D)
    cov[1, :2, :2] = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=D)
    cov[2, :2, :2] = torch.tensor([[2.0, 3.0], [3.0, 2.0]], dtype=D)
    ast, rep = sanitize_covariance(cov)
    assert rep.n_pos_eigen_clipped == 3
    w = torch.linalg.eigvalsh(ast.cov[:, :2, :2])
    assert bool((w[:, 0] > 0).all())
    assert float(w[0, 0]) >= 0.5 * 64 * torch.finfo(D).eps * 2 * big
    assert float(w[1, 0]) == pytest.approx(1e-12, rel=1e-2)
