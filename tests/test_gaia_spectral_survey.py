"""Gaia coefficient, calibration and sampled spectrum survey adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torchfits
from torchfits import Header

from torchsky.spectral_survey import (
    adapt_gaia_rvs,
    adapt_gaia_xp,
    adapt_gaia_xp_epochs,
    read_gaia_dr3_rvs_fits,
    read_gaia_xp_fits,
)


def _write_table(
    path: Path, data: dict[str, torch.Tensor], cards: dict[str, Any] | None = None
) -> None:
    torchfits.HDUList(
        [
            torchfits.TensorHDU(data=torch.empty(0)),
            torchfits.TableHDU(
                data, header=Header({"EXTNAME": "SPECTRA", **(cards or {})})
            ),
        ]
    ).write(str(path))


def test_gaia_dr3_rvs_vector_and_long_fits(tmp_path: Path) -> None:
    file = tmp_path / "rvs.fits"
    flux = torch.ones((2, 2401))
    flux[0, 100] = torch.nan
    sigma = torch.full_like(flux, 0.05)
    sigma[1, 7] = 0.0
    ids = torch.tensor([123, 124])
    _write_table(file, {"source_id": ids, "flux": flux, "flux_error": sigma})
    spec = read_gaia_dr3_rvs_fits(file)
    assert spec.release == "dr3" and spec.spectral_frame == "SOURCE"
    assert spec.flux_unit == "dimensionless" and spec.coordinate_unit == "nm"
    torch.testing.assert_close(spec.source_id, ids)
    assert spec.coordinates[0, 0] == 846.0
    assert spec.coordinates[1, -1] == 870.0
    assert not spec.valid[0, 100] and not spec.valid[1, 7]
    torch.testing.assert_close(spec.variance, sigma.square())

    individual = tmp_path / "individual.fits"
    wave = torch.linspace(846.0, 870.0, 2401, dtype=torch.float64)
    _write_table(
        individual,
        {"wavelength": wave, "FLUX": flux[0], "flux_error": sigma[0]},
        {"TUNIT1": "nm"},
    )
    spec = read_gaia_dr3_rvs_fits(individual, source_id=123, solution_id=234)
    torch.testing.assert_close(spec.coordinates, wave)
    torch.testing.assert_close(spec.source_id, torch.tensor([123]))
    torch.testing.assert_close(spec.solution_id, torch.tensor([234]))


def test_normalized_rvs_epochs_use_native_grid_and_mask() -> None:
    coordinates = torch.tensor([[850.0, 851.0], [850.1, 851.2]])
    flux = torch.ones_like(coordinates)
    time = torch.tensor([1.2, 1.5], dtype=torch.float64)
    mask = torch.tensor([False, True])
    out = adapt_gaia_rvs(
        coordinates,
        flux,
        flux * 0.02,
        release="synthetic-preview",
        spectral_frame="BARYCENT",
        flux_unit="dimensionless",
        transit_id=torch.tensor([2, 3]),
        time=time,
        time_scale="TCB",
        mask=mask,
    )
    assert out.time_scale == "TCB" and out.spectral_frame == "BARYCENT"
    torch.testing.assert_close(out.coordinates, coordinates)
    torch.testing.assert_close(out.valid, mask.expand_as(out.valid))
    torch.testing.assert_close(out.time, time)
    with pytest.raises(ValueError, match="ascending"):
        adapt_gaia_rvs(
            coordinates.flip(-1),
            flux,
            flux,
            release="synthetic-preview",
            spectral_frame="BARYCENT",
            flux_unit="dimensionless",
        )


def test_gaia_xp_variable_basis_covariance_and_installed_dr3_projection(
    tmp_path: Path,
) -> None:
    xp = pytest.importorskip("torchgaiaxp")
    coef = torch.tensor(
        [
            [[1000.0, 2.0, torch.nan], [10.0, 4.0, -5.0]],
            [[torch.nan, torch.nan, torch.nan], [25.0, torch.nan, torch.nan]],
        ],
        dtype=torch.float64,
    )
    coef.requires_grad_()
    sigma = torch.tensor(
        [
            [[2.0, 3.0, torch.nan], [1.0, 2.0, 3.0]],
            [[torch.nan, torch.nan, torch.nan], [4.0, torch.nan, torch.nan]],
        ],
        dtype=coef.dtype,
    )
    corr = coef.new_tensor(
        [
            [[0.25, torch.nan, torch.nan], [0.15, -0.10, 0.05]],
            [[torch.nan, torch.nan, torch.nan], [torch.nan, torch.nan, torch.nan]],
        ],
    )
    counts = torch.tensor([[2, 3], [0, 1]])
    ids = torch.tensor([12345678, 12345679])
    xp_spectra = xp.XPSpectra(
        coefficients=coef,
        errors=sigma,
        correlations=corr,
        n_parameters=counts,
        source_id=ids,
        release="dr3",
    )
    adapted = adapt_gaia_xp(xp_spectra)
    torch.testing.assert_close(adapted.n_parameters, counts)
    torch.testing.assert_close(adapted.valid.sum(-1), counts)
    torch.testing.assert_close(adapted.source_id, ids)
    assert adapted.torchgaiaxp_version == xp.__version__
    assert adapted.release == "dr3"

    covariance = adapted.coefficient_covariance()
    assert covariance is not None
    torch.testing.assert_close(
        covariance[0, 0],
        coef.new_tensor([[4.0, 1.5, 0.0], [1.5, 9.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(covariance[1, 0], torch.zeros_like(covariance[1, 0]))
    wave = torch.tensor([400.0, 640.0, 780.0, 900.0], dtype=coef.dtype)
    projection = adapted.sample(wave)
    xp_design = xp.XPDesign.absolute(wave, release="dr3")
    basis = xp_design.design[:, :, :3]
    weight = xp_design.merge
    # Both bands contribute to the first row. Compare the exact dense covariance
    # to the linear map and its transpose on the release calibration basis.
    response = weight[..., None] * basis
    expected_cov = (response @ covariance[0] @ response.mT).sum(0)
    safe_coef = torch.where(adapted.valid, coef, 0.0)
    expected_flux = (response @ safe_coef[0, :, :, None]).sum(0).squeeze(-1)
    torch.testing.assert_close(projection.flux[0], expected_flux, atol=0, rtol=1e-13)
    assert projection.factor is not None
    torch.testing.assert_close(
        projection.factor[0] @ projection.factor[0].mT, expected_cov, atol=0, rtol=1e-12
    )
    torch.testing.assert_close(
        projection.apply_covariance(torch.ones_like(projection.flux))[0],
        expected_cov @ torch.ones_like(wave),
        atol=0,
        rtol=1e-12,
    )
    assert not projection.valid[1, 0] and projection.valid[1, -1]
    extended = adapted.sample(coef.new_tensor([100.0, 640.0, 1500.0]))
    assert not extended.valid[:, [0, 2]].any()
    assert torch.isnan(extended.flux[:, [0, 2]]).all()
    assert extended.factor is not None and torch.isnan(extended.factor[:, [0, 2]]).all()
    assert not extended.apply_covariance(torch.ones_like(extended.flux))[
        :, [0, 2]
    ].any()
    projection.flux[projection.valid].sum().backward()
    assert coef.grad is not None
    assert torch.isfinite(coef.grad).all()
    assert not coef.grad[~adapted.valid].any()

    file = tmp_path / "xp.fits"
    coeff_columns = {
        "source_id": ids,
        "solution_id": torch.tensor([4545469030156206080, 4545469030156206081]),
    }
    for index, band in enumerate(("bp", "rp")):
        coeff_columns[f"{band}_coefficients"] = coef[:, index].detach().contiguous()
        coeff_columns[f"{band}_coefficient_errors"] = sigma[:, index].contiguous()
        coeff_columns[f"{band}_coefficient_correlations"] = corr[:, index].contiguous()
        coeff_columns[f"{band}_n_parameters"] = counts[:, index].contiguous()
    _write_table(file, coeff_columns)
    ingested = read_gaia_xp_fits(file, release="dr3")
    torch.testing.assert_close(ingested.source_id, ids)
    torch.testing.assert_close(ingested.solution_id, coeff_columns["solution_id"])
    torch.testing.assert_close(ingested.valid.sum(-1), counts)
    filtered = read_gaia_xp_fits(
        file, hdu="SPECTRA", where="source_id > 12345678", release="dr3"
    )
    torch.testing.assert_close(filtered.source_id, ids[1:])
    torch.testing.assert_close(filtered.solution_id, coeff_columns["solution_id"][1:])


def test_synthetic_xp_epochs_preserve_transit_grid_and_mask() -> None:
    xp = pytest.importorskip("torchgaiaxp")
    flux = torch.ones(2, 2, 3)
    times = torch.tensor([[10.0, 10.1], [12.0, 12.1]], dtype=torch.float64)
    grid = torch.tensor([[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]])
    mask = torch.ones_like(flux, dtype=torch.bool)
    mask[0, 0, 1] = False
    proc = torch.tensor([[0, 8], [0, 0]], dtype=torch.int32)
    epoch = xp.XPEpochSpectra(
        flux=flux,
        grid=grid,
        errors=flux * 0.5,
        sample_mask=mask,
        ccd_proc_flags=proc,
        source_id=torch.tensor([123, 123]),
        transit_id=torch.tensor([11, 12]),
        time=times,
        release="dr4-synthetic-fixture",
    )
    adapted = adapt_gaia_xp_epochs(
        epoch, flux_unit="electron/s", time_scale="TCB", exclude_proc_bits=8
    )
    assert adapted.release == "dr4-synthetic-fixture"
    assert adapted.coordinate_type == "pseudo_wavelength"
    assert adapted.time_scale == "TCB"
    torch.testing.assert_close(adapted.coordinates, grid[:, None].expand_as(flux))
    torch.testing.assert_close(adapted.variance, flux * 0.25)
    torch.testing.assert_close(adapted.transit_id, epoch.transit_id)
    torch.testing.assert_close(adapted.ccd_proc_flags, proc)
    assert not adapted.valid[0, 0, 1] and not adapted.valid[0, 1].any()
    assert adapted.valid[1].all()
