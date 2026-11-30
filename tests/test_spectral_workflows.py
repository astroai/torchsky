"""Bounded end-to-end checks for native spectral products."""

from __future__ import annotations

import pytest
import torch
import torchfits

from torchsky.map.observation import BandMetadataTable, CubeResult
from torchsky.spectral import DataCube, SpectralAxis, SpectralReader, Spectrum1D
from torchsky.spectral_batch import (
    SpectralBatch,
    iter_packed_spectra,
    iter_spectral_batches,
)
from torchsky.spectral_fit import extract_aperture
from torchsky.spectral_response import plan_spectral_rebin
from torchsky.spectrophotometry import Passband, synthetic_photometry
from torchsky.wcs import WCS


def _axis(edges, kind="WAVE", unit="Angstrom"):
    coords = torch.as_tensor(edges, dtype=torch.float64)
    return SpectralAxis(coords[:-1] + coords.diff() / 2, unit, kind, bin_edges=coords)


def test_read_single_vector_spectrum_with_standard_errors(tmp_path) -> None:
    path = tmp_path / "vector.fits"
    values = torch.tensor([[4.0, 6.0, 3.0, 7.0]], dtype=torch.float64)
    wave = torch.tensor([[5000.0, 5000.01, 5000.02, 5000.03]], dtype=values.dtype)
    error = torch.tensor([[0.5, 2.0, -1.0, torch.inf]], dtype=values.dtype)
    torchfits.HDUList(
        [
            torchfits.TensorHDU(
                torch.empty(0), header=torchfits.Header({"SPECSYS": "BARYCENT"})
            ),
            torchfits.TableHDU(
                {"WAVE": wave, "FLUX": values, "ERR": error},
                header=torchfits.Header({"TUNIT1": "Angstrom"}),
            ),
        ]
    ).write(str(path))
    spec = SpectralReader.read_spectrum_1d(
        str(path), 1, wave_col="WAVE", error_col="ERR"
    )
    torch.testing.assert_close(spec.flux, values[0])
    torch.testing.assert_close(spec.spectral_axis.values, wave[0])
    torch.testing.assert_close(spec.ivar, values.new_tensor([4.0, 0.25, 0.0, 0.0]))
    assert spec.spectral_axis.spectral_frame == "BARYCENT"


def test_one_source_agrees_across_extracted_spectrum_cube_and_passband() -> None:
    wave = torch.arange(5000, 5013, dtype=torch.float64)
    spectrum = 2 + 0.25 * (wave - wave[0])
    profile = wave.new_tensor([[0.05, 0.20, 0.05], [0.15, 0.40, 0.15]])
    data = spectrum[:, None, None] * profile
    axis = SpectralAxis(wave, "Angstrom", "WAVE")
    cube = DataCube(data, axis, ivar=torch.ones_like(data))
    aperture = cube.aperture_spectrum(torch.ones_like(profile))
    detector = data.flatten(1).mT
    extraction = extract_aperture(
        detector, torch.ones_like(detector), profile=profile.reshape(-1, 1)
    )
    torch.testing.assert_close(aperture.flux, spectrum)
    torch.testing.assert_close(extraction.flux, spectrum)
    limits = wave[[2, -3]]
    lower, upper = (float(x) for x in limits)
    band = Passband(limits, torch.ones_like(limits))
    virtual_measurement = synthetic_photometry(
        wave, extraction.flux, band, weighting="energy"
    )
    cube_integral = aperture.moments(lower=lower, upper=upper).integral
    assert virtual_measurement.valid and cube_integral.mask
    torch.testing.assert_close(
        virtual_measurement.value, cube_integral.value / (upper - lower)
    )


def test_conservative_spectrum_rebin_retains_covariance_over_coordinate_change():
    source = _axis([1.0, 2.0, 4.0], unit="m")
    frequency = _axis(
        299_792_458.0 / torch.tensor([1.0, 1.5, 3.0, 4.0], dtype=torch.float64),
        "FREQ",
        "Hz",
    )
    values = torch.tensor([2.0, 3.0], dtype=torch.float64)
    spectrum = Spectrum1D(
        values,
        source,
        ivar=torch.ones_like(values),
        dq=torch.tensor([1, 4], dtype=torch.uint8),
    )
    rebinned = spectrum.rebin(frequency, value_unit="W/m2/Hz")
    assert rebinned.mask is not None and rebinned.mask.all()
    assert rebinned.dq is not None and rebinned.dq.tolist() == [1, 5, 4]
    moments = rebinned.moments()
    assert moments.integral.value == 8
    assert moments.integral.variance == 5


def test_datacube_quality_handoff_and_aperture():
    data = torch.arange(12.0, dtype=torch.float64).reshape(3, 2, 2)
    axis = _axis([500.0, 501.0, 503.0, 505.0])
    metadata = BandMetadataTable(
        torch.arange(3),
        axis.values,
        axis.edges()[:-1],
        axis.edges()[1:],
        torch.ones(3, dtype=torch.int64),
        torch.ones(3),
        (None, None, None),
    )
    valid = torch.ones_like(data, dtype=torch.bool)
    valid[1, 0, 0] = False
    flags = (~valid).to(torch.int16) * 16

    class Covariance:
        def apply_covariance(self, value):
            return value + value.sum()

    cube = CubeResult(
        axis,
        metadata,
        data,
        torch.ones_like(data),
        {"BUNIT": "Jy"},
        WCS({"NAXIS": 2}),
        inverse_variance=torch.full_like(data, 0.5),
        dq=flags,
        usability_mask=valid,
        covariance=Covariance(),
    ).to_data_cube()
    assert cube.value_unit == "Jy" and cube.covariance is not None
    assert torch.equal(cube.mask, valid) and torch.equal(cube.dq, flags)
    sightline = cube.extract_spectrum(0, 0)
    torch.testing.assert_close(
        sightline.dq, torch.tensor([0, 16, 0], dtype=torch.int16)
    )
    slab = cube.spectral_slab(500.25, 502.0)
    assert slab.n_spectral == 2 and slab.covariance is not None
    aperture = cube.aperture_spectrum(torch.full((2, 2), 0.5, dtype=torch.float64))
    expected = (torch.where(valid, data, 0) * 0.5).sum((1, 2))
    torch.testing.assert_close(aperture.flux, expected)
    assert aperture.coverage is not None and aperture.coverage[1] == 0.75
    scale = axis.channel_widths()[:, None, None] * valid * 0.5
    exact = scale.square().sum() + scale.sum().square()
    torch.testing.assert_close(aperture.moments().integral.variance, exact)


def test_stokes_radio_fits_and_beam_temperature(tmp_path):
    shape = (2, 3, 2, 2)
    values = torch.ones(shape, dtype=torch.float64)
    values[1] *= -1
    path = str(tmp_path / "polarized.fits")
    torchfits.write(
        path,
        values,
        header={
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CTYPE3": "FREQ",
            "CTYPE4": "STOKES",
            "CUNIT3": "Hz",
            "CRPIX3": 1.0,
            "CRVAL3": 1.4e9,
            "CDELT3": -1.0e6,
            "CRPIX4": 1.0,
            "CRVAL4": 1.0,
            "CDELT4": 1.0,
            "BUNIT": "Jy/beam",
            "BMAJ": 0.01,
            "BMIN": 0.005,
            "BPA": 30.0,
            "SPECSYS": "LSRK",
        },
    )
    cube = SpectralReader.read_data_cube(path)
    assert cube.spectral_axis_index == 1 and cube.stokes_axis_index == 0
    assert cube.stokes_codes is not None and cube.stokes_codes.tolist() == [1, 2]
    assert (
        cube.spectral_axis.direction == -1
        and cube.spectral_axis.spectral_frame == "LSRK"
    )
    assert cube.beam is not None and cube.beam.is_scalar
    kcube = cube.to_brightness_temperature()
    assert kcube.value_unit == "K" and kcube.mask is not None and kcube.mask.all()
    torch.testing.assert_close(kcube.data[0], -kcube.data[1])
    torch.testing.assert_close(
        kcube.extract_spectrum(0, 0, stokes_index=1).flux, kcube.data[1, :, 0, 0]
    )
    assert kcube.moments().integral.value.shape == (2, 2, 2)


def test_cube_per_sightline_grid_rebins_without_conflating_local_widths():
    axis = _axis([1.0, 2.0, 3.0])
    grid = torch.tensor([[[1.0, 2.0, 3.0], [1.0, 1.5, 3.0]]], dtype=torch.float64)
    data = torch.tensor([[[2.0, 4.0], [2.0, 2.0]]], dtype=torch.float64)
    cube = DataCube(data, axis, spectral_axis_index=2, spectral_edge_map=grid)
    out = cube.rebin(_axis([1.0, 3.0]))
    torch.testing.assert_close(
        out.data, torch.tensor([[[3.0], [2.0]]], dtype=data.dtype)
    )
    torch.testing.assert_close(
        cube.extract_spectrum(0, 1).spectral_axis.edges(), grid[0, 1]
    )


def test_torchfits_per_channel_restoring_beams_and_quality(tmp_path):
    path = str(tmp_path / "changing-beams.fits")
    image = torch.ones((2, 1, 1), dtype=torch.float64)
    header = torchfits.Header(
        {
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CTYPE3": "FREQ",
            "CUNIT3": "Hz",
            "CRVAL3": 100.0e9,
            "CRPIX3": 1.0,
            "CDELT3": 10.0e9,
            "BUNIT": "Jy/beam",
        }
    )
    beams = torchfits.TableHDU(
        {
            "CHAN": torch.tensor([1, 0]),
            "POL": torch.tensor([0, 0]),
            "BMAJ": torch.tensor([2.0, 1.0], dtype=image.dtype),
            "BMIN": torch.tensor([1.0, 0.5], dtype=image.dtype),
            "BPA": torch.tensor([10.0, 20.0], dtype=image.dtype),
        },
        header=torchfits.Header(
            {
                "EXTNAME": "BEAMS",
                "TUNIT3": "arcsec",
                "TUNIT4": "arcsec",
                "TUNIT5": "deg",
            }
        ),
    )
    torchfits.HDUList(
        [
            torchfits.TensorHDU(data=image, header=header),
            torchfits.TensorHDU(
                data=image * 0.5, header=torchfits.Header({"EXTNAME": "VAR"})
            ),
            torchfits.TensorHDU(
                data=torch.tensor([0, 4], dtype=torch.int16).reshape_as(image),
                header=torchfits.Header({"EXTNAME": "DQ"}),
            ),
            beams,
        ]
    ).write(path)
    cube = SpectralReader.read_data_cube(path, variance_hdu="VAR", dq_hdu="DQ")
    assert cube.beam is not None and not cube.beam.is_scalar
    torch.testing.assert_close(
        cube.beam.major_deg, torch.tensor([1.0, 2.0], dtype=image.dtype) / 3600
    )
    torch.testing.assert_close(cube.ivar, 2 * image)
    assert cube.dq is not None and cube.dq.reshape(-1).tolist() == [0, 4]
    kelvin = cube.to_brightness_temperature()
    assert kelvin.data[0] > 4 * kelvin.data[1]


def test_lazy_and_ragged_batch_budget_with_stable_ids():
    batch = SpectralBatch(
        torch.arange(20.0).reshape(5, 4),
        torch.arange(5.0),
        ivar=torch.ones((5, 4)),
        source_ids=torch.arange(5),
    )
    blocks = list(
        iter_spectral_batches([batch], max_bytes=120, workspace_bytes_per_row=10)
    )
    assert [x.values.shape[0] for x in blocks] == [2, 2, 1]
    assert all(x.edges is batch.edges for x in blocks)
    with pytest.raises(ValueError, match="one spectrum"):
        list(iter_spectral_batches([batch], max_bytes=30))
    offsets = torch.tensor([0, 1, 3, 4])
    packed = list(
        iter_packed_spectra(
            torch.tensor([2.0, 3.0, 7.0, 4.0]),
            torch.tensor([0.0, 2.0, 1.0, 2.0, 4.0, 7.0, 8.0]),
            offsets,
            max_bytes=72,
        )
    )
    output = {}
    for block in packed:
        assert block.source_ids is not None
        integral = plan_spectral_rebin(
            block.edges, block.edges[:, [0, -1]], output_kind="integral"
        ).apply(block.values)
        output.update(
            zip(block.source_ids.tolist(), integral.squeeze(-1).tolist(), strict=True)
        )
    assert output == {0: 4.0, 1: 17.0, 2: 4.0}
