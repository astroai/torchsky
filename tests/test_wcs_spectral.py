import pytest
import torch

import torchsky
from torchsky.wcs.spectral import (
    air_wavelength_to_vacuum,
    convert_spectral,
    frequency_to_spectral,
    spectral_to_frequency,
    vacuum_wavelength_to_air,
)
from torchsky.spectral import (
    SpectralAxis,
    spectral_axis_from_header,
    spectral_bin_edges_from_header,
)


def _wave_1d_header() -> dict[str, float | int | str]:
    return {
        "NAXIS": 1,
        "CTYPE1": "WAVE",
        "CRPIX1": 1.0,
        "CRVAL1": 4000.0,
        "CDELT1": 10.0,
    }


def _cube_header() -> dict[str, float | int | str]:
    return {
        "NAXIS": 3,
        "CTYPE1": "RA---TAN",  # type: ignore
        "CTYPE2": "DEC--TAN",  # type: ignore
        "CTYPE3": "WAVE",
        "CRPIX1": 32.0,
        "CRPIX2": 32.0,
        "CRPIX3": 1.0,
        "CRVAL1": 180.0,
        "CRVAL2": 0.0,
        "CRVAL3": 5000.0,
        "CDELT1": -0.01,  # type: ignore
        "CDELT2": 0.01,
        "CDELT3": 2.0,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_wcs_spectral_1d_cuda_matches_cpu() -> None:
    header = _wave_1d_header()
    cpu = torchsky.WCS(header)
    gpu = torchsky.WCS(header).to("cuda")
    pixels = torch.tensor([[0.0], [1.0], [10.0], [25.0]], dtype=torch.float64)
    world_c = cpu.pixel_to_world(pixels, origin=0)
    world_g = gpu.pixel_to_world(pixels.cuda(), origin=0)
    assert world_g.device.type == "cuda"
    torch.testing.assert_close(world_g.cpu(), world_c, atol=1e-12, rtol=0.0)
    pix_g = gpu.world_to_pixel(world_g, origin=0)
    torch.testing.assert_close(pix_g.cpu(), pixels, atol=1e-9, rtol=0.0)


def test_spectral_redshift_and_rest_wavelength_roundtrip() -> None:
    rest_wave = 656.28e-9
    z = torch.tensor([0.0, 0.1, 1.5], dtype=torch.float64)

    freq = spectral_to_frequency(z, "ZOPT", rest_wavelength=rest_wave)
    z_back = frequency_to_spectral(freq, "ZOPT", rest_wavelength=rest_wave)
    wave = frequency_to_spectral(freq, "WAVE", unit="m")

    torch.testing.assert_close(z_back, z)
    torch.testing.assert_close(wave, torch.as_tensor(rest_wave) * (1.0 + z))


def test_spectral_air_wavelength_roundtrip_and_conversion() -> None:
    air = torch.tensor([5000.0, 6563.0, 10000.0], dtype=torch.float64)
    vac = air_wavelength_to_vacuum(air, unit="Angstrom")
    air_back = vacuum_wavelength_to_air(vac, unit="Angstrom")

    assert torch.all(vac > air)
    torch.testing.assert_close(air_back, air, rtol=1e-12, atol=1e-8)

    freq = spectral_to_frequency(air, "AWAV", unit="Angstrom")
    air_from_freq = frequency_to_spectral(freq, "AWAV", unit="Angstrom")
    torch.testing.assert_close(air_from_freq, air, rtol=1e-12, atol=1e-8)


def test_wcs_spectral_convenience_uses_header_rest_frequency() -> None:
    header = {
        "NAXIS": 1,
        "CTYPE1": "VRAD",
        "CUNIT1": "km/s",
        "CRPIX1": 1.0,
        "CRVAL1": 0.0,
        "CDELT1": 10.0,
        "RESTFRQ": 1420.40575177e6,
    }
    wcs = torchsky.WCS(header)
    velocity = torch.tensor([0.0, 100.0], dtype=torch.float64)
    freq = wcs.spectral_to_frequency(velocity)
    velocity_back = wcs.frequency_to_spectral(freq)

    assert wcs.spectral_axis_indices == (0,)
    torch.testing.assert_close(velocity_back, velocity)


_SUPPORTED_COMPOUND_CASES = [
    "FREQ-F2F",
    "FREQ-W2F",
    "FREQ-A2F",
    "FREQ-V2F",
    "WAVE-F2W",
    "WAVE-W2W",
    "WAVE-A2W",
    "WAVE-V2W",
    "AWAV-F2A",
    "AWAV-W2A",
    "AWAV-A2A",
    "AWAV-V2A",
    "VELO-F2V",
    "VELO-W2V",
    "VELO-A2V",
    "VELO-V2V",
]


def _compound_header(ctype: str) -> dict[str, float | int | str]:
    stype = ctype.split("-", 1)[0]
    header: dict[str, float | int | str] = {
        "NAXIS": 1,
        "NAXIS1": 128,
        "CTYPE1": ctype,
        "CRPIX1": 1.0,
        "RESTFRQ": 1.42040575177e9,
    }
    if stype == "FREQ":
        header.update({"CRVAL1": 1.420e9, "CDELT1": 1.0e5, "CUNIT1": "Hz"})
    elif stype in {"WAVE", "AWAV"}:
        header.update({"CRVAL1": 0.21, "CDELT1": 1.0e-4, "CUNIT1": "m"})
    elif stype == "VELO":
        header.update({"CRVAL1": 10.0, "CDELT1": 0.1, "CUNIT1": "m/s"})
    elif stype == "ENER":
        header.update({"CRVAL1": 9.407e-25, "CDELT1": 6.626e-29, "CUNIT1": "J"})
    elif stype == "WAVN":
        header.update({"CRVAL1": 4.737, "CDELT1": 0.01, "CUNIT1": "m-1"})
    elif stype == "ZOPT":
        header.update({"CRVAL1": 0.0, "CDELT1": 1.0e-4})
    elif stype == "BETA":
        header.update({"CRVAL1": 0.0, "CDELT1": 1.0e-6})
    return header


def test_wcs_spectral_zopt_and_beta_compound_roundtrip() -> None:
    for ctype in (
        "FREQ-Z2F",
        "FREQ-B2F",
        "FREQ-N2F",
        "FREQ-E2F",
        "ENER-F2E",
        "WAVN-F2N",
    ):
        header = _compound_header(ctype)
        twcs = torchsky.WCS(header)
        pixels = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
        world = twcs.pixel_to_world(pixels)
        back = twcs.world_to_pixel(world)
        assert torch.isfinite(world).all()
        torch.testing.assert_close(back, pixels, atol=1e-8, rtol=0.0)


@pytest.mark.parametrize("ctype", ["WAVE-F2W", "FREQ-W2F"])
def test_wcs_spectral_compound_reciprocal_singular_domain_nan(ctype: str) -> None:
    header = {
        "NAXIS": 1,
        "CTYPE1": ctype,
        "CRPIX1": 1.0,
        "CRVAL1": 10.0,
        "CDELT1": 0.1,
    }
    wcs = torchsky.WCS(header)

    singular_world = wcs.pixel_to_world(
        torch.tensor([[100.0]], dtype=torch.float64), origin=0
    )
    singular_pixel = wcs.world_to_pixel(
        torch.tensor([[0.0]], dtype=torch.float64), origin=0
    )

    assert torch.isnan(singular_world).all()
    assert torch.isnan(singular_pixel).all()


def _grism_header(ctype: str) -> dict[str, float | int | str]:
    if ctype.startswith("FREQ"):
        crval = 6.0e14
        cdelt = 1.0e9
        cunit = "Hz"
    else:
        crval = 5.0e-7
        cdelt = 1.0e-9
        cunit = "m"
    return {
        "NAXIS": 1,
        "NAXIS1": 128,
        "CTYPE1": ctype,
        "CUNIT1": cunit,
        "CRPIX1": 1.0,
        "CRVAL1": crval,
        "CDELT1": cdelt,
        "PV1_0": 300000.0,
        "PV1_1": 1.0,
        "PV1_2": 15.0,
        "PV1_3": 1.5,
        "PV1_4": -1.0e5,
        "PV1_5": 0.0,
        "PV1_6": 10.0,
    }


def test_specsys_is_preserved_not_applied() -> None:
    base = {
        "NAXIS": 1,
        "CTYPE1": "FREQ",
        "CUNIT1": "Hz",
        "CRPIX1": 1.0,
        "CRVAL1": 1.42e9,
        "CDELT1": 1.0e5,
        "RESTFRQ": 1.42040575177e9,
    }
    with_sys = dict(base)
    with_sys["SPECSYS"] = "LSRK"
    pixels = torch.tensor([[0.0], [3.0], [10.0]], dtype=torch.float64)
    w_plain = torchsky.WCS(base)
    w_sys = torchsky.WCS(with_sys)
    torch.testing.assert_close(
        w_sys.pixel_to_world(pixels, origin=0),
        w_plain.pixel_to_world(pixels, origin=0),
        atol=0.0,
        rtol=0.0,
    )
    assert w_sys.wcs_params.get("SPECSYS") == "LSRK"


def test_unknown_spectral_algorithm_raises() -> None:
    with pytest.raises(ValueError, match="unsupported FITS spectral algorithm"):
        torchsky.WCS(
            {
                "NAXIS": 1,
                "CTYPE1": "WAVE-FOO",
                "CRPIX1": 1.0,
                "CRVAL1": 5000.0,
                "CDELT1": 1.0,
            }
        )


def test_convert_spectral_frequency_to_radio_velocity() -> None:
    rest_hz = 1420.40575177e6
    freq = torch.tensor([rest_hz, 1.419e9], dtype=torch.float64)
    radio_km_s = convert_spectral(
        freq, "FREQ", "VRAD", to_unit="km/s", rest_frequency=rest_hz
    )
    expected = frequency_to_spectral(freq, "VRAD", unit="km/s", rest_frequency=rest_hz)
    torch.testing.assert_close(radio_km_s, expected)


@pytest.mark.parametrize(
    ("kind", "unit", "reference", "step"),
    [
        ("FREQ", "Hz", 1.4e9, 1e6),
        ("ENER", "J", 1e-20, 1e-22),
        ("WAVN", "m-1", 650.0, 8.0),
        ("VRAD", "m/s", 200.0, -20.0),
        ("WAVE", "m", 6e-7, 5e-9),
        ("VOPT", "m/s", 300.0, 20.0),
        ("ZOPT", "", 0.2, 0.01),
        ("AWAV", "m", 6e-7, 5e-9),
        ("VELO", "m/s", 400.0, 20.0),
        ("BETA", "", 0.1, 0.01),
    ],
)
def test_spectral_alternate_types_si_units_and_boundaries(
    kind, unit, reference, step
) -> None:
    header = {
        "NAXIS": 1,
        "NAXIS1": 4,
        "CTYPE1": "FREQ",
        "RESTFRQ": 1e8,
        "CTYPE1A": kind,
        "CRPIX1A": 2,
        "CRVAL1A": reference,
        "CDELT1A": step,
        "RESTWAVA": 0.25,
        "SPECSYSA": "BARYCENT",
        "SSYSOBSA": "TOPOCENT",
        "SSYSSRCA": "BARYCENT",
        "VELOSYSA": 25000.0,
        "ZSOURCEA": 0.1,
    }
    axis, index = spectral_axis_from_header(header, key="a")
    assert (axis.type, axis.unit, index) == (kind, unit, 0)
    assert axis.rest_frequency == pytest.approx(299792458.0 / 0.25)
    assert axis.rest_wavelength == 0.25
    assert axis.spectral_frame == "BARYCENT" and axis.observer_frame == "TOPOCENT"
    assert axis.source_frame == "BARYCENT" and axis.observer_velocity == 25000.0
    assert axis.redshift == 0.1
    torch.testing.assert_close(
        axis.values, reference + step * (torch.arange(4, dtype=torch.float64) - 1)
    )
    expected = reference + step * (torch.arange(5, dtype=torch.float64) - 1.5)
    torch.testing.assert_close(axis.edges(), expected, rtol=2e-15, atol=0)
    assert axis.to(dtype=torch.float32).spectral_frame == "BARYCENT"
    header_copy = torchsky.WCS(header, key="A").to_header()
    for card in (
        "RESTWAVA",
        "SPECSYSA",
        "SSYSOBSA",
        "SSYSSRCA",
        "VELOSYSA",
        "ZSOURCEA",
    ):
        assert header_copy[card] == header[card]


@pytest.mark.parametrize(
    ("ctype", "velref", "kind", "frame"),
    [
        ("VELO-LSR", 257, "VRAD", "LSRK"),
        ("VELO-LSR", 0, "VOPT", "LSRK"),
        ("FREQ-HEL", 3, "FREQ", "TOPOCENT"),
        ("FELO-HEL", 0, "VOPT-F2W", "BARYCENT"),
    ],
)
def test_aips_spectral_translation_matches_wcslib(ctype, velref, kind, frame) -> None:
    from astropy.wcs import FITSFixedWarning, WCS

    header = {
        "NAXIS": 1,
        "NAXIS1": 3,
        "CTYPE1": ctype,
        "CRPIX1": 1.0,
        "CRVAL1": 1.4e9 if ctype.startswith("FREQ") else 1.0e5,
        "CDELT1": -2000.0,
        "VELREF": velref,
        "RESTFRQ": 1.42e9,
    }
    with pytest.warns(FITSFixedWarning):
        oracle = WCS(header)
    axis, _ = spectral_axis_from_header(header)
    assert axis.type == kind.split("-")[0] and axis.spectral_frame == frame
    assert torchsky.WCS(header).to_header()["CTYPE1"] == oracle.wcs.ctype[0] == kind
    pixels = torch.arange(3, dtype=torch.float64).unsqueeze(-1)
    expected = torch.from_numpy(oracle.wcs_pix2world(pixels.numpy(), 0)[:, 0])
    torch.testing.assert_close(axis.values, expected, rtol=1e-11, atol=2e-7)


@pytest.mark.parametrize("algorithm", ["WAVE-LOG", "WAVE-F2W", "AWAV-GRA", "WAVE-GRI"])
def test_nonlinear_wcs_alternate_grism_and_edges_match_wcslib(algorithm: str) -> None:
    from astropy.wcs import WCS

    header = {"NAXIS": 1, "NAXIS1": 8, "CTYPE1": "FREQ"}
    alt_header = _grism_header(algorithm)
    # The FITS default refraction index is one even when other PV cards exist.
    del alt_header["PV1_3"]
    header.update(
        {
            f"{card}A": value
            for card, value in alt_header.items()
            if not card.startswith("NAXIS")
        }
    )
    oracle = WCS(header, key="A")
    pix = torch.arange(9, dtype=torch.float64).unsqueeze(-1) - 0.5
    expected = torch.from_numpy(oracle.wcs_pix2world(pix.numpy(), 0)[:, 0])
    with torch.inference_mode():
        edges, _ = spectral_bin_edges_from_header(header, key="A")
    torch.testing.assert_close(edges, expected, rtol=3e-12, atol=0)


def test_spectral_descending_single_channel_has_nonzero_edges() -> None:
    header = {
        "NAXIS": 1,
        "NAXIS1": 1,
        "CTYPE1": "FREQ",
        "CRPIX1": 1,
        "CRVAL1": 10,
        "CDELT1": -2,
    }
    axis, _ = spectral_axis_from_header(header)
    assert axis.direction == -1
    torch.testing.assert_close(
        axis.edges(), torch.tensor([11.0, 9.0], dtype=torch.float64)
    )


def test_spectral_frame_fits_and_vector_corrections() -> None:
    # Paper III Table 15, barycentric to topocentric frequency at the fiducial sightline.
    bary = SpectralAxis(
        torch.tensor([1.37847121643e9], dtype=torch.float64),
        "Hz",
        "FREQ",
        bin_edges=torch.tensor(
            [1.378422392555e9, 1.378520040305e9], dtype=torch.float64
        ),
        spectral_frame="BARYCENT",
        observer_frame="TOPOCENT",
        observer_velocity=26108.0,
        source_frame="BARYCENT",
        redshift=0.2,
    )
    topo = bary.to_frame("TOPOCENT")
    assert topo.values[0].item() == pytest.approx(1.37835117405e9, abs=1.0, rel=0.0)
    source = bary.to_frame("SOURCE")
    torch.testing.assert_close(source.values, 1.2 * bary.values)
    torch.testing.assert_close(source.to_frame("BARYCENT").edges(), bary.edges())

    direction = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    frames = {
        "BARYCENT": torch.zeros_like(direction),
        "TOPOCENT": torch.tensor([0.0, 0.6 * 299792458.0, 0.0], dtype=torch.float64),
    }
    shifted = bary.to_frame(
        "TOPOCENT", direction_icrs=direction, frame_velocity=frames.__getitem__
    )
    torch.testing.assert_close(shifted.values, 1.25 * bary.values)
    torch.testing.assert_close(shifted.edges(), 1.25 * bary.edges())
    restored = shifted.to_frame(
        "BARYCENT", direction_icrs=direction, frame_velocity=frames.__getitem__
    )
    torch.testing.assert_close(restored.values, bary.values)


def test_cube_writer_preserves_exact_spectral_edges_and_metadata(tmp_path) -> None:
    import torchfits

    from torchsky.spectral import SpectralReader, write_cube_fits

    path = tmp_path / "spectral-edges.fits"
    axis = SpectralAxis(
        torch.tensor([300.0, 310.0, 320.0], dtype=torch.float64),
        "km/s",
        "VRAD",
        rest_wavelength=0.21,
        spectral_frame="BARYCENT",
        observer_frame="TOPOCENT",
        observer_velocity=25e3,
        bin_edges=torch.tensor([297.0, 305.0, 314.0, 330.0], dtype=torch.float64),
    )
    header = write_cube_fits(
        str(path),
        torch.zeros(3, 2, 2),
        spatial_header={
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CD1_1": -0.01,
            "CD2_2": 0.01,
        },
        spectral_axis=axis,
        allow_nonuniform=True,
        nonuniform_fallback="table",
    )
    assert header["CD3_3"] == 1 and header["CRVAL3"] == 1
    assert header["CTYPE3"] == "VRAD-TAB"
    with torchfits.open(str(path)) as hdul:
        table = hdul["WCS-TAB"]
        assert table.header["NAXIS2"] == 1
        assert table.header["TDIM1"] == "(1,7)"
    cube = SpectralReader.read_data_cube(str(path))
    torch.testing.assert_close(cube.spectral_axis.values, axis.values)
    torch.testing.assert_close(cube.spectral_axis.edges(), axis.edges())
    assert cube.spectral_axis.spectral_frame == "BARYCENT"
    assert cube.spectral_axis.observer_velocity == 25e3
    assert cube.spectral_axis.rest_wavelength == 0.21
    assert cube.spatial_wcs is not None


def test_original_torchsky_scalar_table_remains_readable(tmp_path) -> None:
    import torchfits
    from torchfits.hdu import HDUList, Header, TableHDU, TensorHDU

    path = tmp_path / "original-tab.fits"
    # The original writer put the physical values in CRVAL/CDELT and used
    # one scalar table row per channel.
    cards = Header(
        {
            "CTYPE3": "WAVE-TAB",
            "CUNIT3": "Angstrom",
            "CRPIX3": 1.0,
            "CRVAL3": 4000.0,
            "CDELT3": 133.33333333333334,
            "PS3_0": "WCS-TAB",
            "PS3_1": "WAVE",
        }
    )
    samples = torch.tensor([4000.0, 4150.0, 4220.0, 4400.0], dtype=torch.float64)
    table = TableHDU({"WAVE": samples}, header=Header({"EXTNAME": "WCS-TAB"}))
    HDUList([TensorHDU(torch.zeros(4, 2, 2), header=cards), table]).write(str(path))
    with torchfits.open(str(path)) as hdul:
        axis, index = spectral_axis_from_header(dict(hdul[0].header), tables=hdul)
    assert index == 0
    torch.testing.assert_close(axis.values, samples)
    torch.testing.assert_close(
        axis.edges(),
        torch.tensor([3925.0, 4075.0, 4185.0, 4310.0, 4490.0], dtype=torch.float64),
    )


@pytest.mark.parametrize(
    ("kind", "valid", "invalid"),
    [
        ("VRAD", [-2.0 * 299792458.0, 0.0], [299792458.0, torch.inf]),
        ("VOPT", [0.0, 2.0 * 299792458.0], [-299792458.0, -torch.inf]),
        ("VELO", [-2.0e8, 2.0e8], [-299792458.0, 299792458.0]),
        ("BETA", [-0.5, 0.5], [-1.0, 1.0]),
        ("ZOPT", [-0.5, 0.5], [-1.0, -2.0]),
    ],
)
def test_signed_spectral_conversion_domains(kind, valid, invalid) -> None:
    coords = torch.tensor([*valid, *invalid], dtype=torch.float64)
    frequency = spectral_to_frequency(coords, kind, rest_frequency=1.42e9)
    assert torch.all(frequency[:2] > 0)
    assert torch.isnan(frequency[2:]).all()
    restored = frequency_to_spectral(frequency[:2], kind, rest_frequency=1.42e9)
    torch.testing.assert_close(restored, coords[:2])


def test_relativistic_spectral_inverse_handles_extreme_frequency_ratios() -> None:
    frequencies = torch.tensor([1e-250, 1.0, 1e250], dtype=torch.float64)
    beta = frequency_to_spectral(frequencies, "BETA", rest_frequency=1.0)
    torch.testing.assert_close(
        beta, torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64)
    )


def test_spectral_wcs_from_vector_table_alternate_header() -> None:
    header = {
        "XTENSION": "BINTABLE",
        "NAXIS": 2,
        "NAXIS1": 40,
        "NAXIS2": 20,
        "TFIELDS": 2,
        "TFORM2": "5D",
        "TDIM2": "(5)",
        "WCAX2A": 1,
        "1CTYP2": "FREQ",
        "1CTY2A": "WAVE-LOG",
        "1CUN2A": "nm",
        "1CNA2A": "Wavelength",
        "1CRP2A": 1,
        "1CRV2A": 520.0,
        "1CDE2A": 10.0,
        "RWAV2A": 0.21,
        "RESTWAVA": 0.23,
        "SPEC2A": "BARYCENT",
        "SOBS2A": "TOPOCENT",
        "VSYS2A": 12345.0,
        "OBSGX2": 1601e3,
        "MJD-AVG": 51085.98,
    }
    wcs = torchsky.WCS.from_table_header(header, 2, key="a")
    pixels = torch.arange(5, dtype=torch.float64)
    expected = 520.0 * torch.exp(pixels * (10 / 520))
    assert wcs.pixel_shape == (5,)
    assert wcs.world_axis_names == ("Wavelength",)
    assert wcs.world_axis_units == ("nm",)
    torch.testing.assert_close(wcs.pixel_to_world(pixels), expected)
    torch.testing.assert_close(wcs.world_to_pixel(expected), pixels)
    cards = wcs.to_header()
    assert cards["RESTWAV"] == 0.21 and cards["VELOSYS"] == 12345.0
    assert cards["OBSGEO-X"] == 1601e3 and cards["MJD-AVG"] == 51085.98


def test_spectral_wcs_from_explicit_pixel_list_columns() -> None:
    header = {
        "TFIELDS": 7,
        "TCTY3A": "X",
        "TCRP3A": 1,
        "TCTY7A": "FREQ",
        "TCUN7A": "MHz",
        "TCRP7A": 1,
        "TCRV7A": 100.0,
        "TCDE7A": 5.0,
        "TP7_3A": 0.4,
        "SPEC3A": "LSRK",
        "SPEC7A": "BARYCENT",
        "RFRQ7A": 1.42e9,
    }
    wcs = torchsky.WCS.from_table_header(header, (3, 7), key="A")
    pixels = torch.tensor([[1.0, 1.0], [3.0, 2.0]], dtype=torch.float64)
    expected = torch.tensor([[0.0, 100.0], [2.0, 109.0]], dtype=torch.float64)
    torch.testing.assert_close(wcs.pixel_to_world(pixels, origin=1), expected)
    torch.testing.assert_close(wcs.world_to_pixel(expected, origin=1), pixels)
    assert wcs.wcs_params["SPECSYS"] == "BARYCENT"
    assert wcs.wcs_params["RESTFRQ"] == 1.42e9


def test_spectral_wcs_from_table_vector_with_row_coordinate_cells() -> None:
    header = {
        "TFIELDS": 4,
        "TFORM4": "3D",
        "1CTYP4": "WAVE-TAB",
        "1CUNI4": "Angstrom",
        "1S4_1": "WAVELENGTH",
    }
    wavelength = torch.tensor([5000.0, 5300.0, 5500.0], dtype=torch.float64)
    wcs = torchsky.WCS.from_table_header(header, 4, tables={"WAVELENGTH": wavelength})
    pixels = torch.arange(3, dtype=torch.float64)
    torch.testing.assert_close(wcs.pixel_to_world(pixels), wavelength)
    torch.testing.assert_close(wcs.world_to_pixel(wavelength), pixels)


def test_vector_table_wcs_greenbank_scalar_and_array_cells() -> None:
    cards = {
        "XTENSION": "BINTABLE",
        "TFIELDS": 6,
        "TFORM2": "128D",
        "TTYPE1": "1CRP2A",
        "TFORM1": "D",
        "TTYPE3": "1V2_XA",
        "TFORM3": "7D",
        "TDIM3": "(7)",
        "TTYPE4": "1CNA2A",
        "TFORM4": "20A",
        "TTYPE5": "RWAV2A",
        "TFORM5": "D",
        "1CTY2A": "WAVE-GRI",
        "1CUN2A": "m",
        "1CRV2A": 5e-7,
        "1CDE2A": 1e-9,
    }
    parameters = torch.tensor(
        [300000.0, 1.0, 15.0, 1.5, -1e5, 0.0, 10.0], dtype=torch.float64
    )
    row = {
        "1crp2a": torch.tensor(3.0, dtype=torch.float64),
        "1V2_XA": parameters,
        "1CNA2A": b"Wavelength  ",
        "RWAV2A": 5e-7,
        "1CDE2A": 10.0,
    }
    wcs = torchsky.WCS.from_table_header(cards, 2, key="A", tables=row)
    expected_cards = _grism_header("WAVE-GRI")
    expected_cards["CRPIX1"] = 3.0
    expected = torchsky.WCS(expected_cards)
    pixels = torch.tensor([[2.0], [3.0], [20.0]], dtype=torch.float64)
    torch.testing.assert_close(
        wcs.pixel_to_world(pixels), expected.pixel_to_world(pixels), rtol=0, atol=0
    )
    assert wcs.world_axis_names == ("Wavelength",)
    assert wcs.wcs_params["RESTWAV"] == 5e-7
    assert (
        wcs.wcs_params["CDELT1"] == 1e-9
    )  # Undeclared row values cannot override header cards.
    serialized = wcs.to_header()
    for index, value in enumerate(parameters.tolist()):
        assert serialized[f"PV1_{index}"] == value


def test_vector_table_wcs_cross_reference_uses_alternate_target_and_selected_row() -> (
    None
):
    cards = {
        "XTENSION": "BINTABLE",
        "TFIELDS": 8,
        "TFORM1": "3D",
        "TFORM2": "3D",
        "TFORM3": "3D",
        "TTYPE4": "WCSX2A",
        "TFORM4": "16A",
        "TTYPE5": "WCST1B",
        "TFORM5": "16A",
        "TTYPE6": "WCST3C",
        "TFORM6": "16A",
        "TTYPE7": "WAVELENGTH",
        "TFORM7": "3D",
        "TTYPE8": "1CRV3C",
        "TFORM8": "D",
        "1CTY1B": "WAVE-TAB",
        "1CUN1B": "nm",
        "1S1_1B": "WAVELENGTH",
        "1CTY3C": "FREQ",
        "1CUN3C": "MHz",
        "1CRP3C": 1.0,
        "1CDE3C": 10.0,
        "1CTYP2": "FREQ",  # Another version of the referring column is valid.
    }
    wavelength = torch.tensor([400.0, 460.0, 600.0], dtype=torch.float64)
    row = {
        "WCSX2A": "Shared",
        "WCST1B": b"Shared  ",
        "WCST3C": "other",
        "WAVELENGTH": wavelength,
    }
    first = torchsky.WCS.from_table_header(cards, 2, key="A", tables=row)
    pixels = torch.arange(3, dtype=torch.float64)
    torch.testing.assert_close(first.pixel_to_world(pixels), wavelength, rtol=0, atol=0)
    assert first.pixel_shape == (3,)
    next_row = {**row, "WCST1B": "earlier", "WCST3C": "Shared", "1CRV3C": 200.0}
    second = torchsky.WCS.from_table_header(cards, 2, key="A", tables=next_row)
    torch.testing.assert_close(
        second.pixel_to_world(pixels), 200 + 10 * pixels, rtol=0, atol=0
    )
    assert second.world_axis_units == ("MHz",)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"WCST2B": "shared"}, "missing FITS table WCS target"),
        ({"WCST2B": "Shared", "WCST3C": "Shared"}, "ambiguous FITS table WCS target"),
        (
            {"WCST2B": "Shared", "WCSX2B": "Loop", "WCST1A": "Loop"},
            "cyclic FITS table WCS reference",
        ),
        ({"WCST2B": "Shared", "1CTY1A": "FREQ"}, "mixes a FITS table WCS reference"),
        (
            {"WCST2B": "Shared", "TTYPE4": "1CRP1A", "TFORM4": "D"},
            "mixes a FITS table WCS reference",
        ),
        (
            {"WCST2B": "Shared", "TDIM2": "(2,2)", "TFORM2": "4D"},
            "incompatible vector column shape",
        ),
        ({"WCST1B": "Shared"}, "must target another vector column"),
    ],
)
def test_vector_table_wcs_rejects_invalid_references(extra: dict, message: str) -> None:
    cards = {
        "TFIELDS": 4,
        "TFORM1": "3D",
        "TFORM2": "3D",
        "TFORM3": "3D",
        "WCSX1A": "Shared",
        "1CTY2B": "FREQ",
        **extra,
    }
    with pytest.raises(ValueError, match=message):
        torchsky.WCS.from_table_header(cards, 1, key="A")


@pytest.mark.parametrize(
    ("extra", "row", "message"),
    [
        ({}, {}, "missing Greenbank row cell"),
        (
            {"TTYPE3": "1CRP1A", "TFORM3": "D"},
            {"1CRP1A": 2.0},
            "ambiguous Greenbank declaration",
        ),
        ({}, {"1CRP1A": 2.0, "1crp1a": 3.0}, "ambiguous Greenbank row cell"),
        ({"1CRP1A": 10.0}, {"1CRP1A": 2.0}, "occurs in both header and row"),
        ({"1CRPX1A": 10.0}, {"1CRP1A": 2.0}, "conflicting Greenbank aliases"),
        ({"TFORM2": "2D"}, {"1CRP1A": [2.0, 3.0]}, "incompatible TFORM"),
        ({}, {"1CRP1A": [2.0]}, "finite numeric scalar"),
        (
            {"TTYPE3": "1V1_XA", "TFORM3": "3D"},
            {"1CRP1A": 2.0, "1V1_XA": [1.0, 2.0]},
            "must have shape",
        ),
        (
            {"TTYPE3": "1V1_XA", "TFORM3": "3D", "1V1_1A": 2.0},
            {"1CRP1A": 2.0, "1V1_XA": [1.0, 2.0, 3.0]},
            "conflicts with indexed parameters",
        ),
    ],
)
def test_vector_table_wcs_rejects_invalid_greenbank_cells(
    extra: dict, row: dict, message: str
) -> None:
    cards = {
        "TFIELDS": 3,
        "TFORM1": "3D",
        "1CTY1A": "FREQ",
        "TTYPE2": "1CRP1A",
        "TFORM2": "D",
        **extra,
    }
    with pytest.raises(ValueError, match=message):
        torchsky.WCS.from_table_header(cards, 1, key="A", tables=row)
