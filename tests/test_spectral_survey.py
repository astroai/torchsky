"""SPHEREx Level 2 and pixel-calibration FITS contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torchfits
from torch import Tensor
from torchfits import Header

from torchsky.spectral_survey import (
    SPHEREX_MOSAIC_REJECT_FLAGS,
    SpherexEPSF,
    read_spherex_exposure,
)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_spherex_epsf_samples_native_phase_on_oversampled_grid(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    dtype = torch.float32 if device == "mps" else torch.float64
    nodes = torch.tensor([-1.0, 0.0, 1.0], dtype=dtype, device=device)
    y, x = torch.meshgrid(nodes, nodes, indexing="ij")
    stamp = 7 + 2 * x + y + x * y
    centers = nodes.new_tensor([[0, 0], [20, 32]])
    epsf = SpherexEPSF(torch.stack((2 * stamp, stamp)), centers, (2, 4), {})
    zone = epsf.nearest_zone(centers[1])
    offsets = nodes.new_tensor([[0.125, -0.125], [-0.25, 0.0], [1.0, 0.0]])
    offsets.requires_grad_()
    result = epsf.sample(offsets, zone=zone)
    torch.testing.assert_close(result, nodes.new_tensor([6.875, 6.0, 0.0]))
    result.sum().backward()
    torch.testing.assert_close(
        offsets.grad, nodes.new_tensor([[3.0, 5.0], [4.0, 2.0], [0.0, 0.0]])
    )


def _image(data: Tensor, name: str, **header: Any) -> Any:
    return torchfits.TensorHDU(data=data, header=Header({"EXTNAME": name, **header}))


def _fixture(
    tmp: Path, *, calibration_detector: int = 4
) -> tuple[Path, Path, Tensor, Tensor, Tensor]:
    x, y = torch.arange(4), torch.arange(3)[:, None]
    image = (4 * y + x).float()
    variance = torch.full_like(image, 0.25)
    variance[0, 0] = 0
    flags = torch.zeros_like(image, dtype=torch.int32)
    flags[1, 0] = 1 << 29  # SATELLITE_HALO
    flags[0, 3] = 1 << 1  # OVERFLOW
    image_header = {
        "DETECTOR": 4,
        "OBSID": "2026W21_2A_0001_2",
        "DETCOORD": "sky",
        "BUNIT": "MJy / sr",
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": 2.0,
        "CRPIX2": 1.0,
        "CRVAL1": 10.0,
        "CRVAL2": -8.0,
        "CDELT1": -0.01,
        "CDELT2": 0.01,
        "WCSAXESA": 2,
        "CTYPE1A": "LINEAR",
        "CTYPE2A": "LINEAR",
        "CRPIX1A": -1.0,
        "CRPIX2A": 0.0,
        "CUNIT1A": "pixel",
        "CUNIT2A": "pixel",
        "CRVAL1A": 0.0,
        "CRVAL2A": 0.0,
        "WCSAXESW": 2,
        "CTYPE1W": "WAVE-TAB",
        "CTYPE2W": "WAVE-TAB",
        "CRPIX1W": -1.0,
        "CRPIX2W": 0.0,
        "CRVAL1W": 1.0,
        "CRVAL2W": 1.0,
        "CUNIT1W": "um",
        "CUNIT2W": "um",
        "PV1_3W": 1,
        "PV2_3W": 2,
        "PS1_0W": "WCS-WAVE",
        "PS2_0W": "WCS-WAVE",
        "PS1_1W": "VALUES",
        "PS2_1W": "VALUES",
        "PS1_2W": "X",
        "PS2_2W": "Y",
    }
    xtab, ytab = torch.tensor([1, 8]), torch.tensor([1, 6])
    wave = 2.2 + 0.05 * xtab + 0.02 * ytab[:, None]
    band = 0.2 + 0.03 * xtab + 0.01 * ytab[:, None]
    wave_wcs = torchfits.TableHDU(
        {
            "X": xtab.unsqueeze(0),
            "Y": ytab.unsqueeze(0),
            "VALUES": torch.stack((wave, band), dim=-1).reshape(1, -1),
        },
        header=Header({"EXTNAME": "WCS-WAVE", "TDIM3": "(2,2,2)"}),
    )
    stamps = torch.arange(12, dtype=torch.float64).view(2, 6)
    epsf = torchfits.TableHDU(
        {
            "XCENTER": torch.tensor([1.0, 6.0]),
            "YCENTER": torch.tensor([1.0, 3.0]),
            "EPSF": stamps,
        },
        header=Header(
            {
                "EXTNAME": "EPSF",
                "TDIM3": "(3,2)",
                "OVSMPX": 5,
                "OVSMPY": 4,
                "DETECTOR": "4",
                "DETCOORD": "sky",
            }
        ),
    )
    obs = tmp / "obs.fits"
    torchfits.HDUList(
        [
            torchfits.TensorHDU(
                data=torch.empty(0), header=Header({"VERSION": "7.0.5"})
            ),
            _image(image, "IMAGE", **image_header),
            _image(variance, "VARIANCE", BUNIT="MJy2 / sr2"),
            _image(flags, "FLAGS"),
            _image(torch.full_like(image, 1.25), "ZODI", BUNIT="MJy/sr"),
            epsf,
            wave_wcs,
        ]
    ).write(str(obs))
    cal = tmp / "cal.fits"
    x_cal = torch.arange(8)
    y_cal = torch.arange(6)[:, None]
    center = 2.5 + 0.015 * x_cal + 0.03 * y_cal
    width = 0.1 + 0.003 * x_cal + 0.01 * y_cal
    torchfits.HDUList(
        [
            torchfits.TensorHDU(
                data=torch.empty(0),
                header=Header({"DETCOORD": "detector", "CALVER": "fake-v1"}),
            ),
            _image(center, "CWAVE", BUNIT="um", DETECTOR=calibration_detector),
            _image(width, "CBAND", BUNIT="um", DETECTOR=calibration_detector),
        ]
    ).write(str(cal))
    return obs, cal, center, width, stamps


def test_spherex_window_preserves_detector_orientation_and_wcs(tmp_path: Path) -> None:
    obs, cal, center, width, stamps = _fixture(tmp_path)
    whole = read_spherex_exposure(
        obs,
        calibration_path=cal,
        reject_flags=SPHEREX_MOSAIC_REJECT_FLAGS,
        include_epsf=True,
    )
    part = read_spherex_exposure(
        obs,
        calibration_path=cal,
        reject_flags=SPHEREX_MOSAIC_REJECT_FLAGS,
        window=(1, 0, 4, 2),
    )
    assert whole.primary_header["VERSION"] == "7.0.5"
    assert whole.calibration_header is not None
    assert whole.calibration_header["CALVER"] == "fake-v1"
    assert whole.detector_origin_xy == (2, 1)
    assert part.detector_origin_xy == (3, 1)
    assert whole.detector == 4 and whole.observation_id == "2026W21_2A_0001_2"
    torch.testing.assert_close(whole.wavelength_um, center.flip(-1)[1:4, 2:6])
    torch.testing.assert_close(whole.bandwidth_um, width.flip(-1)[1:4, 2:6])
    assert whole.wavelength_um is not None
    torch.testing.assert_close(part.wavelength_um, whole.wavelength_um[:2, 1:4])
    assert whole.flags[1, 0] == (1 << 29)
    assert not whole.valid[0, 0] and not whole.valid[1, 0]
    assert whole.valid[0, 3]
    torch.testing.assert_close(part.flags, whole.flags[:2, 1:4])
    torch.testing.assert_close(part.image, whole.image[:2, 1:4])
    assert whole.zodi is not None
    torch.testing.assert_close(whole.zodi, torch.full_like(whole.image, 1.25))
    assert whole.image[0, 1] == 1.0
    assert whole.epsf is not None
    assert whole.epsf.oversampling_xy == (5, 4)
    torch.testing.assert_close(whole.epsf.stamps, stamps.reshape(2, 2, 3))
    assert whole.epsf.nearest_zone(torch.tensor([5.0, 3.0])) == 1

    p = torch.tensor([0.25, 0.7], dtype=torch.float64)
    p_full = p + torch.tensor([1, 0])
    torch.testing.assert_close(
        part.sky_wcs.pixel_to_world(p), whole.sky_wcs.pixel_to_world(p_full)
    )
    assert whole.visualization_wcs is not None and part.visualization_wcs is not None
    visual = cast(Tensor, part.visualization_wcs.pixel_to_world(p))
    torch.testing.assert_close(visual, whole.visualization_wcs.pixel_to_world(p_full))
    torch.testing.assert_close(
        visual,
        torch.tensor(
            [2.2 + 0.05 * 4.25 + 0.02 * 2.7, 0.2 + 0.03 * 4.25 + 0.01 * 2.7],
            dtype=p.dtype,
        ),
        atol=1e-7,
        rtol=0,
    )


def test_spherex_visualization_does_not_fill_science_calibration(
    tmp_path: Path,
) -> None:
    obs, cal, _, _, _ = _fixture(tmp_path, calibration_detector=2)
    exposure = read_spherex_exposure(obs, include_zodi=False)
    assert exposure.visualization_wcs is not None
    assert exposure.wavelength_um is None and exposure.bandwidth_um is None
    assert exposure.zodi is None and exposure.epsf is None
    assert exposure.valid[1, 0]
    with pytest.raises(ValueError, match="detector does not match"):
        read_spherex_exposure(obs, calibration_path=cal)
    with pytest.raises(ValueError, match="window must be nonempty"):
        read_spherex_exposure(obs, window=(-1, 0, 3, 2))


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_spherex_native_spectral_quadrature_with_overlapping_sources(
    tmp_path: Path, device: str
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    obs, cal, _, _, _ = _fixture(tmp_path)
    exposure = read_spherex_exposure(obs, calibration_path=cal, device=device)
    dtype = torch.float32 if device == "mps" else torch.float64
    base = torch.arange(-4, 5, device=device, dtype=dtype) / 2
    tent = (1 - base.abs() / 2).clamp_min(0)
    spatial = tent[:, None] * tent
    epsf = SpherexEPSF(
        torch.stack((spatial, 2 * spatial)),
        base.new_tensor([[1, 1], [6, 3]]),
        (2, 2),
        {},
    )
    exposure = replace(exposure, epsf=epsf)
    positions = base.new_tensor([[0.67, 0.8], [2.1, 1.2], [-100.0, 1.0]])
    samples = base.new_tensor([24_700.0, 25_800.0, 26_600.0])
    measures = base.new_tensor([50.0, 30.0, 65.0])

    def triangular(wave: Tensor, center: Tensor, width: Tensor) -> Tensor:
        return (1 - ((wave - center) / width).abs()).clamp_min(0)

    operator = exposure.source_operator(positions, samples, measures, triangular)
    assert exposure.wavelength_um is not None and exposure.bandwidth_um is not None
    y, x = torch.meshgrid(
        torch.arange(3, dtype=dtype, device=device),
        torch.arange(4, dtype=dtype, device=device),
        indexing="ij",
    )
    pixels = torch.stack((x.flatten(), y.flatten()), dim=-1)
    weight = (1 - (pixels[:, None] - positions).abs() / 2).clamp_min(0).prod(-1)
    weight = weight * base.new_tensor([1.0, 2.0, 1.0])
    band = triangular(
        samples,
        exposure.wavelength_um.reshape(-1, 1).to(base) * 10_000,
        exposure.bandwidth_um.reshape(-1, 1).to(base) * 10_000,
    )
    dense = (
        weight[..., None] * band[:, None] * measures * exposure.valid.reshape(-1, 1, 1)
    )
    flux = base.new_tensor([[2.0, 3.0, 5.0], [7.0, -2.0, 4.0], [1.0, 2.0, 3.0]])
    flux.requires_grad_()
    prediction = operator.forward(flux)
    probe = torch.arange(prediction.numel(), dtype=dtype, device=device)
    expected_adjoint = torch.einsum("p,pnl->nl", probe, dense)
    torch.testing.assert_close(prediction, torch.einsum("pnl,nl->p", dense, flux))
    torch.testing.assert_close(operator.adjoint(probe), expected_adjoint)
    (prediction * probe).sum().backward()
    torch.testing.assert_close(flux.grad, expected_adjoint)
    assert operator.interaction_pairs is not None
    assert (operator.interaction_pairs[:, 1] < 2).all()
