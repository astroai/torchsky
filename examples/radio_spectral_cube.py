"""Measure a masked radio line on a permuted FITS velocity axis.

Write and reopen a small Jy/beam cube with TorchFITS, select a native velocity
slab, convert to Rayleigh–Jeans temperature, and measure its moments.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torchfits

from torchsky.spectral import SpectralReader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    device = torch.device(parser.parse_args().device)
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "line.fits")
        line = torch.tensor([0.0, 1.0, 3.0, 1.0, 0.0])
        cube = line[None, :, None].expand(3, 5, 4).contiguous()
        torchfits.write(
            path,
            cube,
            header={
                "CTYPE1": "RA---TAN",
                "CTYPE2": "VRAD",
                "CTYPE3": "DEC--TAN",
                "CUNIT2": "km/s",
                "CRVAL2": 12.0,
                "CRPIX2": 1.0,
                "CDELT2": -1.0,
                "RESTFRQ": 1.420405751e9,
                "SPECSYS": "LSRK",
                "BUNIT": "Jy/beam",
                "BMAJ": 0.02,
                "BMIN": 0.015,
                "BPA": 35.0,
            },
        )
        product = SpectralReader.read_data_cube(path)

    slab = product.spectral_slab(8.5, 11.5)
    kelvin = slab.to_brightness_temperature()
    moments = kelvin.to(device).moments(sampling="center")
    assert moments.integral.mask.all() and product.spectral_axis_index == 1
    expected = torch.full_like(moments.centroid, 10.0)
    torch.testing.assert_close(moments.centroid, expected, rtol=1e-5, atol=1e-5)
    print(
        f"Line centroid {moments.centroid[0, 0]:.3f} km/s in {product.spectral_axis.spectral_frame}"
    )
    print(f"Integrated brightness {moments.integral.value[0, 0]:.3f} K km/s")


if __name__ == "__main__":
    main()
