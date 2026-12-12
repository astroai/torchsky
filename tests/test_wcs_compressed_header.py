"""A tile-compressed image header gives the WCS its image axes, not the table's.

torchfits returns the stored header of a tile-compressed image HDU: a binary
table whose ``NAXIS1``/``NAXIS2`` are the row width and the number of tile
rows, with the image axes in ``ZNAXIS1``/``ZNAXIS2`` (FITS 4.0, section 10.1).
The oracle is the same WCS built from the uncompressed image header. On a real
HSC-SSP PDR3 calexp the stored header read as ``pixel_shape == (32, 4200)``
instead of ``(4100, 4100)`` before this fix.
"""

from __future__ import annotations

import pytest
import torch
import torchfits

from torchsky.wcs import WCS

CARDS = {
    "CTYPE1": "RA---TAN",
    "CTYPE2": "DEC--TAN",
    "CRVAL1": 150.0,
    "CRVAL2": 2.0,
    "CRPIX1": -1200.5,
    "CRPIX2": 300.25,
    "CD1_1": -4.6666667e-5,
    "CD1_2": 0.0,
    "CD2_1": 0.0,
    "CD2_2": 4.6666667e-5,
}


@pytest.fixture
def compressed(tmp_path):
    path = tmp_path / "tile_compressed.fits"
    data = torch.zeros((70, 90), dtype=torch.float32)
    torchfits.write(str(path), data, header=dict(CARDS), compress="RICE_1")
    image_view = {"NAXIS": 2, "NAXIS1": 90, "NAXIS2": 70, **CARDS}
    hdu = next(
        i
        for i in range(torchfits.read_num_hdus(str(path)))
        if "ZNAXIS1" in torchfits.read_header(str(path), hdu=i)
    )
    return str(path), hdu, image_view


def test_stored_header_is_the_binary_table(compressed) -> None:
    path, hdu, _ = compressed
    stored = torchfits.read_header(path, hdu=hdu)
    assert stored["XTENSION"] == "BINTABLE" and stored["ZIMAGE"] is True
    assert (stored["ZNAXIS1"], stored["ZNAXIS2"]) == (90, 70)
    assert (stored["NAXIS1"], stored["NAXIS2"]) != (90, 70)


@pytest.mark.parametrize("as_dict", [False, True])
def test_wcs_uses_znaxis_like_the_image_header(compressed, as_dict) -> None:
    path, hdu, image_view = compressed
    stored = torchfits.read_header(path, hdu=hdu)
    wcs = WCS(dict(stored) if as_dict else stored)
    oracle = WCS(image_view)
    assert wcs.pixel_shape == oracle.pixel_shape == (90, 70)
    assert wcs.array_shape == (70, 90)
    torch.testing.assert_close(wcs.footprint(), oracle.footprint(), rtol=0, atol=0)
    x = torch.tensor([0.0, 45.5, 89.0], dtype=torch.float64)
    y = torch.tensor([0.0, 30.25, 69.0], dtype=torch.float64)
    for a, b in zip(
        wcs.pixel_to_world(x, y, origin=0), oracle.pixel_to_world(x, y, origin=0)
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    inside = wcs.in_image(
        torch.tensor([[89.0, 69.0], [90.0, 69.0]], dtype=torch.float64)
    )
    assert inside.tolist() == [True, False]


def test_plain_and_partial_headers_are_unchanged() -> None:
    plain = WCS({"NAXIS": 2, "NAXIS1": 90, "NAXIS2": 70, **CARDS})
    assert plain.pixel_shape == (90, 70)
    flagged = WCS({"NAXIS": 2, "NAXIS1": 8, "NAXIS2": 70, "ZIMAGE": "T", "ZNAXIS": 2,
                   "ZNAXIS1": 90, "ZNAXIS2": 70, **CARDS})  # fmt: skip
    assert flagged.pixel_shape == (90, 70)
    # ZIMAGE without its ZNAXISi cards: nothing to substitute, keep NAXISi.
    partial = WCS(
        {"NAXIS": 2, "NAXIS1": 8, "NAXIS2": 70, "ZIMAGE": True, "ZNAXIS": 2, **CARDS}
    )
    assert partial.pixel_shape == (8, 70)
    not_compressed = WCS({"NAXIS": 2, "NAXIS1": 8, "NAXIS2": 70, "ZIMAGE": False,
                          "ZNAXIS": 2, "ZNAXIS1": 90, "ZNAXIS2": 70, **CARDS})  # fmt: skip
    assert not_compressed.pixel_shape == (8, 70)
