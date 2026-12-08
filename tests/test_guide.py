"""The one-page guide runs on the real API and matches numerical references."""

from __future__ import annotations

import importlib
import math
import re
import subprocess
import sys

import pytest
import torch

import torchsky
from torchsky import guide


def _blocks() -> dict[str, str]:
    text = guide.text()
    sections = re.split(r"^## ", text, flags=re.M)
    out = {}
    for section in sections[1:]:
        title = section.splitlines()[0].strip()
        code = re.findall(r"```python\n(.*?)```", section, flags=re.S)
        if code:
            out[title] = "\n".join(code)
    return out


def _run(title: str) -> dict:
    namespace: dict = {}
    exec(compile(_blocks()[title], f"<guide: {title}>", "exec"), namespace)
    return namespace


def test_guide_is_version_matched() -> None:
    assert (
        guide.text().splitlines()[0]
        == f"# torchsky {torchsky.__version__}: one-page guide"
    )
    out = subprocess.run(
        [sys.executable, "-m", "torchsky.guide"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out == guide.text()
    version = subprocess.run(
        [sys.executable, "-m", "torchsky.guide", "--version"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert version == torchsky.__version__


def test_every_name_in_the_guide_resolves() -> None:
    names = set(re.findall(r"`(ts\.[A-Za-z_][\w.]*)", guide.text()))
    names |= set(re.findall(r"`(torchsky\.[A-Za-z_][\w.]*)", guide.text()))
    assert names
    for dotted in sorted(names):
        parts = dotted.split(".")
        obj = torchsky
        for i, part in enumerate(parts[1:], 1):
            if not hasattr(obj, part):
                obj = importlib.import_module(".".join(["torchsky", *parts[1 : i + 1]]))
            else:
                obj = getattr(obj, part)
        assert obj is not None, dotted


def test_guide_sections_cover_the_first_three_areas() -> None:
    assert {"WCS", "Catalogue matching", "HEALPix", "PSF fitting"} <= set(_blocks())


def test_wcs_block_matches_astropy() -> None:
    astropy_wcs = pytest.importorskip("astropy.wcs")
    ns = _run("WCS")
    reference = astropy_wcs.WCS(ns["header"])
    ra_ref, dec_ref = reference.wcs_pix2world(ns["x"].numpy(), ns["y"].numpy(), 0)
    torch.testing.assert_close(
        ns["ra_deg"], torch.from_numpy(ra_ref), rtol=0, atol=1e-10
    )
    torch.testing.assert_close(
        ns["dec_deg"], torch.from_numpy(dec_ref), rtol=0, atol=1e-10
    )
    torch.testing.assert_close(ns["x_back"], ns["x"], rtol=0, atol=1e-7)
    torch.testing.assert_close(ns["y_back"], ns["y"], rtol=0, atol=1e-7)
    assert ns["scale_x_deg"] == pytest.approx(0.2 / 3600, rel=1e-9)
    assert ns["scale_y_deg"] == pytest.approx(0.2 / 3600, rel=1e-9)
    corners_ref = torch.from_numpy(reference.calc_footprint(axes=(500, 500)))
    torch.testing.assert_close(
        ns["corners_deg"].sort(dim=0).values,
        corners_ref.sort(dim=0).values,
        rtol=0,
        atol=1e-9,
    )


def _brute_separation_arcsec(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = (torch.deg2rad(t) for t in (ra1, dec1, ra2, dec2))
    hav = (
        torch.sin((dec2[None] - dec1[:, None]) / 2) ** 2
        + torch.cos(dec1[:, None])
        * torch.cos(dec2[None])
        * torch.sin((ra2[None] - ra1[:, None]) / 2) ** 2
    )
    return torch.rad2deg(2 * torch.asin(hav.clamp(0, 1).sqrt())) * 3600


def test_catalogue_block_matches_brute_force() -> None:
    ns = _run("Catalogue matching")
    sep = _brute_separation_arcsec(
        ns["ra1_deg"], ns["dec1_deg"], ns["ra2_deg"], ns["dec2_deg"]
    )
    best_sep, best_idx = sep.min(dim=1)
    within = best_sep <= 1.0
    expected = torch.where(within, best_idx, torch.full_like(best_idx, -1))
    assert torch.equal(ns["best"].index[:, 0], expected)
    torch.testing.assert_close(
        ns["best"].separation_arcsec[within, 0], best_sep[within], rtol=0, atol=1e-6
    )
    left, right = torch.nonzero(sep <= 5.0, as_tuple=True)
    got = sorted(zip(ns["pairs"].left_index.tolist(), ns["pairs"].right_index.tolist()))
    assert got == sorted(zip(left.tolist(), right.tolist()))


def test_healpix_block_keeps_healpy_units() -> None:
    ns = _run("HEALPix")
    assert int(ns["pix_ring"]) == 24
    lon, lat = torchsky.sphere.pix2ang(
        1024, ns["pix_nest"].reshape(1), nest=True, lonlat=True
    )
    resolution_deg = math.degrees(torchsky.sphere.nside2resol(1024))
    assert abs(float(lon[0]) - 150.0) < resolution_deg
    assert abs(float(lat[0]) - 2.0) < resolution_deg
    assert ns["area_deg2"] == pytest.approx(
        4 * math.pi * (180 / math.pi) ** 2 / (12 * 1024**2)
    )


def test_psf_block_recovers_the_injected_star() -> None:
    ns = _run("PSF fitting")
    fit = ns["fit"]
    assert fit.converged
    assert abs(float(fit.flux) - 5000.0) < 5 * float(fit.flux_err)
    assert abs(float(fit.x_pix) - 20.3) < 5 * float(fit.x_err_pix)
    assert abs(float(fit.y_pix) - 19.6) < 5 * float(fit.y_err_pix)
    assert abs(float(fit.sigma_pix) - 1.7) < 5 * float(fit.sigma_err_pix)
    assert 0.5 < float(fit.reduced_chi2) < 1.5


def test_fit_star_matches_the_current_profile_api() -> None:
    """The new entry point and the existing composition give the same flux."""
    ns = _run("PSF fitting")
    fit = ns["fit"]
    from torchsky.map.operators.epsf import GaussianPixelResponse, profile_native_star

    direct = profile_native_star(
        fit.stamp,
        GaussianPixelResponse(fit.sigma_pix),
        torch.stack((fit.x_pix, fit.y_pix)),
    )
    torch.testing.assert_close(direct.flux, fit.flux, rtol=1e-12, atol=0)
    torch.testing.assert_close(
        direct.background_coefficients[0], fit.background, rtol=1e-10, atol=1e-10
    )


def test_fit_star_uncertainties_are_calibrated() -> None:
    height = width = 31
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float64),
        torch.arange(width, dtype=torch.float64),
        indexing="ij",
    )
    pixel_xy = torch.stack((xx, yy), dim=-1)
    response = torchsky.psf.GaussianPixelResponse(
        torch.tensor(1.5, dtype=torch.float64)
    )
    mean = (
        2000.0 * response(pixel_xy - torch.tensor([15.2, 14.7], dtype=torch.float64))
        + 5.0
    )
    variance = mean + 9.0
    generator = torch.Generator().manual_seed(11)
    pulls = []
    for _ in range(80):
        image = mean + variance.sqrt() * torch.randn(
            height, width, dtype=torch.float64, generator=generator
        )
        fit = torchsky.psf.fit_star(image, variance, 15.0, 15.0, sigma_pix=1.5)
        pulls.append(
            [
                float((fit.flux - 2000.0) / fit.flux_err),
                float((fit.x_pix - 15.2) / fit.x_err_pix),
            ]
        )
    pulls_t = torch.tensor(pulls)
    assert pulls_t.mean(dim=0).abs().max() < 0.4
    assert ((pulls_t.std(dim=0) - 1).abs() < 0.25).all()


def test_fit_star_mask_keeps_true_pixels() -> None:
    ns = _run("PSF fitting")
    mask = torch.ones_like(ns["image"], dtype=torch.bool)
    mask[20, 21] = False
    fit = torchsky.psf.fit_star(
        ns["image"], ns["variance"], 20.0, 20.0, sigma_pix=1.7, mask=mask
    )
    assert int(fit.stamp.valid_mask.sum()) == fit.stamp.data.numel() - 1
    assert abs(float(fit.flux) - 5000.0) < 5 * float(fit.flux_err)


def test_fit_star_rejects_bad_input() -> None:
    image = torch.zeros(20, 20, dtype=torch.float64)
    with pytest.raises(ValueError, match="sigma_pix"):
        torchsky.psf.fit_star(image, image + 1, 10.0, 10.0, sigma_pix=0.0)
    with pytest.raises(ValueError, match="outside"):
        torchsky.psf.fit_star(image, image + 1, 40.0, 40.0, sigma_pix=1.0)
