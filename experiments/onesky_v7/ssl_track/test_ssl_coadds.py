"""Coadd sources, sky splits and the cross-band control on synthetic FITS coadds."""

from __future__ import annotations

import json
import math
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _p in (
    _HERE,
    _HERE.parent / "stage_s1_bridge",
    _HERE.parent / "protocol_v2",
    _HERE.parent / "test2_solver",
    _HERE.parent / "stage_s2_union",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ssl_coadds  # noqa: E402
from ssl_coadds import (  # noqa: E402
    AB_NJY_ZP,
    BLOCKS,
    LAYOUTS,
    READERS,
    CoaddLayout,
    calibrate_record,
    coadd_view,
    describe_fits,
    load_manifest,
    photocalib_zero_point,
    write_manifest,
)
from ssl_contracts import Task  # noqa: E402
from ssl_controls import crossband_control, fit_crossband  # noqa: E402
from ssl_geometry import dataset_value_scale  # noqa: E402
from ssl_models import CompletionModel, PixelDecoder, build_encoder  # noqa: E402
from ssl_predict import predict_exposure  # noqa: E402
from ssl_regions import SkySplit, radec_to_tangent, tangent_to_radec  # noqa: E402
from ssl_sampler import WindowBuilder, WindowSampler, epoch_reference  # noqa: E402
from ssl_synth import (  # noqa: E402
    HSC_MASK_PLANES,
    SYNTH_COADD_BANDS,
    write_afw_archive,
    write_synthetic_coadds,
)

RA0, DEC0 = 150.1, 2.2


@pytest.fixture(scope="module")
def coadds(tmp_path_factory):
    d = tmp_path_factory.mktemp("coadds")
    return write_synthetic_coadds(str(d), seed=1, ra0=RA0, dec0=DEC0)


def _views(recs, **kw):
    return {r.band: coadd_view(r, ra0_deg=RA0, dec0_deg=DEC0, **kw) for r in recs}


def test_coadd_source_units_masks_and_blocks(coadds) -> None:
    import torchfits

    rec = next(r for r in coadds if r.band == "g")
    lay = describe_fits(rec.image_path)
    # As in the PDR3 calexps, the planes are labelled by EXTTYPE only.
    assert [h["exttype"] for h in lay[:5]] == [
        None,
        "IMAGE",
        "MASK",
        "VARIANCE",
        "ARCHIVE_INDEX",
    ]
    assert all(h["extname"] is None for h in lay[:4])
    assert lay[2]["mask_planes"]["BRIGHT_OBJECT"] == HSC_MASK_PLANES["BRIGHT_OBJECT"]
    assert lay[2]["tiles"][1] == lay[2]["shape"][1]  # the mask is tiled by rows
    v = coadd_view(rec, ra0_deg=RA0, dec0_deg=DEC0, block=128, strip_rows=64)
    src = v.spec
    # The zero point comes from the coadd's own PhotoCalib row, not the input CCD's.
    assert src.zero_point == pytest.approx(27.0, abs=1e-9)
    assert src.zero_point_source == "PhotoCalib[6:1]/nJy"
    assert src.flux_scale == pytest.approx(10 ** (0.4 * (AB_NJY_ZP - 27.0)))
    # Row-tiled planes are read in strips of full rows.
    assert src.block_hw == (64, v.W)
    band = next(b for b in SYNTH_COADD_BANDS if b.band == "g")
    assert src.noise_scale == pytest.approx(band.noise_njy, rel=1e-5)
    truth = np.load(rec.extra["truth"])
    y, ok, var = v.read_box(0, v.H, 0, v.W)
    # NO_DATA columns and BAD pixels are invalid; the catalogue plane is not used, nor
    # INTRP and CR (on a coadd, some input visit was interpolated or hit there).
    assert not ok[:, :6].any()
    m = np.asarray(torchfits.read(rec.image_path, 2)).astype(np.int64)
    noted = (m & (1 << HSC_MASK_PLANES["INTRP"] | 1 << HSC_MASK_PLANES["CR"])) != 0
    clean = (m & (1 << HSC_MASK_PLANES["NO_DATA"] | 1 << HSC_MASK_PLANES["BAD"])) == 0
    assert 0.04 < noted.mean() < 0.06 and ok[noted & clean].all()
    H3, W2 = v.H // 3, v.W // 2
    assert ok[H3 : H3 + 20, W2 : W2 + 20].mean() > 0.95
    assert 0.002 < 1 - ok[:, 6:].mean() < 0.01
    z = (y[ok] - truth[ok]) / np.sqrt(var[ok])
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.02
    # Boxes across block edges equal slices of the full read.
    y2, ok2, var2 = v.read_box(100, 300, 50, 270)
    np.testing.assert_array_equal(ok2, ok[100:300, 50:270])
    np.testing.assert_array_equal(y2[ok2], y[100:300, 50:270][ok2])
    # Uncompressed images keep square blocks.
    other = next(r for r in coadds if r.layout == "image_ivar")
    vo = coadd_view(other, ra0_deg=RA0, dec0_deg=DEC0, block=128)
    assert vo.spec.block_hw == (128, 128)


def test_corrupt_pixels_beyond_the_flux_bound_are_invalid(coadds) -> None:
    """The synthetic UltraVISTA band carries DR6-like corrupt pixels (+-1e26 nJy, ordinary
    weights): read as invalid, so no control or sample uses them, and the bound sits far
    above any star and far below the corrupt values."""
    from ssl_coadds import AB_NJY_ZP, PIXEL_FLUX_LIMIT_NJY

    assert AB_NJY_ZP - 2.5 * math.log10(PIXEL_FLUX_LIMIT_NJY) == pytest.approx(-5.0)
    rec = next(r for r in coadds if r.survey == "UltraVISTA")
    v = coadd_view(rec, ra0_deg=RA0, dec0_deg=DEC0, block=128)
    y, ok, var = v.read_box(0, v.H, 0, v.W)
    cy, cx = v.H // 4, 3 * v.W // 4
    bad = np.zeros_like(ok)
    bad[cy : cy + 2, cx : cx + 2] = True
    bad[cy + 2, cx] = True
    assert np.all(np.abs(y[bad]) > 1e25) and np.all(np.isfinite(var[bad]))
    assert (
        not ok[bad].any()
        and ok[cy - 3 : cy + 6, cx - 3 : cx + 5][
            ~bad[cy - 3 : cy + 6, cx - 3 : cx + 5]
        ].all()
    )
    assert np.abs(y[ok]).max() < 1e6
    # A bilinear sample needs its four neighbours valid: none lands on the corrupt pixels.
    from ssl_controls import bilinear_sample

    p = np.array([[cx + 0.5, cy + 0.5], [cx - 2.5, cy - 2.5]])
    val, _, good = bilinear_sample(v, p)
    assert good.tolist() == [False, True] and abs(val[1]) < 1e6


def test_shared_cache_and_reader_pool_stay_bounded(coadds) -> None:
    views = [coadd_view(r, ra0_deg=RA0, dec0_deg=DEC0, block=96) for r in coadds]
    full = [v.read_box(0, v.H, 0, v.W) for v in views]
    budget, max_open = BLOCKS.budget, READERS.max_open
    try:
        BLOCKS.resize(200_000)
        READERS.resize(2)
        rng = np.random.default_rng(0)
        for _ in range(40):
            k = int(rng.integers(len(views)))
            v = views[k]
            y0, x0 = int(rng.integers(0, v.H - 50)), int(rng.integers(0, v.W - 50))
            y, ok, var = v.read_box(y0, y0 + 50, x0, x0 + 50)
            np.testing.assert_array_equal(ok, full[k][1][y0 : y0 + 50, x0 : x0 + 50])
            np.testing.assert_array_equal(
                y[ok], full[k][0][y0 : y0 + 50, x0 : x0 + 50][ok]
            )
            assert len(READERS._open) <= 2
            # One block may exceed the budget on its own; the rest is evicted.
            assert BLOCKS.nbytes <= BLOCKS.budget + 3 * 96 * 400 * 4
    finally:
        BLOCKS.resize(budget)
        READERS.resize(max_open)
    views[0].spec.close()


def test_photocalib_zero_point_variants(tmp_path: Path) -> None:
    p = str(tmp_path / "a.fits")
    write_afw_archive(p, 27.0, version=0, n_images=0)  # maggies per count
    zp, src = photocalib_zero_point(p)
    assert zp == pytest.approx(27.0, abs=1e-9) and src.endswith("/maggy")
    write_afw_archive(p, 28.5, version=1, n_images=0)
    assert photocalib_zero_point(p)[0] == pytest.approx(28.5, abs=1e-9)
    write_afw_archive(p, 27.0, constant=False, n_images=0)
    with pytest.raises(ValueError, match="not constant"):
        photocalib_zero_point(p)
    write_afw_archive(p, 27.0, with_id=False, n_images=0)
    with pytest.raises(ValueError, match="several PhotoCalib rows"):
        photocalib_zero_point(p)


def test_calibrated_record_opens_without_file_access(coadds, monkeypatch) -> None:
    for rec in coadds:
        cal = calibrate_record(rec, ra0_deg=RA0, dec0_deg=DEC0)
        assert cal.calib is not None and cal.calib["noise_scale_njy"] > 0
        ref = coadd_view(rec, ra0_deg=RA0, dec0_deg=DEC0)

        def boom(*a, **k):
            raise AssertionError("file access while opening a calibrated record")

        with monkeypatch.context() as m:
            m.setattr(ssl_coadds, "_header", boom)
            m.setattr(ssl_coadds, "photocalib_zero_point", boom)
            m.setattr(ssl_coadds, "READERS", None)  # any read would fail
            v = coadd_view(cal, ra0_deg=RA0, dec0_deg=DEC0)
        assert v.spec.noise_scale == pytest.approx(ref.spec.noise_scale, rel=1e-12)
        assert v.spec.zero_point == ref.spec.zero_point
        assert v.spec.block_hw == ref.spec.block_hw
        np.testing.assert_allclose(v._grid_sky, ref._grid_sky, atol=1e-9)
        a, b = v.read_box(10, 90, 20, 140), ref.read_box(10, 90, 20, 140)
        for u, w in zip(a, b):
            np.testing.assert_array_equal(u, w)
    # A stale calibration fails closed.
    bad = calibrate_record(coadds[0], ra0_deg=RA0, dec0_deg=DEC0)
    bad.calib["version"] = 0
    with pytest.raises(ValueError, match="calibrate step"):
        coadd_view(bad, ra0_deg=RA0, dec0_deg=DEC0)


def test_relative_weights_scaled_from_the_data(coadds) -> None:
    rec = next(r for r in coadds if r.layout == "image_relweight")
    band = next(b for b in SYNTH_COADD_BANDS if b.band == rec.band)
    v = coadd_view(rec, ra0_deg=RA0, dec0_deg=DEC0)
    assert v.spec.weight_scale == pytest.approx(band.weight_const, rel=0.05)
    assert v.spec.noise_scale == pytest.approx(band.noise_njy, rel=0.03)
    ivar = next(r for r in coadds if r.layout == "image_ivar")
    vi = coadd_view(ivar, ra0_deg=RA0, dec0_deg=DEC0)
    bi = next(b for b in SYNTH_COADD_BANDS if b.band == ivar.band)
    assert vi.spec.noise_scale == pytest.approx(bi.noise_njy, rel=1e-5)
    assert vi.spec.zero_point_source.startswith("MAGZERO")


def test_zero_point_and_mask_planes_fail_closed(coadds) -> None:
    rec = next(r for r in coadds if r.band == "i")
    LAYOUTS["_test_nozp"] = replace(
        LAYOUTS["hsc_pdr3_calexp"], zero_point_from="header", zero_point_keys=("NOPE",)
    )
    LAYOUTS["_test_noplane"] = replace(
        LAYOUTS["hsc_pdr3_calexp"], mask_planes_required=("NO_DATA", "NOT_A_PLANE")
    )
    try:
        with pytest.raises(ValueError, match="zero point"):
            coadd_view(replace(rec, layout="_test_nozp"), ra0_deg=RA0, dec0_deg=DEC0)
        with pytest.raises(ValueError, match="NOT_A_PLANE"):
            coadd_view(replace(rec, layout="_test_noplane"), ra0_deg=RA0, dec0_deg=DEC0)
        # A record zero point overrides the headers.
        v = coadd_view(
            replace(rec, layout="_test_nozp", zero_point=27.0),
            ra0_deg=RA0,
            dec0_deg=DEC0,
        )
        assert v.spec.zero_point_source == "record"
    finally:
        LAYOUTS.pop("_test_nozp")
        LAYOUTS.pop("_test_noplane")
    assert isinstance(LAYOUTS["image_rms"], CoaddLayout)


def test_manifest_round_trip(coadds, tmp_path: Path) -> None:
    recs = [calibrate_record(r, ra0_deg=RA0, dec0_deg=DEC0) for r in coadds]
    recs[0].layout_overrides = {"mask_planes_optional": ["CR"]}
    p = write_manifest(tmp_path / "m.json", recs)
    back = load_manifest(p)
    assert [r.name for r in back] == [r.name for r in coadds]
    assert back[0].band_edges_um == coadds[0].band_edges_um
    assert back[0].effective_layout().mask_planes_optional == ("CR",)
    assert back[1].calib == recs[1].calib


def test_tangent_inverse_matches_wcs(coadds) -> None:
    v = _views(coadds)["g"]
    iy, ix = np.array([0, 10, 200]), np.array([0, 300, 17])
    ra, dec = tangent_to_radec(v.pix_to_sky(iy, ix), RA0, DEC0)
    ra_w, dec_w = v.wcs.pixel_to_world_deg(np.stack([ix, iy], -1).astype(float))
    np.testing.assert_allclose(ra, ra_w, atol=1e-9)
    np.testing.assert_allclose(dec, dec_w, atol=1e-9)


def test_sky_split_hash_and_window_rule(coadds) -> None:
    sp = SkySplit(nside=8192, ra0_deg=RA0, dec0_deg=DEC0, seed=3)
    cells = np.arange(200_000, 240_000)
    k = sp.split_index_of_cells(cells)
    frac = np.bincount(k, minlength=3) / k.size
    np.testing.assert_allclose(frac, [0.7, 0.15, 0.15], atol=0.01)
    # A cell's split does not depend on the other cells asked about.
    np.testing.assert_array_equal(sp.split_index_of_cells(cells[::7]), k[::7])
    assert not np.array_equal(
        SkySplit(8192, RA0, DEC0, seed=4).split_index_of_cells(cells), k
    )
    v = _views(coadds)["i"]
    half = 1.5
    rng = np.random.default_rng(0)
    n_in = 0
    for c in rng.uniform(-25, 25, size=(60, 2)):
        if not sp.window_in(c, half, "train"):
            continue
        n_in += 1
        box = v.window_bbox(c, half)
        IY, IX = np.mgrid[box[0] : box[1], box[2] : box[3]]
        off = v.pix_to_sky(IY.ravel(), IX.ravel()) - c
        inwin = np.all(np.abs(off) <= half, axis=1)
        reg = sp.pixel_region(v, "train")(IY.ravel()[inwin], IX.ravel()[inwin])
        assert reg.all()
    assert n_in > 5


def test_windows_in_matches_the_query_rule() -> None:
    """The batched descent decides the inclusive-query rule window by window, including
    windows whose own cell is in the split but whose disc reaches another cell, near a
    pole and at a base-pixel corner."""
    rng = np.random.default_rng(1)
    edge = 0
    for nside, ra0, dec0, half, span, n in (
        (64, 150.1, 2.2, 60.0, 13_000.0, 300),
        (256, 150.1, 2.2, 4.0, 3_000.0, 80),
        (64, 10.0, 89.95, 60.0, 13_000.0, 150),
        (64, 45.0, 41.81, 60.0, 13_000.0, 150),
    ):
        sp = SkySplit(nside=nside, ra0_deg=ra0, dec0_deg=dec0)
        c = rng.uniform(-span, span, (n, 2))
        ref = np.array([sp.window_in_query(x, half, "train") for x in c])
        np.testing.assert_array_equal(sp.windows_in(c, half, "train"), ref)
        own = sp.split_index_of_cells(sp.cells_of_offsets(c)) == 0
        edge += int((own & ~ref).sum())
        assert ref.any() and not ref.all()
        assert sp.window_in(c[0], half, "train") == ref[0]
        assert sp.centre_ok("train").many(c[:5], half).tolist() == ref[:5].tolist()
    assert edge >= 10


def test_crossband_control_recovers_one_colour(tmp_path: Path) -> None:
    bands = tuple(b for b in SYNTH_COADD_BANDS if b.band in ("g", "i"))
    recs = write_synthetic_coadds(
        str(tmp_path),
        seed=2,
        ra0=RA0,
        dec0=DEC0,
        sed_slope_sigma=0.0,
        n_src=80,
        bands=bands,
    )
    vs = _views(recs)
    tgt = vs["i"]
    H, W = tgt.H, tgt.W
    fit = fit_crossband(tgt, {"g": [vs["g"]]}, [(0, H, 0, W // 2)], method="eiv")
    # Fluxes are F lambda^0 in every band and both have one PSF: the ratio is 1, b = 0
    # (standard error about 0.02 here: sky noise dominates most pixels).
    assert fit.coef[0] == pytest.approx(1.0, abs=0.06)
    assert abs(fit.intercept) < 0.2
    y, ok, _ = tgt.read_box(0, H, W // 2, W)
    for f in (
        fit,
        fit_crossband(tgt, {"g": [vs["g"]]}, [(0, H, 0, W // 2)], method="ols"),
    ):
        pred = crossband_control(tgt, {"g": [vs["g"]]}, f, box=(0, H, W // 2, W))
        m = pred.valid & ok
        z = (y[m] - pred.mean[m]) / np.sqrt(pred.var[m])
        assert m.sum() > 0.8 * ok.sum()
        assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.08, f.method
        assert pred.origin == (0, W // 2)
    # The noisy-regressor predictor is attenuated towards zero.
    assert f.coef[0] < fit.coef[0]


def _small_model(window: float, token: float) -> CompletionModel:
    enc = build_encoder(
        "plain",
        dim=32,
        depth=1,
        heads=4,
        latent_side=4,
        window_arcsec=window,
        token_arcsec=token,
    )
    dec = PixelDecoder(32, depth=1, heads=4, window_arcsec=window, d_hidden=32)
    return CompletionModel(enc, dec)


def test_band_crossband_pools_coadds_without_train_pixels(tmp_path: Path) -> None:
    """A patch wholly in tune cells has no training pixel of its own: it takes its band's
    colour model, fitted on the train cells of the band's other coadds."""
    from types import SimpleNamespace

    from run_ssl_wide import band_crossband

    bands = tuple(b for b in SYNTH_COADD_BANDS if b.band in ("g", "i"))
    recs = write_synthetic_coadds(
        str(tmp_path),
        seed=2,
        ra0=RA0,
        dec0=DEC0,
        sed_slope_sigma=0.0,
        n_src=80,
        bands=bands,
    )
    rec_i = next(r for r in recs if r.band == "i")
    rec_j = replace(rec_i, name=rec_i.name + "_tune")  # same pixels, another patch name
    vs = _views(recs)
    ti = vs["i"]
    tj = coadd_view(rec_j, ra0_deg=RA0, dec0_deg=DEC0)
    others = {"g": [vs["g"]]}
    H, W = ti.H, ti.W
    half = lambda iy, ix: np.asarray(ix) < W // 2  # noqa: E731
    none = lambda iy, ix: np.zeros(np.broadcast(iy, ix).shape, bool)  # noqa: E731
    regions = {ti.name: half, tj.name: none}
    split = SimpleNamespace(pixel_region=lambda v, name: regions[v.name])
    by_name = {r.name: r for r in (rec_i, rec_j)}
    with pytest.raises(ValueError, match="0 training pixels"):
        fit_crossband(tj, others, [(0, H, 0, W)], region=none)
    kw = dict(fit_box=64, max_boxes=1000)
    pooled = band_crossband([ti, tj], others, by_name, split, "eiv", **kw)
    # No pixel subsampled: on the pixels g covers, the same pixels as the coadd's own fit,
    # so the same model.
    own = fit_crossband(ti, others, [(0, H, 0, W)], region=half, method="eiv")
    both = pooled.fits[1]
    assert both.n_pix == own.n_pix and both.bands == ["g"]
    np.testing.assert_allclose(both.coef, own.coef, rtol=1e-8)
    assert both.intercept == pytest.approx(own.intercept, rel=1e-8, abs=1e-10)
    assert both.coef[0] == pytest.approx(1.0, abs=0.06)
    assert set(pooled.fits) <= {0, 1}
    assert pooled.provenance["coadds"] == [ti.name]
    # The pixel budget is shared by the boxes: a capped fit stays within it.
    capped = band_crossband([ti, tj], others, by_name, split, "ols", max_pix=5000, **kw)
    full = band_crossband([ti, tj], others, by_name, split, "ols", **kw)
    assert 0 < capped.n_pix <= 5000 < full.n_pix
    assert capped.fits[1].coef[0] == pytest.approx(full.fits[1].coef[0], abs=0.1)
    # A box budget reads fewer boxes and keeps the colour.
    few = band_crossband(
        [ti, tj], others, by_name, split, "ols", fit_box=64, max_boxes=6
    )
    assert 0 < few.n_pix < full.n_pix
    assert few.fits[1].coef[0] == pytest.approx(full.fits[1].coef[0], abs=0.1)
    # The control of the patch in tune cells comes from the band's fit.
    co = crossband_control(tj, others, full, box=(0, H, 0, W))
    y, ok, _ = tj.read_box(0, H, 0, W)
    assert co.valid.sum() > 0.8 * ok.sum()
    # The fit is saved and reused for the same inputs, refitted for other inputs.
    from run_ssl_wide import band_crossband_cached

    split.describe = lambda: {"nside": 1}
    cache = tmp_path / "fits"
    first = band_crossband_cached([ti, tj], others, by_name, split, "ols", cache)
    again = band_crossband_cached([ti, tj], others, by_name, split, "ols", cache)
    assert "reused" in again.provenance and "reused" not in first.provenance
    assert again.as_dict() == json.loads(json.dumps(first.as_dict()))
    co1 = crossband_control(tj, others, first, box=(0, H, 0, W))
    co2 = crossband_control(tj, others, again, box=(0, H, 0, W))
    np.testing.assert_array_equal(co2.valid, co1.valid)
    np.testing.assert_allclose(co2.mean[co2.valid], co1.mean[co1.valid], rtol=1e-12)
    split.describe = lambda: {"nside": 2}
    other = band_crossband_cached([ti, tj], others, by_name, split, "ols", cache)
    assert "reused" not in other.provenance
    # The band fails closed only when none of its coadds has training pixels.
    regions[ti.name] = none
    with pytest.raises(ValueError, match=r"band i \(2 coadds\): 0 training pixels"):
        band_crossband([ti, tj], others, by_name, split, "ols", **kw)


def test_crossband_patterns_fit_the_bands_that_cover_each_pixel() -> None:
    """Where a band does not cover a pixel, the model is the best linear predictor from the
    bands that do (fitted where only they cover), not the full model with that band zeroed;
    a pattern without enough training pixels falls back to its largest fitted subset."""
    from ssl_controls import fit_crossband_pooled

    rng = np.random.default_rng(0)
    n = 40_000
    x1 = rng.normal(0, 3, n)
    x2 = 0.5 * x1 + rng.normal(0, 1, n)
    y = 1.0 * x1 + 1.0 * x2 + 0.2 + rng.normal(0, 0.3, n)
    X = np.stack([x1, x2], 1) + rng.normal(0, 0.01, (n, 2))
    XV = np.full((n, 2), 1e-4)
    have = np.ones((n, 2), bool)
    have[n // 2 :, 1] = False  # band "b" covers half the pixels
    have[-5:, :] = False  # a few pixels with neither band: too few for their own model
    groups = {"a": [], "b": []}
    fit = fit_crossband_pooled(
        [(y, np.full(n, 0.09), np.where(have, X, 0.0), XV, have)], groups, "t"
    )
    assert set(fit.fits) == {3, 1} and "none" in fit.skipped
    np.testing.assert_allclose(fit.fits[3].coef, [1.0, 1.0], atol=0.02)
    # Without b, the conditional slope on a: 1 + Cov(x1, x2) / Var(x1) = 1.5.
    assert fit.fits[1].bands == ["a"]
    assert fit.fits[1].coef[0] == pytest.approx(1.5, abs=0.02)
    # Pixels covered by b alone use no fitted subset of theirs: invalid; with both: model 3.
    probe = np.array([[True, True], [True, False], [False, True], [False, False]])
    Xp = np.array([[2.0, 1.0], [2.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    mu, vx, s0, ok, nb = fit.apply(Xp, np.full((4, 2), 1e-4), probe)
    assert ok.tolist() == [True, True, False, False] and nb.tolist() == [2, 1, 0, 0]
    assert mu[0] == pytest.approx(3.2, abs=0.05) and mu[1] == pytest.approx(
        3.2, abs=0.05
    )
    assert s0[1] > s0[0]  # the model without b leaves more scatter
    d = fit.as_dict()
    assert set(d["patterns"]) == {"a+b", "a"} and d["n_pix"] == n - 5


def test_crossband_extra_variance_grows_with_flux() -> None:
    """Sources differ in colour, so a colour model's residual grows with their flux: the
    extra variance s0^2 + k^2 m^2 is fitted, and bright pixels are calibrated where a
    constant extra variance leaves them overconfident (the W1 pilot's control, 6 Dec). The
    regressors' noise, which enters both the prediction and its residual, does not pass
    for a flux-dependent scatter."""
    from dataclasses import replace

    from ssl_controls import CrossBandPatterns, extra_variance_fit, fit_crossband_pooled

    rng = np.random.default_rng(1)
    n = 200_000

    def fit_on(f: np.ndarray, sx: float):
        x = f + rng.normal(0, sx, n)
        y = f * (1 + 0.1 * rng.normal(0, 1, n)) + rng.normal(0, 1, n)
        y = y + rng.normal(0, 0.5, n)
        have = np.ones((n, 1), bool)
        sample = (y, np.ones(n), x[:, None], np.full((n, 1), sx * sx), have)
        return fit_crossband_pooled([sample], {"a": []}, "t"), x, y

    # Mostly sky, and source pixels over three decades of flux with colours spread by 10 %.
    f = np.where(rng.random(n) < 0.7, 0.0, 10 ** rng.uniform(0, 3, n))
    pats, x, y = fit_on(f, 1.0)
    fit = pats.fits[1]
    assert fit.coef[0] == pytest.approx(1.0, abs=0.01)
    assert fit.scatter_frac2 == pytest.approx(0.01, rel=0.1)
    assert fit.scatter0 == pytest.approx(0.25, abs=0.05)
    have = np.ones((n, 1), bool)
    bright = x > 200
    for model in (fit, replace(fit, scatter_frac2=0.0)):
        mu, vx, ex, ok, _ = CrossBandPatterns(["a"], {1: model}).apply(
            x[:, None], np.ones((n, 1)), have
        )
        z = (y - mu) / np.sqrt(1.0 + vx + ex)
        if model is fit:
            for m in (x < 3, (x > 3) & (x < 200), bright):
                assert abs(z[m].std() - 1) < 0.03
        else:
            assert z[bright].std() > 3
    # Empty sky seen through noisy regressors: no flux-dependent scatter, although mu^2 and
    # the squared residual share the regressors' noise.
    pats, _, _ = fit_on(np.zeros(n), 3.0)
    assert pats.fits[1].scatter_frac2 < 0.01
    # Old fits (no scatter_frac2) load with a constant extra variance.
    d = pats.as_dict()
    del d["patterns"]["a"]["scatter_frac2"]
    assert CrossBandPatterns.from_dict(d).fits[1].scatter_frac2 == 0.0
    # The non-negative fit itself (no regressor noise): exact on either term, else clipped.
    m2 = np.linspace(0, 10, 101)
    mu, z0, w = np.sqrt(m2), np.zeros_like(m2), np.ones_like(m2)
    assert extra_variance_fit(0.3 + 2 * m2, mu, z0, w) == pytest.approx((0.3, 2.0))
    assert extra_variance_fit(np.full(101, -1.0), mu, z0, w) == (0.0, 0.0)
    s0, k2 = extra_variance_fit(2 * m2 - 0.5, mu, z0, w)
    assert s0 == 0.0 and k2 == pytest.approx(2 - 0.5 * m2.sum() / (m2 @ m2))


def test_coadd_windows_block_holdout_and_split_prediction(coadds) -> None:
    vs = list(_views(coadds).values())
    window, token = 3.0, 0.5
    builder = WindowBuilder(
        vs,
        window_arcsec=window,
        token_arcsec=token,
        value_scale=dataset_value_scale(vs),
        epoch0=epoch_reference(vs),
    )
    sp = SkySplit(nside=8192, ra0_deg=RA0, dec0_deg=DEC0, seed=0)
    # One coadd per band: a held-out band (T2) or a masked block of the band itself (T1 with
    # block holdout, where the target's own view is the same-band context).
    for task in (
        Task(ladder="T2", loss_margin_arcsec=0.5),
        Task(
            ladder="T1",
            loss_margin_arcsec=0.5,
            holdout="block",
            block_half_arcsec=0.75,
            block_guard_arcsec=0.2,
        ),
    ):
        smp = WindowSampler(vs, builder, task, seed=0, centre_ok=sp.centre_ok("train"))
        batch = smp.sample_batch(3)
        batch.validate()
        assert int(batch.targets.pix_mask.sum()) > 0
    model = _small_model(window, token)
    tgt = next(v for v in vs if v.meta.band == "i")
    box = (60, 260, 60, 260)
    reg = sp.pixel_region(tgt, "tune")
    p = predict_exposure(
        model,
        tgt,
        builder,
        stride_arcsec=1.0,
        region=reg,
        box=box,
        block_guard_arcsec=0.2,
        batch_size=8,
    )
    IY, IX = np.mgrid[box[0] : box[1], box[2] : box[3]]
    in_tune = reg(IY, IX)
    assert p.valid.any()
    assert not (p.valid & ~in_tune).any()
    assert torch.isfinite(torch.as_tensor(p.mean[p.valid])).all()
    assert math.isfinite(float(np.nanmean(p.var)))


def test_prediction_batches_capped_by_pairs_and_halved_on_oom(coadds) -> None:
    """A pair budget or an out-of-memory split changes the batches, never the result."""
    vs = list(_views(coadds).values())
    window, token = 3.0, 0.5
    builder = WindowBuilder(
        vs,
        window_arcsec=window,
        token_arcsec=token,
        value_scale=dataset_value_scale(vs),
        epoch0=epoch_reference(vs),
    )
    model = _small_model(window, token)
    tgt = next(v for v in vs if v.meta.band == "i")
    kw = dict(stride_arcsec=1.0, ladder="T2", region=None, box=(60, 110, 60, 110))
    ref = predict_exposure(model, tgt, builder, batch_size=8, **kw)
    assert ref.valid.any() and ref.timing["n_oom_splits"] == 0

    class Tight(torch.nn.Module):
        """The model, out of memory on batches of more than 2 windows."""

        def __init__(self, m):
            super().__init__()
            self.m, self.sizes = m, []

        def forward(self, ctx, q, vs_):
            self.sizes.append(int(ctx.mask.shape[0]))
            if ctx.mask.shape[0] > 2:
                raise torch.OutOfMemoryError("simulated")
            return self.m(ctx, q, vs_)

    tight = Tight(model)
    p = predict_exposure(tight, tgt, builder, batch_size=8, **kw)
    assert p.timing["n_oom_splits"] >= 2
    assert max(n for n in tight.sizes[-3:]) <= 2  # the lowered budget sticks
    np.testing.assert_array_equal(p.valid, ref.valid)
    np.testing.assert_allclose(p.mean[p.valid], ref.mean[ref.valid], rtol=1e-5)
    np.testing.assert_allclose(p.var[p.valid], ref.var[ref.valid], rtol=1e-5)
    # A budget of one window's pairs runs one window per batch.
    one = Tight(model)
    q = predict_exposure(one, tgt, builder, batch_size=8, max_pairs=1.0, **kw)
    assert set(one.sizes) == {1} and q.timing["n_oom_splits"] == 0
    np.testing.assert_allclose(q.mean[q.valid], ref.mean[ref.valid], rtol=1e-5)

    class Never(Tight):
        def forward(self, ctx, q, vs_):
            raise torch.OutOfMemoryError("simulated")

    with pytest.raises(torch.OutOfMemoryError):
        predict_exposure(Never(model), tgt, builder, batch_size=8, **kw)


def test_embedding_batches_capped_by_pairs_and_halved_on_oom(coadds) -> None:
    """As for predictions: the pair budget and OOM splits never change the features."""
    from ssl_embed import embed_positions

    vs = list(_views(coadds).values())
    window, token = 3.0, 0.5
    builder = WindowBuilder(
        vs,
        window_arcsec=window,
        token_arcsec=token,
        value_scale=dataset_value_scale(vs),
        epoch0=epoch_reference(vs),
    )
    enc = _small_model(window, token).encoder
    C = np.random.default_rng(0).uniform(-8, 8, (13, 2))
    ref = embed_positions(enc, builder, C, batch_size=8)
    assert ref["valid"].sum() >= 10

    class Tight(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m, self.sizes = m, []
            self.dim, self.window_arcsec = m.dim, m.window_arcsec
            self.latent_side = m.latent_side

        def forward(self, ctx):
            self.sizes.append(int(ctx.mask.shape[0]))
            if ctx.mask.shape[0] > 2:
                raise torch.OutOfMemoryError("simulated")
            return self.m(ctx)

    tight = Tight(enc)
    got = embed_positions(tight, builder, C, batch_size=8)
    assert max(tight.sizes[-3:]) <= 2
    one = Tight(enc)
    cap = embed_positions(one, builder, C, batch_size=8, max_pairs=1.0)
    assert set(one.sizes) == {1}
    for r in (got, cap):
        np.testing.assert_array_equal(r["valid"], ref["valid"])
        for k in ("feat_centre", "feat_mean", "feat_tokens"):
            v = ref["valid"]
            np.testing.assert_allclose(r[k][v], ref[k][v], rtol=1e-4, atol=1e-5)


def test_predicted_boxes_are_a_seeded_sample_of_the_split(coadds) -> None:
    from types import SimpleNamespace

    from run_ssl_wide import boxes_of, predict_boxes

    vs = _views(coadds)
    targets = [vs["i"], vs["g"]]
    by_name = {v.name: SimpleNamespace(inner_box=None) for v in targets}
    sp = SkySplit(nside=8192, ra0_deg=RA0, dec0_deg=DEC0, seed=0)
    every, n = predict_boxes(targets, sp, "tune", by_name, 32)
    assert sum(len(b) for b in every.values()) == n > 8
    for t in targets:  # all boxes with a tune pixel, exactly
        fn = sp.pixel_region(t, "tune")
        want = [
            b
            for b in boxes_of(t, 32, None)
            if fn(*np.mgrid[b[0] : b[1], b[2] : b[3]]).any()
        ]
        assert every.get(t.name, []) == want
    some, n2 = predict_boxes(targets, sp, "tune", by_name, 32, max_boxes=6, seed=3)
    again, _ = predict_boxes(targets, sp, "tune", by_name, 32, max_boxes=6, seed=3)
    other, _ = predict_boxes(targets, sp, "tune", by_name, 32, max_boxes=6, seed=4)
    assert some == again != other
    assert sum(len(b) for b in some.values()) == 6 and n2 <= n
    for (
        name,
        bs,
    ) in some.items():  # the 16 pixel grid only ever finds boxes with a pixel
        assert set(bs) <= set(every[name])


def test_wide_cli_synthetic_end_to_end(tmp_path: Path) -> None:
    from run_ssl_wide import main

    out = tmp_path / "wide"
    main(
        [
            "synthetic",
            "--out",
            str(out),
            "--device",
            "cpu",
            "--steps",
            "4",
            "--eval-every",
            "2",
        ]
    )
    import json

    rep = json.loads((out / "score" / "score_report.json").read_text())
    assert rep["exchangeable_unit_kinds"] == ["sky_cell"] and rep["n_units"] > 1
    assert set(rep["classes_unquarantined"]["<1"]["methods"]) == {
        "ssl",
        "crossband_ols",
    }
    # Residual power by angular frequency, for both methods on the same masks.
    sp = rep["residual_spectrum"]
    assert sp["n_boxes"] > 0 and sp["reference"] == "crossband_ols"
    assert len(sp["methods"]["ssl"]["ratio_to_reference"]) == len(
        sp["k_cycles_per_arcsec"]
    )
    # Seed-range verdicts per class: a second copy of the predictions stands in for a second
    # seed (zero spread), so every class gets a verdict above or below the reference.
    import argparse
    import shutil

    from run_ssl_wide import cmd_score

    shutil.copytree(out / "pred" / "ssl", out / "pred" / "ssl_b")
    sa = argparse.Namespace(
        manifest=str(out / "region.json"),
        pred_dir=str(out / "pred"),
        methods="ssl,ssl_b,crossband_ols",
        reference="crossband_ols",
        split="tune",
        nside=16384,
        split_seed=0,
        split_fractions="train=0.4,stop=0.2,tune=0.2,untouched=0.2",
        n_boot=50,
        seed=0,
        out=str(out / "score_seeds"),
        spectrum=0,
        seed_group=["ssl=ssl,ssl_b"],
        common_variance=0,
    )
    sr = cmd_score(sa)["seed_range"]["ssl"]
    assert sr["members"] == ["ssl", "ssl_b"]
    v = sr["<1"]["methods"]["ssl"]
    assert v["seed_range"] == 0.0 and v["verdict"].endswith("_above_seed_range")
    from ssl_digest import score_section

    assert any(
        "Seed range of ssl (ssl, ssl_b)" in x for x in score_section(out, "score_seeds")
    )
    # The digest reads the reports back.
    from ssl_digest import digest

    md = digest(out)
    assert "| model | stage |" in md and "| model | completion |" in md
    assert "| SNR class |" in md and "cycles/arcsec" in md
    assert "ΔLPD, data variance only" in md
    assert "| SNR class | method | CRPS |" in md
    cr = rep["crps"]["classes_rare_quarantined"]
    assert set(cr) == set(rep["classes_rare_quarantined"])
    assert set(cr["<1"]["methods"]) == {"ssl", "crossband_ols"}
    assert cr["<1"]["n_data"] == rep["classes_rare_quarantined"]["<1"]["n_data"]
    assert "missing: inject/inject_report.json" in md
    assert "## Prediction cost" in md and "| ssl | cpu |" in md
    # Common variance: the same classes, every mean under the data variance alone.
    cvc = rep["common_variance"]["classes_rare_quarantined"]
    assert set(cvc) == set(rep["classes_rare_quarantined"])
    assert set(cvc["<1"]["methods"]) == {"ssl", "crossband_ols"}
    # The control alone on the model's boxes, from the cached fit: the predict step's files.
    import numpy as np

    ctl = out / "pred" / "crossband_ols"
    before = {p.name: dict(np.load(p)) for p in ctl.glob("*.npz")}
    for p in ctl.glob("*.npz"):
        p.unlink()
    main(
        [
            "control",
            "--manifest",
            str(out / "region.json"),
            "--nside",
            "16384",
            "--split-fractions",
            "train=0.4,stop=0.2,tune=0.2,untouched=0.2",
            "--pred-dir",
            str(out / "pred"),
            "--like",
            "ssl",
            "--out",
            str(out / "unused"),
        ]
    )
    after = {p.name: dict(np.load(p)) for p in ctl.glob("*.npz")}
    assert before and set(after) == set(before)
    for k, b in before.items():
        for f in ("mean", "var", "valid", "y0", "x0"):
            np.testing.assert_array_equal(after[k][f], b[f])
    crep = json.loads((out / "pred" / "control_report_ols.json").read_text())
    assert crep["controls"] and len(crep["files"]) == len(before)
    assert all("reused" in c for c in crep["controls"].values())
    # A standard decoder on the frozen encoder of that model: the encoder is copied and
    # kept, the decoder is fresh and trained.
    import torch

    main(
        [
            "train",
            "--manifest",
            str(out / "region.json"),
            "--nside",
            "16384",
            "--split-fractions",
            "train=0.4,stop=0.2,tune=0.2,untouched=0.2",
            "--out",
            str(out / "stddec"),
            "--encoder-from",
            str(out / "model" / "model.pt"),
            "--margin",
            "0.5",
            "--block-half",
            "0.75",
            "--block-guard",
            "0.2",
            "--dec-depth",
            "1",
            "--steps",
            "2",
            "--eval-every",
            "1",
            "--warmup",
            "1",
            "--workers",
            "0",
            "--n-stop-batches",
            "2",
            "--batch-size",
            "2",
            "--device",
            "cpu",
        ]
    )
    src = torch.load(out / "model" / "model.pt", weights_only=False)
    std = torch.load(out / "stddec" / "model.pt", weights_only=False)
    assert std["model_kwargs"]["dim"] == src["model_kwargs"]["dim"]
    enc = [k for k in src["state_dict"] if k.startswith("encoder.")]
    assert enc and all(
        torch.equal(src["state_dict"][k], std["state_dict"][k]) for k in enc
    )
    dec = [k for k in std["state_dict"] if k.startswith("decoder.")]
    assert any(
        src["state_dict"][k].shape != std["state_dict"][k].shape
        or not torch.equal(src["state_dict"][k], std["state_dict"][k])
        for k in dec
        if k in src["state_dict"]
    ) or any(k not in src["state_dict"] for k in dec)
    tr = json.loads((out / "stddec" / "train_report.json").read_text())
    assert tr["encoder_from"].endswith("model.pt")
    # Two fields in one model: a renamed copy of the region stands in for a second field,
    # so both get the same usable area and half the windows.
    reg2 = json.loads((out / "region.json").read_text())
    name1 = reg2["region"]["name"]
    reg2["region"]["name"] = name1 + "_copy"
    (out / "region2.json").write_text(json.dumps(reg2))
    common = [
        "train",
        "--manifest",
        str(out / "region.json"),
        "--nside",
        "16384",
        "--split-fractions",
        "train=0.4,stop=0.2,tune=0.2,untouched=0.2",
        "--window",
        "3.0",
        "--token",
        "0.5",
        "--margin",
        "0.5",
        "--block-half",
        "0.75",
        "--block-guard",
        "0.2",
        "--dim",
        "16",
        "--depth",
        "1",
        "--heads",
        "2",
        "--dec-depth",
        "1",
        "--steps",
        "2",
        "--eval-every",
        "1",
        "--warmup",
        "1",
        "--workers",
        "0",
        "--n-stop-batches",
        "2",
        "--batch-size",
        "2",
        "--device",
        "cpu",
    ]
    main(
        [
            *common,
            "--out",
            str(out / "two"),
            "--extra-manifest",
            str(out / "region2.json"),
        ]
    )
    tr = json.loads((out / "two" / "train_report.json").read_text())
    f1, f2 = (tr["fields"][n] for n in (name1, name1 + "_copy"))
    assert f1["usable_deg2"]["train"] > 0
    assert f1["usable_deg2"] == f2["usable_deg2"] and f1["cells"] == f2["cells"]
    ck2 = torch.load(out / "two" / "model.pt", weights_only=False)
    assert ck2["extra_manifests"] == [str(out / "region2.json")]
    with pytest.raises(SystemExit):
        main(
            [
                *common,
                "--out",
                str(out / "dup"),
                "--extra-manifest",
                str(out / "region.json"),
            ]
        )
    # Every scored file was predicted on tune cells only.
    for f in (out / "pred" / "ssl").glob("*.npz"):
        assert json.loads(str(np.load(f)["provenance"]))["split"] == "tune"
    # The synthetic run opens calibrated records.
    reg = json.loads((out / "region.json").read_text())
    assert all(r["calib"] is not None for r in reg["records"])


def _vault(root: Path):
    """A stand-in for the VOSpace vault: `vos:<rel>` is the file `root/<rel>`."""
    calls: list[str] = []

    def fetch(uri: str, dst: str) -> None:
        calls.append(uri)
        shutil.copy(root / uri[len("vos:") :], dst)

    return fetch, calls


def test_vault_files_fetched_once_checked_and_evicted(coadds, tmp_path: Path) -> None:
    vault = tmp_path / "vault" / "clauds" / "tilesv5"
    vault.mkdir(parents=True)
    for r in coadds:
        shutil.copy(r.image_path, vault / Path(r.image_path).name)
    fetch, calls = _vault(tmp_path / "vault")
    size = max((vault / Path(r.image_path).name).stat().st_size for r in coadds)
    cache = ssl_coadds._VosCache(str(tmp_path / "cache"), int(2.5 * size), fetch)
    uris = [f"vos:clauds/tilesv5/{Path(r.image_path).name}" for r in coadds]
    a = cache.local(uris[0])
    assert a == str(tmp_path / "cache" / "clauds" / "tilesv5" / Path(a).name)
    assert cache.local(uris[0]) == a and calls == [uris[0]]  # fetched once
    for u in uris[1:]:
        cache.local(u)
    # Past the budget the least recently used copies go; they come back on demand.
    kept = [u for u in uris if Path(cache._dst(u)).exists()]
    assert uris[0] not in kept and uris[-1] in kept and len(kept) <= 2
    assert Path(cache.local(uris[0])).exists() and calls.count(uris[0]) == 2

    # A truncated download fails and leaves nothing behind.
    def cut(uri: str, dst: str) -> None:
        data = (tmp_path / "vault" / uri[len("vos:") :]).read_bytes()
        Path(dst).write_bytes(data[: len(data) - 2880])

    bad = ssl_coadds._VosCache(str(tmp_path / "cache2"), 10 * size, cut, backoff_s=0)
    for u in uris[:2]:  # a single-image tile and an afw file with archive tables
        with pytest.raises(RuntimeError, match="failed 4 times"):
            bad.local(u)
    left = [
        f
        for f in (tmp_path / "cache2").rglob("*")
        if f.is_file() and not f.name.endswith(".lock")
    ]
    assert left == []
    with pytest.raises(ValueError, match="ots"):
        ssl_coadds._VosCache("/arc/projects/ots/x", size, fetch)._dst(uris[0])


def test_vault_copy_retries_transient_errors(coadds, tmp_path: Path) -> None:
    vault = tmp_path / "vault" / "clauds"
    vault.mkdir(parents=True)
    shutil.copy(coadds[0].image_path, vault / "t.fits")
    fetch, calls = _vault(tmp_path / "vault")

    class Unprintable(Exception):  # as the vos client's wrapped HTTP errors
        def __str__(self):
            return Exception("HTTPError")  # type: ignore[return-value]

    def flaky(uri: str, dst: str) -> None:
        if len(calls) < 2:
            calls.append(uri)
            raise Unprintable()
        fetch(uri, dst)

    cache = ssl_coadds._VosCache(str(tmp_path / "c"), 1 << 30, flaky, backoff_s=0)
    assert Path(cache.local("vos:clauds/t.fits")).exists()
    assert cache.n_retries == 2 and len(calls) == 3
    assert ssl_coadds.describe_error(Unprintable("x")) == "Unprintable: ('x',)"


def _moved(rec, d: Path):
    """`rec` with its files copied into directory d."""
    d.mkdir(parents=True, exist_ok=True)
    kw = {}
    for k in ("image_path", "noise_path", "mask_path"):
        p = getattr(rec, k)
        if p:
            q = d / Path(p).name
            if not q.exists():
                shutil.copy(p, q)
            kw[k] = str(q)
    return replace(rec, **kw)


def test_staged_inputs_copied_once_and_read_locally(
    coadds, tmp_path: Path, monkeypatch
) -> None:
    src = tmp_path / "arc" / "ultravista"
    rec = _moved(coadds[0], src)
    paths = sorted({p for p in (rec.image_path, rec.noise_path, rec.mask_path) if p})
    stage = ssl_coadds._StageCache(str(tmp_path / "stage"), 1 << 30, [str(src)])
    monkeypatch.setattr(ssl_coadds, "STAGE", stage)
    box = (3, 61, 5, 70)
    ref = coadd_view(coadds[0], ra0_deg=RA0, dec0_deg=DEC0).read_box(*box)
    got = coadd_view(rec, ra0_deg=RA0, dec0_deg=DEC0).read_box(*box)
    for a, b in zip(got, ref):
        np.testing.assert_array_equal(a, b)
    # Each file copied once, under the cache at its absolute path, and read from there.
    copies = sorted(
        str(f)
        for f in (tmp_path / "stage").rglob("*")
        if f.is_file() and not f.name.endswith(".lock")
    )
    assert copies == sorted(stage._dst(p) for p in paths)
    assert stage.n_fetched == len(paths)
    assert stage.bytes_fetched == sum(Path(p).stat().st_size for p in paths)
    assert stage._dst(paths[0]).startswith(str(tmp_path / "stage") + "/")
    coadd_view(rec, ra0_deg=RA0, dec0_deg=DEC0).read_box(*box)
    assert stage.n_fetched == len(paths)
    # A copy that went away (evicted) is made again on the next open.
    for p in paths:
        Path(stage._dst(p)).unlink()
        READERS.drop(p)
    BLOCKS.clear()
    got = coadd_view(rec, ra0_deg=RA0, dec0_deg=DEC0).read_box(*box)
    np.testing.assert_array_equal(got[0], ref[0])
    assert stage.n_fetched == 2 * len(paths)
    # Only files under a prefix directory are staged; never vault paths.
    assert stage.covers(str(src / "sub" / "x.fits"))
    assert not stage.covers(str(tmp_path / "arc" / "ultravista2" / "x.fits"))
    assert not stage.covers(coadds[0].image_path)
    assert not stage.covers("vos:clauds/tilesv5/x.fits")
    # The cache sits on local scratch: never under /arc or a staged prefix.
    for root, pre in (
        ("/arc/projects/astroai/s", "/arc/projects/ots"),
        (str(src / "c"), str(src)),
    ):
        with pytest.raises(ValueError, match="local scratch"):
            ssl_coadds._StageCache(root, 1, [pre])
    st = ssl_coadds.read_stats()
    assert st["planes"][rec.survey]["reads"] > 0 and st["staged"]["n"] == 2 * len(paths)
    line = ssl_coadds.format_read_stats(st)
    assert rec.survey in line and "staged copies" in line


def test_prefetch_copies_vault_and_staged_files_before_use(
    coadds, tmp_path: Path, monkeypatch
) -> None:
    import argparse

    import run_ssl_wide
    from run_ssl_wide import write_region

    def main(args):  # the command's report
        ns = argparse.Namespace(manifest=args[2], workers=0, log_seconds=120.0)
        return run_ssl_wide.cmd_prefetch(ns)

    vault = tmp_path / "vault" / "clauds"
    vault.mkdir(parents=True)
    a, b = coadds[0], coadds[1]
    shutil.copy(a.image_path, vault / "t.fits")
    fetch, calls = _vault(tmp_path / "vault")
    monkeypatch.setattr(
        ssl_coadds, "VOS", ssl_coadds._VosCache(str(tmp_path / "vc"), 1 << 30, fetch)
    )
    staged = _moved(b, tmp_path / "arc" / "uv")
    stage = ssl_coadds._StageCache(
        str(tmp_path / "st"), 1 << 30, [str(tmp_path / "arc")]
    )
    monkeypatch.setattr(ssl_coadds, "STAGE", stage)
    monkeypatch.setattr(run_ssl_wide, "STAGE", stage)
    recs = [
        replace(a, image_path="vos:clauds/t.fits", noise_path=None, mask_path=None),
        staged,
        coadds[2],  # read in place: not copied
    ]
    m = tmp_path / "region.json"
    write_region(m, {"name": "t", "ra0_deg": RA0, "dec0_deg": DEC0}, recs)
    want = {p for p in (staged.image_path, staged.noise_path, staged.mask_path) if p}
    rep = main(["prefetch", "--manifest", str(m), "--workers", "0"])
    assert rep["files"] == 1 + len(want) and rep["vault_files"] == 1
    assert calls == ["vos:clauds/t.fits"] and stage.n_fetched == len(want)
    assert all(Path(stage._dst(p)).exists() for p in want)
    rep = main(["prefetch", "--manifest", str(m), "--workers", "0"])
    assert calls == ["vos:clauds/t.fits"] and stage.n_fetched == len(want)
    # A copy that cannot be made fails the step, naming the file.
    bad = [
        replace(
            a, image_path="vos:clauds/missing.fits", noise_path=None, mask_path=None
        )
    ]
    write_region(m, {"name": "t", "ra0_deg": RA0, "dec0_deg": DEC0}, bad)
    monkeypatch.setattr(ssl_coadds.VOS, "backoff_s", 0.0)
    with pytest.raises(SystemExit, match="1 copies failed"):
        main(["prefetch", "--manifest", str(m), "--workers", "0"])
    # A file read in place that has gone fails the step before any copy starts.
    calls.clear()
    gone = replace(coadds[2], image_path=str(tmp_path / "gone" / "calexp.fits"))
    write_region(m, {"name": "t", "ra0_deg": RA0, "dec0_deg": DEC0}, [recs[0], gone])
    with pytest.raises(SystemExit, match="1 of .* files read in place are missing"):
        main(["prefetch", "--manifest", str(m), "--workers", "0"])
    assert calls == []


def test_stall_watchdog_writes_stacks_once_per_stall(monkeypatch, capfd) -> None:
    import faulthandler
    import os
    import time

    monkeypatch.setattr(ssl_coadds, "STALL_S", 0.3)
    monkeypatch.setitem(ssl_coadds._BEAT, "pid", 0)
    monkeypatch.setitem(ssl_coadds._BEAT, "t", 0.0)
    try:
        ssl_coadds.heartbeat()
        time.sleep(0.9)
    finally:
        faulthandler.cancel_dump_traceback_later()
    err = capfd.readouterr().err
    assert err.count("Timeout (") == 1
    assert "test_stall_watchdog_writes_stacks_once_per_stall" in err
    # Another process (a forked worker) leaves the watchdog alone.
    monkeypatch.setitem(ssl_coadds._BEAT, "pid", os.getpid() + 1)
    monkeypatch.setitem(ssl_coadds._BEAT, "t", 0.0)
    try:
        ssl_coadds.heartbeat()
        time.sleep(0.6)
    finally:
        faulthandler.cancel_dump_traceback_later()
    assert "Timeout (" not in capfd.readouterr().err


def test_read_profile_times_in_place_and_local_reads(
    coadds, tmp_path: Path, monkeypatch
) -> None:
    from run_ssl_wide import main, write_region

    recs = [r for r in coadds if r.survey != "HSC"] + [
        next(r for r in coadds if r.survey == "HSC")
    ]
    # Calibrated records open without file access, as in a run.
    recs = [calibrate_record(r, ra0_deg=RA0, dec0_deg=DEC0) for r in recs]
    raw = tmp_path / "raw.json"
    write_region(raw, {"name": "t", "ra0_deg": RA0, "dec0_deg": DEC0}, recs)
    out = tmp_path / "prof.json"
    args = ["read-profile", "--manifest", str(raw), "--windows", "2", "--box", "40"]
    main(args + ["--tmp-dir", str(tmp_path), "--out", str(out)])
    rep = json.loads(out.read_text())
    assert set(rep["summary"]) == {f"{r.survey}:{r.band}" for r in recs}
    for r in rep["rows"]:
        assert r["n_blocks"] >= 1 and r["mb"] > 0 and r["inplace_read_s"] > 0
        assert r["local_read_s"] > 0 and set(r["copies"]) == {"temporary"}
    assert not list(tmp_path.glob("read_profile_*"))  # temporary copies removed
    # Files under a staged prefix are timed from the stage cache.
    d = Path(recs[0].image_path).parent
    monkeypatch.setattr(
        ssl_coadds,
        "STAGE",
        ssl_coadds._StageCache(str(tmp_path / "s"), 1 << 30, [str(d)]),
    )
    import run_ssl_wide

    monkeypatch.setattr(run_ssl_wide, "STAGE", ssl_coadds.STAGE)
    main(args + ["--surveys", recs[0].survey, "--out", str(out)])
    rep = json.loads(out.read_text())
    kinds = {k for r in rep["rows"] for k in r["copies"]}
    assert kinds <= {"staged", "stage cache"} and "staged" in kinds
    assert all(v["copy_mb_per_s"] for v in rep["summary"].values())


def test_embedding_order_follows_the_sky_and_leaves_features_unchanged(coadds) -> None:
    from ssl_embed import embed_positions, locality_order

    rng = np.random.default_rng(1)
    r = rng.uniform(-100, 100, (500, 2))
    r[7] = np.nan
    o = locality_order(r)
    assert sorted(o.tolist()) == list(range(500)) and o[-1] == 7
    step = np.linalg.norm(np.diff(r[o[:-1]], axis=0), axis=1)
    rand = np.linalg.norm(np.diff(np.delete(r, 7, axis=0), axis=0), axis=1)
    assert np.median(step) < 0.25 * np.median(rand)
    vs = list(_views(coadds).values())
    builder = WindowBuilder(
        vs,
        window_arcsec=3.0,
        token_arcsec=0.5,
        value_scale=dataset_value_scale(vs),
        epoch0=epoch_reference(vs),
    )
    enc = _small_model(3.0, 0.5).encoder
    C = np.random.default_rng(0).uniform(-8, 8, (11, 2))
    ref = embed_positions(enc, builder, C, batch_size=4, log_seconds=1e-9)
    p = np.random.default_rng(2).permutation(len(C))
    got = embed_positions(enc, builder, C[p], batch_size=4)
    np.testing.assert_array_equal(got["valid"], ref["valid"][p])
    v = ref["valid"][p]
    np.testing.assert_allclose(
        got["feat_centre"][v], ref["feat_centre"][p][v], rtol=1e-4, atol=1e-5
    )


def test_reading_order_sweeps_block_rows_with_non_finite_last(coadds) -> None:
    from ssl_embed import locality_order, reading_order

    vs = list(_views(coadds, block=128, strip_rows=64).values())
    h = min(v.spec.block_hw[0] * v.pix_scale_arcsec for v in vs)
    rng = np.random.default_rng(3)
    r = rng.uniform(-30, 30, (400, 2))
    r[[5, 77]] = np.nan
    o = reading_order(vs, r)
    assert sorted(o.tolist()) == list(range(400)) and set(o[-2:].tolist()) == {5, 77}
    band = np.floor((r[o[:-2], 1] - np.nanmin(r[:, 1])) / h)
    assert np.all(np.diff(band) >= 0)
    for b in np.unique(band):
        x = r[o[:-2], 0][band == b]
        assert np.all(np.diff(x) >= 0) if b % 2 == 0 else np.all(np.diff(x) <= 0)
    # Views held in memory have no blocks: Morton order.
    from types import SimpleNamespace

    mem = [SimpleNamespace(lazy=False, spec=SimpleNamespace(), pix_scale_arcsec=0.2)]
    np.testing.assert_array_equal(reading_order(mem, r), locality_order(r))


def test_parallel_embedding_matches_serial_with_apertures(coadds) -> None:
    from ssl_embed import aperture_fluxes, band_order, embed_positions

    vs = list(_views(coadds).values())
    builder = WindowBuilder(
        vs,
        window_arcsec=3.0,
        token_arcsec=0.5,
        value_scale=dataset_value_scale(vs),
        epoch0=epoch_reference(vs),
    )
    enc = _small_model(3.0, 0.5).encoder
    C = np.random.default_rng(4).uniform(-8, 8, (23, 2))
    C[3] = np.nan
    ref = embed_positions(enc, builder, C, batch_size=4, chunk=5)
    bands, radii = band_order(vs), [0.5, 1.0]

    def apertures(r):
        ap = aperture_fluxes(vs, r, radii, bands)
        per = {k: ap[k] for k in ("ap_flux", "ap_err", "ap_frac")}
        return per, {k: ap[k] for k in ("ap_radii", "bands")}

    rep: dict = {}
    ssl_coadds.BLOCKS.clear()  # the workers read the planes themselves
    got = embed_positions(
        enc,
        builder,
        C,
        batch_size=4,
        workers=2,
        chunk=4,
        extra=apertures,
        report=rep,
        log_seconds=1e-9,
    )
    assert ref["valid"].sum() >= 15 and not got["valid"][3]
    for k in ("valid", "n_frames", "n_tokens"):
        np.testing.assert_array_equal(got[k], ref[k])
    v = ref["valid"]
    for k in ("feat_centre", "feat_mean", "feat_tokens"):
        np.testing.assert_allclose(got[k][v], ref[k][v], rtol=1e-4, atol=1e-5)
    ap = aperture_fluxes(vs, C, radii, bands)
    for k in ("ap_flux", "ap_err", "ap_frac", "ap_radii"):
        np.testing.assert_array_equal(got[k], ap[k])
    assert got["bands"].tolist() == bands
    # The workers' read counters are summed, the parent's earlier reads left out.
    assert rep["workers"] == 2 and rep["build_seconds"] > 0
    assert sum(p["reads"] for p in rep["reads"]["planes"].values()) > 0


def test_named_hdus_resolve_from_headers_read_by_index(coadds, monkeypatch) -> None:
    import torchfits

    rec = next(r for r in coadds if r.survey == "HSC")
    assert ssl_coadds.hdu_index(rec.image_path, " variance ") == 3
    with pytest.raises(ValueError, match="'NOPE' among .*IMAGE"):
        ssl_coadds.hdu_index(rec.image_path, "NOPE")

    # torchfits 1.3.3 missed IMAGE by name in the real HSC calexps; names never reach it.
    def by_index_only(fn):
        def f(path, hdu, *args, **kw):
            if isinstance(hdu, str):
                raise RuntimeError(f"name lookup of {hdu}")
            return fn(path, hdu, *args, **kw)

        return f

    for n in ("read_header", "read_shape", "open_subset_reader"):
        monkeypatch.setattr(torchfits, n, by_index_only(getattr(torchfits, n)))
    ssl_coadds._HDU_INDEX.clear()
    READERS.drop(rec.image_path)
    BLOCKS.clear()
    cal = calibrate_record(rec, ra0_deg=RA0, dec0_deg=DEC0)
    v = coadd_view(cal, ra0_deg=RA0, dec0_deg=DEC0)
    y, ok, var = v.read_box(0, 64, 0, 64)
    assert ok.any() and np.isfinite(var[ok]).all()


def test_missing_psf_size_takes_the_band_median(coadds) -> None:
    from ssl_coadds import MissingPsfSize, fill_missing_psf

    u = next(r for r in coadds if r.survey == "CLAUDS")
    LAYOUTS["_test_nopsf"] = replace(LAYOUTS[u.layout], psf_fwhm_keys=("NOPE",))
    try:
        bare = replace(u, psf_r50_arcsec=None, layout="_test_nopsf", name="bare")
        with pytest.raises(MissingPsfSize):
            calibrate_record(bare, ra0_deg=RA0, dec0_deg=DEC0)
        miss = calibrate_record(bare, ra0_deg=RA0, dec0_deg=DEC0, require_psf=False)
        assert miss.calib["psf_r50_source"] == "missing"
        with pytest.raises(ValueError, match="no PSF size"):
            coadd_view(miss, ra0_deg=RA0, dec0_deg=DEC0)
        cards = calibrate_record(
            replace(u, psf_r50_arcsec=None), ra0_deg=RA0, dec0_deg=DEC0
        )
        assert cards.calib["psf_r50_source"] == "IQFINAL/2"
        r50 = cards.calib["psf_r50_arcsec"]
        wider = replace(cards, calib={**cards.calib, "psf_r50_arcsec": r50 + 0.2})
        out, failed, filled = fill_missing_psf([cards, miss, wider])
        assert failed == [] and filled == {"CLAUDS|u": 1}
        assert out[1].calib["psf_r50_arcsec"] == pytest.approx(r50 + 0.1)
        assert out[1].calib["psf_r50_source"] == "median of 2 CLAUDS|u files"
        coadd_view(out[1], ra0_deg=RA0, dec0_deg=DEC0)
        # No file of the band with a PSF size: the record fails.
        out, failed, filled = fill_missing_psf([miss])
        assert out == [] and filled == {} and "no CLAUDS|u file" in failed[0][1]
    finally:
        LAYOUTS.pop("_test_nopsf")


def test_calibrate_stops_when_every_probe_of_a_band_fails(coadds, tmp_path) -> None:
    from run_ssl_wide import main, write_region

    region = {"name": "t", "ra0_deg": RA0, "dec0_deg": DEC0}
    recs = list(coadds) + [
        replace(r, name=f"{r.name}_b", psf_r50_arcsec=None, calib=None) for r in coadds
    ]
    raw = tmp_path / "raw.json"
    write_region(raw, region, recs)
    args = ["calibrate", "--manifest", str(raw), "--workers", "0"]
    main(args + ["--out", str(tmp_path / "ok.json")])
    rep = json.loads((tmp_path / "ok.calibrate_report.json").read_text())
    # HSC calexps carry no seeing card: copies without a record PSF take the band's.
    assert rep["n_ok"] == len(recs)
    assert rep["psf_from_band_median"] == {"HSC|g": 1, "HSC|i": 1}
    gone = [
        replace(r, image_path=str(tmp_path / "gone.fits")) if r.band == "g" else r
        for r in recs
    ]
    write_region(raw, region, gone)
    with pytest.raises(SystemExit, match=r"every probe .* HSC\|g \("):
        main(args + ["--out", str(tmp_path / "bad.json"), "--max-failed-frac", "1"])
    assert not (tmp_path / "bad.json").exists()


def test_variance_tracking_sees_data_derived_planes(coadds, tmp_path) -> None:
    from ssl_coadds import variance_tracking

    rng = np.random.default_rng(0)
    # Sky-subtracted counts on a sky of 400 (gain 1): a data-derived plane v = 400 + y.
    y = rng.normal(0.0, 20.0, (600, 600))
    ok = np.ones(y.shape, bool)
    v = 400.0 + y
    t = variance_tracking(y, ok, v)
    assert t["slope"] == pytest.approx(1.0, rel=0.03)
    assert t["sigma"] == pytest.approx(20.0, rel=0.01)
    # The bias it reports is the bias of the 1 / v weighted mean: about one count.
    wm = float((y / v).sum() / (1.0 / v).sum())
    assert t["bias_per_pixel"] == pytest.approx(wm, rel=0.1)
    assert t["bias_per_pixel"] == pytest.approx(-1.0, rel=0.1)
    # A plane from a smooth model does not follow the noise.
    t0 = variance_tracking(y, ok, np.full(y.shape, 400.0))
    assert abs(t0["slope"]) < 1e-9 and abs(t0["bias_per_pixel"]) < 1e-9
    # The audit runs on coadds (read only).
    from run_ssl_wide import main, write_region

    raw = tmp_path / "raw.json"
    write_region(raw, {"name": "t", "ra0_deg": RA0, "dec0_deg": DEC0}, list(coadds))
    out = tmp_path / "audit.json"
    args = [
        "variance-audit",
        "--manifest",
        str(raw),
        "--per-band",
        "1",
        "--blocks",
        "2",
    ]
    main(args + ["--block", "200", "--out", str(out)])
    rep = json.loads(out.read_text())
    assert set(rep["bands"]) == {"g", "i"}
    assert all(b["n_blocks"] >= 1 for b in rep["bands"].values())
    assert all(math.isfinite(b["median_slope"]) for b in rep["bands"].values())


def test_external_band_spellings() -> None:
    """The index's band spellings map to one band; anything else fails closed, every
    unreadable row listed at once."""
    from ssl_wide_manifest import FIELDS, _external_band, external_records

    uv = "/arc/projects/astroai/ext/ultravista_dr6/UVISTA_{}_12_01_24_allpaw.fits"
    for band, want in [
        ("UVISTA-H", "H"),
        ("UVISTA-Ks", "Ks"),
        ("UVISTA_KS", "Ks"),
        ("ULTRAVISTA-Y", "Y"),
        ("J", "J"),
        ("K", "Ks"),
    ]:
        f = uv.format({"H": "H", "Ks": "Ks", "Y": "Y", "J": "J"}[want])
        assert _external_band("UltraVISTA", band, f) == ("UltraVISTA", want)
    assert _external_band(
        "CLAUDS", "u*", "vos:clauds/tilesv5/Mega-uS_9813_4c4.fits"
    ) == (
        "CLAUDS",
        "uS",
    )
    with pytest.raises(ValueError, match="file name"):
        _external_band("UltraVISTA", "UVISTA-J", uv.format("H"))
    with pytest.raises(ValueError, match="unknown UltraVISTA band"):
        _external_band("UltraVISTA", "UVISTA-NB118", uv.format("NB118"))
    rows = [
        {"source": "UltraVISTA", "kind": "native", "band": b, "image": uv.format(b)}
        for b in ("NB118", "Z")
    ]
    with pytest.raises(ValueError, match=r"2 of 2 index rows unreadable"):
        external_records(rows, FIELDS["COSMOS"])


def test_region_manifest_from_hsc_directory_and_index(
    coadds, tmp_path: Path, monkeypatch
) -> None:
    """The COSMOS builder on files named and indexed like the /arc products, with CLAUDS
    read from a stand-in vault on first use."""
    import json
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq
    from run_ssl_wide import main
    from ssl_synth import tan_header

    by = {r.band: r for r in coadds}
    hsc = tmp_path / "pdr3_dud"
    hsc.mkdir()
    for band, tract in (("g", 9813), ("i", 9813), ("i", 8524)):
        shutil.copy(
            by[band].image_path, hsc / f"calexp-HSC-{band.upper()}-{tract}-4%252C4.fits"
        )
    (hsc / "pdr3_dud_catalog.parquet").write_text("not a coadd")
    staged = tmp_path / "vault" / "clauds" / "tilesv5"
    staged.mkdir(parents=True)
    shutil.copy(by["u"].image_path, staged / "Mega-u_9813_4c4.fits")
    shutil.copy(by["u"].noise_path, staged / "Mega-u_9813_4c4.weight.fits")
    fetch, calls = _vault(tmp_path / "vault")
    monkeypatch.setattr(
        ssl_coadds, "VOS", ssl_coadds._VosCache(str(tmp_path / "cache"), 1 << 30, fetch)
    )
    ks = next(b for b in SYNTH_COADD_BANDS if b.band == "Ks")
    cards = tan_header(
        ks.size_px, ks.size_px, ks.pix_scale_arcsec, RA0, DEC0, ks.rot_deg
    )
    base = {
        "image_hdu": 0,
        "noise_hdu": 0,
        "noise_kind": "inverse_variance",
        "zero_point_ab": 30.0,
        "njy_per_count": 3.631,
        "mask": None,
        "mask_hdu": None,
        "mask_bad_bits": -1,
        "group": None,
        "tile_id": None,
        "wcs_cards": None,
        "nx": None,
        "ny": None,
    }
    rows = [
        {
            **base,
            "source": "CLAUDS-U",
            "kind": "grid",
            "band": "u",
            "tract": 9813,
            "patch": "4,4",
            "image": "vos:clauds/tilesv5/Mega-u_9813_4c4.fits",
            "noise": "vos:clauds/tilesv5/Mega-u_9813_4c4.weight.fits",
        },
        {
            **base,
            "source": "CLAUDS-USTAR",
            "kind": "grid",
            "band": "uS",
            "tract": 8524,
            "patch": "4,4",
            "image": "vos:clauds/tilesv5/Mega-uS_8524_4c4.fits",
            "noise": "vos:clauds/tilesv5/Mega-uS_8524_4c4.weight.fits",
        },
        {
            **base,
            "source": "UltraVISTA",
            "kind": "native",
            "band": "UVISTA-Ks",  # as the /arc index writes it
            "tract": None,
            "patch": None,
            "tile_id": "dr6",
            "wcs_cards": json.dumps(cards),
            "nx": ks.size_px,
            "ny": ks.size_px,
            "image": by["Ks"].image_path,
            "noise": by["Ks"].noise_path,
        },
    ]
    index = tmp_path / "external_bands.parquet"
    pq.write_table(pa.Table.from_pylist(rows), index)
    common = ["--field", "COSMOS", "--hsc-dir", str(hsc), "--index", str(index)]
    raw = tmp_path / "cosmos_raw.json"
    main(["manifest", *common, "--out", str(raw)])
    assert calls == []  # building the manifest reads no vault file
    reg = json.loads(raw.read_text())
    names = sorted(r["name"] for r in reg["records"])
    assert names == [
        "clauds_u_9813_4_4",
        "hsc_g_9813_4_4",
        "hsc_i_9813_4_4",
        "ultravista_Ks_dr6",
    ]
    assert reg["region"]["ra0_deg"] == pytest.approx(150.116)
    rec = {r["name"]: r for r in reg["records"]}
    assert rec["hsc_i_9813_4_4"]["unit"] == "HSC|i|COSMOS"
    assert rec["clauds_u_9813_4_4"]["layout"] == "image_relweight"
    assert (
        rec["clauds_u_9813_4_4"]["image_path"]
        == "vos:clauds/tilesv5/Mega-u_9813_4c4.fits"
    )
    cal = tmp_path / "cosmos.json"
    main(["calibrate", "--manifest", str(raw), "--out", str(cal), "--workers", "0"])
    reg = json.loads(cal.read_text())
    rec = {r["name"]: r for r in reg["records"]}
    hsc_i = rec["hsc_i_9813_4_4"]
    H, W = hsc_i["calib"]["shape"]
    assert hsc_i["inner_box"] == [100, H - 100, 100, W - 100]
    assert hsc_i["calib"]["zero_point_source"].startswith("PhotoCalib")
    assert rec["ultravista_Ks_dr6"]["inner_box"] is None
    assert rec["ultravista_Ks_dr6"]["calib"]["zero_point"] == 30.0
    u = next(b for b in SYNTH_COADD_BANDS if b.band == "u")
    assert rec["clauds_u_9813_4_4"]["calib"]["weight_scale"] == pytest.approx(
        u.weight_const, rel=0.05
    )
    rep = json.loads(cal.with_suffix(".calibrate_report.json").read_text())
    assert rep["n_failed"] == 0
    assert rep["grid_alignment_arcsec"]["CLAUDS|u"] < 1e-3
    # Calibration fetched the tile and its weights once each; the record keeps the vault
    # path, and a prefix map still points at a local copy when there is one.
    assert sorted(calls) == [
        "vos:clauds/tilesv5/Mega-u_9813_4c4.fits",
        "vos:clauds/tilesv5/Mega-u_9813_4c4.weight.fits",
    ]
    assert rec["clauds_u_9813_4_4"]["image_path"].startswith("vos:")
    main(
        [
            "manifest",
            *common,
            "--path-map",
            f"vos:clauds/tilesv5={staged}",
            "--out",
            str(raw),
        ]
    )
    reg = json.loads(raw.read_text())
    assert any(
        r["image_path"] == str(staged / "Mega-u_9813_4c4.fits") for r in reg["records"]
    )


class _GridSpec:
    """An in-memory image on a TAN grid, for controls tested on known random fields."""

    def __init__(self, y, var0, pix_arcsec: float = 0.2) -> None:
        from space_loaders import TorchskyTangentWCS
        from ssl_synth import tan_header

        H, W = y.shape
        self.y, self.var0 = y, var0
        self.mask = np.ones(y.shape, dtype=bool)
        self.wcs = TorchskyTangentWCS(
            tan_header(H, W, pix_arcsec, RA0, DEC0, 0.3), RA0, DEC0, shape_hw=(H, W)
        )
        self.psf_r50_arcsec = 0.4
        self.detector_position = False


def test_block_control_kriges_a_known_field() -> None:
    """On a Gaussian field plus white noise, the kriging control is calibrated and beats
    the ring mean; it never uses a pixel of the model's excluded square."""
    from ssl_controls import block_control, fit_block_control
    from ssl_geometry import ExposureMeta, ExposureView

    rng = np.random.default_rng(3)
    H = W = 240
    k = np.fft.fftfreq(H)[:, None] ** 2 + np.fft.fftfreq(W)[None, :] ** 2
    field = np.fft.ifft2(
        np.fft.fft2(rng.normal(size=(H, W))) * np.exp(-0.5 * k * (2 * np.pi * 2.5) ** 2)
    ).real
    field *= 1.0 / field.std()
    sig = 0.3
    y = field + rng.normal(0, sig, (H, W))
    view = ExposureView(
        _GridSpec(y, np.full((H, W), sig**2)),
        ExposureMeta("grf", "T", "x", (0.5, 0.6), "T|x"),
        grid_step=8,
    )
    train = lambda iy, ix: np.asarray(ix) < W // 2  # noqa: E731
    test = lambda iy, ix: np.asarray(ix) >= W // 2 + 20  # noqa: E731
    fit = fit_block_control(
        view,
        {},
        [(0, H, 0, W)],
        region=train,
        block_half_arcsec=0.4,
        guard_arcsec=0.2,
        ring_arcsec=1.0,
    )
    assert fit.K[fit.lag, fit.lag] == pytest.approx(1 + sig**2, rel=0.15)
    pred = block_control(
        view, {}, fit, stride_arcsec=0.8, box=(20, H - 20, 20, W - 20), region=test
    )
    v = pred.valid
    truth = y[20 : H - 20, 20 : W - 20]
    z = (truth[v] - pred.mean[v]) / np.sqrt(pred.var[v])
    assert v.sum() > 5000
    assert 0.85 < float(np.mean(z**2)) < 1.15
    mse_krig = float(np.mean((truth[v] - pred.mean[v]) ** 2))
    assert mse_krig < 0.5 * float(np.var(truth[v]))  # far better than the mean
    # Containment: every pixel within the model's excluded sky square of a tile centre
    # lies inside the control's excluded pixel square around the nearest pixel.
    s = 0.8
    ex = 0.5 * s + 0.2
    for c in rng.uniform(-15, 15, size=(50, 2)):
        c = (np.floor(c / s) + 0.5) * s
        cy, cx = np.rint(view.sky_to_pix(c[None, :])[0, ::-1]).astype(int)
        d = np.arange(-15, 16)
        DY, DX = np.meshgrid(d, d, indexing="ij")
        iy, ix = (cy + DY).ravel(), (cx + DX).ravel()
        off = view.pix_to_sky(iy, ix) - c
        inside = np.all(np.abs(off) <= ex, axis=1)
        assert np.all(
            np.maximum(np.abs(DY.ravel()), np.abs(DX.ravel()))[inside] <= fit.h_ex
        )


def test_block_control_of_a_coadd_without_training_pixels() -> None:
    """A coadd inside test cells has no training pixel of its own: its block control is
    its band's, fitted on the training pixels of the band's other coadds (nearest first),
    with the same covariance as a coadd's own fit."""
    from types import SimpleNamespace

    from run_ssl_wide import block_control_fit
    from ssl_controls import (
        BlockControlShortfall,
        fit_block_control,
        fit_block_control_band,
    )
    from ssl_geometry import ExposureMeta, ExposureView

    rng = np.random.default_rng(5)
    H = W = 160
    k = np.fft.fftfreq(H)[:, None] ** 2 + np.fft.fftfreq(W)[None, :] ** 2
    sig = 0.3

    def grf_view(name: str) -> ExposureView:
        f = np.fft.ifft2(
            np.fft.fft2(rng.normal(size=(H, W)))
            * np.exp(-0.5 * k * (2 * np.pi * 2.5) ** 2)
        ).real
        y = f / f.std() + rng.normal(0, sig, (H, W))
        return ExposureView(
            _GridSpec(y, np.full((H, W), sig**2)),
            ExposureMeta(name, "T", "x", (0.5, 0.6), "T|x"),
            grid_step=8,
        )

    inside, a, b = grf_view("inside"), grf_view("a"), grf_view("b")
    none = lambda iy, ix: np.zeros(np.shape(iy), dtype=bool)  # noqa: E731
    every = lambda iy, ix: np.ones(np.shape(iy), dtype=bool)  # noqa: E731
    geom = dict(block_half_arcsec=0.4, guard_arcsec=0.2, ring_arcsec=1.0)
    with pytest.raises(BlockControlShortfall) as e:
        fit_block_control(inside, {}, [(0, H, 0, W)], region=none, **geom)
    assert e.value.n_pix == 0
    own = fit_block_control(a, {}, [(0, H, 0, W)], region=every, **geom)
    band = fit_block_control_band(
        [(inside, [(0, H, 0, W)], none), (a, [(0, H, 0, W)], every)], {}, **geom
    )
    assert band.pooled_from == ("a",) and band.as_dict()["pooled_from"] == ["a"]
    assert np.allclose(band.K, own.K) and band.n_pix == own.n_pix
    assert own.pooled_from == () and own.K[own.lag, own.lag] == pytest.approx(
        1 + sig**2, rel=0.2
    )
    # Through the predict helper: the coadd's own fit when it has training pixels, else
    # the band's (cached), from its other coadds; a band without any fails closed.
    split = SimpleNamespace(
        pixel_region=lambda v, name: none if v.name == "inside" else every
    )
    by_name = {v.name: SimpleNamespace(inner_box=None) for v in (inside, a, b)}
    cache: dict = {}
    kw = dict(
        block_half_arcsec=0.4,
        guard_arcsec=0.2,
        ring_arcsec=1.0,
        crossband=None,
        cache=cache,
    )
    views = [inside, a, b]
    fa = block_control_fit(a, views, {}, by_name, split, 160, **kw)
    assert fa.pooled_from == () and not cache
    fi = block_control_fit(inside, views, {}, by_name, split, 160, **kw)
    assert set(fi.pooled_from) <= {"a", "b"} and len(fi.pooled_from) >= 1
    assert block_control_fit(inside, views, {}, by_name, split, 160, **kw) is fi
    with pytest.raises(BlockControlShortfall):
        block_control_fit(
            inside, [inside], {}, by_name, split, 160, **{**kw, "cache": {}}
        )


def test_block_control_on_coadds_beats_crossband(coadds) -> None:
    """With other bands, kriging the band's residual adds what colours cannot: sources whose
    colour departs from the mean relation. The kriging variance is stationary, so the
    comparison is with the cross-band control under a constant extra variance; its
    flux-dependent one (k^2 m^2) is the better variance on bright pixels."""
    from dataclasses import replace

    from ssl_controls import (
        block_control,
        crossband_control,
        fit_block_control,
        fit_crossband,
    )

    views = _views(coadds)
    t = views["g"]
    others = {b: [v] for b, v in views.items() if b != "g"}
    train = lambda iy, ix: np.asarray(ix) < t.W // 2  # noqa: E731
    test = lambda iy, ix: np.asarray(ix) >= t.W // 2  # noqa: E731
    box = (0, t.H, 0, t.W)
    cb = fit_crossband(t, others, [box], region=train)
    fit = fit_block_control(
        t,
        others,
        [box],
        region=train,
        block_half_arcsec=0.75,
        guard_arcsec=0.2,
        crossband=cb,
    )
    kb = block_control(t, others, fit, stride_arcsec=1.5, box=box, region=test)
    assert cb.scatter_frac2 > 0
    co = crossband_control(
        t, others, replace(cb, scatter_frac2=0.0), box=box, region=test
    )
    y, ok, _ = t.read_box(*box)
    both = kb.valid & co.valid
    assert both.sum() > 0.8 * co.valid.sum()

    def nll(p, m):
        r = y[m] - p.mean[m]
        return float(np.mean(0.5 * r * r / p.var[m] + 0.5 * np.log(p.var[m])))

    # On sources the ring adds what the colours miss; on empty sky (most of this sparse
    # field) both reduce to the noise, so overall they tie within a few thousandths.
    truth = np.load(next(r for r in coadds if r.band == "g").extra["truth"])
    _, _, v0 = t.read_box(*box)
    bright = both & (truth > 3 * np.sqrt(v0))
    assert bright.sum() > 100
    assert nll(kb, bright) < nll(co, bright) - 0.2
    assert nll(kb, both) < nll(co, both) + 0.01
    mse = lambda p, m: float(np.mean((y[m] - p.mean[m]) ** 2))  # noqa: E731
    assert mse(kb, bright) < mse(co, bright)
    cf = crossband_control(t, others, cb, box=box, region=test)
    assert nll(cf, bright) < nll(co, bright)
    z = (y[both] - kb.mean[both]) / np.sqrt(kb.var[both])
    assert 0.7 < float(np.mean(z**2)) < 1.4


def test_wide_cli_block_holdout_with_kriging_control(tmp_path: Path) -> None:
    import json

    from run_ssl_wide import main

    out = tmp_path / "wide_block"
    main(
        [
            "synthetic",
            "--out",
            str(out),
            "--device",
            "cpu",
            "--steps",
            "4",
            "--eval-every",
            "2",
            "--holdout",
            "block",
            "--target-bands",
            "g",
        ]
    )
    rep = json.loads((out / "score" / "score_report.json").read_text())
    assert rep["n_units"] > 1
    assert set(rep["classes_unquarantined"]["<1"]["methods"]) == {
        "ssl",
        "crossband_ols",
        "blockkrig",
    }
    pr = json.loads((out / "pred" / "predict_report_ssl.json").read_text())
    assert all(f["block_control_valid"] > 0 for f in pr["files"].values())


def test_chunked_sampler_keeps_uniform_centres_and_reads_fewer_blocks(coadds) -> None:
    from scipy.stats import ks_2samp

    views = [coadd_view(r, ra0_deg=RA0, dec0_deg=DEC0, block=64) for r in coadds]
    b = WindowBuilder(
        views,
        window_arcsec=3.0,
        token_arcsec=0.5,
        value_scale=dataset_value_scale(views),
        epoch0=epoch_reference(views),
    )
    task = Task(ladder="T2", objective="completion", loss_margin_arcsec=0.5)
    tg = [v for v in views if v.meta.band == "i"]
    budget = BLOCKS.budget
    out, misses = {}, {}
    try:
        for name, cache, kw in (
            ("global", 2_000_000, {}),
            ("chunk", 2_000_000, dict(chunk_arcsec=12.0, per_chunk=8)),
            # Four open squares need a larger cache (here twice: equal misses at 2 MB).
            ("global4", 4_000_000, {}),
            (
                "streams",
                4_000_000,
                dict(chunk_arcsec=12.0, per_chunk=8, chunk_streams=4),
            ),
        ):
            # A cache smaller than the field's blocks, as on a survey.
            BLOCKS.clear()
            BLOCKS.resize(cache)
            s = WindowSampler(tg, b, task, seed=3, **kw)
            out[name] = np.array([s.sample().centre for _ in range(400)])
            misses[name] = BLOCKS.stats()["misses"]
    finally:
        BLOCKS.clear()
        BLOCKS.resize(budget)
    # Same distribution of centres (each chunk's anchor is uniform over the footprint).
    for k in range(2):
        assert ks_2samp(out["global"][:, k], out["chunk"][:, k]).pvalue > 1e-3
        assert ks_2samp(out["global"][:, k], out["streams"][:, k]).pvalue > 1e-3
    # With 4 streams, a batch of 8 spans 4 squares; one stream's windows share a square.
    sq4 = np.floor(out["streams"] / 12.0)
    n_sq = [len({tuple(q) for q in sq4[i : i + 8]}) for i in range(0, 400, 8)]
    assert np.mean(n_sq) > 3.5
    assert np.all(sq4[4:] == sq4[:-4], axis=1).mean() > 0.7
    assert misses["streams"] < 0.5 * misses["global4"]
    # Runs of per_chunk windows share one sky square.
    sq = np.floor(out["chunk"] / 12.0)
    same = np.all(sq[1:] == sq[:-1], axis=1)
    assert same.mean() > 0.8
    assert misses["chunk"] < 0.5 * misses["global"]


def test_chunk_points_stay_uniform_where_coverage_varies(coadds) -> None:
    # A square half on one detector and half on five: chunk points stay uniform. The old
    # 1 / coverage acceptance on uniform proposals gave 1/6 of the points to the right.
    views = [coadd_view(r, ra0_deg=RA0, dec0_deg=DEC0) for r in coadds]
    b = WindowBuilder(
        views,
        window_arcsec=3.0,
        token_arcsec=0.5,
        value_scale=dataset_value_scale(views),
        epoch0=epoch_reference(views),
    )
    task = Task(ladder="T2", objective="completion", loss_margin_arcsec=0.5)
    s = WindowSampler(views[:1], b, task, seed=5, chunk_arcsec=100.0, per_chunk=4)
    s._chunk_lo = np.array([-50.0, -50.0])
    s.coverage = lambda r: np.where(r[:, 1] < 30.0, np.where(r[:, 0] > 0.0, 5, 1), 0)
    for _ in range(300):
        s._refill_chunk(100)
    r = np.array(s._chunk_queue)
    assert (r[:, 1] < 30.0).all()  # off every detector: dropped
    assert abs((r[:, 0] > 0.0).mean() - 0.5) < 0.02


def test_usable_area_and_field_mixture(coadds) -> None:
    from ssl_regions import SkySplit
    from ssl_sampler import MixtureSampler

    views = [coadd_view(r, ra0_deg=RA0, dec0_deg=DEC0, block=64) for r in coadds]
    b = WindowBuilder(
        views,
        window_arcsec=3.0,
        token_arcsec=0.5,
        value_scale=dataset_value_scale(views),
        epoch0=epoch_reference(views),
    )
    task = Task(ladder="T2", objective="completion", loss_margin_arcsec=0.5)
    tg = [v for v in views if v.meta.band == "i"]
    # One detector: its own area. The same detector twice: still its area (union).
    a1 = WindowSampler(tg[:1], b, task).usable_area()
    np.testing.assert_allclose(a1, tg[0].area_arcsec2, rtol=1e-9)
    a2 = WindowSampler(tg[:1] * 2, b, task).usable_area()
    np.testing.assert_allclose(a2, tg[0].area_arcsec2, rtol=1e-9)
    # Restricted to the train cells: the share of uniform points whose window is in train.
    sp = SkySplit(nside=16384, ra0_deg=RA0, dec0_deg=DEC0, seed=0)
    s = WindowSampler(tg, b, task, centre_ok=sp.centre_ok("train"))
    at = s.usable_area()
    rng = np.random.default_rng(9)
    v = tg[0]
    r = v.pix_to_sky(rng.uniform(0, v.H - 1, 4000), rng.uniform(0, v.W - 1, 4000))
    share = np.mean(sp.windows_in(r, b.half, "train"))
    assert abs(at / v.area_arcsec2 - share) < 0.04 and 0 < at < v.area_arcsec2

    # Mixture: fields drawn in proportion to their weights, kept for per_chunk windows.
    class Stub:
        builder = b

        def __init__(self, k: int):
            self.k = k

        def sample(self) -> int:
            return self.k

    mx = MixtureSampler([Stub(0), Stub(1)], [3.0, 1.0], seed=0, per_chunk=4)
    got = np.array([mx.sample() for _ in range(4000)])
    assert abs(np.mean(got == 0) - 0.75) < 0.03
    assert np.all(got.reshape(-1, 4) == got.reshape(-1, 4)[:, :1])
    with pytest.raises(ValueError):
        MixtureSampler([Stub(0)], [0.0])


def test_specz_from_hats_reads_only_the_field(coadds, tmp_path: Path) -> None:
    """zensus-like HATS catalogues: only partitions touching the field are read, only rows
    on a coadd are kept, the holdout catalogue becomes set 1, and the probe can fit one set
    and score the other."""
    from make_fake_arc import write_fake_zensus
    from ssl_probe import parse_where
    from ssl_specz import extract_specz, hats_partitions

    views = list(_views(coadds).values())
    v = views[0]
    rng = np.random.default_rng(3)
    iy, ix = rng.uniform(0, v.H - 1, 300), rng.uniform(0, v.W - 1, 300)
    r_on = v.pix_to_sky(iy, ix)
    r_off = r_on + 5000.0  # off every coadd, but possibly in a touched partition
    ra, dec = tangent_to_radec(np.r_[r_on, r_off], RA0, DEC0)
    src = np.rec.fromarrays([ra, dec], names="ra,dec")
    z = rng.uniform(0.1, 2.0, len(ra))
    root = write_fake_zensus(tmp_path / "zensus", src, z, RA0, DEC0)
    main = root / "cosmos_field" / "merged_specz" / "final"
    hold = root / "cosmos_field" / "merged_specz_holdout" / "final"
    # hats >= 0.12 names the file hats.properties.
    (hold / "properties").rename(hold / "hats.properties")
    cols, rep = extract_specz(
        [("main", main), ("holdout", hold)], views, RA0, DEC0, ["zspec", "wspec"]
    )
    m = rep["catalogues"]["main"]
    assert m["partitions_read"] < m["partitions"] == len(hats_partitions(main))
    assert m["ra_col"] == "ra" and m["dec_col"] == "dec"
    r = radec_to_tangent(cols["ra"], cols["dec"], RA0, DEC0)
    on = np.zeros(len(r), bool)
    for w in views:
        on |= w.contains(r)
    assert on.all()
    s = cols["specz_set"]
    assert (s == 0).sum() == 300 and (s == 1).sum() == len(range(0, 300, 3))
    good = parse_where(["wspec>=0.9", "zspec>=0.01"], cols)
    assert 0 < good[s == 0].sum() < 300
    with pytest.raises(ValueError, match="schema"):
        extract_specz([("main", main)], views, RA0, DEC0, ["nope"])
    # The check before training reads the same schema, no rows, and fails the same way.
    from run_ssl_wide import main as cli

    cli(["specz-check", "--hats", f"m={main}", "--hats", f"h={hold}"])
    with pytest.raises(ValueError, match="schema"):
        cli(["specz-check", "--hats", f"m={main}", "--columns", "zspec,nope"])


def test_photoz_vault_paths_fetched_once(tmp_path: Path) -> None:
    """Photo-z specs naming vault files get local copies (each file fetched once, checked
    as whole FITS records); other paths and keys are kept as written."""
    import shutil

    from make_fake_arc import write_fake_photoz
    from ssl_coadds import _VosCache
    from ssl_specz import fits_records_complete, localize_photoz

    rng = np.random.default_rng(0)
    pos = np.rec.fromarrays(
        [RA0 + rng.uniform(0, 0.01, 20), np.full(20, DEC0)], names="ra,dec"
    )
    src = write_fake_photoz(tmp_path / "vault", pos, rng.uniform(0.1, 2, 20))
    fetched = []

    def fetch(uri: str, dst: str) -> None:
        fetched.append(uri)
        shutil.copy(src / uri.rsplit("/", 1)[1], dst)

    cache = _VosCache(
        str(tmp_path / "cache"), 1 << 40, fetch, check=fits_records_complete
    )
    v = "vos:clauds/desprez/PublicRelease"
    text = (
        f"name=phos,path={v}/COSMOS-HSCpipe-Phosphoros.fits,z=ZPHOT;"
        f"name=phos6,path={v}/COSMOS-HSCpipe-Phosphoros.fits,z=ZPHOT_6B;"
        "name=other,path=/data/x.parquet,z=Z,lo=L,hi=H"
    )
    out = localize_photoz(text, cache)
    local = str(
        tmp_path
        / "cache"
        / "clauds/desprez/PublicRelease/COSMOS-HSCpipe-Phosphoros.fits"
    )
    assert out == text.replace(f"{v}/COSMOS-HSCpipe-Phosphoros.fits", local)
    assert fetched == [f"{v}/COSMOS-HSCpipe-Phosphoros.fits"]
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"x" * 100)
    with pytest.raises(ValueError, match="whole number of FITS records"):
        fits_records_complete(str(bad))


def test_photoz_matched_with_xmatcher(tmp_path: Path) -> None:
    """Published photo-z tables (FITS and Parquet): the best counterpart within the radius is
    the exact nearest neighbour, -99 values are not redshifts, the 68 % interval comes along
    only when asked, the chance rate matches the catalogue density, and a wrong column
    fails closed with the file's columns listed."""
    pytest.importorskip("xmatcher")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from make_fake_arc import write_fake_photoz
    from ssl_embed import read_table
    from ssl_specz import check_photoz, match_photoz, parse_photoz

    rng = np.random.default_rng(4)
    n = 300
    ra = RA0 + rng.uniform(-0.03, 0.03, n)
    dec = DEC0 + rng.uniform(-0.03, 0.03, n)
    z = rng.uniform(0.1, 2.5, n)
    root = write_fake_photoz(tmp_path, np.rec.fromarrays([ra, dec], names="ra,dec"), z)
    phos = root / "COSMOS-HSCpipe-Phosphoros.fits"
    leph = root / "COSMOS_11bands-SExtractor-Lephare.fits"
    t = read_table(str(phos), ["RA", "DEC", "ZPHOT", "Z_LOW68", "Z_HIGH68"])
    pq.write_table(pa.table(t), tmp_path / "phos.parquet")
    specs = [
        parse_photoz(f"name=phos,path={phos},z=ZPHOT,lo=Z_LOW68,hi=Z_HIGH68"),
        parse_photoz(f"name=phos6,path={phos},z=ZPHOT_6B,lo=Z_LOW68_6B,hi=Z_HIGH68_6B"),
        parse_photoz(f"name=leph,path={leph},z=ZPHOT"),
        parse_photoz(f"name=pq,path={tmp_path / 'phos.parquet'},z=ZPHOT"),
    ]
    cols, rep = match_photoz(ra, dec, specs, RA0, DEC0, radius_arcsec=1.0)

    # Oracle: the exact great-circle nearest catalogue row within 1".
    def unit(a, b):
        a, b = np.radians(a), np.radians(b)
        return np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], -1)

    cos = np.clip(unit(ra, dec) @ unit(t["RA"], t["DEC"]).T, -1.0, 1.0)
    sep = np.degrees(np.arccos(cos)) * 3600.0
    j = sep.argmin(1)
    hit = sep[np.arange(n), j] <= 1.0
    want = np.where(hit, t["ZPHOT"][j], np.nan)
    want[want < 0] = np.nan
    np.testing.assert_allclose(cols["pz_phos"], want, equal_nan=True, rtol=1e-6)
    np.testing.assert_allclose(cols["pz_pq"], want, equal_nan=True, rtol=1e-6)
    np.testing.assert_allclose(
        cols["pz_phos_sep"],
        np.where(hit, sep[np.arange(n), j], np.nan),
        equal_nan=True,
        atol=1e-3,
    )
    c = rep["catalogues"]["phos"]
    assert c["matched"] == int(hit.sum()) and c["invalid_z"] > 0
    assert "pz_leph_lo" not in cols and np.isfinite(cols["pz_phos_lo"]).sum() > 0.8 * n
    assert not np.allclose(cols["pz_phos6"], cols["pz_phos"], equal_nan=True)
    # Chance rate against pi r^2 times the catalogue density on the box (the shifted
    # positions within 30" of an edge, a seventh of them, fall partly off it).
    side = 0.06 * 3600.0
    box = side**2 * math.cos(math.radians(DEC0))
    expect = math.pi * len(t["RA"]) / box * (1.0 - 30.0 / side)
    assert abs(c["chance_frac"] - expect) < 0.5 * expect
    with pytest.raises(ValueError, match="columns"):
        check_photoz([parse_photoz(f"name=x,path={phos},z=NOPE")])
    for bad in (
        f"name=x,path={phos}",
        f"name=x,path={phos},z=ZPHOT,lo=Z_LOW68",
        "name=x",
    ):
        with pytest.raises(ValueError):
            parse_photoz(bad)


def test_relocate_points_a_reused_manifest_at_moved_files(
    coadds, tmp_path: Path
) -> None:
    import argparse

    import run_ssl_wide
    from run_ssl_wide import load_region, write_region

    survey = coadds[0].survey
    old = Path(coadds[0].image_path).parent
    new = tmp_path / "moved"
    new.mkdir()
    ours = [r for r in coadds if r.survey == survey]
    other = replace(coadds[0], survey="Other", image_path="/elsewhere/x.fits")
    m = tmp_path / "region.json"
    reg = {"name": "t", "ra0_deg": RA0, "dec0_deg": DEC0}
    write_region(m, reg, ours + [other])
    before = m.read_text()

    def run(survey_=survey, old_=str(old), new_=str(new)):
        ns = argparse.Namespace(manifest=str(m), survey=survey_, old=old_, new=new_)
        return run_ssl_wide.cmd_relocate(ns)

    # Nothing moved yet: the run stops and the manifest is untouched.
    with pytest.raises(SystemExit, match="missing under"):
        run()
    assert m.read_text() == before
    with pytest.raises(SystemExit, match="outside"):
        run(old_=str(tmp_path / "not_there"))
    with pytest.raises(SystemExit, match="no Nope records"):
        run(survey_="Nope")
    paths = {p for r in ours for p in (r.image_path, r.noise_path, r.mask_path) if p}
    for p in paths:
        shutil.copy(p, new / Path(p).name)
    rep = run(old_=str(old) + "/")
    assert rep["records"] == len(ours) and rep["paths"] == len(paths)
    _, recs = load_region(str(m))
    for r, r0 in zip(recs, ours + [other]):
        if r.survey == survey:
            assert Path(r.image_path).parent == new
            assert Path(r.image_path).name == Path(r0.image_path).name
            assert r.calib == r0.calib and r.band == r0.band
        else:
            assert r == r0
