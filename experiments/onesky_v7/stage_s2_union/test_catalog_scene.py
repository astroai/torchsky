"""Tests of the catalogue-seeded SPHEREx scene (catalog_scene.py) on synthetic HATS catalogues laid out like the
ones on /arc/projects/hats: Euclid DR1 MER deep (primary), its photometry companion joined by object_id, Gaia DR3
joined by gaia_id, UNIONS as a position-angle reference and a CatWISE-like catalogue matched on the sky."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import catalog_scene as cs  # noqa: E402
from specz_xmatch import tangent_to_radec  # noqa: E402

pl = pytest.importorskip("polars")

RA0, DEC0 = 270.0, 66.5607
PIVOT = {
    "VIS": 0.7177,
    "Y": 1.0809,
    "J": 1.3673,
    "H": 1.7714,
    "CH1_EXT_IRAC": 3.5446,
    "CH2_EXT_IRAC": 4.4826,
}


def _write_hats(root: Path, order: int, df, ra_col: str, dec_col: str) -> None:
    from torchsky.sphere.healpix import ang2pix_nested

    pix = ang2pix_nested(
        2**order,
        torch.as_tensor(df[ra_col].to_numpy()),
        torch.as_tensor(df[dec_col].to_numpy()),
    ).numpy()
    df = df.with_columns(pl.Series("_pix", pix))
    for p in np.unique(pix):
        d = (
            root
            / "dataset"
            / f"Norder={order}"
            / f"Dir={(int(p) // 10000) * 10000}"
            / f"Npix={int(p)}"
        )
        d.mkdir(parents=True, exist_ok=True)
        df.filter(pl.col("_pix") == int(p)).drop("_pix").write_parquet(
            d / "part0.parquet"
        )
    (root / "hats.properties").write_text(
        f"dataproduct_type=object\nhats_col_ra={ra_col}\nhats_col_dec={dec_col}\n"
    )


def _table(
    spec: cs.CatalogSpec,
    n: int,
    values: dict[str, np.ndarray],
    exclude: tuple[str, ...] = (),
) -> "pl.DataFrame":
    """Every column the spec reads (NaN unless given), as the real catalogue would have them; `exclude`: the
    columns it takes from the primary (Euclid's companion has no flux_detection_total or vis_det)."""
    cols = {}
    for c in spec.columns():
        if c in exclude:
            continue
        cols[c] = values[c] if c in values else np.full(n, np.nan, np.float32)
    for c, v in values.items():
        cols.setdefault(c, v)
    return pl.DataFrame(cols)


def _truth(rng, n):
    """Power-law SEDs f = A (lam / 1 um)^beta [uJy]."""
    A = 10 ** rng.uniform(0.0, 2.5, n)
    beta = rng.uniform(-1.0, 1.5, n)
    return A, beta, lambda lam: A * lam**beta


def _make(tmp_path, rng, n=400, radius=0.05):
    th = rng.uniform(0, 2 * np.pi, n)
    r = radius * 1.3 * np.sqrt(rng.uniform(0, 1, n))
    ra = RA0 + r * np.cos(th) / math.cos(math.radians(DEC0))
    dec = DEC0 + r * np.sin(th)
    A, beta, sed = _truth(rng, n)
    vis_det = (rng.uniform(0, 1, n) > 0.1).astype(np.int16)
    spurious = (rng.uniform(0, 1, n) > 0.95).astype(np.int16)
    c_ap = rng.uniform(
        0.5, 0.9, n
    )  # template flux / total flux, the same in every band
    oid = np.arange(1000, 1000 + n, dtype=np.int64)
    gaia_id = np.where(rng.uniform(0, 1, n) > 0.8, 4_000_000_000 + oid, -1).astype(
        np.int64
    )
    a_pix = rng.uniform(5.0, 30.0, n)
    ell = rng.uniform(0.0, 0.7, n)
    pa = rng.uniform(-90, 90, n)
    stack_nir = sed(1.4) * 1.1
    v = {
        "ra": ra,
        "dec": dec,
        "object_id": oid,
        "vis_det": vis_det,
        "spurious_flag": spurious,
        "gaia_id": gaia_id,
        "point_like_flag": pl.Series(
            [1 if p else None for p in a_pix < 6.0], dtype=pl.Int16
        ),
        "semimajor_axis": a_pix.astype(np.float32),
        "ellipticity": ell.astype(np.float32),
        "position_angle": pa.astype(np.float32),
        "flux_detection_total": np.where(
            vis_det == 1, sed(PIVOT["VIS"]), stack_nir
        ).astype(np.float32),
        "fluxerr_detection_total": (0.01 * sed(PIVOT["VIS"])).astype(np.float32),
        "avg_trans_wave_vis": np.full(n, PIVOT["VIS"] * 1e4, np.float32),
    }
    for b in ("y", "j", "h"):
        lam = PIVOT[b.upper()]
        v[f"flux_{b}_templfit"] = (c_ap * sed(lam)).astype(np.float32)
        v[f"fluxerr_{b}_templfit"] = (0.02 * c_ap * sed(lam)).astype(np.float32)
        v[f"flux_vis_to_{b}_templfit"] = np.where(
            vis_det == 1, c_ap * sed(PIVOT["VIS"]), 0.01
        ).astype(np.float32)
        v[f"avg_trans_wave_{b}"] = (lam * 1e4 + rng.normal(0, 5, n)).astype(np.float32)
    prim = _table(cs.PRESETS["euclid_dr1_mer"], n, v)
    root = tmp_path / "hats"
    _write_hats(root / "euclid" / "dr1" / "deep" / "deep-hats", 5, prim, "ra", "dec")
    (root / "euclid" / "dr1" / "deep" / "collection.properties").write_text(
        "hats_primary_table_url=deep-hats\n"
    )
    # companion: IRAC on the same ids for 70% of the sources
    has = rng.uniform(0, 1, n) > 0.3
    w = {
        "ra_from_object_id": ra[has],
        "dec_from_object_id": dec[has],
        "object_id": oid[has],
    }
    for b in ("ch1_ext_irac", "ch2_ext_irac"):
        lam = PIVOT[b.upper()]
        w[f"flux_{b}_templfit"] = (c_ap * sed(lam))[has].astype(np.float32)
        w[f"fluxerr_{b}_templfit"] = (0.05 * c_ap * sed(lam))[has].astype(np.float32)
        w[f"flux_vis_to_{b}_templfit"] = np.where(
            vis_det == 1, c_ap * sed(PIVOT["VIS"]), 0.01
        )[has].astype(np.float32)
        w[f"avg_trans_wave_{b}"] = np.full(has.sum(), lam * 1e4, np.float32)
    comp = _table(
        cs.PRESETS["euclid_dr1_mer_photometry"],
        int(has.sum()),
        w,
        exclude=("flux_detection_total", "vis_det"),
    )
    _write_hats(
        root / "euclid" / "dr1" / "phot" / "phot-hats",
        5,
        comp,
        "ra_from_object_id",
        "dec_from_object_id",
    )
    # Gaia: one row per gaia_id; half of them significant parallaxes (stars), half not (compact galaxies)
    gi = np.flatnonzero(gaia_id > 0)
    star = np.arange(gi.size) % 2 == 0
    g = pl.DataFrame(
        {
            "source_id": gaia_id[gi],
            "ra": ra[gi],
            "dec": dec[gi],
            "pmra": np.where(star, 20.0, 0.1),
            "pmdec": np.where(star, -5.0, 0.1),
            "pmra_error": np.full(gi.size, 0.5, np.float32),
            "pmdec_error": np.full(gi.size, 0.5, np.float32),
            "parallax": np.where(star, 3.0, 0.05),
            "parallax_error": np.full(gi.size, 0.2, np.float32),
            "phot_g_mean_mag": np.full(gi.size, 18.0, np.float32),
        }
    )
    _write_hats(root / "gaia" / "dr3", 3, g, "ra", "dec")
    # UNIONS-like reference: THETA_J2000 = the Euclid angle (east of north) + 3 deg noise
    u = pl.DataFrame(
        {
            "ALPHA_J2000": ra,
            "DELTA_J2000": dec,
            "THETA_J2000": (cs._wrap90(pa + rng.normal(0, 3, n))).astype(np.float32),
            "ELLIPTICITY": ell.astype(np.float32),
        }
    )
    _write_hats(root / "unions" / "gaap", 5, u, "ALPHA_J2000", "DELTA_J2000")
    keep = (spurious == 0) & (cs.ang_sep_deg(ra, dec, RA0, DEC0) <= radius)
    return dict(
        root=root,
        ra=ra,
        dec=dec,
        sed=sed,
        vis_det=vis_det,
        c_ap=c_ap,
        keep=keep,
        has=has,
        gaia_id=gaia_id,
        star_ids=set(gaia_id[gi][star].tolist()),
        a_pix=a_pix,
        ell=ell,
        pa=pa,
        oid=oid,
        stack_nir=stack_nir,
        radius=radius,
        spurious=spurious,
    )


def test_units_shapes_and_tangent_plane():
    assert abs(cs.UJY_PER_FLUX_UNIT - 23.5045) < 1e-3
    df = pl.DataFrame(
        {"a": [20.0, 10.0, np.nan], "e": [0.5, 0.0, 0.2], "pa": [30.0, 0.0, 10.0]}
    )
    cov = cs.shape_covariance(
        df, cs.Shape("moments", ("a", "e", "pa"), 0.1, "east_of_north")
    )
    ev, U = np.linalg.eigh(cov[0])
    assert np.allclose(ev, [1.0**2, 2.0**2])  # b = a (1 - e) = 1", a = 2"
    major = U[:, 1] * np.sign(U[1, 1])
    assert np.allclose(major, [math.sin(math.radians(30)), math.cos(math.radians(30))])
    assert np.allclose(cov[1], np.eye(2)) and np.all(cov[2] == 0)
    # the other convention turns the axis by 90 deg
    cov_w = cs.shape_covariance(
        df, cs.Shape("moments", ("a", "e", "pa"), 0.1, "ccw_from_west")
    )
    ev_w, U_w = np.linalg.eigh(cov_w[0])
    major_w = U_w[:, 1] * np.sign(U_w[1, 1])
    assert np.allclose(ev_w, ev) and np.allclose(
        major_w, [-math.sin(math.radians(60)), math.cos(math.radians(60))]
    )
    # tractor: a round exponential-ish source of half-light radius 1.1774" is a sigma = 1" Gaussian
    t = pl.DataFrame({"r": [1.1774100225154747], "e1": [0.0], "e2": [0.0]})
    assert np.allclose(
        cs.shape_covariance(t, cs.Shape("tractor", ("r", "e1", "e2"))), np.eye(2)
    )
    # gnomonic round trip with the fit's inverse projection
    ra = RA0 + np.array([0.0, 0.3, -0.2]) / math.cos(math.radians(DEC0))
    dec = DEC0 + np.array([0.0, 0.1, -0.25])
    xy = cs.radec_to_tangent(ra, dec, RA0, DEC0)
    r2, d2 = tangent_to_radec(xy, RA0, DEC0)
    assert np.allclose(r2, ra, atol=1e-10) and np.allclose(d2, dec, atol=1e-10)
    assert xy[1, 0] > 0 and xy[1, 1] > 0  # east and north are positive
    # magnitudes and nanomaggies
    m = pl.DataFrame({"w1": [15.0], "e": [0.1], "f": [10.0], "iv": [4.0]})
    f, s = cs.band_fluxes_ujy(
        m, cs.Band("W1", 3.35, "w1", "e", "vega_mag", "mag", 2.699)
    )
    assert np.isclose(f[0], 10 ** (-0.4 * (17.699 - 23.9))) and np.isclose(
        s[0], f[0] * 0.4 * math.log(10) * 0.1
    )
    f, s = cs.band_fluxes_ujy(m, cs.Band("g", 0.48, "f", "iv", "nmgy", "ivar"))
    assert np.isclose(f[0], 36.31) and np.isclose(s[0], 0.5 * 3.631)


def test_position_angle_check_tells_the_conventions_apart():
    rng = np.random.default_rng(3)
    pa = rng.uniform(-90, 90, 500)
    ell = rng.uniform(0.3, 0.8, 500)
    ref = cs._wrap90(pa + rng.normal(0, 4, 500))
    c = cs.position_angle_check(pa, ell, ref, ell)
    assert (
        c["best"] == "east_of_north"
        and c["east_of_north"] < 5
        and c["ccw_from_west"] > 80
    )
    c = cs.position_angle_check(cs._wrap90(pa + 90.0), ell, ref, ell)
    assert c["best"] == "ccw_from_west"


def test_scene_from_euclid_its_companion_and_gaia(tmp_path):
    rng = np.random.default_rng(11)
    t = _make(tmp_path, rng)
    root = t["root"]
    out = tmp_path / "scene.npz"
    args = [
        "--ra", str(RA0), "--dec", str(DEC0), "--radius", str(t["radius"]),
        "--primary", f"euclid_dr1_mer={root}/euclid/dr1/deep/deep-hats",
        "--joined", f"euclid_dr1_mer_photometry={root}/euclid/dr1/phot/phot-hats:object_id=object_id",
        "--joined", f"gaia_dr3={root}/gaia/dr3:gaia_id=source_id",
        "--out", str(out),
    ]  # fmt: skip
    assert cs.main(args) == 0
    sc = cs.Scene.load(out)
    keep = t["keep"]
    assert sc.n == keep.sum()
    order = np.argsort(t["oid"][keep])
    assert np.array_equal(np.sort(sc.source_id), t["oid"][keep][order])
    idx = {int(o): i for i, o in enumerate(t["oid"])}
    rows = np.array([idx[int(o)] for o in sc.source_id])
    # bands: in wavelength order, the empty external ones and GALEX left out, wavelengths from avg_trans_wave
    assert sc.bands == ["VIS", "Y", "J", "H", "CH1_EXT_IRAC", "CH2_EXT_IRAC"]
    assert np.allclose(sc.lam_um, [PIVOT[b] for b in sc.bands], rtol=2e-4)
    assert (
        "FUV_EXT_GALEX" in sc.meta["bands_dropped"]
        and "G_EXT_HSC" in sc.meta["bands_dropped"]
    )
    vis = t["vis_det"][rows] == 1
    for j, b in enumerate(sc.bands):
        want = t["sed"](PIVOT[b])[rows]
        got = sc.flux_ujy[:, j]
        if b == "VIS":
            # VIS only for VIS detections (for the others flux_detection_total is the NIR stack)
            assert np.allclose(got[vis], want[vis], rtol=1e-5) and np.all(
                np.isnan(got[~vis])
            )
            continue
        seen = np.isfinite(got)
        if b.startswith("CH"):
            assert np.array_equal(seen, t["has"][rows])
        else:
            assert seen.all()
        # VIS detections: template fluxes scaled to total; NIR-only ones keep the template flux
        assert np.allclose(got[seen & vis], want[seen & vis], rtol=1e-5)
        nir = seen & ~vis
        assert nir.any() and np.allclose(
            got[nir], (t["c_ap"][rows] * want)[nir], rtol=1e-5
        )
    # stars: Gaia matches with significant parallax or proper motion, rendered as points
    want_star = np.array([int(g) in t["star_ids"] for g in t["gaia_id"][rows]])
    assert np.array_equal(sc.is_star, want_star) and want_star.sum() > 5
    gal_gaia = (t["gaia_id"][rows] > 0) & ~want_star
    assert gal_gaia.sum() > 5 and not sc.is_star[gal_gaia].any()
    assert sc.is_point[want_star].all()
    assert np.array_equal(sc.is_point, want_star | (t["a_pix"][rows] < 6.0))
    # shapes: a = semimajor * 0.1", b = a (1 - e)
    tr = np.einsum("nii->n", sc.cov_arcsec2)
    a2 = (0.1 * t["a_pix"][rows]) ** 2
    assert np.allclose(tr, a2 * (1 + (1 - t["ell"][rows]) ** 2), rtol=1e-5)
    # positions and the fit's inputs
    r2, d2 = tangent_to_radec(sc.xy_arcsec, RA0, DEC0)
    assert np.allclose(r2, t["ra"][rows], atol=1e-10) and np.allclose(
        d2, t["dec"][rows], atol=1e-10
    )
    atoms = sc.to_atoms()
    assert atoms.n_atoms == sc.n and np.all(atoms.cov_sky[sc.is_point] == 0)
    free = sc.free_fluxes()
    j = sc.bands.index("H")
    assert np.allclose(free["H"]["flux"] * cs.UJY_PER_FLUX_UNIT, sc.flux_ujy[:, j])
    assert np.isclose(free["H"]["ln_lam"], math.log(sc.lam_um[j]))
    assert np.array_equal(
        free["CH1_EXT_IRAC"]["seen"],
        np.isfinite(sc.flux_ujy[:, sc.bands.index("CH1_EXT_IRAC")]),
    )
    assert np.all(np.isinf(free["VIS"]["sigma"][~vis]))
    summ = json.loads(out.with_suffix(".json").read_text())
    assert (
        summ["n_sources"] == sc.n
        and summ["meta"]["joined"][1]["stars"] == want_star.sum()
    )


def test_flux_priors_from_the_scene_feed_the_spherex_predictions(tmp_path):
    """The scene's free fluxes go straight into the A3 flux priors: the leave-one-band-out interpolation error
    of power-law SEDs sampled at the Euclid + IRAC wavelengths is small, and a SPHEREx wavelength between
    two bands is predicted from them."""
    import spherex_sources as ss

    rng = np.random.default_rng(5)
    t = _make(tmp_path, rng)
    root = t["root"]
    spec, df = cs.PRESETS["euclid_dr1_mer"], None
    df = cs.read_hats_disc(
        f"{root}/euclid/dr1/deep/deep-hats",
        spec.columns(),
        "ra",
        "dec",
        RA0,
        DEC0,
        t["radius"],
    )
    sc = cs.build_scene(RA0, DEC0, t["radius"], (spec, df))
    free = sc.free_fluxes()
    interp = ss.interpolation_error_fraction(free)
    # power laws are not linear in ln lambda, but over one band gap the error is a few per cent at most
    assert interp["n"] > 100 and 0.0 <= interp["delta"] < 0.1


def test_flux_prior_is_the_spherex_prediction_rule(tmp_path):
    """`FluxPrior` gives, source by source, the mean and variance of `spherex_sources._interp_with_variance`
    over the filters that see the source (flat beyond the end ones, exact at a filter), plus (delta p)^2."""
    import spherex_sources as ss

    rng = np.random.default_rng(6)
    t = _make(tmp_path, rng)
    spec = cs.PRESETS["euclid_dr1_mer"]
    df = cs.read_hats_disc(f"{t['root']}/euclid/dr1/deep/deep-hats", spec.columns(), "ra", "dec",
                           RA0, DEC0, t["radius"])  # fmt: skip
    sc = cs.build_scene(RA0, DEC0, t["radius"], (spec, df))
    free = sc.free_fluxes()
    x, F, S, seen = ss._filter_table(free)
    seen[::7, ::2] = False  # holes in the coverage
    seen[3] = False  # a source no filter sees
    for k, g in enumerate(sorted(free, key=lambda g: free[g]["ln_lam"])):
        free[g]["seen"] = seen[:, k]
    prior = cs.FluxPrior(free, delta=0.07)
    n = sc.n
    idx = np.repeat(np.arange(n), 5)
    lam = np.exp(rng.uniform(math.log(0.5), math.log(6.0), idx.size))
    lam[::5] = np.exp(x[rng.integers(0, x.size, n)])  # exactly at a filter
    mean, var = prior(idx, lam, chunk=97)
    for i in range(idx.size):
        a = idx[i]
        sa = np.flatnonzero(seen[a])
        if sa.size == 0:
            assert mean[i] == 0.0 and var[i] == np.inf
            continue
        p, v = ss._interp_with_variance(
            np.log(lam[i : i + 1]), x[sa], F[a, sa], S[a, sa]
        )
        assert mean[i] == pytest.approx(p[0], rel=1e-12, abs=1e-300)
        assert var[i] == pytest.approx(v[0] + (0.07 * p[0]) ** 2, rel=1e-12, abs=1e-300)


def test_scene_with_sky_matches_and_the_position_angle_reference(tmp_path):
    pytest.importorskip("xmatcher")
    rng = np.random.default_rng(12)
    t = _make(tmp_path, rng)
    root = t["root"]
    # a CatWISE-like catalogue on the sky: W1 for the brighter half, offsets of 0.5"
    # (spurious Euclid rows are dropped; a WISE source of theirs would take a chance neighbour)
    sel = (t["sed"](3.35) > np.median(t["sed"](3.35))) & (t["spurious"] == 0)
    off = rng.normal(0, 0.5 / 3600, (sel.sum(), 2))
    w1_vega = 23.9 - 2.5 * np.log10(t["sed"](3.3526)[sel]) - 2.699
    w2_vega = 23.9 - 2.5 * np.log10(t["sed"](4.6028)[sel]) - 3.339
    cw = pl.DataFrame(
        {
            "source_id": np.arange(sel.sum()),
            "ra": t["ra"][sel] + off[:, 0] / math.cos(math.radians(DEC0)),
            "dec": t["dec"][sel] + off[:, 1],
            "w1mpro": w1_vega,
            "w1sigmpro": np.full(sel.sum(), 0.05),
            "w2mpro": w2_vega,
            "w2sigmpro": np.full(sel.sum(), 0.08),
        }
    )
    _write_hats(root / "catwise", 5, cw, "ra", "dec")
    out = tmp_path / "scene.npz"
    base = [
        "--ra", str(RA0), "--dec", str(DEC0), "--radius", str(t["radius"]),
        "--primary", f"euclid_dr1_mer={root}/euclid/dr1/deep/deep-hats",
        "--matched", f"catwise2020={root}/catwise@2.5",
        "--pa-reference", f"unions_gaap={root}/unions/gaap@0.5",
        "--out", str(out),
    ]  # fmt: skip
    assert cs.main(base) == 0
    sc = cs.Scene.load(out)
    idx = {int(o): i for i, o in enumerate(t["oid"])}
    rows = np.array([idx[int(o)] for o in sc.source_id])
    j = sc.bands.index("W1")
    seen = np.isfinite(sc.flux_ujy[:, j])
    # one to one and nearest first: at this density (a source per ~20") a 0.5" scatter rarely swaps two
    assert (seen != sel[rows]).sum() <= 2 and seen.sum() > 80
    ok = seen & sel[rows]
    good = np.isclose(sc.flux_ujy[ok, j], t["sed"](3.3526)[rows][ok], rtol=1e-6)
    assert (~good).sum() <= 2
    rec = sc.meta["matched"][0]
    assert rec["matched"] == seen.sum() and rec["median_sep_arcsec"] < 1.0
    pac = sc.meta["position_angle_check"]
    assert pac["best"] == "east_of_north" and pac["n"] > 50
    # a spec declaring the other convention fails closed
    spec = cs.PRESETS["euclid_dr1_mer"]
    wrong = cs.CatalogSpec(
        **{
            **spec.__dict__,
            "shape": cs.Shape("moments", spec.shape.cols, 0.1, "ccw_from_west"),
        }
    )
    df = cs.read_hats_disc(
        f"{root}/euclid/dr1/deep/deep-hats",
        spec.columns(),
        "ra",
        "dec",
        RA0,
        DEC0,
        0.05,
    )
    ref = cs.read_hats_disc(f"{root}/unions/gaap", cs.PRESETS["unions_gaap"].columns(), "ALPHA_J2000",
                            "DELTA_J2000", RA0, DEC0, 0.06)  # fmt: skip
    with pytest.raises(ValueError, match="position angles follow east_of_north"):
        cs.build_scene(
            RA0,
            DEC0,
            0.05,
            (wrong, df),
            pa_reference=(cs.PRESETS["unions_gaap"], ref, 0.5),
        )


def test_a_missing_column_fails_closed():
    spec = cs.PRESETS["catwise2020"]
    with pytest.raises(KeyError, match="w2sigmpro"):
        cs.require_columns(
            spec, ["ra", "dec", "source_id", "w1mpro", "w1sigmpro", "w2mpro"]
        )
