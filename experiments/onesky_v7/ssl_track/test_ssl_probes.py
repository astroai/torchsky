"""Embedding port and probes of the wide track: positions, aperture fluxes, frozen features,
redshift and leak probes, and source injection, on synthetic coadds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
for _p in (
    _HERE,
    _HERE.parent / "stage_s1_bridge",
    _HERE.parent / "protocol_v2",
    _HERE.parent / "test2_solver",
    _HERE.parent / "stage_s2_union",
    _HERE.parent / "test1_f6",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ssl_coadds import coadd_view  # noqa: E402
from ssl_embed import aperture_fluxes, aperture_weights, band_order, load_embedding  # noqa: E402
from ssl_inject import InjectedView, render_stamp  # noqa: E402
from ssl_probe import (  # noqa: E402
    crps_hist,
    fit_probe,
    hl_targets,
    median_hist,
    object_scores,
    pit_hist,
    summary,
)
from ssl_regions import radec_to_tangent, tangent_to_radec  # noqa: E402
from ssl_synth import SYNTH_COADD_BANDS, write_synthetic_coadds  # noqa: E402

RA0, DEC0 = 150.1, 2.2


def test_radec_tangent_round_trip() -> None:
    rng = np.random.default_rng(0)
    r = rng.uniform(-7200, 7200, (500, 2))
    for ra0, dec0 in ((150.1, 2.2), (359.9, -89.0), (0.05, 60.0)):
        ra, dec = tangent_to_radec(r, ra0, dec0)
        np.testing.assert_allclose(radec_to_tangent(ra, dec, ra0, dec0), r, atol=1e-7)
    # No gnomonic image 90 degrees or more from the centre.
    assert np.isnan(radec_to_tangent([RA0 + 180.0], [-DEC0], RA0, DEC0)).all()


def test_crps_of_binned_densities_is_exact() -> None:
    rng = np.random.default_rng(1)
    edges = np.linspace(0.0, 2.0, 41)
    pdf = rng.dirichlet(np.full(40, 0.5), size=4)
    y = np.array([-0.3, 0.13, 1.0, 2.4])
    got = crps_hist(pdf, edges, y)
    for i in range(4):
        k = rng.choice(40, size=300_000, p=pdf[i] / pdf[i].sum())
        x = edges[k] + rng.uniform(size=k.size) * (edges[1] - edges[0])
        mc = np.mean(np.abs(x - y[i])) - 0.5 * np.mean(np.abs(x - rng.permutation(x)))
        assert got[i] == pytest.approx(mc, abs=3e-3)
    # A narrow Gaussian: CRPS at its centre is sigma (sqrt 2 - 1) / sqrt pi, median and
    # PIT at the centre.
    g = hl_targets(np.array([0.5]), np.linspace(0, 1.2, 241), 0.05)
    e = np.linspace(0, 1.2, 241)
    assert crps_hist(g, e, np.array([0.5]))[0] == pytest.approx(
        0.05 * (math.sqrt(2) - 1) / math.sqrt(math.pi), rel=0.01
    )
    assert median_hist(g, e)[0] == pytest.approx(0.5, abs=1e-6)
    assert pit_hist(g, e, np.array([0.5]))[0] == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("kind", ["hist", "knn"])
def test_probes_are_calibrated_on_a_known_relation(kind: str) -> None:
    rng = np.random.default_rng(2)
    n, sig = 1200, 0.05
    X = rng.normal(size=(n, 3))
    y = 0.5 + 0.1 * X[:, 0] - 0.05 * X[:, 1] + rng.normal(0, sig, n)
    cell = rng.integers(0, 40, n)
    edges = np.linspace(0.0, 1.2, 61)
    tr, te = cell < 30, cell >= 30
    probe, info = fit_probe(kind, X[tr], y[tr], cell[tr], edges, n_folds=3)
    s = summary(object_scores(probe.predict(X[te]), edges, y[te]))
    # A calibrated Gaussian forecast of width sigma has mean CRPS sigma / sqrt(pi).
    assert s["crps"] < 1.35 * sig / math.sqrt(math.pi)
    assert s["pit_ks"] < 0.12 and 0.58 < s["cover68"] < 0.8
    assert info["n_folds"] == 3 and len(info["cv_crps"]) == len(info["cv_grid"])


@pytest.fixture(scope="module")
def dense(tmp_path_factory):
    """Coadds with 300 sources, calibrated, and a catalogue with a redshift that follows
    the SED slope (one off-footprint row)."""
    from run_ssl_wide import cmd_calibrate, write_region

    d = tmp_path_factory.mktemp("dense")
    recs = write_synthetic_coadds(
        str(d / "coadds"), seed=5, n_src=300, ra0=RA0, dec0=DEC0
    )
    region = {"name": "synthetic", "ra0_deg": RA0, "dec0_deg": DEC0}
    write_region(d / "region_raw.json", region, recs)
    cmd_calibrate(
        argparse.Namespace(
            manifest=str(d / "region_raw.json"),
            out=str(d / "region.json"),
            workers=0,
            max_failed_frac=0.0,
            max_grid_offset=0.05,
        )
    )
    rows = list(csv.DictReader(open(d / "coadds" / "sources.csv")))
    g = np.random.default_rng(8)
    for i, r in enumerate(rows):
        z = max(0.05, 1.2 + 0.8 * float(r["beta"]))
        r["z"] = str(z)
        # A published photo-z of each object (a few missing) and its 68 % interval.
        zp = max(0.0, z + g.normal(0.0, 0.03 * (1 + z))) if i % 9 else float("nan")
        r["pz_cat"] = str(zp)
        r["pz_cat_lo"] = str(zp - 0.03 * (1 + z))
        r["pz_cat_hi"] = str(zp + 0.03 * (1 + z))
    rows.append({**rows[0], "id": "999", "ra": str(RA0 + 1.0), "z": "1.0"})
    with open(d / "cat.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return d, recs


def test_aperture_fluxes_of_isolated_sources(tmp_path: Path) -> None:
    recs = write_synthetic_coadds(str(tmp_path), seed=3, n_src=25, ra0=RA0, dec0=DEC0)
    views = [coadd_view(r, ra0_deg=RA0, dec0_deg=DEC0) for r in recs]
    src = np.genfromtxt(tmp_path / "sources.csv", delimiter=",", names=True)
    r = radec_to_tangent(src["ra"], src["dec"], RA0, DEC0)
    sep = np.hypot(*(r[:, None, :] - r[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(sep, np.inf)
    iso = sep.min(1) > 6.0
    assert iso.sum() >= 5
    R = 2.5
    ap = aperture_fluxes(views, r[iso], [R])
    assert (
        list(ap["bands"])
        == band_order(views)
        == [f"{b.survey}_{b.band}" for b in SYNTH_COADD_BANDS]
    )
    zs = []
    for k, b in enumerate(SYNTH_COADD_BANDS):
        s2 = src["rad"][iso] ** 2 + b.psf_sigma_arcsec**2
        expect = src[f"flux_{b.band}"][iso] * (1 - np.exp(-0.5 * R**2 / s2))
        full = ap["ap_frac"][:, k, 0] == 1.0
        zs.append(((ap["ap_flux"][:, k, 0] - expect) / ap["ap_err"][:, k, 0])[full])
    z = np.concatenate(zs)
    assert len(z) >= 8 and abs(z.mean()) < 1.0 and 0.4 < z.std() < 1.8
    # The weights cover the circle's area; a position on the NO_DATA columns of the HSC
    # coadds has part of its aperture invalid.
    v = views[1]
    J = v.jacobian_at(np.zeros(2))
    W = aperture_weights(np.array([50.0, 50.0]), np.linalg.inv(J), 1.0, 30, 30, 40, 40)
    assert W.sum() * abs(np.linalg.det(np.linalg.inv(J))) == pytest.approx(
        math.pi, rel=0.01
    )
    edge = v.pix_to_sky(np.array([150.0]), np.array([3.0]))
    fr = aperture_fluxes([v], edge, [1.0])["ap_frac"][0, 0, 0]
    assert 0.1 < fr < 0.9


def test_render_stamp_and_injected_view(dense) -> None:
    _, recs = dense
    v = coadd_view(recs[1], ra0_deg=RA0, dec0_deg=DEC0)
    assert v.meta.band == "g"
    r = v.pix_to_sky(np.array([200.0]), np.array([180.0]))[0]
    y0, x0, st = render_stamp(v, r, 1000.0, 0.4)
    assert st.sum() == pytest.approx(1000.0, rel=1e-3)
    iv = InjectedView(v, [(y0, x0, st)])
    a, ok, var = v.read_box(150, 260, 120, 240)
    b, ok2, var2 = iv.read_box(150, 260, 120, 240)
    np.testing.assert_array_equal(ok, ok2)
    np.testing.assert_array_equal(var, var2)
    assert (b - a).sum() == pytest.approx(1000.0, rel=1e-3)
    assert iv.name == v.name and iv.H == v.H
    # Where the plane holds source Poisson variance, the injection adds slope * flux.
    iv2 = InjectedView(v, [(y0, x0, st)], var_per_flux=0.01)
    c, _, var3 = iv2.read_box(150, 260, 120, 240)
    np.testing.assert_allclose(var3 - var, 0.01 * (c - a), rtol=1e-6, atol=1e-9)


@pytest.fixture(scope="module")
def wide_run(tmp_path_factory):
    from run_ssl_wide import main

    out = tmp_path_factory.mktemp("wide_probe")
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
    return out


def test_embed_probes_and_injection_end_to_end(wide_run, dense) -> None:
    from run_ssl_wide import main

    d, _ = dense
    ck = str(wide_run / "model" / "model.pt")
    man = str(d / "region.json")
    common = ["--ckpt", ck, "--manifest", man, "--positions", str(d / "cat.csv")]
    common += ["--id-col", "id", "--keep-cols", "z,beta,pz_*"]
    # Every row, the sealed cells included (the off-footprint row lands in one).
    main(["embed", *common, "--where", "z>=0.5", "--out", str(d / "e_sel.npz")])
    common += ["--splits", "train,stop,tune,untouched", "--allow-untouched"]
    for tag, extra in (
        ("ssl", ["--batch-size", "7"]),
        ("ssl_w", ["--batch-size", "7", "--workers", "2", "--chunk", "9"]),
        ("ssl1", ["--batch-size", "1", "--limit", "40"]),
        ("rand", ["--random-init"]),
        ("drop", ["--drop-bands", "Ks", "--limit", "40"]),
        ("ext", ["--external", "stub", "--limit", "40"]),
    ):
        main(["embed", *common, *extra, "--out", str(d / f"e_{tag}.npz")])
    e = load_embedding(d / "e_ssl.npz")
    one = load_embedding(d / "e_ssl1.npz")
    # By default the untouched cells are not read; --where keeps rows by their columns.
    sel = load_embedding(d / "e_sel.npz")
    names = sel["split_names"]
    want = (e["split"] != names.index("untouched")) & (e["col_z"] >= 0.5)
    assert 0 < len(sel["ids"]) == want.sum() < len(e["ids"])
    np.testing.assert_array_equal(sel["ids"], e["ids"][want])
    with pytest.raises(SystemExit, match="sealed"):
        main(["embed", *common[:-1], "--out", str(d / "e_no.npz")])
    # Windows and apertures built by forked workers give the same embedding.
    w = load_embedding(d / "e_ssl_w.npz")
    for k in ("valid", "n_frames", "ap_flux", "ap_err", "ap_frac", "bands"):
        np.testing.assert_array_equal(w[k], e[k])
    np.testing.assert_allclose(
        w["feat_centre"][e["valid"]], e["feat_centre"][e["valid"]], rtol=1e-4, atol=1e-5
    )
    assert w["provenance"]["embedding"]["workers"] == 2
    # Features do not depend on what else is in the batch (padding is masked).
    for p in ("centre", "mean", "tokens"):
        m = one["valid"]
        np.testing.assert_allclose(
            e[f"feat_{p}"][:40][m], one[f"feat_{p}"][m], rtol=1e-4, atol=1e-5
        )
    # The off-footprint row is invalid, NaN and has no aperture.
    assert not e["valid"][-1] and np.isnan(e["feat_centre"][-1]).all()
    assert (e["ap_frac"][-1] == 0).all() and e["cell"][-1] >= 0
    assert e["valid"][:-1].mean() > 0.95 and e["n_frames"][:-1].max() == 4
    dr = load_embedding(d / "e_drop.npz")
    assert dr["n_frames"][dr["valid"]].max() == 3
    r = load_embedding(d / "e_rand.npz")
    assert not np.allclose(r["feat_centre"][:10], e["feat_centre"][:10])
    x = load_embedding(d / "e_ext.npz")
    assert x["feat_ext"].shape[1] % 4 == 0 and x["ext_cover"][x["valid"]].any()
    assert (
        e["provenance"]["method"] == "ssl"
        and r["provenance"]["method"] == "random_init"
    )

    rep = main(
        [
            "probe-z",
            "--embed",
            f"ssl={d / 'e_ssl.npz'}",
            "--embed",
            f"rand={d / 'e_rand.npz'}",
            "--features",
            "ssl:centre,rand:centre,ap,ssl:centre+ap",
            "--n-labels",
            "15",
            "--n-repeats",
            "1",
            "--n-bins",
            "30",
            "--n-folds",
            "3",
            "--n-boot",
            "50",
            "--ap-min-frac",
            "0.9",
            "--device",
            "cpu",
            "--points",
            "cat",
            "--out",
            str(d / "probe_z.json"),
        ]
    )
    rep = json.loads((d / "probe_z.json").read_text())
    # The published photo-z, scored on the objects that have it, beside the probes.
    pt = rep["points"]
    assert 0 < pt["n_with_all_points"] < pt["n_score"]
    cat = pt["summary"]["cat:cat"]
    assert cat["nmad"] < 0.06 and 0.5 < cat["cover68"] < 0.85
    assert not math.isfinite(cat["pit_ks"])
    hb = pt["bootstrap_hist"]["methods"]
    assert "minus_cat:cat" in hb["hist:ap"] and "minus_cat:cat" not in hb["cat:cat"]
    assert (
        hb["hist:ap"]["minus_cat:cat"]["nmad"]["50"] > 0
    )  # the catalogue is better here
    assert rep["n_fit"] >= 30 and rep["n_score"] >= 10
    ok = [c for c in rep["curves"] if "error" not in c]
    assert {c["method"] for c in ok} >= {"hist:ap", "knn:ap", "hist:ssl:centre"}
    assert all(math.isfinite(c["crps"]) for c in ok)
    diff = rep["bootstrap_hist"]["methods"]["hist:ssl:centre"]["minus_hist:ap"]
    assert set(diff["crps"]) >= {"16", "50", "84", "p_below_zero"}
    # Aperture colours carry the SED slope, hence the synthetic redshift: they beat the
    # label prior.
    boot = rep["bootstrap_hist"]["methods"]
    assert boot["hist:ap"]["crps"]["50"] < boot["prior"]["crps"]["50"]
    assert rep["aperture_bands"] == ["CLAUDS_u", "HSC_g", "HSC_i", "UltraVISTA_Ks"]
    # A test sample measured in fewer bands: apertures of HSC only (a survey's bands), and
    # an underpowered sample reported as such instead of failing the job.
    zq = ["probe-z", "--embed", f"ssl={d / 'e_ssl.npz'}", "--embed"]
    zq += [f"rand={d / 'e_rand.npz'}", "--features", "ap,rand:centre+ap"]
    zq += ["--n-bins", "30", "--n-folds", "3", "--n-boot", "50", "--device", "cpu"]
    main([*zq, "--ap-bands", "HSC", "--out", str(d / "pz_hsc.json")])
    rep = json.loads((d / "pz_hsc.json").read_text())
    assert rep["aperture_bands"] == ["HSC_g", "HSC_i"] and rep["n_score"] >= 10
    assert "hist:rand:centre+ap" in rep["bootstrap_hist"]["methods"]
    few = [*zq, "--score-where", "z>=99", "--out", str(d / "pz_few.json")]
    with pytest.raises(ValueError, match="too few objects"):
        main(few)
    main([*few, "--allow-underpowered"])
    rep = json.loads((d / "pz_few.json").read_text())
    assert rep["status"] == "underpowered" and rep["n_score"] == 0
    assert rep["selection"]["score_rows"] == 0
    with pytest.raises(ValueError, match="'Y' is not among"):
        main([*zq, "--ap-bands", "Y", "--out", str(d / "pz_y.json")])
    with pytest.raises(SystemExit):
        main(
            [
                "probe-z",
                "--embed",
                f"ssl={d / 'e_ssl.npz'}",
                "--features",
                "ap",
                "--score-split",
                "untouched",
                "--out",
                str(d / "x.json"),
            ]
        )

    main(
        [
            "embed",
            "--ckpt",
            ck,
            "--manifest",
            man,
            "--grid-split",
            "train,tune",
            "--grid-step",
            "3",
            "--out",
            str(d / "g.npz"),
        ]
    )
    g = load_embedding(d / "g.npz")
    names = g["split_names"]
    assert set(g["split"].tolist()) <= {names.index("train"), names.index("tune")}
    main(
        [
            "probe-leak",
            "--embed",
            f"ssl={d / 'g.npz'}",
            "--features",
            "ssl:centre,ap",
            "--ap-min-frac",
            "0.9",
            "--n-folds",
            "3",
            "--out",
            str(d / "leak.json"),
        ]
    )
    lk = json.loads((d / "leak.json").read_text())
    for v in lk["r2"].values():
        assert v["r2_shuffled"] < 0.1
    # The report says how many rows each feature set kept and why.
    sel = lk["selection"]
    assert sel["kept"]["ssl:centre"] >= sel["kept"]["ap"] == lk["n_fit"] + lk["n_score"]
    assert 0 < sel["aperture_good_share"]["all"] <= sel["aperture_good_share"]["HSC_i"]
    from ssl_probe import run_leak

    with pytest.raises(
        ValueError, match=r"kept by ssl:centre \d+, ap 0; .*HSC_i 0\.000"
    ):
        run_leak({"ssl": g}, ("ssl:centre", "ap"), ap_min_frac=1.5)

    main(
        [
            "inject",
            "--ckpt",
            ck,
            "--manifest",
            man,
            "--target-bands",
            "i",
            "--n-boot",
            "50",
            "--out",
            str(d / "inj"),
            "--device",
            "cpu",
        ]
    )
    inj = np.load(d / "inj" / "inject_i.npz")
    m = np.isfinite(inj["injected"])
    assert m.sum() >= 3
    # Injection adds exactly the rendered source to the data.
    np.testing.assert_allclose(inj["data_diff"][m], inj["injected"][m], rtol=1e-9)
    ratio = inj["rec_crossband_ols"][m] / inj["injected"][m]
    assert np.all(np.isfinite(ratio)) and np.median(ratio) > 0.1
    rep = json.loads((d / "inj" / "inject_report.json").read_text())
    assert rep["bands"]["i"]["methods"] == ["ssl", "crossband_ols"]
    tails = rep["bands"]["i"]["residual_tails"]
    assert tails["class_by"] == "crossband_ols"
    assert tails["methods"]["crossband_ols"]["all"]["n"] == int(m.sum())
    assert len(tails["methods"]["ssl"]["by_class"]) == 4


def test_auc_one_vs_rest() -> None:
    from ssl_probe import auc_ovr

    lab = np.array([0, 0, 1, 1, 2, 2])
    P = np.eye(3)[lab] * 0.9 + 0.05
    assert auc_ovr(P, lab) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    lab = rng.integers(0, 3, 3000)
    assert auc_ovr(rng.dirichlet(np.ones(3), 3000), lab) == pytest.approx(0.5, abs=0.03)


def test_gaussian_crps_closed_form_and_classes() -> None:
    """The closed form matches E|X - y| - E|X - X'| / 2 by sampling; a sharper correct
    prediction scores lower, and the class tables pair methods over units."""
    from score_v2 import ExposureDatum, MethodPrediction
    from ssl_crps import crps_by_class, crps_gaussian

    rng = np.random.default_rng(0)
    mu, s, y = 1.0, 2.0, 2.5
    x, x2 = rng.normal(mu, s, 400_000), rng.normal(mu, s, 400_000)
    mc = np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x - x2))
    assert abs(float(crps_gaussian(y, mu, s * s)) - mc) < 0.01
    assert float(crps_gaussian(0.0, 0.0, 1.0)) == pytest.approx(
        (2.0 / math.sqrt(2.0 * math.pi)) - 1.0 / math.sqrt(math.pi)
    )
    data, good, wide = [], {}, {}
    for u in range(8):
        truth = rng.normal(0.0, 30.0, 200)
        y = truth + rng.normal(0.0, 1.0, 200)
        name = f"d{u}"
        data.append(
            ExposureDatum(
                name=name,
                unit_id=f"cell{u}",
                unit_kind="sky_cell",
                instrument="HSC",
                band="i",
                data_kind="gaussian_image",
                data=y,
                valid=np.ones(200, bool),
                ref_model=truth,
                ref_sigma=np.ones(200),
            )
        )
        good[name] = MethodPrediction(mean=truth, var=np.ones(200))
        wide[name] = MethodPrediction(mean=truth, var=np.full(200, 16.0))
    rep = crps_by_class(data, {"good": good, "wide": wide}, reference_method="good")
    h = rep["classes_rare_quarantined"]["headline >=5"]
    w = h["methods"]["wide"]
    assert h["n_data"] > 0 and w["delta_crps_minus_ref"]["value"] > 0
    assert w["crps_ratio_to_ref"]["lo"] > 1.0


def test_point_estimate_scores() -> None:
    """A published point estimate: exact point-mass CRPS, no PIT, coverage from its own
    interval, and NaN-safe paired differences."""
    from ssl_probe import bootstrap, point_scores

    zs = np.array([0.5, 1.0, 2.0, 0.3])
    zp = np.array([0.6, 1.0, 1.5, 0.3])
    y = np.log1p(zs)
    s = point_scores(zp, y, zp - 0.05, zp + 0.05)
    np.testing.assert_allclose(s["crps"], np.abs(np.log1p(zs) - np.log1p(zp)))
    np.testing.assert_allclose(s["cover"], [0, 1, 0, 1])
    m = summary(s)
    assert m["cover68"] == 0.5 and not math.isfinite(m["pit_ks"])
    assert math.isnan(summary(point_scores(zp, y))["cover68"])
    b = bootstrap(
        {"a": s, "b": point_scores(zp + 0.01, y)}, np.arange(4), reference="a"
    )
    d = b["methods"]["b"]["minus_a"]
    assert math.isnan(d["cover68"]["p_below_zero"]) and d["crps"]["p_below_zero"] >= 0


def test_aperture_columns_follow_the_bands_the_features_saw() -> None:
    """Fields whose regions list more bands (UltraVISTA in COSMOS only), or list them in
    another order, give aligned aperture magnitudes once the extra bands are dropped."""
    from ssl_probe import aperture_features

    rng = np.random.default_rng(0)
    n = 50
    flux = {
        k: rng.normal(100, 10, n) for k in ("HSC_g", "HSC_i", "CLAUDS_u", "UVISTA_Ks")
    }

    def emb(keys, drop):
        f = np.stack([flux[k] for k in keys], 1)[:, :, None]
        return {
            "bands": np.asarray(keys),
            "ap_flux": f,
            "ap_err": np.ones_like(f),
            "ap_frac": np.ones_like(f),
            "provenance": {"drop_bands": drop},
        }

    a = emb(["HSC_g", "HSC_i", "CLAUDS_u", "UVISTA_Ks"], "Ks")
    b = emb(["HSC_i", "CLAUDS_u", "HSC_g"], "")
    fit = np.ones(n, bool)
    soft = np.ones(3)
    Xa, oka = aperture_features(a, fit, softening=soft)
    Xb, okb = aperture_features(b, fit, softening=soft)
    assert Xa.shape == (n, 3) and oka.all() and okb.all()
    np.testing.assert_array_equal(Xa, Xb)


def test_field_identity_probe(wide_run, dense, tmp_path: Path) -> None:
    """Two fields alike but for source brightness: aperture magnitudes tell them apart,
    shuffled labels do not, and fields embedded with different bands are refused."""
    from run_ssl_wide import cmd_calibrate, main, write_region

    d, _ = dense
    recs = write_synthetic_coadds(
        str(tmp_path / "coadds"), seed=7, n_src=300, ra0=RA0, dec0=DEC0, flux_scale=0.05
    )
    region = {"name": "faint", "ra0_deg": RA0, "dec0_deg": DEC0}
    write_region(tmp_path / "raw.json", region, recs)
    cmd_calibrate(
        argparse.Namespace(
            manifest=str(tmp_path / "raw.json"),
            out=str(tmp_path / "region.json"),
            workers=0,
            max_failed_frac=0.0,
            max_grid_offset=0.05,
        )
    )
    ck = str(wide_run / "model" / "model.pt")
    for tag, man, extra in (
        ("a", d / "region.json", []),
        ("b", tmp_path / "region.json", []),
        ("b_drop", tmp_path / "region.json", ["--drop-bands", "Ks"]),
    ):
        main(
            [
                "embed",
                "--ckpt",
                ck,
                "--manifest",
                str(man),
                "--grid-split",
                "train,tune",
                "--grid-step",
                "2.5",
                *extra,
                "--out",
                str(tmp_path / f"g_{tag}.npz"),
            ]
        )
    args = ["--features", "ssl:centre,ap", "--ap-min-frac", "0.9", "--n-folds", "3"]
    args += ["--device", "cpu", "--out", str(tmp_path / "field.json")]
    main(
        [
            "probe-field",
            "--field",
            f"A:ssl={tmp_path / 'g_a.npz'}",
            "--field",
            f"B:ssl={tmp_path / 'g_b.npz'}",
            *args,
        ]
    )
    rep = json.loads((tmp_path / "field.json").read_text())
    assert rep["fields"] == ["A", "B"] and min(rep["n_score"].values()) >= 10
    assert rep["auc"]["ap"]["auc"] > 0.62
    for v in rep["auc"].values():
        assert 0.4 < v["auc_null_mean"] < 0.6 and v["auc_null_q95"] < 0.7
    assert rep["auc"]["ap"]["p_value"] < 0.1
    with pytest.raises(ValueError, match="bands"):
        main(
            [
                "probe-field",
                "--field",
                f"A:ssl={tmp_path / 'g_a.npz'}",
                "--field",
                f"B:ssl={tmp_path / 'g_b_drop.npz'}",
                *args,
            ]
        )


def test_ring_power_of_white_noise_and_a_smooth_field() -> None:
    from ssl_spectra import SpectrumAccumulator, ring_edges, ring_power

    rng = np.random.default_rng(0)
    n = 128
    e = ring_edges(n)
    # White noise of unit variance: mean ring power per mode is the number of pixels.
    P = ring_power(rng.normal(size=(n, n)), e)
    fy = np.fft.fftfreq(n)[:, None]
    k = np.hypot(fy, np.fft.fftfreq(n)[None, :]).ravel()
    modes = np.histogram(k, bins=e)[0]
    ok = modes > 50
    np.testing.assert_allclose(P[ok] / modes[ok] / n**2, 1.0, rtol=0.25)
    # A method that misses the small scales has excess power there, relative to one that
    # gets them.
    yy, xx = np.mgrid[0:n, 0:n]
    truth = np.sin(2 * np.pi * xx / 4.0) + np.sin(2 * np.pi * yy / 64.0)
    noise = 0.1 * rng.normal(size=(n, n))
    acc = SpectrumAccumulator(["good", "smooth"], n_min=n)
    acc.add(
        truth + noise,
        np.full((n, n), 0.01),
        np.ones((n, n), bool),
        {"good": truth, "smooth": np.sin(2 * np.pi * yy / 64.0)},
        0.168,
    )
    acc.add(
        truth + noise,
        np.full((n, n), 0.01),
        np.ones((n, n), bool),
        {"good": truth, "smooth": np.sin(2 * np.pi * yy / 64.0)},
        0.168,
    )
    rep = acc.report("good", n_boot=20)
    r = np.asarray(rep["methods"]["smooth"]["ratio_to_reference"])
    kk = np.asarray(rep["k_cycles_per_arcsec"]) * 0.168  # cycles per pixel
    hi = np.argmin(np.abs(kk - 0.25))
    assert r[hi] > 100 and np.nanmin(r) < 2.0


def test_block_scaling_weighs_joined_feature_sets_alike() -> None:
    from ssl_probe import Standardize, ridge_cv, ridge_predict, skill

    rng = np.random.default_rng(3)
    n, d_sig, d_noise = 400, 3, 300
    S = rng.normal(size=(n, d_sig))
    N = rng.normal(size=(n, d_noise)) * rng.uniform(0.1, 10.0, d_noise)
    Y = (S @ np.array([1.0, -0.5, 0.25]))[:, None] + 0.3 * rng.normal(size=(n, 1))
    X = np.concatenate([S, N], axis=1)
    st = Standardize(X, (d_sig, d_noise))
    Z = st(X)
    # Equal total variance per block, total variance unchanged.
    v = Z.var(axis=0)
    np.testing.assert_allclose(v[:d_sig].sum(), v[d_sig:].sum(), rtol=1e-9)
    np.testing.assert_allclose(v.sum(), d_sig + d_noise, rtol=1e-9)
    np.testing.assert_allclose(Standardize(X, (d_sig + d_noise,))(X), Standardize(X)(X))
    # A 3-column signal block joined to 300 noise columns: one shared penalty keeps the
    # signal only when the blocks are scaled alike.
    fit, te = np.arange(250), np.arange(250, n)
    groups = np.arange(250) // 5
    m0 = Y[fit].mean(0)
    plain, _ = ridge_cv(X[fit], Y[fit], groups)
    blocked, _ = ridge_cv(X[fit], Y[fit], groups, blocks=(d_sig, d_noise))
    r_plain = skill(Y[te], ridge_predict(plain, X[te]), m0)
    r_block = skill(Y[te], ridge_predict(blocked, X[te]), m0)
    assert r_block > 0.8 and r_block > r_plain + 0.05


def test_residual_tails_flag_invented_and_missed_light() -> None:
    from ssl_inject import residual_tails

    rng = np.random.default_rng(5)
    n = 4000
    truth = rng.exponential(20.0, n)
    noise = np.ones(n)
    data = truth + rng.normal(size=n)
    inventor = truth.copy()
    inventor[: n // 10] += 8.0  # invents 8-sigma light at a tenth of the positions
    rows = {
        "noise": noise,
        "data_base": data,
        "base_exact": truth,
        "base_inventor": inventor,
        "base_blind": np.zeros(n),  # misses every source
    }
    r = residual_tails(
        rows, ["exact", "inventor", "blind"], class_by="exact", n_boot=50
    )
    ex, inv, bl = (r["methods"][k]["all"] for k in ("exact", "inventor", "blind"))
    assert ex["invented_5sigma"] == 0.0 and ex["missed_5sigma"] == 0.0
    assert abs(ex["invented_3sigma"] - 1.35e-3) < 2e-3
    assert abs(inv["invented_5sigma"] - 0.1) < 0.02 and inv["missed_5sigma"] == 0.0
    assert bl["missed_5sigma"] > 0.5 and bl["invented_5sigma"] == 0.0
    # Classes on the exact prediction's S/N: the blind method misses only bright light.
    cl = r["methods"]["blind"]["by_class"]
    assert cl[0]["missed_5sigma"] == 0.0 and cl[-1]["missed_5sigma"] == 1.0
