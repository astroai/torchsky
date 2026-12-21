"""Tests of the pixel value transforms (`ssl_values`) and their use in the track (CPU, bounded)."""

from __future__ import annotations

import json
import math
import sys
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
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ssl_contracts import Task  # noqa: E402
from ssl_geometry import asinh_value, dataset_value_scale  # noqa: E402
from ssl_models import CompletionModel, PixelDecoder, build_encoder  # noqa: E402
from ssl_sampler import WindowBuilder, WindowSampler, epoch_reference  # noqa: E402
from ssl_synth import make_field_views  # noqa: E402
from ssl_train import (  # noqa: E402
    TrainConfig,
    evaluate_completion,
    make_tune_batches,
    train_completion,
)
from ssl_values import (  # noqa: E402
    ValueSpec,
    ValueTransform,
    band_key,
    transform_from_ckpt,
    vst_forward,
    vst_inverse,
    vst_inverse_np,
    vst_slope,
)

WINDOW = 1.0
TOKEN = 0.13
MARGIN = 0.2

CASES = [(3.0, 0.0, 1.0), (3.0, 0.0, 16.0), (3.0, 0.7, 4.0), (0.5, 2.0, 64.0)]


@pytest.mark.parametrize("s0,b,k", CASES)
def test_vst_is_exactly_invertible_and_matches_its_noise_law(s0, b, k) -> None:
    y = np.sort(
        np.concatenate([-np.logspace(-6, 7, 300), [0.0], np.logspace(-6, 7, 300)])
    )
    u = vst_forward(y, s0, b, k)
    assert np.all(np.diff(u) > 0)  # strictly monotone, so invertible
    assert np.all(np.sign(u) == np.sign(y))  # odd: zero flux stays zero
    np.testing.assert_allclose(vst_inverse_np(u, s0, b, k), y, rtol=1e-12, atol=1e-12)
    yt = vst_inverse(
        torch.tensor(u, dtype=torch.float32),
        torch.tensor(s0),
        torch.tensor(b),
        torch.tensor(k),
    )
    np.testing.assert_allclose(yt.double().numpy(), y, rtol=2e-5, atol=1e-4 * s0)
    # du/dy = 1 / slope = (1/k) / sqrt(V(y)): about unit noise per 1/k in u.
    yy = np.array([0.3 * s0, 5.0 * s0, 300.0 * s0, 3e4 * s0])
    h = 1e-6 * np.maximum(np.abs(yy), 1.0)
    du = (vst_forward(yy + h, s0, b, k) - vst_forward(yy - h, s0, b, k)) / (2 * h)
    f64 = dict(dtype=torch.float64)
    sl = vst_slope(
        torch.tensor(yy),
        torch.tensor(s0, **f64),
        torch.tensor(b, **f64),
        torch.tensor(k, **f64),
    )
    np.testing.assert_allclose(sl.numpy() * du, 1.0, rtol=1e-6)
    np.testing.assert_allclose(
        sl.numpy(), k * np.sqrt(s0 * s0 + b * yy + (yy / k) ** 2), rtol=1e-12
    )
    if b == 0.0:
        np.testing.assert_allclose(u, np.arcsinh(y / (k * s0)), rtol=1e-12, atol=1e-15)
    # Linear in noise units of k s0 near zero.
    assert vst_forward(np.array([1e-3 * s0]), s0, b, k)[0] == pytest.approx(
        1e-3 / k, rel=1e-3
    )


def _setup(spec: ValueSpec | None = None, band_b: dict | None = None):
    _, views = make_field_views(seed=0)
    train = [v for v in views if v.meta.split == "train"]
    tune = [v for v in views if v.meta.split == "tune"]
    s = dataset_value_scale(train)
    vt = ValueTransform.fit(spec, train, band_b) if spec is not None else None
    builder = WindowBuilder(
        train,
        window_arcsec=WINDOW,
        token_arcsec=TOKEN,
        value_scale=s,
        epoch0=epoch_reference(train),
        values=None if vt is None or vt.spec.is_default else vt,
    )
    return train, tune, builder, vt, Task(ladder="T1", loss_margin_arcsec=MARGIN)


def test_value_transform_constants_come_from_the_views_noise() -> None:
    train, _, _, vt, _ = _setup(ValueSpec(anchor="band", k=4.0))
    assert vt.s_ref == dataset_value_scale(train)
    for key, s0 in vt.band_s0.items():
        ns = [v.noise_scale for v in train if band_key(v) == key]
        assert s0 == pytest.approx(float(np.median(ns)))
    v = train[0]
    assert vt.params(v) == (vt.band_s0[band_key(v)], 0.0, 4.0)
    # The pixel anchor encodes inputs on each pixel's own noise, the decoder on the band's.
    _, _, _, vp, _ = _setup(ValueSpec(anchor="pixel", k=2.0))
    assert vp.params(v) == (vp.band_s0[band_key(v)], 0.0, 2.0)
    y, var = np.array([0.0, 1.0, -50.0]), np.array([4.0, 9.0, 16.0])
    np.testing.assert_allclose(
        vp.encode(v, y, var), np.arcsinh(y / (2.0 * np.sqrt(var)))
    )
    # Surface brightness: the global anchor scales with each view's pixel area.
    _, _, _, vs, _ = _setup(ValueSpec(units="arcsec2"))
    assert vs.params(v)[0] == pytest.approx(vs.s_sb * v.pix_scale_arcsec**2)
    # Poisson slopes are required per band and kept.
    with pytest.raises(ValueError, match="no slope"):
        ValueTransform.fit(ValueSpec(anchor="band", poisson=True), train, {})
    bb = {k: 0.1 for k in vt.band_s0}
    vb = ValueTransform.fit(ValueSpec(anchor="band", poisson=True), train, bb)
    assert vb.params(v)[1] == 0.1
    # Fail closed on bad specs and unknown bands.
    with pytest.raises(ValueError):
        ValueSpec(k=0.0)
    with pytest.raises(ValueError):
        ValueSpec(anchor="band", units="arcsec2")
    with pytest.raises(ValueError):
        ValueSpec(anchor="median")
    with pytest.raises(KeyError, match="no noise scale"):
        ValueTransform(vt.spec, vt.s_ref, vt.s_sb, {}, {}).params(v)


def test_checkpoint_round_trip_keeps_the_original_path_for_the_default() -> None:
    _, _, _, vt, _ = _setup(ValueSpec(anchor="band", k=4.0))
    ck = {"value_scale": vt.s_ref, "values": vt.as_dict()}
    back = transform_from_ckpt(ck)
    assert back is not None and back.as_dict() == vt.as_dict()
    assert transform_from_ckpt({"value_scale": vt.s_ref}) is None  # older checkpoints
    _, _, _, vd, _ = _setup(ValueSpec())
    assert (
        transform_from_ckpt({"value_scale": vd.s_ref, "values": vd.as_dict()}) is None
    )
    with pytest.raises(ValueError, match="disagree"):
        transform_from_ckpt({"value_scale": 2.0 * vt.s_ref, "values": vt.as_dict()})


def test_default_parameters_reproduce_the_original_features_and_decoder() -> None:
    train, _, b0, _, task = _setup()
    vt = ValueTransform.fit(ValueSpec(), train)
    # Forced through the transform path (not the default shortcut): same features.
    b1 = WindowBuilder(
        train,
        window_arcsec=WINDOW,
        token_arcsec=TOKEN,
        value_scale=b0.value_scale,
        epoch0=b0.epoch0,
        values=vt,
    )
    s0 = WindowSampler(train, b0, task, seed=3).sample_batch(2)
    s1 = WindowSampler(train, b1, task, seed=3).sample_batch(2)
    np.testing.assert_allclose(
        s1.context.pix.numpy(), s0.context.pix.numpy(), atol=1e-6
    )
    assert s0.queries.vparam is None
    np.testing.assert_allclose(
        s1.queries.vparam.numpy(), [[b0.value_scale, 0.0, 1.0]] * 2, rtol=1e-6
    )
    u = np.linspace(-3, 3, 7)
    np.testing.assert_allclose(
        asinh_value(vst_inverse_np(u, b0.value_scale, 0.0, 1.0), b0.value_scale), u
    )
    torch.manual_seed(0)
    model = _small_model()
    with torch.no_grad():
        p0, _ = model(s0.context, s0.queries, s0.value_scale)
        p1, _ = model(s1.context, s1.queries, s1.value_scale)
    m = s0.queries.pix_mask
    np.testing.assert_allclose(
        p1.mean[m].numpy(), p0.mean[m].numpy(), rtol=1e-4, atol=1e-6
    )
    np.testing.assert_allclose(
        p1.var_model[m].numpy(), p0.var_model[m].numpy(), rtol=1e-4, atol=1e-9
    )


def _small_model() -> CompletionModel:
    enc = build_encoder(
        "plain",
        dim=32,
        depth=2,
        heads=4,
        latent_side=4,
        window_arcsec=WINDOW,
        token_arcsec=TOKEN,
    )
    dec = PixelDecoder(32, depth=1, heads=4, window_arcsec=WINDOW, d_hidden=32)
    return CompletionModel(enc, dec)


def test_band_anchored_training_learns_and_reports_snr_bins() -> None:
    train, tune, builder, vt, task = _setup(ValueSpec(anchor="band", k=4.0))
    trs = WindowSampler(train, builder, task, seed=10)
    tus = WindowSampler(tune, builder, task, seed=11)
    tune_b = make_tune_batches(tus.sample_batch, 3, 4)
    for b in tune_b:
        assert b.queries.vparam is not None
        assert torch.all(b.queries.vparam[:, 2] == 4.0)
        anchors = np.array(sorted(vt.band_s0.values()))
        for s0 in b.queries.vparam[:, 0].tolist():
            assert np.min(np.abs(anchors - s0) / anchors) < 1e-6
    torch.manual_seed(0)
    model = _small_model()
    cfg = TrainConfig(
        steps=60,
        batch_size=4,
        lr=2e-3,
        warmup=5,
        eval_every=20,
        patience=0,
        log_every=1000,
    )
    # The model sigma is in noise units of the transform: s0 at zero flux at the start,
    # whatever the softening k.
    with torch.no_grad():
        p0, _ = model(tune_b[0].context, tune_b[0].queries, tune_b[0].value_scale)
    s0 = tune_b[0].queries.vparam[:, 0].reshape(-1, 1, 1).expand_as(p0.mean)
    m0 = tune_b[0].queries.pix_mask
    np.testing.assert_allclose(p0.mean[m0].numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        torch.sqrt(p0.var_model)[m0].numpy(), 1.000001 * s0[m0].numpy(), rtol=1e-5
    )
    before = evaluate_completion(model, tune_b, cfg)
    assert sum(d["n_pix"] for d in before["snr_bins"].values()) == before["n_pix"]
    out = train_completion(model, trs.sample_batch, tune_b, cfg, log=lambda s: None)
    assert out["best_tune_nll"] < before["nll"]
    h = out["history"][-1]
    assert all(math.isfinite(d["nll"]) for d in h["snr_bins"].values() if d["n_pix"])


def test_wide_cli_with_a_band_anchored_poisson_transform(tmp_path: Path) -> None:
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
            "--value-anchor",
            "band",
            "--value-k",
            "4",
            "--value-poisson",
            "1",
        ]
    )
    ck = torch.load(out / "model" / "model.pt", weights_only=False)
    vt = transform_from_ckpt(ck)
    assert vt is not None and vt.spec == ValueSpec(anchor="band", k=4.0, poisson=True)
    assert set(vt.band_b) == set(vt.band_s0) and all(x >= 0 for x in vt.band_b.values())
    rep = json.loads((out / "score" / "score_report.json").read_text())
    assert rep["n_units"] > 1
    preds = list((out / "pred" / "ssl").glob("*.npz"))
    assert preds
    for p in preds:
        d = np.load(p)
        ok = d["valid"]
        assert np.all(np.isfinite(d["mean"][ok])) and np.all(d["var"][ok] > 0)
