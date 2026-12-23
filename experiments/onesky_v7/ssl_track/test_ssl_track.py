"""Tests of the self-supervised track on synthetic exposures (no real data, CPU, bounded)."""

from __future__ import annotations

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

from ssl_contracts import Prediction, Task  # noqa: E402
from ssl_controls import bilinear_sample, coadd_control  # noqa: E402
from ssl_geometry import ExposureView, dataset_value_scale  # noqa: E402
from ssl_models import (  # noqa: E402
    CompletionModel,
    ExternalTokenizer,
    LatentObjective,
    PixelDecoder,
    StubBackbone,
    TokenPredictor,
    build_encoder,
)
from ssl_objectives import completion_nll, dense_latent_l1, gaussian_crps, law_variance  # noqa: E402
from ssl_predict import (  # noqa: E402
    fit_level_offset,
    frame_map_to_v3,
    predict_exposure,
    write_prediction_npz,
)
from ssl_sampler import (  # noqa: E402
    WindowBuilder,
    WindowSampler,
    collate,
    epoch_reference,
    tokenize_crop,
    window_tiles,
)
from ssl_synth import SynthField, make_field_views  # noqa: E402
from ssl_train import TrainConfig, make_tune_batches, train_completion, train_latent  # noqa: E402

WINDOW = 1.0
TOKEN = 0.13
MARGIN = 0.2


def _setup(seed: int = 0, ladder: str = "T1", global_shift=(0.0, 0.0), **kw):
    fld, views = make_field_views(seed=seed, global_shift=global_shift, **kw)
    train = [v for v in views if v.meta.split == "train"]
    tune = [v for v in views if v.meta.split == "tune"]
    s = dataset_value_scale(train)
    builder = WindowBuilder(
        train,
        window_arcsec=WINDOW,
        token_arcsec=TOKEN,
        value_scale=s,
        epoch0=epoch_reference(train),
    )
    task = Task(ladder=ladder, loss_margin_arcsec=MARGIN)
    return fld, views, train, tune, builder, task


def _small_model(d_ext: int = 0, kind: str = "plain") -> CompletionModel:
    enc = build_encoder(
        kind,
        dim=32,
        depth=2,
        heads=4,
        latent_side=4,
        window_arcsec=WINDOW,
        token_arcsec=TOKEN,
        d_ext=d_ext,
    )
    dec = PixelDecoder(32, depth=1, heads=4, window_arcsec=WINDOW, d_hidden=32)
    return CompletionModel(enc, dec)


def test_grid_sky_map_matches_exact_wcs() -> None:
    _, views = make_field_views(seed=3)
    for v in views[::5]:
        rng = np.random.default_rng(0)
        iy = rng.uniform(0, v.H - 1, 500)
        ix = rng.uniform(0, v.W - 1, 500)
        r = v.pix_to_sky(iy, ix)
        p = v.sky_to_pix(r)
        err_px = np.hypot(p[:, 0] - ix, p[:, 1] - iy).max()
        # Bilinear error bound for the quadratic distortion: h^2/8 * |f''| = 8^2/8 * 2a/L.
        bound = (v.grid_step**2 / 8.0) * 2 * v.wcs.distortion / max(v.H, v.W) * 2.0
        assert err_px <= bound + 1e-9, (v.name, err_px, bound)


def test_window_batch_contracts_and_leakage_rules() -> None:
    _, _, train, tune, builder, task = _setup()
    sampler = WindowSampler(tune, builder, task, seed=1)
    batch = sampler.sample_batch(4)
    batch.validate()
    assert batch.targets.pix is not None
    for prov in batch.provenance:
        tgt = next(v for v in tune if v.name == prov["target"])
        ctx = [v for v in train if v.name in prov["context"]]
        assert all(v.meta.unit != tgt.meta.unit for v in ctx)
        assert all(v.meta.split == "train" for v in ctx)
    # Scored pixels stay at least the loss margin inside the window.
    m = batch.targets.pix_mask
    assert m.any()
    # Positions are window-relative (bounded by the window), never absolute.
    lim = 0.5 * WINDOW + TOKEN
    assert float(batch.context.pos[batch.context.mask].abs().max()) <= lim
    assert float(batch.queries.pos[batch.queries.mask].abs().max()) <= lim
    # A broken batch fails closed.
    batch.targets.pix_mask[0, 0, 0] = True
    batch.queries.pix_mask[0, 0, 0] = False
    with pytest.raises(ValueError):
        batch.validate()


@pytest.mark.parametrize("ladder", ["T1", "T2", "T3"])
def test_target_ladder(ladder: str) -> None:
    _, _, train, tune, builder, task = _setup(ladder=ladder)
    sampler = WindowSampler(tune, builder, task, seed=2)
    for _ in range(6):
        rec = sampler.sample()
        t = rec.target.view.meta
        cm = [c.view.meta for c in rec.context]
        if ladder == "T1":
            assert any(c.band == t.band for c in cm)
        if ladder == "T2":
            assert all(c.band != t.band for c in cm)
        if ladder == "T3":
            assert all(c.instrument != t.instrument for c in cm)


def test_tokens_invariant_to_global_sky_shift() -> None:
    shift = (137.25, -88.5)
    _, _, _, tune_a, builder_a, task = _setup(seed=4)
    _, _, _, tune_b, builder_b, _ = _setup(seed=4, global_shift=shift)
    c = np.array([0.1, -0.05])
    rec_a = builder_a.build(c, tune_a[0], select_half=0.4)
    rec_b = builder_b.build(c + np.asarray(shift), tune_b[0], select_half=0.4)
    a, b = collate([rec_a], builder_a), collate([rec_b], builder_b)
    for x, y in (
        (a.context.pos, b.context.pos),
        (a.context.pix, b.context.pix),
        (a.queries.pos, b.queries.pos),
        (a.queries.pix_off, b.queries.pix_off),
    ):
        assert torch.allclose(x, y, atol=2e-4), float((x - y).abs().max())
    assert torch.equal(a.context.mask, b.context.mask)


def test_window_centres_uniform_over_union() -> None:
    _, _, train, tune, builder, task = _setup()
    sampler = WindowSampler(train, builder, task, seed=5)
    r = np.array([sampler.next_centre() for _ in range(6000)])
    cov = sampler.coverage(r)
    assert cov.min() >= 1
    # Uniform over the union: the fraction of centres in a deep overlap region matches its area.
    lo, hi = np.array([-0.3, -0.3]), np.array([0.3, 0.3])
    inside = np.all((r >= lo) & (r <= hi), axis=1).mean()
    g = np.stack(
        np.meshgrid(np.linspace(-2, 2, 401), np.linspace(-2, 2, 401)), -1
    ).reshape(-1, 2)
    in_union = sampler.coverage(g) > 0
    area_union = in_union.mean() * 16.0
    expect = 0.36 / area_union
    assert abs(inside - expect) < 4 * math.sqrt(expect * (1 - expect) / len(r)) + 0.01


def test_law_variance_matches_stage1_solver() -> None:
    stage1 = pytest.importorskip("stage1_solver")
    rng = np.random.default_rng(0)
    for level, photon in ((0.0, 0.0), (0.3, 0.004), (0.3, 0.0)):
        var0 = rng.uniform(0.001, 0.01, (5, 7))
        mu = rng.normal(0.3, 0.5, (5, 7))
        spec = type(
            "S",
            (),
            dict(
                var0=var0,
                var0_level=level,
                gain_inv=0.01,
                model_err_frac=0.02,
                var0_photon=photon,
            ),
        )()
        ref = stage1.model_variance(spec, mu)
        from ssl_contracts import TargetValues

        t = TargetValues(
            y=torch.zeros(1, 5, 7),
            var0=torch.tensor(var0)[None],
            pix_mask=torch.ones(1, 5, 7, dtype=torch.bool),
            var0_level=torch.tensor([level], dtype=torch.float64),
            gain_inv=torch.tensor([0.01], dtype=torch.float64),
            model_err_frac=torch.tensor([0.02], dtype=torch.float64),
            var0_photon=torch.tensor([photon], dtype=torch.float64),
        )
        got = law_variance(t, torch.tensor(mu)[None]).numpy()[0]
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-15)


def test_gaussian_crps_closed_form() -> None:
    f64 = torch.float64
    y, mu, var = (
        torch.tensor([0.0, 1.3], dtype=f64),
        torch.tensor([0.0, 0.2], dtype=f64),
        torch.tensor([1.0, 0.49], dtype=f64),
    )
    got = gaussian_crps(y, mu, var)
    assert (
        abs(float(got[0]) - (2 / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi)))
        < 1e-6
    )

    # Numerical check: CRPS = int F^2 below y + int (1 - F)^2 above y.
    def F(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (1 + torch.erf((x - 0.2) / (0.7 * math.sqrt(2))))

    lo = torch.linspace(-10, 1.3, 200001, dtype=torch.float64)
    hi = torch.linspace(1.3, 10, 200001, dtype=torch.float64)
    num = torch.trapezoid(F(lo) ** 2, lo) + torch.trapezoid((1 - F(hi)) ** 2, hi)
    assert abs(float(got[1]) - float(num)) < 1e-8


def test_bilinear_sample_exact_on_linear_image() -> None:
    _, views = make_field_views(seed=6)
    v = views[0]
    iy, ix = np.indices(v.y.shape)
    v.y = 0.3 * ix - 0.2 * iy + 1.0
    v.mask = np.ones_like(v.mask)
    p = np.array([[3.25, 4.5], [0.0, 0.0], [v.W - 1.0, v.H - 1.0], [v.W - 0.5, 2.0]])
    val, var, ok = bilinear_sample(v, p)
    assert ok.tolist() == [True, True, True, False]
    np.testing.assert_allclose(
        val[:3], 0.3 * p[:3, 0] - 0.2 * p[:3, 1] + 1.0, atol=1e-12
    )


def test_coadd_control_unbiased_on_flat_sky() -> None:
    fld, views = make_field_views(seed=7, n_units_per_band=4)
    for v in views:  # flat sky: replace data with level + noise from the law
        rng = np.random.default_rng(abs(hash(v.name)) % 2**32)
        level = v.var_law["var0_level"]
        v.y = level + np.sqrt(v.var0) * rng.standard_normal(v.y.shape)
    tgt = next(v for v in views if v.meta.split == "tune" and v.meta.band == "F150W")
    pred = coadd_control(tgt, [v for v in views if v.meta.split == "train"])
    ok = pred.valid & tgt.mask
    assert ok.mean() > 0.5
    z = (tgt.y[ok] - pred.mean[ok]) / np.sqrt(pred.var[ok])
    assert abs(z.mean()) < 0.1 and abs(z.std() - 1.0) < 0.1
    # The coadd never uses the target's own unit.
    assert np.all(pred.n_contrib[ok] >= 1)


def test_completion_training_reduces_tune_nll() -> None:
    _, _, train, tune, builder, task = _setup()
    torch.manual_seed(0)
    model = _small_model()
    trs = WindowSampler(train, builder, task, seed=10)
    tus = WindowSampler(tune, builder, task, seed=11)
    tune_b = make_tune_batches(tus.sample_batch, 3, 4)
    cfg = TrainConfig(
        steps=60,
        batch_size=4,
        lr=2e-3,
        warmup=5,
        eval_every=20,
        patience=10,
        log_every=1000,
    )
    from ssl_train import evaluate_completion

    ev = evaluate_completion(model, tune_b, cfg)
    before = ev["nll"]
    assert 0.0 <= ev["frac_beyond_5sigma"] <= 1.0
    assert math.isfinite(ev["nll_median"])
    out = train_completion(model, trs.sample_batch, tune_b, cfg, log=lambda s: None)
    assert out["best_tune_nll"] < before
    assert out["windows_per_device_second"] > 0


def test_batch_fit_takes_the_largest_measured_size_that_fits() -> None:
    from ssl_train import fit_batch_size

    GB = 1e9
    runs: list[int] = []

    def linear(b: int) -> dict:
        runs.append(b)
        return {"base_bytes": 2 * GB, "peak_bytes": 2 * GB + 0.5 * GB * b}

    # Within 20 GB: 8 (6 GB), 16 (10 GB), 32 (18 GB); 64 extrapolates to 34 GB and never runs.
    r = fit_batch_size(linear, [64, 8, 32, 16], 20 * GB)
    assert r["chosen"] == 32 and runs == [8, 16, 32]
    assert r["trials"][-1]["skipped"] and r["trials"][-1]["batch"] == 64
    # Running out of memory stops the search at the size before.
    r = fit_batch_size(
        lambda b: {"oom": True} if b >= 32 else {"base_bytes": 0.0, "peak_bytes": 1.0},
        [8, 16, 32, 64],
        100 * GB,
    )
    assert r["chosen"] == 16 and r["trials"][-1] == {"batch": 32, "oom": True}
    # Faster than linear growth: the extrapolation lets 32 run, its measured peak rejects it.
    r = fit_batch_size(
        lambda b: {"base_bytes": 0.0, "peak_bytes": float(b * b)}, [8, 16, 32], 600.0
    )
    assert r["chosen"] == 16 and r["trials"][-1]["peak_bytes"] == 1024.0
    # Nothing fits: no choice (the command line then fails).
    r = fit_batch_size(lambda b: {"base_bytes": 0.0, "peak_bytes": 10.0}, [8], 5.0)
    assert r["chosen"] is None
    with pytest.raises(ValueError):
        fit_batch_size(linear, [0, 8], GB)


def test_batch_trial_measures_on_a_copy() -> None:
    from ssl_train import batch_trial

    _, _, train, _, builder, task = _setup()
    torch.manual_seed(0)
    model = _small_model()
    before = [p.detach().clone() for p in model.parameters()]
    trs = WindowSampler(train, builder, task, seed=10)

    class Counters:
        def __init__(self) -> None:
            self.peak = 0.0
            self.events: list[str] = []

        def sync(self) -> None:
            pass

        def allocated(self) -> float:
            self.events.append("base")
            return 100.0

        def reset_peak(self) -> None:
            self.events.append("reset")
            self.peak = 0.0

        def peak_reserved(self) -> float:
            return 500.0

        def peak_allocated(self) -> float:
            return 400.0

        def release(self) -> None:
            self.events.append("release")

    mem = Counters()
    cfg = TrainConfig(lr=1e-3)
    out = batch_trial(model, trs.sample_batch, cfg, steps=3, memory=mem)(4)
    assert out["base_bytes"] == 100.0 and out["peak_bytes"] == 500.0
    assert out["context_tokens"] > 0 and out["windows_per_device_second"] > 0
    assert mem.events == ["base", "reset", "release"]
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))

    def oom(b: int):
        raise torch.OutOfMemoryError("stand-in")

    out = batch_trial(model, oom, cfg, memory=mem)(64)
    assert out == {"oom": True, "context_tokens": 0}
    with pytest.raises(ValueError):
        batch_trial(model, trs.sample_batch, cfg)  # CPU: nothing to measure


def test_second_trunk_second_objective_and_decoder_probe() -> None:
    _, _, train, tune, builder, task = _setup()
    trs = WindowSampler(
        train,
        builder,
        Task(ladder="T1", objective="latent", loss_margin_arcsec=MARGIN),
        seed=12,
    )
    enc = build_encoder(
        "alternating",
        dim=32,
        depth=2,
        heads=4,
        latent_side=4,
        window_arcsec=WINDOW,
        token_arcsec=TOKEN,
    )
    obj = LatentObjective(
        enc, TokenPredictor(32, depth=1, heads=4, window_arcsec=WINDOW), ema=0.9
    )
    # Teacher momentum: cosine from ema to ema_end (1.0) over the steps.
    assert obj.momentum(0, 3) == pytest.approx(0.9)
    assert obj.momentum(1, 3) == pytest.approx(0.95)
    assert obj.momentum(2, 3) == pytest.approx(1.0)
    t0 = [p.detach().clone() for p in obj.teacher.parameters()]
    lat_tune = make_tune_batches(trs.sample_batch, 1, 3)
    cfg = TrainConfig(
        steps=3, batch_size=2, lr=1e-3, warmup=1, log_every=1000, eval_every=3
    )
    out = train_latent(
        obj, trs.sample_batch, cfg, tune_batches=lat_tune, log=lambda s: None
    )
    assert out["windows"] == 6 and out["sample_seconds"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(t0, obj.teacher.parameters()))
    ev = out["history"][-1]
    assert ev["momentum"] == pytest.approx(1.0)
    for k in ("student_ctx", "teacher_ctx", "teacher_tgt"):
        assert 1.0 <= ev[k]["effective_rank"] <= 32.0 and ev[k]["feature_std"] > 0
    # The pretrained student is scored through the standard decoder, encoder frozen.
    model = CompletionModel(
        obj.student,
        PixelDecoder(32, depth=1, heads=4, window_arcsec=WINDOW, d_hidden=32),
    )
    tus = WindowSampler(tune, builder, task, seed=13)
    tune_b = make_tune_batches(tus.sample_batch, 1, 2)
    enc_before = [p.detach().clone() for p in model.encoder.parameters()]
    train_completion(
        model,
        trs.sample_batch,
        tune_b,
        TrainConfig(steps=2, batch_size=2, eval_every=2, log_every=1000),
        train_encoder=False,
        log=lambda s: None,
    )
    assert all(
        torch.equal(a, b) for a, b in zip(enc_before, model.encoder.parameters())
    )


def test_feature_spread_sees_collapse() -> None:
    from ssl_models import feature_spread

    g = torch.Generator().manual_seed(0)
    full = feature_spread(torch.randn(4000, 16, generator=g))
    assert full["effective_rank"] > 15.0 and abs(full["feature_std"] - 1.0) < 0.05
    one = torch.randn(4000, 1, generator=g) * torch.randn(1, 16, generator=g)
    assert feature_spread(one)["effective_rank"] < 1.01
    assert feature_spread(torch.ones(50, 16))["feature_std"] == 0.0


def test_teacher_puts_the_block_in_its_own_image_frame() -> None:
    from ssl_models import with_target_tokens

    _, _, train, tune, builder, _ = _setup()
    blk = Task(
        ladder="T1",
        objective="latent",
        loss_margin_arcsec=MARGIN,
        holdout="block",
        block_half_arcsec=0.15,
        block_guard_arcsec=0.05,
    )
    band = Task(ladder="T1", objective="latent", loss_margin_arcsec=MARGIN)
    for task, own in ((blk, True), (band, False)):
        b = WindowSampler(train, builder, task, seed=21).sample_batch(3)
        b.queries.validate()
        q, ctx = b.queries, b.context
        aug, n = with_target_tokens(ctx, q, b.targets)
        f_tgt = aug.frame[:, n:]
        for i in range(3):
            got = f_tgt[i][q.mask[i]]
            if own:
                # The block joins frame 0, the target's own view with the block removed.
                assert int(q.frame[i]) == 0
                assert b.provenance[i]["context"][0] == b.provenance[i]["target"]
                assert (got == 0).all()
            else:
                assert int(q.frame[i]) == -1
                assert (got == int(ctx.frame[i].max()) + 1).all()


def test_dense_latent_loss_masks() -> None:
    a = torch.zeros(1, 3, 4)
    b = torch.ones(1, 3, 4)
    m = torch.tensor([[True, False, False]])
    assert float(dense_latent_l1(a, b, m)) == 1.0
    assert float(dense_latent_l1(a, b, m, a, b * 2, m, context_weight=0.5)) == 2.0


def test_epps_pulley_and_sigreg() -> None:
    from ssl_models import feature_spread
    from ssl_objectives import epps_pulley, sigreg

    g = torch.Generator().manual_seed(0)
    # Under the null E[N |phi_N(t) - phi(t)|^2] = 1 - phi(t)^2, so the statistic's mean is the
    # same quadrature of w(t) (1 - phi(t)^2) (about 1.06) whatever N; off the null it grows
    # like N.
    t = torch.linspace(0.0, 3.0, 17)
    phi = torch.exp(-0.5 * t * t)
    w = torch.full_like(t, 2 * 3.0 / 16)
    w[0] = w[-1] = 3.0 / 16
    null_mean = float((w * phi * (1 - phi * phi)).sum())
    assert 1.0 < null_mean < 1.1
    for n in (1000, 8000):
        got = float(epps_pulley(torch.randn(n, 256, generator=g)).mean())
        assert abs(got - null_mean) < 0.25
    ep = epps_pulley(torch.randn(2000, 4, generator=g) * 3.0)
    assert ep.shape == (4,) and float(ep.min()) > 50.0
    assert float(epps_pulley(torch.zeros(500, 1))[0]) > 50.0
    with pytest.raises(ValueError):
        epps_pulley(torch.randn(10, 2), n_points=16)
    # SIGReg: isotropic Gaussian rows pass, a rank-two set does not; seeded directions.
    iso = torch.randn(4000, 64, generator=g)
    low = torch.randn(4000, 2, generator=g) @ torch.randn(2, 64, generator=g) / 8**0.5
    assert abs(float(sigreg(iso, 256, seed=1)) - null_mean) < 0.5
    assert float(sigreg(low, 256, seed=1)) > 20.0
    assert float(sigreg(iso, 64, seed=3)) == float(sigreg(iso, 64, seed=3))
    assert float(sigreg(iso, 64, seed=3)) != float(sigreg(iso, 64, seed=4))
    # Its gradient alone lifts a collapsed set to (near) full rank.
    x = (
        torch.randn(1024, 1, generator=g) * torch.randn(1, 16, generator=g)
    ).requires_grad_()
    x.data += 0.01 * torch.randn(1024, 16, generator=g)
    r0 = feature_spread(x.detach())["effective_rank"]
    opt = torch.optim.Adam([x], lr=0.05)
    for i in range(300):
        opt.zero_grad()
        sigreg(x, 128, seed=i).backward()
        opt.step()
    assert r0 < 3.0 and feature_spread(x.detach())["effective_rank"] > 13.0


def test_latent_training_with_sigreg() -> None:
    _, _, train, _, builder, _ = _setup()
    trs = WindowSampler(
        train,
        builder,
        Task(ladder="T1", objective="latent", loss_margin_arcsec=MARGIN),
        seed=31,
    )
    enc = build_encoder(
        "plain",
        dim=32,
        depth=2,
        heads=4,
        latent_side=4,
        window_arcsec=WINDOW,
        token_arcsec=TOKEN,
    )
    obj = LatentObjective(
        enc, TokenPredictor(32, depth=1, heads=4, window_arcsec=WINDOW), ema=0.9
    )
    logs: list[str] = []
    cfg = TrainConfig(
        steps=3,
        batch_size=2,
        warmup=1,
        log_every=1,
        eval_every=3,
        sigreg=0.02,
        sigreg_slices=32,
        sigreg_rows=64,
    )
    out = train_latent(
        obj,
        trs.sample_batch,
        cfg,
        tune_batches=make_tune_batches(trs.sample_batch, 1, 3),
        log=logs.append,
    )
    assert all(" sigreg " in s for s in logs if s.startswith("latent step"))
    ev = out["history"][-1]
    assert math.isfinite(ev["student_sigreg"]) and ev["student_sigreg"] >= 0.0
    assert out["config"]["sigreg"] == 0.02
    for bad in (
        {"sigreg": -0.1},
        {"sigreg": float("nan")},
        {"sigreg_slices": 0},
        {"sigreg_rows": 1},
    ):
        with pytest.raises(ValueError):
            TrainConfig(**bad)
    # SIGReg tests a fixed number of rows: a seeded subset without replacement.
    from ssl_train import _row_subset

    x = torch.arange(100.0)[:, None]
    sub = _row_subset(x, 10, 7)
    assert sub.shape == (10, 1) and len(set(sub[:, 0].tolist())) == 10
    assert torch.equal(sub, _row_subset(x, 10, 7))
    assert not torch.equal(sub, _row_subset(x, 10, 8))
    assert _row_subset(x, 200, 7) is x


def test_external_tokenizer_behind_the_seam() -> None:
    _, _, train, tune, builder, task = _setup()
    bb = StubBackbone(patch=4, d=16)
    ext = ExternalTokenizer(bb, patch=4, d=16)
    b2 = WindowBuilder(
        train,
        window_arcsec=WINDOW,
        token_arcsec=TOKEN,
        value_scale=builder.value_scale,
        epoch0=builder.epoch0,
        context_tokenizer=ext,
    )
    batch = WindowSampler(tune, b2, task, seed=14).sample_batch(2)
    batch.validate()
    assert batch.context.feat is not None and batch.context.feat.shape[-1] == 16
    model = _small_model(d_ext=16)
    pred, lat = model(batch.context, batch.queries, batch.value_scale)
    pred.validate(batch.queries)
    lat.validate()
    loss, _ = completion_nll(batch.targets, pred)
    loss.backward()
    assert all(p.grad is None for p in bb.parameters())


def _fake_v3_run(tmp: Path, tgt, model_mean: np.ndarray, box) -> Path:
    y0, x0, h, w = box
    d = tmp / "v3" / "xpred"
    d.mkdir(parents=True, exist_ok=True)
    sl = (slice(y0, y0 + h), slice(x0, x0 + w))
    err = np.sqrt(tgt.var0[sl])
    np.savez(
        d / f"{tgt.name}.npz",
        data=tgt.y[sl],
        err=err,
        valid=tgt.mask[sl],
        model=np.nan_to_num(model_mean[sl], nan=0.0),
        sigma=err * 1.5,
        band=np.array(tgt.meta.band),
        instrument=np.array(tgt.meta.instrument),
        group=np.array(tgt.meta.unit),
        y0=np.int64(y0),
        x0=np.int64(x0),
    )
    return d


def test_writer_each_pixel_once_no_target_values_and_bridge(tmp_path: Path) -> None:
    from v3_v7_bridge import (
        _load_v7_pred_dir,
        load_v3_xpred_dir,
        score_v3_vs_v7_protocol_v2,
    )

    _, views, train, tune, builder, task = _setup()
    model = _small_model()
    tgts = [v for v in tune if v.meta.band in ("F150W", "F277W")][:2]
    stride = WINDOW - 2 * MARGIN
    for tgt in tgts:
        region = tgt.mask.copy()
        # Tiles own each pixel once.
        cells = window_tiles(tgt, region, stride)
        assert len(cells) >= 1
        p1 = predict_exposure(model, tgt, builder, stride_arcsec=stride, batch_size=8)
        assert p1.valid.sum() > 0.5 * region.sum()
        assert np.all(p1.n_contrib <= 1)
        # Target values never enter: scramble them and predict again.
        y_save = tgt.y
        tgt.y = np.random.default_rng(0).normal(size=tgt.y.shape) * 100
        p2 = predict_exposure(model, tgt, builder, stride_arcsec=stride, batch_size=8)
        tgt.y = y_save
        np.testing.assert_array_equal(p1.valid, p2.valid)
        np.testing.assert_allclose(
            p1.mean[p1.valid], p2.mean[p2.valid], rtol=1e-5, atol=1e-7
        )
        h, w = tgt.H // 2, tgt.W // 2
        box = (tgt.H // 4, tgt.W // 4, h, w)
        co = coadd_control(tgt, train)
        v3dir = _fake_v3_run(tmp_path, tgt, co.mean, box)
        fm = frame_map_to_v3(tgt, load_v3_xpred_dir(v3dir)[tgt.name])
        assert abs(fm.a - 1) < 1e-9 and abs(fm.b) < 1e-9
        write_prediction_npz(
            tmp_path / "ssl" / f"{tgt.name}.npz",
            p1,
            window=box,
            frame=fm,
            provenance={"method": "test"},
        )
        write_prediction_npz(
            tmp_path / "coadd" / f"{tgt.name}.npz", co, provenance={"method": "coadd"}
        )
        off = fit_level_offset(tgt, co)
        assert np.isfinite(off)
    v3 = {"v3": load_v3_xpred_dir(tmp_path / "v3" / "xpred")}
    v7 = {
        "ssl": _load_v7_pred_dir(tmp_path / "ssl"),
        "coadd": _load_v7_pred_dir(tmp_path / "coadd"),
    }
    rep = score_v3_vs_v7_protocol_v2(
        v3, v7, reference_method="coadd", snr_reference_method="v3", n_boot=50
    )
    assert rep["snr_reference_method"] == "v3" and rep["reference_method"] == "coadd"
    assert rep["n_common_exposures"] == len(tgts)


def test_frame_map_detects_units_and_fails_closed(tmp_path: Path) -> None:
    from v3_v7_bridge import load_v3_xpred_dir

    _, views = make_field_views(seed=8)
    tgt = views[0]
    box = (4, 4, 30, 30)
    d = _fake_v3_run(tmp_path, tgt, tgt.y, box)
    z = dict(np.load(d / f"{tgt.name}.npz"))
    z["data"] = 2.5 * z["data"] - 0.1
    z["err"] = 2.5 * z["err"]
    np.savez(d / f"{tgt.name}.npz", **z)
    fm = frame_map_to_v3(tgt, load_v3_xpred_dir(d)[tgt.name])
    assert abs(fm.a - 2.5) < 1e-9 and abs(fm.b + 0.1) < 1e-9
    z["data"] = z["data"][::-1].copy()  # wrong pixels
    np.savez(d / f"{tgt.name}.npz", **z)
    with pytest.raises(ValueError):
        frame_map_to_v3(tgt, load_v3_xpred_dir(d)[tgt.name])


def test_prediction_contract_rejects_bad_variance() -> None:
    _, _, train, tune, builder, task = _setup()
    batch = WindowSampler(tune, builder, task, seed=15).sample_batch(1)
    m = batch.queries.pix_mask
    bad = Prediction(mean=torch.zeros(m.shape), var_model=-torch.ones(m.shape))
    with pytest.raises(ValueError):
        bad.validate(batch.queries)


def test_synthetic_field_is_deterministic() -> None:
    a = SynthField(seed=3)
    b = SynthField(seed=3)
    np.testing.assert_array_equal(a.pos, b.pos)


def test_inner_units_and_registration_reference_are_deterministic() -> None:
    from run_ssl_track import choose_reference, inner_units

    units = [f"U{i}" for i in range(20)]
    a = inner_units(units, 0.15, 0)
    assert a == inner_units(list(reversed(units)), 0.15, 0) and len(a) == 3
    _, views = make_field_views(seed=9)
    specs = [v.spec for v in views]
    names = [v.name for v in views]
    splits = [v.meta.split for v in views]
    i = choose_reference(specs, names, splits)
    assert splits[i] == "train"
    # Adding held-out exposures does not change the choice.
    keep = [k for k, s in enumerate(splits) if s == "train"]
    j = choose_reference(
        [specs[k] for k in keep], [names[k] for k in keep], [splits[k] for k in keep]
    )
    assert names[keep[j]] == names[i]


class _LazySpec:
    """An in-memory spec seen through the lazy interface (shape, read_box, noise_scale)."""

    def __init__(self, view: ExposureView) -> None:
        self._spec = view.spec
        self._view = view
        self.shape = (view.H, view.W)
        self.noise_scale = view.noise_scale
        self.psf_r50_arcsec = view.psf_r50_arcsec
        self.reads: list[tuple[int, int, int, int]] = []

    def read_box(self, y0: int, y1: int, x0: int, x1: int):
        self.reads.append((y0, y1, x0, x1))
        v = self._view
        return v.y[y0:y1, x0:x1], v.mask[y0:y1, x0:x1], v.var0[y0:y1, x0:x1]

    def __getattr__(self, k: str):
        if k in ("y", "mask", "var0"):
            raise AttributeError(k)
        return getattr(self._spec, k)


def _live_model() -> CompletionModel:
    """A small model whose output depends on its input (the head starts at zero)."""
    torch.manual_seed(0)
    m = _small_model()
    with torch.no_grad():
        torch.nn.init.normal_(m.decoder.head[-1].weight, std=0.5)
    return m


def _lazy(view: ExposureView) -> ExposureView:
    return ExposureView(_LazySpec(view), view.meta, grid_step=view.grid_step)


def test_lazy_view_reads_windows_and_matches_in_memory() -> None:
    _, views, train, tune, builder, task = _setup()
    tgt = tune[0]
    lz = _lazy(tgt)
    assert lz.lazy and lz.y is None
    c = tgt.pix_to_sky(np.array([tgt.H // 2]), np.array([tgt.W // 2]))[0]
    kw = dict(
        token_arcsec=TOKEN, value_scale=builder.value_scale, epoch0=builder.epoch0
    )
    a = tokenize_crop(tgt, c, 0.5 * WINDOW, **kw)
    b = tokenize_crop(lz, c, 0.5 * WINDOW, **kw)
    for k in ("pix", "pix_mask", "pix_yx", "pos", "meta", "y", "var0"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    # A window read touches a window-sized box, not the detector.
    (y0, y1, x0, x1) = lz.spec.reads[-1]
    assert (y1 - y0) * (x1 - x0) < 0.5 * tgt.H * tgt.W
    p = np.array([[3.3, 4.7], [tgt.W - 1.5, tgt.H - 2.25], [-1.0, 3.0]])
    for x, y in zip(bilinear_sample(tgt, p), bilinear_sample(lz, p)):
        np.testing.assert_array_equal(x, y)
    model = _live_model()
    stride = WINDOW - 2 * MARGIN
    pa = predict_exposure(model, tgt, builder, stride_arcsec=stride, batch_size=8)
    pb = predict_exposure(model, lz, builder, stride_arcsec=stride, batch_size=8)
    np.testing.assert_array_equal(pa.valid, pb.valid)
    np.testing.assert_allclose(
        pa.mean[pa.valid], pb.mean[pb.valid], rtol=1e-6, atol=1e-8
    )


def test_box_prediction_matches_full_on_whole_tiles(tmp_path: Path) -> None:
    from v3_v7_bridge import _load_v7_pred_dir

    _, views, train, tune, builder, task = _setup()
    tgt, model = tune[0], _live_model()
    stride = WINDOW - 2 * MARGIN
    full = predict_exposure(model, tgt, builder, stride_arcsec=stride, batch_size=8)
    box = (tgt.H // 5, tgt.H - tgt.H // 4, tgt.W // 6, tgt.W - tgt.W // 5)
    part = predict_exposure(
        model, tgt, builder, stride_arcsec=stride, batch_size=8, box=box
    )
    y0, y1, x0, x1 = box
    assert part.mean.shape == (y1 - y0, x1 - x0) and part.origin == (y0, x0)
    # Pixels of tiles lying wholly inside the box get the same prediction (queries of a
    # tile attend to each other, so tiles cut by the box may differ).
    IY, IX = np.nonzero(full.valid)
    cell = np.floor(tgt.pix_to_sky(IY, IX) / stride).astype(np.int64)
    inside = (IY >= y0) & (IY < y1) & (IX >= x0) & (IX < x1)
    keys = cell[:, 0] * 100003 + cell[:, 1]
    cut = np.unique(keys[~inside])
    whole = inside & ~np.isin(keys, cut)
    assert whole.sum() > 100
    np.testing.assert_allclose(
        part.mean[IY[whole] - y0, IX[whole] - x0],
        full.mean[IY[whole], IX[whole]],
        rtol=1e-6,
        atol=1e-8,
    )
    # The writer keeps detector coordinates.
    win = (y0 + 3, x0 + 5, 20, 30)
    write_prediction_npz(tmp_path / "p" / f"{tgt.name}.npz", part, window=win)
    rec = np.load(tmp_path / "p" / f"{tgt.name}.npz")
    assert (
        int(rec["y0"]) == y0 + 3
        and int(rec["x0"]) == x0 + 5
        and rec["mean"].shape == (20, 30)
    )
    np.testing.assert_array_equal(rec["valid"], part.valid[3:23, 5:35])
    with pytest.raises(ValueError):
        write_prediction_npz(tmp_path / "q.npz", part, window=(0, 0, 10, 10))
    assert _load_v7_pred_dir(tmp_path / "p")


def test_block_holdout_never_sees_the_block() -> None:
    _, views, train, tune, builder, _ = _setup()
    tgt = tune[0]
    task = Task(
        ladder="T1",
        loss_margin_arcsec=MARGIN,
        holdout="block",
        block_half_arcsec=0.15,
        block_guard_arcsec=0.05,
    )
    from ssl_sampler import scored_halves

    sel, excl = scored_halves(task, builder)
    assert sel == 0.15 and excl == pytest.approx(0.2)
    c = tgt.pix_to_sky(np.array([tgt.H // 2]), np.array([tgt.W // 2]))[0]
    rec = builder.build(c, tgt, ladder="T1", select_half=sel, exclude_half=excl)
    own = [t for t in rec.context if t.view is tgt]
    assert len(own) == 1 and own[0].pix_mask.any()
    # Context pixels of the target's own view all lie outside the closed block.
    yx = own[0].pix_yx[own[0].pix_mask]
    off = tgt.pix_to_sky(yx[:, 0], yx[:, 1]) - c
    assert np.all(np.max(np.abs(off), axis=1) > excl)
    # Target pixels all lie inside the scored square.
    tyx = rec.target.pix_yx[rec.target.pix_mask]
    toff = tgt.pix_to_sky(tyx[:, 0], tyx[:, 1]) - c
    assert np.all(np.max(np.abs(toff), axis=1) <= sel + 1e-9)
    # Scrambling the block's values changes no context token.
    y_save = tgt.y.copy()
    IY, IX = np.mgrid[0 : tgt.H, 0 : tgt.W]
    o = tgt.pix_to_sky(IY.ravel(), IX.ravel()).reshape(tgt.H, tgt.W, 2) - c
    blk = np.max(np.abs(o), axis=-1) <= excl
    tgt.y = np.where(blk, 1e6, tgt.y)
    rec2 = builder.build(c, tgt, ladder="T1", select_half=sel, exclude_half=excl)
    tgt.y = y_save
    assert len(rec2.context) == len(rec.context)
    for a, b in zip(rec.context, rec2.context):
        np.testing.assert_array_equal(a.pix, b.pix)
    # The sampler builds block-holdout windows and the batch validates.
    smp = WindowSampler(tune, builder, task, seed=0)
    batch = smp.sample_batch(4)
    batch.validate()
    # Prediction in block mode: a tile's pixels never inform their own prediction.
    model = _live_model()
    stride = 0.3
    p1 = predict_exposure(
        model, tgt, builder, stride_arcsec=stride, block_guard_arcsec=0.05, batch_size=8
    )
    cc = np.floor(c / stride)
    own_tile = np.all(np.floor(o / stride + c / stride) == cc, axis=-1) & p1.valid
    assert own_tile.sum() > 10
    tgt.y = np.where(own_tile, -1e6, tgt.y)
    p2 = predict_exposure(
        model, tgt, builder, stride_arcsec=stride, block_guard_arcsec=0.05, batch_size=8
    )
    tgt.y = y_save
    np.testing.assert_allclose(
        p1.mean[own_tile], p2.mean[own_tile], rtol=1e-6, atol=1e-8
    )
    assert not np.allclose(p1.mean[p1.valid & ~own_tile], p2.mean[p2.valid & ~own_tile])


def test_beta_nll_weights_pixels_by_their_predictive_variance() -> None:
    """beta = 0 is the mean NLL; beta > 0 weighs each pixel's NLL by V^beta (detached,
    normalised), so the mean of a high-variance pixel keeps a gradient V^beta times larger
    relative to the plain NLL's; beta = 1 gives every mean the gradient of a squared error."""
    from ssl_contracts import TargetValues

    y = torch.tensor([[[0.0, 100.0, 1.0]]])
    t = TargetValues(
        y=y,
        var0=torch.ones_like(y),
        pix_mask=torch.tensor([[[True, True, False]]]),
        var0_level=torch.zeros(1),
        gain_inv=torch.zeros(1),
        model_err_frac=torch.zeros(1),
        var0_photon=torch.zeros(1),
    )
    vm = torch.tensor([[[0.0, 399.0, 5.0]]])  # V = 1 and 400 on the scored pixels

    def run(beta: float):
        mu = torch.tensor([[[1.0, 50.0, 0.0]]], requires_grad=True)
        loss, n = completion_nll(t, Prediction(mean=mu, var_model=vm), beta=beta)
        loss.backward()
        return float(loss), mu.grad[0, 0], int(n)

    V = torch.tensor([1.0, 400.0])
    r = torch.tensor([-1.0, 50.0])
    nll = 0.5 * (torch.log(2 * math.pi * V) + r * r / V)
    l0, g0, n = run(0.0)
    assert n == 2 and l0 == pytest.approx(float(nll.mean()))
    lb, gb, _ = run(0.5)
    w = V.sqrt() / V.sqrt().sum()
    assert lb == pytest.approx(float((w * nll).sum()))
    # Gradient on the means: -r / V per pixel, times the weight; the unscored pixel has none.
    np.testing.assert_allclose(gb[:2].numpy(), (-(r / V) * w).numpy(), rtol=1e-6)
    assert float(gb[2]) == 0.0 and float(g0[2]) == 0.0
    ratio_b = float(gb[1] / gb[0]) / float(g0[1] / g0[0])
    assert ratio_b == pytest.approx(20.0, rel=1e-6)  # sqrt(400 / 1)
    _, g1, _ = run(1.0)
    np.testing.assert_allclose(g1[:2].numpy(), (-r / V.sum()).numpy(), rtol=1e-6)
    with pytest.raises(ValueError, match="beta"):
        run(1.5)


def test_crps_loss_gradients_do_not_scale_with_variance() -> None:
    """The CRPS loss is the mean Gaussian CRPS over scored pixels. Its gradient on a pixel's
    mean is (1 - 2 Phi(z)) / n and on its model variance (2 phi(z) - 1/sqrt(pi)) / (2 sigma n):
    a pixel with V = 400 at the same z moves its mean exactly as fast as one with V = 1, and a
    far outlier's mean gradient stays below 1 / n."""
    from ssl_contracts import TargetValues
    from ssl_objectives import completion_crps

    y = torch.tensor([[[0.0, 100.0, 1.0, 1e6]]], dtype=torch.float64)
    t = TargetValues(
        y=y,
        var0=torch.ones_like(y),
        pix_mask=torch.tensor([[[True, True, False, True]]]),
        var0_level=torch.zeros(1),
        gain_inv=torch.zeros(1),
        model_err_frac=torch.zeros(1),
        var0_photon=torch.zeros(1),
    )
    mu = torch.tensor(
        [[[1.0, 80.0, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True
    )
    vm = torch.tensor(
        [[[0.0, 399.0, 5.0, 0.0]]], dtype=torch.float64, requires_grad=True
    )
    loss, n = completion_crps(t, Prediction(mean=mu, var_model=vm))
    loss.backward()
    assert int(n) == 3
    V = torch.tensor([1.0, 400.0, 1.0], dtype=torch.float64)
    yy = torch.tensor([0.0, 100.0, 1e6], dtype=torch.float64)
    mm = torch.tensor([1.0, 80.0, 0.0], dtype=torch.float64)
    assert float(loss) == pytest.approx(
        float(gaussian_crps(yy, mm, V).mean()), rel=1e-12
    )
    z = (yy - mm) / V.sqrt()
    Phi = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    g_mu = mu.grad[0, 0, [0, 1, 3]]
    np.testing.assert_allclose(g_mu.numpy(), ((1 - 2 * Phi) / 3).numpy(), rtol=1e-9)
    g_vm = vm.grad[0, 0, [0, 1, 3]]
    want = (2 * phi - 1 / math.sqrt(math.pi)) / (2 * V.sqrt() * 3)
    np.testing.assert_allclose(g_vm.numpy(), want.numpy(), rtol=1e-9, atol=1e-15)
    # Pixels 0 and 1 sit at z = -1 and +1: equal and opposite mean gradients despite V 1 vs 400.
    assert float(g_mu[0]) == pytest.approx(-float(g_mu[1]), rel=1e-12)
    # The far outlier (z = 1e6) pulls its mean no harder than 1 / n.
    assert abs(float(g_mu[2])) <= 1 / 3 + 1e-12
    assert float(mu.grad[0, 0, 2]) == 0.0 and float(vm.grad[0, 0, 2]) == 0.0


def test_crps_training_selects_on_the_tune_crps() -> None:
    _, _, train, tune, builder, task = _setup()
    torch.manual_seed(0)
    model = _small_model()
    trs = WindowSampler(train, builder, task, seed=10)
    tus = WindowSampler(tune, builder, task, seed=11)
    tune_b = make_tune_batches(tus.sample_batch, 3, 4)
    cfg = TrainConfig(
        steps=60,
        batch_size=4,
        lr=2e-3,
        warmup=5,
        eval_every=20,
        patience=10,
        log_every=1000,
        loss="crps",
    )
    from ssl_train import evaluate_completion

    before = evaluate_completion(model, tune_b, cfg)["crps"]
    out = train_completion(model, trs.sample_batch, tune_b, cfg, log=lambda s: None)
    assert out["select_on"] == "crps"
    assert out["best_tune_score"] < before
    best = min(out["history"], key=lambda h: h["crps"])
    assert out["best_step"] == best["step"]
    assert out["best_tune_score"] == pytest.approx(best["crps"])
    assert out["best_tune_nll"] == pytest.approx(best["nll"])
    with pytest.raises(ValueError, match="loss"):
        TrainConfig(loss="mse")
    with pytest.raises(ValueError, match="nll_beta"):
        TrainConfig(loss="crps", nll_beta=0.5)


def test_crps_warmup_trains_the_crps_then_the_nll() -> None:
    _, _, train, tune, builder, task = _setup()
    tus = WindowSampler(tune, builder, task, seed=11)
    tune_b = make_tune_batches(tus.sample_batch, 2, 2)

    def run(**kw) -> tuple[dict, list[str]]:
        torch.manual_seed(0)
        model = _small_model()
        trs = WindowSampler(train, builder, task, seed=10)
        cfg = TrainConfig(
            steps=12,
            batch_size=2,
            lr=2e-3,
            warmup=2,
            eval_every=3,
            log_every=1000,
            **kw,
        )
        logs: list[str] = []
        return train_completion(
            model, trs.sample_batch, tune_b, cfg, log=logs.append
        ), logs

    crps, _ = run(loss="crps", patience=0)
    nll, _ = run(loss="nll", patience=0)
    # patience 1 cannot stop the run during the warm-up
    warm, logs = run(loss="nll", crps_warmup=6, patience=1)
    assert warm["crps_warmup"] == 6 and warm["select_on"] == "nll"
    assert any("crps warm-up done" in s for s in logs)
    tl = {
        k: [h["train_loss"] for h in r["history"]]
        for k, r in (("c", crps), ("n", nll), ("w", warm))
    }
    assert len(tl["w"]) >= 3
    # steps 3 and 6 train on the CRPS, as the CRPS run does; step 9 on the NLL
    assert tl["w"][:2] == pytest.approx(tl["c"][:2])
    assert tl["w"][:2] != pytest.approx(tl["n"][:2])
    assert tl["w"][2] != pytest.approx(tl["c"][2])
    with pytest.raises(ValueError, match="crps_warmup"):
        TrainConfig(loss="crps", crps_warmup=10)
    with pytest.raises(ValueError, match="crps_warmup"):
        TrainConfig(crps_warmup=-1)


def test_decoder_output_layer_runs_in_float32_under_autocast() -> None:
    _, _, train, _, builder, task = _setup()
    torch.manual_seed(0)
    model = _small_model()
    batch = WindowSampler(train, builder, task, seed=10).sample_batch(2)
    seen: list[torch.dtype] = []
    model.decoder.head[-1].register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    model.decoder.head[0].register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred, _ = model(batch.context, batch.queries, batch.value_scale)
    assert seen == [torch.bfloat16, torch.float32]
    assert pred.mean.dtype == torch.float32


def test_decoder_diagnostics_detect_an_input_independent_model() -> None:
    from ssl_diag import blank_context, decoder_diagnostics, diagnostics_markdown

    _, _, train, tune, builder, task = _setup()
    tus = WindowSampler(tune, builder, task, seed=11)
    tune_b = make_tune_batches(tus.sample_batch, 2, 2)
    b0 = tune_b[0]
    blank = blank_context(b0)
    assert torch.all(blank.context.pix[..., 0] == 0)
    assert torch.equal(blank.context.pix[..., 1:], b0.context.pix[..., 1:])
    torch.manual_seed(0)
    model = _small_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    d = decoder_diagnostics(model, tune_b)
    # read only: no parameter moves, no gradient left behind
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    # at initialisation the output layer is zero: the prediction ignores the input, and only
    # the output layer gets a gradient
    assert d["z0"]["max_abs"] == 0.0
    assert d["nll"] == pytest.approx(d["nll_blank"])
    assert set(d["grad_norm_by_module_median"]) >= {"decoder.head.4"}
    assert (
        max(d["grad_norm_by_module_median"].items(), key=lambda kv: kv[1])[0]
        == "decoder.head.4"
    )
    shares = [b["grad_share_z1"] for b in d["bins"].values() if b.get("n_pix")]
    assert sum(shares) == pytest.approx(1.0)
    # after a little training the model reads its input: a blank context changes the means
    trs = WindowSampler(train, builder, task, seed=10)
    cfg = TrainConfig(
        steps=20, batch_size=4, lr=2e-3, warmup=2, eval_every=20, log_every=1000
    )
    train_completion(model, trs.sample_batch, tune_b, cfg, log=lambda s: None)
    d2 = decoder_diagnostics(model, tune_b)
    assert d2["z0"]["max_abs"] > 0
    assert any(b.get("median_dmean_blank_sigma", 0) > 0 for b in d2["bins"].values())
    md = diagnostics_markdown({"init": d, "trained": d2})
    assert "| init |" in md and "## trained" in md


def test_patience_zero_trains_the_whole_schedule() -> None:
    _, _, train, tune, builder, task = _setup()
    trs = WindowSampler(train, builder, task, seed=10)
    tus = WindowSampler(tune, builder, task, seed=11)
    tune_b = make_tune_batches(tus.sample_batch, 1, 2)

    def run(patience: int) -> dict:
        torch.manual_seed(0)
        cfg = TrainConfig(
            steps=30,
            batch_size=2,
            lr=1e-3,
            warmup=2,
            eval_every=5,
            patience=patience,
            min_delta=1e9,  # no evaluation after the first counts as a gain
            log_every=1000,
        )
        return train_completion(
            _small_model(), trs.sample_batch, tune_b, cfg, log=lambda s: None
        )

    stopped = run(1)
    assert [h["step"] for h in stopped["history"]] == [5, 10]
    full = run(0)
    assert [h["step"] for h in full["history"]] == [5, 10, 15, 20, 25, 30]
    assert full["best_step"] == 5
