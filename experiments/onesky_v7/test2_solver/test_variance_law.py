"""The variance law of (F7): the photon noise of the sky is counted once.

Background (29 November 2026): the loaders put the sky's photon noise in `var0`, and the law then
added `gain_inv * mu` with the fitted level inside `mu`. On held-out SMACS exposures the model
variance in empty sky was 1.87 times the pipeline's on NIRCam F277W and 1.41 on WFC3 F160W.

The tests use the smallest cases with a known answer:
1. with `var0_level = 0` the law is the zero-signal law, unchanged;
2. a detector with read noise and photon noise, described the way the NIRCam loader describes
   it, gives back its true variance at every mean, the sky level included;
3. pure sky noise has reduced chi-square 1 under the law (it was (v_r + P) / (v_r + 2 P));
4. the loader's estimate, on simulated pipeline arrays, gives a variance equal to the pipeline's
   in empty sky and on bright pixels;
5. every place that copies an exposure keeps the two numbers that anchor `var0`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent
_ROOT = _DIR.parent
for p in (str(_DIR), str(_ROOT / "test1_f6"), str(_ROOT / "stage_s2_union")):
    if p not in sys.path:
        sys.path.insert(0, p)

from stage1_solver import (  # noqa: E402
    ExposureSpec,
    _compute_effective_weights,
    model_variance,
)

V_READ = 4.0e-6  # variance at zero signal
ALPHA = 3.0e-4  # photon variance per unit of mean
LEVEL = 0.14  # sky level (the NIRCam F277W level on SMACS is 0.14 MJy/sr)


def _spec(shape=(8, 8), **kw) -> ExposureSpec:
    base = dict(
        name="t",
        y=np.zeros(shape),
        mask=np.ones(shape, dtype=bool),
        var0=np.full(shape, V_READ + ALPHA * LEVEL),
        basis=None,
        wcs=None,
        gain_inv=ALPHA,
        var0_level=LEVEL,
        var0_photon=ALPHA * LEVEL,
    )
    base.update(kw)
    return ExposureSpec(**base)


def test_level_zero_is_the_zero_signal_law() -> None:
    exp = _spec(
        var0=np.full((8, 8), V_READ),
        var0_level=0.0,
        var0_photon=0.0,
        model_err_frac=0.02,
    )
    mu = np.linspace(-0.5, 3.0, 64).reshape(8, 8)
    s = np.maximum(mu, 0.0)
    expected = V_READ + ALPHA * s + (0.02 * s) ** 2
    np.testing.assert_allclose(model_variance(exp, mu), expected, rtol=0, atol=1e-18)


def test_true_variance_recovered_at_every_mean() -> None:
    """Read noise plus photon noise, described by its value at the sky level: exact everywhere."""
    exp = _spec()
    mu = np.linspace(0.0, 5.0 * LEVEL, 64).reshape(8, 8)
    np.testing.assert_allclose(
        model_variance(exp, mu), V_READ + ALPHA * mu, rtol=1e-12, atol=0
    )
    # at the sky level the variance is var0 itself: the sky's photon noise once, not twice
    at_level = model_variance(exp, np.full((8, 8), LEVEL))
    np.testing.assert_allclose(at_level, exp.var0, rtol=1e-12)
    twice = V_READ + 2.0 * ALPHA * LEVEL
    assert np.all(at_level < 0.6 * twice)


def test_below_zero_and_unknown_photon_part() -> None:
    exp = _spec()
    np.testing.assert_allclose(model_variance(exp, np.full((8, 8), -1.0)), V_READ)
    # a loader that cannot separate the photon part: the variance stays at var0 below the level
    exp0 = _spec(var0_photon=0.0)
    np.testing.assert_allclose(
        model_variance(exp0, np.full((8, 8), 0.3 * LEVEL)), exp0.var0
    )
    # and is the same as before above it
    mu = np.full((8, 8), 4.0 * LEVEL)
    np.testing.assert_allclose(model_variance(exp0, mu), model_variance(exp, mu))


def test_monotone_and_continuous_at_the_level() -> None:
    exp = _spec(model_err_frac=0.015)
    mu = np.linspace(-0.1, 2.0, 4001)
    v = model_variance(_spec(shape=mu.shape, model_err_frac=0.015), mu)
    assert np.all(np.diff(v) >= -1e-18)
    eps = 1e-9
    lo = model_variance(exp, np.full((8, 8), LEVEL - eps))
    hi = model_variance(exp, np.full((8, 8), LEVEL + eps))
    np.testing.assert_allclose(lo, hi, rtol=1e-6)


def test_model_error_acts_on_the_mean_above_the_level() -> None:
    f = 0.015
    exp = _spec(model_err_frac=f)
    np.testing.assert_allclose(model_variance(exp, np.full((8, 8), LEVEL)), exp.var0)
    d = 2.0
    got = model_variance(exp, np.full((8, 8), LEVEL + d))
    np.testing.assert_allclose(got, exp.var0 + ALPHA * d + (f * d) ** 2, rtol=1e-12)


def test_pure_sky_noise_has_unit_reduced_chi2() -> None:
    """The degenerate case: an exposure of sky alone. The law must give reduced chi-square 1."""
    rng = np.random.default_rng(11)
    shape = (256, 256)
    v_true = V_READ + ALPHA * LEVEL
    y = LEVEL + rng.normal(0.0, np.sqrt(v_true), size=shape)
    exp = _spec(shape=shape, y=y, var0=np.full(shape, v_true))
    mu = np.full(shape, LEVEL)
    V, _, w_eff = _compute_effective_weights(exp, mu)
    chi2 = float(np.mean((y - mu) ** 2 / V))
    n = y.size
    assert abs(chi2 - 1.0) < 4.0 * np.sqrt(2.0 / n)
    np.testing.assert_allclose(w_eff, 1.0 / v_true, rtol=1e-12)
    # what the law gave before: gain_inv * mu on top of a var0 that holds the sky
    old = v_true + ALPHA * LEVEL
    assert abs(float(np.mean((y - mu) ** 2 / old)) - 1.0) > 0.3


def _pipeline_arrays(rng: np.random.Generator, shape=(256, 256)):
    """Simulated calibrated exposure: sky level, 60 bright compact sources, pipeline variances."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
    truth = np.full(shape, LEVEL)
    for _ in range(60):
        cx, cy = rng.uniform(8, shape[1] - 8), rng.uniform(8, shape[0] - 8)
        truth += rng.uniform(2.0, 40.0) * np.exp(
            -0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / 1.3**2
        )
    v_read = np.full(shape, V_READ) * rng.uniform(0.8, 1.25, size=shape)
    v_pois = ALPHA * truth
    y = truth + rng.normal(size=shape) * np.sqrt(v_read + v_pois)
    return y, truth, v_read, v_pois


def test_loader_estimate_matches_the_pipeline_variance() -> None:
    """The seam where the fault was: loader estimate + law against the pipeline's own variance."""
    from space_loaders import _estimate_model_only_variance

    rng = np.random.default_rng(5)
    y, truth, v_read, v_pois = _pipeline_arrays(rng)
    err = np.sqrt(v_read + v_pois)
    mask = np.ones(y.shape, dtype=bool)
    sky = truth < 1.01 * LEVEL
    bright = truth > 20.0 * LEVEL

    # with the read-noise and photon-noise extensions (JWST)
    var0, g, level, photon = _estimate_model_only_variance(
        y, err, mask, var_rnoise_raw=v_read, var_poisson_raw=v_pois
    )
    exp = _spec(
        shape=y.shape, var0=var0, gain_inv=g, var0_level=level, var0_photon=photon
    )
    ratio = model_variance(exp, truth) / err**2
    assert abs(level - LEVEL) < 0.01 * LEVEL
    assert abs(g - ALPHA) < 0.02 * ALPHA
    assert abs(float(np.median(ratio[sky])) - 1.0) < 0.01
    assert abs(float(np.median(ratio[bright])) - 1.0) < 0.03
    # the old law on the same estimate: about (v_r + 2 P) / (v_r + P) in empty sky
    old = var0 + g * np.maximum(truth, 0.0)
    assert float(np.median((old / err**2)[sky])) > 1.8

    # with the total error only (HST and others): var0 is a scalar at the sky level
    var0, g, level, photon = _estimate_model_only_variance(y, err, mask)
    exp = _spec(
        shape=y.shape, var0=var0, gain_inv=g, var0_level=level, var0_photon=photon
    )
    ratio = model_variance(exp, truth) / err**2
    assert photon == 0.0
    assert abs(float(np.median(ratio[sky])) - 1.0) < 0.05
    assert abs(float(np.median(ratio[bright])) - 1.0) < 0.05


def test_every_copy_of_an_exposure_keeps_the_anchor() -> None:
    """A copy written field by field that drops `var0_level` silently returns to the old law."""
    pat = re.compile(r"gain_inv=(e|exp)\.gain_inv,")
    checked = 0
    for path in sorted(_ROOT.rglob("*.py")):
        if path.name.startswith("test_") or "__pycache__" in path.parts:
            continue
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            m = pat.search(line)
            if not m:
                continue
            checked += 1
            block = "\n".join(lines[i : i + 6])
            who = m.group(1)
            assert f"var0_level={who}.var0_level" in block, f"{path.name}:{i + 1}"
            assert f"var0_photon={who}.var0_photon" in block, f"{path.name}:{i + 1}"
    assert checked >= 5

    from run_test2_detector import _clone_exposures

    src = _spec()
    (clone,) = _clone_exposures([src])
    assert clone.var0_level == src.var0_level and clone.var0_photon == src.var0_photon
