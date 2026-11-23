"""The experimental module of the exposure fit: wrappers of private functions, item compression, response summary, private settings.

The wrappers must give exactly what the private functions give; the compression must be exact at full rank and must keep each item's total
flux; the summary must hold finite numbers for every (instrument, filter) that has exposures; the settings override must reject an unknown
name and restore the previous settings on exit.
"""

import math

import pytest
import torch

from torchsky.map.exposure_fit import _config, _skyfit
from torchsky.map.exposure_fit import experimental as exp
from torchsky.map.exposure_fit._config import _INTERNAL_SETTINGS
from torchsky.map.exposure_fit._observations import observations_to_exposures
from torchsky.map.exposure_fit._skyfit import (
    _fit_exposures,
    _fit_response_to_sky,
    _fit_sky_with_kernel_start,
)

from _exposure_fit_common import (
    DEC0,
    RA0,
    TINY_INTERNAL,
    cached_fit,
    tiny_config,
    tiny_field,
    to_observation,
)


def _same_fit(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    assert [r[2] for r in a.report["loss_log"]] == [r[2] for r in b.report["loss_log"]]


def test_the_module_is_not_reexported_by_the_package():
    import torchsky.map.exposure_fit as pkg

    for name in exp.__all__:
        assert not hasattr(pkg, name), name
        assert name not in pkg.__all__


def test_the_response_wrapper_gives_what_the_private_function_gives():
    torch.set_num_threads(1)
    by = {
        n: [to_observation(e) for e in tiny_field() if e.inst_name == n] for n in "AB"
    }
    settings = {**_INTERNAL_SETTINGS, **TINY_INTERNAL}
    exps, box_half = observations_to_exposures(by["A"], n_lambda=settings["n_lambda"])
    sky_fit = _fit_exposures(
        exps,
        tiny_config(4),
        internal=TINY_INTERNAL,
        sky_half_extent=box_half - settings["data_margin"] + settings["sky_margin"],
        box_centre=(RA0, DEC0),
    )
    args = (by["B"], tiny_config(3), sky_fit)
    private = _fit_response_to_sky(*args, internal=TINY_INTERNAL)
    public = exp.fit_response_to_sky(*args, internal=TINY_INTERNAL)
    _same_fit(private, public)


def test_the_kernel_start_wrapper_gives_what_the_private_function_gives():
    torch.set_num_threads(1)
    obs = [to_observation(e) for e in tiny_field()]
    n = 21
    g = (torch.arange(n) - (n - 1) / 2) * 0.25
    stamp = torch.exp(-0.5 * (g[:, None] ** 2 + g[None] ** 2) / 0.8**2) + 1e-6
    ks = {("NIRCAM", "A1"): (stamp, 0.25)}
    internal = {**TINY_INTERNAL, "warm_kernel_steps": 20}
    private = _fit_sky_with_kernel_start(obs, tiny_config(2), ks, internal=internal)
    public = exp.fit_sky_with_kernel_start(obs, tiny_config(2), ks, internal=internal)
    _same_fit(private, public)


@pytest.fixture()
def sky_and_bands():
    """The sky of the cached tiny fit and its band response; the items are restored after the test."""
    torch.set_num_threads(1)
    _, fit = cached_fit()
    sky, phi = fit.operator.sky, fit.operator.Phi_band
    keep = {k: getattr(sky, k).data.clone() for k in ("lc", "lw")}
    yield sky, phi
    for k, t in keep.items():
        getattr(sky, k).data.copy_(t)
    sky._mut += 1
    sky._cache = None


def test_principal_directions_at_full_rank_reproduce_the_coefficients(sky_and_bands):
    sky, phi = sky_and_bands
    lc0, lw0 = sky.lc.data.clone(), sky.lw.data.clone()
    K = lc0.shape[2]
    lines = []
    rec, z = exp.compress_items(sky, phi, "pca", K, 0, log=lines.append)
    assert torch.allclose(sky.lc.data, lc0, atol=1e-4)
    assert torch.equal(sky.lw.data, lw0)  # "pca" keeps the widths
    assert rec["unexplained_weighted_variance"] < 1e-10
    assert z.shape == (lc0.shape[1], K) and z.dtype == torch.float32
    assert len(lines) == 1 and lines[0].startswith(f"latents pca:{K}")


def test_one_principal_direction_does_not_and_keeps_each_items_total_flux(
    sky_and_bands,
):
    sky, phi = sky_and_bands
    lc0 = sky.lc.data.clone()
    amp0 = torch.logsumexp(lc0[0].double(), 1)
    rec, z = exp.compress_items(sky, phi, "pca", 1, 0)
    assert (sky.lc.data - lc0).abs().max() > 1e-3
    assert rec["unexplained_weighted_variance"] > 1e-6
    assert rec["numbers_per_item"] == 4 + 1 + 2
    assert z.shape[1] == 1
    amp1 = torch.logsumexp(sky.lc.data[0].double(), 1)
    assert torch.allclose(amp1, amp0, atol=1e-4)
    assert all(math.isfinite(v) for v in rec["rms_log_band_flux_error"])


def test_compression_refuses_what_it_cannot_do(sky_and_bands):
    sky, phi = sky_and_bands
    lc0 = sky.lc.data.clone()
    with pytest.raises(ValueError, match="kind"):
        exp.compress_items(sky, phi, "nope", 1, 0)
    with pytest.raises(ValueError, match="between"):
        exp.compress_items(sky, phi, "pca", 0, 0)
    assert torch.equal(sky.lc.data, lc0)


def test_the_summary_has_one_finite_entry_per_instrument_and_filter():
    exps, fit = cached_fit()
    summary = exp.response_summary(fit)
    pairs = {f"{e.inst_name}/{e.bandpass.name}" for e in exps}
    assert set(summary) == pairs and len(summary) == 3
    for entry in summary.values():
        assert set(entry) == {
            "mean_log_throughput",
            "flux_factor",
            "kernel_r50_arcsec",
            "kernel_core_rms_arcsec",
        }
        assert all(math.isfinite(v) for v in entry.values())
        assert entry["flux_factor"] == pytest.approx(
            math.exp(entry["mean_log_throughput"])
        )
        assert 0 < entry["kernel_r50_arcsec"] <= 0.5
        assert 0 < entry["kernel_core_rms_arcsec"] <= 0.15


def test_the_settings_override_rejects_an_unknown_name_and_restores_on_exit():
    before_c, before_s = _config._INTERNAL_SETTINGS, _skyfit._INTERNAL_SETTINGS
    old = before_c["n_lambda"]
    with pytest.raises(ValueError, match="no_such_setting"):
        with exp.internal_settings({"n_lambda": old + 1, "no_such_setting": 1}):
            pass
    assert _config._INTERNAL_SETTINGS is before_c  # nothing was changed
    with exp.internal_settings({"n_lambda": old + 1}):
        assert _config._INTERNAL_SETTINGS["n_lambda"] == old + 1
        assert _skyfit._INTERNAL_SETTINGS["n_lambda"] == old + 1
        assert _config._namespace(tiny_config()).n_lambda == old + 1
    assert _config._INTERNAL_SETTINGS is before_c
    assert _skyfit._INTERNAL_SETTINGS is before_s
    with pytest.raises(RuntimeError, match="boom"):
        with exp.internal_settings({"n_lambda": old + 2}):
            raise RuntimeError("boom")
    assert _config._INTERNAL_SETTINGS["n_lambda"] == old
    with exp.internal_settings(None):
        assert dict(_config._INTERNAL_SETTINGS) == dict(before_c)
