"""Item motion (internal setting ``sky_motion``, off by default): every item may move linearly in time.

The SMACS exposures span 2017 to 2026 (HST) and 2022 (JWST); one compact source moves by 4.9 mas per year, and with its neighbour it
holds half the chi-square of the bright HST sources. A static sky cannot follow it, and neither can one departure per instrument when an
instrument has several epochs. With motion, item n sits at ``pos[n] + mu[n] * t`` for an exposure at time t (years from the mean time
of the reference exposures), under a Cauchy prior per component. These checks are fast: the item-sky reads, the prior, the epochs and
reference time, the render of each exposure at its own time, a short fit with a save and load, and the exposure time read from headers.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from _exposure_fit_common import TINY_INTERNAL, tiny_config, tiny_field
from torchsky.map.exposure_fit import SkyFit
from torchsky.map.exposure_fit._config import _INTERNAL_SETTINGS
from torchsky.map.exposure_fit._items import ItemSky
from torchsky.map.exposure_fit._response import exposure_epochs
from torchsky.map.exposure_fit._skyfit import _fit_exposures
from torchsky.map.field.exposure_io import _mid_time_mjd

DT = torch.float64
T_JWST = 59780.0  # July 2022
YEAR = 365.25


def _skies(n=41, n_items=6, seed=0):
    """A sky with motion and a static twin holding the same items."""
    g = torch.Generator().manual_seed(seed)
    moving = ItemSky(
        torch.zeros(1, n, n, dtype=DT), 0.04, None, n_items, n_levels=1, motion=True
    )
    still = ItemSky(torch.zeros(1, n, n, dtype=DT), 0.04, None, n_items, n_levels=1)
    with torch.no_grad():
        moving.pos[0] = (torch.rand(n_items, 2, generator=g, dtype=DT) - 0.5) * 0.8
        moving.lw[0] = math.log(0.05)
        moving.ang[0] = 0.3
        moving.lc[0] = 0.0
        for name in ("pos", "lw", "ang", "lc"):
            getattr(still, name).copy_(getattr(moving, name))
        moving.mu.copy_((torch.rand(n_items, 2, generator=g, dtype=DT) - 0.5) * 0.02)
    moving.mark_modified()
    still.mark_modified()
    return moving, still


def _field_with_times(hst_years=(-5.0, 4.0)):
    """The tiny two-instrument field with exposure times: instrument A (the reference) at one epoch, B split over two epochs."""
    exps = tiny_field()
    nb = 0
    for e in exps:
        if int(e.inst) == 0:
            e.extra["mjd"] = T_JWST
        else:
            e.extra["mjd"] = T_JWST + hst_years[nb % len(hst_years)] * YEAR
            nb += 1
    return exps


def _fit(exps, steps=4):
    torch.set_num_threads(1)
    return _fit_exposures(
        exps,
        tiny_config(steps),
        internal={**TINY_INTERNAL, "sky_motion": "on"},
        sky_half_extent=1.8,
    )


def test_off_by_default_and_nothing_is_made():
    assert _INTERNAL_SETTINGS["sky_motion"] == "off"
    sky = ItemSky(torch.zeros(1, 21, 21, dtype=DT), 0.04, None, 4, n_levels=1)
    assert not sky.motion and not hasattr(sky, "mu")
    assert float(sky.motion_prior(0.001)) == 0.0
    meta = {"inst": [0, 1], "train": [True, True], "mjd": [0.0, 0.0]}
    assert exposure_epochs(meta, SimpleNamespace(gauge_ref_inst=0), sky) == [0.0, 0.0]


def test_an_item_read_at_a_time_sits_where_its_motion_takes_it():
    moving, still = _skies()
    with torch.no_grad():
        torch.testing.assert_close(moving.raster(0), still.raster(0), rtol=0, atol=0)
        moving.epoch_years = -5.0
        later = moving.raster(0)
        moving.epoch_years = 0.0
        still.pos[0] += -5.0 * moving.mu
        still.mark_modified()
        torch.testing.assert_close(later, still.raster(0), rtol=1e-12, atol=1e-14)
        # the cache follows the time: reading time 0 again gives the shared sky
        assert not torch.equal(moving.coeffs(), later)


def test_motion_prior_is_cauchy_and_its_step_follows_the_time_span():
    moving, _ = _skies()
    with torch.no_grad():
        want = torch.log1p((moving.mu / 0.001) ** 2).sum()
    torch.testing.assert_close(moving.motion_prior(0.001), want)
    cfg = SimpleNamespace(
        item_lr_pos=1.0, item_lr_width=1.0, item_lr_angle=1.0, item_lr_coef=1.0
    )
    moving.motion_span = 4.0
    lr = {g["name"]: g["lr"] for g in moving.opt_groups(cfg)}
    assert lr["mu"] == pytest.approx(lr["pos"] / 4.0)
    with torch.no_grad():
        moving.mu.zero_()
    assert float(moving.motion_prior(0.001).detach()) == 0.0


def test_epochs_share_a_mean_time_and_the_reference_sets_time_zero():
    sky = SimpleNamespace(motion=True, motion_t0=None, motion_span=1.0)
    mjd = [100.0, 101.0, 105.0, 109.0, 111.0, 500.0]
    meta = {"inst": [0, 0, 1, 1, 1, 1], "train": [True] * 6, "mjd": mjd}
    years = exposure_epochs(
        meta, SimpleNamespace(gauge_ref_inst=0, motion_epoch_days=10.0), sky
    )
    assert sky.motion_t0 == pytest.approx(
        100.5
    )  # the reference instrument's training exposures
    t = np.array(
        [103.75, 103.75, 103.75, 103.75, 111.0, 500.0]
    )  # within 10 days of 100; then 111; then 500
    np.testing.assert_allclose(years, (t - 100.5) / YEAR, rtol=0, atol=1e-12)
    assert sky.motion_span == pytest.approx(
        (500.0 - 100.5) / YEAR
    )  # the farthest time, at least a year
    # the reference time is kept: a later operator (new exposures) reads the same clock
    later = exposure_epochs(
        {"inst": [1], "train": [False], "mjd": [100.5 + 3 * YEAR]},
        SimpleNamespace(gauge_ref_inst=0, motion_epoch_days=10.0),
        sky,
    )
    assert later == [pytest.approx(3.0)] and sky.motion_t0 == pytest.approx(100.5)
    with pytest.raises(SystemExit, match="TSMJD"):
        exposure_epochs(
            {"inst": [0], "train": [True], "mjd": [0.0]},
            SimpleNamespace(gauge_ref_inst=0),
            SimpleNamespace(motion=True, motion_t0=None, motion_span=1.0),
        )


def test_each_exposure_is_rendered_at_its_own_time():
    exps = _field_with_times()
    sf = _fit(exps, steps=2)
    op = sf.operator
    assert op.sky.motion and op.sky.motion_t0 == pytest.approx(T_JWST)
    years = {e.eid: op.e_years_host[e.eid] for e in exps}
    assert {round(y, 6) for e, y in years.items() if int(exps[e].inst) == 0} == {0.0}
    assert {round(y, 3) for e, y in years.items() if int(exps[e].inst) == 1} == {
        -5.0,
        4.0,
    }

    @torch.no_grad()
    def signal():
        P = {
            k: (v.detach() if torch.is_tensor(v) else v)
            for k, v in op.prepare().items()
        }
        return {
            e.eid: op.render_batch([(e.eid, e.pix(e.patches[0]))], P)[0]["S"].clone()
            for e in exps
        }

    with torch.no_grad():
        op.sky.mu.zero_()
    op.sky.mark_modified()
    before = signal()
    with torch.no_grad():
        op.sky.mu[:, 0] = 0.05  # 50 mas per year west for every item
    op.sky.mark_modified()
    after = signal()
    for e in exps:
        if int(e.inst) == 0:  # at the reference time: unchanged
            torch.testing.assert_close(after[e.eid], before[e.eid], rtol=0, atol=0)
        else:  # 0.2 to 0.25 arcsec away: the patch sees another sky
            assert not torch.allclose(after[e.eid], before[e.eid], atol=1e-6)
    assert (
        op.sky.epoch_years == 0.0 and op.sky.group == 0
    )  # put back after every render


def test_motion_is_learned_only_from_exposures_away_from_the_reference_time():
    exps = _field_with_times()
    op = _fit(exps, steps=1).operator
    P = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in op.prepare().items()}
    grads = {}
    for inst in (0, 1):
        e = next(x for x in exps if int(x.inst) == inst)
        op.sky.mu.grad = None
        out = op.render_batch([(e.eid, e.pix(e.patches[0]))], P)[0]["S"]
        out.pow(2).sum().backward()
        g = op.sky.mu.grad
        grads[inst] = 0.0 if g is None else float(g.abs().sum())
    assert grads[0] == 0.0  # at the reference time the motion is not seen
    assert grads[1] > 0.0  # five or four years away it is


def test_a_fit_with_motion_reports_it_and_round_trips(tmp_path):
    sf = _fit(_field_with_times(), steps=4)
    rep = sf.report["sky_motion"]
    assert rep["t0_mjd"] == pytest.approx(T_JWST)
    assert all(math.isfinite(float(v)) for v in rep.values())
    losses = [r[2] for r in sf.report["loss_log"]]
    assert losses and all(math.isfinite(v) for v in losses)
    sf.save(tmp_path / "fit")
    lf = SkyFit.load(tmp_path / "fit")
    assert lf.operator.sky.motion
    assert lf.operator.sky.motion_t0 == pytest.approx(sf.operator.sky.motion_t0)
    torch.testing.assert_close(lf.operator.sky.mu, sf.operator.sky.mu)
    assert lf.operator.e_years_host == sf.operator.e_years_host


def test_motion_without_exposure_times_fails_closed():
    with pytest.raises(SystemExit, match="TSMJD"):
        _fit(tiny_field(), steps=1)


def test_mid_exposure_time_from_jwst_and_hst_cards():
    assert _mid_time_mjd({"EXPMID": 59780.5, "EXPSTART": 59780.0}, {}) == 59780.5
    assert _mid_time_mjd({"EXPSTART": 57800.0, "EXPEND": 57800.2}, {}) == pytest.approx(
        57800.1
    )
    assert _mid_time_mjd({}, {"EXPSTART": 57800.0}) == 57800.0
    assert _mid_time_mjd({"EXPSTART": "n/a"}, {}) is None
