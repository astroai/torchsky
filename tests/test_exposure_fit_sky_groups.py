"""Sky groups (internal setting ``sky_groups``, off by default): every instrument but the reference may move an item and scale its flux.

The joint JWST + HST fits of SMACS predicted both instruments worse than the single-instrument fits. A static sky shared by every
instrument has to compromise wherever the instruments disagree (a star that moved between epochs, a flux that changed, a calibration one of
them gets wrong). With groups the shared items are the reference instrument's; another instrument sees item n moved by ``dpos[g, n]``
and scaled by ``exp(dlf[g, n])``, each component under a Cauchy prior, so departures that the data demand are cheap and many small ones
are not. These checks are fast: the item-sky reads, the prior, the render of each instrument's patches from its own view, a short fit,
and a save and load.
"""

import math

import torch

from _exposure_fit_common import TINY_INTERNAL, tiny_config, tiny_field
from torchsky.map.exposure_fit import SkyFit
from torchsky.map.exposure_fit._config import _INTERNAL_SETTINGS
from torchsky.map.exposure_fit._items import ItemSky
from torchsky.map.exposure_fit._skyfit import _fit_exposures

DT = torch.float64


def _skies(n=41, n_items=6, seed=0):
    """A sky with two groups and a one-group twin holding the same shared items."""
    g = torch.Generator().manual_seed(seed)
    two = ItemSky(
        torch.zeros(1, n, n, dtype=DT), 0.04, None, n_items, n_levels=1, n_groups=2
    )
    one = ItemSky(torch.zeros(1, n, n, dtype=DT), 0.04, None, n_items, n_levels=1)
    with torch.no_grad():
        for s in (two, one):
            s.pos[0] = (
                (torch.rand(n_items, 2, generator=g, dtype=DT) - 0.5) * 0.8
                if s is two
                else two.pos[0]
            )
            s.lw[0] = math.log(0.05) if s is two else two.lw[0]
            s.ang[0] = 0.3
            s.lc[0] = 0.0
        two.dpos[1] = (torch.rand(n_items, 2, generator=g, dtype=DT) - 0.5) * 0.1
        two.dlf[1] = (torch.rand(n_items, generator=g, dtype=DT) - 0.5) * 0.4
    two.mark_modified()
    one.mark_modified()
    return two, one


def _fit(groups, steps=4):
    torch.set_num_threads(1)
    internal = (
        {**TINY_INTERNAL, "sky_groups": "instrument"} if groups else TINY_INTERNAL
    )
    return _fit_exposures(
        tiny_field(), tiny_config(steps), internal=internal, sky_half_extent=1.8
    )


def test_off_by_default_and_nothing_is_made():
    assert _INTERNAL_SETTINGS["sky_groups"] == "off"
    sky = ItemSky(torch.zeros(1, 21, 21, dtype=DT), 0.04, None, 4, n_levels=1)
    assert sky.n_groups == 1 and not hasattr(sky, "dpos")
    assert float(sky.group_prior(0.005, 0.02)) == 0.0
    sf = _fit(False, steps=2)
    assert not any(
        k.startswith("sky.dpos") or k.startswith("sky.dlf")
        for k in sf.operator.state_dict()
    )
    assert "sky_group_departures" not in sf.report


def test_group_zero_is_the_shared_sky_and_a_group_moves_and_scales_items():
    two, one = _skies()
    with torch.no_grad():
        torch.testing.assert_close(two.raster(0), one.raster(0), rtol=0, atol=0)
        two.group = 1
        moved = two.raster(0)
        two.group = 0
        one.pos[0] += two.dpos[1]
        one.lc[0] += two.dlf[1][:, None]
        one.mark_modified()
        torch.testing.assert_close(moved, one.raster(0), rtol=1e-12, atol=1e-14)
        # the cache follows the group: reading group 0 again gives the shared sky, not group 1's
        assert not torch.equal(two.coeffs(), moved)


def test_group_prior_is_cauchy_on_every_departure_component():
    two, _ = _skies()
    with torch.no_grad():
        dp, df = two.dpos[1], two.dlf[1]
        want = (
            torch.log1p((dp / 0.005) ** 2).sum() + torch.log1p((df / 0.02) ** 2).sum()
        )
        torch.testing.assert_close(two.group_prior(0.005, 0.02), want)
        two.dpos.zero_()
        two.dlf.zero_()
    assert float(two.group_prior(0.005, 0.02).detach()) == 0.0
    names = [
        g["name"]
        for g in two.opt_groups(
            type(
                "C",
                (),
                {
                    "item_lr_pos": 1.0,
                    "item_lr_width": 1.0,
                    "item_lr_angle": 1.0,
                    "item_lr_coef": 1.0,
                },
            )()
        )
    ]
    assert "dpos" in names and "dlf" in names


def test_each_instrument_is_rendered_from_its_own_view():
    sf = _fit(True, steps=2)
    op = sf.operator
    exps = tiny_field()
    assert op.sky.n_groups == 2

    @torch.no_grad()
    def signal():
        P = {
            k: (v.detach() if torch.is_tensor(v) else v)
            for k, v in op.prepare().items()
        }
        out = {}
        for e in exps:
            sl = e.patches[0]
            out[e.eid] = op.render_batch([(e.eid, e.pix(sl))], P)[0]["S"].clone()
        return out

    with torch.no_grad():
        op.sky.dlf[1] = 0.0
    op.sky.mark_modified()
    before = signal()
    with torch.no_grad():
        op.sky.dlf[1] = math.log(2.0)
    op.sky.mark_modified()
    after = signal()
    with torch.no_grad():
        op.sky.dlf[1] = 0.0
    op.sky.mark_modified()
    ref = int(op.cfg.gauge_ref_inst)
    for e in exps:
        ratio = after[e.eid] / before[e.eid].where(
            before[e.eid].abs() > 1e-9, torch.ones_like(before[e.eid])
        )
        mask = before[e.eid].abs() > 1e-6 * before[e.eid].abs().max()
        want = 1.0 if int(e.inst) == ref else 2.0
        torch.testing.assert_close(
            ratio[mask], torch.full_like(ratio[mask], want), rtol=1e-4, atol=1e-6
        )
    assert op.sky.group == 0  # put back after every render


def test_a_fit_with_groups_reports_departures_and_round_trips(tmp_path):
    sf = _fit(True, steps=4)
    rep = sf.report["sky_group_departures"]
    assert set(rep) == {1} or set(rep) == {"1"}
    row = rep[1] if 1 in rep else rep["1"]
    assert all(math.isfinite(float(v)) for v in row.values())
    losses = [r[2] for r in sf.report["loss_log"]]
    assert losses and all(math.isfinite(v) for v in losses)
    sf.save(tmp_path / "fit")
    lf = SkyFit.load(tmp_path / "fit")
    assert lf.operator.sky.n_groups == 2
    torch.testing.assert_close(lf.operator.sky.dpos, sf.operator.sky.dpos)
    torch.testing.assert_close(lf.operator.sky.dlf, sf.operator.sky.dlf)
