"""Coarse registration between visits, and the header cards that carry a visit and a known shift.

Exposures of several visits (or instruments) start at header positions that differ by the telescope's pointing error, up to arcseconds.
The tests check that one visit can be the reference the others are registered against, that a known shift is read from its cards, and
that an exposure the registration cannot place stops the fit instead of staying in it at a wrong position.
"""

import dataclasses

import pytest
import torch

from torchsky.map.exposure_fit._config import _INTERNAL_SETTINGS
from torchsky.map.exposure_fit._observations import observations_to_exposures
from torchsky.map.exposure_fit._skyfit import _fit_exposures

from _exposure_fit_common import TINY_INTERNAL, tiny_config, tiny_field, to_observation


def _observations(inst_name):
    return [to_observation(e) for e in tiny_field() if e.inst_name == inst_name]


def test_one_visit_can_be_the_registration_reference():
    """One instrument alone, two visits 0.2 arcsec apart: the visit with fewer training exposures is registered against the other."""
    torch.set_num_threads(1)
    settings = {**_INTERNAL_SETTINGS, **TINY_INTERNAL}
    obs = _observations("A")
    for k, o in enumerate(obs):
        o.header["TSVISIT"] = "second" if k % 5 in (3, 4) else "first"
    exps, box_half = observations_to_exposures(obs, n_lambda=settings["n_lambda"])
    assert {e.extra["visit_key"] for e in exps} == {"first", "second"}
    moved = [
        dataclasses.replace(e, X=e.X + 0.2, Y=e.Y - 0.1)
        if e.extra["visit_key"] == "second"
        else e
        for e in exps
    ]
    logs = []
    fit = _fit_exposures(
        moved,
        tiny_config(2),
        internal={
            **TINY_INTERNAL,
            "coarse_reg": "xcorr",
            "coarse_reg_reference": "visit",
            "coarse_reg_radius": 0.6,
        },
        sky_half_extent=box_half - settings["data_margin"] + settings["sky_margin"],
        log=logs.append,
    )
    rec = fit.report["registration_prepass"]["coarse"]["exposures"]
    second = [e.name for e in moved if e.extra["visit_key"] == "second"]
    assert set(rec) == set(second)
    ok = [rec[n] for n in second if rec[n]["ok"]]
    assert len(ok) >= len(second) - 1, "\n".join(logs[:20])
    for r in ok:  # within one detector pixel (0.10 arcsec)
        assert abs(r["tX"] + 0.2) < 0.1 and abs(r["tY"] - 0.1) < 0.1, r


def test_a_known_shift_card_becomes_the_starting_shift():
    obs = _observations("B")[:2]
    obs[0].header["TSSHIFTX"], obs[0].header["TSSHIFTY"] = -0.24, 0.12
    exps, _ = observations_to_exposures(obs, n_lambda=_INTERNAL_SETTINGS["n_lambda"])
    assert exps[0].shift0 == (-0.24, 0.12) and exps[1].shift0 == (0.0, 0.0)


def _reg(name, visit, ok, t=(0.0, 0.0), reason=None):
    return {
        "name": name,
        "visit": visit,
        "ok": ok,
        "tX": t[0],
        "tY": t[1],
        "reason": reason,
        "peak": 0.5,
        "ratio": 1.2,
    }


def test_an_exposure_the_registration_refused_stops_the_fit():
    """A training exposure left at a wrong position puts every source on the sky twice, so by default a refusal is an error."""
    from torchsky.map.exposure_fit._register import settle_refused

    found = [_reg("a", "v1", True, (0.2, -0.1)), _reg("b", "v1", True, (0.4, -0.3))]
    assert settle_refused(found, "error", 1.0, log=lambda m: None) == {}
    weak = _reg("c", "v1", False, reason="ambiguous (second-peak ratio)")
    with pytest.raises(ValueError, match="could not place 1 exposure"):
        settle_refused([*found, weak], "error", 1.0, log=lambda m: None)
    # 'visit': the median shift of the accepted exposures of the same visit
    taken = settle_refused([*found, weak], "visit", 1.0, log=lambda m: None)
    assert taken == {"c": (pytest.approx(0.3), pytest.approx(-0.2))}
    # ... but never for a peak at the search boundary (the shift is outside the radius), nor for a visit with nothing accepted
    far = _reg("d", "v1", False, reason="peak at the search boundary")
    with pytest.raises(ValueError, match="widen coarse_reg_radius"):
        settle_refused([*found, far], "visit", 1.0, log=lambda m: None)
    alone = _reg("e", "v2", False, reason="low peak")
    with pytest.raises(ValueError, match="could not place"):
        settle_refused([*found, alone], "visit", 1.0, log=lambda m: None)
    # 'keep': the earlier behaviour, nothing moved and no error
    assert settle_refused([*found, far, alone], "keep", 1.0, log=lambda m: None) == {}
    with pytest.raises(ValueError, match="coarse_reg_refused"):
        settle_refused(found, "drop", 1.0, log=lambda m: None)
