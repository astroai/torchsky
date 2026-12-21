"""Several sky boxes under one response (fit_sky with observations cut for several boxes; the prototype's tiles, F32-F36).

A field larger than one box is fitted as several boxes: one item sky per box, one response, one row of per-exposure terms per exposure
(its cuts in different boxes share it), each cut in the frame of its own box, placed in the field by the box offset c0. These checks use
the tiny two-instrument field cut by the half planes X < 0 and X >= 0 into two boxes centred at X = -0.4 and +0.4 arcsec: the conversion
(boxes, ids, offsets, frames), the frame algebra of the per-exposure affine, a short fit through the public path, prediction from the
right box, and a save and load.
"""

import copy
import math
from functools import lru_cache
from types import MappingProxyType

import pytest
import torch

from _exposure_fit_common import (
    DEC0,
    RA0,
    TINY_INTERNAL,
    tiny_config,
    tiny_field,
    to_observation,
)
from torchsky.map.exposure_fit import SkyFit, predict_exposure
from torchsky.map.exposure_fit._observations import (
    box_centres,
    box_offsets,
    observations_to_exposures,
)

HALF_X = 0.4  # box centres at X = -0.4 (box 0) and X = +0.4 arcsec (box 1), Y = 0


def _radec(x_west, y_north):
    """RA, Dec [deg] of the point (X west, Y north) [arcsec] of the tangent plane at (RA0, DEC0) (inverse gnomonic)."""
    xi, eta = -math.radians(x_west / 3600.0), math.radians(y_north / 3600.0)
    a0, d0 = math.radians(RA0), math.radians(DEC0)
    rho = math.hypot(xi, eta)
    if rho == 0.0:
        return RA0, DEC0
    c = math.atan(rho)
    dec = math.asin(math.cos(c) * math.sin(d0) + eta * math.sin(c) * math.cos(d0) / rho)
    ra = a0 + math.atan2(
        xi * math.sin(c),
        rho * math.cos(d0) * math.cos(c) - eta * math.sin(d0) * math.sin(c),
    )
    return math.degrees(ra), math.degrees(dec)


CENTRES = [_radec(-HALF_X, 0.0), _radec(HALF_X, 0.0)]


def two_box_observations(seed=0):
    """Every exposure of the tiny field cut for two boxes: the pixels with X < 0 for box 0 and X >= 0 for box 1 (a cut with fewer than
    16 such pixels is dropped, as the loader drops cuts that miss a box)."""
    out = []
    for e in tiny_field(seed):
        for k, inside in enumerate((e.X < 0, e.X >= 0)):
            o = to_observation(e)
            o.mask = o.mask & inside
            if int(o.mask.sum()) < 16:
                continue
            o.header["TSBOXRA"], o.header["TSBOXDE"] = CENTRES[k]
            out.append(o)
    return out


def _patched_fit(obs, steps, **internal):
    from torchsky.map.exposure_fit import _config as cfgmod
    from torchsky.map.exposure_fit import _skyfit as skymod
    from torchsky.map.exposure_fit import fit_sky

    torch.set_num_threads(1)
    mp = pytest.MonkeyPatch()
    small = MappingProxyType({**cfgmod._INTERNAL_SETTINGS, **TINY_INTERNAL, **internal})
    mp.setattr(cfgmod, "_INTERNAL_SETTINGS", small)
    mp.setattr(skymod, "_INTERNAL_SETTINGS", small)
    try:
        return fit_sky(obs, tiny_config(steps))
    finally:
        mp.undo()


@lru_cache(maxsize=None)
def two_box_fit(steps=30):
    obs = two_box_observations()
    return obs, _patched_fit(obs, steps)


def test_boxes_ids_offsets_and_frames():
    obs = two_box_observations()
    recs, half = observations_to_exposures(obs, n_lambda=3)
    assert half == 0.8 and box_centres(obs) == CENTRES
    c0 = box_offsets(CENTRES)
    assert c0[0] == pytest.approx((-HALF_X, 0.0), abs=1e-9)
    assert c0[1] == pytest.approx((HALF_X, 0.0), abs=1e-9)
    names = list(dict.fromkeys(o.header["TSNAME"] for o in obs))
    assert {r.tile for r in recs} == {0, 1}
    for i, (o, r) in enumerate(zip(obs, recs)):
        assert r.cid == i and r.eid == names.index(o.header["TSNAME"])
        assert r.tile == CENTRES.index((o.header["TSBOXRA"], o.header["TSBOXDE"]))
        assert r.c0 == c0[r.tile]
    # a cut's positions are in its own box's frame: plus the box offset they are the field positions of the exposure
    field = {e.name: e for e in tiny_field()}
    for r in recs:
        e = field[r.name]
        v = r.valid
        assert float((r.X[v] + r.c0[0] - e.X[v]).abs().max()) < 1e-5
        assert float((r.Y[v] + r.c0[1] - e.Y[v]).abs().max()) < 1e-5
    # cuts of one exposure share its id: there are fewer exposures than cuts, and every exposure keeps one name
    assert len({r.eid for r in recs}) == len(names) < len(recs)


def test_cuts_of_one_exposure_must_agree():
    obs = two_box_observations()
    dup = to_observation(tiny_field()[0])
    dup.header["TSBOXRA"], dup.header["TSBOXDE"] = (
        obs[0].header["TSBOXRA"],
        obs[0].header["TSBOXDE"],
    )
    with pytest.raises(ValueError, match="share the name .* in sky box 0"):
        observations_to_exposures([obs[0], dup, obs[-1]], n_lambda=3)
    name = obs[0].header["TSNAME"]
    other = next(o for o in obs[1:] if o.header["TSNAME"] == name)
    other.header["TSSPLIT"] = "held" if obs[0].header["TSSPLIT"] == "train" else "train"
    with pytest.raises(ValueError, match="differ in split"):
        observations_to_exposures(obs, n_lambda=3)


def test_affine_acts_in_the_field_frame():
    """Omega = x + M (x + c0 - r_e) + t in a box's frame is the one-box map in the field frame, moved by -c0: one (M_e, t_e) per exposure
    serves all its cuts."""
    from _exposure_fit_common import cached_fit

    exps, fit = cached_fit()
    op = fit.operator
    e = 0
    keep_affine, keep_ref = op.affine.detach().clone(), op.aff_ref
    try:
        with torch.no_grad():
            op.affine[e] = (
                torch.tensor([0.01, -0.02, 0.015, 0.005, 0.03, -0.01]) / op.aff_scale
            )
            P = {
                k: (v.detach() if torch.is_tensor(v) else v)
                for k, v in op.prepare().items()
            }
            X, Y = exps[e].X.reshape(-1)[:50], exps[e].Y.reshape(-1)[:50]
            xi = torch.zeros(50, 2)
            c0 = (0.36, -0.24)
            r = torch.tensor([0.1, 0.2])
            one = op.positions(e, X, Y, xi, P)
            op.aff_ref = torch.zeros(op.E, 2)
            op.aff_ref[e] = r
            box = op.positions(e, X - c0[0], Y - c0[1], xi, P, c0=c0)
            # about r instead of the box centre: the one-box map moves by -M r, and the box frame by -c0
            M = (op.affine[e] * op.aff_scale)[:4].view(2, 2)
            want = one - torch.tensor(c0) - (M @ r)
    finally:
        with torch.no_grad():
            op.affine.copy_(keep_affine)
        op.aff_ref = keep_ref
    torch.testing.assert_close(box, want, rtol=0, atol=2e-6)


def test_two_box_fit_has_a_sky_per_box_and_one_row_per_exposure():
    obs, fit = two_box_fit()
    names = list(dict.fromkeys(o.header["TSNAME"] for o in obs))
    assert fit.exposure_names == names
    op = fit.operator
    assert op.E == len(names) and op.affine.shape[0] == len(names)
    assert (
        len(fit.skies) == 2
        and fit.skies[0] is not fit.skies[1]
        and fit.sky is fit.skies[0]
    )
    assert op.sky is fit.skies[0]  # the operator's sky after the fit is the first box's
    assert [b["centre_deg"] for b in fit.boxes] == [tuple(c) for c in CENTRES]
    assert fit.boxes[1]["offset_arcsec"] == pytest.approx((HALF_X, 0.0), abs=1e-9)
    tiles = fit.report["tiles"]
    assert tiles["tiles"] == [0, 1] and all(
        tiles["stats"][k]["steps"] > 0 for k in ("0", "1")
    )
    with torch.no_grad():
        a, b = fit.skies[0].coeffs(), fit.skies[1].coeffs()
    assert not torch.equal(a, b)
    # the operator's meta gives each exposure the centroid of all its cuts in the field frame
    assert len(op.meta["aff_ref"]) == len(names)
    with pytest.raises(NotImplementedError, match="several sky boxes"):
        fit.product("all", observations=obs)


def test_prediction_reads_the_sky_of_the_observation_s_box():
    obs, fit = two_box_fit()
    held = [o for o in obs if o.header["TSSPLIT"] == "held"]
    by_box = {}
    for o in held:
        by_box.setdefault(
            CENTRES.index((o.header["TSBOXRA"], o.header["TSBOXDE"])), []
        ).append(o)
    assert set(by_box) == {0, 1}
    for k, os_ in by_box.items():
        o = max(os_, key=lambda o: int(o.mask.sum()))
        p = predict_exposure(fit, o)
        assert p.model.shape == o.image.shape and math.isfinite(p.chi2["chi2"])
        # brighten one box's items at a time: only the observation's own box changes its prediction
        for j, s in enumerate(fit.skies):
            keep = s.lc.detach().clone()
            try:
                with torch.no_grad():
                    s.lc += math.log(2.0)
                q = predict_exposure(fit, o)
            finally:
                with torch.no_grad():
                    s.lc.copy_(keep)
            same = torch.equal(torch.nan_to_num(q.model), torch.nan_to_num(p.model))
            assert same == (j != k)
    assert fit.operator.sky is fit.skies[0]  # prediction puts the first box's sky back
    bad = copy.copy(held[0])
    bad.header = {**held[0].header, "TSBOXRA": 0.0}
    with pytest.raises(ValueError, match="none of the fit's boxes"):
        predict_exposure(fit, bad)


def test_save_and_load_keep_every_box(tmp_path):
    obs, fit = two_box_fit()
    o = max(
        (o for o in obs if o.header["TSSPLIT"] == "held"),
        key=lambda o: int(o.mask.sum()),
    )
    before = predict_exposure(fit, o)
    fit.save(tmp_path / "fit")
    back = SkyFit.load(tmp_path / "fit")
    assert len(back.skies) == 2 and back.boxes == fit.boxes
    for s, t in zip(fit.skies, back.skies):
        for (n, a), (m, b) in zip(s.state_dict().items(), t.state_dict().items()):
            assert n == m and torch.equal(a.cpu(), b.cpu())
    after = predict_exposure(back, o)
    torch.testing.assert_close(
        after.model, before.model, rtol=0, atol=0, equal_nan=True
    )


def test_motion_reference_time_is_shared_by_every_box():
    obs = two_box_observations()
    for o in obs:
        o.header["TSMJD"] = 59780.0 + (0.0 if o.header["TSINST"] == "NIRCAM" else 800.0)
    fit = _patched_fit(obs, 4, sky_motion="on")
    t0 = {s.motion_t0 for s in fit.skies}
    assert t0 == {59780.0}
    assert set(fit.report["sky_motion"]) == {"0", "1"}


def test_a_box_without_training_cuts_is_refused():
    from torchsky.map.exposure_fit._skyfit import _prepare

    recs, _ = observations_to_exposures(two_box_observations(), n_lambda=3)
    for r in recs:
        if r.tile == 1:
            r.split = "held"
    with pytest.raises(ValueError, match="sky box 1 has no training cut"):
        _prepare(recs, torch.device("cpu"), spatial_psf=False)
    recs[1].eid = recs[0].eid
    recs[1].tile = recs[0].tile
    with pytest.raises(ValueError, match="two cuts for the same box"):
        _prepare(recs, torch.device("cpu"), spatial_psf=False)


def test_pixels_kept_on_the_host_give_the_same_fit():
    """The memory path for many boxes on a GPU (pixels on the host, moved per box, evicted when over gpu_resident_gb) changes where the
    pixels are, not the fit: with every box evicted at each change of box, the fit and its predictions equal the all-resident ones."""
    obs = two_box_observations()
    a = _patched_fit(obs, 12, host_pixels="off")
    b = _patched_fit(obs, 12, host_pixels="on", gpu_resident_gb=1e-9)
    assert (
        b.report["tiles"]["stats"]["1"]["loads"] > 1
    )  # box 1 was evicted and loaded again
    for s, t in zip(a.skies, b.skies):
        for (n, x), (m, y) in zip(s.state_dict().items(), t.state_dict().items()):
            assert n == m and torch.equal(x, y), n
    torch.testing.assert_close(b.operator.affine, a.operator.affine, rtol=0, atol=0)
    o = max(
        (o for o in obs if o.header["TSSPLIT"] == "held"),
        key=lambda o: int(o.mask.sum()),
    )
    torch.testing.assert_close(
        predict_exposure(b, o).model,
        predict_exposure(a, o).model,
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    with pytest.raises(ValueError, match="host_pixels"):
        _patched_fit(obs, 1, host_pixels="sometimes")
