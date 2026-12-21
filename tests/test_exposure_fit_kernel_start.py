"""The kernel started from a given image of a point source (private): a start, not a constraint.

Checked: the image is read the right way round (the kernel is its point reflection), the kernel field takes its shape, filters without a
stamp keep the generic start, and a stamp that cannot be used is refused rather than ignored.
"""

import math

import pytest
import torch

from torchsky.map.exposure_fit._fit import _start_target
from torchsky.map.exposure_fit._skyfit import _fit_exposures

from _exposure_fit_common import TINY_INTERNAL, tiny_config, tiny_field


def _stamp(n=81, pitch=0.025, sx=0.20, sy=0.08, dx=0.0, dy=0.0):
    """An elliptical Gaussian, wide along columns (x), centred at (dx, dy) arcsec from the array centre."""
    g = (torch.arange(n) - (n - 1) / 2) * pitch
    y, x = torch.meshgrid(g, g, indexing="ij")
    return (
        torch.exp(-0.5 * (((x - dx) / sx) ** 2 + ((y - dy) / sy) ** 2)) + 1e-6
    ), pitch


def test_the_image_is_read_as_its_point_reflection():
    """A source image displaced to +x, +y: light from the sky at offset +v lands at -v, so the kernel peaks at (-dx, -dy)."""
    stamp, pitch = _stamp(sx=0.08, sy=0.08, dx=0.15, dy=0.05)
    g = torch.linspace(-0.5, 0.5, 201)
    v0, v1 = torch.meshgrid(g, g, indexing="xy")
    us = torch.stack([v0, v1], -1).reshape(-1, 2)
    generic = -us.norm(dim=-1)
    tgt, inside = _start_target(stamp, pitch, us, generic)
    peak = us[tgt.argmax()]
    assert abs(float(peak[0]) + 0.15) < 0.011 and abs(float(peak[1]) + 0.05) < 0.011
    assert bool(inside[tgt.argmax()])


def test_beyond_the_stamp_the_generic_profile_continues_at_the_same_level():
    stamp, pitch = _stamp(sx=0.3, sy=0.3)
    half = 0.5 * (stamp.shape[0] - 1) * pitch
    r = torch.linspace(0.5 * half, 3 * half, 4001)
    us = torch.stack([r, torch.zeros_like(r)], -1)
    generic = -3.0 * torch.log1p(r)
    tgt, inside = _start_target(stamp, pitch, us, generic)
    k = int(inside.sum())  # first sample outside
    assert 0 < k < r.numel()
    assert abs(float(tgt[k] - tgt[k - 1])) < 0.02  # no step where the stamp ends
    assert torch.allclose(
        tgt[k + 1 :] - tgt[k], generic[k + 1 :] - generic[k], atol=1e-5
    )  # the generic shape outside


@pytest.fixture(scope="module")
def started():
    torch.set_num_threads(1)
    exps = tiny_field()
    stamp, pitch = _stamp()
    internal = {**TINY_INTERNAL, "warm_kernel_steps": 400}
    # pitch is given in detector pixels: instrument A has 0.10 arcsec pixels
    fit = _fit_exposures(
        exps,
        tiny_config(1),
        internal=internal,
        sky_half_extent=1.8,
        kernel_start={("A", "A1"): (stamp, pitch / 0.10)},
    )
    return exps, fit


def _moments(op, f):
    g = torch.linspace(-0.45, 0.45, 61)
    v0, v1 = torch.meshgrid(g, g, indexing="xy")
    us = torch.stack([v0, v1], -1).reshape(-1, 2)
    with torch.no_grad():
        w = torch.softmax(op.net(op.net.enc(us), op.mean_codes(f)[:1])[0], 0)
    return math.sqrt(float((w * us[:, 0] ** 2).sum())), math.sqrt(
        float((w * us[:, 1] ** 2).sum())
    )


def test_the_kernel_field_takes_the_shape_of_the_stamp(started):
    exps, fit = started
    op = fit.operator
    by_name = {e.bandpass.name: e.filt for e in exps}
    sx, sy = _moments(op, by_name["A1"])
    assert sx > 1.6 * sy, (sx, sy)  # the stamp is 2.5 times wider along columns
    gx, gy = _moments(op, by_name["A2"])
    assert 0.8 < gx / gy < 1.25, (gx, gy)  # no stamp: the generic start is round
    rec = fit.report["warm_kernel"]["from_stamps"]
    assert list(rec) == [str(by_name["A1"])] and rec[str(by_name["A1"])] < 0.5


def test_a_stamp_that_cannot_be_used_is_refused():
    exps = tiny_field()
    stamp, pitch = _stamp()
    kw = dict(internal=TINY_INTERNAL, sky_half_extent=1.8)
    with pytest.raises(ValueError, match="no exposure has"):
        _fit_exposures(
            exps, tiny_config(1), kernel_start={("A", "nope"): (stamp, 0.25)}, **kw
        )
    with pytest.raises(ValueError, match="positive"):
        _fit_exposures(
            exps, tiny_config(1), kernel_start={("A", "A1"): (stamp - 0.5, 0.25)}, **kw
        )
