"""The direct path of the renderer (internal setting ``direct_compact``, off by default): compact items are read by the fine kernel levels
at exact positions on each level's own nodes, and extended items from a point-sampled grid through a cubic interpolant.

The accuracy test has an exact answer: a Gaussian item seen through a kernel that is a sum of two Gaussians is a sum of two Gaussians with
added covariances. The reference path (every level reads the tent interpolant of the cell-averaged sky grid) is measured beside it, because
its error on narrow items is the reason the direct path exists.
"""

import math

import pytest
import torch

from torchsky.map.exposure_fit._items import ItemSky
from torchsky.map.exposure_fit._render import (
    Levels,
    bspline_prefilter,
    direct_levels,
    pooled_level,
    render_fft_batch,
)

from _exposure_fit_common import (
    TINY_INTERNAL,
    public_cached_fit,
    tiny_config,
    tiny_field,
)

DT = torch.float64
SKY_PITCH, PIXEL = 0.04, 0.031


def _rot(t):
    return torch.tensor(
        [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]], dtype=DT
    )


def _cov(sa, sb, t):
    return _rot(t) @ torch.diag(torch.tensor([sa**2, sb**2], dtype=DT)) @ _rot(t).T


def _gauss(d, C):
    Ci = torch.linalg.inv(C)
    return torch.exp(-0.5 * torch.einsum("...i,ij,...j->...", d, Ci, d)) / (
        2 * math.pi * torch.sqrt(torch.linalg.det(C))
    )


def _setup(core, widths, seed, n=61):
    """One item of the given widths [arcsec] at a random place and angle, a 21 x 21 pixel lattice of a detector turned (with parity) at
    random, and the level stamps of the kernel 0.8 N(core, slightly elliptical) + 0.2 N(0.06 arcsec), detector frame."""
    g = torch.Generator().manual_seed(seed)
    lv = Levels(0.005, 2, 24, 1.0, a=0.5)
    det = tuple(lvl for lvl in range(lv.L + 1) if not pooled_level(lv, SKY_PITCH, lvl))
    kern = [(0.8, _cov(0.9 * core, 1.15 * core, 0.4)), (0.2, _cov(0.06, 0.06, 0.0))]
    R = _rot(float(torch.rand(1, generator=g)) * 6.28) @ torch.diag(
        torch.tensor([1.0, -1.0], dtype=DT)
    )
    sky = ItemSky(torch.zeros(1, n, n, dtype=DT), SKY_PITCH, None, 4, n_levels=1)
    x = (torch.rand(2, generator=g, dtype=DT) - 0.5) * 0.2
    th = float(torch.rand(1, generator=g)) * math.pi
    with torch.no_grad():
        sky.lc.fill_(-60.0)
        sky.lc[0, 0, 0] = 0.0
        sky.pos[0, 0] = x
        sky.ang[0, 0] = th
        w2 = torch.tensor([w**2 - sky.floor**2 for w in widths], dtype=DT)
        sky.lw[0, 0] = 0.5 * torch.log(w2.clamp(min=1e-12))
    ii = (torch.arange(21, dtype=DT) - 10) * PIXEL
    gy, gx = torch.meshgrid(ii, ii, indexing="ij")
    pix = torch.stack([gx.flatten(), gy.flatten()], -1)
    pix = pix + (torch.rand(2, generator=g, dtype=DT) - 0.5) * PIXEL
    pos = (pix @ R.T)[None, None]  # sky positions read by the pixels
    stamps = []
    for lvl in range(lv.L + 1):
        u = lv.u[lvl].to(DT)
        v = u if lvl in det else u @ R
        k = sum(a * _gauss(v, C) for a, C in kern)
        stamps.append((k * lv.w[lvl].to(DT) * lv.pitch[lvl] ** 2)[None, None, None])
    wa, wb = (float(w) for w in sky.widths(0)[0].detach())
    truth = sum(
        a * _gauss(x - pos[0, 0], R @ C @ R.T + _cov(wa, wb, th)) for a, C in kern
    )
    return sky, lv, det, R, pos, stamps, truth


def _render(sky, lv, det, R, pos, stamps, direct):
    ones = torch.ones(1, 1, pos.shape[2], dtype=DT)
    phi = torch.ones(1, 1, 1, dtype=DT)
    if not direct:
        A = sky.coeffs()
        return render_fft_batch(
            sky, A, phi, lv, stamps, ones, pos, Rs=R[None], det_frame=det
        )[0, 0]
    A_wide, A_comp, idx = sky.coeffs_split(2.0 * SKY_PITCH)
    return render_fft_batch(
        sky,
        A_wide + A_comp,
        phi,
        lv,
        stamps,
        ones,
        pos,
        Rs=R[None],
        det_frame=det,
        direct={
            "levels": direct_levels(lv, SKY_PITCH, sky.floor),
            "C_wide": bspline_prefilter(A_wide),
            "A_comp": A_comp,
            "idx": idx,
            "view": 0,
            "detach": False,
        },
    )[0, 0]


@pytest.mark.parametrize("core", [0.018, 0.045])
def test_direct_path_matches_the_closed_form(core):
    """Items from the width floor (0.4 sky pitch) to 6 sky pitches, round and elongated: the direct path is within 1e-3 of the brightest
    pixel of the exact image. The reference path is not, by a wide margin on narrow items (the tent of the sky grid widens them)."""
    worst_new, ref_floor = 0.0, []
    for wa, wb in [
        (0.41, 0.41),
        (1.0, 1.0),
        (0.41, 0.9),
        (1.9, 1.9),
        (2.1, 2.1),
        (2.1, 6.0),
    ]:
        for seed in (0, 1):
            sky, lv, det, R, pos, stamps, truth = _setup(
                core, (wa * SKY_PITCH, wb * SKY_PITCH), seed
            )
            with torch.no_grad():
                new = _render(sky, lv, det, R, pos, stamps, True)
                err = float((new - truth).abs().max() / truth.max())
                worst_new = max(worst_new, err)
                if (wa, wb) == (0.41, 0.41):
                    ref = _render(sky, lv, det, R, pos, stamps, False)
                    ref_floor.append(float((ref - truth).abs().max() / truth.max()))
    assert direct_levels(lv, SKY_PITCH, sky.floor) == frozenset({0, 1, 2})
    assert worst_new < 1e-3, worst_new
    # measured 22 Nov 2026: 0.38 (core 0.018 arcsec) and 0.14 (core 0.045 arcsec) of the peak for an item at the floor
    assert min(ref_floor) > 0.1, ref_floor


def test_direct_path_gradients():
    """Gradients of a weighted sum of pixels with respect to an item's position, widths, angle and flux agree with central differences,
    for a compact item (read on the level nodes) and for an extended one (point-sampled grid, cubic read)."""
    for widths in [
        (0.6 * SKY_PITCH, 1.1 * SKY_PITCH),
        (2.3 * SKY_PITCH, 3.1 * SKY_PITCH),
    ]:
        sky, lv, det, R, pos, stamps, truth = _setup(0.02, widths, 3, n=41)
        wts = torch.randn(
            pos.shape[2], generator=torch.Generator().manual_seed(1), dtype=DT
        )

        def loss():
            return (_render(sky, lv, det, R, pos, stamps, True) * wts).sum()

        params = [sky.pos, sky.lw, sky.ang, sky.lc]
        grads = torch.autograd.grad(loss(), params)
        for prm, grd, sel in zip(
            params, grads, [(0, 0, 0), (0, 0, 1), (0, 0), (0, 0, 0)]
        ):
            eps = 1e-6
            with torch.no_grad():
                keep = float(prm[sel])
                prm[sel] = keep + eps
                up = float(loss())
                prm[sel] = keep - eps
                dn = float(loss())
                prm[sel] = keep
            num = (up - dn) / (2 * eps)
            assert abs(float(grd[sel]) - num) <= 1e-5 * max(abs(num), 1e-3), (
                widths,
                sel,
                float(grd[sel]),
                num,
            )


def test_a_fit_runs_on_the_direct_path():
    """A small fit with the setting on: finite losses, and compact items exist, so the fine levels did read them at exact positions."""
    from torchsky.map.exposure_fit._skyfit import _fit_exposures

    torch.set_num_threads(1)
    sf = _fit_exposures(
        tiny_field(),
        tiny_config(8),
        internal={**TINY_INTERNAL, "direct_compact": 1},
        sky_half_extent=1.8,
    )
    op = sf.operator
    assert op.cfg.direct_compact == 1
    losses = [row[2] for row in sf.report["loss_log"]]
    assert losses and all(math.isfinite(v) for v in losses)
    with torch.no_grad():
        A_wide, A_comp, idx = op.sky.coeffs_split(op.cfg.direct_width * op.sky.pitch)
        assert 0 < idx.numel() <= op.sky.n_items
        whole = op.sky.coeffs()
    # the two parts hold every item: same total flux as the reference raster (the extended part is point-sampled, so not node by node)
    assert torch.allclose(
        (A_wide + A_comp).sum((1, 2)), whole.sum((1, 2)), rtol=2e-3, atol=1e-6
    )
    assert direct_levels(op.levels, op.sky.pitch, op.sky.floor)


def test_the_sky_product_refuses_a_direct_path_fit():
    """SkyFit.product linearises in the sky grid, which a direct-path fit does not read: it must refuse, not return a wrong error bar."""
    obs, sf = public_cached_fit()
    cfg = sf.operator.cfg
    cfg.direct_compact = 1
    try:
        with pytest.raises(NotImplementedError, match="direct_compact"):
            sf.product("all", observations=obs, resolution=0.3)
    finally:
        cfg.direct_compact = 0
