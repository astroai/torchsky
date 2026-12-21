"""Cache keys, the EM update of the amplitudes and the instrument state's displacement decoder.

Checked: the raster cache key of an item sky reads nothing back from the device and still sees every way the fit writes the items
(optimiser steps, fused Adam included through the sky optimiser's hook, loads, writes through .data followed by mark_modified); the EM
update of an amplitude puts the Adam moments of the rescaled tensors in the new coordinates (exactly the moments of the same gradient
history taken there); the displacement decoder has no bias (a gauge the model never sees) and old checkpoints that hold one still load.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from torchsky.map.exposure_fit._fit import (
    em_update,
    rescale_adam_moments,
    sky_optimizer,
)
from torchsky.map.exposure_fit._items import ItemSky, RBFBasis
from torchsky.map.exposure_fit._response import LATTICE
from torchsky.map.exposure_fit._state import InstrumentState

from test_exposure_fit_latent_state import _fit


def _sky(N=31, n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = ItemSky(
        torch.zeros(3, N, N, dtype=torch.float64), 0.04, RBFBasis(3), 1, n_levels=1
    )
    with torch.no_grad():
        s.pos.copy_(
            0.3 * (torch.rand(s.pos.shape, generator=g, dtype=torch.float64) - 0.5)
        )
        s.lc.zero_()
    s.mark_modified()
    return s


def _fresh(s):
    """The raster recomputed without the cache."""
    s._cache = None
    with torch.no_grad():
        return s.coeffs(0).clone()


def test_cache_key_reads_nothing_back_from_the_device(monkeypatch):
    s = _sky()

    def no_sync(*_a, **_k):
        raise AssertionError("the cache key read a tensor back to the host")

    monkeypatch.setattr(torch.Tensor, "__float__", no_sync)
    monkeypatch.setattr(torch.Tensor, "item", no_sync)
    monkeypatch.setattr(torch.Tensor, "tolist", no_sync)
    s._key(0)


def test_cache_hit_skips_the_raster(monkeypatch):
    s = _sky()
    calls = []
    raster = s.raster
    monkeypatch.setattr(s, "raster", lambda v: calls.append(v) or raster(v))
    with torch.no_grad():
        first = s.coeffs(0)
        again = s.coeffs(0)
    assert calls == [0] and torch.equal(first, again)
    s.mark_modified()
    with torch.no_grad():
        s.coeffs(0)
    assert calls == [0, 0]


def _stale(s):
    with torch.no_grad():
        cached = s.coeffs(0).clone()
    return not torch.equal(cached, _fresh(s))


@pytest.mark.parametrize("kw", [{"foreach": False}, {"foreach": True}])
def test_cache_sees_plain_adam_steps(kw):
    s = _sky()
    with torch.no_grad():
        s.coeffs(0)
    opt = torch.optim.Adam([s.pos, s.lc], lr=1e-2, **kw)
    s.pos.grad, s.lc.grad = torch.ones_like(s.pos), torch.ones_like(s.lc)
    opt.step()
    assert not _stale(s)


def test_cache_sees_fused_adam_steps_of_the_sky_optimiser():
    s = _sky()
    probe = torch.nn.Parameter(torch.zeros(3))
    v = probe._version
    probe.grad = torch.ones(3)
    torch.optim.Adam([probe], fused=True).step()
    fused_bumps = (
        probe._version > v
    )  # the fused kernel writes without bumping the version counter (torch 2.14)
    cfg = SimpleNamespace(
        item_lr_pos=0.05, item_lr_width=0.03, item_lr_angle=0.05, item_lr_coef=0.05
    )
    opt = sky_optimizer(s, cfg)
    for g in opt.param_groups:
        g["fused"], g["foreach"] = True, False
    with torch.no_grad():
        s.coeffs(0)
    for p in (s.pos, s.lw, s.ang, s.lc):
        p.grad = torch.ones_like(p)
    opt.step()
    assert not _stale(s), f"fused step bumps versions: {fused_bumps}"


def test_cache_sees_loads_and_marked_data_writes():
    s, t = _sky(seed=0), _sky(seed=1)
    with torch.no_grad():
        s.coeffs(0)
    s.load_state_dict(t.state_dict())
    assert not _stale(s)
    s.pos.data[0, 0, 0] += 0.05
    s.mark_modified()
    assert not _stale(s)
    with torch.no_grad():
        s.lc[0, 0] += (
            1.0  # in place under no_grad: the version counter sees it on its own
        )
    assert not _stale(s)


def test_moment_rescaling_equals_the_gradient_history_in_new_coordinates():
    torch.manual_seed(0)
    grads = [torch.randn(5, dtype=torch.float64) for _ in range(6)]
    c = 0.37
    a = torch.nn.Parameter(torch.randn(5, dtype=torch.float64))
    oa = torch.optim.Adam([a], lr=1e-2, amsgrad=True)
    b = torch.nn.Parameter(c * a.detach().clone())
    ob = torch.optim.Adam([b], lr=1e-2, amsgrad=True)
    for g in grads:
        a.grad, b.grad = g.clone(), g / c  # p' = c p: the gradient scales by 1 / c
        oa.step()
        ob.step()
    with torch.no_grad():
        a.mul_(c)
    rescale_adam_moments([oa], [a], c)
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        assert torch.allclose(oa.state[a][key], ob.state[b][key], rtol=1e-12, atol=0), (
            key
        )


def test_moment_rescaling_skips_other_and_stateless_parameters():
    a = torch.nn.Parameter(torch.ones(3))
    b = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.Adam([a, b], lr=1e-2)
    rescale_adam_moments([None, opt], [a], 2.0)  # no state yet: nothing to rescale
    a.grad = b.grad = torch.ones(3)
    opt.step()
    mb = opt.state[b]["exp_avg"].clone()
    rescale_adam_moments([opt], [a], 2.0)
    assert torch.equal(opt.state[b]["exp_avg"], mb)


def test_em_update_rescales_the_moments_with_the_tensors():
    fit = _fit(3, state_dim=8, state_hidden=16, tau_start=0.0)
    op = fit.operator
    torch.manual_seed(5)
    with torch.no_grad():
        for h in op.state.heads():
            h.weight.normal_(0, 0.5)
        op.codes.z.normal_(0, 2.0)
    tr = [i for i in range(op.E) if op.train_mask[i]]
    heads = [p for h in op.state.heads() for p in h.parameters()]
    tens = heads + [op.codes.z, op.u]
    opt = torch.optim.Adam(tens, lr=1e-3)
    for p in tens:
        p.grad = torch.randn_like(p)
    opt.step()
    before = {
        id(p): (
            p.detach().clone(),
            opt.state[p]["exp_avg"].clone(),
            opt.state[p]["exp_avg_sq"].clone(),
        )
        for p in tens
    }
    em_update(op, tr, op.cfg, (opt,))
    moved = 0
    for p in tens:
        p0, m0, v0 = before[id(p)]
        nz = p0.abs() > 1e-12
        if not bool(nz.any()):
            continue
        c = float(
            (p.detach()[nz] / p0[nz]).mean()
        )  # the factor the update applied to this tensor
        moved += abs(c - 1.0) > 1e-6
        assert torch.allclose(opt.state[p]["exp_avg"], m0 / c, rtol=1e-5, atol=0)
        assert torch.allclose(
            opt.state[p]["exp_avg_sq"], v0 / (c * c), rtol=1e-5, atol=0
        )
    assert moved >= 2  # at least the kernel code and one state decoder were rescaled


def test_displacement_decoder_has_no_bias_and_old_checkpoints_load():
    st = InstrumentState(2, 1, m=4, hidden=8, dh=3)
    assert st.head_d.bias is None
    old = st.state_dict()
    old["head_d.bias"] = torch.tensor([0.3, -0.2])  # saved before the bias was removed
    InstrumentState(2, 1, m=4, hidden=8, dh=3).load_state_dict(old, strict=True)
    st.rescale("s_d", 2.0)  # no bias to scale


def test_state_shift_has_zero_mean_without_a_bias():
    fit = _fit(1, state_dim=8, state_hidden=16)
    op = fit.operator
    torch.manual_seed(3)
    with torch.no_grad():
        op.state.head_d.weight.normal_(0, 0.5)
        e = op.et(1)
        d = op.state_shift(e, LATTICE, op.lam[op.e_filt[e]])
    assert float(d.abs().max()) > 1e-5
    assert float(d.mean((0, 1)).abs().max()) < 1e-6
    assert math.isfinite(float(d.sum()))
