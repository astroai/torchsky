"""One latent sky rendered through each exposure's environment (private settings ``item_latents``, ``state_dim``, ``noise_poisson``;
all off by default): the spectra of the items decoded from a few latents by one shared network, the state of the instrument over detector,
position, wavelength and time, and the photon noise of the source taken from the model's own signal.

Checked: the latents reproduce the warm-start spectra and keep every item's amplitude exactly; a fit with the state on starts as the fit
without it; the conventions hold (the state's displacement has zero mean per exposure, the update of an amplitude leaves its field
unchanged); a fit with everything on runs, improves, and survives a save and a load; the noise term adds variance where the model has
signal and nowhere else.
"""

import torch

from torchsky.map.exposure_fit import SkyFit
from torchsky.map.exposure_fit._fit import em_update
from torchsky.map.exposure_fit._items import ItemSky, RBFBasis
from torchsky.map.exposure_fit._predict import _predict_record
from torchsky.map.exposure_fit._response import LATTICE
from torchsky.map.exposure_fit._skyfit import _fit_exposures

from _exposure_fit_common import TINY_INTERNAL, tiny_config, tiny_field

ALL_ON = dict(
    item_latents=3,
    item_latent_fit_steps=150,
    state_dim=8,
    state_hidden=16,
    noise_poisson=1,
    tau_start=0.0,
)


def _field():
    """The tiny field with a time and a photon-noise constant on every exposure."""
    exps = tiny_field()
    for i, e in enumerate(exps):
        e.extra["mjd"] = 60000.0 + 30.0 * (i % 4)
        e.extra["kappa"] = 0.02 * float(e.sig[e.valid].median())
    return exps


def _fit(steps, **internal):
    torch.set_num_threads(1)
    return _fit_exposures(
        _field(),
        tiny_config(steps),
        internal={**TINY_INTERNAL, **internal},
        sky_half_extent=1.8,
    )


def _held(fit, exps):
    return [e for e in exps if e.split == "held"]


def test_latents_reproduce_the_warm_start_and_keep_every_amplitude():
    torch.manual_seed(0)
    K, N = 6, 21
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, N), torch.linspace(-1, 1, N), indexing="ij"
    )
    blob = torch.exp(-((xx - 0.2) ** 2 + (yy + 0.1) ** 2) / 0.1)
    red = torch.linspace(0.2, 1.0, K)[:, None, None]
    blue = torch.linspace(1.0, 0.1, K)[:, None, None]
    A0 = blob * red + blob.flip(0) * blue + 1e-3
    sky = ItemSky(A0, 0.08, RBFBasis(K), 200, seed=1)
    free = sky.lc.data[0].clone()
    sky.enable_latents(3, templates=8, hidden=32, fit_steps=400)
    with torch.no_grad():
        dec = sky.log_coeffs(0)
    assert torch.allclose(
        torch.logsumexp(dec, 1), torch.logsumexp(free, 1), atol=1e-5
    )  # amplitude: exact
    pick = torch.tensor([3, 3, 150, 0])
    assert torch.allclose(
        sky.log_coeffs(0, pick), dec[pick], atol=1e-6
    )  # decoding a selection is decoding the table and selecting
    rep = sky.latent_report
    assert (
        rep["latents"] == 3 and rep["rms_log_main_coefficients"] < 0.05
    )  # two kinds of spectrum: three latents are plenty
    assert sky.n_fitted() < 200 * (5 + K) + sum(p.numel() for p in sky.dec.parameters())
    names = [
        g["name"]
        for g in sky.opt_groups(
            type(
                "C",
                (),
                dict(
                    item_lr_pos=0.05,
                    item_lr_width=0.03,
                    item_lr_angle=0.05,
                    item_lr_coef=0.05,
                ),
            )()
        )
    ]
    assert names == [
        "pos",
        "lw",
        "ang",
        "la",
        "z",
        "dec",
    ]  # the free coefficients are no longer stepped


def test_a_fit_with_the_state_on_starts_as_the_fit_without_it():
    """The decoders of the state start at zero and the state is made without moving the random stream: after one step in which the
    operator's networks are held (step size zero), the two fits are the same model."""
    a, b = _fit(1, lr_op=0.0), _fit(1, lr_op=0.0, state_dim=8, state_hidden=16)
    assert b.operator.state_on and not a.operator.state_on
    exps = _field()
    for e in _held(a, exps):
        pa, pb = (
            _predict_record(a, e, cross_fit=False),
            _predict_record(b, e, cross_fit=False),
        )
        assert torch.allclose(pa.model, pb.model, rtol=1e-5, atol=1e-7)


def test_conventions_of_the_state_fields():
    fit = _fit(1, state_dim=8, state_hidden=16)
    op = fit.operator
    torch.manual_seed(3)
    with torch.no_grad():
        for h in op.state.heads():
            h.weight.normal_(0, 0.5)
            h.bias.normal_(0, 0.5)
        e = op.et(1)
        lam = op.lam[op.e_filt[e]]
        d = op.state_shift(e, LATTICE, lam)
        assert (
            float(d.abs().max()) > 1e-5 and float(d.mean((0, 1)).abs().max()) < 1e-6
        )  # no mean displacement per exposure
        raw = op.state.decode("s_d", op._state(e, LATTICE, lam)[0])
        det_frame = float(op.tau("s_d")) * (raw - raw.mean((0, 1)))
        # the pattern is fixed on the detector: on the sky it turns with the exposure's R_e
        assert torch.allclose(d @ op.e_R[e], det_frame, atol=1e-7)
        tr = [i for i in range(op.E) if op.train_mask[i]]
        before = {k: float(op.tau(k)) * v for k, v in op.state_fields(tr).items()}
        em_update(op, tr, op.cfg)
        after = {k: float(op.tau(k)) * v for k, v in op.state_fields(tr).items()}
        for k in before:
            assert torch.allclose(before[k], after[k], rtol=1e-4, atol=1e-7), (
                k
            )  # amplitude times field is unchanged
        assert abs(float(op.tau("s_k")) - 0.3) > 1e-3  # and the amplitude did move
        P = op.prepare()
        g = op.gamma_raw_ref(P) - P["m"].flatten()[None]
        Tw = op.T_ref[op.e_filt[op.gref]]
        assert (
            float(((Tw * g).sum(0) / Tw.sum(0).clamp(min=1e-12)).abs().max()) < 1e-5
        )  # the throughput convention covers the field


def test_a_fit_with_everything_on_runs_improves_and_reloads(tmp_path):
    fit = _fit(14, **ALL_ON)
    op = fit.operator
    assert op.sky.latent_d == 3 and op.state_on and op.pois_on
    assert set(op.tau.mode) >= {"k_exp", "s_k", "s_d"}
    loss = [r[2] for r in fit.report["loss_log"]]
    assert all(torch.isfinite(torch.tensor(loss))) and min(loss[1:]) < loss[0]
    assert any(
        float(h.weight.abs().max()) > 0 for h in op.state.heads()
    )  # the state was stepped
    assert "mjd_ref" in op.meta
    fit.save(tmp_path / "fit")
    back = SkyFit.load(tmp_path / "fit")
    assert (
        back.operator.sky.latent_d == 3
        and back.operator.state_on
        and back.operator.pois_on
    )
    for e in _held(fit, _field()):
        pa, pb = _predict_record(fit, e), _predict_record(back, e)
        assert torch.allclose(pa.model, pb.model, rtol=1e-5, atol=1e-7)
        assert torch.allclose(pa.sigma, pb.sigma, rtol=1e-5, atol=1e-7)


def test_photon_noise_follows_the_model_signal_only():
    fit = _fit(1, noise_poisson=1)
    op = fit.operator
    e = op.et(0)
    sig = torch.full((4,), 2.0)
    S = torch.tensor([-1.0, 0.0, 1.0, 100.0])
    with torch.no_grad():
        base = torch.sqrt(
            (sig * torch.exp(3 * torch.tanh(op.hs[op.e_det[e], op.e_filt[e]] / 3))) ** 2
            + (torch.nn.functional.softplus(op.floor_raw[op.e_chan[e]]) * S) ** 2
        )
        full = op.sigma(e, S, sig)
    assert torch.allclose(
        full[:2], base[:2]
    )  # no signal, no photon noise; a negative model value adds none
    gain = torch.exp(
        3 * torch.tanh(op.hp[op.e_det[e], op.e_filt[e]].detach() / 3)
    )  # the learned factor of the constant, near 1
    assert torch.allclose(
        full[2:] ** 2 - base[2:] ** 2, op.e_kappa[e] * gain * S[2:], rtol=2e-3
    )
    assert not _fit(
        1
    ).operator.pois_on  # off by default, even with the constants on the exposures
