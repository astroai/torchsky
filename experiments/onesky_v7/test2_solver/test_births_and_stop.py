"""Births without a fixed cap, and a stop that is the criterion of section 2.6 and nothing else.

Background (29 November 2026): on the LMC every fit ended on 12 rounds of 512 births with about
3,300 atoms on a field of tens of thousands of stars, and a round whose births were all removed
was recorded as converged.

What section 2.6 says: an atom is born at every peak of the gain above its threshold; the stop is
a criterion (no trial atom above its threshold, no weight below it, at fitted weights), not a
clock; no number of rounds is promised.

The tests:
1. pure noise stops on the criterion and says so;
2. a field with more sources than cap x rounds: under the cap the fit ends on its budget, is not
   converged and says the cap was reached in every round; without a cap it finds the sources in
   fewer rounds;
3. the births of one round keep the separation rule (the selection was rewritten to cost a time
   that does not grow with the square of their number);
4. a cap of zero still means no births, and a search that can move nothing ends as
   "no_move_left" after two idle rounds, not as converged;
5. the count of atoms closes in every round: before + born - undone - old removed = after.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_DIR = Path(__file__).resolve().parent
for p in (str(_DIR), str(_DIR.parent / "test1_f6")):
    if p not in sys.path:
        sys.path.insert(0, p)

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from psf_models import make_nircam_synthetic_optical_psf  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _render_exposure,
    run_stage1_solver,
)

SCALE = 0.031
ORDERS = (16.0, 8.0, 4.0, 0.0)
STOP_REASONS = {"criterion", "no_move_left", "births_undone", "round_cap"}


def _basis():
    return make_nircam_synthetic_optical_psf(
        band="F090W", oversample=4, half_native=10, n_zernike_modes=0, pupil_grid=128
    )


def _field(n_side: int, size: int, seed: int = 3):
    """n_side x n_side point sources on a jittered grid, 3 dithers; returns exposures and truth."""
    rng = np.random.default_rng(seed)
    basis = _basis()
    span = 0.5 * SCALE * (size - 14)
    g = np.linspace(-span, span, n_side)
    gx, gy = np.meshgrid(g, g)
    n = n_side * n_side
    pos = np.stack([gx.ravel(), gy.ravel()], axis=-1) + rng.uniform(
        -0.3 * SCALE, 0.3 * SCALE, size=(n, 2)
    )
    flux = rng.uniform(60.0, 400.0, size=n)
    truth = SkyAtoms(
        pos_sky=pos,
        vel_sky=np.zeros((n, 2)),
        cov_sky=np.zeros((n, 2, 2)),
        is_point=np.ones(n, dtype=bool),
        weights=flux[:, None],
        birth_order=np.zeros(n, dtype=np.int64),
    )
    cfg_sim = Stage1Config(oversample=3, sigma_g=0.95)
    exps = []
    for i, (dx, dy) in enumerate(((0.0, 0.0), (0.37, -0.41), (-0.43, 0.29))):
        wcs = LinearTangentWCS(
            H=size, W=size, pix_scale_arcsec=SCALE, shift_pix=(dx, dy)
        )
        op = FreeFormFFTF6(
            basis, size, size, oversample=3, sigma_g=0.95, dtype=torch.float64
        )
        e = ExposureSpec(
            name=f"f{i}",
            y=np.zeros((size, size)),
            mask=np.ones((size, size), dtype=bool),
            var0=np.ones((size, size)),
            basis=basis,
            wcs=wcs,
            f6_op=op,
        )
        e.y = _render_exposure(truth, e, 2.5, cfg_sim) + rng.normal(
            0.0, 1.0, size=(size, size)
        )
        exps.append(e)
    return exps, pos


def _found(atoms: SkyAtoms, pos: np.ndarray) -> int:
    if atoms.n_atoms == 0:
        return 0
    d = np.hypot(
        atoms.pos_sky[:, None, 0] - pos[None, :, 0],
        atoms.pos_sky[:, None, 1] - pos[None, :, 1],
    )
    return int(np.sum(np.min(d, axis=0) < 1.0 * SCALE))


def _check_history(res, n_start: int = 0) -> None:
    cert = res.stopping_certificate
    assert cert["stop_reason"] in STOP_REASONS
    assert res.converged == (cert["stop_reason"] == "criterion")
    assert len(cert["rounds_history"]) == res.rounds
    n_prev = n_start
    for h in res.history:
        assert h["n_new_atoms_undone"] >= 0 and h["n_old_atoms_removed"] >= 0
        assert (
            n_prev
            + h["n_new_atoms"]
            - h["n_new_atoms_undone"]
            - h["n_old_atoms_removed"]
            == h["n_atoms"]
        )
        n_prev = h["n_atoms"]


def test_pure_noise_stops_on_the_criterion() -> None:
    rng = np.random.default_rng(101)
    basis = _basis()
    size = 48
    exps = [
        ExposureSpec(
            name=f"n{i}",
            y=rng.normal(5.0, 1.0, size=(size, size)),
            mask=np.ones((size, size), dtype=bool),
            var0=np.ones((size, size)),
            basis=basis,
            wcs=LinearTangentWCS(
                H=size, W=size, pix_scale_arcsec=SCALE, shift_pix=(dx, dy)
            ),
        )
        for i, (dx, dy) in enumerate(((0.0, 0.0), (0.4, -0.3), (-0.3, 0.5)))
    ]
    res = run_stage1_solver(
        exps, Stage1Config(k_sigma=5.0, trial_orders_pix=ORDERS, max_rounds=4)
    )
    cert = res.stopping_certificate
    assert res.converged and cert["stop_reason"] == "criterion"
    assert cert["weights_converged"] and cert["births_cap"] is None
    assert res.atoms.n_atoms == 0 and cert["max_trial_excess"] < 0.0
    _check_history(res)


def test_more_sources_than_the_budget() -> None:
    """36 sources. A cap of 4 for 4 rounds can hold 16; section 2.6 holds them all."""
    exps, pos = _field(n_side=6, size=64)
    base = dict(
        k_sigma=5.5, trial_orders_pix=ORDERS, enable_slide=True, allow_size_open=True
    )

    capped = run_stage1_solver(
        exps, Stage1Config(max_rounds=4, max_births_per_round=4, **base)
    )
    cert = capped.stopping_certificate
    assert not capped.converged and cert["stop_reason"] == "round_cap"
    assert all(h["births_cap_reached"] for h in capped.history)
    assert all(h["n_candidates"] > 4 for h in capped.history)
    assert capped.atoms.n_atoms <= 16 and _found(capped.atoms, pos) <= 16
    _check_history(capped)

    free = run_stage1_solver(exps, Stage1Config(max_rounds=8, **base))
    cert = free.stopping_certificate
    assert cert["births_cap"] is None
    assert not any(h["births_cap_reached"] for h in free.history)
    assert _found(free.atoms, pos) == 36
    assert free.history[0]["n_new_atoms"] >= 36
    assert free.converged, cert["stop_reason"]
    assert free.rounds <= 6
    _check_history(free)


def test_births_of_one_round_keep_the_separation_rule() -> None:
    exps, _ = _field(n_side=6, size=64, seed=9)
    res = run_stage1_solver(
        exps,
        Stage1Config(
            k_sigma=5.5, trial_orders_pix=ORDERS, max_rounds=1, enable_slide=False
        ),
    )
    a = res.atoms
    first = res.history[0]
    assert first["n_new_atoms"] >= 36
    # without slides the births sit on the pixel grid of the first exposure
    sig = np.sqrt(np.maximum(a.cov_sky[:, 0, 0], 0.0)) / SCALE
    px = a.pos_sky / SCALE
    for i in range(a.n_atoms):
        for j in range(i + 1, a.n_atoms):
            need = max(3.0, 2.2 * max(sig[i], sig[j], 1.0))
            d = float(np.hypot(*(px[i] - px[j])))
            assert d >= need - 1e-6, (i, j, d, need)


def test_cap_zero_means_no_births() -> None:
    exps, _ = _field(n_side=3, size=48)
    res = run_stage1_solver(
        exps,
        Stage1Config(
            k_sigma=5.5, trial_orders_pix=ORDERS, max_rounds=6, max_births_per_round=0
        ),
    )
    assert res.atoms.n_atoms == 0
    assert all(h["n_new_atoms"] == 0 for h in res.history)
    # sources are there and nothing may be born: that is not convergence. The search ends, and
    # says so, once two rounds in a row have moved nothing and left the same excess.
    assert not res.converged
    assert res.stopping_certificate["stop_reason"] == "no_move_left"
    assert res.rounds == 2
    assert res.stopping_certificate["max_trial_excess"] > 0.0
    _check_history(res)


def test_nnls_guard_matches_scipy_and_survives_non_convergence(monkeypatch) -> None:
    """The removal step must not end a fit because one blend's solve did not converge."""
    from scipy.optimize import nnls

    import stage1_solver as solver

    rng = np.random.default_rng(1)
    a_mat = rng.normal(size=(12, 5))
    rhs = rng.normal(size=12)
    got = solver._nnls_residual_sq(a_mat, rhs)
    assert got is not None and abs(got - nnls(a_mat, rhs)[1] ** 2) < 1e-12

    calls: list[int | None] = []

    def failing(a, b, maxiter=None):
        calls.append(maxiter)
        raise RuntimeError("Maximum number of iterations reached.")

    monkeypatch.setattr(solver, "nnls", failing)
    assert solver._nnls_residual_sq(a_mat, rhs) is None
    assert calls[0] is None and calls[1] is not None and calls[1] >= 500


def test_fit_frame_record_places_heldout_in_the_frame_of_the_fit() -> None:
    from types import SimpleNamespace as NS

    from run_test2_detector import _fit_frame_record

    fit = [
        NS(name="ref", wcs=NS(extra_shift_sky=(0.010, -0.004))),
        NS(name="b", wcs=NS(extra_shift_sky=(0.3, 0.1))),
    ]
    tune = [
        NS(name="h1", wcs=NS(extra_shift_sky=(-0.12, 0.14))),
        NS(name="h2", wcs=NS(extra_shift_sky=(0.0, 0.0))),
    ]
    reg = [
        {"name": "ref", "ok": True},
        {"name": "b", "ok": True},
        {"name": "h1", "ok": True},
        {"name": "h2", "ok": False},
    ]
    rec = _fit_frame_record(fit, "ref", tune, reg)
    r1, r2 = rec["registration"]["reports"]
    # cross-correlation offset against the reference, plus the shift the fit gave the reference
    assert r1["ok"] and abs(r1["dX_arcsec"] - (-0.11)) < 1e-12
    assert abs(r1["dY_arcsec"] - 0.136) < 1e-12
    assert r1["dX_xcorr_arcsec"] == -0.12 and not r2["ok"]
    assert rec["reference_shift_fit_arcsec"] == [0.010, -0.004]
    assert rec["train_shifts_fit_arcsec"]["b"] == [0.3, 0.1]
