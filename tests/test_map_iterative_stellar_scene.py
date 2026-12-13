"""Independent coordinate and residual-sky checks on bounded patches."""

import numpy as np
import pytest
import torch

from torchsky.map.operators.stellar_photometry import fit_iterative_stellar_scene


def inputs():
    rng = np.random.default_rng(375)
    a = rng.uniform(0, 1, (2, 29, 2))
    z = rng.uniform(0, 1, (2, 29, 5))
    b = np.stack([np.ones((2, 29)), rng.normal(size=(2, 29))], axis=2)
    w = rng.uniform(0.3, 2, (2, 29))
    y = (
        a @ [100.0, 63.0]
        + z @ [15.0, 0.0, 19.0, 0.0, 2.0]
        + b @ [3.0, 0.7]
        + rng.normal(size=(2, 29))
    )
    return tuple(torch.from_numpy(t) for t in (y, a, z, b, w))


def solve(data, design, w):
    return np.linalg.lstsq(design * np.sqrt(w)[:, None], data * np.sqrt(w), rcond=None)[
        0
    ]


def independent(y, a, z, b, w, updates):
    # Solve every candidate explicitly, including the zero-flux boundary.
    n = np.zeros(z.shape[1])
    sky = np.zeros(b.shape[1])

    def residual(at):
        data = y - z @ at - b @ sky
        return data - a @ solve(data, a, w)

    for step in range(1, 8):
        r = residual(n)
        best = 0.0
        accepted = n
        for j in range(len(n)):
            trial = n.copy()
            trial[j] = 0
            candidate = np.column_stack([a, z[:, j]])
            trial[j] = max(0.0, solve(y - z @ trial - b @ sky, candidate, w)[-1])
            gain = (w * (r * r - residual(trial) ** 2)).sum()
            if gain > best and (n[j] > 0 or gain > 1.3):
                best = gain
                accepted = trial
        n = accepted
        if step in updates:
            r = residual(n)
            ww = w / (1 + w * (r / 2) ** 2)
            ww[:5] = 0
            sky += solve(r, b, ww)
    flux = solve(y - z @ n - b @ sky, a, w)
    return flux, n, sky, y - z @ n - a @ flux, (w * residual(n) ** 2).sum()


@pytest.mark.parametrize("updates", [(), (3, 6), tuple(range(1, 8))])
def test_source_and_sky_schedule_matches_candidate_refits(updates):
    y, a, z, b, w = inputs()
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[:, :5] = False
    fit = fit_iterative_stellar_scene(
        y,
        a,
        z,
        b,
        inverse_variance=w,
        iterations=7,
        background_updates=updates,
        min_delta_chi2=1.3,
        background_mask=mask,
        cauchy_scale=2,
    )
    for i in range(len(y)):
        expected = independent(*(x[i].numpy() for x in (y, a, z, b, w)), updates)
        for actual, truth in zip(
            (fit.scene, fit.neighbors, fit.background, fit.stellar_residual, fit.chi2),
            expected,
            strict=True,
        ):
            np.testing.assert_allclose(actual[i], truth, atol=1e-11)


def test_frozen_sky_degenerate_neighbor_masks_and_final_signed_refit():
    y, a, z, b, w = inputs()
    z[:] = a[..., 0:1]
    w[:, 0] = 0
    y[:, 0] = torch.nan
    z[:, 0] = torch.nan
    args = dict(inverse_variance=w, iterations=1, min_delta_chi2=0)
    fit = fit_iterative_stellar_scene(y, a, z, b, background_updates=(1,), **args)
    assert not fit.neighbors.any()
    assert not fit.stellar_residual[:, 0].any()
    final = fit.stellar_residual - (b @ fit.background[..., None]).squeeze(-1)
    torch.testing.assert_close(
        a.mT @ (w * final)[..., None],
        torch.zeros_like(fit.scene[..., None]),
        atol=1e-10,
        rtol=0,
    )
    frozen = fit_iterative_stellar_scene(y, a, z, b, background_updates=(), **args)
    assert not frozen.background.any()
    assert (frozen.chi2 > fit.chi2).all()


def test_blind_subtraction_can_revisit_a_neighbor_and_release_flux():
    y = torch.tensor([[9.0, 2.0, 2.0, 2.0]], dtype=torch.float64)
    z = y.new_tensor([[[1.0], [0.0], [0.0], [0.0]]])
    b = torch.ones_like(z)
    result = fit_iterative_stellar_scene(
        y,
        z[:, :, :0],
        z,
        b,
        inverse_variance=torch.ones_like(y),
        iterations=2,
        background_updates=(1,),
        background_mask=y < 9,
        min_delta_chi2=5,
    )
    assert result.neighbors.item() == pytest.approx(7.0)
    assert result.background.item() == pytest.approx(2.0)
    assert result.chi2.item() < 1e-20
    assert result.scene.shape == (1, 0)


def test_fails_on_bad_schedules_masks_and_sky_alias():
    y, a, z, b, w = inputs()
    for options in (
        dict(background_updates=(0,)),
        dict(background_updates=(1, 1)),
        dict(background_updates=(4,)),
        dict(background_updates=(2, 1)),
        dict(background_mask=w),
        dict(background_mask=w > 5),
        dict(cauchy_scale=0),
        dict(min_delta_chi2=-1),
        dict(background_design=a),
        dict(inverse_variance=-w),
    ):
        opts = dict(
            background_design=b,
            inverse_variance=w,
            iterations=3,
            min_delta_chi2=0,
            background_updates=(1,),
        )
        opts.update(options)
        with pytest.raises(ValueError):
            fit_iterative_stellar_scene(y, a, z, **opts)


def test_fixed_selection_gradients():
    y, a, z, b, w = inputs()

    def solve_at(pixels, trial):
        fit = fit_iterative_stellar_scene(
            pixels,
            a,
            trial,
            b,
            inverse_variance=w,
            iterations=4,
            background_updates=(2, 4),
            min_delta_chi2=1.0,
        )
        return fit.chi2, fit.scene, fit.neighbors

    assert torch.autograd.gradcheck(
        solve_at, (y.requires_grad_(), z.requires_grad_()), fast_mode=True
    )
