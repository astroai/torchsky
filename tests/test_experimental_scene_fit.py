"""torchsky.experimental.scene_fit: one sky fitted to many exposures.

The checks follow One Sky v7 Test 2 (harness campaign onesky_v7/test2_solver): a shared
sky seen through detectors of different scale, rotation, PSF and band; the exact sparse
Fisher matrix against brute force; non-negative fluxes with profiled pedestals; slides of
positions, motion and shapes; a learned PSF kernel; births and removals by likelihood
ratio; and the catalogue-free fit of a known scene.
"""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.experimental import scene_fit as sf
from torchsky.experimental.render import PSFModes, Renderer

F64 = torch.float64

POS = torch.tensor(
    [[0.0, 0.0], [0.35, 0.1], [-1.0, 0.8], [0.9, -0.7], [-0.5, -0.9]], dtype=F64
)
FLUX = torch.tensor(
    [
        [2000.0, 1500.0],
        [400.0, 600.0],
        [800.0, 300.0],
        [1200.0, 1200.0],
        [300.0, 500.0],
    ],
    dtype=F64,
)


def _truth() -> sf.SkyAtoms:
    cov = torch.zeros((5, 2, 2), dtype=F64)
    cov[3] = torch.tensor([[0.02, 0.005], [0.005, 0.01]], dtype=F64)
    return sf.SkyAtoms.from_points(POS, FLUX, covariance=cov)


def _exposure(
    rotation: float,
    scale: float,
    shape: tuple[int, int],
    sigma: float,
    *,
    band: int = 0,
    epoch: float = 0.0,
    psf_sigma: float | None = None,
    **kwargs,
) -> sf.Exposure:
    psf = PSFModes.gaussian(psf_sigma or sigma, oversample=4, half_width=8)
    proj = sf.AffineProjection.from_scale(
        scale, (shape[1] / 2 - 0.3, shape[0] / 2 + 0.2), rotation=rotation
    )
    var = torch.ones(shape, dtype=F64)
    return sf.Exposure(
        torch.zeros(shape, dtype=F64),
        var,
        Renderer(psf, shape),
        proj,
        band=band,
        epoch=epoch,
        **kwargs,
    )


def _observe(
    truth: sf.SkyAtoms, exposures, *, noise: float = 1.0, background: float = 10.0
):
    for i, e in enumerate(exposures):
        mu = sf.predict(truth, e, background).detach()
        g = torch.Generator().manual_seed(100 + i)
        e.data = mu + noise * torch.randn(e.shape, generator=g, dtype=F64)
        e.variance = torch.full(e.shape, noise * noise, dtype=F64)
    return exposures


def _three(truth: sf.SkyAtoms | None = None, noise: float = 1.0):
    exps = [
        _exposure(0.0, 0.06, (48, 52), 1.3, band=0),
        _exposure(0.4, 0.05, (56, 60), 1.6, band=0),
        _exposure(-0.2, 0.07, (44, 44), 1.1, band=1),
    ]
    return _observe(truth if truth is not None else _truth(), exps, noise=noise)


def _weights(atoms, exposures, background: float = 10.0):
    return [
        sf.noise_weights(e, sf.predict(atoms, e, background).detach())
        for e in exposures
    ]


# ------------------------------------------------------------------ projections
def test_wcs_projection_matches_tan_affine_to_rounding() -> None:
    from torchsky.wcs import WCS

    s = 0.05
    header = {
        "NAXIS": 2,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": 150.0,
        "CRVAL2": 2.2,
        "CRPIX1": 25.5,
        "CRPIX2": 20.5,
        "CD1_1": -s / 3600,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": s / 3600,
    }
    pw = sf.WCSProjection(WCS(header), (150.0, 2.2))
    # TAN is the gnomonic projection: in its own tangent plane it is exactly linear
    pa = sf.AffineProjection(
        torch.tensor([[-1 / s, 0.0], [0.0, 1 / s]], dtype=F64),
        torch.tensor([24.5, 19.5], dtype=F64),
    )
    r = torch.tensor([[0.0, 0.0], [1.0, -0.5], [-0.7, 0.9]], dtype=F64)
    torch.testing.assert_close(pw.to_pixel(r), pa.to_pixel(r), rtol=0, atol=1e-8)
    torch.testing.assert_close(pw.to_sky(pw.to_pixel(r)), r, rtol=0, atol=1e-9)
    _, jac = sf._project(pw, r)
    torch.testing.assert_close(jac, pa.matrix.expand(3, 2, 2), rtol=1e-7, atol=1e-9)


def test_affine_projection_round_trip_and_validation() -> None:
    p = sf.AffineProjection.from_scale(0.1, (10.0, 5.0), rotation=0.3)
    r = torch.tensor([[0.5, -0.25], [3.0, 1.0]], dtype=F64)
    torch.testing.assert_close(p.to_sky(p.to_pixel(r)), r, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        sf.AffineProjection.from_scale(0.0, (0.0, 0.0))
    with pytest.raises(ValueError):
        sf.AffineProjection(torch.zeros((2, 2), dtype=F64), torch.zeros(2, dtype=F64))


# ------------------------------------------------------------------ the forward model
def test_predict_is_differentiable_in_every_atom_parameter() -> None:
    e = _exposure(0.3, 0.06, (40, 44), 1.2, epoch=1.5)
    pos = torch.tensor([[0.1, -0.2], [0.4, 0.3]], dtype=F64, requires_grad=True)
    vel = torch.tensor([[0.02, 0.01], [0.0, -0.03]], dtype=F64, requires_grad=True)
    cov = torch.tensor(
        [[[0.01, 0.002], [0.002, 0.006]], [[0.0, 0.0], [0.0, 0.0]]], dtype=F64
    )
    cov.requires_grad_(True)
    flux = torch.tensor([[300.0], [200.0]], dtype=F64, requires_grad=True)
    target = torch.randn(
        (40, 44), dtype=F64, generator=torch.Generator().manual_seed(3)
    )

    def loss(p, v, c, f):
        return (sf.predict(sf.SkyAtoms(p, v, c, f), e) * target).sum()

    loss(pos, vel, cov, flux).backward()
    for t, g in ((pos, pos.grad), (vel, vel.grad), (flux, flux.grad)):
        for idx in ((0, 0), (1, t.shape[1] - 1)):
            h = 1e-6 * max(1.0, abs(float(t.detach()[idx])))
            args = [pos.detach(), vel.detach(), cov.detach(), flux.detach()]
            k = next(i for i, x in enumerate((pos, vel, cov, flux)) if x is t)
            up, dn = args[k].clone(), args[k].clone()
            up[idx] += h
            dn[idx] -= h
            a_up, a_dn = list(args), list(args)
            a_up[k], a_dn[k] = up, dn
            fd = (loss(*a_up) - loss(*a_dn)) / (2 * h)
            assert float(g[idx]) == pytest.approx(float(fd), rel=1e-5, abs=1e-6)
    # extended atom's covariance (a point's covariance gradient is not defined)
    h = 1e-7
    up, dn = cov.detach().clone(), cov.detach().clone()
    up[0, 0, 0] += h
    dn[0, 0, 0] -= h
    fd = (
        loss(pos.detach(), vel.detach(), up, flux.detach())
        - loss(pos.detach(), vel.detach(), dn, flux.detach())
    ) / (2 * h)
    assert float(cov.grad[0, 0, 0]) == pytest.approx(float(fd), rel=1e-4)


def test_surface_brightness_scales_by_pixels_per_square_arcsec() -> None:
    a = sf.SkyAtoms.from_points(
        torch.tensor([[0.0, 0.0]], dtype=F64), torch.tensor([5.0], dtype=F64)
    )
    counts = _exposure(0.0, 0.1, (30, 30), 1.0)
    sb = _exposure(0.0, 0.1, (30, 30), 1.0, surface_brightness=True)
    torch.testing.assert_close(sf.predict(a, sb), sf.predict(a, counts) * 100.0)


def test_noise_law_and_outlier_tail() -> None:
    nm = sf.NoiseModel(gain_inv=0.5, model_error=0.1, level=20.0, photon=10.0)
    v0 = torch.full((3,), 14.0, dtype=F64)
    mu = torch.tensor([30.0, 20.0, 0.0], dtype=F64)
    torch.testing.assert_close(
        nm.variance(v0, mu), torch.tensor([14.0 + 5.0 + 1.0, 14.0, 4.0], dtype=F64)
    )
    e = _exposure(0.0, 0.1, (10, 10), 1.0, noise=sf.NoiseModel(outlier_fraction=1e-3))
    e.data = torch.zeros((10, 10), dtype=F64)
    e.data[4, 4] = 50.0  # a cosmic ray, 50 sigma
    e.data[5, 5] = -50.0  # negative: never an outlier of the tail
    w = sf.noise_weights(e, torch.zeros((10, 10), dtype=F64), outliers=True)
    assert float(w[4, 4]) < 1e-100
    assert float(w[5, 5]) == 1.0 and float(w[0, 0]) == 1.0
    with pytest.raises(ValueError):
        sf.NoiseModel(outlier_fraction=1.0)


# ------------------------------------------------------------------ Fisher
@pytest.mark.parametrize("band", [0, 1])
def test_flux_fisher_by_probing_equals_brute_force(band: int) -> None:
    truth = _truth()
    exps = _three(truth)
    w = _weights(truth, exps)
    got = sf.flux_fisher(truth, exps, w, band).to_dense()
    cols = []
    for n in range(truth.n_atoms):
        one = truth.select(torch.tensor([n]))
        one = sf.SkyAtoms(
            one.position, one.velocity, one.covariance, torch.ones((1, 2), dtype=F64)
        )
        cols.append([sf.predict(one, e).detach() for e in exps])
    want = torch.zeros((5, 5), dtype=F64)
    for i in range(5):
        for j in range(5):
            want[i, j] = sum(
                float((w[k] * cols[i][k] * cols[j][k]).sum())
                for k, e in enumerate(exps)
                if e.band == band
            )
    torch.testing.assert_close(
        got, want, rtol=1e-12, atol=1e-12 * float(want.abs().max())
    )


def test_support_radius_bounds_the_rendered_light() -> None:
    psf = PSFModes.gaussian(1.4, oversample=4, half_width=8)
    r = Renderer(psf, (80, 80))
    cov = torch.tensor(
        [[[0.0, 0.0], [0.0, 0.0]], [[30.0, 8.0], [8.0, 10.0]]], dtype=F64
    )
    centers = torch.tensor([[40.3, 39.6], [40.0, 40.0]], dtype=F64)
    radius = r.support_radius(cov)
    yy, xx = torch.meshgrid(
        torch.arange(80, dtype=F64), torch.arange(80, dtype=F64), indexing="ij"
    )
    for i in range(2):
        img = r(centers[i : i + 1], cov[i : i + 1], torch.tensor([[1.0]], dtype=F64))
        far = torch.hypot(xx - centers[i, 0], yy - centers[i, 1]) >= radius[i]
        assert bool(far.any())
        assert float(img[far].abs().max()) < 1e-14


# ------------------------------------------------------------------ fluxes
def test_fit_fluxes_recovers_low_noise_fluxes_and_pedestals() -> None:
    truth = _truth()
    exps = _three(truth, noise=1e-3)
    w = _weights(truth, exps)
    start = sf.SkyAtoms(
        truth.position,
        truth.velocity,
        truth.covariance,
        torch.full((5, 2), 100.0, dtype=F64),
    )
    fit = sf.fit_fluxes(start, exps, w, tol=1e-6, max_iter=500)
    assert fit.converged and float(fit.kkt.max()) <= 1e-6
    torch.testing.assert_close(fit.atoms.flux, FLUX, rtol=1e-4, atol=0)
    torch.testing.assert_close(
        fit.backgrounds, torch.full((3,), 10.0, dtype=F64), rtol=0, atol=1e-4
    )


def test_fit_fluxes_keeps_fluxes_non_negative_and_fixed_pedestals() -> None:
    truth = _truth()
    ghost = sf.SkyAtoms.from_points(
        torch.tensor([[1.2, 1.1]], dtype=F64), torch.zeros((1, 2), dtype=F64)
    )
    exps = _three(truth, noise=1.0)
    for e in exps:
        e.background = False
        e.data = e.data - 10.0
    atoms = truth.concat(ghost)
    w = _weights(atoms, exps, 0.0)
    fit = sf.fit_fluxes(atoms, exps, w, backgrounds=torch.zeros(3, dtype=F64))
    assert fit.converged
    assert bool((fit.atoms.flux >= 0).all())
    assert float(fit.backgrounds.abs().max()) == 0.0
    # the true fluxes within a few sigma
    sigma = torch.stack(
        [
            sf.flux_fisher(fit.atoms, exps, w, b).to_dense().diagonal().rsqrt()
            for b in (0, 1)
        ],
        1,
    )
    assert float(((fit.atoms.flux[:5] - FLUX) / sigma[:5]).abs().max()) < 6.0


# ------------------------------------------------------------------ geometry
def test_refine_geometry_slides_positions_and_shapes_back() -> None:
    truth = _truth()
    exps = _three(truth, noise=1e-3)
    w = _weights(truth, exps)
    off = torch.tensor(
        [[0.012, -0.01], [-0.01, 0.008], [0.0, 0.015], [0.01, 0.01], [-0.012, 0.0]],
        dtype=F64,
    )
    cov = truth.covariance.clone()
    cov[3] = cov[3] * 1.3
    start = sf.SkyAtoms(truth.position + off, truth.velocity, cov, truth.flux)
    out, bg, models = sf.refine_geometry(start, exps, w, steps=60)
    torch.testing.assert_close(out.position, truth.position, rtol=0, atol=2e-4)
    torch.testing.assert_close(
        out.covariance[3], truth.covariance[3], rtol=0, atol=2e-4
    )
    assert bool(out.is_point[[0, 1, 2, 4]].all())
    torch.testing.assert_close(bg, torch.full((3,), 10.0, dtype=F64), rtol=0, atol=1e-3)


def test_refine_geometry_recovers_proper_motion() -> None:
    vel = torch.tensor([[0.05, -0.02], [0.0, 0.0]], dtype=F64)
    truth = sf.SkyAtoms.from_points(
        torch.tensor([[0.0, 0.0], [0.8, 0.5]], dtype=F64),
        torch.tensor([3000.0, 2000.0], dtype=F64),
        velocity=vel,
        epoch=2020.0,
    )
    exps = _observe(
        truth,
        [
            _exposure(0.1 * i, 0.06, (40, 44), 1.3, epoch=2018.0 + 2.0 * i)
            for i in range(3)
        ],
        noise=1e-2,
    )
    w = _weights(truth, exps)
    start = sf.SkyAtoms(
        truth.position, torch.zeros_like(vel), truth.covariance, truth.flux, 2020.0
    )
    out, _, _ = sf.refine_geometry(start, exps, w, steps=60, motion=True)
    torch.testing.assert_close(out.velocity, vel, rtol=0, atol=1e-4)


# ------------------------------------------------------------------ PSF
def test_fit_kernel_learns_a_wider_psf() -> None:
    truth = _truth()
    # two dithered exposures of one detector share one PSF
    exps = [
        _exposure(0.0, 0.06, (48, 52), 1.5, psf_sigma=1.1),
        _exposure(0.1, 0.06, (48, 52), 1.5, psf_sigma=1.1),
    ]
    truth_exps = [
        _exposure(0.0, 0.06, (48, 52), 1.5),
        _exposure(0.1, 0.06, (48, 52), 1.5),
    ]
    _observe(truth, truth_exps, noise=1e-2)
    shared = exps[0].renderer
    for e, t in zip(exps, truth_exps):
        e.renderer = shared
        e.data, e.variance = t.data, t.variance
    w = _weights(truth, exps)
    one_band = sf.SkyAtoms(
        truth.position, truth.velocity, truth.covariance, truth.flux[:, :1]
    )

    def chi2(bg) -> float:
        return sum(
            float((wi * (e.data - sf.predict(one_band, e, b)) ** 2).sum())
            for e, wi, b in zip(exps, w, bg)
        )

    bg0 = torch.full((2,), 10.0, dtype=F64)
    before = chi2(bg0)
    bg, _ = sf.fit_kernel(one_band, exps, w, backgrounds=bg0, steps=20)
    after = chi2(bg)
    assert after < 0.05 * before
    k = shared.kernel[0]
    assert float(k.sum()) == pytest.approx(shared.oversample**2, rel=1e-9)


# ------------------------------------------------------------------ discovery
def test_detect_finds_a_single_source_on_an_empty_model() -> None:
    truth = sf.SkyAtoms.from_points(
        torch.tensor([[0.31, -0.22]], dtype=F64),
        torch.tensor([[900.0, 500.0]], dtype=F64),
    )
    exps = _three(truth)
    empty = sf.SkyAtoms.empty(2)
    models = [torch.full(e.shape, 10.0, dtype=F64) for e in exps]
    w = [sf.noise_weights(e, m) for e, m in zip(exps, models)]
    births, peak = sf.detect(empty, exps, models, w)
    assert births.n_atoms == 1 and bool(births.is_point.all())
    torch.testing.assert_close(births.position, truth.position, rtol=0, atol=0.02)
    # the start of the flux fit: the matched filter at the nearest grid node
    torch.testing.assert_close(births.flux, truth.flux, rtol=0.2, atol=0)
    assert peak > 25.0


def test_prune_removes_a_duplicate_and_keeps_a_faint_companion() -> None:
    truth = sf.SkyAtoms.from_points(
        torch.tensor([[0.0, 0.0], [0.5, 0.3]], dtype=F64),
        torch.tensor([[2000.0, 2000.0], [120.0, 120.0]], dtype=F64),
    )
    exps = _three(truth)
    dup = sf.SkyAtoms.from_points(
        torch.tensor([[0.002, 0.0]], dtype=F64), torch.zeros((1, 2), dtype=F64)
    )
    atoms = truth.concat(dup)
    w = _weights(truth, exps)
    fit = sf.fit_fluxes(atoms, exps, w)
    kept, removed, min_gain = sf.prune(fit.atoms, exps, w)
    assert removed == 1 and kept.n_atoms == 2
    torch.testing.assert_close(kept.position[1], truth.position[1])
    assert min_gain > 5.0


def test_prune_survives_coincident_and_unseen_atoms() -> None:
    # two atoms at one place make a neighbour block singular, and an atom off every
    # exposure has an empty Fisher row: neither may break the gains of the others
    truth = sf.SkyAtoms.from_points(
        torch.tensor([[0.0, 0.0], [0.5, 0.3]], dtype=F64),
        torch.tensor([[2000.0, 2000.0], [120.0, 120.0]], dtype=F64),
    )
    exps = _three(truth)
    extra = sf.SkyAtoms.from_points(
        torch.tensor([[0.5, 0.3], [0.5, 0.3], [40.0, 40.0]], dtype=F64),
        torch.tensor([[10.0, 10.0], [10.0, 10.0], [5.0, 5.0]], dtype=F64),
    )
    atoms = truth.concat(extra)
    w = _weights(truth, exps)
    kept, removed, _ = sf.prune(atoms, exps, w)
    assert removed >= 1
    assert bool((kept.position.abs() < 10.0).all())  # the unseen atom goes first
    torch.testing.assert_close(kept.position[0], truth.position[0])


def test_collapse_makes_points_of_unearned_shapes_only() -> None:
    # a point source handed a width far below the pixel, and an extended source of two
    # pixels: the first becomes an exact point, the second keeps its shape
    cov = torch.zeros((2, 2, 2), dtype=F64)
    cov[1] = torch.eye(2, dtype=F64) * 0.12**2
    truth = sf.SkyAtoms.from_points(
        torch.tensor([[0.0, 0.0], [-0.9, 0.7]], dtype=F64),
        torch.tensor([[3000.0, 2500.0], [3000.0, 2500.0]], dtype=F64),
        covariance=cov,
    )
    exps = _three(truth)
    start_cov = cov.clone()
    start_cov[0] = torch.eye(2, dtype=F64) * 0.004**2
    start = sf.SkyAtoms(
        truth.position, truth.velocity, start_cov, truth.flux, truth.epoch
    )
    w = _weights(start, exps)
    fit = sf.fit_fluxes(start, exps, w)
    out, n = sf.collapse(fit.atoms, exps, fit.models, w)
    assert n == 1
    assert out.is_point.tolist() == [True, False]
    torch.testing.assert_close(out.covariance[1], cov[1])
    refit = sf.fit_fluxes(out, exps, w)
    n_pix = sum(int(e.valid.sum()) for e in exps)
    assert sf._chi2(exps, refit.models, w) <= sf._chi2(exps, fit.models, w)
    assert sf._chi2(exps, refit.models, w) / n_pix == pytest.approx(1.0, abs=0.05)


def test_fit_scene_recovers_the_scene_without_a_catalogue() -> None:
    truth = _truth()
    exps = _three(truth)
    res = sf.fit_scene(exps, n_bands=2, config=sf.SceneFitConfig(max_rounds=8))
    assert res.converged and res.stop_reason == "criterion"
    a = res.atoms
    assert a.n_atoms == 5
    d = torch.cdist(a.position, truth.position)
    match = d.argmin(dim=0)
    assert float(d.min(dim=0).values.max()) < 0.01  # arcsec, a fifth of a pixel
    rel = (a.flux[match] - FLUX).abs() / FLUX
    assert float(rel.max()) < 0.1
    n_pix = sum(int(e.valid.sum()) for e in exps)
    assert res.chi2 / n_pix == pytest.approx(1.0, abs=0.05)


def test_fit_scene_with_a_known_scene_needs_no_births() -> None:
    truth = _truth()
    exps = _three(truth)
    cfg = sf.SceneFitConfig(max_rounds=3, discover=False, refine=False)
    res = sf.fit_scene(exps, truth, config=cfg)
    assert res.converged and res.atoms.n_atoms == 5
    assert res.history[0]["born"] == 0


# ------------------------------------------------------------------ validation and devices
def test_inputs_fail_closed() -> None:
    e = _exposure(0.0, 0.1, (10, 10), 1.0)
    with pytest.raises(ValueError):
        sf.SkyAtoms(
            torch.zeros((2, 2)),
            torch.zeros((2, 2)),
            torch.zeros((2, 2, 2)),
            torch.zeros((3, 1)),
        )
    with pytest.raises(ValueError):
        sf.Exposure(torch.zeros((9, 10)), torch.ones((9, 10)), e.renderer, e.projection)
    with pytest.raises(TypeError):
        sf.Exposure(torch.zeros((10, 10)), torch.ones((10, 10)), e.renderer, object())
    with pytest.raises(ValueError):
        sf.fit_fluxes(
            sf.SkyAtoms.empty(1),
            [_exposure(0.0, 0.1, (10, 10), 1.0, band=1)],
            [torch.ones((10, 10))],
        )
    with pytest.raises(ValueError):
        sf.SceneFitConfig(k_sigma=0.0)
    # masked and non-finite pixels carry no weight
    data = torch.zeros((10, 10), dtype=F64)
    data[2, 3] = math.nan
    mask = torch.ones((10, 10), dtype=torch.bool)
    mask[0, 0] = False
    e2 = sf.Exposure(
        data, torch.ones((10, 10), dtype=F64), e.renderer, e.projection, mask=mask
    )
    w = sf.noise_weights(e2, torch.zeros((10, 10), dtype=F64))
    assert float(w[2, 3]) == 0.0 and float(w[0, 0]) == 0.0 and float(w[5, 5]) == 1.0


def test_fits_on_each_device_like_cpu(compute_device: torch.device) -> None:
    truth = _truth()
    cpu = _three(truth)
    w_cpu = _weights(truth, cpu)
    want = sf.fit_fluxes(truth, cpu, w_cpu)
    exps = []
    for e in cpu:
        r = Renderer(
            e.renderer.psf, e.shape, device=compute_device, dtype=torch.float32
        )
        exps.append(
            sf.Exposure(
                e.data.float(), e.variance.float(), r, e.projection, band=e.band
            )
        )
    atoms = truth.to(compute_device, torch.float32)
    w = [sf.noise_weights(e, sf.predict(atoms, e, 10.0).detach()) for e in exps]
    got = sf.fit_fluxes(atoms, exps, w, tol=1e-3)
    assert got.atoms.flux.device.type == compute_device.type
    torch.testing.assert_close(
        got.atoms.flux.cpu().double(), want.atoms.flux, rtol=1e-3, atol=0.5
    )
