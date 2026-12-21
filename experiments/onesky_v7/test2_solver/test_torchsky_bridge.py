"""Small independent checks for the v7 native detector adapter."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from torchsky.map.operators.brighter_fatter import (
    BrighterFatterCalibration,
    ccd_brighter_fatter,
)
from torchsky.map.operators.continuous_response import (
    AchromaticPixelResponse,
    InterpolatedSpectralPixelResponse,
)
from torchsky.map.operators.epsf import GaussianPixelResponse

from stage1_solver import (
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _render_exposure,
)
from torchsky_bridge import SkyNodes, bind_visit
from psf_models import make_gaussian_optical_psf
from ref_f6 import exact_erf_pixel_gaussian_2d

DT = torch.float64
WAVE = torch.tensor([4600.0, 8100.0], dtype=DT)


def _atoms():
    # Extended component between two point entries tests reduction to original
    # atom order. The faint point remains constant across the two visits.
    return SkyAtoms(
        pos_sky=np.array([[-0.15, -0.023], [0.29, 0.14], [-0.042, 0.04]]),
        vel_sky=np.array([[0.013, -0.006], [0.0, 0.0], [0.0, 0.0]]),
        cov_sky=np.array([np.zeros((2, 2)), np.eye(2) * 0.05**2, np.zeros((2, 2))]),
        is_point=np.array([True, False, True]),
        weights=np.array([[87.0, 65.0], [12.0, 23.0], [21.0, 21.0]]),
        birth_order=np.zeros(3, dtype=int),
    )


def _exp(index=0):
    shape = (13, 15) if index == 0 else (17, 19)
    mask = np.ones(shape, dtype=bool)
    mask[shape[0] // 2, shape[1] // 2 - 1] = False
    return ExposureSpec(
        name=f"visit{index}",
        y=np.full(shape, np.nan),
        var0=np.full(shape, np.nan),
        mask=mask,
        basis=make_gaussian_optical_psf(0.86 + 0.08 * index),
        wcs=LinearTangentWCS(
            *shape,
            pix_scale_arcsec=0.105 + 0.045 * index,
            rot_rad=0.35 * index,
            shift_pix=(0.23 * index, -0.36 * index),
        ),
        band_idx=index,
        epoch_yr=2019.5 + 3 * index,
        surface_brightness=bool(index),
    )


def _kernel(width):
    return AchromaticPixelResponse(
        GaussianPixelResponse(torch.as_tensor(width, dtype=DT))
    )


def _bind(nodes, exp, width, **kwargs):
    return bind_visit(
        nodes,
        exp,
        _kernel(width),
        wavelength_angstrom=WAVE[:1],
        wavelength_measure=torch.ones(1, dtype=DT),
        **kwargs,
    )


def _reference(atoms, exp, width, flux):
    centers = exp.wcs.sky_to_pixel(
        atoms.pos_sky + atoms.vel_sky * (exp.epoch_yr - 2020)
    )
    scale = exp.wcs.pix_scale_arcsec
    image = np.zeros_like(exp.y)
    for i, (px, py) in enumerate(centers):
        variance = width**2 + atoms.cov_sky[i, 0, 0] / scale**2
        image += flux[i] * exact_erf_pixel_gaussian_2d(
            *image.shape, px, py, variance, variance
        )
    return image / scale**2 if exp.surface_brightness else image


@pytest.mark.parametrize("index", [0, 1])
def test_native_against_erf_and_independent_fft(index):
    atoms, exp = _atoms(), _exp(index)
    width = 0.86 + 0.08 * index
    sky = SkyNodes.from_atoms(atoms, epoch_yr=2020, order=14)
    visit = _bind(sky, exp, width)
    band = atoms.weights[:, index]
    flux = torch.tensor(band[:, None])
    oracle = _reference(atoms, exp, width, band)
    native = visit.forward(flux).numpy()
    assert not np.any(native[~exp.mask])
    np.testing.assert_allclose(native[exp.mask], oracle[exp.mask], rtol=1e-9, atol=1e-9)
    # F6 uses a finite, sampled Gaussian optical basis and its own pixel box.
    fft = _render_exposure(atoms, exp, 0.0, Stage1Config(), t0_yr=2020)
    err = np.linalg.norm(fft - oracle) / np.linalg.norm(oracle)
    print(
        f"{index=} native_max={np.max(np.abs(native[exp.mask] - oracle[exp.mask])):.3g} fft_relative_l2={err:.4g}"
    )
    assert err < 2e-4
    np.testing.assert_allclose(
        visit.incident(flux).numpy() * visit.inverse_area.numpy(), oracle, atol=1e-9
    )
    assert native.sum() < oracle.sum()


def test_two_instruments_one_spectrum_with_exact_adjoint_and_colour_cancellation():
    atoms = _atoms()
    sky = SkyNodes.from_atoms(atoms, epoch_yr=2020, order=10)
    spectra = torch.tensor(atoms.weights, requires_grad=True)
    for index in (0, 1):
        exp = _exp(index)
        widths = (0.84 + 0.18 * index, 1.09 - 0.14 * index)
        kernel = InterpolatedSpectralPixelResponse(
            WAVE, tuple(_kernel(w) for w in widths)
        )
        measure = torch.tensor([0.45 + 0.1 * index, 0.85 - 0.12 * index], dtype=DT)
        visit = bind_visit(
            sky,
            exp,
            kernel,
            wavelength_angstrom=WAVE,
            wavelength_measure=measure,
            source_chunk_size=37,
            detector_chunk_size=45,
        )
        truth = sum(
            _reference(atoms, exp, w, atoms.weights[:, j] * measure[j].item())
            for j, w in enumerate(widths)
        )
        image = visit.forward(spectra)
        np.testing.assert_allclose(
            image.detach().numpy()[exp.mask], truth[exp.mask], atol=1e-7
        )
        dual = torch.cos(torch.arange(image.numel(), dtype=DT)).reshape(image.shape)
        inner = (image * dual).sum()
        adj = visit.adjoint(dual.masked_fill(~visit.mask, torch.nan))
        torch.testing.assert_close(inner, (adj * spectra).sum())
        torch.testing.assert_close(adj, torch.autograd.grad(inner, spectra)[0])
        torch.testing.assert_close(
            visit.forward(torch.stack([spectra, -spectra])).sum(0),
            torch.zeros_like(image),
        )


def test_full_distortion_at_quadrature_nodes_and_per_pixel_area():
    atoms = _atoms()
    exp = _exp(1)
    sky = SkyNodes.from_atoms(atoms, epoch_yr=2020, order=9)
    flux = torch.tensor([[0.0], [7.0], [0.0]], dtype=DT)

    def curved(q):
        x, y = (q - q.new_tensor(atoms.pos_sky[1])).unbind(-1)
        return torch.stack((9 + 6 * x + 100 * y.square(), 8 + 6 * y), dim=-1)

    area = torch.linspace(0.02, 0.03, exp.y.size, dtype=DT).reshape(exp.y.shape)
    with pytest.raises(ValueError, match="areas"):
        _bind(sky, exp, 0.9, project=curved)
    op = _bind(sky, exp, 0.9, project=curved, pixel_area_arcsec2=area)
    unmasked = op.incident(flux)
    torch.testing.assert_close(
        op.forward(flux) * area, unmasked.masked_fill(~op.mask, 0.0)
    )
    # E[x + 100 y²] shifts a zero-centred Gaussian by 100 Var(y).
    # A Jacobian evaluated only at its centre predicts zero shift.
    center_x = (unmasked * torch.arange(exp.y.shape[1])).sum() / unmasked.sum()
    assert abs(center_x.item() - 9.25) < 2e-5


def test_motion_shutter_and_brighter_fatter_use_unmasked_full_scene():
    atoms = _atoms()
    exp = _exp()
    sky = SkyNodes.from_atoms(atoms, epoch_yr=2020, order=4)
    visits = [_bind(sky, replace(exp, epoch_yr=t), 0.81) for t in (2019.0, 2021.0)]
    rates = torch.tensor(atoms.weights[:, :1], requires_grad=True)
    dt = rates.new_tensor([0.4, 0.6])
    cal = BrighterFatterCalibration(0.002, 0.003)

    def model(source):
        arrivals = torch.stack([op.incident(source) + 1.0 for op in visits])
        wells = ccd_brighter_fatter(arrivals, dt, cal)
        return visits[0].observe(wells.collected_electrons)

    arrivals = torch.stack([op.incident(rates) + 1.0 for op in visits])
    assert not torch.equal(arrivals[0], arrivals[1])
    early_mask = arrivals.masked_fill(~visits[0].mask, 0.0)
    wrong = visits[0].observe(
        ccd_brighter_fatter(early_mask, dt, cal).collected_electrons
    )
    assert (model(rates) - wrong).abs().max().item() > 1e-4
    assert torch.autograd.gradcheck(model, (rates,), fast_mode=True)


def test_position_velocity_and_psf_gradient_and_empty_sky():
    atoms, exp = _atoms(), _exp()
    sky = SkyNodes.from_atoms(atoms, epoch_yr=2020, order=4)
    flux = torch.tensor(atoms.weights[:, :1])

    def render(x, v, width):
        return _bind(replace(sky, position=x, velocity=v), exp, width).forward(flux)

    assert torch.autograd.gradcheck(
        render,
        (
            sky.position.requires_grad_(),
            sky.velocity.requires_grad_(),
            torch.tensor(0.88, dtype=DT, requires_grad=True),
        ),
        fast_mode=True,
    )
    empty = SkyNodes.from_atoms(SkyAtoms.empty(1), epoch_yr=2020, order=2)
    op = _bind(empty, exp, 0.9)
    assert not op.forward(torch.empty(0, 1, dtype=DT)).any()
    assert op.adjoint(torch.ones(exp.y.shape, dtype=DT)).shape == (0, 1)
    with pytest.raises(ValueError, match="covariance"):
        atoms.cov_sky[1, 0, 0] = -1.0
        SkyNodes.from_atoms(atoms, epoch_yr=2020, order=3)


def test_fit_predicts_a_different_visit_without_its_pixels():
    from torchsky_bridge import VisitData, fit_shared_spectra

    atoms = _atoms()
    nodes = SkyNodes.from_atoms(atoms, epoch_yr=2020, order=10)
    truth = torch.tensor([59.0, 21.0, 31.0, -12.0], dtype=DT)
    colour = torch.tensor([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]], dtype=DT)
    inputs = []
    full_matrix = []
    for j, phase in enumerate([-1.0, 0.1, 0.7, -0.45]):
        exp = _exp(j % 2)
        exp.epoch_yr = 2019.0 + 0.75 * j
        wid = 0.84 + 0.05 * j
        basis = torch.zeros((4, 3, 2), dtype=DT)
        basis[torch.arange(3), torch.arange(3)] = colour
        basis[3, 0] = phase * colour[0]
        measure = torch.tensor([0.9, 0.35 + j * 0.2], dtype=DT)
        kernel = InterpolatedSpectralPixelResponse(
            WAVE, (_kernel(wid), _kernel(wid + 0.14))
        )
        visit = bind_visit(
            nodes, exp, kernel, wavelength_angstrom=WAVE, wavelength_measure=measure
        )
        incident = torch.einsum("k,knl->nl", truth, basis) * measure
        # Generate detector truth independently with analytic error functions.
        image = torch.tensor(
            sum(
                _reference(atoms, exp, wid + b * 0.14, incident[:, b].numpy())
                for b in range(2)
            )
        )
        if j == 3:
            held = (visit, basis, image)
            continue
        data = (image + 4 * j - 3).masked_fill(~visit.mask, torch.nan)
        precision = torch.full_like(image, j + 1).masked_fill(~visit.mask, torch.nan)
        inputs.append(VisitData(visit, basis, data, precision))
        shared = visit.forward(basis)[:, visit.mask].mT
        private = torch.eye(3, dtype=DT)[j].expand(len(shared), 3)
        full_matrix.append(torch.cat((shared, private), dim=1) * np.sqrt(j + 1))
    result = fit_shared_spectra(inputs)
    reverse = fit_shared_spectra(inputs[::-1])
    torch.testing.assert_close(result.coefficients, truth, rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(result.offsets, truth.new_tensor([-3, 1, 5]))
    torch.testing.assert_close(result.coefficients, reverse.coefficients)
    A = torch.cat(full_matrix)
    torch.testing.assert_close(result.covariance, torch.linalg.inv(A.mT @ A)[:4, :4])
    visit, basis, oracle = held
    prediction = visit.forward(torch.einsum("k,knl->nl", result.coefficients, basis))
    torch.testing.assert_close(
        prediction[visit.mask], oracle[visit.mask], rtol=1e-7, atol=1e-7
    )
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_shared_spectra(inputs[:1])


def test_photon_prediction_keeps_optical_losses_and_empirical_gradients():
    from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
    from torchsky.map.operators.psf_optical import FocalPlanePSF
    from torchsky.map.operators.waveoptics import fraunhofer_image

    # Weak illumination on a finite aperture. A uniform amplitude mask
    # transmits 0.6**2 in energy. Do not renormalize the surviving photons.
    exp = _exp()
    atoms = _atoms()
    atoms.cov_sky[:] = 0
    atoms.is_point[:] = True
    sky = SkyNodes.from_atoms(atoms, epoch_yr=2020, order=2)
    flux = torch.tensor([[0.12], [0.03], [0.08]], dtype=DT)
    pupil = torch.ones((6, 6), dtype=DT)
    wave = WAVE[:1]
    image = fraunhofer_image(
        pupil,
        torch.zeros_like(pupil),
        wave[0] * 1e-10,
        pupil_pitch_m=0.005,
        focal_plane_mask=0.6 * pupil,
    )
    psf = FocalPlanePSF.from_fraunhofer(
        image, focal_length_m=2.0, reference_energy=pupil.square().sum()
    )
    response = AchromaticPixelResponse(
        psf.pixel_response(pupil.new_tensor([30e-6, 30e-6]))
    )
    optical = bind_visit(
        sky,
        exp,
        response,
        wavelength_angstrom=wave,
        wavelength_measure=wave.new_ones(1),
    )
    torch.testing.assert_close(optical.incident(flux).sum(), flux.sum() * 0.36)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        model = EmpiricalNeuralPSF(
            knot_shape=(7, 7),
            condition_features=1,
            detector_count=2,
            initial_core_sigma=0.7,
        ).double()

    def learned(pix, at, lam, *, detector_footprint):
        assert detector_footprint is None
        return model(
            pix,
            at,
            condition=((lam - 6500) / 2000)[..., None],
            detector_index=torch.tensor(0),
        )

    visit = bind_visit(
        sky,
        exp,
        learned,
        wavelength_angstrom=wave,
        wavelength_measure=wave.new_tensor([0.36]),
    )
    # An exact Poisson log likelihood at one detected photon and otherwise
    # empty pixels still propagates information into the detector model.
    rate = visit.forward(flux)[visit.mask] + 0.001
    counts = torch.zeros_like(rate)
    counts[rate.detach().argmax()] = 1
    loss = (rate - torch.xlogy(counts, rate)).sum()
    gradient = torch.autograd.grad(loss, model.output_layer.bias)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
