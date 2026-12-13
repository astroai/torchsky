"""Native-pixel normalization, gradients, and held-out empirical learning."""

import math

import pytest
import torch

from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
from torchsky.map.operators.epsf import SplinePixelResponse


def _stamp(radius, reference):
    axis = torch.arange(-radius, radius + 1, dtype=reference.dtype)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((x.flatten(), y.flatten()), dim=-1)


def test_native_integration_matches_scalar_spline_and_retains_crop_loss() -> None:
    model = EmpiricalNeuralPSF(knot_shape=(4, 7), oversampling=2).double()
    stars = torch.tensor(
        [[[-0.23, -0.42]], [[0.49, 0.05]], [[0.05, 0.49]]], dtype=torch.float64
    )
    pixels = _stamp(4, stars)
    neutral = model(pixels, stars)
    torch.testing.assert_close(neutral[0].sum(), stars.new_tensor(1.0))
    assert ((neutral >= 0) & (neutral <= 1)).all()
    with torch.no_grad():
        model.output_layer.bias.copy_(torch.linspace(-1.0, 0.7, 28, dtype=stars.dtype))
    masses = model.output_layer.bias.softmax(0).reshape(4, 7)
    scalar = SplinePixelResponse(masses, oversampling=2, center_on_mass=True)
    expected = scalar(pixels - stars)
    actual = model.pixel_fractions(pixels, stars)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(dim=-1), stars.new_ones(3))
    assert (model(stars, stars)[:, 0] < 1).all()


def test_reference_grid_matches_scalar_response_and_scaled_logit_gradients() -> None:
    masses = torch.tensor(
        [[0.002, 0.14, 0.023], [0.34, 0.61, 0.07]], dtype=torch.float64
    )
    seed = masses.clone().requires_grad_()
    model = EmpiricalNeuralPSF(
        knot_shape=(2, 3), oversampling=1, reference_mass_yx=seed
    )
    with torch.no_grad():
        seed.fill_(1.0)
    pixels = _stamp(4, masses)
    centre = masses.new_tensor([0.23, -0.41])
    offsets = pixels - centre
    residual = masses.new_zeros(masses.shape, requires_grad=True)
    for value in (0.0, 0.015):
        with torch.no_grad():
            residual.fill_(value)
            model.output_layer.bias.copy_(residual.flatten())
        logits = masses.log() + residual * (masses.max() / masses).sqrt()
        expected = SplinePixelResponse(
            logits.flatten().softmax(0).view_as(masses),
            oversampling=1,
            center_on_mass=True,
        )(offsets)
        actual = model(pixels, centre)
        torch.testing.assert_close(actual, expected)
        grad = torch.autograd.grad(actual.square().sum(), model.output_layer.bias)[0]
        oracle = torch.autograd.grad(expected.square().sum(), residual)[0]
        torch.testing.assert_close(grad, oracle.flatten())
    restored = EmpiricalNeuralPSF(
        knot_shape=(2, 3), oversampling=1, reference_mass_yx=torch.ones_like(masses)
    )
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(pixels, centre), actual)
    assert not model.reference_mass_yx.requires_grad
    assert "reference_mass_yx" not in EmpiricalNeuralPSF().state_dict()


def test_reference_grid_rejects_invalid_mass_and_incompatible_initializations() -> None:
    for bad in (torch.ones(2, 2), torch.zeros(2, 3), torch.full((2, 3), torch.inf)):
        with pytest.raises(ValueError, match="reference_mass_yx"):
            EmpiricalNeuralPSF(knot_shape=(2, 3), reference_mass_yx=bad)
    for kwargs in (dict(wing_knot_shape=(3, 3)), dict(initial_core_sigma=1.0)):
        with pytest.raises(ValueError, match="reference_mass_yx"):
            EmpiricalNeuralPSF(reference_mass_yx=torch.ones(13, 13), **kwargs)


def test_retains_gradients_to_source_and_external_encoder() -> None:
    torch.manual_seed(414)
    bounds = torch.tensor([[0.0, 0.0], [10.0, 10.0]], dtype=torch.float64)
    model = EmpiricalNeuralPSF(
        knot_shape=(5, 5),
        oversampling=2,
        condition_features=3,
        detector_bounds_xy=bounds,
    )
    with torch.no_grad():
        model.output_layer.weight.normal_(std=0.2)
    source = torch.tensor([5.27, 4.43], dtype=bounds.dtype, requires_grad=True)
    encoder = torch.nn.Linear(2, 3, dtype=bounds.dtype)
    metadata = bounds.new_tensor([0.3, 0.2])
    pixels = _stamp(2, source) + source.detach().floor()
    condition = encoder(metadata)
    image = model(pixels, source, condition=condition)
    loss = (image * pixels[:, 0].square()).sum()
    gradients = torch.autograd.grad(
        loss, (source, encoder.weight, model.output_layer.weight)
    )
    for gradient in gradients:
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    with pytest.raises(ValueError, match="condition exactly"):
        model(pixels, source)
    with pytest.raises(ValueError, match="within detector_bounds"):
        model(pixels, source + 20, condition=condition)


def test_multiscale_native_pixels_match_independent_dense_integrals() -> None:
    model = EmpiricalNeuralPSF(
        knot_shape=(3, 2),
        oversampling=3,
        wing_knot_shape=(5, 4),
        wing_knot_spacing=2.7,
        initial_wing_fraction=0.2,
        detector_bounds_xy=torch.tensor([[-1, -1], [1, 1]], dtype=torch.float64),
    )
    initial = model.output_layer.bias.softmax(0)
    torch.testing.assert_close(initial[6:].sum(), initial.new_tensor(0.2))
    with torch.no_grad():
        model.output_layer.bias.add_(torch.linspace(-1, 1.3, initial.numel()))
    source = initial.new_tensor([0.46, -0.29], requires_grad=True)
    pixels = _stamp(10, source)
    mass = model.output_layer.bias.softmax(0)

    def grid(rows, columns, spacing):
        y = (torch.arange(rows, dtype=source.dtype) - (rows - 1) / 2) * spacing
        x = (torch.arange(columns, dtype=source.dtype) - (columns - 1) / 2) * spacing
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((xx.flatten(), yy.flatten()), dim=-1)

    knots = torch.cat((grid(3, 2, 1 / 3), grid(5, 4, 2.7)))
    widths = source.new_tensor([1 / 3] * 6 + [2.7] * 20)
    offsets = pixels[:, None] - source - (knots - mass @ knots)

    def primitive(x):
        return (
            0.5 * (x + 1).relu().square()
            - x.relu().square()
            + 0.5 * (x - 1).relu().square()
        )

    upper, lower = ((offsets + edge) / widths[:, None] for edge in (0.5, -0.5))
    expected = (primitive(upper) - primitive(lower)).prod(-1) @ mass
    actual = model(pixels, source)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual.sum(), source.new_tensor(1.0))
    assert model(_stamp(2, source), source).sum() < 0.95
    outer = pixels[:, 0] > 2
    grad = torch.autograd.grad(actual[outer].sum(), model.output_layer.bias)[0]
    assert grad[:6].abs().max() > 0 and grad[6:].abs().max() > 0


def test_core_only_state_dict_loads_without_wing_parameters() -> None:
    model = EmpiricalNeuralPSF(knot_shape=(5, 5), oversampling=2)
    assert all(
        "wing" not in name and "detector_embedding" not in name
        for name in model.state_dict()
    )
    with pytest.raises(ValueError, match="coarser than the core"):
        EmpiricalNeuralPSF(wing_knot_shape=(3, 3), wing_knot_spacing=0.1)


def test_gaussian_initialization_preserves_the_wing_fraction() -> None:
    with pytest.raises(ValueError, match="initial_core_sigma"):
        EmpiricalNeuralPSF(initial_core_sigma=0)
    model = EmpiricalNeuralPSF(
        knot_shape=(5, 5),
        oversampling=2,
        wing_knot_shape=(3, 3),
        wing_knot_spacing=2.3,
        initial_core_sigma=0.8,
        initial_wing_fraction=0.07,
    )
    mass = model.output_layer.bias.softmax(0)
    coordinates = torch.arange(-2, 3) / 2
    expected = (-0.5 * (coordinates / 0.8).square()).softmax(0)
    torch.testing.assert_close(mass[:25].reshape(5, 5), 0.93 * expected.outer(expected))
    torch.testing.assert_close(mass[25:].sum(), mass.new_tensor(0.07))


def test_detector_offsets_are_centered_differentiable_and_preserve_flux() -> None:
    model = EmpiricalNeuralPSF(
        knot_shape=(5, 5), hidden_features=2, detector_count=2, condition_features=1
    ).double()
    condition = torch.tensor([[0.7]], dtype=torch.float64, requires_grad=True)
    source = condition.new_tensor([[0.4, -0.1]])
    pixels = _stamp(4, source)
    indices = torch.tensor([[0], [1]])
    initial = model(pixels, source, condition=condition, detector_index=indices)
    torch.testing.assert_close(initial[0], initial[1])
    assert model.detector_deviation_penalty().item() == 0
    embedding = model.detector_embedding
    assert embedding is not None
    with torch.no_grad():
        model.input_layer.weight.fill_(0.2)
        model.input_layer.bias.zero_()
        model.output_layer.weight.zero_()
        model.output_layer.weight[12, 0] = 1
        embedding.weight[:, 0] = condition.new_tensor([-0.8, 0.8])
    profile = model(pixels, source, condition=condition, detector_index=indices)
    torch.testing.assert_close(profile.sum(dim=-1), condition.new_ones(2))
    assert (profile >= 0).all()
    central = pixels[:, 0].eq(0) & pixels[:, 1].eq(0)
    peak = profile[:, central]
    assert peak[1] > peak[0]
    expected_penalty = condition.new_tensor((0.8**2 / 25) * (1 - 1 / 25))
    torch.testing.assert_close(model.detector_deviation_penalty(), expected_penalty)
    grad_condition, grad_offset = torch.autograd.grad(
        (peak[0] * 2 + peak[1]).sum(), (condition, embedding.weight)
    )
    assert grad_condition.abs().max() > 0 and grad_offset.abs().max() > 0
    torch.testing.assert_close(grad_offset.sum(dim=0), condition.new_zeros(2))

    with torch.no_grad():
        embedding.weight.add_(condition.new_tensor([0.5, 1.2]))
    prediction = model(pixels, source, condition=condition, detector_index=indices)
    torch.testing.assert_close(prediction, profile)
    torch.testing.assert_close(model.detector_deviation_penalty(), expected_penalty)
    with pytest.raises(ValueError, match="provide detector_index exactly"):
        model(pixels, source, condition=condition)
    for invalid in (torch.tensor(-1), torch.tensor(2), torch.tensor(0.0)):
        with pytest.raises(ValueError, match="detector_index must be torch.long"):
            model(pixels, source, condition=condition, detector_index=invalid)


def test_multiscale_detector_fit_recovers_held_out_native_profiles(
    record_property,
) -> None:
    torch.manual_seed(71)
    detector_delta = torch.tensor(
        [[0.19, -0.07], [-0.13, 0.04], [0.04, 0.13], [-0.10, -0.10]]
    )
    pixels = _stamp(5, detector_delta)

    def sample(fields, phases):
        detector, field, phase = torch.meshgrid(
            torch.arange(4),
            torch.arange(len(fields)),
            torch.arange(len(phases)),
            indexing="ij",
        )
        detector = detector.flatten()
        field = fields[field.flatten()]
        center = phases[phase.flatten(), None, :]
        sigma = (
            detector_delta[detector]
            + field * field.new_tensor([0.24, -0.2])
            + field.new_tensor([0.94, 0.86])
        )
        displacement = field.new_tensor([0.85, -0.7])
        wing_fraction = 0.12

        def integrated_gaussian(offset, width):
            delta = pixels - center - offset
            scale = width[:, None, :] * math.sqrt(2)
            return (
                0.5
                * (torch.erf((delta + 0.5) / scale) - torch.erf((delta - 0.5) / scale))
            ).prod(-1)

        # The independent continuous Gaussian mixture has zero overall
        # centroid and an asymmetric, detector-dependent response.
        truth = (1 - wing_fraction) * integrated_gaussian(
            -wing_fraction / (1 - wing_fraction) * displacement, sigma
        ) + wing_fraction * integrated_gaussian(displacement, 1.8 * sigma)
        return center, field[:, None, :], detector[:, None], truth

    training = sample(
        torch.tensor([[-0.8, -0.8], [-0.8, 0.8], [0.8, -0.8], [0.8, 0.8]]),
        torch.tensor([[-0.4, -0.1], [0.05, 0.38], [0.3, -0.35]]),
    )
    held_out = sample(
        torch.tensor([[-0.55, 0.2], [0.15, -0.4], [0.45, 0.5]]),
        torch.tensor([[-0.23, 0.1], [0.22, 0.33]]),
    )
    model = EmpiricalNeuralPSF(
        knot_shape=(15, 15),
        oversampling=2,
        condition_features=2,
        detector_count=4,
        initial_core_sigma=1,
        wing_knot_shape=(5, 5),
        wing_knot_spacing=2,
        initial_wing_fraction=0.06,
    )

    def error(sources, conditions, detectors, truth):
        predicted = model(
            pixels, sources, condition=conditions, detector_index=detectors
        )
        return (predicted - truth).square().mean()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(95):
        optimizer.zero_grad()
        loss = error(*training) + 2e-7 * model.detector_deviation_penalty()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        held_rmse = error(*held_out).sqrt()
        phase, field, detector, truth = held_out
        swapped_rmse = error(phase, field, (detector + 1) % 4, truth).sqrt()
    record_property("heldout_mosaic_fraction_rmse", held_rmse.item())
    record_property("swapped_detector_fraction_rmse", swapped_rmse.item())
    assert held_rmse < 0.0015
    assert held_rmse < 0.35 * swapped_rmse


def _simulate_images(anchors, phases, conditions, stamp):
    anchor_i, phase_i, condition_i = torch.meshgrid(
        torch.arange(anchors.shape[0]),
        torch.arange(phases.shape[0]),
        torch.arange(conditions.shape[0]),
        indexing="ij",
    )
    anchor = anchors[anchor_i.flatten()]
    source = anchor + phases[phase_i.flatten()]
    condition = conditions[condition_i.flatten(), None, None]
    pixels = anchor[:, None, :] + stamp
    offset = pixels - source[:, None, :]
    fields = (source / 32.0) - 1.0
    label = condition[:, 0, 0]
    # An independently specified, continuous family generates true detector
    # counts by integrating an elliptical Gaussian mixture over each pixel.
    core = torch.stack(
        (
            0.65 + 0.23 * fields[:, 0] + 0.12 * label,
            0.73 - 0.18 * fields[:, 1] - 0.13 * label,
        ),
        dim=-1,
    )

    def integrated_gaussian(width):
        k = math.sqrt(2.0) * width[:, None, :]
        return (
            0.5 * (torch.erf((offset + 0.5) / k) - torch.erf((offset - 0.5) / k))
        ).prod(-1)

    fractions = 0.91 * integrated_gaussian(core) + 0.09 * integrated_gaussian(
        core * 1.6
    )
    return pixels, source[:, None, :], condition, fractions


def test_data_only_training_generalizes_to_unseen_native_phases_fields_and_conditions(
    record_property,
) -> None:
    torch.manual_seed(3167)
    bounds = torch.tensor([[0.0, 0.0], [64.0, 64.0]])
    stamp = _stamp(4, bounds)
    train = _simulate_images(
        bounds.new_tensor([[9, 9], [9, 54], [54, 9], [54, 54]]),
        bounds.new_tensor([[0.06, 0.13], [0.41, 0.73], [0.76, 0.32], [0.32, 0.49]]),
        bounds.new_tensor([-1, 0, 1]),
        stamp,
    )
    withheld = _simulate_images(
        bounds.new_tensor([[21, 23], [37, 41], [47, 16]]),
        bounds.new_tensor([[0.21, 0.51], [0.54, 0.27], [0.88, 0.87]]),
        bounds.new_tensor([-0.6, 0.55]),
        stamp,
    )
    model = EmpiricalNeuralPSF(
        knot_shape=(17, 17),
        oversampling=3,
        hidden_features=20,
        condition_features=1,
        detector_bounds_xy=bounds,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
    generator = torch.Generator().manual_seed(418)
    flux = 50000.0
    sky = 15.0
    counts = torch.poisson(flux * train[3] + sky, generator=generator)
    observed = (counts - sky) / flux

    def predict(data):
        return model(data[0], data[1], condition=data[2])

    with torch.no_grad():
        initial_rmse = (predict(withheld) - withheld[3]).square().mean().sqrt()
    for _ in range(150):
        optimizer.zero_grad()
        loss = (predict(train) - observed).square().mean()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        prediction = predict(withheld)
        rmse = (prediction - withheld[3]).square().mean().sqrt()
        flipped_condition = (
            withheld[2].reshape(-1, 2, 1, 1).flip(1).reshape_as(withheld[2])
        )
        flipped_prediction = model(
            withheld[0], withheld[1], condition=flipped_condition
        )
        flipped_rmse = (flipped_prediction - withheld[3]).square().mean().sqrt()
    record_property("initial_native_pixel_fraction_rmse", initial_rmse.item())
    record_property("heldout_native_pixel_fraction_rmse", rmse.item())
    record_property("flipped_condition_native_pixel_fraction_rmse", flipped_rmse.item())
    assert rmse < 0.0035, (
        f"held-out fraction RMSE {rmse.item():.6f} (initial {initial_rmse.item():.6f})"
    )
    assert rmse < initial_rmse * 0.12
    assert rmse < flipped_rmse * 0.5
    torch.testing.assert_close(
        prediction.sum(dim=-1), prediction.new_ones(prediction.shape[0])
    )


@pytest.mark.parametrize("wings", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cartesian_psf_values_and_derivatives_match_point_queries(wings, dtype):
    rng = torch.Generator().manual_seed(175)
    model = EmpiricalNeuralPSF(
        knot_shape=(6, 7),
        oversampling=2,
        wing_knot_shape=(3, 4) if wings else None,
        wing_knot_spacing=2.5,
        detector_count=3,
        condition_features=3,
        detector_feature_indices=(2, 0),
    ).to(dtype=dtype)
    with torch.no_grad():
        for par in model.parameters():
            par.normal_(std=0.13, generator=rng)
    source = torch.tensor(
        [[0.231, 0.48], [-0.197, -0.43]], dtype=dtype, requires_grad=True
    )
    context = torch.randn(2, 3, dtype=dtype, generator=rng, requires_grad=True)
    index = torch.tensor([0, 2])
    x = torch.arange(-4, 4, dtype=dtype, requires_grad=True)
    y = torch.tensor(
        [[-2.0, 0.0, 1.0], [-1.0, 0.0, 2.0]], dtype=dtype, requires_grad=True
    )
    pred = model.pixel_grid(x, y, source, condition=context, detector_index=index)
    grid = torch.stack(torch.broadcast_tensors(x, y[..., None]), -1)
    expected = model(
        grid,
        source[:, None, None],
        condition=context[:, None, None],
        detector_index=index[:, None, None],
    )
    assert pred.shape == (2, 3, 8)
    torch.testing.assert_close(pred, expected)
    probe = torch.randn(pred.shape, dtype=dtype, generator=rng)
    args = (source, x, y, context, *model.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(pred, args, probe),
        torch.autograd.grad(expected, args, probe),
    )
    large = torch.arange(-12, 13, dtype=dtype)
    whole = model.pixel_grid(
        large, large, source, condition=context, detector_index=index
    )
    torch.testing.assert_close(whole.sum((-2, -1)), source.new_ones(2))
    assert bool((pred.sum((-2, -1)) < 1).all())


def test_detector_feature_gauge_and_known_log_mass_slopes():
    model = EmpiricalNeuralPSF(
        knot_shape=(3, 3),
        hidden_features=1,
        detector_count=2,
        condition_features=3,
        detector_feature_indices=(2, 0),
    ).double()
    with torch.no_grad():
        model.input_layer.weight.zero_()
        model.input_layer.bias.zero_()
        model.output_layer.weight[4, 0] = 1
        assert model.detector_embedding is not None
        params = model.detector_embedding.weight
        params.copy_(params.new_tensor([[4.0, 6.0, -1.0], [2.0, 2.0, 5.0]]))
    xy = params.new_zeros(2)
    condition = params.new_tensor([[0.0, 15.0, 0.0], [1.0, -5.0, 1.0], [0.5, 6.0, 0.5]])
    detector = torch.arange(2)[:, None]
    mass = model._mass(xy, condition, detector)
    log_ratio = (mass[..., 4] / mass[..., 0]).log()
    torch.testing.assert_close(
        log_ratio, params.new_tensor([[1.0, 0.0, 0.5], [-1.0, 0.0, -0.5]])
    )
    expected = params.new_tensor((1 + 4 + 9) / 3 * 8 / 81)
    torch.testing.assert_close(model.detector_deviation_penalty(), expected)
    with torch.no_grad():
        params.add_(params.new_tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(model._mass(xy, condition, detector), mass)
    torch.testing.assert_close(model.detector_deviation_penalty(), expected)


def test_empirical_grid_and_detector_terms_reject_invalid_inputs():
    for terms in [(1,), (-1,), (0, 0), (True,)]:
        with pytest.raises(ValueError, match="detector_feature_indices"):
            EmpiricalNeuralPSF(
                condition_features=1, detector_count=2, detector_feature_indices=terms
            )
    with pytest.raises(ValueError, match="detector_feature_indices"):
        EmpiricalNeuralPSF(condition_features=1, detector_feature_indices=(0,))
    model = EmpiricalNeuralPSF()
    xy = torch.zeros(2)
    for bad in (
        torch.tensor(0.0),
        torch.empty(0),
        torch.tensor([torch.nan]),
        torch.ones(2).double(),
    ):
        with pytest.raises(ValueError, match="detector_x"):
            model.pixel_grid(bad, xy, xy)


def test_common_spectral_scene_through_two_detector_responses():
    from torchsky.map.operators.continuous_response import NativeQuadratureResponseOp

    generator = torch.Generator().manual_seed(118)
    model = EmpiricalNeuralPSF(
        knot_shape=(7, 7),
        oversampling=2,
        condition_features=2,
        wing_knot_shape=(5, 5),
        wing_knot_spacing=3.0,
        detector_count=2,
        detector_feature_indices=(0, 1),
    ).double()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.17, generator=generator)
    # Fluxes are already integrated over two wavelength bins. Include an
    # edge source and a bad pixel. Both lose light in the measured image.
    xy = torch.tensor([[-3.25, 1.12], [0.43, 0.45], [1.2, -0.4]], dtype=torch.float64)
    flux = xy.new_tensor([[10, 18], [23, 4], [8, 4]]).requires_grad_()
    wave = xy.new_tensor([5100.0, 8400.0])
    axis = xy.new_tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    pixels = _stamp(3, xy)
    mask = torch.arange(len(pixels)) != 22
    probe = torch.randn(len(pixels), generator=generator, dtype=xy.dtype)
    adjoint = torch.zeros_like(flux)
    total = xy.new_zeros(())
    for chip in range(2):
        source = xy + xy.new_tensor([0.37, -0.11]) * chip
        index = torch.tensor(chip)

        def condition(at, lam):
            return torch.stack(
                torch.broadcast_tensors(at[..., 0] / 4, (lam - 6500) / 2000), -1
            )

        def response(
            detector_xy, source_xy, wavelength_angstrom, *, detector_footprint
        ):
            assert detector_footprint is None
            return model.pixel_fractions(
                detector_xy,
                source_xy,
                detector_index=index,
                condition=condition(source_xy, wavelength_angstrom),
            )

        op = NativeQuadratureResponseOp(
            response,
            source,
            pixels,
            wave,
            xy.new_ones(3),
            xy.new_ones(2),
            mask=mask,
            source_chunk_size=2,
            detector_chunk_size=13,
            wavelength_chunk_size=1,
        )
        stamps = model.pixel_grid(
            axis,
            axis,
            source[:, None],
            condition=condition(source[:, None], wave),
            detector_index=index,
        )
        direct = (stamps * flux[..., None, None]).sum((0, 1)).flatten() * mask
        torch.testing.assert_close(op.forward(flux), direct)
        assert 0 < direct.sum() < flux.sum()
        total = total + direct @ probe
        adjoint = adjoint + op.adjoint(probe)
    torch.testing.assert_close(torch.autograd.grad(total, flux)[0], adjoint)
