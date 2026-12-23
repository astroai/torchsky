"""Null and positive-control table for one sky seen through two cameras.

Section 5 of psf_handoff_20261214/CROSS_INSTRUMENT_OPERATOR.md. Each case builds
native columns with the exact Gaussian renderer (native_gaussian.py), shows the
annihilated Jacobian direction, two indistinguishable training solutions where
a finite symmetry exists, one affected contrast and one surviving contrast, and
then the control that restores the information.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from identifiability import (
    contrast_covariance,
    contrast_support,
    first_order_bias,
    profile_block,
    same_subspace,
    spectrum,
)
from native_gaussian import NativeExposure, NativeGaussianModel, SkySpec

SCALE = 0.1  # arcsec per pixel
PSF = np.array([1.0, 0.05, 1.1])  # pixel^2, (xx, xy, yy)
SAFE = 1e-8  # |G V0| / |G| below this: supported
UNSAFE = 1e-3  # |G V0| / |G| above this: responds to a training null


def _header(angle: float = 0.0, scale: float = SCALE) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]]) / scale


def _exposure(
    name: str,
    camera: str,
    *,
    band: int = 0,
    angle: float = 0.0,
    scale: float = SCALE,
    origin=(6.0, 6.0),
    shape=(13, 13),
    sigma: float = 0.2,
    **kwargs,
) -> NativeExposure:
    return NativeExposure(
        name,
        camera,
        band,
        _header(angle, scale),
        np.asarray(origin, float),
        kwargs.pop("mask", np.ones(shape, bool)),
        np.full(shape, sigma**2),
        **kwargs,
    )


def _model(sky, exposures, values, free, *, psf=PSF, **kwargs) -> NativeGaussianModel:
    values = dict(values)
    for key in {e.psf_key for e in exposures}:
        values.setdefault(f"psf_cov:{key}", np.asarray(psf, float))
    return NativeGaussianModel(sky, exposures, values, free=free, **kwargs)


def _pedestals(exposures) -> dict[str, bool]:
    return {f"pedestal:{e.name}": True for e in exposures}


def _gradient(model: NativeGaussianModel, contrast) -> torch.Tensor:
    """Contrast gradient in the model's declared steps, rows are contrasts."""
    point = model.initial

    def scaled(x):
        return torch.atleast_1d(contrast(model.full(point + x * model.steps)))

    return torch.atleast_2d(torch.func.jacfwd(scaled)(torch.zeros_like(point)))


def _relative_leak(gradient, training) -> np.ndarray:
    leak, _ = contrast_support(gradient, training, atol=0.0)
    return (leak / torch.linalg.vector_norm(gradient, dim=1)).numpy()


def _assert_supported(gradient, training) -> None:
    assert np.all(_relative_leak(gradient, training) < SAFE)


def _assert_unsupported(gradient, training) -> None:
    assert np.all(_relative_leak(gradient, training) > UNSAFE)


def _assert_block_unsupported(rows, training) -> None:
    """A block of held pixel contrasts that moves along a training null."""
    leak = (
        torch.linalg.matrix_norm(rows @ training.null)
        if training.null.shape[1]
        else 0.0
    )
    assert leak > UNSAFE * torch.linalg.matrix_norm(rows)


def _assert_annihilated(jacobian, direction) -> None:
    image = jacobian @ direction
    scale = torch.linalg.matrix_norm(jacobian, ord=2) * direction.norm()
    assert image.norm() <= 1e-10 * scale


def _assert_same_images(left, right, *, rtol=1e-11) -> None:
    for a, b in zip(left.images(), right.images(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=rtol * b.abs().max().item())


def _rows(model, names) -> list[int]:
    rows = []
    for name in names:
        part = model.row_slices[name]
        rows.extend(range(part.start, part.stop))
    return rows


def _split(model, training, held) -> tuple[torch.Tensor, torch.Tensor]:
    jacobian = model.jacobian()
    return (
        jacobian[_rows(model, [e.name for e in training])],
        jacobian[_rows(model, [e.name for e in held])],
    )


def _block(model, full, name):
    return model.block(full, name)


# -- the algebraic checks written in the spec ----------------------------------


def test_spec_rank_checks():
    """The spec's small numpy rank check, then the same designs via the toolkit."""

    def check(rows, safe, unsafe, nuisance=None):
        a = np.array(rows, dtype=float)
        q = a if nuisance is None else a - nuisance @ np.linalg.pinv(nuisance) @ a
        _, s, vt = np.linalg.svd(q, full_matrices=True)
        tol = np.finfo(float).eps * max(a.shape) * np.linalg.norm(a, 2)
        assert np.count_nonzero(s > tol) == 1
        z = vt[1:].T
        assert np.linalg.norm(q @ z) <= 8 * tol
        assert np.linalg.norm(safe @ z) <= 8 * tol
        assert np.linalg.norm(unsafe @ z) > 0.1
        assert np.linalg.matrix_rank(np.vstack([q, unsafe])) == 2

    designs = [
        ([[1, 1], [1, 1]], [1, 1], [1, -1], None),  # repeated phase
        ([[1, 2], [2, 4]], [1, 2], [1, 3], None),  # proportional passbands
        (np.eye(2), [2, -1], [1, 0], np.array([[1.0], [2.0]])),  # gain vs colours
    ]
    for rows, safe, unsafe, nuisance in designs:
        check(rows, safe, unsafe, nuisance)
        design = torch.tensor(np.asarray(rows, float))
        if nuisance is not None:
            joint = torch.cat((design, torch.tensor(nuisance)), dim=1)
            report = profile_block(joint, [0, 1])
            training = report.spectrum
        else:
            training = spectrum(design)
        assert training.rank == 1
        _assert_supported(torch.tensor([safe], dtype=torch.float64), training)
        _assert_unsupported(torch.tensor([unsafe], dtype=torch.float64), training)


# -- 1. reference and gains ------------------------------------------------------


STARS = np.array(
    [[-0.32, -0.21], [0.27, -0.30], [-0.18, 0.29], [0.31, 0.24], [0.02, 0.03]]
)
AMPLITUDE = np.array([[120.0], [80.0], [60.0], [45.0], [30.0]])


def _two_cameras(n: int = 6, **kwargs) -> list[NativeExposure]:
    return [
        _exposure(
            f"v{i}",
            "ab"[i % 2],
            band=i % 2,
            angle=0.4 * i,
            origin=(6 + 0.3 * math.sin(i), 6 + 0.4 * math.cos(i)),
            **kwargs,
        )
        for i in range(n)
    ]


def test_free_camera_gains_leave_one_flux_scale_null():
    sky = SkySpec(5, np.array([[1.0], [0.7]]))
    training = _two_cameras()
    held = [_exposure("held", "b", band=1, angle=1.1, origin=(6.4, 5.7))]
    values = {
        "position": STARS,
        "amplitude": AMPLITUDE,
        "log_gain:a": [0.1],
        "log_gain:b": [-0.2],
        "translation:b": [0.02, -0.01],
    }
    common = {
        "position": True,
        "amplitude": True,
        "translation:b": True,
        **_pedestals(training),
    }
    free = {**common, "log_gain:a": True, "log_gain:b": True}
    model = _model(sky, training + held, values, free)
    jacobian, held_rows = _split(model, training, held)
    training_spectrum = spectrum(jacobian)
    assert training_spectrum.null.shape[1] == 1
    gauge = model.direction(
        {"amplitude": AMPLITUDE, "log_gain:a": -1.0, "log_gain:b": -1.0}
    )
    _assert_annihilated(jacobian, gauge)
    assert same_subspace(training_spectrum.null, gauge[:, None], atol=1e-7)

    # Two indistinguishable training solutions: every flux times c, gains / c.
    c = 1.7
    scaled = dict(values, amplitude=c * AMPLITUDE)
    scaled["log_gain:a"] = [0.1 - math.log(c)]
    scaled["log_gain:b"] = [-0.2 - math.log(c)]
    _assert_same_images(model, _model(sky, training + held, scaled, free))

    # Absolute flux is lost; ratios, separations and held pixels survive.
    absolute = _gradient(model, lambda p: _block(model, p, "amplitude")[0, 0])
    ratio = _gradient(
        model,
        lambda p: (
            _block(model, p, "amplitude")[1, 0] / _block(model, p, "amplitude")[0, 0]
        ),
    )
    calibrated = _gradient(
        model,
        lambda p: (
            _block(model, p, "amplitude")[0, 0]
            * _block(model, p, "log_gain:a")[0].exp()
        ),
    )
    separation = _gradient(
        model,
        lambda p: _block(model, p, "position")[3] - _block(model, p, "position")[0],
    )
    _assert_unsupported(absolute, training_spectrum)
    for supported in (ratio, calibrated, separation, held_rows):
        _assert_supported(supported, training_spectrum)

    # Positive control and reference change: fix either camera's gain.
    contrasts = []
    for fixed, unit in (("a", 1.0), ("b", 1.0), ("a", 1000.0)):
        gauge_free = {**common, f"log_gain:{'b' if fixed == 'a' else 'a'}": True}
        changed = dict(values, amplitude=unit * AMPLITUDE)
        changed["log_gain:a"] = [0.1 - math.log(unit)]
        changed["log_gain:b"] = [-0.2 - math.log(unit)]
        gauged = _model(
            sky,
            training + held,
            changed,
            gauge_free,
            steps={"amplitude": unit},
        )
        j, g_held = _split(gauged, training, held)
        fixed_spectrum = spectrum(j)
        assert fixed_spectrum.null.shape[1] == 0
        g_ratio = _gradient(
            gauged,
            lambda p, m=gauged: (
                _block(m, p, "amplitude")[1, 0] / _block(m, p, "amplitude")[0, 0]
            ),
        )
        g_sep = _gradient(
            gauged,
            lambda p, m=gauged: (
                _block(m, p, "position")[3] - _block(m, p, "position")[0]
            ),
        )
        g_abs = _gradient(gauged, lambda p, m=gauged: _block(m, p, "amplitude")[0, 0])
        g = torch.cat((g_ratio, g_sep, g_held[:5], g_abs))
        contrasts.append(
            contrast_covariance(g, fixed_spectrum, atol=SAFE * g.norm().item())
        )
    invariant = slice(0, 8)
    reference = contrasts[0][invariant, invariant]
    for other in contrasts[1:]:
        torch.testing.assert_close(
            other[invariant, invariant],
            reference,
            rtol=1e-7,
            atol=1e-12 * reference.abs().max(),
        )
    # The absolute flux variance transforms with the unit, (1000)^2.
    torch.testing.assert_close(
        contrasts[2][-1, -1], 1e6 * contrasts[0][-1, -1], rtol=1e-7, atol=0
    )


# -- 2. disconnected and collinear anchors ------------------------------------------


def test_disconnected_support_has_no_relative_translation_or_gain():
    sky = SkySpec(6, np.array([[1.0], [0.7]]))
    positions = np.vstack([STARS[:5], [[-0.05, -0.33]]])
    amplitude = np.array([[120.0], [80.0], [60.0], [45.0], [70.0], [52.0]])
    seen_by_a = np.arange(6) < 3

    def exposures(shared: np.ndarray | None):
        out = []
        for i, exposure in enumerate(_two_cameras()):
            visible = seen_by_a if exposure.camera == "a" else ~seen_by_a
            if shared is not None:
                visible = np.append(visible, True)
            out.append(NativeExposure(**{**exposure.__dict__, "visible": visible}))
        return out

    def build(extra_star: bool):
        n = 7 if extra_star else 6
        sky_n = SkySpec(n, sky.passbands)
        pos = np.vstack([positions, [[0.12, 0.36]]]) if extra_star else positions
        amp = np.vstack([amplitude, [[90.0]]]) if extra_star else amplitude
        training = exposures(np.ones(1) if extra_star else None)
        values = {"position": pos, "amplitude": amp, "translation:b": [0.02, -0.01]}
        free = {
            "position": True,
            "amplitude": True,
            "translation:b": True,
            "log_gain:b": True,
            **_pedestals(training),
        }
        return _model(sky_n, training, values, free)

    model = build(False)
    jacobian = model.jacobian()
    training = spectrum(jacobian)
    assert training.null.shape[1] == 3
    translation = profile_block(jacobian, model.columns("translation:b"))
    assert translation.spectrum.rank == 0
    gain = profile_block(jacobian, model.columns("log_gain:b"))
    assert gain.spectrum.rank == 0
    # The gain null is compensated by camera B's stars only.
    amplitude_columns = model.columns("amplitude")
    nuisance = list(gain.nuisance)
    moved = gain.compensation[[nuisance.index(c) for c in amplitude_columns], 0].abs()
    assert torch.all(moved[3:] > 1e-3 * moved.max())
    assert torch.all(moved[:3] < 1e-10 * moved.max())

    def separation(m, i, j):
        return _gradient(
            m, lambda p: _block(m, p, "position")[j] - _block(m, p, "position")[i]
        )

    def ratio(m, i, j):
        return _gradient(
            m,
            lambda p: _block(m, p, "amplitude")[j, 0] / _block(m, p, "amplitude")[i, 0],
        )

    _assert_supported(separation(model, 0, 1), training)
    _assert_supported(ratio(model, 3, 4), training)
    _assert_unsupported(separation(model, 0, 3), training)
    _assert_unsupported(ratio(model, 0, 3), training)

    # One shared point of known colour restores relative translation and gain.
    connected = build(True)
    connected_spectrum = spectrum(connected.jacobian())
    assert connected_spectrum.null.shape[1] == 0
    _assert_supported(separation(connected, 0, 3), connected_spectrum)
    _assert_supported(ratio(connected, 0, 3), connected_spectrum)


def test_collinear_anchors_leave_the_perpendicular_affine_free():
    psf = np.array([0.64, 0.0, 0.64])  # 7-pixel masks remove a star exactly
    point = np.array([0.05, -0.02])
    along = np.array([math.cos(0.6), math.sin(0.6)])
    across = np.array([-along[1], along[0]])
    line = point + np.outer([-0.35, 0.0, 0.3], along)
    bent = line.copy()
    bent[2] += 0.25 * across

    def build(positions, masked=None):
        sky = SkySpec(3, np.array([[1.0], [0.8]]))
        exposures = []
        for i in range(6):
            camera = "ab"[i % 2]
            exposure = _exposure(
                f"v{i}",
                camera,
                band=i % 2,
                angle=0.5 * i,
                origin=(10 + 0.4 * math.sin(i), 10 - 0.3 * math.cos(i)),
                shape=(21, 21),
            )
            if masked is not None and camera == "b":
                translation = np.array([0.02, -0.01])
                centre = (
                    exposure.header @ (positions[masked] + translation)
                    + exposure.origin
                )
                y, x = np.mgrid[:21, :21]
                mask = np.hypot(x - centre[0], y - centre[1]) > 7.0
                exposure = NativeExposure(**{**exposure.__dict__, "mask": mask})
            exposures.append(exposure)
        values = {
            "position": positions,
            "amplitude": np.array([[100.0], [80.0], [90.0]]),
            "translation:b": [0.02, -0.01],
        }
        free = {
            "position": True,
            "amplitude": True,
            "translation:b": True,
            "affine:b": True,
            **_pedestals(exposures),
        }
        return _model(sky, exposures, values, free, psf=psf)

    model = build(line)
    jacobian = model.jacobian()
    camera = model.columns("translation:b") + model.columns("affine:b")
    report = profile_block(jacobian, camera)
    assert report.spectrum.rank == 4
    null = report.null * model.steps[camera][:, None]  # physical units
    shift, matrix = null[:2], null[2:].reshape(2, 2, -1)
    # The undetermined maps kill the line direction; the shift keeps the anchor.
    along_t = torch.tensor(along)
    assert torch.einsum("ijn,j->in", matrix, along_t).abs().max() < 1e-9
    torch.testing.assert_close(
        shift,
        -torch.einsum("ijn,j->in", matrix, torch.tensor(point)),
        rtol=0,
        atol=1e-9,
    )

    # A finite perpendicular map gives identical training images.
    delta = np.outer([0.03, -0.02], across)
    moved = dict(
        {
            "position": line,
            "amplitude": np.array([[100.0], [80.0], [90.0]]),
            "translation:b": np.array([0.02, -0.01]) - delta @ point,
            "affine:b": delta.ravel(),
        }
    )
    _assert_same_images(model, _model(model.sky, model.exposures, moved, {}, psf=psf))

    # Three noncollinear anchors give affine rank six; masking one in camera B
    # leaves two shared anchors, collinear by construction.
    for positions, masked, rank in ((bent, None, 6), (bent, 2, 4)):
        trial = build(positions, masked)
        trial_report = profile_block(trial.jacobian(), camera)
        assert trial_report.spectrum.rank == rank


# -- 3. repeated sub-pixel phase ----------------------------------------------------


def _phase_model(origins_x, *, private=False, mixed=False, held=()):
    # Sky x on whole pixels, so the detector phase is set by the origin alone.
    x = np.array([-0.3, 0.2, 0.0, -0.1])
    if mixed:
        x = x + np.array([0.0, 0.05, 0.0, 0.05])  # half a pixel: phase 3/4
    positions = np.stack([x, [-0.2, 0.1, 0.3, -0.35]], axis=1)
    sky = SkySpec(4, np.array([[1.0]]))
    exposures = [
        _exposure(
            f"v{i}",
            "b",
            origin=(ox, 6.0 + 0.37 * i),
            frame=f"v{i}" if private else "",
        )
        for i, ox in enumerate(origins_x)
    ]
    held = [_exposure(f"held{i}", "b", origin=(ox, 6.2)) for i, ox in enumerate(held)]
    frames = sorted({e.frame_key for e in exposures})
    values = {
        "position": positions,
        "amplitude": np.array([[100.0], [80.0], [60.0], [70.0]]),
    }
    values["phase:b"] = [0.04]
    free = {"amplitude": True, "phase:b": True, **_pedestals(exposures)}
    for frame in frames:
        free[f"detector_shift:{frame}"] = np.array([True, False])
    return _model(sky, exposures + held, values, free), exposures, held


def test_repeated_phase_ties_translation_and_phase():
    model, training, held = _phase_model([6.25, 7.25, 5.25], held=[6.75, 8.25])
    jacobian, held_rows = _split(model, training, held)
    target = model.columns("detector_shift:b") + model.columns("phase:b")
    report = profile_block(jacobian, target)
    assert report.spectrum.rank == 1
    gauge = model.direction({"detector_shift:b": np.array([1.0, 0.0]), "phase:b": -1.0})
    _assert_annihilated(jacobian, gauge)
    training_spectrum = spectrum(jacobian)
    assert training_spectrum.null.shape[1] == 1
    # A held exposure at phase 3/4 depends on a - b; at phase 1/4 on a + b.
    first = model.row_slices["held0"]
    rows_34 = held_rows[: first.stop - first.start]
    rows_14 = held_rows[first.stop - first.start :]
    _assert_block_unsupported(rows_34, training_spectrum)
    _assert_supported(rows_14, training_spectrum)

    # Positive control: calibrators also sample phase 3/4 with the same shift.
    sampled, _, _ = _phase_model([6.25, 6.75, 5.25])
    assert profile_block(sampled.jacobian(), target).spectrum.rank == 2


def test_private_translations_need_phases_within_each_exposure():
    # Dithers across exposures do not help when every exposure has its own shift.
    across, _, _ = _phase_model([6.25, 6.75, 7.25], private=True)
    assert spectrum(across.jacobian()).null.shape[1] == 1
    within, _, _ = _phase_model([6.25, 6.75, 7.25], private=True, mixed=True)
    assert spectrum(within.jacobian()).null.shape[1] == 0


# -- 4. missing colour leverage and motion -------------------------------------------


PASSBANDS = np.array([[1.0, 0.5], [2.0, 1.0], [1.0, 0.2], [3.0, 1.5]])


def test_proportional_passbands_collapse_two_spectral_columns():
    sky = SkySpec(3, PASSBANDS)
    amplitude = np.array([[60.0, 40.0], [50.0, 20.0], [30.0, 35.0]])

    def build(bands):
        exposures = [
            _exposure(f"v{i}", "a", band=b, angle=0.3 * i, origin=(6 + 0.2 * i, 6.1))
            for i, b in enumerate(bands)
        ]
        held = [_exposure(f"held{b}", "a", band=b, origin=(6.3, 5.8)) for b in (2, 3)]
        values = {"position": STARS[:3], "amplitude": amplitude}
        free = {"amplitude": True, **_pedestals(exposures)}
        return _model(sky, exposures + held, values, free), exposures, held

    model, training, held = build([0, 1, 0, 1])
    jacobian, held_rows = _split(model, training, held)
    training_spectrum = spectrum(jacobian)
    assert training_spectrum.null.shape[1] == 3
    nulls = torch.stack(
        [
            model.direction({"amplitude": np.outer(np.eye(3)[s], [0.5, -1.0])})
            for s in range(3)
        ],
        dim=1,
    )
    assert same_subspace(training_spectrum.null, nulls, atol=1e-7)
    split = model.row_slices["held2"].stop - model.row_slices["held2"].start
    _assert_block_unsupported(held_rows[:split], training_spectrum)
    _assert_supported(held_rows[split:], training_spectrum)

    # Positive control: one calibrated nonproportional training band.
    restored, training, held = build([0, 1, 2, 1])
    jacobian, held_rows = _split(restored, training, held)
    restored_spectrum = spectrum(jacobian)
    assert restored_spectrum.null.shape[1] == 0
    _assert_supported(held_rows, restored_spectrum)


def test_two_epochs_trade_a_common_drift_for_the_camera_shift():
    sky = SkySpec(4, np.array([[1.0], [0.8]]))
    positions = STARS[:4]
    motion = np.array([[0.010, -0.004], [-0.006, 0.002], [0.003, 0.007], [0.0, 0.0]])

    def build(epochs_b, moving=np.ones(4, bool)):
        exposures = [_exposure("a0", "a", angle=0.2, origin=(6.1, 5.9))]
        for i, epoch in enumerate(epochs_b):
            exposures.append(
                _exposure(
                    f"b{i}",
                    "b",
                    band=1,
                    angle=0.8 + 0.6 * i,
                    origin=(6 - 0.2 * i, 6 + 0.3 * i),
                    epoch=epoch,
                )
            )
        values = {
            "position": positions,
            "motion": motion,
            "amplitude": AMPLITUDE[:4],
            "translation:b": [0.015, 0.02],
        }
        free = {
            "position": True,
            "motion": np.repeat(moving[:, None], 2, axis=1),
            "amplitude": True,
            "translation:b": True,
            **_pedestals(exposures),
        }
        return _model(sky, exposures, values, free)

    model = build([0.35, 0.35])
    jacobian = model.jacobian()
    training = spectrum(jacobian)
    assert training.null.shape[1] == 2
    drift = torch.stack(
        [
            model.direction({"motion": v, "translation:b": -0.35 * v})
            for v in (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        ],
        dim=1,
    )
    assert same_subspace(training.null, drift, atol=1e-7)

    def at(m, t):
        return lambda p: _block(m, p, "position") + t * _block(m, p, "motion")

    absolute = _gradient(model, lambda p: at(model, 1.0)(p)[0])
    relative = _gradient(model, lambda p: at(model, 1.0)(p)[1] - at(model, 1.0)(p)[0])
    _assert_unsupported(absolute, training)
    _assert_supported(relative, training)

    # A third epoch through the same camera, or stationary anchors, fix the drift.
    assert spectrum(build([0.35, 0.8]).jacobian()).null.shape[1] == 0
    anchored = build([0.35, 0.35], moving=np.array([True, True, False, False]))
    assert spectrum(anchored.jacobian()).null.shape[1] == 0


# -- 5. PSF shift versus registration ----------------------------------------------


def test_psf_shift_absorbs_the_registration_unless_centred():
    sky = SkySpec(5, np.array([[1.0], [0.7]]))
    exposures = [
        NativeExposure(**{**e.__dict__, "psf": e.name if e.camera == "b" else ""})
        for e in _two_cameras()
    ]
    values = {
        "position": STARS,
        "amplitude": AMPLITUDE,
        "translation:b": [0.02, -0.01],
        **{f"psf_shift:{e.name}": [0.05, -0.03] for e in exposures if e.camera == "b"},
    }
    shifts = {f"psf_shift:{e.name}": True for e in exposures if e.camera == "b"}
    base = {
        "position": True,
        "amplitude": True,
        "translation:b": True,
        **_pedestals(exposures),
    }
    model = _model(sky, exposures, values, {**base, **shifts})
    jacobian = model.jacobian()
    training = spectrum(jacobian)
    assert training.null.shape[1] == 2
    assert profile_block(jacobian, model.columns("translation:b")).spectrum.rank == 0
    v = np.array([0.013, -0.021])
    moved = dict(values, **{"translation:b": np.array([0.02, -0.01]) + v})
    for e in exposures:
        if e.camera == "b":
            moved[f"psf_shift:{e.name}"] = np.array([0.05, -0.03]) - e.header @ v
    _assert_same_images(model, _model(sky, exposures, moved, {}))

    # The combined centroid H t + d is measured; either part alone is not.
    def centroid(m, e):
        return lambda p: (
            torch.tensor(e.header) @ _block(m, p, "translation:b")
            + _block(m, p, f"psf_shift:{e.name}")
        )

    b_exposures = [e for e in exposures if e.camera == "b"]
    combined = torch.cat([_gradient(model, centroid(model, e)) for e in b_exposures])
    _assert_supported(combined, training)
    _assert_unsupported(
        _gradient(model, lambda p: _block(model, p, "translation:b")), training
    )

    # Positive control: a centred continuous PSF fixes the registration.
    centred = _model(sky, exposures, values, base)
    jacobian = centred.jacobian()
    assert spectrum(jacobian).null.shape[1] == 0
    assert profile_block(jacobian, centred.columns("translation:b")).spectrum.rank == 2


# -- 6. common blur and rolls ------------------------------------------------------


SIZES = np.array([[0.004, 0.0005, 0.003], [0.006, -0.001, 0.005], [0.003, 0.0, 0.0035]])


def _sym(v):
    return np.array([[v[0], v[1]], [v[1], v[2]]])


def _vec(m):
    return np.array([m[0, 0], m[0, 1], m[1, 1]])


def _blur_model(angles, *, tied: bool, point: bool = False):
    n = 4 if point else 3
    sky = SkySpec(n, np.array([[1.0]]))
    exposures = [
        _exposure(
            f"v{i}",
            "a",
            angle=angle,
            origin=(6 + 0.25 * i, 6 - 0.2 * i),
            psf="" if tied else f"v{i}",
        )
        for i, angle in enumerate(angles)
    ]
    positions = np.vstack([STARS[:3], [[0.05, -0.05]]])[:n]
    sizes = np.vstack([SIZES, np.zeros((1, 3))])[:n]
    free_size = np.ones((n, 3), bool)
    if point:
        free_size[3] = False  # a known point source
    values = {
        "position": positions,
        "amplitude": np.vstack([AMPLITUDE[:3], [[90.0]]])[:n],
        "size": sizes,
    }
    free = {
        "amplitude": True,
        "size": free_size,
        **{f"psf_cov:{e.psf_key}": True for e in exposures},
        **_pedestals(exposures),
    }
    return _model(sky, exposures, values, free), exposures


def _blur_direction(model, exposures, c):
    deltas = {"size": np.broadcast_to(_vec(c), model.shapes["size"]).copy()}
    if model.shapes["size"][0] == 4:
        deltas["size"][3] = 0
    for e in exposures:
        deltas[f"psf_cov:{e.psf_key}"] = -_vec(e.header @ c @ e.header.T)
    return model.direction(deltas)


def test_free_psf_covariances_trade_with_a_common_intrinsic_blur():
    angles = (0.0, 0.7, 1.3, 2.1)
    model, exposures = _blur_model(angles, tied=False)
    jacobian = model.jacobian()
    training = spectrum(jacobian)
    assert training.null.shape[1] == 3
    basis = torch.stack(
        [_blur_direction(model, exposures, _sym(e)) for e in np.eye(3)], dim=1
    )
    assert same_subspace(training.null, basis, atol=1e-7)
    c = np.array([[0.0015, 0.0003], [0.0003, 0.001]])
    moved = {"size": SIZES + _vec(c)}
    moved.update({"position": STARS[:3], "amplitude": AMPLITUDE[:3]})
    for e in exposures:
        moved[f"psf_cov:{e.psf_key}"] = PSF - _vec(e.header @ c @ e.header.T)
    _assert_same_images(model, _model(model.sky, exposures, moved, {}))

    size = _gradient(model, lambda p: _block(model, p, "size")[0])
    difference = _gradient(
        model, lambda p: _block(model, p, "size")[0] - _block(model, p, "size")[1]
    )
    _assert_unsupported(size[[0, 2]], training)
    _assert_supported(difference, training)

    # A known point source restores the common size scale.
    with_point, _ = _blur_model(angles, tied=False, point=True)
    assert spectrum(with_point.jacobian()).null.shape[1] == 0


@pytest.mark.parametrize(
    ("angles", "nulls"),
    [((0.0, 0.7, 1.3, 2.1), 1), ((0.0, math.pi / 2), 1), ((0.3, 0.3, 0.3), 3)],
    ids=["rolls", "quarter-turn", "single-roll"],
)
def test_detector_tied_psf_across_rolls_leaves_isotropic_blur(angles, nulls):
    model, exposures = _blur_model(angles, tied=True)
    training = spectrum(model.jacobian())
    assert training.null.shape[1] == nulls
    isotropic = _blur_direction(model, exposures, np.eye(2))
    _assert_annihilated(model.jacobian(), isotropic)


# -- 7. PSF wings versus a source halo ----------------------------------------------


def _wing_model(wing, halo, *, reference_star=False):
    n = 2 if reference_star else 1
    sky = SkySpec(n, np.array([[1.0]]), broad=np.diag([0.04, 0.04]))
    exposures = [
        _exposure(
            f"v{i}",
            "a",
            angle=0.4 * i,
            origin=(12 + 0.3 * i, 12 - 0.2 * i),
            shape=(25, 25),
        )
        for i in range(3)
    ]
    values = {
        "position": np.array([[0.02, -0.03], [-0.6, 0.55]])[:n],
        "amplitude": np.array([[400.0], [300.0]])[:n],
        "size": np.array([[0.0003, 0.0, 0.0003], [0.0, 0.0, 0.0]])[:n],
        "halo": np.array([halo, 0.0])[:n],
        "wing:a": [wing],
    }
    free = {
        "amplitude": True,
        "halo": np.array([True, False])[:n],
        "wing:a": True,
        **_pedestals(exposures),
    }
    return _model(sky, exposures, values, free, psf=np.array([0.8, 0.0, 0.9])), values


def test_psf_wing_and_source_halo_exchange():
    model, values = _wing_model(0.12, 0.12)
    jacobian = model.jacobian()
    training = spectrum(jacobian)
    assert training.null.shape[1] == 1
    _assert_annihilated(
        jacobian, model.direction({"wing:a": 1.0, "halo": np.array([-1.0])})
    )
    halo = _gradient(model, lambda p: _block(model, p, "halo")[0])
    _assert_unsupported(halo, training)
    flux = _gradient(model, lambda p: _block(model, p, "amplitude")[0, 0])
    _assert_supported(flux, training)

    # Away from equality the local Jacobian has full rank, yet the exchanged
    # solution reproduces every training image.
    away, values = _wing_model(0.12, 0.05)
    assert spectrum(away.jacobian()).null.shape[1] == 0
    swapped = dict(values, **{"wing:a": [0.05], "halo": np.array([0.12])})
    _assert_same_images(
        away, _model(away.sky, away.exposures, swapped, {}, psf=[0.8, 0.0, 0.9])
    )

    # Positive control: an independent point with known zero halo.
    checked, values = _wing_model(0.12, 0.05, reference_star=True)
    swapped = dict(values, **{"wing:a": [0.05], "halo": np.array([0.12, 0.0])})
    other = _model(checked.sky, checked.exposures, swapped, {}, psf=[0.8, 0.0, 0.9])
    difference = max(
        ((a - b).abs().max() / 0.2).item()
        for a, b in zip(checked.images(), other.images(), strict=True)
    )
    assert difference > 10  # noise sigma units
    equal, _ = _wing_model(0.12, 0.12, reference_star=True)
    assert spectrum(equal.jacobian()).null.shape[1] == 0


# -- 8. diffuse sky versus detector terms -----------------------------------------


def _sky_exposures(dithered: bool, template=None):
    exposures = []
    for i in range(3):
        moved = dithered and i == 2
        exposures.append(
            _exposure(
                f"v{i}",
                "a",
                angle=0.5 if moved else 0.0,
                origin=(8.5, 7.0) if moved else (6.0, 6.0),
                shape=(13, 13),
                template=template,
            )
        )
    return exposures


def test_uniform_sky_and_planes_match_pedestals():
    sky = SkySpec(
        0,
        np.zeros((1, 1)),
        blob_mean=np.array([[0.1, -0.05]]),
        blob_cov=np.array([np.diag([0.02, 0.03])]),
    )
    exposures = [
        _exposure(f"v{i}", "a", angle=0.6 * i, origin=(6 + 0.4 * i, 6.2 - 0.3 * i))
        for i in range(3)
    ]
    values = {"blob": [50.0], "diffuse": [3.0]}
    free = {"blob": True, "diffuse": True, **_pedestals(exposures)}
    model = _model(sky, exposures, values, free)
    jacobian = model.jacobian()
    training = spectrum(jacobian)
    assert training.null.shape[1] == 1
    area = SCALE**2
    gauge = model.direction(
        {"diffuse": 1.0, **{f"pedestal:{e.name}": -area for e in exposures}}
    )
    _assert_annihilated(jacobian, gauge)
    _assert_unsupported(
        _gradient(model, lambda p: _block(model, p, "diffuse")), training
    )
    _assert_supported(_gradient(model, lambda p: _block(model, p, "blob")), training)

    # Sky gradients vanish into free detector planes too.
    planes = {f"plane:{e.name}": True for e in exposures}
    graded = _model(
        sky,
        exposures,
        dict(values, diffuse_gradient=[0.4, -0.2]),
        {**free, **planes, "diffuse_gradient": True},
    )
    assert spectrum(graded.jacobian()).null.shape[1] == 3

    # An external sky zero restores the constant.
    zeroed = _model(sky, exposures, values, {"blob": True, **_pedestals(exposures)})
    assert spectrum(zeroed.jacobian()).null.shape[1] == 0


def test_detector_template_matches_sky_structure_at_one_pointing():
    sky = SkySpec(
        0,
        np.zeros((1, 1)),
        blob_mean=np.array([[0.05, 0.1]]),
        blob_cov=np.array([np.diag([0.04, 0.02])]),
    )
    unit = (
        _model(sky, _sky_exposures(False)[:1], {"blob": [1.0]}, {}).images()[0].numpy()
    )
    values = {"blob": [30.0], "template:a": [5.0]}

    def build(dithered):
        exposures = _sky_exposures(dithered, template=unit)
        free = {"blob": True, "template:a": True, **_pedestals(exposures)}
        return _model(sky, exposures, values, free)

    repeated = build(False)
    jacobian = repeated.jacobian()
    training = spectrum(jacobian)
    assert training.null.shape[1] == 1
    _assert_annihilated(jacobian, repeated.direction({"blob": 1.0, "template:a": -1.0}))
    _assert_unsupported(
        _gradient(repeated, lambda p: _block(repeated, p, "blob")), training
    )
    # A shifted and rotated visit moves the sky but not the detector pattern.
    assert spectrum(build(True).jacobian()).null.shape[1] == 0


def test_off_patch_source_is_seen_only_through_the_wing():
    sky = SkySpec(1, np.array([[1.0]]), broad=np.diag([0.16, 0.16]))
    exposures = [_exposure(f"v{i}", "a", origin=(6.0 + 0.3 * i, 6.0)) for i in range(2)]
    # 1.2 arcsec beyond the right edge: core light is below double precision.
    values = {"position": np.array([[1.8, 0.0]]), "amplitude": np.array([[5000.0]])}
    base = {"amplitude": True, **_pedestals(exposures)}
    planes = {f"plane:{e.name}": True for e in exposures}
    singular = {}
    for wing in (0.0, 0.2):
        for with_planes in (False, True):
            model = _model(
                sky,
                exposures,
                dict(values, **{"wing:a": [wing]}),
                {**base, **(planes if with_planes else {})},
            )
            jacobian = model.jacobian()
            # Rank against the whole design's scale: a column far below it is
            # unsupported however clean its own direction is.
            nulls = spectrum(jacobian).null.shape[1]
            report = profile_block(jacobian, model.columns("amplitude"))
            singular[wing, with_planes] = (
                nulls,
                report.spectrum.singular_values[0].item(),
            )
    print("off-patch amplitude (training nulls, projected singular value)", singular)
    assert singular[0.0, False][0] == 1
    assert singular[0.2, False][0] == 0
    assert singular[0.2, True][0] == 0
    # Free detector planes absorb part of the smooth wing light (about a
    # quarter of the information here): conditioning, not an exact null.
    assert singular[0.2, True][1] < 0.9 * singular[0.2, False][1]


# -- renderer and toolkit contracts --------------------------------------------------


def _contract_model(order=12):
    sky = SkySpec(
        3,
        np.array([[1.0, 0.3], [0.8, 0.6]]),
        blob_mean=np.array([[0.1, 0.2]]),
        blob_cov=np.array([np.diag([0.02, 0.015])]),
    )
    exposures = _two_cameras(4)
    exposures = [
        NativeExposure(**{**e.__dict__, "epoch": 0.4 * i})
        for i, e in enumerate(exposures)
    ]
    values = {
        "position": STARS[:3],
        "motion": np.array([[0.01, 0.0], [0.0, -0.01], [0.005, 0.005]]),
        "amplitude": np.array([[100.0, 20.0], [50.0, 10.0], [30.0, 40.0]]),
        "size": np.array([[0, 0, 0], [0.004, 0.0005, 0.003], [0, 0, 0]]),
        "halo": np.array([0.0, 0.1, 0.0]),
        "blob": [40.0],
        "diffuse": [5.0],
        "diffuse_gradient": [0.3, -0.2],
        "wing:a": [0.1],
        "wing:b": [0.05],
        "phase:b": [0.03],
        "log_gain:b": [-0.1],
        "translation:b": [0.02, -0.01],
        "affine:b": [0.01, -0.005, 0.004, -0.02],
        "psf_shift:b": [0.04, -0.02],
    }
    free = {
        name: True
        for name in (
            "position",
            "motion",
            "amplitude",
            "halo",
            "blob",
            "diffuse",
            "diffuse_gradient",
            "wing:a",
            "wing:b",
            "phase:b",
            "log_gain:b",
            "translation:b",
            "affine:b",
            "psf_shift:b",
            "psf_cov:b",
        )
    }
    free["size"] = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], bool)
    return _model(sky, exposures, values, free, order=order)


def test_renderer_derivatives_quadrature_and_failures():
    model = _contract_model()
    jacobian = model.jacobian()
    direction = torch.randn(
        len(model.initial),
        dtype=torch.float64,
        generator=torch.Generator().manual_seed(7),
    )
    direction /= direction.norm()
    exact = jacobian @ direction
    errors = []
    for eps in (1e-2, 1e-3, 1e-4):
        step = eps * direction * model.steps
        difference = (
            model.whitened(model.initial + step) - model.whitened(model.initial - step)
        ) / (2 * eps)
        errors.append(((difference - exact).norm() / exact.norm()).item())
    print("centred-difference relative errors over the step sweep", errors)
    assert min(errors) < 1e-8

    # Adjoint inner product of the linearization.
    weights = torch.randn(
        len(exact), dtype=torch.float64, generator=torch.Generator().manual_seed(8)
    )
    _, pullback = torch.func.vjp(
        lambda x: model.whitened(model.initial + x * model.steps),
        torch.zeros_like(model.initial),
    )
    (adjoint,) = pullback(weights)
    torch.testing.assert_close(weights @ exact, adjoint @ direction, rtol=1e-12, atol=0)

    # Quadrature: the pixel integral is converged at the default order.
    finer = _contract_model(order=20)
    convergence = max(
        ((a - b).abs().max() / b.abs().max()).item()
        for a, b in zip(model.images(), finer.images(), strict=True)
    )
    print("pixel quadrature order 12 vs 20, max relative difference", convergence)
    assert convergence < 1e-12

    # Uniform illumination, zero flux and edge losses.
    flat = _model(
        SkySpec(0, np.zeros((1, 1))), model.exposures[:1], {"diffuse": [3.0]}, {}
    )
    np.testing.assert_allclose(flat.images()[0].numpy(), 3.0 * SCALE**2, rtol=1e-14)
    dark = _model(
        SkySpec(1, np.array([[1.0]])), model.exposures[:1], {"position": STARS[:1]}, {}
    )
    assert dark.images()[0].abs().max() == 0
    large = _exposure("large", "a", shape=(41, 41), origin=(20.0, 20.0))
    edge = _exposure("edge", "a", shape=(13, 13), origin=(-0.5, 6.0))
    for exposure, retained in ((large, 1.0), (edge, None)):
        lone = _model(
            SkySpec(1, np.array([[1.0]])),
            [exposure],
            {"position": np.zeros((1, 2)), "amplitude": [[100.0]]},
            {},
        )
        total = lone.images()[0].sum().item()
        if retained is not None:
            assert abs(total / 100.0 - retained) < 1e-12
        else:
            assert abs(total / 100.0 - 0.5) < 1e-3  # half the source lies off the chip

    singular_header = NativeExposure(**{**large.__dict__, "header": np.zeros((2, 2))})
    with pytest.raises(ValueError, match="nonsingular"):
        _model(SkySpec(0, np.zeros((1, 1))), [singular_header], {}, {})
    empty = NativeExposure(**{**large.__dict__, "mask": np.zeros((41, 41), bool)})
    with pytest.raises(ValueError, match="no retained pixels"):
        _model(SkySpec(0, np.zeros((1, 1))), [empty], {}, {})
    with pytest.raises(ValueError, match="moves a fixed parameter"):
        model.direction({"pedestal:v0": 1.0})


def test_contrast_covariance_and_first_order_bias():
    """Local covariance and G J^+ d against an explicit linear least-squares fit."""
    model = _contract_model()
    jacobian = model.jacobian()
    training = spectrum(jacobian)
    assert training.null.shape[1] == 0
    gradient = _gradient(
        model,
        lambda p: _block(model, p, "position")[1] - _block(model, p, "position")[0],
    )
    covariance = contrast_covariance(
        gradient, training, atol=SAFE * gradient.norm().item()
    )
    inverse = torch.linalg.inv(jacobian.mT @ jacobian)
    torch.testing.assert_close(
        covariance, gradient @ inverse @ gradient.mT, rtol=1e-6, atol=0
    )
    discrepancy = torch.randn(
        len(jacobian), dtype=torch.float64, generator=torch.Generator().manual_seed(4)
    )
    solution = torch.linalg.lstsq(jacobian, discrepancy[:, None]).solution[:, 0]
    torch.testing.assert_close(
        first_order_bias(gradient, training, discrepancy),
        gradient @ solution,
        rtol=1e-6,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="null direction"):
        rank_deficient = spectrum(torch.cat((jacobian, jacobian[:, :1]), dim=1))
        contrast_covariance(
            torch.nn.functional.pad(gradient, (0, 1))
            + torch.nn.functional.one_hot(torch.tensor([0]), len(model.initial) + 1),
            rank_deficient,
            atol=1e-8,
        )
