"""Tests for bounded catalogue edits on phase-diverse native pixels."""

from dataclasses import replace
from math import cos, sin

import pytest
import torch

from torchsky.catalogs import (
    CrowdedFieldExposure,
    fit_crowded_field,
    profile_crowded_field,
)
from torchsky.map.operators.epsf import GaussianPixelResponse, native_pixel_stamp


def _exposures(positions, flux):
    axis = torch.arange(9, dtype=positions.dtype)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack((x, y), dim=-1)
    center = positions.new_tensor([4, 4])
    response = GaussianPixelResponse(positions.new_tensor([0.85, 0.90]))
    exposures = []
    phases = ((0.0, 0.22, 0.38), (0.19, 0.42, -0.19), (-0.27, -0.31, 0.28))
    for index, (angle, dx, dy) in enumerate(phases):
        matrix = center.new_tensor(
            [[cos(angle), -sin(angle)], [sin(angle), cos(angle)]]
        )
        offset = center.new_tensor([dx, dy])

        def transform(positions, matrix=matrix, offset=offset):
            return (positions - center) @ matrix.mT + center + offset

        data = response(xy[..., None, :] - transform(positions)) @ flux + 2 + index
        stamp = native_pixel_stamp(
            data,
            1 + (x + y) / 24,
            x_slice=slice(0, 9),
            y_slice=slice(0, 9),
        )
        exposures.append(CrowdedFieldExposure(stamp, response, transform))
    return exposures


def test_split_recovers_a_close_pair_missed_by_greedy_additions():
    positions = torch.tensor([[3.7, 4.05], [4.3, 4.05]], dtype=torch.float64)
    flux = positions.new_tensor([300, 300])
    exposures = _exposures(positions, flux)
    axis = torch.arange(2.0, 6.1, 0.5, dtype=positions.dtype)
    search_xy = torch.cartesian_prod(axis, axis)
    settings = dict(min_delta_chi2=50, max_sources=3, max_refinement_steps=24)
    greedy = fit_crowded_field(exposures, search_xy, **settings)
    assert len(greedy.flux) == 1
    assert greedy.topology_moves == ()

    fit = fit_crowded_field(exposures, search_xy, **settings, max_topology_steps=3)
    order = fit.positions_xy[:, 0].argsort()
    assert fit.topology_moves == ("split",)
    assert fit.stop_reason == "topology_stable"
    torch.testing.assert_close(fit.positions_xy[order], positions, atol=1e-7, rtol=0)
    torch.testing.assert_close(fit.flux[order], flux, atol=2e-5, rtol=0)
    torch.testing.assert_close(fit.accepted_delta_chi2, greedy.accepted_delta_chi2)
    assert fit.chi2 + 50 * len(fit.flux) < greedy.chi2 + 50 * len(greedy.flux)

    capped = fit_crowded_field(
        exposures, search_xy, min_delta_chi2=50, max_sources=1, max_topology_steps=3
    )
    assert len(capped.flux) == 1
    assert capped.topology_moves == ()


def test_merges_recover_a_single_star_after_greedy_over_splitting():
    positions = torch.tensor([[4.21, 3.82]], dtype=torch.float64)
    flux = positions.new_tensor([500])
    exposures = _exposures(positions, flux)
    axis = torch.arange(3.0, 5.1, 0.5, dtype=positions.dtype)
    search_xy = torch.cartesian_prod(axis, axis)
    settings = dict(
        min_delta_chi2=3, max_sources=3, max_trial_seeds=3, max_refinement_steps=1
    )
    greedy = fit_crowded_field(exposures, search_xy, **settings)
    assert len(greedy.flux) == 3

    fit = fit_crowded_field(exposures, search_xy, **settings, max_topology_steps=2)
    assert fit.topology_moves == ("merge", "merge")
    assert fit.stop_reason == "topology_limit"
    torch.testing.assert_close(fit.positions_xy, positions, atol=0.003, rtol=0)
    assert fit.chi2 + 3 * len(fit.flux) < greedy.chi2 + 3 * len(greedy.flux)
    with pytest.raises(ValueError, match="max_topology_steps"):
        fit_crowded_field(exposures, search_xy, **settings, max_topology_steps=-1)


def test_remove_drops_a_false_component_in_a_known_pair():
    positions = torch.tensor([[3.85, 3.82], [4.53, 4.10]], dtype=torch.float64)
    exposures = _exposures(positions, positions.new_tensor([250, 180]))
    axis = torch.arange(2.5, 5.6, 0.5, dtype=positions.dtype)
    search_xy = torch.cartesian_prod(axis, axis)
    settings = dict(
        min_delta_chi2=3, max_sources=3, max_trial_seeds=3, max_refinement_steps=6
    )
    greedy = fit_crowded_field(exposures, search_xy, **settings)
    fit = fit_crowded_field(exposures, search_xy, **settings, max_topology_steps=1)
    assert len(greedy.flux) == 3
    assert len(fit.flux) == len(positions)
    assert fit.topology_moves == ("remove",)
    assert fit.chi2 + 3 * len(fit.flux) < greedy.chi2 + 3 * len(greedy.flux)


def test_crowded_profile_accepts_source_conditioned_responses():
    positions = torch.tensor([[3.7, 4.05], [4.3, 4.05]], dtype=torch.float64)
    flux = positions.new_tensor([300, 250])
    conditioned = []

    class Response:
        def pixel_fractions(self, detector_xy, source_xy):
            return (1 + source_xy[..., 0] / 10) * GaussianPixelResponse(
                source_xy.new_tensor([0.85, 0.90])
            )(detector_xy - source_xy)

    response = Response()
    for index, exposure in enumerate(_exposures(positions, flux)):
        stamp = exposure.stamp
        transform = exposure.reference_to_detector
        assert transform is not None
        centers = transform(positions)
        columns = response.pixel_fractions(stamp.pixel_xy[..., None, :], centers)
        stamp = replace(stamp, data=columns @ flux + 2 + index)
        conditioned.append(CrowdedFieldExposure(stamp, response, transform))

    result = profile_crowded_field(conditioned, positions)
    torch.testing.assert_close(result.flux, flux)
    assert result.chi2 < 1e-20
