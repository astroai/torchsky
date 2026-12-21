"""The FFT profile-likelihood scan against its brute-force float64 oracle."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.redshift_scan import (
    NotPositiveDefiniteError,
    direct_chi2,
    local_minima,
    parabolic_minimum,
    profile_scan,
)

F64 = torch.float64
N, LAGS, MARGIN = 300, (-20, 20), 22
DU = 1.0e-4 * math.log(10.0)


def _templates(n_t: int) -> torch.Tensor:
    x = torch.arange(n_t, dtype=F64)
    lines = sum(
        -0.6 * torch.exp(-0.5 * ((x - centre) / 2.5) ** 2)
        for centre in (60.0, 140.0, 215.0, 290.0)
    )
    return torch.stack([1.0 + lines, torch.sin(x / 17.0)])


def _problem(true_lag: int = 7, snr: float = 50.0, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    n_t = N + 2 * MARGIN
    templates = _templates(n_t)
    offset = -MARGIN
    x = torch.linspace(-1.0, 1.0, N, dtype=F64)
    basis = torch.stack([torch.ones_like(x), x])[None]  # [1, M, N]
    i = torch.arange(N)
    shifted = templates[:, i - true_lag - offset]  # [K, N]
    truth = (1.3 * shifted[0] + 0.2 * shifted[1]) * (1.0 + 0.1 * x)
    flux = truth + torch.randn(2, N, generator=g, dtype=F64) / snr
    weight = torch.full((2, N), snr**2, dtype=F64)
    weight[1, 40:60] = 0.0  # unusable pixels are ignored
    flux[1, 40:60] = math.nan
    return flux, weight, templates, basis, offset


@pytest.mark.parametrize("reference", ["best-constant", "per-lag"])
def test_profile_scan_matches_the_direct_oracle(reference: str) -> None:
    flux, weight, templates, basis, offset = _problem()
    scan = profile_scan(
        flux,
        weight,
        templates,
        basis,
        LAGS,
        du=DU,
        template_offset=offset,
        reference=reference,
    )
    oracle = direct_chi2(flux, weight, templates, basis, LAGS, template_offset=offset)
    assert scan.chi2.shape == (2, LAGS[1] - LAGS[0] + 1)
    torch.testing.assert_close(scan.chi2, oracle, rtol=0, atol=1e-6)
    torch.testing.assert_close(scan.zeta, scan.lags.to(F64) * DU)
    assert scan.n_pixels.tolist() == [N, N - 20]
    best = scan.lags[scan.chi2.argmin(-1)]
    assert best.tolist() == [7, 7]
    assert bool(scan.minima.gather(-1, scan.chi2.argmin(-1, keepdim=True)).all())


def test_coefficients_are_the_least_squares_solution() -> None:
    flux, weight, templates, basis, offset = _problem(snr=1.0e6)
    scan = profile_scan(
        flux,
        weight,
        templates,
        basis,
        (7, 7),
        du=DU,
        template_offset=offset,
        return_coefficients=True,
    )
    assert scan.coefficients is not None
    a = scan.coefficients[0, 0]  # [K, M]: the truth is 1.3·(1 + 0.1x), 0.2·(1 + 0.1x)
    expected = torch.tensor([[1.3, 0.13], [0.2, 0.02]], dtype=F64)
    torch.testing.assert_close(a, expected, rtol=0, atol=1e-5)


def test_a_degenerate_basis_is_refused_unless_regularised() -> None:
    flux, weight, templates, basis, offset = _problem()
    twins = torch.cat([templates[:1], templates[:1]])
    with pytest.raises(NotPositiveDefiniteError) as info:
        profile_scan(flux, weight, twins, basis, LAGS, du=DU, template_offset=offset)
    assert info.value.mask.shape == (2, LAGS[1] - LAGS[0] + 1)
    assert bool(info.value.mask.all())
    ridge = profile_scan(
        flux, weight, twins, basis, LAGS, du=DU, template_offset=offset, ridge=1e-6
    )
    oracle = direct_chi2(
        flux, weight, twins, basis, LAGS, template_offset=offset, ridge=1e-6
    )
    torch.testing.assert_close(ridge.chi2, oracle, rtol=0, atol=1e-6)


def test_pixels_without_a_template_sample_fail_closed_or_drop() -> None:
    flux, weight, templates, basis, offset = _problem()
    short = templates[:, : N + MARGIN]  # no template sample at the positive lags' tail
    with pytest.raises(ValueError):
        profile_scan(flux, weight, short, basis, LAGS, du=DU, template_offset=offset)
    dropped = profile_scan(
        flux,
        weight,
        short,
        basis,
        LAGS,
        du=DU,
        template_offset=offset,
        outside="drop",
    )
    assert bool((dropped.n_pixels < torch.tensor([N, N - 20])).all())
    oracle = direct_chi2(
        flux, weight, short, basis, LAGS, template_offset=offset, outside="drop"
    )
    torch.testing.assert_close(dropped.chi2, oracle, rtol=0, atol=1e-6)


def test_local_and_parabolic_minima_of_a_parabola() -> None:
    lags = torch.arange(-5, 6)
    chi2 = (lags.to(F64) - 2.3).square()[None] * 4.0 + 1.0
    minima = local_minima(chi2)
    assert minima[0].nonzero().flatten().tolist() == [7]  # lag 2
    vertex = parabolic_minimum(chi2, lags, torch.tensor([7]))
    torch.testing.assert_close(vertex.lag, torch.tensor([2.3], dtype=F64))
    torch.testing.assert_close(vertex.chi2, torch.tensor([1.0], dtype=F64))
    torch.testing.assert_close(vertex.curvature, torch.tensor([8.0], dtype=F64))


def test_local_minima_reports_a_plateau_once_and_never_an_end() -> None:
    chi2 = torch.tensor([[1.0, 3.0, 2.0, 2.0, 2.0, 4.0, 3.0]], dtype=F64)
    assert local_minima(chi2)[0].nonzero().flatten().tolist() == [2]
