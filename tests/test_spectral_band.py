"""Loose CPU gates for the banded spectral operator on a BOSS-sized batch.

Eight 4,600-pixel coadds (``dloglam = 1e-4``, WDISP 1.0 → 1.9 px) on a
47,217-coefficient, 20 km/s knot vector. The bounds are about 10× the
single-thread medians on an idle host (apply 3.6 ms, adjoint 11 ms,
``to_csr(padded=True)`` 1.3 ms, compact ``to_csr`` 85 ms, which copies every
entry); override them through the environment.
Pure torch: this file runs under ``TORCHSKY_DISABLE_CPP=1``.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from collections.abc import Callable

import pytest
import torch

from torchsky.redshift import C_KM_S
from torchsky.spectral_operator import (
    BandOperator,
    band_width_bound,
    knot_vector,
    native_operator,
    pixel_response,
)

pytestmark = [pytest.mark.performance, pytest.mark.needs_float64]

F64 = torch.float64
DU_PIX = 1.0e-4 * math.log(10.0)
N_SPECTRA, N_PIXELS, N_COEFFICIENTS = 8, 4600, 47_217


def _median_seconds(fn: Callable[[], object], *, iters: int = 5) -> float:
    fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(statistics.median(samples))


def _bound(name: str, default: float) -> float:
    return float(os.environ.get(f"TORCHSKY_PERF_GATE_BAND_{name}_S", default))


@pytest.fixture(scope="module")
def boss_batch() -> tuple[BandOperator, torch.Tensor]:
    u_min = math.log(1000.0)
    u_max = u_min + (N_COEFFICIENTS - 3) * 20.0 / C_KM_S
    knots = knot_vector([(1000.0, math.exp(u_max), 20.0)], u_min=u_min, u_max=u_max)
    assert knots.numel() - 4 == N_COEFFICIENTS
    edges = math.log(3600.0) + torch.arange(N_PIXELS + 1, dtype=F64) * DU_PIX
    wdisp = torch.linspace(1.0, 1.9, N_PIXELS, dtype=F64)
    response = pixel_response(
        edges.expand(N_SPECTRA, -1), (wdisp * DU_PIX).expand(N_SPECTRA, -1)
    )
    zeta = torch.log1p(torch.linspace(0.0, 2.0, N_SPECTRA, dtype=F64))
    band = native_operator(knots, response, zeta, layout="band")
    bound = band_width_bound(knots, response, zeta_total=zeta)
    assert bool((band.width.long().reshape(bound.shape) <= bound).all())
    return band.to(dtype=torch.float32), bound


def test_band_memory_is_four_bytes_per_column(boss_batch) -> None:
    band, bound = boss_batch
    n_rows, width = band.values.shape
    assert n_rows == N_SPECTRA * N_PIXELS and width == int(bound.max())
    assert band.nbytes <= n_rows * (4 * width + 8)
    assert band.strictly_increasing.all()


def test_band_apply_adjoint_and_csr_wall_time(boss_batch) -> None:
    band, _ = boss_batch
    gen = torch.Generator().manual_seed(0)
    c = torch.randn(N_COEFFICIENTS, generator=gen)
    y = torch.randn(N_SPECTRA, N_PIXELS, generator=gen)
    assert _median_seconds(lambda: band.apply(c)) < _bound("APPLY", 0.05)
    assert _median_seconds(lambda: band.adjoint(y)) < _bound("ADJOINT", 0.1)
    padded = _median_seconds(lambda: band.to_csr(padded=True))
    assert padded < _bound("TO_CSR_PADDED", 0.02)
    assert _median_seconds(band.to_csr) < _bound("TO_CSR", 1.0)
