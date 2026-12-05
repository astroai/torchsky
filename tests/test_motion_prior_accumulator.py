"""Streaming empirical motion priors: MotionPriorAccumulator."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
import torch

from torchsky.catalogs import MotionPrior, MotionPriorAccumulator
from torchsky.sphere import healpix

D = torch.float64


def _reference(
    n: int,
    seed: int,
    offset: tuple[float, float] = (0.0, 0.0),
    *,
    sky: int | None = None,
    patch_deg: float = 8.0,
) -> tuple[torch.Tensor, ...]:
    """A dense patch plus ``sky`` rows scattered over the sphere."""
    g = torch.Generator().manual_seed(seed)
    k = n - (n // 2 if sky is None else sky)
    lon = torch.cat(
        (31.0 + patch_deg * torch.rand(k, generator=g, dtype=D),
         360.0 * torch.rand(n - k, generator=g, dtype=D))
    )  # fmt: skip
    u = 2.0 * torch.rand(n - k, generator=g, dtype=D) - 1.0
    lat = torch.cat(
        (
            -9.0 + patch_deg * torch.rand(k, generator=g, dtype=D),
            torch.rad2deg(torch.asin(u)),
        )
    )
    pe = offset[0] + 3.0 * torch.randn(n, generator=g, dtype=D)
    pn = offset[1] + 0.6 * (pe - offset[0]) + 2.0 * torch.randn(n, generator=g, dtype=D)
    pe[::97] = math.nan  # rows without a proper motion are skipped
    lon[5::211] = math.nan
    return lon, lat, pe, pn


def _assert_rel(actual: torch.Tensor, expected: torch.Tensor, rel: float) -> None:
    scale = float(expected.abs().max())
    torch.testing.assert_close(actual, expected, rtol=rel, atol=rel * scale)


def test_batches_merge_and_checkpoint_match_from_reference() -> None:
    n, order, min_count = 30_000, 4, 40
    lon, lat, pe, pn = _reference(n, seed=1, offset=(250.0, -120.0))
    ref = MotionPrior.from_reference(lon, lat, pe, pn, order=order, min_count=min_count)

    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(n, generator=g)
    cuts = torch.sort(torch.randint(1, n, (8,), generator=g)).values.tolist()
    batches = torch.tensor_split(perm, cuts)
    accs = [MotionPriorAccumulator(order) for _ in range(3)]
    for b, rows in enumerate(batches):
        accs[b % 3].update(lon[rows], lat[rows], pe[rows], pn[rows])
    buf = io.BytesIO()
    torch.save(accs[1].state_dict(), buf)
    buf.seek(0)
    restored = MotionPriorAccumulator.from_state_dict(torch.load(buf))
    merged = accs[0].merge(restored).merge(accs[2])
    assert merged is accs[0]
    prior = merged.finalize(min_count=min_count)

    assert prior.order == order
    _assert_rel(prior.mean, ref.mean, 1e-12)
    _assert_rel(prior.cov, ref.cov, 1e-12)


def test_pooling_matches_a_direct_two_pass_oracle() -> None:
    order, min_count = 3, 25
    # A 2-degree patch inside one order-3 cell and a sparse sky: the cells around
    # the patch pool at orders 2, 1 and 0, the rest of the sky at the whole sky.
    lon, lat, pe, pn = _reference(3100, seed=2, sky=100, patch_deg=2.0)
    prior = MotionPrior.from_reference(
        lon, lat, pe, pn, order=order, min_count=min_count
    )
    ok = (
        torch.isfinite(lon)
        & torch.isfinite(lat)
        & torch.isfinite(pe)
        & torch.isfinite(pn)
    )
    pix = healpix.ang2pix(2**order, lon[ok], lat[ok], nest=True, lonlat=True)
    pix = pix.to(torch.int64).numpy()
    pm = torch.stack((pe[ok], pn[ok]), -1).numpy()
    levels_used = set()
    for cell in range(12 * 4**order):
        for depth in range(order + 1):
            members = (pix >> (2 * depth)) == (cell >> (2 * depth))
            if members.sum() >= min_count:
                levels_used.add(depth)
                break
        else:
            members = np.ones(len(pix), dtype=bool)
            levels_used.add("sky")
        x = pm[members]
        np.testing.assert_allclose(
            prior.mean[cell].numpy(), x.mean(0), rtol=1e-12, atol=1e-13
        )
        np.testing.assert_allclose(
            prior.cov[cell].numpy(), np.cov(x.T), rtol=1e-12, atol=1e-12
        )
    assert levels_used == {0, 1, 2, 3, "sky"}  # the test covers every rule


def test_moments_survive_a_large_proper_motion_offset() -> None:
    # Raw sums of squares lose a unit variance under a 1e8 mas/yr mean entirely.
    g = torch.Generator().manual_seed(3)
    n = 4000
    lon = 360.0 * torch.rand(n, generator=g, dtype=D)
    lat = torch.rad2deg(torch.asin(2.0 * torch.rand(n, generator=g, dtype=D) - 1.0))
    pe = 1e8 + torch.randn(n, generator=g, dtype=D)
    pn = -1e8 + 0.5 * torch.randn(n, generator=g, dtype=D)
    acc = MotionPriorAccumulator(0)
    for rows in torch.arange(n).tensor_split(10):
        acc.update(lon[rows], lat[rows], pe[rows], pn[rows])
    prior = acc.finalize(min_count=2)
    pix = healpix.ang2pix(1, lon, lat, nest=True, lonlat=True).to(torch.int64).numpy()
    pm = torch.stack((pe, pn), -1).numpy()
    for cell in range(12):
        x = pm[pix == cell]
        np.testing.assert_allclose(
            prior.cov[cell].numpy(), np.cov(x.T), rtol=1e-9, atol=1e-9
        )


def test_state_dict_is_sparse_and_validated() -> None:
    acc = MotionPriorAccumulator(5)
    lon = torch.tensor([10.0, 10.0001, 200.0], dtype=D)
    lat = torch.tensor([5.0, 5.0001, -40.0], dtype=D)
    acc.update(
        lon, lat, torch.tensor([1.0, 2.0, 3.0], dtype=D), torch.zeros(3, dtype=D)
    )
    state = acc.state_dict()
    assert state["order"] == 5 and state["cell"].numel() == 2  # occupied cells only
    assert sorted(state["count"].tolist()) == [1, 2]

    def broken(**change: object) -> dict[str, object]:
        out = dict(state)
        out.update(change)
        return out

    cell, count, mean = state["cell"], state["count"], state["mean"]
    for bad, match in (
        (broken(count=torch.zeros_like(count)), "positive"),
        (broken(count=count.to(D)), "positive"),
        (broken(cell=cell + 12 * 4**5), "outside"),
        (broken(cell=torch.stack((cell[0], cell[0]))), "distinct"),
        (broken(mean=mean[:1]), "one count"),
        (broken(mean=torch.full_like(mean, math.nan)), "finite"),
        (broken(order=-1), "order"),
        (broken(order=2.5), "order"),
    ):
        with pytest.raises(ValueError, match=match):
            MotionPriorAccumulator.from_state_dict(bad)


def test_argument_validation() -> None:
    for bad in (-1, 1.5, True, "3"):
        with pytest.raises(ValueError, match="order"):
            MotionPriorAccumulator(bad)  # type: ignore[arg-type]
    assert MotionPriorAccumulator(np.int64(2)).order == 2  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="float64"):
        MotionPriorAccumulator(1, device="mps")
    acc = MotionPriorAccumulator(1)
    with pytest.raises(ValueError, match="different orders"):
        acc.merge(MotionPriorAccumulator(2))
    with pytest.raises(TypeError):
        acc.merge("not an accumulator")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one entry per row"):
        acc.update(torch.zeros(3), torch.zeros(3), torch.zeros(2), torch.zeros(3))
    acc.update(  # non-finite rows only: nothing is added
        torch.tensor([math.nan, 1.0]),
        torch.tensor([0.0, math.inf]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 1.0]),
    )
    with pytest.raises(ValueError, match="at least two"):
        acc.finalize()
    with pytest.raises(ValueError, match="min_count"):
        acc.finalize(min_count=1)
    with pytest.raises(ValueError, match="at least two"):
        MotionPrior.from_reference(
            torch.tensor([1.0]), torch.tensor([0.0]), torch.tensor([1.0]),
            torch.tensor([1.0]), order=0,
        )  # fmt: skip
