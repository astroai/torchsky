"""FreeFormFFTF6 at the edges of its padded grid: atoms outside an exposure's cutout.

The renderer places atoms on a periodic grid padded by pad_nat native pixels. A multi-exposure scene has
atoms that one exposure does not cover (another exposure sees them), often by hundreds of pixels; wrapped
periodically, their light came back into the image as ghosts on the opposite side (real SMACS v5, 13 Dec
2026: 75 % of an off-cutout atom's flux inside a NIRCam cutout). Off-grid stencil points are now dropped,
which is exact because the compact PSF kernel is no longer than the padding, and an atom that straddles the
grid edge stays on the finest pyramid level, where that cut does not ring.

Real SMACS v5.1 (15 Dec 2026) found two more faults of that fix. The normalisation term of the coordinate
gradients summed only the points left on the grid, so an edge atom's position and size gradients were wrong
(the size one even changed sign); and a Stage One slide trial made an atom large enough that its finest-grid
stencil (radius 4660 cells) hit the renderer's fail-closed size bound and stopped the run. A stencil wider than
the grid is now evaluated on the grid's cells only, normalised over the whole lattice in closed form.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_V7 = Path(__file__).resolve().parents[1]
for _d in ("test1_f6", "test2_solver"):
    if str(_V7 / _d) not in sys.path:
        sys.path.insert(0, str(_V7 / _d))

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from psf_models import make_gaussian_optical_psf  # noqa: E402

H, W = 60, 80


def _op(pad: int | None = None) -> FreeFormFFTF6:
    basis = make_gaussian_optical_psf(sigma_pix=1.0, oversample=4, half_native=5)
    return FreeFormFFTF6(basis, H, W, pad_native=pad, device="cpu")


def _render(op: FreeFormFFTF6, xy, cov) -> torch.Tensor:
    p = torch.as_tensor(np.asarray(xy, np.float64)).reshape(-1, 2)
    C = torch.as_tensor(np.asarray(cov, np.float64)).reshape(-1, 2, 2)
    S = torch.zeros((p.shape[0], op.Q1), dtype=op.dtype)
    S[:, 0] = 1.0
    return op.forward(p, C, S)


def _cov(var: float, e: float = 0.0) -> np.ndarray:
    return np.array([[var * (1 + e), 0.3 * var * e], [0.3 * var * e, var * (1 - e)]])


# far outside the cutout on every side, point-like and extended (coarse pyramid levels)
FAR = [
    ((-60.0, 30.0), 0.0),
    ((-300.0, 30.0), 0.0),
    ((W + 50.0, 20.0), 0.0),
    ((40.0, -90.0), 0.0),
    ((40.0, H + 200.0), 0.0),
    ((-150.0, -150.0), 0.0),
    ((-100.0, 30.0), 100.0),
    ((40.0, H + 120.0), 64.0),
    ((-250.0, 30.0), 400.0),
]


@pytest.mark.parametrize("xy,var", FAR)
def test_atoms_far_outside_the_cutout_render_nothing(xy, var):
    op = _op()
    img = _render(op, xy, _cov(var, 0.3))
    # before the fix, e.g. (-60, 30) wrapped to a full-flux ghost at x ~ 68
    assert float(img.abs().max()) < 1e-12


# near or across the edge: the in-image pixels equal a render on a grid padded so far that nothing is cut
EDGE = [
    ((-3.0, 30.0), 0.0),
    ((2.5, 30.2), 0.0),
    ((W + 4.0, 10.0), 0.0),
    ((-12.0, 30.0), 25.0),
    ((-20.0, 25.0), 64.0),
    ((40.0, -18.0), 49.0),
    ((-30.0, -30.0), 225.0),
    ((-45.0, 30.0), 400.0),
    ((40.0, 30.0), 400.0),  # larger than the cutout and its padding
    (
        (10.0, 20.0),
        400.0,
    ),  # off-centre: its square reaches past the grid on one side only
    ((40.0, 30.0), 2500.0),
]


@pytest.mark.parametrize("xy,var", EDGE)
def test_atoms_across_the_edge_match_a_wide_padding(xy, var):
    img = _render(_op(), xy, _cov(var, 0.2))
    ref = _render(_op(pad=200), xy, _cov(var, 0.2))
    # an edge atom is rendered on the finest grid, the wide-padding reference on a coarse one: they agree to
    # the renderer's own accuracy (~1e-5 of the peak here; its gate is 1e-3), and before the fix the
    # half-grid stencil cap cut a large atom by up to 10 %
    scale = max(float(ref.abs().max()), 1e-300)
    assert float((img - ref).abs().max()) <= 1e-4 * scale
    assert abs(float(img.sum()) - float(ref.sum())) <= 1e-5 * max(
        abs(float(ref.sum())), 1e-12
    )


def test_adjoint_and_coordinate_gradients_with_off_grid_atoms():
    op = _op()
    rng = np.random.default_rng(3)
    xy = np.array(
        [
            [40.0, 30.0],
            [-60.0, 30.0],
            [-12.0, 30.0],
            [-45.0, 30.0],
            [W + 50.0, 20.0],
            [20.0, H + 3.0],
        ]
    )
    cov = np.stack([_cov(v, 0.2) for v in (0.0, 0.0, 25.0, 400.0, 9.0, 4.0)])
    p = torch.as_tensor(xy)
    C = torch.as_tensor(cov)
    S = torch.as_tensor(rng.normal(size=(len(xy), op.Q1)))
    R = torch.as_tensor(rng.normal(size=(H, W)))
    lhs = float((op.forward(p, C, S) * R).sum())
    gS = op.transpose(p, C, R)
    rhs = float((gS * S).sum())
    assert abs(lhs - rhs) <= 1e-10 * max(abs(lhs), 1.0)
    gS2, gpos, _ = op.transpose_with_coords(p, C, S, R)
    assert torch.allclose(gS2, gS, rtol=1e-10, atol=1e-12)
    # an atom off the grid has no gradient; the ghost used to give it one
    assert float(gS[1].abs().max()) == 0.0 and float(gS[4].abs().max()) == 0.0
    assert float(gpos[1].abs().max()) == 0.0 and float(gpos[4].abs().max()) == 0.0


# position and covariance gradients of `transpose_with_coords` against central differences of `forward`:
# inside the grid (coarse level), across its edge (finest level, points dropped off the grid), and larger than
# the grid (stencil clipped to it, closed-form normalisation)
GRAD = [
    ((40.0, 30.0), 25.0),
    ((-12.0, 30.0), 25.0),
    ((-30.0, 30.0), 100.0),
    ((-45.0, 30.0), 400.0),
    ((40.0, 30.0), 400.0),
    ((10.0, 50.0), 1e4),
    ((-150.0, 20.0), 4e4),
    ((-1.3, 30.2), 0.0),
]


@pytest.mark.parametrize("xy,var", GRAD)
def test_coordinate_gradients_match_finite_differences(xy, var):
    op = _op()
    rng = np.random.default_rng(1)
    R = torch.as_tensor(rng.normal(size=(H, W))) + 0.3
    p = torch.tensor([xy], dtype=torch.float64)
    C = torch.as_tensor(_cov(var, 0.2))[None]
    S = torch.zeros((1, op.Q1), dtype=torch.float64)
    S[0, 0] = 1.0

    def phi(pp, CC):
        return float((op.forward(pp, CC, S) * R).sum())

    _, gp, gc = op.transpose_with_coords(p, C, S, R)
    an, fd = [], []
    for k in range(2):
        dp = torch.zeros_like(p)
        dp[0, k] = 1e-4
        an.append(float(gp[0, k]))
        fd.append((phi(p + dp, C) - phi(p - dp, C)) / 2e-4)
    hc = 1e-4 * max(var, 1.0)
    for i, j in ((0, 0), (1, 1), (0, 1)):
        dC = torch.zeros_like(C)
        dC[0, i, j] = hc
        dC[0, j, i] = hc
        d = (phi(p, C + dC) - phi(p, C - dC)) / (2.0 * hc)
        an.append(float(gc[0, i, j]))
        fd.append(d if i == j else 0.5 * d)
    # v5.1's edge gradients were off by up to 12 % of the largest component (cov11 of (-45, 30) had the wrong sign)
    tol = 1e-6 * max(abs(x) for x in fd)
    assert max(abs(a - f) for a, f in zip(an, fd)) <= tol


@pytest.mark.parametrize("xy,e", [((40.0, 30.0), 0.0), ((-500.0, 30.0), 0.3)])
def test_an_atom_far_larger_than_the_grid_renders_at_bounded_cost(xy, e):
    # sigma 1000 px: a finest-grid square of radius 15600 cells (9.7e8 points), which the v5.1 renderer refused
    # (the real run stopped on radius 4660); clipped to the grid it costs one grid of points and renders the
    # Gaussian (the PSF, sigma 1 px, and the pixel are negligible against its size)
    op = _op()
    var = 1e6
    assert op._stencil_points(15600, 1) == op.H_f * op.W_f
    img = _render(op, xy, _cov(var, e)).numpy()
    Ct = _cov(var, e) + np.eye(2)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.stack([xx - xy[0], yy - xy[1]], axis=-1)
    q = np.einsum("...i,ij,...j->...", d, np.linalg.inv(Ct), d)
    ref = np.exp(-0.5 * q) / (2.0 * np.pi * np.sqrt(np.linalg.det(Ct)))
    assert float(np.abs(img - ref).max()) <= 1e-6 * float(ref.max())


def test_padding_must_exceed_the_compact_kernel():
    basis = make_gaussian_optical_psf(sigma_pix=1.0, oversample=4, half_native=5)
    with pytest.raises(ValueError):
        FreeFormFFTF6(basis, H, W, pad_native=4, device="cpu")
