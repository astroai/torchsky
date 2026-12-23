"""torchsky.experimental.render: items through a tabulated PSF onto detector pixels.

The checks follow the One Sky v7 renderer gates (harness campaign onesky_v7/test1_f6):
closed-form pixel integrals of a Gaussian PSF, flux independent of sub-pixel position, an
exact adjoint, exact coordinate gradients at the edges of the padded grid, no periodic
ghosts of items outside the image, tiles equal to the full frame, and the kernel gradient.
"""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.experimental.render import PSFModes, Renderer, TiledRenderer

F64 = torch.float64
H, W = 60, 80


def _erf_image(
    h: int, w: int, x: float, y: float, var_x: float, var_y: float
) -> torch.Tensor:
    """Exact integral over each pixel of an axis-aligned Gaussian centred at (x, y)."""
    xs = torch.arange(w, dtype=F64)
    ys = torch.arange(h, dtype=F64)
    sx, sy = math.sqrt(2.0 * var_x), math.sqrt(2.0 * var_y)
    gx = 0.5 * (torch.erf((xs + 0.5 - x) / sx) - torch.erf((xs - 0.5 - x) / sx))
    gy = 0.5 * (torch.erf((ys + 0.5 - y) / sy) - torch.erf((ys - 0.5 - y) / sy))
    return gy[:, None] * gx[None, :]


def _cov(var: float, e: float = 0.0) -> list[list[float]]:
    return [[var * (1 + e), 0.3 * var * e], [0.3 * var * e, var * (1 - e)]]


def _renderer(pad: int | None = None, **kwargs) -> Renderer:
    psf = PSFModes.gaussian(1.0, oversample=4, half_width=5)
    return Renderer(psf, (H, W), pad=pad, **kwargs)


def _render(r: Renderer, xy, cov) -> torch.Tensor:
    centers = torch.tensor(xy, dtype=F64).reshape(-1, 2)
    shape = torch.tensor(cov, dtype=F64).reshape(-1, 2, 2)
    flux = torch.zeros((centers.shape[0], r.n_modes), dtype=F64)
    flux[:, 0] = 1.0
    return r(centers, shape, flux)


@pytest.mark.parametrize("levels", [1, 4])
def test_gaussian_psf_matches_closed_form_pixel_integrals(levels: int) -> None:
    h, w = 31, 43
    psf = PSFModes.gaussian(1.2, oversample=4, half_width=8)
    r = Renderer(psf, (h, w), levels=levels)
    cases = [
        ((15.3, 12.7), (0.0, 0.0)),  # exact point
        ((20.25, 10.5), (9.0, 4.0)),  # anisotropic item
        ((-2.25, 2.5), (0.0, 0.0)),  # point just outside the image
        ((27.25, 30.5), (25.0, 9.0)),  # item across the bottom edge
        ((21.0, 15.0), (64.0, 36.0)),  # wide item, coarse level with the pyramid
    ]
    for (x, y), (vx, vy) in cases:
        img = r(
            torch.tensor([[x, y]], dtype=F64),
            torch.diag_embed(torch.tensor([[vx, vy]], dtype=F64)),
            torch.ones((1, 1), dtype=F64),
        )
        ref = _erf_image(h, w, x, y, vx + 1.44, vy + 1.44)
        assert float((img - ref).abs().max()) <= 1e-6
        assert abs(float(img.sum() - ref.sum())) <= 1e-6


def test_pixel_integrated_psf_is_not_integrated_twice() -> None:
    sigma, o, half = 1.1, 4, 8
    optical = PSFModes.gaussian(sigma, oversample=o, half_width=half)
    # the same PSF tabulated as an effective PSF: each sample is the pixel integral at that offset
    size = 2 * half * o + 1
    u = (torch.arange(size, dtype=F64) - size // 2) / o
    s = math.sqrt(2.0) * sigma
    g = 0.5 * (torch.erf((u + 0.5) / s) - torch.erf((u - 0.5) / s))
    effective = PSFModes((g[:, None] * g[None, :])[None], o, pixel_integrated=True)
    centers = torch.tensor([[20.3, 17.8], [40.6, 30.1]], dtype=F64)
    shape = torch.tensor([_cov(0.0), _cov(4.0, 0.3)], dtype=F64)
    flux = torch.tensor([[1.0], [2.0]], dtype=F64)
    a = Renderer(optical, (H, W))(centers, shape, flux)
    b = Renderer(effective, (H, W))(centers, shape, flux)
    assert float((a - b).abs().max()) <= 1e-6


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 1e-6)])
def test_flux_does_not_depend_on_subpixel_position(
    dtype: torch.dtype, tol: float
) -> None:
    r = _renderer(dtype=dtype)
    zero = torch.zeros((1, 2, 2), dtype=dtype)
    one = torch.ones((1, 1), dtype=dtype)
    for t in torch.linspace(0.0, 1.0, 9).tolist():
        img = r(torch.tensor([[30.0 + t, 25.0 + 0.37 * t]], dtype=dtype), zero, one)
        assert abs(float(img.sum()) - 1.0) <= tol


def test_adjoint_is_exact_with_shape_modes_and_off_grid_items() -> None:
    psf = PSFModes.gaussian(1.0, oversample=4, half_width=5, shape_modes=True)
    r = Renderer(psf, (H, W))
    gen = torch.Generator().manual_seed(3)
    centers = torch.tensor(
        [
            [40.0, 30.0],
            [-60.0, 30.0],
            [-12.0, 30.0],
            [-45.0, 30.0],
            [W + 50.0, 20.0],
            [20.0, H + 3.0],
        ],
        dtype=F64,
    )
    shape = torch.tensor(
        [_cov(v, 0.2) for v in (0.0, 0.0, 25.0, 400.0, 9.0, 4.0)], dtype=F64
    )
    flux = torch.randn((6, 3), generator=gen, dtype=F64)
    image = torch.randn((H, W), generator=gen, dtype=F64)
    lhs = float((r(centers, shape, flux) * image).sum())
    adj = r.adjoint(centers, shape, image)
    rhs = float((adj * flux).sum())
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), 1.0)
    # items off the grid have no response: a periodic ghost would give them one
    assert float(adj[1].abs().max()) == 0.0 and float(adj[4].abs().max()) == 0.0
    # autograd through forward gives the adjoint
    flux.requires_grad_(True)
    (r(centers, shape, flux) * image).sum().backward()
    assert flux.grad is not None
    torch.testing.assert_close(flux.grad, adj, rtol=1e-10, atol=1e-12)


FAR = [
    ((-60.0, 30.0), 0.0),
    ((-300.0, 30.0), 0.0),
    ((W + 50.0, 20.0), 0.0),
    ((40.0, -90.0), 0.0),
    ((40.0, H + 200.0), 0.0),
    ((-100.0, 30.0), 100.0),
    ((-250.0, 30.0), 400.0),
]


@pytest.mark.parametrize("xy,var", FAR)
def test_items_far_outside_the_image_render_nothing(xy, var) -> None:
    img = _render(_renderer(), [xy], [_cov(var, 0.3)])
    assert float(img.abs().max()) < 1e-12


EDGE = [
    ((-3.0, 30.0), 0.0),
    ((2.5, 30.2), 0.0),
    ((W + 4.0, 10.0), 0.0),
    ((-12.0, 30.0), 25.0),
    ((40.0, -18.0), 49.0),
    ((-30.0, -30.0), 225.0),
    ((40.0, 30.0), 400.0),  # larger than the image and its padding
    ((10.0, 20.0), 400.0),  # its stencil reaches past the grid on one side only
    ((40.0, 30.0), 2500.0),
]


@pytest.mark.parametrize("xy,var", EDGE)
def test_items_across_the_edge_match_a_wide_padding(xy, var) -> None:
    img = _render(_renderer(), [xy], [_cov(var, 0.2)])
    ref = _render(_renderer(pad=200), [xy], [_cov(var, 0.2)])
    # an edge item goes to the finest grid, the wide-padding one to a coarse level: they
    # agree to the pyramid's own accuracy
    scale = max(float(ref.abs().max()), 1e-300)
    assert float((img - ref).abs().max()) <= 1e-4 * scale
    assert abs(float(img.sum() - ref.sum())) <= 1e-5 * max(abs(float(ref.sum())), 1e-12)


GRAD = [
    ((40.0, 30.0), 25.0),  # inside, coarse level
    ((-12.0, 30.0), 25.0),  # across the grid edge, points dropped off the grid
    ((-45.0, 30.0), 400.0),
    ((40.0, 30.0), 400.0),
    ((10.0, 50.0), 1e4),  # wider than the grid: lattice normalisation
    ((-1.3, 30.2), 0.0),  # exact point at the edge
]


@pytest.mark.parametrize("xy,var", GRAD)
def test_autograd_coordinate_gradients_match_finite_differences(xy, var) -> None:
    r = _renderer()
    image = (
        torch.randn((H, W), generator=torch.Generator().manual_seed(1), dtype=F64) + 0.3
    )
    centers = torch.tensor([xy], dtype=F64, requires_grad=True)
    shape = torch.tensor([_cov(var, 0.2)], dtype=F64, requires_grad=True)
    flux = torch.ones((1, 1), dtype=F64)
    (r(centers, shape, flux) * image).sum().backward()
    assert centers.grad is not None and shape.grad is not None

    def phi(c: torch.Tensor, s: torch.Tensor) -> float:
        with torch.no_grad():
            return float((r(c, s, flux) * image).sum())

    c0, s0 = centers.detach(), shape.detach()
    analytic, numeric = [], []
    for k in range(2):
        d = torch.zeros_like(c0)
        d[0, k] = 1e-4
        analytic.append(float(centers.grad[0, k]))
        numeric.append((phi(c0 + d, s0) - phi(c0 - d, s0)) / 2e-4)
    step = 1e-4 * max(var, 1.0)
    # a point's covariance sits on the boundary of the positive semidefinite cone, where a
    # central difference is not defined: only its position gradient is checked
    for i, j in ((0, 0), (1, 1), (0, 1)) if var > 0 else ():
        d = torch.zeros_like(s0)
        d[0, i, j] = step
        d[0, j, i] = step
        total = (phi(c0, s0 + d) - phi(c0, s0 - d)) / (2.0 * step)
        # the symmetric perturbation moves both off-diagonal entries
        analytic.append(float(shape.grad[0, i, j]) * (2.0 if i != j else 1.0))
        numeric.append(total)
    tol = 1e-6 * max(abs(v) for v in numeric)
    assert max(abs(a - n) for a, n in zip(analytic, numeric, strict=True)) <= tol


@pytest.mark.parametrize("xy,e", [((40.0, 30.0), 0.0), ((-500.0, 30.0), 0.3)])
def test_an_item_far_larger_than_the_grid_renders_at_bounded_cost(xy, e) -> None:
    # sigma 1000 pixels: a full stencil would hold ~1e9 points; clipped to the grid it costs
    # one grid and renders the Gaussian (the PSF and the pixel are negligible beside it)
    r = _renderer()
    assert r._points(15600, 1) == r._h_f * r._w_f
    var = 1e6
    img = _render(r, [xy], [_cov(var, e)])
    total = torch.tensor(_cov(var, e), dtype=F64) + torch.eye(2, dtype=F64)
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=F64), torch.arange(W, dtype=F64), indexing="ij"
    )
    d = torch.stack([xx - xy[0], yy - xy[1]], dim=-1)
    q = torch.einsum("...i,ij,...j->...", d, torch.linalg.inv(total), d)
    ref = torch.exp(-0.5 * q) / (2.0 * math.pi * torch.sqrt(torch.linalg.det(total)))
    assert float((img - ref).abs().max()) <= 1e-6 * float(ref.max())


def test_tiles_equal_the_full_frame_and_follow_kernel_updates() -> None:
    h, w = 38, 49
    psf = PSFModes.gaussian(1.2, oversample=4, half_width=8, shape_modes=True)
    centers = torch.tensor(
        [[-13.5, 16.5], [20.5, -11.5], [44.5, 37.5], [4.5, 5.5]], dtype=F64
    )
    shape = torch.tensor(
        [
            [[64.0, 7.0], [7.0, 8.0]],
            [[12.0, -9.0], [-9.0, 32.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[4.0, 0.0], [0.0, 4.0]],
        ],
        dtype=F64,
    )
    flux = torch.tensor(
        [[220.0, -1.0, -3.0], [140.0, 5.0, 4.0], [12.0, 0.5, -0.5], [10.0, -2.0, 3.0]],
        dtype=F64,
    )
    image = torch.randn((h, w), generator=torch.Generator().manual_seed(888), dtype=F64)

    def quantities(r) -> list[torch.Tensor]:
        c = centers.clone().requires_grad_(True)
        s = shape.clone().requires_grad_(True)
        a = flux.clone().requires_grad_(True)
        out = r(c, s, a)
        (out * image).sum().backward()
        return [
            out.detach(),
            r.adjoint(centers, shape, image),
            a.grad,
            c.grad,
            s.grad,
            r.kernel_gradient(centers, shape, flux, image),
        ]

    full = Renderer(psf, (h, w), pad=64, levels=1)
    tiled = TiledRenderer(psf, (h, w), tile=17, halo=1, levels=1)
    exact = quantities(full)
    per_item = sum(
        full(centers[i : i + 1], shape[i : i + 1], flux[i : i + 1]) for i in range(4)
    )
    torch.testing.assert_close(exact[0], per_item, rtol=0, atol=1e-12)
    for actual, expected in zip(quantities(tiled), exact, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)

    # with the pyramid, tiles and the full frame both match the one-level render to the
    # coarse levels' accuracy
    pyramid_full = Renderer(psf, (h, w), pad=64, levels=3)
    pyramid_tiled = TiledRenderer(psf, (h, w), tile=17, halo=1, levels=3)
    for f, t, e in zip(
        quantities(pyramid_full), quantities(pyramid_tiled), exact, strict=True
    ):
        scale = float(e.abs().max())
        err_full = float((f - e).abs().max())
        assert err_full <= 1e-5 * scale
        assert float((t - e).abs().max()) <= err_full + 1e-6 * scale

    kernel = full.kernel.clone()
    kernel[0, full._c_k, full._c_k] += 1e-2
    for r in (full, tiled):
        r.set_kernel(kernel, project=False)
    torch.testing.assert_close(
        tiled(centers, shape, flux), full(centers, shape, flux), rtol=0, atol=1e-12
    )


def test_tiles_exclude_distant_periodic_images() -> None:
    psf = PSFModes.gaussian(1.2, oversample=4, half_width=8)
    tiled = TiledRenderer(psf, (14, 33), tile=11, halo=1)
    centers = torch.tensor([[460.0, -713.0]], dtype=F64)
    shape = torch.eye(2, dtype=F64)[None] * 14.0
    assert (
        torch.count_nonzero(tiled(centers, shape, torch.full((1, 1), 1e12, dtype=F64)))
        == 0
    )
    assert (
        torch.count_nonzero(
            tiled.adjoint(centers, shape, torch.ones((14, 33), dtype=F64))
        )
        == 0
    )


def test_kernel_gradient_matches_finite_differences() -> None:
    psf = PSFModes.gaussian(1.0, oversample=3, half_width=5, shape_modes=True)
    r = Renderer(psf, (24, 28), oversample=3)
    gen = torch.Generator().manual_seed(5)
    centers = torch.tensor([[10.3, 12.6], [17.8, 6.1], [5.5, 18.2]], dtype=F64)
    shape = torch.tensor([_cov(0.0), _cov(6.0, 0.3), _cov(2.0)], dtype=F64)
    flux = torch.randn((3, 3), generator=gen, dtype=F64)
    image = torch.randn((24, 28), generator=gen, dtype=F64)
    grad = r.kernel_gradient(centers, shape, flux, image)
    base = r.kernel.clone()
    direction = torch.randn(base.shape, generator=gen, dtype=F64)

    def phi(kernel: torch.Tensor) -> float:
        r.set_kernel(kernel, project=False)
        return float((r(centers, shape, flux) * image).sum())

    numeric = (phi(base + 1e-3 * direction) - phi(base - 1e-3 * direction)) / 2e-3
    analytic = float((grad * direction).sum())
    # the image is linear in the kernel: the central difference is exact to rounding
    assert abs(analytic - numeric) <= 1e-9 * max(abs(numeric), 1.0)


def test_projected_kernels_keep_flux_and_centroid() -> None:
    r = _renderer()
    gen = torch.Generator().manual_seed(9)
    kernel = r.kernel + 1e-3 * torch.randn(r.kernel.shape, generator=gen, dtype=F64)
    r.set_kernel(kernel)
    o = r.oversample
    axis = (torch.arange(r.kernel.shape[-1], dtype=F64) - r._c_k) / o
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    k0 = r.kernel[0]
    for py in range(o):
        for px in range(o):
            assert abs(float(k0[py::o, px::o].sum()) - 1.0) <= 1e-12
    assert abs(float((k0 * xx).sum())) <= 1e-12 and abs(float((k0 * yy).sum())) <= 1e-12
    img = _render(r, [(30.37, 25.81)], [_cov(0.0)])
    assert abs(float(img.sum()) - 1.0) <= 1e-12


def test_invalid_inputs_fail_closed() -> None:
    r = _renderer()
    c = torch.tensor([[10.0, 10.0]], dtype=F64)
    a = torch.ones((1, 1), dtype=F64)
    with pytest.raises(ValueError, match="symmetric"):
        r(c, torch.tensor([[[1.0, 0.5], [0.0, 1.0]]], dtype=F64), a)
    with pytest.raises(ValueError, match="semidefinite"):
        r(c, torch.tensor([[[1.0, 2.0], [2.0, 1.0]]], dtype=F64), a)
    with pytest.raises(ValueError, match="flux"):
        r(c, torch.zeros((1, 2, 2), dtype=F64), torch.ones((1, 2), dtype=F64))
    with pytest.raises(ValueError, match="finite"):
        r(
            torch.tensor([[float("nan"), 1.0]], dtype=F64),
            torch.zeros((1, 2, 2), dtype=F64),
            a,
        )
    with pytest.raises(ValueError, match="pad"):
        Renderer(PSFModes.gaussian(1.0, oversample=4, half_width=5), (H, W), pad=4)
    with pytest.raises(ValueError, match="M odd"):
        PSFModes(torch.ones((1, 4, 4), dtype=F64), 2)


def test_renders_on_each_device_like_cpu(compute_device: torch.device) -> None:
    psf = PSFModes.gaussian(1.0, oversample=4, half_width=5, shape_modes=True)
    centers = torch.tensor([[30.3, 25.6], [55.2, 12.9], [-3.0, 40.0]])
    shape = torch.tensor([_cov(0.0), _cov(16.0, 0.3), _cov(4.0)])
    flux = torch.tensor([[1.0, 0.1, -0.1], [5.0, 0.0, 0.2], [2.0, 0.0, 0.0]])
    ref = Renderer(psf, (H, W))(centers.double(), shape.double(), flux.double())
    r = Renderer(psf, (H, W), device=compute_device, dtype=torch.float32)
    c = centers.to(compute_device).requires_grad_(True)
    img = r(c, shape.to(compute_device), flux.to(compute_device))
    assert img.device.type == compute_device.type and img.dtype == torch.float32
    torch.testing.assert_close(img.cpu().double(), ref, rtol=0, atol=1e-5)
    img.sum().backward()
    assert c.grad is not None and bool(torch.isfinite(c.grad).all())
