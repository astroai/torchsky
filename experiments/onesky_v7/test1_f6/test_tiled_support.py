"""Detector-edge and seam regressions for the tiled free-form response."""

from __future__ import annotations

import numpy as np
import torch

from candidate_b_freeform import FreeFormFFTF6, TiledFreeFormFFTF6
from psf_models import make_gaussian_optical_psf
from ref_f6 import exact_erf_pixel_gaussian_2d


def test_tiled_support_matches_direct_pixel_integrals_and_transpose() -> None:
    h, w = 31, 43
    basis = make_gaussian_optical_psf(sigma_pix=1.2, oversample=4, half_native=8)
    # Point outside the detector, broad clipped source, and emission spanning several seams.
    pos = torch.tensor(
        [[-2.25, 2.5], [-30.25, 15.5], [27.25, 30.5]], dtype=torch.float64
    )
    variances = torch.tensor([[0, 0], [169, 9], [25, 9]], dtype=pos.dtype)
    cov = torch.diag_embed(variances)
    weights = torch.tensor([[10.0], [400.0], [85.0]], dtype=pos.dtype)
    direct = torch.tensor(
        np.stack(
            [
                exact_erf_pixel_gaussian_2d(h, w, px, py, vx + 1.2**2, vy + 1.2**2)
                for (px, py), (vx, vy) in zip(
                    pos.tolist(), variances.tolist(), strict=True
                )
            ]
        )
    )
    expected = torch.einsum("n,nij->ij", weights[:, 0], direct)
    image = torch.sin(torch.arange(h * w, dtype=pos.dtype) / 17).reshape(h, w)
    expected_transpose = torch.einsum("nij,ij->n", direct, image)[:, None]
    for halo in (None, 1):
        tiled = TiledFreeFormFFTF6(
            basis, h, w, tile_size=15, halo_native=halo, max_pyramid_levels=1
        )
        actual = tiled.forward(pos, cov, weights)
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-4)
        torch.testing.assert_close(actual.sum(), expected.sum(), rtol=0, atol=2e-3)
        assert 0 < float(actual.sum()) < float(weights.sum())
        assert float(actual[2, 0]) > 0.1
        actual_transpose = tiled.transpose(pos, cov, image)
        torch.testing.assert_close(
            actual_transpose, expected_transpose, rtol=0, atol=2e-4
        )
        torch.testing.assert_close(
            (actual * image).sum(),
            (actual_transpose * weights).sum(),
            rtol=1e-12,
            atol=1e-12,
        )


def test_tiled_support_matches_padded_full_frame_with_gradients() -> None:
    h, w = 38, 49
    basis = make_gaussian_optical_psf(
        sigma_pix=1.2, oversample=4, half_native=8, with_modes=True
    )
    pos = torch.tensor(
        [[-13.5, 16.5], [20.5, -11.5], [44.5, 37.5], [4.5, 5.5]], dtype=torch.float64
    )
    cov = torch.tensor(
        [
            [[64.0, 7.0], [7.0, 8.0]],
            [[12.0, -9.0], [-9.0, 32.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[4.0, 0.0], [0.0, 4.0]],
        ],
        dtype=pos.dtype,
    )
    weights = torch.tensor(
        [[220.0, -1.0, -3.0], [140.0, 5.0, 4.0], [12.0, 0.5, -0.5], [10.0, -2.0, 3.0]],
        dtype=pos.dtype,
    )
    residual = torch.randn(
        (h, w), generator=torch.Generator().manual_seed(888), dtype=pos.dtype
    )

    def quantities(op):
        return [
            op.forward(pos, cov, weights),
            op.transpose(pos, cov, residual),
            *op.transpose_with_coords(pos, cov, weights, residual),
            op.kernel_grad_h0(pos, cov, weights[:, 0], residual),
        ]

    # One level: the tiled render is the padded full frame's to rounding.
    full = FreeFormFFTF6(basis, h, w, pad_native=64, max_pyramid_levels=1)
    # Odd tile size exercises the shared coarse-grid phase and uneven image edges.
    tiled = TiledFreeFormFFTF6(
        basis, h, w, tile_size=17, halo_native=1, max_pyramid_levels=1
    )
    expected_forward = full.forward(pos, cov, weights)
    per_atom = sum(
        full.forward(pos[i : i + 1], cov[i : i + 1], weights[i : i + 1])
        for i in range(pos.shape[0])
    )
    torch.testing.assert_close(expected_forward, per_atom, rtol=0, atol=1e-12)
    exact = quantities(full)
    for actual, expected in zip(quantities(tiled), exact, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)

    # Pyramid: an atom whose stencil crosses the edge of a padded grid is placed on the finest grid
    # (`_assign_pyramid_levels`), and a tile's grid is not the full frame's, so the two may place the same
    # atom on different levels. Both then match the exact one-level render to the coarse levels' accuracy,
    # 1e-5 of each quantity's scale (the padded full frame's own error here is up to 3.7e-6 of it, in the
    # covariance gradients; a periodic ghost or a dropped tile misses by orders of magnitude), and tiling
    # adds at most 1e-6 of the scale to the full frame's error.
    pyramid_full = FreeFormFFTF6(basis, h, w, pad_native=64, max_pyramid_levels=3)
    pyramid_tiled = TiledFreeFormFFTF6(
        basis, h, w, tile_size=17, halo_native=1, max_pyramid_levels=3
    )

    def check_pyramid(full_q, tiled_q, exact_q) -> None:
        for f, t, e in zip(full_q, tiled_q, exact_q, strict=True):
            scale = float(e.abs().max())
            err_full = float((f - e).abs().max())
            err_tiled = float((t - e).abs().max())
            assert err_full <= 1e-5 * scale, (err_full, scale)
            assert err_tiled <= err_full + 1e-6 * scale, (err_tiled, err_full, scale)

    check_pyramid(quantities(pyramid_full), quantities(pyramid_tiled), exact)

    updated = full.h_k[0].clone()
    updated[full.c_k, full.c_k] += 1e-2
    for op in (full, tiled, pyramid_full, pyramid_tiled):
        op.update_h0(updated, project_gauge=False)
    expected_forward = full.forward(pos, cov, weights)
    torch.testing.assert_close(
        tiled.forward(pos, cov, weights), expected_forward, rtol=0, atol=1e-12
    )
    check_pyramid(
        [pyramid_full.forward(pos, cov, weights)],
        [pyramid_tiled.forward(pos, cov, weights)],
        [expected_forward],
    )


def test_tiled_support_excludes_distant_periodic_images() -> None:
    h, w = 14, 33
    basis = make_gaussian_optical_psf(sigma_pix=1.2, oversample=4, half_native=8)
    tiled = TiledFreeFormFFTF6(basis, h, w, tile_size=11, halo_native=1)
    pos = torch.tensor([[460.0, -713.0]], dtype=torch.float64)
    cov = torch.eye(2, dtype=pos.dtype)[None] * 14.0
    weights = torch.full((1, 1), 1e12, dtype=pos.dtype)
    image = torch.ones((h, w), dtype=pos.dtype)
    assert torch.count_nonzero(tiled.forward(pos, cov, weights)) == 0
    assert torch.count_nonzero(tiled.transpose(pos, cov, image)) == 0
