"""Render Gaussian and point items through a tabulated PSF onto detector pixels.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Model.** Item ``n`` has a centre ``c_n`` and a covariance ``C_n`` in native
detector pixels (``C_n = 0`` is an exact point) and one amplitude ``a_nq`` per
PSF mode ``K_q``. The rendered image is

.. math::

    I(p) = \\sum_n \\sum_q a_{nq} \\, (K_q * \\mathcal{N}(c_n, C_n))(p),

sampled at the native pixel centres ``p``, where ``K_q`` includes the integral
over one native pixel. Mode 0 carries the flux: every rendered item of unit
mode-0 amplitude inside the image sums to one. Modes ``q >= 1`` are shape
modes of zero flux (focus, astigmatism, a colour term, ...). Their per-item
amplitudes let a PSF vary across the field or with an item's spectrum while
each FFT is taken once per mode, whatever the number of items.

Pixel convention (as :func:`torchsky.scene.render_gaussian_items`): pixel
centres are 0-indexed, ``x`` runs along columns and ``y`` along rows, and an
image of shape ``(H, W)`` has centres ``x = 0..W-1`` and ``y = 0..H-1``.

**Method.** Each item is placed on a grid oversampled ``O`` times as a
Gaussian of covariance ``C_n + sigma_p^2 I`` (``sigma_p = placement_sigma /
O`` native pixels), normalised to unit sum. The tabulated modes are
deconvolved in Fourier space by that placement blur, tapered smoothly below
the grid's Nyquist frequency and cut to a compact kernel, and every one of the
kernel's ``O^2`` sub-pixel phases is set to sum exactly to the mode's flux. So
the rendered flux of an item does not depend on its sub-pixel position, to
rounding. Items wide enough are placed on coarser grids (strides 2, 4, ...)
and their spectra added to the low frequencies of the fine grid, so an item's
cost does not grow with its size. Stencil points that fall off the padded grid
are dropped, never wrapped: an item outside the image leaves no periodic
ghost.

The forward map is linear in the amplitudes. :meth:`Renderer.adjoint` is its
exact algebraic transpose, and the gradients with respect to centres and
covariances come from the same pass in closed form, so the renderer plugs into
autograd (``image.sum().backward()``) without a graph per item.

**Accuracy.** For a Gaussian PSF the rendered pixels match closed-form pixel
integrals to better than ``1e-6`` of the item's flux, points, ellipses, wide
items and items across the image edge alike; the flux is independent of the
sub-pixel position to ``1e-12`` in float64 (``1e-6`` in float32), and the
adjoint is exact to rounding. The One Sky v7 gates on hexagonal-pupil NIRCam
PSFs required ``1e-3``. ``levels=1`` (one grid, no pyramid) removes the coarse
levels' own error, about ``1e-6`` of an item's peak, at a cost that grows with
the item's area.

**Promotion needs**: a comparison with
:class:`torchsky.map.operators.continuous_response.NativeQuadratureResponseOp`
on the same scenes and PSFs, measured cost against scene size in the harness,
and the real-data results of the One Sky v7 campaign
(``campaigns/onesky_v7/test1_f6`` in ``torchsky-harness``) reproduced with this
module.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from ..device import _to

__all__ = ["PSFModes", "Renderer", "TiledRenderer"]

# A placement stencil reaches this many standard deviations along the item's major axis. The
# Gaussian's mass beyond 5.2 sigma in 2-d is exp(-5.2^2 / 2) = 1.3e-6, below the renderer's accuracy.
_STENCIL_SIGMAS = 5.2
# An item goes to the coarser grid of stride s when its smallest placement variance is at least
# (1.15 s sigma_p)^2: the margin keeps its Gaussian below 1e-9 of its peak at that grid's Nyquist.
_LEVEL_MARGIN = 1.15
# Smallest coarse grid kept in the pyramid, in cells per axis.
_MIN_LEVEL_CELLS = 16
# Poisson-sum harmonics |k| <= 2 per axis in the lattice normalisation: the next term is below
# exp(-18 pi^2 sigma^2), 1e-70 at the default placement sigma of 0.95 cells.
_ALIAS_K = 2
# The compact kernel falls smoothly to zero over its outer 2 native pixels.
_KERNEL_EDGE_TAPER = 2.0
# Radial taper of the deconvolved spectrum, as fractions of the bandlimit (when one is declared
# and lies below 0.9 of the grid's Nyquist) or of the Nyquist frequency.
_BAND_TAPER = (1.02, 1.32)
_NYQUIST_TAPER = (0.84, 0.98)
# Stencil elements per chunk, and items per chunk at most.
_CHUNK_ELEMENTS = 4_000_000
_CHUNK_ITEMS = 8192


def _smooth_multiple(n: int, mult: int) -> int:
    """Smallest multiple of ``mult`` that is ``>= n`` and whose quotient has no factor above 5."""
    q = (n + mult - 1) // mult
    while True:
        k = q
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return q * mult
        q += 1


def _smoothstep_down(t: Tensor) -> Tensor:
    t = t.clamp(0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class PSFModes:
    """A PSF tabulated on an oversampled grid: a mean profile and optional shape modes.

    Args:
        modes: ``(Q, M, M)`` samples at pitch ``1 / oversample`` native pixels, ``M`` odd,
            centred on ``(M // 2, M // 2)``. Mode 0 is the PSF; modes ``1..Q-1`` are
            zero-flux shape modes. The renderer normalises every mode exactly (mode 0 to
            unit flux, the others to zero flux) on each sub-pixel phase.
        oversample: samples per native pixel along each axis.
        pixel_integrated: ``True`` when the modes already include the integral over one
            native pixel (an effective PSF); ``False`` for an optical PSF, to which the
            renderer applies the pixel integral itself. It is never applied twice.
        bandlimit: the optical cutoff in cycles per native pixel, if the PSF is band
            limited (``D / lambda`` in pixel units); the deconvolved spectrum is tapered
            just above it rather than at the grid's Nyquist frequency.
    """

    modes: Tensor
    oversample: int
    pixel_integrated: bool = False
    bandlimit: float | None = None

    def __post_init__(self) -> None:
        modes = self.modes
        if not isinstance(modes, Tensor) or not modes.is_floating_point():
            raise TypeError("modes must be a floating-point tensor")
        if (
            modes.ndim != 3
            or modes.shape[1] != modes.shape[2]
            or modes.shape[1] % 2 == 0
        ):
            raise ValueError("modes must have shape (Q, M, M) with M odd")
        if modes.shape[0] == 0 or not bool(torch.isfinite(modes).all()):
            raise ValueError("modes must be nonempty and finite")
        if (
            isinstance(self.oversample, bool)
            or not isinstance(self.oversample, int)
            or self.oversample < 1
        ):
            raise ValueError("oversample must be a positive integer")
        if self.bandlimit is not None and not (
            math.isfinite(self.bandlimit) and self.bandlimit > 0.0
        ):
            raise ValueError("bandlimit must be positive and finite")

    @property
    def n_modes(self) -> int:
        return int(self.modes.shape[0])

    @property
    def reach(self) -> int:
        """Half-width of the tabulated grid, in native pixels, rounded up."""
        return math.ceil(self.modes.shape[1] / (2.0 * self.oversample))

    @classmethod
    def gaussian(
        cls,
        sigma: float,
        *,
        oversample: int = 8,
        half_width: int = 8,
        shape_modes: bool = False,
        dtype: torch.dtype = torch.float64,
    ) -> PSFModes:
        """An isotropic Gaussian optical PSF of width ``sigma`` native pixels.

        With ``shape_modes=True`` two zero-flux modes are added: a radial breathing mode
        (a change of width) and an astigmatism mode (``x^2 - y^2``). With
        ``oversample=8`` and ``sigma >= 0.3`` the tabulation aliases below ``1e-13``.
        """
        if not (math.isfinite(sigma) and sigma > 0.0):
            raise ValueError("sigma must be positive and finite")
        size = 2 * int(half_width) * int(oversample) + 1
        axis = (torch.arange(size, dtype=torch.float64) - size // 2) / oversample
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        r2 = xx * xx + yy * yy
        s2 = float(sigma) ** 2
        k0 = torch.exp(-0.5 * r2 / s2)
        k0 = k0 / k0.sum()
        modes = [k0]
        if shape_modes:
            for profile in ((r2 / s2 - 2.0) * k0, ((xx * xx - yy * yy) / s2) * k0):
                profile = profile - profile.sum() * k0
                modes.append(profile / profile.abs().sum())
        return cls(torch.stack(modes).to(dtype), int(oversample), False, None)


def _deconvolved_kernels(
    psf: PSFModes,
    oversample: int,
    placement_sigma: float,
    half: int,
    sums: Tensor,
) -> Tensor:
    """Compact kernels ``(Q, 2 half O + 1, 2 half O + 1)`` on the renderer's grid, in float64.

    Each mode's spectrum (times the pixel box if the PSF is optical) is divided by the
    placement Gaussian, tapered smoothly to zero below the grid's Nyquist frequency (or just
    above the declared bandlimit), brought back on a local grid wide enough not to wrap, cut
    to ``half`` native pixels with a smooth edge, and every one of its ``O^2`` sub-pixel
    phases is set to sum exactly to ``sums[q]``.
    """
    f64 = torch.float64
    modes = _to(psf.modes.detach(), "cpu", f64)
    o_in = psf.oversample
    o = oversample
    n_modes, m_in, _ = modes.shape
    psf_half = math.ceil((m_in - 1) / (2.0 * o_in))
    l_nat = _smooth_multiple(max(2 * half + 16, 2 * psf_half + 16), 2)
    l_in = o_in * l_nat
    l_f = o * l_nat

    fy_in = torch.fft.fftfreq(l_in, d=1.0 / o_in, dtype=f64)
    fx_in = torch.fft.rfftfreq(l_in, d=1.0 / o_in, dtype=f64)
    if psf.pixel_integrated:
        box: Tensor | float = 1.0
        in_norm = float(o_in * o_in)
    else:
        box = torch.sinc(fy_in)[:, None] * torch.sinc(fx_in)[None, :]
        in_norm = 1.0

    fy = torch.fft.fftfreq(l_f, d=1.0 / o, dtype=f64)
    fx = torch.fft.rfftfreq(l_f, d=1.0 / o, dtype=f64)
    f2 = fy[:, None] ** 2 + fx[None, :] ** 2
    nyquist = 0.5 * o
    cut = psf.bandlimit
    if cut is not None and cut < 0.90 * nyquist:
        f_lo = min(cut * _BAND_TAPER[0], 0.86 * nyquist)
        f_hi = min(max(cut * _BAND_TAPER[1], f_lo + 0.15), 0.98 * nyquist)
    else:
        f_lo, f_hi = _NYQUIST_TAPER[0] * nyquist, _NYQUIST_TAPER[1] * nyquist
    band = _smoothstep_down((torch.sqrt(f2) - f_lo) / max(f_hi - f_lo, 1e-9))
    sigma_p = placement_sigma / o
    gain = torch.exp((2.0 * math.pi**2 * sigma_p**2) * f2.clamp(max=f_hi**2))
    deconv = torch.where(band > 0.0, gain * band, torch.zeros_like(band))

    c_in = m_in // 2
    ny_pos = min((l_in + 1) // 2, (l_f + 1) // 2)
    ny_neg = min(l_in // 2, l_f // 2)
    nx_copy = min(l_in // 2 + 1, l_f // 2 + 1)
    if l_f != l_in and l_f % 2 == 0:
        ny_neg = min(ny_neg, l_f // 2 - 1)
        nx_copy = min(nx_copy, l_f // 2)

    m_k = 2 * half * o + 1
    c_k = m_k // 2
    axis = (torch.arange(m_k, dtype=f64) - c_k) / o
    r_inf = torch.maximum(axis.abs()[:, None], axis.abs()[None, :])
    window = _smoothstep_down(
        (r_inf - (half - _KERNEL_EDGE_TAPER)) / _KERNEL_EDGE_TAPER
    )

    kernels = torch.zeros((n_modes, m_k, m_k), dtype=f64)
    for q in range(n_modes):
        buf = torch.zeros((l_in, l_in), dtype=f64)
        buf[:m_in, :m_in] = modes[q]
        buf = torch.roll(buf, shifts=(-c_in, -c_in), dims=(0, 1))
        spec_in = torch.fft.rfft2(buf) * box / in_norm
        spec = torch.zeros((l_f, l_f // 2 + 1), dtype=torch.complex128)
        spec[:ny_pos, :nx_copy] = spec_in[:ny_pos, :nx_copy]
        if ny_neg > 0:
            spec[-ny_neg:, :nx_copy] = spec_in[-ny_neg:, :nx_copy]
        local = torch.fft.irfft2(spec * deconv * float(o * o), s=(l_f, l_f))
        local = torch.roll(local, shifts=(c_k, c_k), dims=(0, 1))
        kernel = local[:m_k, :m_k] * window
        kernels[q] = _set_phase_sums(kernel, o, float(sums[q]))
    return kernels


def _set_phase_sums(kernel: Tensor, oversample: int, target: float) -> Tensor:
    """Each of the ``O^2`` decimated phases of ``kernel`` made to sum exactly to ``target``.

    A mode with flux is rescaled per phase (its sign pattern unchanged); a zero-flux mode has
    each phase's residual removed in proportion to the magnitude of its samples.
    """
    out = kernel.clone()
    for py in range(oversample):
        for px in range(oversample):
            sub = out[py::oversample, px::oversample]
            total = float(sub.sum())
            if target != 0.0 and abs(total) > 1e-12:
                out[py::oversample, px::oversample] = sub * (target / total)
            else:
                weight = sub.abs()
                norm = float(weight.sum())
                if norm > 1e-15:
                    out[py::oversample, px::oversample] = sub - (total - target) * (
                        weight / norm
                    )
    return out


@dataclass
class _Placement:
    weights: Tensor  # (B, P) normalised placement weights, zero off the grid
    flat: Tensor  # (B, P) flat indices on the level's grid
    derivs: tuple[Tensor, Tensor, Tensor] | None = None  # (vx, vy, dropped moments)


class _RenderFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        engine: _Engine,
        centers: Tensor,
        cov: Tensor,
        flux: Tensor,
    ) -> Tensor:
        ctx.engine = engine
        ctx.save_for_backward(centers, cov, flux)
        return engine._render(centers, cov, flux)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        centers, cov, flux = ctx.saved_tensors
        engine: _Engine = ctx.engine
        need_c, need_cov, need_flux = ctx.needs_input_grad[1:4]
        g_c = g_cov = g_flux = None
        if need_c or need_cov:
            g_flux, g_c, g_cov = engine._adjoint_with_coords(centers, cov, flux, grad)
        elif need_flux:
            g_flux = engine._adjoint(centers, cov, grad)
        return (
            None,
            g_c if need_c else None,
            g_cov if need_cov else None,
            g_flux if need_flux else None,
        )


class _Engine:
    """Shared validation and the public entry points of both renderers."""

    shape: tuple[int, int]
    n_modes: int
    device: torch.device
    dtype: torch.dtype

    def _render(self, centers: Tensor, cov: Tensor, flux: Tensor) -> Tensor:
        raise NotImplementedError

    def _adjoint(self, centers: Tensor, cov: Tensor, image: Tensor) -> Tensor:
        raise NotImplementedError

    def _adjoint_with_coords(
        self, centers: Tensor, cov: Tensor, flux: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        raise NotImplementedError

    def _kernel_gradient(
        self, centers: Tensor, cov: Tensor, flux: Tensor, image: Tensor
    ) -> Tensor:
        raise NotImplementedError

    def _items(self, centers: Tensor, cov: Tensor) -> tuple[Tensor, Tensor]:
        centers = _to(centers, self.device, self.dtype)
        cov = _to(cov, self.device, self.dtype)
        if centers.ndim != 2 or centers.shape[1] != 2:
            raise ValueError("centers_pix must have shape (N, 2)")
        n = centers.shape[0]
        if cov.shape != (n, 2, 2):
            raise ValueError(f"shape_pix must have shape ({n}, 2, 2)")
        if not (
            bool(torch.isfinite(centers).all()) and bool(torch.isfinite(cov).all())
        ):
            raise ValueError("centers_pix and shape_pix must be finite")
        scale = cov.detach().abs().amax(dim=(1, 2)).clamp(min=1.0)
        if bool(((cov[:, 0, 1] - cov[:, 1, 0]).detach().abs() > 1e-12 * scale).any()):
            raise ValueError("shape_pix must be symmetric")
        c00, c11 = cov[:, 0, 0].detach(), cov[:, 1, 1].detach()
        c01 = cov[:, 0, 1].detach()
        tol = 1e-12 * scale * scale
        if bool(
            (c00 < 0).any() | (c11 < 0).any() | (c00 * c11 - c01 * c01 < -tol).any()
        ):
            raise ValueError("shape_pix must be positive semidefinite")
        return centers, cov

    def _flux(self, flux: Tensor, n: int) -> Tensor:
        flux = _to(flux, self.device, self.dtype)
        if flux.shape != (n, self.n_modes):
            raise ValueError(f"flux must have shape ({n}, {self.n_modes})")
        if not bool(torch.isfinite(flux).all()):
            raise ValueError("flux must be finite")
        return flux

    def _image(self, image: Tensor) -> Tensor:
        image = _to(image, self.device, self.dtype)
        if tuple(image.shape) != self.shape:
            raise ValueError(f"image must have shape {self.shape}")
        if not bool(torch.isfinite(image).all()):
            raise ValueError("image must be finite")
        return image

    def forward(self, centers_pix: Tensor, shape_pix: Tensor, flux: Tensor) -> Tensor:
        """Render items onto the ``(H, W)`` image.

        Args:
            centers_pix: ``(N, 2)`` item centres ``(x, y)`` [native pixels].
            shape_pix: ``(N, 2, 2)`` symmetric positive semidefinite covariances
                [pixels^2]; zero for a point.
            flux: ``(N, Q)`` amplitudes on the ``Q`` PSF modes; column 0 is the flux.

        Differentiable with respect to all three: the backward pass is the explicit
        transpose with closed-form centre and covariance gradients.
        """
        centers, cov = self._items(centers_pix, shape_pix)
        flux = self._flux(flux, centers.shape[0])
        return _RenderFunction.apply(self, centers, cov, flux)

    __call__ = forward

    def adjoint(self, centers_pix: Tensor, shape_pix: Tensor, image: Tensor) -> Tensor:
        """The transpose of :meth:`forward` in ``flux``: ``(N, Q)`` from an ``(H, W)`` image.

        ``<forward(c, C, a), y> == <a, adjoint(c, C, y)>`` to rounding.
        """
        centers, cov = self._items(centers_pix, shape_pix)
        with torch.no_grad():
            return self._adjoint(centers.detach(), cov.detach(), self._image(image))

    def support_radius(self, shape_pix: Tensor) -> Tensor:
        """``(N,)`` distance in native pixels from each item's centre beyond which it leaves
        no light (to the rounding of the FFTs): its placement stencil on its own pyramid
        level, the compact kernel and one pixel. Two items whose supports do not meet have exactly zero overlap, which is what
        a sparse Fisher matrix of the item amplitudes is built on."""
        engine: Renderer = getattr(self, "_template", self)  # type: ignore[assignment]
        cov = _to(shape_pix.detach(), engine.device, engine.dtype).reshape(-1, 2, 2)
        if cov.shape[0] == 0:
            return torch.zeros(0, device=engine.device, dtype=engine.dtype)
        levels = engine._levels(cov)
        o = float(engine.oversample)
        # an item near the grid's edge stays on the finest grid, so take both its level's
        # stencil and the finest one
        reach = (engine._radii(cov, 1) + 1).to(engine.dtype) / o
        for idx, stride in enumerate(engine._strides):
            sel = levels == idx
            if idx == 0 or not bool(sel.any()):
                continue
            span = ((engine._radii(cov[sel], stride) + 1) * stride).to(engine.dtype) / o
            reach[sel] = torch.maximum(reach[sel], span)
        return reach + float(engine._half) + 1.0

    def kernel_gradient(
        self, centers_pix: Tensor, shape_pix: Tensor, flux: Tensor, image: Tensor
    ) -> Tensor:
        """Gradient of ``<forward(c, C, a), image>`` with respect to :attr:`kernel`.

        Returns ``(Q, K, K)``, the shape of :attr:`kernel`: the direction in which to move
        the compact kernels (then :meth:`set_kernel`) to learn the PSF from the data.
        """
        centers, cov = self._items(centers_pix, shape_pix)
        flux = self._flux(flux, centers.shape[0])
        with torch.no_grad():
            return self._kernel_gradient(
                centers.detach(), cov.detach(), flux.detach(), self._image(image)
            )


class Renderer(_Engine):
    """Render items through a tabulated PSF onto one ``(H, W)`` detector image.

    Args:
        psf: the tabulated PSF and its shape modes.
        shape: ``(H, W)`` of the image.
        oversample: grid cells per native pixel for the placement (3 or 4 is typical).
        placement_sigma: width of the placement Gaussian in grid cells; the kernels are
            deconvolved by it. Below about 0.75 the placement aliases, above about 1.1
            the deconvolution amplifies the high frequencies.
        pad: native pixels of padding around the image. It must cover the compact
            kernel's half-width; the default adds 8 pixels to the PSF's reach.
        levels: pyramid levels (strides ``1, 2, 4, ...``) for wide items; ``1`` places
            every item on the finest grid.
        stencil_radius: smallest placement stencil half-width in grid cells; by default
            ``5.2 placement_sigma`` (at least 4).
        device, dtype: where and in which precision the renderer works. Inputs are moved
            to them.
    """

    def __init__(
        self,
        psf: PSFModes,
        shape: tuple[int, int],
        *,
        oversample: int = 3,
        placement_sigma: float = 0.95,
        pad: int | None = None,
        levels: int = 4,
        stencil_radius: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float64,
        _sums: Tensor | None = None,
    ) -> None:
        height, width = (int(v) for v in shape)
        if height < 1 or width < 1:
            raise ValueError("shape must be positive")
        if (
            isinstance(oversample, bool)
            or int(oversample) != oversample
            or oversample < 1
        ):
            raise ValueError("oversample must be a positive integer")
        if not (math.isfinite(placement_sigma) and placement_sigma > 0.0):
            raise ValueError("placement_sigma must be positive and finite")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be float32 or float64")
        self.psf = psf
        self.shape = (height, width)
        self.n_modes = psf.n_modes
        self.oversample = int(oversample)
        self.placement_sigma = float(placement_sigma)
        self.device = torch.device(device) if device is not None else psf.modes.device
        self.dtype = dtype
        self._cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        self._sigma_p = self.placement_sigma / self.oversample
        self._base_radius = (
            int(stencil_radius)
            if stencil_radius is not None
            else max(4, math.ceil(_STENCIL_SIGMAS * self.placement_sigma))
        )
        self.pad = int(pad) if pad is not None else max(psf.reach + 8, 24)

        n_levels = max(1, int(levels))
        multiple = 1 << (n_levels - 1)
        self._h_nat = _smooth_multiple(height + 2 * self.pad, multiple)
        self._w_nat = _smooth_multiple(width + 2 * self.pad, multiple)
        self._h_f = self.oversample * self._h_nat
        self._w_f = self.oversample * self._w_nat
        self._strides = [1]
        for level in range(1, n_levels):
            s = 1 << level
            if (
                self._h_f % s == 0
                and self._w_f % s == 0
                and min(self._h_f, self._w_f) // s >= _MIN_LEVEL_CELLS
            ):
                self._strides.append(s)

        self._half = min(
            min(self._h_nat, self._w_nat) // 2 - 2,
            math.ceil((psf.modes.shape[1] - 1) / (2.0 * psf.oversample)) + 5,
        )
        if self._half > self.pad:
            # off-grid stencil points are dropped as unable to reach the image: a point off the
            # grid reaches at most `_half` native pixels in, and the image starts `pad` pixels in
            raise ValueError(
                f"pad {self.pad} is below the compact kernel's half-width {self._half}"
            )
        self._m_k = 2 * self._half * self.oversample + 1
        self._c_k = self._m_k // 2
        sums = _sums if _sums is not None else _unit_sums(self.n_modes)
        self._sums = _to(sums.detach(), "cpu", torch.float64)
        kernels = _deconvolved_kernels(
            psf, self.oversample, self.placement_sigma, self._half, self._sums
        )
        self._set_kernels(kernels)

    # ---------------------------------------------------------------- kernels
    @property
    def kernel(self) -> Tensor:
        """``(Q, K, K)`` compact kernels on the oversampled grid, centred at ``K // 2``."""
        return self._kernels

    def _set_kernels(self, kernels: Tensor) -> None:
        self._kernels = _to(kernels, self.device, self.dtype).contiguous()
        full = torch.zeros(
            (self.n_modes, self._h_f, self._w_f), device=self.device, dtype=self.dtype
        )
        full[:, : self._m_k, : self._m_k] = self._kernels
        full = torch.roll(full, shifts=(-self._c_k, -self._c_k), dims=(1, 2))
        self._transfer = torch.fft.rfft2(full)

    def set_kernel(self, kernel: Tensor, *, project: bool = True) -> None:
        """Replace the compact kernels (``(Q, K, K)``, as :attr:`kernel`).

        With ``project=True`` each mode is first brought back to the gauge the renderer
        relies on: a smooth envelope keeps its edge at zero, each sub-pixel phase sums to
        the mode's flux (one for mode 0, zero otherwise), and its first moment is zero
        (a centroid offset belongs to the item positions, not to the PSF).
        """
        kernel = _to(kernel.detach(), self.device, self.dtype)
        if tuple(kernel.shape) != tuple(self._kernels.shape):
            raise ValueError(f"kernel must have shape {tuple(self._kernels.shape)}")
        if not bool(torch.isfinite(kernel).all()):
            raise ValueError("kernel must be finite")
        if project:
            kernel = torch.stack(
                [
                    self._project(kernel[q], float(self._sums[q]))
                    for q in range(self.n_modes)
                ]
            )
        self._set_kernels(kernel)

    def _project(self, h: Tensor, target: float) -> Tensor:
        o = self.oversample
        axis = (
            torch.arange(self._m_k, device=self.device, dtype=self.dtype) - self._c_k
        ) / o
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        r_max = max(self._c_k / o, 1.0)
        env = torch.clamp(1.0 - (torch.hypot(xx, yy) / r_max) ** 6, min=0.0)
        h = h * env
        vx = torch.zeros_like(h)
        vy = torch.zeros_like(h)
        for py in range(o):
            for px in range(o):
                sl = (slice(py, None, o), slice(px, None, o))
                w_sub = env[sl]
                w_tot = w_sub.sum().clamp(min=1e-12)
                h[sl] = h[sl] + ((target - h[sl].sum()) / w_tot) * w_sub
                vx[sl] = (xx[sl] - (w_sub * xx[sl]).sum() / w_tot) * w_sub
                vy[sl] = (yy[sl] - (w_sub * yy[sl]).sum() / w_tot) * w_sub
        # Within each phase vx and vy sum to zero, so removing them keeps every phase sum.
        gram = torch.stack(
            [
                torch.stack([(xx * vx).sum(), (xx * vy).sum()]),
                torch.stack([(yy * vx).sum(), (yy * vy).sum()]),
            ]
        )
        moment = torch.stack([(h * xx).sum(), (h * yy).sum()])
        if abs(float(torch.linalg.det(gram))) > 1e-12:
            alpha = torch.linalg.solve(gram, moment)
            h = h - alpha[0] * vx - alpha[1] * vy
        return h

    # -------------------------------------------------------------- placement
    def _variances(self, cov: Tensor, scale: float) -> tuple[Tensor, Tensor, Tensor]:
        s2 = scale * scale
        sp2 = self._sigma_p * self._sigma_p
        c00 = (cov[:, 0, 0] + sp2) * s2
        c11 = (cov[:, 1, 1] + sp2) * s2
        c01 = 0.5 * (cov[:, 0, 1] + cov[:, 1, 0]) * s2
        return c00, c11, c01

    @staticmethod
    def _eigen(c00: Tensor, c11: Tensor, c01: Tensor) -> tuple[Tensor, Tensor]:
        tr = c00 + c11
        root = torch.sqrt(((c00 - c11) ** 2 + 4.0 * c01 * c01).clamp(min=0.0))
        return 0.5 * (tr - root), 0.5 * (tr + root)

    def _levels(self, cov: Tensor, centers: Tensor | None = None) -> Tensor:
        """Pyramid level of each item: the coarsest stride ``s`` whose cells its smallest
        placement width covers ``1.15`` times. With ``centers``, an item whose stencil
        crosses the edge of the padded grid stays on the finest grid, the only one on which
        dropping its off-grid points is exact (a coarse grid's spectrum would ring)."""
        c00, c11, c01 = self._variances(cov, 1.0)
        lmin, lmax = self._eigen(c00, c11, c01)
        levels = torch.zeros(cov.shape[0], device=self.device, dtype=torch.long)
        for idx, s in enumerate(self._strides[1:], start=1):
            threshold = (_LEVEL_MARGIN * s * self._sigma_p) ** 2
            levels = torch.where(
                lmin >= threshold, torch.full_like(levels, idx), levels
            )
        if centers is not None and levels.numel() > 0:
            # stencil half-extent in native pixels plus the rounding of radius and centre on
            # the coarsest grid
            ext = (
                _STENCIL_SIGMAS * torch.sqrt(lmax)
                + 2.0 * float(self._strides[-1]) / self.oversample
                + 1.0
            )
            cx = centers[:, 0] + float(self.pad)
            cy = centers[:, 1] + float(self.pad)
            off = (
                (cx + ext < 0)
                | (cx - ext >= self._w_nat)
                | (cy + ext < 0)
                | (cy - ext >= self._h_nat)
            )
            cross = (
                (cx - ext < 0)
                | (cx + ext >= self._w_nat)
                | (cy - ext < 0)
                | (cy + ext >= self._h_nat)
            )
            levels = torch.where(cross & ~off, torch.zeros_like(levels), levels)
        return levels

    def _radii(self, cov: Tensor, stride: int) -> Tensor:
        """Each item's own stencil half-width in cells of the stride-``s`` grid."""
        c00, c11, c01 = self._variances(cov, self.oversample / stride)
        _, lmax = self._eigen(c00, c11, c01)
        return (
            torch.ceil(_STENCIL_SIGMAS * torch.sqrt(lmax.clamp(min=0.0)))
            .long()
            .clamp_min(self._base_radius)
        )

    def _buckets(self, cov: Tensor, stride: int) -> list[tuple[Tensor, int]]:
        """Items of one level grouped by stencil radius (dyadic buckets), so one elongated item
        does not force every point on its level onto a huge stencil. Each item still uses its
        own square, so the grouping changes the cost only."""
        n = cov.shape[0]
        if n == 0:
            return []
        full = max(self._h_f // stride, self._w_f // stride) // 2 + 1
        radii = self._radii(cov, stride).clamp(max=full)
        r_max = int(radii.max())
        if r_max <= self._base_radius:
            return [(torch.arange(n, device=self.device), self._base_radius)]
        edges = [self._base_radius]
        current = self._base_radius
        while current < r_max:
            current = min(r_max, max(current + 4, current * 2))
            edges.append(current)
        buckets = []
        lo = -1
        for hi in edges:
            sub = torch.nonzero((radii > lo) & (radii <= hi)).squeeze(-1)
            if sub.numel() > 0:
                buckets.append((sub, int(radii[sub].max())))
            lo = hi
        return buckets

    def _points(self, radius: int, stride: int) -> int:
        d = 2 * radius + 1
        return min(d, self._w_f // stride) * min(d, self._h_f // stride)

    def _chunks(self, n: int, radius: int, stride: int, budget: int) -> Iterator[slice]:
        step = max(1, min(_CHUNK_ITEMS, budget // max(self._points(radius, stride), 1)))
        for i0 in range(0, n, step):
            yield slice(i0, min(n, i0 + step))

    def _placement(
        self, centers: Tensor, cov: Tensor, stride: int, radius: int, derivs: bool
    ) -> _Placement:
        """Placement weights and flat indices of a batch on the stride-``s`` grid.

        The stencil is the item's own ``(2 r_n + 1)^2`` square of cells around its rounded
        centre, normalised by its sum, less the points off the padded grid (dropped). A
        square wider than the grid on an axis is evaluated on that axis's cells only, so its
        cost is bounded by the grid; it is then normalised over the infinite lattice in
        closed form (:meth:`_lattice_norm`). With ``derivs`` the result also carries
        ``v = Sigma^-1 (x - c)`` and the moments of the dropped part, which the exact
        coordinate gradients need."""
        hc, wc = self._h_f // stride, self._w_f // stride
        scale = self.oversample / stride
        cx = (centers[:, 0] + float(self.pad)) * scale
        cy = (centers[:, 1] + float(self.pad)) * scale
        c00, c11, c01 = self._variances(cov, scale)
        det = (c00 * c11 - c01 * c01).clamp(min=1e-30)
        inv00 = (c11 / det)[:, None, None]
        inv11 = (c00 / det)[:, None, None]
        inv01 = (-c01 / det)[:, None, None]

        b = centers.shape[0]
        d = 2 * radius + 1
        clip_x, clip_y = d > wc, d > hc
        ix0 = torch.round(cx).long()
        iy0 = torch.round(cy).long()
        offs = torch.arange(-radius, radius + 1, device=self.device)
        xs = (
            torch.arange(wc, device=self.device)[None, :].expand(b, wc)
            if clip_x
            else ix0[:, None] + offs[None, :]
        )
        ys = (
            torch.arange(hc, device=self.device)[None, :].expand(b, hc)
            if clip_y
            else iy0[:, None] + offs[None, :]
        )
        dx = (xs.to(self.dtype) - cx[:, None])[:, None, :]
        dy = (ys.to(self.dtype) - cy[:, None])[:, :, None]
        quad = inv00 * dx * dx + 2.0 * inv01 * dx * dy + inv11 * dy * dy
        r_n = self._radii(cov, stride)[:, None]
        in_x = (xs - ix0[:, None]).abs() <= r_n
        in_y = (ys - iy0[:, None]).abs() <= r_n
        own = (in_y[:, :, None] & in_x[:, None, :]).reshape(b, -1).to(self.dtype)
        e = torch.exp(-0.5 * quad).reshape(b, -1) * own
        on_x = (xs >= 0) & (xs < wc)
        on_y = (ys >= 0) & (ys < hc)
        keep = (on_y[:, :, None] & on_x[:, None, :]).reshape(b, -1).to(self.dtype)
        moments = None
        if clip_x or clip_y:
            keep = keep * own
            z, moments = self._lattice_norm(cx, cy, c00, c11, c01, det)
            w_full = e / z[:, None]
        else:
            w_full = e / e.sum(dim=1, keepdim=True).clamp(min=1e-30)
        w = w_full * keep
        flat = (
            torch.remainder(ys, hc)[:, :, None] * wc
            + torch.remainder(xs, wc)[:, None, :]
        )
        flat = flat.reshape(b, -1)
        if not derivs:
            return _Placement(w, flat)

        vx = (inv00 * dx + inv01 * dy).reshape(b, -1)
        vy = (inv01 * dx + inv11 * dy).reshape(b, -1)

        def _moments(weights: Tensor) -> Tensor:
            return torch.stack(
                [
                    (weights * vx).sum(1),
                    (weights * vy).sum(1),
                    (weights * vx * vx).sum(1),
                    (weights * vy * vy).sum(1),
                    (weights * vx * vy).sum(1),
                ],
                dim=1,
            )

        if moments is not None:
            dropped = moments - _moments(w)
        elif bool((keep < 1.0).any()):
            dropped = _moments(w_full - w)
        else:
            dropped = torch.zeros((b, 5), device=self.device, dtype=self.dtype)
        return _Placement(w, flat, (vx, vy, dropped))

    def _lattice_norm(
        self, cx: Tensor, cy: Tensor, c00: Tensor, c11: Tensor, c01: Tensor, det: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Sum ``Z`` over the integer lattice of ``exp(-(x - c)^T C^-1 (x - c) / 2)``, and the
        moments ``(vx, vy, vx^2, vy^2, vx vy)`` of ``v = C^-1 (x - c)`` under it, by Poisson
        summation: ``Z = 2 pi sqrt(det C) sum_k exp(-2 pi^2 k^T C k) cos(2 pi k.c)``."""
        r = torch.arange(-_ALIAS_K, _ALIAS_K + 1, device=self.device, dtype=self.dtype)
        kx = r[None, :].expand(r.numel(), -1).reshape(1, -1)
        ky = r[:, None].expand(-1, r.numel()).reshape(1, -1)
        kck = (
            c00[:, None] * kx * kx
            + 2.0 * c01[:, None] * kx * ky
            + c11[:, None] * ky * ky
        )
        g = torch.exp(-2.0 * math.pi**2 * kck)
        phase = 2.0 * math.pi * (kx * cx[:, None] + ky * cy[:, None])
        a = g * torch.cos(phase)
        bsin = g * torch.sin(phase)
        total = a.sum(dim=1)
        z = 2.0 * math.pi * torch.sqrt(det) * total
        two_pi, four_pi2 = 2.0 * math.pi, 4.0 * math.pi**2
        mx = -two_pi * (bsin * kx).sum(1) / total
        my = -two_pi * (bsin * ky).sum(1) / total
        mxx = c11 / det - four_pi2 * (a * kx * kx).sum(1) / total
        myy = c00 / det - four_pi2 * (a * ky * ky).sum(1) / total
        mxy = -c01 / det - four_pi2 * (a * kx * ky).sum(1) / total
        return z, torch.stack([mx, my, mxx, myy, mxy], dim=1)

    # ------------------------------------------------------------ fourier glue
    def _low(self, stride: int) -> tuple[int, int, int]:
        hc, wc = self._h_f // stride, self._w_f // stride
        return (hc - 1) // 2 + 1, (hc - 1) // 2, (wc - 1) // 2 + 1

    def _embed(
        self, fine: Tensor, coarse: Tensor, stride: int, transfer: Tensor | None
    ) -> None:
        """Add ``coarse * transfer`` into the low frequencies of ``fine`` (stride 1: all)."""
        if stride == 1:
            fine.add_(coarse * transfer if transfer is not None else coarse)
            return
        ky_pos, ky_neg, kx_end = self._low(stride)
        rows = [(slice(0, ky_pos), slice(0, ky_pos))]
        if ky_neg > 0:
            rows.append((slice(-ky_neg, None), slice(-ky_neg, None)))
        for fine_rows, coarse_rows in rows:
            block = coarse[coarse_rows, :kx_end]
            if transfer is not None:
                block = block * transfer[fine_rows, :kx_end]
            fine[fine_rows, :kx_end].add_(block)

    def _slice(self, fine: Tensor, stride: int) -> Tensor:
        """Exact Parseval adjoint of :meth:`_embed` (scaled by ``1 / s^2``)."""
        if stride == 1:
            return fine
        hc, wc = self._h_f // stride, self._w_f // stride
        ky_pos, ky_neg, kx_end = self._low(stride)
        out = torch.zeros((hc, wc // 2 + 1), device=self.device, dtype=self._cdtype)
        inv = 1.0 / float(stride * stride)
        out[:ky_pos, :kx_end] = fine[:ky_pos, :kx_end] * inv
        if ky_neg > 0:
            out[-ky_neg:, :kx_end] = fine[-ky_neg:, :kx_end] * inv
        return out

    def _sample(self, fine: Tensor) -> Tensor:
        y0 = x0 = self.pad * self.oversample
        h, w = self.shape
        o = self.oversample
        return fine[y0 : y0 + h * o : o, x0 : x0 + w * o : o].contiguous()

    def _spread(self, image: Tensor) -> Tensor:
        fine = torch.zeros((self._h_f, self._w_f), device=self.device, dtype=self.dtype)
        y0 = x0 = self.pad * self.oversample
        h, w = self.shape
        o = self.oversample
        fine[y0 : y0 + h * o : o, x0 : x0 + w * o : o] = image
        return torch.fft.rfft2(fine)

    def _placed_spectra(
        self, centers: Tensor, cov: Tensor, flux: Tensor
    ) -> list[tuple[int, Tensor]]:
        """``(stride, (Q, Hc, Wc//2+1))`` spectra of the placed items on every used level."""
        out = []
        levels = self._levels(cov, centers)
        for level, stride in enumerate(self._strides):
            idx = torch.nonzero(levels == level).squeeze(-1)
            if idx.numel() == 0:
                continue
            hc, wc = self._h_f // stride, self._w_f // stride
            grid = torch.zeros(
                (self.n_modes, hc * wc), device=self.device, dtype=self.dtype
            )
            c_l, cov_l, a_l = centers[idx], cov[idx], flux[idx]
            for sub, radius in self._buckets(cov_l, stride):
                c_b, cov_b, a_b = c_l[sub], cov_l[sub], a_l[sub]
                for sl in self._chunks(sub.numel(), radius, stride, _CHUNK_ELEMENTS):
                    p = self._placement(
                        c_b[sl], cov_b[sl], stride, radius, derivs=False
                    )
                    flat = p.flat.reshape(-1)
                    for q in range(self.n_modes):
                        grid[q].scatter_add_(
                            0, flat, (p.weights * a_b[sl, q : q + 1]).reshape(-1)
                        )
            out.append((stride, torch.fft.rfft2(grid.view(self.n_modes, hc, wc))))
        return out

    def _adjoint_grids(self, stride: int, spectrum: Tensor) -> Tensor:
        hc, wc = self._h_f // stride, self._w_f // stride
        grids = torch.empty(
            (self.n_modes, hc * wc), device=self.device, dtype=self.dtype
        )
        for q in range(self.n_modes):
            coarse = self._slice(spectrum * self._transfer[q].conj(), stride)
            grids[q] = torch.fft.irfft2(coarse, s=(hc, wc)).reshape(-1)
        return grids

    # ---------------------------------------------------------------- engines
    def _render(self, centers: Tensor, cov: Tensor, flux: Tensor) -> Tensor:
        total = torch.zeros(
            (self._h_f, self._w_f // 2 + 1), device=self.device, dtype=self._cdtype
        )
        for stride, spectra in self._placed_spectra(centers, cov, flux):
            for q in range(self.n_modes):
                self._embed(total, spectra[q], stride, self._transfer[q])
        return self._sample(torch.fft.irfft2(total, s=(self._h_f, self._w_f)))

    def _adjoint(self, centers: Tensor, cov: Tensor, image: Tensor) -> Tensor:
        spectrum = self._spread(image)
        levels = self._levels(cov, centers)
        out = torch.zeros(
            (centers.shape[0], self.n_modes), device=self.device, dtype=self.dtype
        )
        for level, stride in enumerate(self._strides):
            idx = torch.nonzero(levels == level).squeeze(-1)
            if idx.numel() == 0:
                continue
            grids = self._adjoint_grids(stride, spectrum)
            c_l, cov_l = centers[idx], cov[idx]
            g_l = torch.empty(
                (idx.numel(), self.n_modes), device=self.device, dtype=self.dtype
            )
            for sub, radius in self._buckets(cov_l, stride):
                c_b, cov_b = c_l[sub], cov_l[sub]
                g_b = torch.empty(
                    (sub.numel(), self.n_modes), device=self.device, dtype=self.dtype
                )
                for sl in self._chunks(sub.numel(), radius, stride, _CHUNK_ELEMENTS):
                    p = self._placement(
                        c_b[sl], cov_b[sl], stride, radius, derivs=False
                    )
                    for q in range(self.n_modes):
                        g_b[sl, q] = (grids[q][p.flat] * p.weights).sum(dim=1)
                g_l[sub] = g_b
            out[idx] = g_l
        return out

    def _adjoint_with_coords(
        self, centers: Tensor, cov: Tensor, flux: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        spectrum = self._spread(image)
        n = centers.shape[0]
        levels = self._levels(cov, centers)
        g_flux = torch.zeros((n, self.n_modes), device=self.device, dtype=self.dtype)
        g_c = torch.zeros((n, 2), device=self.device, dtype=self.dtype)
        g_cov = torch.zeros((n, 2, 2), device=self.device, dtype=self.dtype)
        for level, stride in enumerate(self._strides):
            idx = torch.nonzero(levels == level).squeeze(-1)
            if idx.numel() == 0:
                continue
            scale = self.oversample / stride
            s2 = scale * scale
            grids = self._adjoint_grids(stride, spectrum)
            c_l, cov_l, a_l = centers[idx], cov[idx], flux[idx]
            gf_l = torch.empty(
                (idx.numel(), self.n_modes), device=self.device, dtype=self.dtype
            )
            gc_l = torch.empty((idx.numel(), 2), device=self.device, dtype=self.dtype)
            gv_l = torch.empty(
                (idx.numel(), 2, 2), device=self.device, dtype=self.dtype
            )
            for sub, radius in self._buckets(cov_l, stride):
                c_b, cov_b, a_b = c_l[sub], cov_l[sub], a_l[sub]
                m = sub.numel()
                gf_b = torch.empty(
                    (m, self.n_modes), device=self.device, dtype=self.dtype
                )
                gc_b = torch.empty((m, 2), device=self.device, dtype=self.dtype)
                gv_b = torch.empty((m, 2, 2), device=self.device, dtype=self.dtype)
                for sl in self._chunks(m, radius, stride, _CHUNK_ELEMENTS // 2):
                    p = self._placement(c_b[sl], cov_b[sl], stride, radius, derivs=True)
                    assert p.derivs is not None
                    vx, vy, dropped = p.derivs
                    w = p.weights
                    acc = torch.zeros_like(w)
                    for q in range(self.n_modes):
                        vals = grids[q][p.flat]
                        gf_b[sl, q] = (vals * w).sum(dim=1)
                        acc.add_(vals * a_b[sl, q : q + 1])
                    phi = (acc * w).sum(dim=1, keepdim=True)
                    # the normalisation term sums the whole stencil, including its dropped part
                    wd = w * (acc - phi)
                    ph = phi[:, 0]
                    gc_b[sl, 0] = scale * ((wd * vx).sum(1) - ph * dropped[:, 0])
                    gc_b[sl, 1] = scale * ((wd * vy).sum(1) - ph * dropped[:, 1])
                    gv_b[sl, 0, 0] = (
                        0.5 * s2 * ((wd * vx * vx).sum(1) - ph * dropped[:, 2])
                    )
                    gv_b[sl, 1, 1] = (
                        0.5 * s2 * ((wd * vy * vy).sum(1) - ph * dropped[:, 3])
                    )
                    off = 0.5 * s2 * ((wd * vx * vy).sum(1) - ph * dropped[:, 4])
                    gv_b[sl, 0, 1] = off
                    gv_b[sl, 1, 0] = off
                gf_l[sub], gc_l[sub], gv_l[sub] = gf_b, gc_b, gv_b
            g_flux[idx], g_c[idx], g_cov[idx] = gf_l, gc_l, gv_l
        return g_flux, g_c, g_cov

    def _kernel_gradient(
        self, centers: Tensor, cov: Tensor, flux: Tensor, image: Tensor
    ) -> Tensor:
        placed = torch.zeros(
            (self.n_modes, self._h_f, self._w_f // 2 + 1),
            device=self.device,
            dtype=self._cdtype,
        )
        for stride, spectra in self._placed_spectra(centers, cov, flux):
            for q in range(self.n_modes):
                self._embed(placed[q], spectra[q], stride, None)
        spectrum = self._spread(image)
        full = torch.fft.irfft2(placed.conj() * spectrum, s=(self._h_f, self._w_f))
        full = torch.roll(full, shifts=(self._c_k, self._c_k), dims=(1, 2))
        return full[:, : self._m_k, : self._m_k].contiguous()


def _unit_sums(n_modes: int) -> Tensor:
    sums = torch.zeros(n_modes, dtype=torch.float64)
    sums[0] = 1.0
    return sums


@dataclass
class _Tile:
    owned: tuple[slice, slice]
    crop: tuple[slice, slice]
    padding: tuple[int, int, int, int]
    renderer: Renderer
    index: Tensor
    centers: Tensor


class TiledRenderer(_Engine):
    """Render a large image as disjoint tiles, each with only the items that reach it.

    Memory grows with the tile size and the widest item reaching a tile, not with the image.
    Each output pixel is owned by exactly one tile, in the forward and in the transpose, so
    the adjoint stays exact. With ``levels=1`` the tiled render equals :class:`Renderer`'s to
    rounding; with the pyramid, a tile may place an item crossing its grid edge on a finer
    level than the full frame does, and both then match the one-level render to the coarse
    levels' accuracy.

    Args:
        psf, shape, oversample, placement_sigma, levels, device, dtype: as :class:`Renderer`.
        tile: tile side in native pixels.
        halo: smallest margin, in native pixels, within which an item is given to a tile;
            by default the PSF's reach plus 16. Each item's own reach (its stencil plus the
            kernel) is used when larger.
    """

    def __init__(
        self,
        psf: PSFModes,
        shape: tuple[int, int],
        *,
        tile: int = 512,
        halo: int | None = None,
        oversample: int = 3,
        placement_sigma: float = 0.95,
        levels: int = 3,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        height, width = (int(v) for v in shape)
        self.shape = (height, width)
        self.tile = int(tile)
        self.halo = int(halo) if halo is not None else psf.reach + 16
        if min(height, width, self.tile) <= 0 or self.halo < 0:
            raise ValueError("shape and tile must be positive and halo nonnegative")
        self.psf = psf
        self.n_modes = psf.n_modes
        self.device = torch.device(device) if device is not None else psf.modes.device
        self.dtype = dtype
        self._oversample = int(oversample)
        self._placement_sigma = float(placement_sigma)
        self._n_levels = max(1, int(levels))
        max_stride = 1 << (self._n_levels - 1)
        # an even translation on every grid also keeps rounding at half-cell ties
        self._period = 2 * max_stride
        prefix = self._period - math.gcd(self.tile, self._period)
        self._y_prefix = prefix if height > self.tile else 0
        self._x_prefix = prefix if width > self.tile else 0
        self._phase_pad = max(psf.reach + 8, 24)
        self._base_pad = self._align(
            max(self.halo + psf.reach + 8, math.ceil(8 * max_stride / self._oversample))
        )
        self._kernel: Tensor | None = None
        first = (
            min(height, self.tile) + self._y_prefix,
            min(width, self.tile) + self._x_prefix,
        )
        self._template = self._make(*first, self._base_pad)
        self._base: dict[tuple[int, int], Renderer] = {first: self._template}

    @property
    def kernel(self) -> Tensor:
        """``(Q, K, K)`` compact kernels shared by every tile (as :attr:`Renderer.kernel`)."""
        return self._template.kernel

    def set_kernel(self, kernel: Tensor, *, project: bool = True) -> None:
        """Replace the kernels of every tile (as :meth:`Renderer.set_kernel`)."""
        self._template.set_kernel(kernel, project=project)
        self._kernel = self._template.kernel
        for renderer in self._base.values():
            if renderer is not self._template:
                renderer.set_kernel(self._kernel, project=False)

    def _align(self, pad: int) -> int:
        return pad + (self._phase_pad - pad) % self._period

    def _make(self, height: int, width: int, pad: int) -> Renderer:
        renderer = Renderer(
            self.psf,
            (height, width),
            oversample=self._oversample,
            placement_sigma=self._placement_sigma,
            pad=pad,
            levels=self._n_levels,
            device=self.device,
            dtype=self.dtype,
        )
        if self._kernel is not None:
            renderer.set_kernel(self._kernel, project=False)
        return renderer

    def _tiles(self, centers: Tensor, cov: Tensor) -> Iterator[_Tile]:
        template = self._template
        levels = template._levels(cov)
        reach = torch.full_like(centers[:, 0], float(self.halo))
        for level, stride in enumerate(template._strides):
            idx = torch.nonzero(levels == level).squeeze(-1)
            radius = template._radii(cov[idx], stride)
            # the stencil centre can round by half a cell
            cells = 2 * self._oversample
            span = ((2 * radius + 1) * stride + cells - 1) // cells
            reach[idx] = (span + template._half).clamp_min(self.halo).to(reach.dtype)

        expanded: dict[tuple[int, int, int], Renderer] = {}
        height, width = self.shape
        for y0 in range(0, height, self.tile):
            y1 = min(height, y0 + self.tile)
            for x0 in range(0, width, self.tile):
                x1 = min(width, x0 + self.tile)
                mask = (
                    (centers[:, 0] + reach >= x0)
                    & (centers[:, 0] - reach <= x1 - 1)
                    & (centers[:, 1] + reach >= y0)
                    & (centers[:, 1] - reach <= y1 - 1)
                )
                idx = torch.nonzero(mask).squeeze(-1)
                if idx.numel() == 0:
                    continue
                # an item centre is at most `reach` outside the owned pixels and its response
                # extends `reach` farther: a period >= width + 2 reach keeps periodic copies out
                pad = self._align(max(self._base_pad, int(reach[idx].max())))
                dy, dx = y0 % self._period, x0 % self._period
                shape = (y1 - y0 + self._y_prefix, x1 - x0 + self._x_prefix)
                if pad == self._base_pad:
                    renderer = self._base.get(shape)
                    if renderer is None:
                        renderer = self._base[shape] = self._make(*shape, pad)
                else:
                    key = (*shape, pad)
                    renderer = expanded.get(key)
                    if renderer is None:
                        expanded.clear()
                        renderer = expanded[key] = self._make(*shape, pad)
                origin = centers.new_tensor((x0 - dx, y0 - dy))
                yield _Tile(
                    owned=(slice(y0, y1), slice(x0, x1)),
                    crop=(slice(dy, dy + y1 - y0), slice(dx, dx + x1 - x0)),
                    padding=(dx, self._x_prefix - dx, dy, self._y_prefix - dy),
                    renderer=renderer,
                    index=idx,
                    centers=centers[idx] - origin,
                )

    def _render(self, centers: Tensor, cov: Tensor, flux: Tensor) -> Tensor:
        out = torch.zeros(self.shape, device=self.device, dtype=self.dtype)
        for t in self._tiles(centers, cov):
            out[t.owned] = t.renderer._render(t.centers, cov[t.index], flux[t.index])[
                t.crop
            ]
        return out

    def _tile_image(self, image: Tensor, t: _Tile) -> Tensor:
        return torch.nn.functional.pad(image[t.owned], t.padding)

    def _adjoint(self, centers: Tensor, cov: Tensor, image: Tensor) -> Tensor:
        out = torch.zeros(
            (centers.shape[0], self.n_modes), device=self.device, dtype=self.dtype
        )
        for t in self._tiles(centers, cov):
            out[t.index] += t.renderer._adjoint(
                t.centers, cov[t.index], self._tile_image(image, t)
            )
        return out

    def _adjoint_with_coords(
        self, centers: Tensor, cov: Tensor, flux: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        n = centers.shape[0]
        g_flux = torch.zeros((n, self.n_modes), device=self.device, dtype=self.dtype)
        g_c = torch.zeros((n, 2), device=self.device, dtype=self.dtype)
        g_cov = torch.zeros((n, 2, 2), device=self.device, dtype=self.dtype)
        for t in self._tiles(centers, cov):
            gf, gc, gv = t.renderer._adjoint_with_coords(
                t.centers, cov[t.index], flux[t.index], self._tile_image(image, t)
            )
            g_flux[t.index] += gf
            g_c[t.index] += gc
            g_cov[t.index] += gv
        return g_flux, g_c, g_cov

    def _kernel_gradient(
        self, centers: Tensor, cov: Tensor, flux: Tensor, image: Tensor
    ) -> Tensor:
        out = torch.zeros_like(self.kernel)
        for t in self._tiles(centers, cov):
            out.add_(
                t.renderer._kernel_gradient(
                    t.centers, cov[t.index], flux[t.index], self._tile_image(image, t)
                )
            )
        return out
