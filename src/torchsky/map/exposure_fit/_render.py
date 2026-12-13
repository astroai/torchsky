"""Rendering of  c_q(xi) = int d^2u k(u; xi, lambda_q) s(Omega_q(xi) + u, lambda_q)  (F9-F14).

OVERLAP-ADD FFT (Nagy & O'Leary 1998), `render_fft_batch` (the sky is the tent interpolant of its grid, sky.py).
  * Kernel quadrature = nested square LEVELS: level l has pitch p_l = p_r f^l and (2 n_h + 1)^2 nodes, radius R_l = n_h p_l; a smooth
    partition of unity in r splits the kernel between levels (window w_l = c_l - c_(l-1), c_l = 1 for r <= a R_l falling to 0 at R_l,
    times the extent taper that ends at --kernel-extent).  The finest pitch p_r (--render-pitch) is finer than the finest detector pixel.
  * Normalisation: Z = sum_l sum_nodes exp(l) w_l p_l^2, so the kernel has unit integral ON THIS QUADRATURE (F7).
  * Levels with pitch below 2 sky pixels read the sky by tent interpolation of the coefficient grid on their nodes (exact); coarser levels
    read the coefficient grid box-averaged over p_l / p_sky cells (F12: box average of the coefficients, not of the tent function).
  * Each exposure is cut into REGIONS of --region-px detector pixels; K is evaluated at the region nodes (corners), the sky is correlated
    with each node kernel by FFT and the results are blended with the bilinear (piecewise-linear) weights of the nodes at each pixel.
    In the spatial PSF mode, instead split the sky radiance among the four corner kernels before correlation, using source-position weights.
  * The correlated level images are read at the pixel positions Omega_q(xi) by prefiltered cubic B-spline interpolation (F13).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torch.utils.checkpoint


def smooth_down(r, a, b):
    """1 for r <= a, 0 for r >= b, C1 cubic in between."""
    if b <= a:
        return (r <= a).to(r.dtype)
    t = ((r - a) / (b - a)).clamp(0, 1)
    return 1 - t * t * (3 - 2 * t)


class Levels:
    """Nested level grids of the FFT kernel quadrature."""

    def __init__(
        self, p_r, factor, n_h, r_ext, a=0.5, taper=0.85, device="cpu", norm_r=0.0
    ):
        self.p_r, self.f, self.n_h, self.r_ext, self.a, self.taper = (
            float(p_r),
            int(factor),
            int(n_h),
            float(r_ext),
            a,
            taper,
        )
        self.norm_r = float(
            norm_r
        )  # > 0: the kernel's unit integral is taken inside this radius only (flux convention, F41)
        L = 0
        while n_h * p_r * factor**L < r_ext * (1 - 1e-9):
            L += 1
        self.L = L
        self.pitch = [p_r * factor**lvl for lvl in range(L + 1)]
        self.R = [n_h * p for p in self.pitch]
        idx = torch.arange(-n_h, n_h + 1, dtype=torch.float32, device=device)
        iy, ix = torch.meshgrid(idx, idx, indexing="ij")
        self.u, self.w, self.mask = [], [], []
        for lvl in range(L + 1):
            u = torch.stack(
                [ix * self.pitch[lvl], iy * self.pitch[lvl]], -1
            )  # (kh, kw, 2): X along columns, Y along rows
            r = u.norm(dim=-1)
            w = self.window(r, lvl)
            self.u.append(u)
            self.w.append(w)
            self.mask.append(w > 1e-7)
        self.n_points = int(sum(int(m.sum()) for m in self.mask))

    def c(self, r, lvl):
        T = smooth_down(r, self.taper * self.r_ext, self.r_ext)
        if lvl < 0:
            return torch.zeros_like(r)
        if lvl >= self.L:
            return T
        return smooth_down(r, self.a * self.R[lvl], self.R[lvl]) * T

    def window(self, r, lvl):
        return self.c(r, lvl) - self.c(r, lvl - 1)

    def norm_log(self, r):
        """log of the normalisation window n(r): 1 inside 0.85 norm_r, C1 fall to 0 at norm_r (-inf beyond). Zeros when norm_r <= 0."""
        if self.norm_r <= 0:
            return torch.zeros_like(r)
        return torch.log(smooth_down(r, 0.85 * self.norm_r, self.norm_r))


def next_fast(n):
    m = n
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def correlate_same(img, ker):
    """out[..., y, x] = sum_ij ker[..., i, j] img[..., y + i - ph, x + j - pw], zero padding (same as F.conv2d with padding).
    img (..., H, W) broadcastable against ker (..., kh, kw) on the leading dims."""
    H, W = img.shape[-2:]
    kh, kw = ker.shape[-2:]
    ph, pw = kh // 2, kw // 2
    Hf, Wf = next_fast(H + kh - 1), next_fast(W + kw - 1)
    Fi = torch.fft.rfft2(img, s=(Hf, Wf))
    Fk = torch.fft.rfft2(ker.flip(-2, -1), s=(Hf, Wf))
    full = torch.fft.irfft2(Fi * Fk, s=(Hf, Wf))
    return full[..., ph : ph + H, pw : pw + W]


def kernel_level_values(net, levels, R, codes, amp_free=False, ckpt=False, dil=None):
    """Evaluate the kernel field for codes (C, dh) on every level grid of an exposure with rotation R (2x2).
    Returns list over levels of (C, kh, kw) DISCRETE weights K_l = k w_l p_l^2 / Z (Z omitted when amp_free), and log Z (C,)."""
    C = codes.shape[0]
    logs, masks, lnorm = [], [], []
    for lvl in range(levels.L + 1):
        m = levels.mask[lvl]
        u, w = levels.u[lvl][m], levels.w[lvl][m]
        v = u @ R  # v = R^T u  (row vectors: u R)
        if dil is not None:  # common dilation of every kernel (blur gauge, F18)
            v = v / dil
        if (
            ckpt and torch.is_grad_enabled()
        ):  # recompute the field in the backward pass (memory, F26)
            lg = torch.utils.checkpoint.checkpoint(
                lambda vv, cc: net(net.enc(vv), cc), v, codes, use_reentrant=False
            )
        else:
            lg = net(net.enc(v), codes)  # (C, P)
        logs.append(lg + torch.log(w * levels.pitch[lvl] ** 2)[None])
        masks.append(m)
        lnorm.append(levels.norm_log(u.norm(dim=-1))[None])
    if levels.norm_r > 0:  # unit integral inside the normalisation radius only (F41)
        logZ = torch.logsumexp(torch.cat([a + b for a, b in zip(logs, lnorm)], 1), 1)
    else:
        logZ = torch.logsumexp(torch.cat(logs, 1), 1)  # (C,)
    out = []
    for lvl in range(levels.L + 1):
        m = masks[lvl]
        kh = m.shape[0]
        K = torch.zeros(C, kh, kh, device=codes.device, dtype=codes.dtype)
        wl = logs[lvl] if amp_free else logs[lvl] - logZ[:, None]
        K[:, m] = torch.exp(wl)
        out.append(K)
    return out, logZ


def pooled_level(levels, sky_pitch, lvl):
    """Levels with pitch >= 2 sky pixels read box-averaged coefficients (sky-aligned grids); finer levels read the tent sky exactly and can
    use a grid aligned with the detector (F31)."""
    m = levels.pitch[lvl] / sky_pitch
    return lvl > 0 and abs(m - round(m)) < 1e-6 and round(m) >= 2


def kernel_level_values_grouped(
    net,
    levels,
    Rs,
    codes,
    amp_free=False,
    shift0=None,
    ckpt=False,
    dil=None,
    det_frame=(),
):
    """Batched kernel_level_values: Rs (G, 2, 2) one rotation per group (patch), codes (G, C, dh).
    Returns list over levels of (G, C, kh, kw) discrete weights and log Z (G, C)."""
    G, C = codes.shape[:2]
    logs, masks, lnorm = [], [], []
    for lvl in range(levels.L + 1):
        if lvl == 0 and shift0 is not None:
            u_full = levels.u[0] + shift0.to(levels.u[0].device) * levels.pitch[0]
            w_full = levels.window(u_full.norm(dim=-1), 0)
            m = w_full > 1e-7
            u, w = u_full[m], w_full[m]
        else:
            m = levels.mask[lvl]
            u, w = levels.u[lvl][m], levels.w[lvl][m]
        if (
            lvl in det_frame
        ):  # grid aligned with the detector: the offsets ARE detector-frame offsets
            v = u[None].expand(G, -1, -1)
        else:
            v = torch.einsum(
                "pi,gij->gpj", u, Rs
            )  # (G, P, 2) detector-frame offsets of a sky-aligned grid
        if dil is not None:
            v = v / dil
        if ckpt and torch.is_grad_enabled():
            lg = torch.utils.checkpoint.checkpoint(
                lambda vv, cc: net(net.enc(vv), cc), v, codes, use_reentrant=False
            )
        else:
            lg = net(net.enc(v), codes)  # (G, C, P)
        logs.append(lg + torch.log(w * levels.pitch[lvl] ** 2)[None, None])
        masks.append(m)
        lnorm.append(levels.norm_log(u.norm(dim=-1))[None, None])
    if levels.norm_r > 0:
        logZ = torch.logsumexp(torch.cat([a + b for a, b in zip(logs, lnorm)], -1), -1)
    else:
        logZ = torch.logsumexp(torch.cat(logs, -1), -1)  # (G, C)
    out = []
    for lvl in range(levels.L + 1):
        m = masks[lvl]
        kh = m.shape[0]
        K = torch.zeros(G, C, kh, kh, device=codes.device, dtype=codes.dtype)
        wl = logs[lvl] if amp_free else logs[lvl] - logZ[..., None]
        K[:, :, m] = torch.exp(wl)
        out.append(K)
    return out, logZ


def bspline_prefilter(img):
    """Cubic B-spline interpolation coefficients of img (..., H, W): division by the B-spline sampling spectrum (2 + cos w)/3 per axis
    (periodic boundary; the IIR tail decays as 0.268^k, far inside the n_h + 3 margin of every window)."""
    H, W = img.shape[-2:]
    wy = torch.fft.fftfreq(H, device=img.device, dtype=img.dtype) * 2 * math.pi
    wx = torch.fft.rfftfreq(W, device=img.device, dtype=img.dtype) * 2 * math.pi
    den = ((2 + torch.cos(wy))[:, None] / 3) * ((2 + torch.cos(wx))[None] / 3)
    return torch.fft.irfft2(torch.fft.rfft2(img) / den, s=(H, W))


def bspline_read(coef, X0, pitch, X, Y):
    """Cubic B-spline evaluation of prefiltered coefficients coef (B, C, H, W) at (X, Y) (B, N) -> (B, C, N); zero outside."""
    B, C, H, W = coef.shape
    ox = X0[0][:, None] if torch.is_tensor(X0[0]) else X0[0]
    oy = X0[1][:, None] if torch.is_tensor(X0[1]) else X0[1]
    fx = (X - ox) / pitch
    fy = (Y - oy) / pitch
    ix, iy = torch.floor(fx), torch.floor(fy)
    tx, ty = fx - ix, fy - iy

    def wts(t):
        t2, t3 = t * t, t * t * t
        return torch.stack(
            [
                (1 - t) ** 3 / 6,
                (3 * t3 - 6 * t2 + 4) / 6,
                (-3 * t3 + 3 * t2 + 3 * t + 1) / 6,
                t3 / 6,
            ],
            -1,
        )  # (B, N, 4)

    wx, wy = wts(tx), wts(ty)
    offs = torch.arange(-1, 3, device=coef.device)
    cx = ix.long()[..., None] + offs  # (B, N, 4)
    cy = iy.long()[..., None] + offs
    okx = (cx >= 0) & (cx < W)
    oky = (cy >= 0) & (cy < H)
    idx = (
        cy.clamp(0, H - 1)[..., :, None] * W + cx.clamp(0, W - 1)[..., None, :]
    )  # (B, N, 4, 4)
    w = (wy * oky)[..., :, None] * (wx * okx)[..., None, :]  # (B, N, 4, 4)
    flat = coef.reshape(B, C, H * W)
    g = torch.gather(flat, 2, idx.reshape(B, 1, -1).expand(B, C, -1)).view(
        B, C, *idx.shape[1:]
    )
    return (g * w[:, None]).sum((-1, -2))


def direct_levels(levels, sky_pitch, item_floor):
    """Kernel levels that can read compact items at exact positions (ItemSky.window): the levels that sample the sky themselves (not the
    box-averaged ones) and whose pitch is at most item_floor / 0.7, so that the narrowest item is a smooth function on their nodes."""
    return frozenset(
        lvl
        for lvl in range(levels.L + 1)
        if not pooled_level(levels, sky_pitch, lvl)
        and levels.pitch[lvl] <= item_floor / 0.7 + 1e-12
    )


def render_fft_batch(
    sky,
    A,
    Phi_b,
    levels,
    kernels,
    node_w,
    pos,
    shift0=None,
    Rs=None,
    det_frame=(),
    direct=None,
    source_weights=None,
):
    """Overlap-add FFT render of B patches at once (same channel = same level grids), one fixed window size per level.

    Phi_b (B, Q, K); kernels: list over levels of (B, n, Q, kh, kw); node_w (B, n, Np) (zero for padding nodes / pixels);
    pos (B, Q, Np, 2). Rs (B, 2, 2) sky <- detector rotations; levels in det_frame use a detector-aligned window (smaller for rotated
    detectors: the sky-aligned bounding box of a patch rotated by 45 deg has twice its area). For a source-conditioned PSF,
    source_weights supplies one callable per patch evaluating (n, h, w) weights on a sky-aligned grid passed as X, Y; node_w is unused.
    Returns c (B, Q, Np).

    direct: None (the reference path: every level reads the tent interpolant of the coefficient grid A), or a dict {"levels", "C_wide",
    "A_comp", "idx", "view", "detach"} (ItemSky.coeffs_split). The levels that sample the sky themselves then read the extended items by
    cubic B-spline interpolation of their point-sampled grid ("C_wide": its B-spline coefficients), plus the compact items "idx":
    sampled exactly on the level's own nodes (ItemSky.window) for the levels in "levels", through the tent of their raster "A_comp" for
    the others. The box-averaged levels read A, which holds every item."""
    B, Q, Np, _ = pos.shape
    n_h = levels.n_h
    dev, dt = A.device, A.dtype
    flat = pos.detach().reshape(B, -1, 2)
    ext = [flat.min(1).values, flat.max(1).values]
    if det_frame:
        posd = torch.einsum(
            "bqni,bij->bqnj", pos, Rs
        )  # detector-frame coordinates (about the box centre)
        fd = posd.detach().reshape(B, -1, 2)
        ext += [fd.min(1).values, fd.max(1).values]
    ext = (
        torch.stack(ext).cpu().double()
    )  # the only device read of the render: one copy for all four extents
    lo_s, hi_s = ext[0], ext[1]
    if det_frame:
        lo_d, hi_d = ext[2], ext[3]
    out = 0.0
    for lvl in range(levels.L + 1):
        p = levels.pitch[lvl]
        m = p / sky.pitch
        pooled = pooled_level(levels, sky.pitch, lvl)
        dfr = lvl in det_frame
        S_exact = None
        lo, hi = (lo_d, hi_d) if dfr else (lo_s, hi_s)
        if pooled:
            Ap, X0g = sky.pooled(A, int(round(m)))
        else:
            X0g = 0.0 if dfr else sky.x0
        marg = n_h + 3
        j0 = torch.floor((lo[:, 0] - X0g) / p).long() - marg
        i0 = torch.floor((lo[:, 1] - X0g) / p).long() - marg
        j1 = torch.ceil((hi[:, 0] - X0g) / p).long() + marg
        i1 = torch.ceil((hi[:, 1] - X0g) / p).long() + marg
        h, w = int((i1 - i0).max()) + 1, int((j1 - j0).max()) + 1
        ar_h, ar_w = torch.arange(h, device=dev), torch.arange(w, device=dev)
        i0d, j0d = i0.to(dev), j0.to(dev)
        if not pooled or source_weights is not None:
            xs = X0g + (j0d[:, None] + ar_w[None]).to(dt) * p  # (B, w)
            ys = X0g + (i0d[:, None] + ar_h[None]).to(dt) * p  # (B, h)
            if lvl == 0 and shift0 is not None:
                xs, ys = xs + float(shift0[0]) * p, ys + float(shift0[1]) * p
            XX = xs[:, None, :].expand(B, h, w)
            YY = ys[:, :, None].expand(B, h, w)
            if (
                dfr
            ):  # node (a, b) of the detector-aligned grid sits at sky position R (a, b)
                # a det_frame level needs Rs (already read by the einsum above)
                assert Rs is not None
                XX, YY = (
                    Rs[:, 0, 0, None, None] * XX + Rs[:, 0, 1, None, None] * YY,
                    Rs[:, 1, 0, None, None] * XX + Rs[:, 1, 1, None, None] * YY,
                )
        if not pooled:
            Xf, Yf = XX.reshape(B * h, w), YY.reshape(B * h, w)
            if direct is None:
                Sk = sky.sample_coeffs(A, Xf, Yf).view(A.shape[0], B, h, w)
            else:
                Sk = sky.sample_coeffs_cubic(direct["C_wide"], Xf, Yf).view(
                    A.shape[0], B, h, w
                )
                if lvl not in direct["levels"]:
                    Sk = Sk + sky.sample_coeffs(direct["A_comp"], Xf, Yf).view(
                        A.shape[0], B, h, w
                    )
                else:  # compact items at exact positions on this level's own nodes: no sky grid, no interpolation
                    jit = (
                        (float(shift0[0]), float(shift0[1]))
                        if lvl == 0 and shift0 is not None
                        else (0.0, 0.0)
                    )
                    side = max(h, w)
                    turn = Rs if dfr else None
                    live = torch.is_grad_enabled() and not direct["detach"]
                    with torch.set_grad_enabled(live):
                        # projected on the Q wavelength nodes of each patch's filter before the scatter (Q < K), added after the einsum
                        S_exact = torch.stack(
                            [
                                sky.window(
                                    direct["view"],
                                    direct["idx"],
                                    p,
                                    side,
                                    torch.tensor(
                                        [
                                            X0g + (int(j0[b]) + jit[0]) * p,
                                            X0g + (int(i0[b]) + jit[1]) * p,
                                        ],
                                        device=dev,
                                        dtype=torch.float64,
                                    ),
                                    None if turn is None else turn[b],
                                    proj=Phi_b[b],
                                )[:, :h, :w]
                                for b in range(B)
                            ]
                        )
        else:
            Hn = Ap.shape[-1]
            pad = (
                int(
                    max(
                        0,
                        -int(i0.min()),
                        -int(j0.min()),
                        int((i0 + h).max()) - Hn,
                        int((j0 + w).max()) - Hn,
                    )
                )
                + 1
            )
            App = F.pad(Ap, (pad, pad, pad, pad))
            rows = (i0d[:, None] + ar_h[None] + pad)[:, :, None]
            cols = (j0d[:, None] + ar_w[None] + pad)[:, None, :]
            Sk = App[:, rows, cols]  # (K, B, h, w)
        S = torch.einsum("bqk,kbhw->bqhw", Phi_b, Sk)
        if S_exact is not None:
            S = S + S_exact
        if source_weights is None:
            Cimg = correlate_same(S[:, None], kernels[lvl])  # (B, n, Q, h, w)
        else:
            Wsrc = torch.stack([fn(x, y) for fn, x, y in zip(source_weights, XX, YY)])
            Cimg = correlate_same(S[:, None] * Wsrc[:, :, None], kernels[lvl]).sum(
                1, keepdim=True
            )
        n = Cimg.shape[1]
        Ci = Cimg.permute(0, 2, 1, 3, 4).reshape(B * Q, n, h, w)
        org = (
            (X0g + j0d.to(dt) * p).repeat_interleave(Q),
            (X0g + i0d.to(dt) * p).repeat_interleave(Q),
        )
        P2 = (posd if dfr else pos).reshape(B * Q, Np, 2)
        rd = bspline_read(bspline_prefilter(Ci), org, p, P2[..., 0], P2[..., 1])
        if source_weights is None:
            out = out + (rd.view(B, Q, n, Np) * node_w[:, None]).sum(2)
        else:
            out = out + rd.view(B, Q, Np)
    assert isinstance(out, torch.Tensor)  # levels.L >= 0: level 0 always contributes
    return out
