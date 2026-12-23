"""Swappable parts of the self-supervised track, all behind the four contracts.

Encoders (ContextTokens -> SkyLatent):
- `PlainEncoder`: latent items and context tokens in one full self-attention stack (the
  LVSM / RayZer mould: no 3-D or sky prior beyond relative positions).
- `AlternatingEncoder`: the same blocks alternating attention inside each exposure and across
  all exposures (VGGT / MVP), the second trunk.

Heads (SkyLatent + TargetQueries -> Prediction or token features):
- `PixelDecoder`: queries built from target metadata and positions only cross-attend to the
  latent items (never to context tokens, so the latent is the bottleneck), then a per-pixel
  MLP gives an asinh-space value and a model scale per pixel.
- `TokenPredictor`: the same query trunk predicting target token features (latent objective).

Tokenizers (crop -> TokenSet): the native one is `ssl_sampler.tokenize_crop`;
`ExternalTokenizer` wraps a frozen backbone (DINOv3, Pixio, ...) that sees each context crop.

Positions enter attention only as relative sky offsets through `SkyRoPE`, rotary codes with
learnable mixed-axis frequencies (RoPE-Mixed); no absolute RA/Dec anywhere.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from ssl_contracts import (
    N_META_FEATURES,
    N_PIX_FEATURES,
    ContextTokens,
    Prediction,
    SkyLatent,
    TargetQueries,
    TargetValues,
)
from ssl_geometry import ExposureView, asinh_value
from ssl_sampler import INSTRUMENTS, TokenSet
from ssl_values import vst_inverse, vst_slope
from torch import nn

ASINH_CLAMP = 25.0


class SkyRoPE(nn.Module):
    """Rotary position code on 2-D sky offsets [arcsec], one frequency set per head.

    Frequencies start axial and log-spaced in wavelength between `lam_min` and `lam_max`
    (arcsec), each head with its own random rotation of the axes; with `learnable` they train
    freely (RoPE-Mixed). The code depends only on differences of positions in q.k.
    """

    def __init__(
        self,
        n_heads: int,
        head_dim: int,
        lam_min: float,
        lam_max: float,
        *,
        learnable: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        if head_dim % 4:
            raise ValueError("head_dim must be a multiple of 4 for 2-D RoPE")
        n_freq = head_dim // 2
        n_ax = n_freq // 2
        lam = torch.logspace(
            math.log10(lam_min), math.log10(lam_max), n_ax, dtype=torch.float64
        )
        om = (2 * math.pi / lam).float()
        g = torch.Generator().manual_seed(seed)
        phi = torch.rand(n_heads, generator=g) * 2 * math.pi
        f = torch.zeros(n_heads, n_freq, 2)
        for h in range(n_heads):
            c, s = math.cos(phi[h]), math.sin(phi[h])
            f[h, :n_ax, 0], f[h, :n_ax, 1] = om * c, om * s
            f[h, n_ax:, 0], f[h, n_ax:, 1] = -om * s, om * c
        if learnable:
            self.freqs = nn.Parameter(f)
        else:
            self.register_buffer("freqs", f)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # x (B, H, L, Dh), pos (B, L, 2)
        ang = torch.einsum("bld,hfd->bhlf", pos.to(self.freqs.dtype), self.freqs)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(
            -2
        )


class Attention(nn.Module):
    """Multi-head attention with QK-norm and optional sky RoPE; boolean masks, True = attend."""

    def __init__(self, dim: int, n_heads: int, rope: SkyRoPE | None = None):
        super().__init__()
        self.h = n_heads
        self.dh = dim // n_heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.o = nn.Linear(dim, dim)
        self.qn = nn.RMSNorm(self.dh)
        self.kn = nn.RMSNorm(self.dh)
        self.rope = rope

    def forward(
        self,
        x: torch.Tensor,
        x_pos: torch.Tensor,
        ctx: torch.Tensor | None = None,
        ctx_pos: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ctx is None:
            ctx, ctx_pos = x, x_pos
        B, Lq, D = x.shape
        Lk = ctx.shape[1]
        q = self.qn(self.q(x).view(B, Lq, self.h, self.dh).transpose(1, 2))
        k, v = self.kv(ctx).view(B, Lk, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        k = self.kn(k)
        if self.rope is not None:
            q = self.rope(q, x_pos)
            k = self.rope(k, ctx_pos)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(out.transpose(1, 2).reshape(B, Lq, D))


class MLP(nn.Sequential):
    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__(
            nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out)
        )


class Block(nn.Module):
    """Pre-norm transformer block: self-attention, optional cross-attention, MLP."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        rope: SkyRoPE | None,
        *,
        cross: bool = False,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, n_heads, rope)
        self.cross = cross
        if cross:
            self.nc = nn.LayerNorm(dim)
            self.nk = nn.LayerNorm(dim)
            self.xattn = Attention(dim, n_heads, rope)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dim)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        mask: torch.Tensor | None = None,
        ctx: torch.Tensor | None = None,
        ctx_pos: torch.Tensor | None = None,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.n1(x), pos, mask=mask)
        if self.cross:
            x = x + self.xattn(self.nc(x), pos, self.nk(ctx), ctx_pos, mask=ctx_mask)
        return x + self.mlp(self.n2(x))


def key_mask(valid: torch.Tensor, n_query: int | None = None) -> torch.Tensor:
    """(B, 1, 1, L) boolean key mask from a (B, L) validity mask."""
    return valid[:, None, None, :]


def _self_mask(valid: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
    """(B, 1, L, L) mask: attend to valid keys (of the same group when given), and to self.

    The diagonal keeps every row non-empty so padding never yields NaN.
    """
    B, L = valid.shape
    m = valid[:, None, :].expand(B, L, L)
    if group is not None:
        m = m & (group[:, :, None] == group[:, None, :])
    eye = torch.eye(L, dtype=torch.bool, device=valid.device)[None]
    return (m | eye)[:, None]


class TokenEmbed(nn.Module):
    """Context token embedding: a set embedding of the patch pixels plus metadata.

    Pixels go through a shared MLP and are pooled by masked mean and max, so any patch size
    (any pixel scale) shares the weights. External token features, when present, are added.
    """

    def __init__(self, dim: int, *, d_pix: int = 64, d_ext: int = 0):
        super().__init__()
        self.pix = MLP(N_PIX_FEATURES, d_pix, d_pix)
        self.pool = nn.Linear(2 * d_pix, dim)
        self.meta = MLP(N_META_FEATURES, dim, dim)
        self.inst = nn.Embedding(len(INSTRUMENTS), dim)
        self.ext = nn.Linear(d_ext, dim) if d_ext else None

    def forward(self, ctx: ContextTokens) -> torch.Tensor:
        h = self.pix(ctx.pix)
        m = ctx.pix_mask[..., None]
        cnt = m.sum(2).clamp(min=1)
        mean = (h * m).sum(2) / cnt
        mx = h.masked_fill(~m, -1e4).amax(2)
        mx = torch.where(m.any(2), mx, torch.zeros_like(mx))
        e = (
            self.pool(torch.cat([mean, mx], -1))
            + self.meta(ctx.meta)
            + self.inst(ctx.inst)
        )
        if self.ext is not None:
            if ctx.feat is None:
                raise ValueError("this encoder expects external token features")
            e = e + self.ext(ctx.feat)
        return e


class QueryEmbed(nn.Module):
    """Target query embedding from metadata and instrument only (never target values)."""

    def __init__(self, dim: int):
        super().__init__()
        self.meta = MLP(N_META_FEATURES, dim, dim)
        self.inst = nn.Embedding(len(INSTRUMENTS), dim)
        self.base = nn.Parameter(torch.zeros(dim))

    def forward(self, q: TargetQueries) -> torch.Tensor:
        return self.base + self.meta(q.meta) + self.inst(q.inst)


def latent_grid(
    g: int, window_arcsec: float, device: torch.device | None = None
) -> torch.Tensor:
    c = (torch.arange(g, dtype=torch.float32, device=device) + 0.5) / g - 0.5
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx.ravel(), yy.ravel()], -1) * window_arcsec


class _EncoderBase(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        heads: int,
        latent_side: int,
        window_arcsec: float,
        token_arcsec: float,
        d_ext: int = 0,
        lam_min: float = 0.05,
    ):
        super().__init__()
        self.dim = dim
        self.latent_side = latent_side
        self.window_arcsec = float(window_arcsec)
        self.embed = TokenEmbed(dim, d_ext=d_ext)
        self.latent = nn.Parameter(torch.randn(dim) * 0.02)
        self.rope = SkyRoPE(heads, dim // heads, lam_min, 4.0 * window_arcsec)
        self.blocks = nn.ModuleList(
            [Block(dim, heads, self.rope) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def _group_for_block(self, i: int, frame: torch.Tensor) -> torch.Tensor | None:
        return None

    def forward(self, ctx: ContextTokens) -> SkyLatent:
        B, N = ctx.mask.shape
        dev = ctx.pos.device
        x_tok = self.embed(ctx)
        L = self.latent_side**2
        lat_pos = latent_grid(self.latent_side, self.window_arcsec, dev)[None].expand(
            B, L, 2
        )
        x = torch.cat([self.latent.expand(B, L, self.dim), x_tok], 1)
        pos = torch.cat([lat_pos, ctx.pos], 1)
        valid = torch.cat([torch.ones(B, L, dtype=torch.bool, device=dev), ctx.mask], 1)
        # Latent items form group -2 so frame-local blocks keep them to themselves.
        frame = torch.cat(
            [torch.full((B, L), -2, dtype=ctx.frame.dtype, device=dev), ctx.frame], 1
        )
        layers = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, pos, mask=_self_mask(valid, self._group_for_block(i, frame)))
            layers.append(x[:, L:])
        x = self.norm(x)
        return SkyLatent(
            feat=x[:, :L],
            pos=lat_pos,
            scale=torch.full((B, L), self.window_arcsec / self.latent_side, device=dev),
            mask=torch.ones(B, L, dtype=torch.bool, device=dev),
            tokens=x[:, L:],
            token_mask=ctx.mask,
            token_layers=layers,
        )


class PlainEncoder(_EncoderBase):
    """Full self-attention over latent items and every context token."""


class AlternatingEncoder(_EncoderBase):
    """Even blocks attend inside each exposure (frame), odd blocks across all (VGGT / MVP)."""

    def _group_for_block(self, i: int, frame: torch.Tensor) -> torch.Tensor | None:
        return frame if i % 2 == 0 else None


def fourier_features(off: torch.Tensor, n: int = 6) -> torch.Tensor:
    """Fourier features of pixel offsets in token units, (..., 2) -> (..., 4n + 2)."""
    f = (2.0 ** torch.arange(n, device=off.device, dtype=off.dtype)) * math.pi
    a = off[..., None] * f
    return torch.cat([off, a.sin().flatten(-2), a.cos().flatten(-2)], -1)


class _QueryTrunk(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        window_arcsec: float,
        lam_min: float = 0.05,
    ):
        super().__init__()
        self.embed = QueryEmbed(dim)
        self.rope = SkyRoPE(heads, dim // heads, lam_min, 4.0 * window_arcsec, seed=1)
        self.blocks = nn.ModuleList(
            [Block(dim, heads, self.rope, cross=True) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, latent: SkyLatent, q: TargetQueries) -> torch.Tensor:
        h = self.embed(q)
        sm = _self_mask(q.mask)
        cm = key_mask(latent.mask)
        for blk in self.blocks:
            h = blk(h, q.pos, mask=sm, ctx=latent.feat, ctx_pos=latent.pos, ctx_mask=cm)
        return self.norm(h)


class PixelDecoder(nn.Module):
    """Latent items -> predictive mean and model variance at every queried target pixel.

    mean = s sinh(u) and model sigma = s cosh(u) softplus(r), with s the dataset value scale:
    the model scale is a width in asinh space carried to data units by the transform's slope.
    With a value transform (`q.vparam`, `ssl_values`): mean = T^-1(u) and model sigma =
    (dT^-1/du at the mean) softplus(r) / k, with the target view's (s0, b, k): r is a width
    in the transform's noise units (1 / k in u), so the initial model sigma is s0 at zero
    flux whatever the softening, and k = 1 is the original parameterisation.
    """

    def __init__(
        self,
        dim: int,
        *,
        depth: int = 2,
        heads: int = 8,
        window_arcsec: float,
        d_hidden: int = 128,
        n_fourier: int = 6,
    ):
        super().__init__()
        self.trunk = _QueryTrunk(dim, depth, heads, window_arcsec)
        self.n_fourier = n_fourier
        self.head = nn.Sequential(
            nn.Linear(dim + 4 * n_fourier + 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 2),
        )
        # Start at u = 0 (mean 0) with softplus(r) = 1, so early steps are not dominated by a
        # random mean far outside the data range.
        with torch.no_grad():
            self.head[-1].weight.zero_()
            self.head[-1].bias.copy_(torch.tensor([0.0, math.log(math.e - 1.0)]))

    def forward(
        self, latent: SkyLatent, q: TargetQueries, value_scale: float
    ) -> Prediction:
        h = self.trunk(latent, q)
        P = q.pix_off.shape[2]
        hid = self.head[:-1](
            torch.cat(
                [
                    h[:, :, None].expand(-1, -1, P, -1),
                    fourier_features(q.pix_off, self.n_fourier),
                ],
                -1,
            )
        )
        # The output layer runs in float32 even under bf16 autocast: a bf16 u has 8 bits of
        # mantissa, steps of u 2^-8 in relative terms (0.03 at u ~ 7), so the mean moved in
        # jumps of ~3 % of itself, tens of sigma for a pixel at SNR >= 1000.
        with torch.autocast(device_type=hid.device.type, enabled=False):
            z = self.head[-1](hid.float())
        u = ASINH_CLAMP * torch.tanh(z[..., 0] / ASINH_CLAMP)
        if q.vparam is not None:
            # Float32 at least: the inverse holds exp(|u|) terms.
            vp = q.vparam.to(torch.promote_types(z.dtype, torch.float32))
            s0, b, k = (vp[:, i].reshape(-1, 1, 1) for i in range(3))
            u = u.to(vp.dtype)
            mean = vst_inverse(u, s0, b, k)
            sig = (
                vst_slope(mean, s0, b, k) * F.softplus(z[..., 1].to(vp.dtype)) / k
                + 1e-6 * s0
            )
            return Prediction(mean=mean, var_model=sig * sig)
        s = float(value_scale)
        mean = s * torch.sinh(u)
        sig = s * torch.cosh(u) * F.softplus(z[..., 1]) + 1e-6 * s
        return Prediction(mean=mean, var_model=sig * sig)


class TokenPredictor(nn.Module):
    """Latent items -> features of the hidden target tokens (latent objective)."""

    def __init__(
        self,
        dim: int,
        *,
        depth: int = 2,
        heads: int = 8,
        window_arcsec: float,
        d_out: int | None = None,
    ):
        super().__init__()
        self.trunk = _QueryTrunk(dim, depth, heads, window_arcsec)
        self.out = nn.Linear(dim, d_out or dim)

    def forward(self, latent: SkyLatent, q: TargetQueries) -> torch.Tensor:
        return self.out(self.trunk(latent, q))


class CompletionModel(nn.Module):
    """Encoder + pixel decoder: the first model when trained with `completion_nll`."""

    def __init__(self, encoder: _EncoderBase, decoder: PixelDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self, ctx: ContextTokens, q: TargetQueries, value_scale: float
    ) -> tuple[Prediction, SkyLatent]:
        lat = self.encoder(ctx)
        return self.decoder(lat, q, value_scale), lat


def build_encoder(kind: str, **kw: Any) -> _EncoderBase:
    if kind == "plain":
        return PlainEncoder(**kw)
    if kind == "alternating":
        return AlternatingEncoder(**kw)
    raise ValueError(f"unknown encoder {kind!r}")


# --------------------------------------------------------------------------------------------
# Latent objective (V-JEPA 2.1 style): EMA teacher on context + target, dense targets.


def with_target_tokens(
    ctx: ContextTokens, q: TargetQueries, t: TargetValues
) -> tuple[ContextTokens, int]:
    """Context tokens with the target's own tokens (with values) appended, for a teacher.

    The target tokens join the frame of the target's own view when the context holds it
    (block holdout: `q.frame`), so frame-local attention sees the block with its image;
    otherwise (band holdout) they form a new frame. Returns the augmented tokens and the
    index where the target tokens start.
    """
    if t.pix is None:
        raise ValueError("target pixel features are needed for the latent objective")
    if ctx.feat is not None:
        raise ValueError("the latent objective runs on native tokens")
    B, N = ctx.mask.shape
    M = q.mask.shape[1]
    P = max(ctx.pix.shape[2], t.pix.shape[2])

    def padP(x: torch.Tensor, value: float | bool = 0) -> torch.Tensor:
        pad = P - x.shape[2]
        if pad == 0:
            return x
        shape = list(x.shape)
        shape[2] = pad
        return torch.cat(
            [x, torch.full(shape, value, dtype=x.dtype, device=x.device)], 2
        )

    nxt = ctx.frame.max(dim=1, keepdim=True).values + 1
    if q.frame is not None:
        own = q.frame.to(nxt.device).view(B, 1)
        nxt = torch.where(own >= 0, own, nxt)
    aug = ContextTokens(
        pix=torch.cat([padP(ctx.pix), padP(t.pix)], 1),
        pix_mask=torch.cat([padP(ctx.pix_mask, False), padP(t.pix_mask, False)], 1),
        meta=torch.cat([ctx.meta, q.meta], 1),
        inst=torch.cat([ctx.inst, q.inst], 1),
        pos=torch.cat([ctx.pos, q.pos], 1),
        frame=torch.cat(
            [
                ctx.frame,
                torch.where(q.mask, nxt.expand(B, M), torch.full_like(q.inst, -1)),
            ],
            1,
        ),
        mask=torch.cat([ctx.mask, q.mask], 1),
    )
    return aug, N


def deep_target(lat: SkyLatent, k: int) -> torch.Tensor:
    """Layer-normed mean of the last k token layers: the dense target features."""
    if not lat.token_layers:
        raise ValueError("encoder returned no token layers")
    x = torch.stack(lat.token_layers[-k:], 0).mean(0)
    return F.layer_norm(x, x.shape[-1:])


class LatentObjective(nn.Module):
    """Student encoder + token predictor + context head, EMA teacher encoder.

    The predictor sees only the student's latent and the target queries; the teacher sees the
    context and the target with values. The teacher's momentum follows the BYOL / DINO
    cosine schedule from `ema` to `ema_end` over training (`momentum`). Either encoder can
    be handed to the pixel decoder afterwards ("scored through the standard decoder"); the
    EMA teacher is often the cleaner one, so both are kept.
    """

    def __init__(
        self,
        encoder: _EncoderBase,
        predictor: TokenPredictor,
        *,
        ema: float = 0.996,
        ema_end: float = 1.0,
        k_layers: int = 2,
    ):
        super().__init__()
        self.student = encoder
        self.predictor = predictor
        self.ctx_head = nn.Linear(encoder.dim, encoder.dim)
        self.teacher = copy.deepcopy(encoder)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.ema = float(ema)
        self.ema_end = float(ema_end)
        if not 0.0 <= self.ema <= self.ema_end <= 1.0:
            raise ValueError("need 0 <= ema <= ema_end <= 1")
        self.k = int(k_layers)

    def momentum(self, step: int, steps: int) -> float:
        """Teacher momentum at `step` of `steps`: `ema` rising to `ema_end` on a cosine."""
        f = min(max(step / max(steps - 1, 1), 0.0), 1.0)
        return self.ema_end - (self.ema_end - self.ema) * 0.5 * (
            1.0 + math.cos(math.pi * f)
        )

    @torch.no_grad()
    def update_teacher(self, momentum: float | None = None) -> None:
        m = self.ema if momentum is None else float(momentum)
        for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
            pt.mul_(m).add_(ps.detach(), alpha=1.0 - m)

    def forward(
        self, ctx: ContextTokens, q: TargetQueries, t: TargetValues
    ) -> dict[str, torch.Tensor]:
        lat = self.student(ctx)
        pred_t = self.predictor(lat, q)
        pred_c = self.ctx_head(lat.tokens)
        with torch.no_grad():
            aug, n = with_target_tokens(ctx, q, t)
            tgt = deep_target(self.teacher(aug), self.k)
        return {
            "pred_tgt": pred_t,
            "target_tgt": tgt[:, n:],
            "mask_tgt": q.mask,
            "pred_ctx": pred_c,
            "target_ctx": tgt[:, :n],
            "mask_ctx": ctx.mask,
            "student_ctx": lat.tokens,
        }


def feature_spread(x: torch.Tensor, max_rows: int = 8192) -> dict[str, float]:
    """Collapse diagnostics of feature rows `x` (n, D): the mean over dimensions of the
    per-dimension standard deviation across rows (0 when every row is the same), and the
    effective rank exp(H(p)), p the normalised singular values of the centred rows
    (RankMe, Garrido et al. 2023; 1 for a rank-one set, at most min(n, D))."""
    x = x.detach().float()[:max_rows]
    if x.shape[0] < 2:
        return {
            "feature_std": float("nan"),
            "effective_rank": float("nan"),
            "n": int(x.shape[0]),
        }
    xc = x - x.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(xc)
    p = sv / sv.sum().clamp_min(1e-30)
    h = -(p * torch.log(p.clamp_min(1e-30))).sum()
    return {
        "feature_std": float(xc.std(0).mean()),
        "effective_rank": float(torch.exp(h)),
        "n": int(x.shape[0]),
    }


# --------------------------------------------------------------------------------------------
# External frozen backbone behind the tokenizer seam.


class StubBackbone(nn.Module):
    """A frozen stand-in for an external backbone: (B, 1, H, W) -> (B, D, H/p, W/p)."""

    def __init__(self, patch: int = 4, d: int = 32, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.patch = patch
        self.conv = nn.Conv2d(1, d, patch, stride=patch)
        with torch.no_grad():
            self.conv.weight.copy_(
                torch.randn(self.conv.weight.shape, generator=g) * 0.1
            )
            self.conv.bias.zero_()
        self.d = d
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.conv(img)


class ExternalTokenizer:
    """Tokenizer seam for a frozen external backbone.

    The backbone sees the context crop on its native pixel grid (asinh values, invalid pixels
    set to 0) and returns a feature grid with stride `backbone.patch`; each feature cell becomes
    a token at the sky position of its centre, carrying the backbone feature in `feat`. Its
    pixel features are left empty so the native pixel embedding contributes nothing.
    `backbone(img (1, 1, h, w)) -> (1, D, h / p, w / p)`; wrappers for RGB backbones repeat
    the channel.
    """

    def __init__(
        self,
        backbone: Callable[[torch.Tensor], torch.Tensor],
        *,
        patch: int,
        d: int,
        device: str = "cpu",
    ):
        self.backbone = backbone
        self.patch = int(patch)
        self.d = int(d)
        self.device = device

    @torch.no_grad()
    def __call__(
        self,
        view: ExposureView,
        centre: np.ndarray,
        half_arcsec: float,
        *,
        token_arcsec: float,
        value_scale: float,
        epoch0: float,
        with_values: bool = True,
        exclude_half: float | None = None,
        values: Any = None,
        **_: Any,
    ) -> TokenSet | None:
        """Backbone features of the crop. With `exclude_half` (block holdout) the block's
        pixels are blanked before the backbone sees the crop, and tokens wholly inside it
        are dropped, so no held-out value reaches the context."""
        if not with_values:
            raise ValueError("external tokenizer is for context crops only")
        c = np.asarray(centre, dtype=np.float64)
        box = view.window_bbox(c, half_arcsec)
        if box is None:
            return None
        y0, y1, x0, x1 = box
        p = self.patch
        y0, x0 = (y0 // p) * p, (x0 // p) * p
        y1, x1 = min(view.H, -(-y1 // p) * p), min(view.W, -(-x1 // p) * p)
        h, w = (y1 - y0) // p * p, (x1 - x0) // p * p
        if h <= 0 or w <= 0:
            return None
        yv, good, vv = view.read_box(y0, y0 + h, x0, x0 + w)
        if exclude_half is not None:
            PY, PX = np.mgrid[y0 : y0 + h, x0 : x0 + w]
            poff = view.pix_to_sky(PY.ravel(), PX.ravel()).reshape(h, w, 2) - c
            good = good & ~np.all(np.abs(poff) <= exclude_half, axis=-1)
        y_ok = np.where(good, yv, 0.0)
        if values is not None:
            uv = values.encode(view, y_ok, np.where(good, vv, 1.0))
        else:
            uv = asinh_value(y_ok, value_scale)
        img = np.where(good, uv, 0.0)
        t = torch.as_tensor(img, dtype=torch.float32, device=self.device)[None, None]
        fm = (
            self.backbone(t)[0]
            .permute(1, 2, 0)
            .reshape(-1, self.d)
            .float()
            .cpu()
            .numpy()
        )
        gh, gw = h // p, w // p
        cy = y0 + (np.arange(gh) * p + 0.5 * (p - 1))
        cx = x0 + (np.arange(gw) * p + 0.5 * (p - 1))
        CY, CX = np.meshgrid(cy, cx, indexing="ij")
        sky = view.pix_to_sky(CY.ravel(), CX.ravel())
        off = sky - c[None, :]
        frac_good = good.reshape(gh, p, gw, p).mean(axis=(1, 3)).ravel()
        keep = np.all(np.abs(off) <= half_arcsec, axis=1) & (frac_good > 0)
        if not np.any(keep):
            return None
        n = int(keep.sum())
        J = view.jacobian_at(c)
        meta = view.meta_vector(
            J, np.stack([CX.ravel(), CY.ravel()], -1), token_arcsec, epoch0
        )
        return TokenSet(
            view=view,
            pix=np.zeros((n, 1, N_PIX_FEATURES), np.float32),
            pix_mask=np.zeros((n, 1), bool),
            pix_off=np.zeros((n, 1, 2), np.float32),
            pix_yx=np.full((n, 1, 2), -1, np.int64),
            pos=off[keep].astype(np.float32),
            meta=meta[keep],
            y=np.zeros((n, 1)),
            var0=np.ones((n, 1)),
            feat=fm[keep].astype(np.float32),
        )


def load_external_backbone(
    name: str, device: str = "cpu"
) -> tuple[Callable[[torch.Tensor], torch.Tensor], int, int]:
    """Load a frozen external backbone by name: `stub`, or a Hugging Face model id.

    Returns (callable on (1, 1, H, W), patch size, feature dimension). Hugging Face ViTs get
    the channel repeated to RGB and their patch-token grid reshaped to (1, D, H/p, W/p). The
    weights are downloaded on the machine that runs it; nothing here is fetched in tests.
    """
    if name == "stub":
        b = StubBackbone().to(device).eval()
        return b, b.patch, b.d
    from transformers import AutoModel  # optional, only for real external runs

    model = AutoModel.from_pretrained(name).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config
    patch = int(getattr(cfg, "patch_size", 16))
    d = int(getattr(cfg, "hidden_size"))
    n_reg = int(getattr(cfg, "num_register_tokens", 0))

    @torch.no_grad()
    def run(img: torch.Tensor) -> torch.Tensor:
        _, _, H, W = img.shape
        out = model(pixel_values=img.repeat(1, 3, 1, 1)).last_hidden_state
        grid = out[:, 1 + n_reg :, :]
        return grid.transpose(1, 2).reshape(1, d, H // patch, W // patch)

    return run, patch, d
