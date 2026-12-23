"""Contracts of the self-supervised track: window batch, sky latent, prediction and task.

Four containers fix the seams between swappable parts:

- an encoder maps the context view of a `WindowBatch` to a `SkyLatent`;
- a head maps a `SkyLatent` and the target queries to a `Prediction` (or a latent target);
- a loss compares a `Prediction` with the target values;
- a `Task` names the target ladder and the objective.

The window batch exposes three views so leakage is structural, not a convention: encoders get
`ContextTokens` (context values allowed), heads get `TargetQueries` (target geometry and
metadata only, never target values) and losses get `TargetValues`. Contracts are written with
the first model and frozen only after a second trunk and a second objective pass unchanged.

Positions are sky offsets in arcsec on the field tangent plane, relative to the window centre.
No absolute sky position is stored in any view.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

# Per-pixel features of a token: asinh value, log inverse variance, pixel offset (x, y) from
# the patch centre in units of the token footprint.
PIX_FEATURES: tuple[str, ...] = ("asinh_value", "log_ivar", "dx", "dy")
# Per-token metadata: band centre and width, pixel scale, pixel Jacobian (4), PSF size,
# detector position (2), epoch offset.
META_FEATURES: tuple[str, ...] = (
    "log_lam_centre",
    "log_lam_width",
    "log_pix_scale",
    "jac_xx",
    "jac_xy",
    "jac_yx",
    "jac_yy",
    "log_psf_r50",
    "det_x",
    "det_y",
    "epoch",
)
N_PIX_FEATURES = len(PIX_FEATURES)
N_META_FEATURES = len(META_FEATURES)

TargetLadder = Literal["T1", "T2", "T3"]
Objective = Literal["completion", "latent"]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@dataclass
class ContextTokens:
    """Context crops of one batch of windows, as tokens. The only input an encoder sees."""

    pix: torch.Tensor  # (B, N, P, F_pix) per-pixel features
    pix_mask: torch.Tensor  # (B, N, P) bool, True = valid pixel inside the window
    meta: torch.Tensor  # (B, N, F_meta)
    inst: torch.Tensor  # (B, N) long instrument id
    pos: torch.Tensor  # (B, N, 2) token centre, arcsec from the window centre
    frame: torch.Tensor  # (B, N) long exposure index inside the window, -1 for padding
    mask: torch.Tensor  # (B, N) bool, True = real token
    # Token features from an external tokenizer (a frozen backbone), when one is used.
    feat: torch.Tensor | None = None  # (B, N, D_ext)

    def validate(self) -> None:
        B, N, P, F = self.pix.shape
        _check(
            F == N_PIX_FEATURES, f"context pix has {F} features, want {N_PIX_FEATURES}"
        )
        _check(tuple(self.pix_mask.shape) == (B, N, P), "context pix_mask shape")
        _check(tuple(self.meta.shape) == (B, N, N_META_FEATURES), "context meta shape")
        _check(tuple(self.inst.shape) == (B, N), "context inst shape")
        _check(tuple(self.pos.shape) == (B, N, 2), "context pos shape")
        _check(tuple(self.frame.shape) == (B, N), "context frame shape")
        _check(tuple(self.mask.shape) == (B, N), "context mask shape")
        _check(
            bool(torch.all(self.frame[~self.mask] < 0)), "padding tokens need frame -1"
        )
        _check(
            bool(torch.all(self.frame[self.mask] >= 0)), "real tokens need frame >= 0"
        )
        _check(
            bool(torch.isfinite(self.pix[self.pix_mask]).all()),
            "non-finite context pixel",
        )
        if self.feat is not None:
            _check(tuple(self.feat.shape[:2]) == (B, N), "context feat shape")
            _check(
                bool(torch.isfinite(self.feat[self.mask]).all()),
                "non-finite context feature",
            )


@dataclass
class TargetQueries:
    """Geometry and metadata of the target pixels. A head sees this and never target values."""

    meta: torch.Tensor  # (B, M, F_meta)
    inst: torch.Tensor  # (B, M) long
    pos: torch.Tensor  # (B, M, 2) patch centre, arcsec from the window centre
    mask: torch.Tensor  # (B, M) bool
    pix_off: (
        torch.Tensor
    )  # (B, M, P, 2) pixel offset from the patch centre, token units
    pix_mask: torch.Tensor  # (B, M, P) bool, pixels to predict
    # (B,) long: the context frame holding the target's own view (block holdout), else -1
    frame: torch.Tensor | None = None
    # (B, 3) float: (s0, b, k) of the target view's value transform (`ssl_values`), data
    # units; None for the original asinh(y / value_scale).
    vparam: torch.Tensor | None = None

    def validate(self) -> None:
        B, M, P, two = self.pix_off.shape
        _check(two == 2, "pix_off last dim must be 2")
        _check(tuple(self.meta.shape) == (B, M, N_META_FEATURES), "query meta shape")
        _check(tuple(self.inst.shape) == (B, M), "query inst shape")
        _check(tuple(self.pos.shape) == (B, M, 2), "query pos shape")
        _check(tuple(self.mask.shape) == (B, M), "query mask shape")
        _check(tuple(self.pix_mask.shape) == (B, M, P), "query pix_mask shape")
        if self.frame is not None:
            _check(tuple(self.frame.shape) == (B,), "query frame shape")
        if self.vparam is not None:
            _check(tuple(self.vparam.shape) == (B, 3), "query vparam shape")
            _check(
                bool(torch.all(self.vparam[:, 0] > 0)), "value anchor s0 must be > 0"
            )
            _check(
                bool(torch.all(self.vparam[:, 1] >= 0)), "Poisson slope b must be >= 0"
            )
            _check(bool(torch.all(self.vparam[:, 2] > 0)), "softening k must be > 0")


@dataclass
class TargetValues:
    """Observed target pixels and the target exposure's variance law. Only losses see this."""

    y: torch.Tensor  # (B, M, P) data units
    var0: torch.Tensor  # (B, M, P) noise variance at the level var0_level
    pix_mask: torch.Tensor  # (B, M, P) bool, pixels scored by the loss
    var0_level: torch.Tensor  # (B,)
    gain_inv: torch.Tensor  # (B,)
    model_err_frac: torch.Tensor  # (B,)
    var0_photon: torch.Tensor  # (B,)
    # Per-pixel features of the target with values, for a target encoder only (latent objective).
    pix: torch.Tensor | None = None  # (B, M, P, F_pix)

    def validate(self) -> None:
        B, M, P = self.y.shape
        for name in ("var0", "pix_mask"):
            _check(
                tuple(getattr(self, name).shape) == (B, M, P), f"target {name} shape"
            )
        for name in ("var0_level", "gain_inv", "model_err_frac", "var0_photon"):
            _check(tuple(getattr(self, name).shape) == (B,), f"target {name} shape")
        _check(bool(torch.all(self.var0[self.pix_mask] > 0)), "target var0 must be > 0")
        if self.pix is not None:
            _check(tuple(self.pix.shape[:3]) == (B, M, P), "target pix shape")


@dataclass
class WindowBatch:
    """One batch of sky windows: context tokens, target queries, target values, provenance."""

    context: ContextTokens
    queries: TargetQueries
    targets: TargetValues
    window_arcsec: float
    token_arcsec: float
    value_scale: float  # the dataset constant s_ref of the asinh transform (data units)
    # (B, M, P, 2) detector (iy, ix) of each target pixel, -1 where not a pixel; writer only.
    tgt_pix_yx: torch.Tensor | None = None
    provenance: list[dict[str, Any]] = field(default_factory=list)

    def validate(self) -> None:
        self.context.validate()
        self.queries.validate()
        self.targets.validate()
        _check(
            self.context.pix.shape[0]
            == self.queries.pix_off.shape[0]
            == self.targets.y.shape[0],
            "batch size differs between views",
        )
        _check(
            bool(torch.all(~self.targets.pix_mask | self.queries.pix_mask)),
            "a scored pixel must be a queried pixel",
        )

    def to(self, device: torch.device | str) -> WindowBatch:
        def mv(obj: Any) -> Any:
            if obj is None:
                return None
            kw = {}
            for k, v in vars(obj).items():
                kw[k] = v.to(device) if isinstance(v, torch.Tensor) else v
            return type(obj)(**kw)

        return WindowBatch(
            context=mv(self.context),
            queries=mv(self.queries),
            targets=mv(self.targets),
            window_arcsec=self.window_arcsec,
            token_arcsec=self.token_arcsec,
            value_scale=self.value_scale,
            tgt_pix_yx=None if self.tgt_pix_yx is None else self.tgt_pix_yx.to(device),
            provenance=self.provenance,
        )


@dataclass
class SkyLatent:
    """Items each with a sky position, a scale and a feature vector: the common currency."""

    feat: torch.Tensor  # (B, L, D)
    pos: torch.Tensor  # (B, L, 2) arcsec from the window centre
    scale: torch.Tensor  # (B, L) arcsec
    mask: torch.Tensor  # (B, L) bool
    # Token-level states of the encoder, for dense objectives (optional).
    tokens: torch.Tensor | None = None  # (B, N, D)
    token_mask: torch.Tensor | None = None  # (B, N)
    # Hidden token states of several layers, for deep targets (optional, list of (B, N, D)).
    token_layers: list[torch.Tensor] | None = None

    def validate(self) -> None:
        B, L, _ = self.feat.shape
        _check(tuple(self.pos.shape) == (B, L, 2), "latent pos shape")
        _check(tuple(self.scale.shape) == (B, L), "latent scale shape")
        _check(tuple(self.mask.shape) == (B, L), "latent mask shape")
        _check(bool(torch.isfinite(self.feat).all()), "non-finite latent feature")


@dataclass
class Prediction:
    """A predictive distribution at the queried target pixels, in their data units."""

    mean: torch.Tensor  # (B, M, P)
    var_model: (
        torch.Tensor
    )  # (B, M, P) the model's own variance, added to the noise law
    samples: torch.Tensor | None = None  # (S, B, M, P) for sampling heads (optional)

    def validate(self, queries: TargetQueries) -> None:
        _check(self.mean.shape == queries.pix_mask.shape, "prediction mean shape")
        _check(self.var_model.shape == queries.pix_mask.shape, "prediction var shape")
        m = queries.pix_mask
        _check(bool(torch.isfinite(self.mean[m]).all()), "non-finite predicted mean")
        _check(bool((self.var_model[m] >= 0).all()), "negative model variance")


@dataclass(frozen=True)
class Task:
    """Which crop is the target, which objective trains the encoder."""

    ladder: TargetLadder = "T1"
    objective: Objective = "completion"
    # Pixels closer than this to the window edge are not scored, matching prediction tiles.
    loss_margin_arcsec: float = 0.4
    # "unit": the target exposure's unit is absent from the context (exposures, or a held-out
    # band of coadds with ladder T2). "block": the target's own view is also context, with a
    # square block of half-side `block_half_arcsec` held out plus a guard ring wider than the
    # noise correlation of the product (coadds: resampling kernel), so target noise stays
    # independent of every context pixel.
    holdout: Literal["unit", "block"] = "unit"
    block_half_arcsec: float = 0.5
    block_guard_arcsec: float = 0.0

    def __post_init__(self) -> None:
        _check(self.ladder in ("T1", "T2", "T3"), f"unknown ladder {self.ladder}")
        _check(self.holdout in ("unit", "block"), f"unknown holdout {self.holdout}")
        _check(
            self.block_half_arcsec > 0 and self.block_guard_arcsec >= 0, "block sizes"
        )
        _check(
            self.objective in ("completion", "latent"),
            f"unknown objective {self.objective}",
        )
        _check(self.loss_margin_arcsec >= 0.0, "loss margin must be >= 0")
