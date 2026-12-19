"""Phase 2 predictive foveated video codec: config / state / output and the 5 models.

Models (all share :meth:`forward`'s signature and return a :class:`CodecOutput`):

* ``P`` :class:`PeripheralPriorCodec` - peripheral prior only (no observations, no history).
* ``C`` :class:`LastObsCopyCodec` - prior + unaligned last-observation cache (hard copy).
* ``W`` :class:`MotionAlignedCopyCodec` - prior + motion-aligned cache + analytic gate.
* ``M`` :class:`MemorylessSpatialCodec` - matched-size memoryless spatial fusion decoder.
* ``R`` :class:`PredictiveFoveatedCodec` - recurrent predictive codec (separate observation
  cache ``A_t`` and inferred latent state ``H_t``).

Tensor layout: token grid ``H_m = 2 * grid_h``, ``W_m = 2 * grid_w``; streams ``S`` (stream 0
= final merged visual representation, 1..3 = DeepStack levels). See :mod:`.alignment`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .alignment import (
    SIDE,
    AlignmentInfo,
    align_hidden_state,
    align_observation_cache,
    compute_correspondence,
    gather_tokens,
    identity_alignment,
    region_mask_to_token_grid,
)

__all__ = [
    "CodecConfig",
    "CodecOutput",
    "CodecState",
    "LastObsCopyCodec",
    "MemorylessSpatialCodec",
    "MotionAlignedCopyCodec",
    "PeripheralPriorCodec",
    "PredictiveFoveatedCodec",
    "CODEC_KINDS",
    "budgeted_init_mask",
    "build_codec",
    "count_parameters",
]

NUM_GATE_FEATURES = 10


# =========================================================================== dataclasses
@dataclass
class CodecConfig:
    vis_dim: int = 2560
    periph_dim: int = 384
    num_streams: int = 4
    grid_h: int = 8
    grid_w: int = 8
    native_size: int = 512
    hidden_dim: int = 256
    obs_proj_dim: int = 96
    num_spatial_layers: int = 2
    num_heads: int = 4
    mlp_ratio: float = 2.0
    cache_mode: str = "raw"  # "raw" | "innovation" (A caches E_s = Y_s - P_s)
    search_radius: int = 2
    cut_threshold: float = 0.45
    dropout: float = 0.0
    identity_bonus: float = 0.03
    default_dt_sec: float = 0.5  # used for t > 0 when dt_sec is not given
    match_blocks: int = 1  # extra MLP blocks in M (parameter matching with R)

    def __post_init__(self) -> None:
        if self.grid_h <= 0 or self.grid_w <= 0:
            raise ValueError("grid_h / grid_w must be positive")
        if self.cache_mode not in ("raw", "innovation"):
            raise ValueError(f"cache_mode must be 'raw' or 'innovation', got {self.cache_mode!r}")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

    @property
    def tok_h(self) -> int:
        return self.grid_h * SIDE

    @property
    def tok_w(self) -> int:
        return self.grid_w * SIDE


@dataclass
class CodecState:
    hidden: Tensor  # [B, H_m, W_m, D_h]  compact recurrent predictive state H_t
    obs_cache: Tensor  # [B, S, H_m, W_m, D_vis]  observation / innovation cache A_t
    obs_valid: Tensor  # [B, H_m, W_m] bool  V_t
    obs_age: Tensor  # [B, H_m, W_m] float  tau_t (frames since last real observation)
    obs_conf: Tensor  # [B, H_m, W_m] float  C_t in [0, 1]
    prev_periph: Tensor | None = None  # [B, H_m, W_m, D_p]

    def detach(self) -> "CodecState":
        return CodecState(**{f.name: (None if getattr(self, f.name) is None else getattr(self, f.name).detach())
                             for f in fields(self)})

    def index_batch(self, perm: Tensor) -> "CodecState":
        """Reorder the batch dimension (used by the ``swap_history`` intervention)."""
        return CodecState(**{f.name: (None if getattr(self, f.name) is None
                                      else getattr(self, f.name).index_select(0, perm.to(getattr(self, f.name).device)))
                             for f in fields(self)})


@dataclass
class CodecOutput:
    reconstructed: Tensor  # [B, T, S, H_m, W_m, D_vis]
    prior_pred: Tensor  # [B, T, S, H_m, W_m, D_vis]  (before incorporating Y_t)
    past_only_pred: Tensor | None  # [B, T, H_m, W_m, D_h]
    gate: Tensor  # [B, T, S, H_m, W_m]
    confidence: Tensor  # [B, T, H_m, W_m]
    state: CodecState
    aux: dict[str, Any] = field(default_factory=dict)

    def observed_tokens(self, obs_mask_grid: Tensor) -> Tensor:
        """Stage-1A output: reconstructed tokens on observed slots -> ``[N_obs, S, D_vis]``."""
        rec = self.reconstructed.movedim(2, -2)  # [B, T, H, W, S, D]
        return rec[obs_mask_grid.bool()]


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


# =========================================================================== building blocks
class StreamHeads(nn.Module):
    """``S`` linear heads ``in_dim -> out_dim``: ``[..., H, W, in] -> [..., S, H, W, out]``."""

    def __init__(self, in_dim: int, out_dim: int, num_streams: int, *, bias: bool = True, zero_init: bool = False):
        super().__init__()
        self.num_streams, self.out_dim = num_streams, out_dim
        self.proj = nn.Linear(in_dim, num_streams * out_dim, bias=bias)
        if zero_init:
            nn.init.zeros_(self.proj.weight)
            if self.proj.bias is not None:
                nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        y = self.proj(x).unflatten(-1, (self.num_streams, self.out_dim))  # [..., H, W, S, out]
        return y.movedim(-2, -4)


class ObsEncoder(nn.Module):
    """Per-stream ``D_vis -> proj_dim`` projections: ``[..., S, H, W, D] -> [..., H, W, S * proj]``."""

    def __init__(self, vis_dim: int, proj_dim: int, num_streams: int):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(vis_dim, proj_dim) for _ in range(num_streams)])

    def forward(self, y: Tensor) -> Tensor:
        s_dim = y.dim() - 4
        return torch.cat([p(y.select(s_dim, s)) for s, p in enumerate(self.proj)], dim=-1)


class PeriphAdapter(nn.Sequential):
    def __init__(self, periph_dim: int, width: int):
        super().__init__(nn.Linear(periph_dim, width), nn.GELU(), nn.Linear(width, width))


class MLPBlock(nn.Module):
    """Pre-norm residual MLP block."""

    def __init__(self, dim: int, mlp_ratio: float, dropout: float = 0.0):
        super().__init__()
        hid = int(round(dim * mlp_ratio))
        self.norm = nn.LayerNorm(dim)
        self.fc1, self.fc2 = nn.Linear(dim, hid), nn.Linear(hid, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.norm(x)))))


class SpatialBlock(nn.Module):
    """Pre-norm Transformer block over the ``H_m * W_m`` tokens of one frame."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = MLPBlock(dim, mlp_ratio, dropout)
        self.dropout = dropout

    def forward(self, x: Tensor, key_mask: Tensor | None = None) -> Tensor:
        N, L, D = x.shape
        h = self.num_heads
        q, k, v = self.qkv(self.norm(x)).view(N, L, 3, h, D // h).permute(2, 0, 3, 1, 4)
        attn_mask = None if key_mask is None else key_mask.view(N, 1, 1, L)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(o.transpose(1, 2).reshape(N, L, D))
        return self.mlp(x)


def sincos_pos_2d(H: int, W: int, dim: int) -> Tensor:
    """Fixed 2D sin/cos positional embedding ``[H, W, dim]`` (half rows, half columns)."""
    if dim % 4 != 0:
        raise ValueError("dim must be divisible by 4 for 2D sin/cos embeddings")
    q = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(q, dtype=torch.float64) / q))
    ys = torch.arange(H, dtype=torch.float64)[:, None] * omega[None]
    xs = torch.arange(W, dtype=torch.float64)[:, None] * omega[None]
    ey = torch.cat([ys.sin(), ys.cos()], -1)[:, None, :].expand(H, W, 2 * q)
    ex = torch.cat([xs.sin(), xs.cos()], -1)[None, :, :].expand(H, W, 2 * q)
    return torch.cat([ey, ex], -1).float()


def _key_mask(valid: Tensor) -> Tensor:
    """``[N, L]`` bool -> attention key mask that never leaves a query without keys."""
    any_valid = valid.any(dim=-1, keepdim=True)
    return valid | ~any_valid


# =========================================================================== input handling
@dataclass
class _Inputs:
    periph: Tensor  # [B, T, H, W, Dp]
    sparse: Tensor | None  # [B, T, S, H, W, Dv]
    obs_mask: Tensor  # [B, T, H, W] bool
    shifts: Tensor | None  # [B, T, 2]
    sobel: Tensor  # [B, T, H, W] float
    dt: Tensor  # [B, T] float
    valid: Tensor  # [B, H, W] bool
    B: int
    T: int


def _to_token_grid(x: Tensor, B: int, T: int, cfg: CodecConfig) -> Tensor:
    """Accept ``[B, T, R]`` region values or ``[B, T, H_m, W_m]`` token values."""
    if x.dim() == 3 and x.shape[-1] == cfg.grid_h * cfg.grid_w:
        return region_mask_to_token_grid(x, cfg.grid_h, cfg.grid_w)
    return x.reshape(B, T, cfg.tok_h, cfg.tok_w)


class _CodecBase(nn.Module):
    kind: str = "?"

    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.cfg = cfg

    @property
    def _dtype(self) -> torch.dtype:
        for p in self.parameters():
            return p.dtype
        return torch.float32

    def _prepare(self, periph, sparse_grid, obs_mask_grid, shifts_px, sobel_grid, dt_sec, valid_grid) -> _Inputs:
        cfg = self.cfg
        if periph.dim() != 5 or periph.shape[2:4] != (cfg.tok_h, cfg.tok_w):
            raise ValueError(f"periph must be [B, T, {cfg.tok_h}, {cfg.tok_w}, D_p], got {tuple(periph.shape)}")
        B, T = periph.shape[:2]
        dtype = self._dtype
        device = periph.device
        periph = periph.to(dtype)
        obs = _to_token_grid(obs_mask_grid.to(device), B, T, cfg).bool()
        if sparse_grid is not None:
            exp = (B, T, cfg.num_streams, cfg.tok_h, cfg.tok_w, cfg.vis_dim)
            if tuple(sparse_grid.shape) != exp:
                raise ValueError(f"sparse_grid must be {exp}, got {tuple(sparse_grid.shape)}")
            sparse_grid = sparse_grid.to(dtype)
        else:
            obs = torch.zeros_like(obs)
        if valid_grid is None:
            valid = torch.ones(B, cfg.tok_h, cfg.tok_w, dtype=torch.bool, device=device)
        else:
            v = valid_grid.to(device).bool()
            if v.shape[-1] == cfg.grid_h * cfg.grid_w and v.dim() <= 2:
                v = region_mask_to_token_grid(v, cfg.grid_h, cfg.grid_w)
            valid = v.expand(B, cfg.tok_h, cfg.tok_w) if v.dim() == 2 else v
        if sobel_grid is None:
            sobel = torch.zeros(B, T, cfg.tok_h, cfg.tok_w, dtype=dtype, device=device)
        else:
            sobel = _to_token_grid(sobel_grid.to(device=device, dtype=dtype), B, T, cfg)
        if dt_sec is None:
            dt = torch.full((B, T), float(cfg.default_dt_sec), dtype=dtype, device=device)
            dt[:, 0] = 0.0
        else:
            dt = dt_sec.to(device=device, dtype=dtype).reshape(B, T)
        if shifts_px is not None:
            shifts_px = shifts_px.to(device=device, dtype=torch.float32).reshape(B, T, 2)
        return _Inputs(periph, sparse_grid, obs, shifts_px, sobel, dt, valid, B, T)

    def init_state(self, B: int, device: torch.device, dtype: torch.dtype | None = None,
                   hidden_dim: int | None = None) -> CodecState:
        cfg = self.cfg
        dtype = dtype or self._dtype
        H, W = cfg.tok_h, cfg.tok_w
        return CodecState(
            hidden=torch.zeros(B, H, W, hidden_dim or cfg.hidden_dim, device=device, dtype=dtype),
            obs_cache=torch.zeros(B, cfg.num_streams, H, W, cfg.vis_dim, device=device, dtype=dtype),
            obs_valid=torch.zeros(B, H, W, dtype=torch.bool, device=device),
            obs_age=torch.zeros(B, H, W, device=device, dtype=dtype),
            obs_conf=torch.zeros(B, H, W, device=device, dtype=dtype),
            prev_periph=None,
        )

    def _correspond(self, prev: Tensor | None, cur: Tensor, shifts: Tensor | None, valid: Tensor) -> AlignmentInfo:
        B, H, W, _ = cur.shape
        if prev is None:
            return identity_alignment(B, H, W, cur.device, cur.dtype)
        return compute_correspondence(
            prev, cur, shifts, native_size=self.cfg.native_size, search_radius=self.cfg.search_radius,
            identity_bonus=self.cfg.identity_bonus, cut_threshold=self.cfg.cut_threshold, valid=valid,
        )


# =========================================================================== memoryless models
class PeripheralPriorCodec(_CodecBase):
    """``P``: ``D_p -> hidden -> S x D_vis`` (shared bottleneck + per-stream linear heads)."""

    kind = "p"

    def __init__(self, cfg: CodecConfig):
        super().__init__(cfg)
        self.adapter = PeriphAdapter(cfg.periph_dim, cfg.hidden_dim)
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.heads = StreamHeads(cfg.hidden_dim, cfg.vis_dim, cfg.num_streams)

    def encode(self, periph: Tensor) -> Tensor:
        return self.adapter(periph.to(self._dtype))

    def prior_streams(self, periph: Tensor) -> Tensor:
        """``[..., H, W, D_p] -> [..., S, H, W, D_vis]``."""
        return self.heads(self.norm(self.encode(periph)))

    def forward(self, periph, sparse_grid, obs_mask_grid, *, shifts_px=None, sobel_grid=None, dt_sec=None,
                valid_grid=None, tbptt_steps=None, interventions=None, state=None) -> CodecOutput:
        inp = self._prepare(periph, sparse_grid, obs_mask_grid, shifts_px, sobel_grid, dt_sec, valid_grid)
        prior = self.prior_streams(inp.periph)
        B, T = inp.B, inp.T
        z = prior.new_zeros(B, T, self.cfg.num_streams, self.cfg.tok_h, self.cfg.tok_w)
        st = state if state is not None else self.init_state(B, periph.device)
        st = replace(st, prev_periph=inp.periph[:, -1].detach())
        return CodecOutput(prior, prior, None, z, z[:, :, 0], st, {"model": self.kind})


class MemorylessSpatialCodec(_CodecBase):
    """``M``: memoryless spatial fusion of the current sparse observation and periphery.

    Observed slots are an identity-initialised residual repair ``Y_t + W_obs_up(u)``
    (``W_obs_up`` zero-initialised -> bit-exact copy of ``Y_t`` at init)."""

    kind = "m"

    def __init__(self, cfg: CodecConfig):
        super().__init__(cfg)
        h, S = cfg.hidden_dim, cfg.num_streams
        self.obs_enc = ObsEncoder(cfg.vis_dim, cfg.obs_proj_dim, S)
        self.adapter = PeriphAdapter(cfg.periph_dim, h)
        self.mask_emb = nn.Embedding(3, h)  # 0 unobserved, 1 observed, 2 padding
        self.fuse = nn.Linear(S * cfg.obs_proj_dim + h, h)
        self.register_buffer("pos", sincos_pos_2d(cfg.tok_h, cfg.tok_w, h), persistent=False)
        self.blocks = nn.ModuleList(SpatialBlock(h, cfg.num_heads, cfg.mlp_ratio, cfg.dropout)
                                    for _ in range(cfg.num_spatial_layers))
        self.match = nn.ModuleList(MLPBlock(h, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.match_blocks))
        self.out_norm = nn.LayerNorm(h)
        self.prior_norm = nn.LayerNorm(h)
        self.out_heads = StreamHeads(h, cfg.vis_dim, S)
        self.obs_up = StreamHeads(h, cfg.vis_dim, S, zero_init=True)

    def forward(self, periph, sparse_grid, obs_mask_grid, *, shifts_px=None, sobel_grid=None, dt_sec=None,
                valid_grid=None, tbptt_steps=None, interventions=None, state=None) -> CodecOutput:
        cfg = self.cfg
        inp = self._prepare(periph, sparse_grid, obs_mask_grid, shifts_px, sobel_grid, dt_sec, valid_grid)
        B, T, H, W, h = inp.B, inp.T, cfg.tok_h, cfg.tok_w, cfg.hidden_dim
        M = inp.obs_mask
        feat = self.adapter(inp.periph)  # [B, T, H, W, h]
        if inp.sparse is not None:
            obs = self.obs_enc(inp.sparse) * M[..., None].to(feat.dtype)
        else:
            obs = feat.new_zeros(B, T, H, W, cfg.num_streams * cfg.obs_proj_dim)
        valid_bt = inp.valid[:, None].expand(B, T, H, W)
        mid = torch.where(valid_bt, M.long(), torch.full_like(M, 2, dtype=torch.long))
        x = self.fuse(torch.cat([obs, feat], -1)) + self.mask_emb(mid) + self.pos
        x = x.reshape(B * T, H * W, h)
        km = _key_mask(valid_bt.reshape(B * T, H * W))
        for blk in self.blocks:
            x = blk(x, km)
        for blk in self.match:
            x = blk(x)
        u = self.out_norm(x).view(B, T, H, W, h)
        pred = self.out_heads(u)  # [B, T, S, H, W, Dv]
        prior = self.out_heads(self.prior_norm(feat))
        if inp.sparse is not None:
            obs_out = (inp.sparse.to(pred.dtype) + self.obs_up(u).to(pred.dtype))
            rec = torch.where(M[:, :, None, :, :, None], obs_out, pred)
        else:
            rec = pred
        z = rec.new_zeros(B, T, cfg.num_streams, H, W)
        st = state if state is not None else self.init_state(B, periph.device)
        st = replace(st, prev_periph=inp.periph[:, -1].detach())
        return CodecOutput(rec, prior, None, z, z[:, :, 0], st, {"model": self.kind})


# =========================================================================== recurrent base
class _RecurrentCodec(_CodecBase):
    """Frame loop shared by C / W / R: interventions, TBPTT and output stacking."""

    def _precompute(self, inp: _Inputs) -> dict[str, Any]:
        raise NotImplementedError

    def _step(self, state: CodecState, t: int, inp: _Inputs, ctx: dict[str, Any], iv: dict[str, Any]):
        raise NotImplementedError

    def _oracle_cache(self, oracle: Tensor, t_prev: int, ctx: dict[str, Any]) -> Tensor:
        return oracle[:, t_prev].to(self._dtype)

    def forward(self, periph, sparse_grid, obs_mask_grid, *, shifts_px=None, sobel_grid=None, dt_sec=None,
                valid_grid=None, tbptt_steps=None, interventions=None, state=None) -> CodecOutput:
        inp = self._prepare(periph, sparse_grid, obs_mask_grid, shifts_px, sobel_grid, dt_sec, valid_grid)
        B, T = inp.B, inp.T
        iv = dict(interventions or {})
        ctx = self._precompute(inp)
        ctx["shuffled"] = False
        order = list(range(T))
        if iv.get("shuffle_history"):
            g = torch.Generator().manual_seed(int(iv.get("shuffle_seed", 0)))
            order = torch.randperm(T, generator=g).tolist()
            if T > 1 and order == list(range(T)):
                order = order[1:] + order[:1]
            ctx["shuffled"] = True  # relative shifts are meaningless across permuted frames
        perm = None
        sw = iv.get("swap_history")
        if isinstance(sw, Tensor):
            perm = sw.long()
        elif sw:
            perm = torch.roll(torch.arange(B), 1)
        oracle = iv.get("oracle_prev_streams")

        work_dtype = ctx["P"].dtype if "P" in ctx else self._dtype
        st = state if state is not None else self.init_state(B, inp.periph.device, dtype=work_dtype)
        outs: list[dict[str, Tensor] | None] = [None] * T
        for i, t in enumerate(order):
            if i > 0 or state is not None:
                if perm is not None:
                    st = st.index_batch(perm)
                if oracle is not None and i > 0:
                    st = replace(
                        st,
                        obs_cache=self._oracle_cache(oracle, order[i - 1], ctx),
                        obs_valid=inp.valid.clone(),
                        obs_age=torch.zeros_like(st.obs_age),
                        obs_conf=torch.ones_like(st.obs_conf),
                    )
            if iv.get("zero_history"):
                st = replace(st, hidden=torch.zeros_like(st.hidden), obs_valid=torch.zeros_like(st.obs_valid),
                             obs_conf=torch.zeros_like(st.obs_conf))
            if iv.get("disable_hidden"):
                st = replace(st, hidden=torch.zeros_like(st.hidden))
            if iv.get("disable_cache"):
                st = replace(st, obs_valid=torch.zeros_like(st.obs_valid))
            st, so = self._step(st, t, inp, ctx, iv)
            outs[t] = so
            if tbptt_steps and (i + 1) % int(tbptt_steps) == 0:
                st = st.detach()

        def stack(key: str) -> Tensor:
            return torch.stack([o[key] for o in outs], dim=1)

        is_cut = stack("is_cut")
        ident = stack("chose_identity")
        vb = inp.valid[:, None]
        n_valid = vb.expand_as(ident).sum().clamp_min(1)
        aux = {
            "model": self.kind,
            "is_cut": is_cut,
            "num_cuts": int(is_cut.sum()),
            "frac_identity": float((ident & vb).sum() / n_valid),
            "frac_motion": float((~ident & vb).sum() / n_valid),
            "order": order,
        }
        past = None
        if "past" in outs[0]:
            past = stack("past")
            aux["hidden_post"] = stack("hidden_post")
        return CodecOutput(
            reconstructed=stack("rec"),
            prior_pred=stack("prior"),
            past_only_pred=past,
            gate=stack("gate"),
            confidence=stack("conf"),
            state=st,
            aux=aux,
        )


# =========================================================================== C / W baselines
class LastObsCopyCodec(_RecurrentCodec):
    """``C``: hard copy of the unaligned last observation where ``V_t``, peripheral prior
    elsewhere; the cache is reset on detected cuts."""

    kind = "c"
    aligned = False

    def __init__(self, cfg: CodecConfig, prior: PeripheralPriorCodec | None = None, freeze_prior: bool = False):
        super().__init__(cfg)
        self.prior = prior if prior is not None else PeripheralPriorCodec(cfg)
        if freeze_prior:
            for p in self.prior.parameters():
                p.requires_grad_(False)

    def init_state(self, B, device, dtype=None, hidden_dim=None) -> CodecState:
        return super().init_state(B, device, dtype, hidden_dim=1)

    def _precompute(self, inp: _Inputs) -> dict[str, Any]:
        return {"P": self.prior.prior_streams(inp.periph)}

    def _gate(self, V: Tensor, align: AlignmentInfo, age: Tensor) -> Tensor:
        return V.to(age.dtype)

    def _step(self, st, t, inp, ctx, iv):
        S = self.cfg.num_streams
        cur = inp.periph[:, t]
        shifts = None if (ctx["shuffled"] or inp.shifts is None) else inp.shifts[:, t]
        align = self._correspond(st.prev_periph, cur, shifts, inp.valid)
        no_align = (not self.aligned) or bool(iv.get("disable_alignment"))
        A, V, age = align_observation_cache(st.obs_cache, st.obs_valid, st.obs_age, align, disable_alignment=no_align)
        V = V & inp.valid
        P = ctx["P"][:, t]
        A = A.to(P.dtype)
        g = self._gate(V, align, age) * V.to(age.dtype)
        g = torch.where(align.is_cut.view(-1, 1, 1), torch.zeros_like(g), g)
        gx = g.to(P.dtype)[:, None, :, :, None]
        prior = gx * A + (1.0 - gx) * P
        M = inp.obs_mask[:, t]
        Mx = M[:, None, :, :, None]
        if inp.sparse is not None:
            Y = inp.sparse[:, t].to(P.dtype)
            rec = torch.where(Mx, Y, prior)
            A_new = torch.where(Mx, Y, A)
        else:
            rec, A_new = prior, A
        st = CodecState(
            hidden=st.hidden,
            obs_cache=A_new,
            obs_valid=M | V,
            obs_age=torch.where(M, torch.zeros_like(age), age),
            obs_conf=torch.where(M, torch.ones_like(g), g),
            prev_periph=cur,
        )
        so = {
            "rec": rec, "prior": prior, "gate": g[:, None].expand(-1, S, -1, -1), "conf": g,
            "is_cut": align.is_cut, "chose_identity": align.chose_identity,
        }
        return st, so


class MotionAlignedCopyCodec(LastObsCopyCodec):
    """``W``: motion-aligned cache with analytic gate
    ``g = V * sigmoid(8 (best_sim - 0.75)) * exp(-0.1 age)`` (zero on cuts)."""

    kind = "w"
    aligned = True

    def _gate(self, V: Tensor, align: AlignmentInfo, age: Tensor) -> Tensor:
        return torch.sigmoid(8.0 * (align.best_sim.to(age.dtype) - 0.75)) * torch.exp(-0.1 * age)


# =========================================================================== R
class PredictiveFoveatedCodec(_RecurrentCodec):
    """``R``: recurrent predictive foveated codec.

    Separates the high-res observation cache ``A_t`` (written strictly where ``M_t``) from the
    compact inferred latent ``H_t``. See the module docstring of the Phase 2 spec for the
    per-step flow; all residual paths are zero-initialised so the model starts as an exact
    copier on observed slots and a gated cache/prior blend elsewhere.
    """

    kind = "r"

    def __init__(self, cfg: CodecConfig):
        super().__init__(cfg)
        h, S = cfg.hidden_dim, cfg.num_streams
        self.innovation = cfg.cache_mode == "innovation"
        # peripheral prior
        self.periph_adapter = PeriphAdapter(cfg.periph_dim, h)
        self.prior_norm = nn.LayerNorm(h)
        self.prior_heads = StreamHeads(h, cfg.vis_dim, S)
        # auxiliary past-only predictor (H_{t-1} aligned, log1p dt) -> delta
        self.past_pred = nn.Sequential(nn.LayerNorm(h + 1), nn.Linear(h + 1, h), nn.GELU(), nn.Linear(h, h))
        # gate / confidence MLP
        nf = NUM_GATE_FEATURES
        self.gate_mlp = nn.Sequential(nn.Linear(nf, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, S + 1))
        # observation fusion
        self.obs_enc = ObsEncoder(cfg.vis_dim, cfg.obs_proj_dim, S)
        self.mask_emb = nn.Embedding(3, h)
        self.fuse = nn.Linear(S * cfg.obs_proj_dim + 2 * h + nf + S, h)
        self.register_buffer("pos", sincos_pos_2d(cfg.tok_h, cfg.tok_w, h), persistent=False)
        self.blocks = nn.ModuleList(SpatialBlock(h, cfg.num_heads, cfg.mlp_ratio, cfg.dropout)
                                    for _ in range(cfg.num_spatial_layers))
        self.post_norm = nn.LayerNorm(h)
        self.upd_gate = nn.Linear(2 * h, h)
        self.upd_cand = nn.Linear(h, h)
        # zero-initialised residual decoders (shared S x (h -> D_vis) heads, per-path adapters)
        self.prior_adapter = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h))
        self.obs_adapter = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h))
        self.miss_adapter = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h))
        self.res_heads = StreamHeads(h, cfg.vis_dim, S, bias=False, zero_init=True)

    # W_obs_up / W_miss_up / delta_prior_up of the spec
    def delta_prior_up(self, h_minus: Tensor) -> Tensor:
        return self.res_heads(self.prior_adapter(h_minus))

    def _precompute(self, inp: _Inputs) -> dict[str, Any]:
        feat = self.periph_adapter(inp.periph)
        return {"P_feat": feat, "P": self.prior_heads(self.prior_norm(feat))}

    def _oracle_cache(self, oracle: Tensor, t_prev: int, ctx: dict[str, Any]) -> Tensor:
        o = oracle[:, t_prev].to(ctx["P"].dtype)
        return o - ctx["P"][:, t_prev].detach() if self.innovation else o

    def _step(self, st, t, inp, ctx, iv):
        cfg = self.cfg
        S, h = cfg.num_streams, cfg.hidden_dim
        B, H, W = inp.B, cfg.tok_h, cfg.tok_w
        cur = inp.periph[:, t]
        shifts = None if (ctx["shuffled"] or inp.shifts is None) else inp.shifts[:, t]
        no_align = bool(iv.get("disable_alignment"))
        # 1. motion-align previous state
        align = self._correspond(st.prev_periph, cur, shifts, inp.valid)
        A, V, age = align_observation_cache(st.obs_cache, st.obs_valid, st.obs_age, align, disable_alignment=no_align)
        H_al = align_hidden_state(st.hidden, align, shifts, native_size=cfg.native_size, disable_alignment=no_align)
        V = V & inp.valid
        # 2. peripheral prior
        P_feat, P = ctx["P_feat"][:, t], ctx["P"][:, t]
        A = A.to(P.dtype)
        H_al = H_al.to(P_feat.dtype)
        dtype = H_al.dtype
        # 3. past-only prediction
        ldt = torch.log1p(inp.dt[:, t].clamp_min(0.0)).to(dtype).view(B, 1, 1, 1).expand(B, H, W, 1)
        H_minus = H_al + self.past_pred(torch.cat([H_al, ldt], -1)).to(dtype)
        # 4. gate / confidence
        cut_map = align.is_cut.view(B, 1, 1).expand(B, H, W).to(dtype)
        gfeat = torch.stack([
            align.best_sim.to(dtype), align.sim_margin.to(dtype), align.fb_consistent.to(dtype),
            align.global_agree.to(dtype), inp.sobel[:, t].to(dtype), align.delta_z.to(dtype),
            torch.log1p(age.clamp_min(0.0)).to(dtype), ldt[..., 0], cut_map, V.to(dtype),
        ], dim=-1)
        gl = self.gate_mlp(gfeat).to(dtype)
        allow = (V & ~align.is_cut.view(B, 1, 1)).to(dtype)
        g = torch.sigmoid(gl[..., :S]) * allow[..., None]  # [B, H, W, S]
        conf = torch.sigmoid(gl[..., S]) * allow
        g_s = g.permute(0, 3, 1, 2)  # [B, S, H, W]
        gx = g_s.to(P.dtype)[..., None]
        # 5. prior prediction
        d_prior = self.delta_prior_up(H_minus).to(P.dtype)
        if self.innovation:
            prior = P + gx * A + d_prior
        else:
            prior = gx * A + (1.0 - gx) * P + d_prior
        # 6. incorporate current observation -> H_t
        M = inp.obs_mask[:, t]
        Mx = M[:, None, :, :, None]
        Y = inp.sparse[:, t].to(P.dtype) if inp.sparse is not None else None
        if Y is not None:
            obs_feat = self.obs_enc(Y).to(dtype) * M[..., None].to(dtype)
        else:
            obs_feat = H_al.new_zeros(B, H, W, S * cfg.obs_proj_dim)
        mid = torch.where(inp.valid, M.long(), torch.full_like(M, 2, dtype=torch.long))
        x = self.fuse(torch.cat([obs_feat, H_minus, P_feat, gfeat, g], -1)) + self.mask_emb(mid) + self.pos.to(dtype)
        x = x.reshape(B, H * W, h)
        km = _key_mask(inp.valid.reshape(B, H * W))
        for blk in self.blocks:
            x = blk(x, km)
        u = self.post_norm(x).view(B, H, W, h).to(dtype)
        z = torch.sigmoid(self.upd_gate(torch.cat([u, H_minus], -1))).to(dtype)
        H_t = H_minus + z * (torch.tanh(self.upd_cand(u)).to(dtype) - H_minus)
        # 7. reconstruction (observed: Y + W_obs_up(H_t); missing: prior + W_miss_up(H_t))
        res_in = torch.where(M[..., None], self.obs_adapter(H_t).to(dtype), self.miss_adapter(H_t).to(dtype))
        res = self.res_heads(res_in).to(P.dtype)
        if Y is not None:
            rec = torch.where(Mx, Y + res, prior + res)
            # 8. cache update strictly on observed slots
            new_entry = (Y - P.detach()) if self.innovation else Y
            A_new = torch.where(Mx, new_entry, A)
        else:
            rec, A_new = prior + res, A
        st = CodecState(
            hidden=H_t,
            obs_cache=A_new,
            obs_valid=M | V,
            obs_age=torch.where(M, torch.zeros_like(age), age),
            obs_conf=torch.where(M, torch.ones_like(conf), conf.detach()),
            prev_periph=cur,
        )
        so = {
            "rec": rec, "prior": prior, "gate": g_s, "conf": conf, "past": H_minus, "hidden_post": H_t,
            "is_cut": align.is_cut, "chose_identity": align.chose_identity,
        }
        return st, so


# =========================================================================== factory / masks
CODEC_KINDS = {
    "p": PeripheralPriorCodec,
    "c": LastObsCopyCodec,
    "w": MotionAlignedCopyCodec,
    "m": MemorylessSpatialCodec,
    "r": PredictiveFoveatedCodec,
}


def build_codec(kind: str, cfg: CodecConfig) -> nn.Module:
    k = kind.lower()
    if k not in CODEC_KINDS:
        raise ValueError(f"unknown codec kind {kind!r}; expected one of {sorted(CODEC_KINDS)}")
    return CODEC_KINDS[k](cfg)


def budgeted_init_mask(
    sobel_energy: Tensor,
    k_total: int,
    *,
    grid_h: int = 8,
    grid_w: int = 8,
    valid_mask: Tensor | None = None,
    init_mode: str = "frame0_valid",
    phase: int = 0,
    rest_policy: str = "sobel_b",
) -> Tensor:
    """``[T, R]`` bool mask with exactly ``k_total`` regions and a non-empty frame 0.

    Fixes the Sobel-B cold start (frame 0 has zero Sobel energy, so it would get no regions):
    frame 0 receives ``n_init = min(valid_cap_0, k_total // 2)`` valid regions (all valid
    cells if they fit, else a spatially spread lattice of them); the remaining
    ``k_total - n_init`` regions go to frames ``1..T-1`` via ``mask_sobel_b`` (or
    ``mask_sobel_outlier`` with ``rest_policy="sobel_outlier"``), valid cells first.
    ``init_mode="none"`` runs the plain policy on the whole chunk.
    """
    from jepacodec.routing.mask_policies import coverage_cells_valid, mask_sobel_b, mask_sobel_outlier

    if sobel_energy.dim() != 2:
        raise ValueError(f"sobel_energy must be [T, R], got {tuple(sobel_energy.shape)}")
    T, R = sobel_energy.shape
    if R != grid_h * grid_w:
        raise ValueError(f"R={R} != grid {grid_h}x{grid_w}")
    k_total = int(k_total)
    if not 1 <= k_total <= T * R:
        raise ValueError(f"k_total must be in [1, {T * R}], got {k_total}")
    valid = None
    if valid_mask is not None:
        v = valid_mask.bool().cpu()
        valid = v.reshape(1, R).expand(T, R) if v.numel() == R else v.reshape(T, R)

    def rest(scores: Tensor, k: int, vm: Tensor | None) -> Tensor:
        if rest_policy == "sobel_b":
            return mask_sobel_b(scores, k, valid_mask=vm)
        if rest_policy == "sobel_outlier":
            return mask_sobel_outlier(scores, k, phase=phase, grid_h=grid_h, grid_w=grid_w, valid_mask=vm)
        raise ValueError(f"unknown rest_policy {rest_policy!r}")

    scores = sobel_energy.detach().float().cpu()
    if init_mode == "none":
        return rest(scores, k_total, valid).to(sobel_energy.device)
    if init_mode != "frame0_valid":
        raise ValueError(f"unknown init_mode {init_mode!r}")

    out = torch.zeros(T, R, dtype=torch.bool)
    v0 = valid[0] if valid is not None else torch.ones(R, dtype=torch.bool)
    cap0 = int(v0.sum())
    if T == 1:
        n_init = k_total
    else:
        n_init = min(cap0, max(1, k_total // 2))  # k_total == 1 still lands on frame 0
        n_init = min(R, max(n_init, k_total - (T - 1) * R))  # the rest must fit into 1..T-1
    if n_init > 0:
        if n_init >= cap0:
            cells = torch.nonzero(v0).flatten().tolist()
            extra = [r for r in range(R) if not v0[r]][: n_init - cap0]
            cells = cells + extra
        else:
            cells = [r for _, r in coverage_cells_valid(1, grid_h, grid_w, n_init, phase, v0)]
        out[0, torch.tensor(cells, dtype=torch.long)] = True
    k_rest = k_total - int(out[0].sum())
    if k_rest > 0:
        out[1:] = rest(scores[1:], k_rest, None if valid is None else valid[1:].contiguous()).cpu()
    assert int(out.sum()) == k_total
    return out.to(sobel_energy.device)
