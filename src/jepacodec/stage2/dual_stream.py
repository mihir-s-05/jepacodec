"""Stage 2 Dual-Stream Bridge and ``<1 ms`` Distilled ``ZoomRouterHead``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from jepacodec.oracle.taylor import sort_visual_tokens_raster
from jepacodec.routing.long_video import (
    _expand_coarse_scene_keys,
    _normalize_valid_mask,
    _select_exact_topk,
    build_unified_scout_kf_mask,
    select_novelty_keyframes,
    upsample_scout_attention_to_regions,
)

__all__ = [
    "DualStreamConfig",
    "DualStreamFoveatedBridge",
    "DualStreamTokens",
    "ZeroInitStreamAdapter",
    "ZoomRouterHead",
    "adaptive_token_split",
    "zoom_distillation_loss",
]


def adaptive_token_split(
    duration_sec: float | None,
    total_tokens: int = 1024,
    *,
    short_sec: float = 45.0,
    medium_sec: float = 180.0,
    short_ctx: int = 64,
    medium_ctx: int = 128,
    long_ctx: int = 256,
) -> tuple[int, int]:
    """Split ``total_tokens`` into ``(n_ctx_budget, n_fov_regions)`` by video duration.

    Conserves ``n_ctx_budget + 4 * n_fov_regions == total_tokens`` (when aligned) and
    clamps peripheral context cleanly for smaller ``total_tokens`` budgets so
    ``n_fov_regions >= 1`` and ``n_ctx_budget + 4 * n_fov_regions <= total_tokens``.
    """
    total = int(total_tokens)
    if total < 4:
        raise ValueError(f"total_tokens must be >= 4, got {total_tokens}")
    if duration_sec is None or math.isnan(float(duration_sec)) or float(duration_sec) <= 0.0:
        raw_ctx = int(long_ctx)
    else:
        dur = float(duration_sec)
        if dur <= float(short_sec):
            raw_ctx = int(short_ctx)
        elif dur <= float(medium_sec):
            raw_ctx = int(medium_ctx)
        else:
            raw_ctx = int(long_ctx)

    max_ctx = max(0, total - 4)
    ctx = max(0, min(raw_ctx, max_ctx))
    n_fov = (total - ctx) // 4
    if n_fov < 1:
        n_fov = 1
        ctx = max(0, total - 4 * n_fov)
    return ctx, n_fov


@dataclass
class DualStreamConfig:
    """Configuration for the dual-stream peripheral+foveal bridge and zoom router."""

    hidden_dim: int = 2560
    router_dim: int = 256
    router_heads: int = 4
    router_layers: int = 2
    n_ctx_budget: int = 256
    n_fov_regions: int = 192
    bu_codec_frac: float = 0.35
    hindsight_mask_prob: float = 0.30


@dataclass
class DualStreamTokens:
    """Assembled visual token sequence combining Stream 1 (peripheral) and Stream 2 (foveal)."""

    tokens: Tensor  # [N_total, D]
    deepstack: list[Tensor] | None  # each [N_total, D]
    coords_tyx: Tensor  # [N_total, 3] long
    n_periph: int
    n_foveal: int


class ZeroInitStreamAdapter(nn.Module):
    """Residual stream adapter initialized to the exact identity via zero-valued tanh gates."""

    def __init__(self, hidden_dim: int, bottleneck_dim: int | None = None) -> None:
        super().__init__()
        h_dim = int(hidden_dim)
        b_dim = int(bottleneck_dim) if bottleneck_dim is not None else min(512, h_dim)
        self.hidden_dim = h_dim
        self.norm = nn.LayerNorm(h_dim)
        self.mlp = nn.Sequential(
            nn.Linear(h_dim, b_dim),
            nn.GELU(),
            nn.Linear(b_dim, h_dim),
        )
        self.res_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.type_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.stream_embed = nn.Parameter(torch.randn(h_dim, dtype=torch.float32) * 0.02)

    def forward(self, x: Tensor) -> Tensor:
        orig_dtype = x.dtype
        p_dtype = self.res_gate.dtype
        x_in = x.to(p_dtype) if orig_dtype != p_dtype else x
        out = (
            x_in
            + torch.tanh(self.res_gate) * self.mlp(self.norm(x_in))
            + torch.tanh(self.type_gate) * self.stream_embed.to(p_dtype)
        )
        return out.to(orig_dtype) if out.dtype != orig_dtype else out


def _sinusoidal_pos_1d(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Compute ``[length, dim]`` 1D sinusoidal positional encodings."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    if half > 0:
        div = torch.exp(
            torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half))
        )
        angles = pos * div.unsqueeze(0)
        pe[:, 0 : 2 * half : 2] = torch.sin(angles)
        pe[:, 1 : 2 * half : 2] = torch.cos(angles)
    return pe.to(dtype)


class _ZoomRouterBlock(nn.Module):
    """One lightweight cross-modal + temporal slot-attention + FFN block."""

    def __init__(self, router_dim: int, router_heads: int) -> None:
        super().__init__()
        self.cross_norm = nn.LayerNorm(router_dim)
        self.q_cross_norm = nn.LayerNorm(router_dim)
        self.cross_attn = nn.MultiheadAttention(router_dim, router_heads, batch_first=True)
        self.temp_norm = nn.LayerNorm(router_dim)
        self.temp_attn = nn.MultiheadAttention(router_dim, router_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(router_dim)
        self.ffn = nn.Sequential(
            nn.Linear(router_dim, 2 * router_dim),
            nn.GELU(),
            nn.Linear(2 * router_dim, router_dim),
        )

    def forward(self, v: Tensor, q: Tensor, query_mask: Tensor | None = None) -> Tensor:
        B, S, P, Dr = v.shape
        if q.shape[1] > 0:
            key_padding_mask: Tensor | None = None
            row_valid: Tensor | None = None
            if query_mask is not None:
                qm = query_mask.to(device=v.device, dtype=torch.bool)
                row_has_any = qm.any(dim=-1)
                if bool(row_has_any.all()):
                    key_padding_mask = ~qm
                else:
                    safe_qm = qm.clone()
                    safe_qm[~row_has_any, 0] = True
                    key_padding_mask = ~safe_qm
                    row_valid = row_has_any.to(v.dtype)[:, None, None]
            v_flat = self.cross_norm(v.reshape(B, S * P, Dr))
            q_in = self.q_cross_norm(q)
            cross_out, _ = self.cross_attn(
                v_flat, q_in, q_in, key_padding_mask=key_padding_mask, need_weights=False
            )
            if row_valid is not None:
                cross_out = cross_out * row_valid
            v = v + cross_out.view(B, S, P, Dr)

        if S > 0:
            slot_in = self.temp_norm(v.mean(dim=2))  # [B, S, Dr]
            temp_out, _ = self.temp_attn(slot_in, slot_in, slot_in, need_weights=False)
            v = v + temp_out.unsqueeze(2)

        v = v + self.ffn(self.ffn_norm(v))
        return v


class ZoomRouterHead(nn.Module):
    """Lightweight distilled query-conditioned zoom router replacing Pass-1 LLM prefill."""

    def __init__(self, hidden_dim: int, router_dim: int = 256, router_heads: int = 4, router_layers: int = 2) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.router_dim = int(router_dim)
        self.vis_proj = nn.Linear(self.hidden_dim, self.router_dim)
        self.vis_norm = nn.LayerNorm(self.router_dim)
        self.q_proj = nn.Linear(self.hidden_dim, self.router_dim)
        self.q_norm = nn.LayerNorm(self.router_dim)
        self.blocks = nn.ModuleList(
            [_ZoomRouterBlock(self.router_dim, int(router_heads)) for _ in range(int(router_layers))]
        )
        self.head_norm = nn.LayerNorm(self.router_dim)
        self.head = nn.Linear(self.router_dim, 1)
        self.bitstream_weight = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))

    def forward(
        self,
        periph_tokens: Tensor,
        query_embeds: Tensor,
        query_mask: Tensor | None = None,
        bitstream_prior: Tensor | None = None,
    ) -> Tensor:
        """Predict zoom logits ``[B, S, P]`` in ``float32``."""
        if periph_tokens.dim() != 4:
            raise ValueError(f"periph_tokens must be [B, S, P, D], got {tuple(periph_tokens.shape)}")
        if query_embeds.dim() != 3:
            raise ValueError(f"query_embeds must be [B, L_q, D], got {tuple(query_embeds.shape)}")
        B, S, _P, _ = periph_tokens.shape
        p_dtype = self.vis_proj.weight.dtype
        v = self.vis_norm(self.vis_proj(periph_tokens.to(p_dtype)))
        q = self.q_norm(self.q_proj(query_embeds.to(p_dtype)))
        if S > 0:
            pe = _sinusoidal_pos_1d(S, self.router_dim, v.device, v.dtype)
            v = v + pe[None, :, None, :]
        for blk in self.blocks:
            v = blk(v, q, query_mask=query_mask)
        logits = self.head(self.head_norm(v)).squeeze(-1).float()  # [B, S, P]
        if bitstream_prior is not None:
            bp = bitstream_prior.to(device=logits.device, dtype=logits.dtype)
            if bp.shape != (B, S):
                raise ValueError(f"bitstream_prior must be [B={B}, S={S}], got {tuple(bitstream_prior.shape)}")
            logits = logits + self.bitstream_weight.to(logits.dtype) * bp[:, :, None]
        return logits


def zoom_distillation_loss(
    student_logits: Tensor,
    teacher_scores: Tensor,
    temperature: float = 1.0,
    sharpen_weight: float = 0.5,
    sharpen_power: float = 2.0,
) -> Tensor:
    """KL distillation loss from normalized (optionally peak-sharpened) teacher attention to student logits."""
    tau = float(temperature)
    if not (tau > 0.0):
        raise ValueError(f"temperature must be > 0, got {temperature}")
    w = float(sharpen_weight)
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"sharpen_weight must be in [0, 1], got {sharpen_weight}")
    p = float(sharpen_power)
    if not (p > 0.0):
        raise ValueError(f"sharpen_power must be > 0, got {sharpen_power}")
    if student_logits.dim() < 2 or teacher_scores.dim() < 2:
        raise ValueError(
            f"expected at least 2D tensors [B, ...], got {tuple(student_logits.shape)} vs {tuple(teacher_scores.shape)}"
        )
    B = int(student_logits.shape[0])
    if int(teacher_scores.shape[0]) != B:
        raise ValueError(f"batch size mismatch: {B} vs {int(teacher_scores.shape[0])}")
    s_flat = student_logits.float().reshape(B, -1)
    t_flat = teacher_scores.detach().float().reshape(B, -1)
    if s_flat.shape != t_flat.shape:
        raise ValueError(f"flattened shape mismatch: {tuple(s_flat.shape)} vs {tuple(t_flat.shape)}")
    t_clean = torch.nan_to_num(t_flat, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    row_sums = t_clean.sum(dim=-1, keepdim=True)
    n_slots = max(1, int(t_clean.shape[1]))
    uniform = torch.full_like(t_clean, 1.0 / n_slots)
    p_base = torch.where(row_sums > 1e-12, t_clean / row_sums.clamp_min(1e-12), uniform)
    if w > 0.0 and p != 1.0:
        t_sharp = t_clean.pow(p)
        sharp_sums = t_sharp.sum(dim=-1, keepdim=True)
        p_sharp = torch.where(sharp_sums > 1e-12, t_sharp / sharp_sums.clamp_min(1e-12), uniform)
        target = (1.0 - w) * p_base + w * p_sharp
        tgt_sums = target.sum(dim=-1, keepdim=True)
        target = torch.where(tgt_sums > 1e-12, target / tgt_sums.clamp_min(1e-12), uniform)
    else:
        target = p_base
    log_p = F.log_softmax(s_flat / tau, dim=-1)
    return F.kl_div(log_p, target, reduction="batchmean") * (tau * tau)


def _flatten_stream_tokens(x: Tensor, name: str) -> Tensor:
    if x.dim() == 2:
        return x
    if x.dim() == 3:
        return x.reshape(-1, x.shape[-1])
    if x.dim() == 4 and x.shape[0] == 1:
        return x[0].reshape(-1, x.shape[-1])
    raise ValueError(f"{name} must be [N, D], [K, tpr, D], or [1, K, tpr, D], got {tuple(x.shape)}")


def _flatten_coords(coords: Tensor, name: str) -> Tensor:
    c = coords.long()
    if c.dim() == 3 and c.shape[0] == 1:
        c = c[0]
    if c.dim() != 2 or c.shape[-1] != 3:
        raise ValueError(f"{name} must be [N, 3] or [1, N, 3], got {tuple(coords.shape)}")
    return c


class DualStreamFoveatedBridge(nn.Module):
    """Dual-stream bridge uniting compressed peripheral breadcrumbs and sparse foveal tokens."""

    def __init__(self, cfg: DualStreamConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.periph_adapter = ZeroInitStreamAdapter(cfg.hidden_dim)
        self.foveal_adapter = ZeroInitStreamAdapter(cfg.hidden_dim)
        self.zoom_router = ZoomRouterHead(
            hidden_dim=cfg.hidden_dim,
            router_dim=cfg.router_dim,
            router_heads=cfg.router_heads,
            router_layers=cfg.router_layers,
        )

    @staticmethod
    def compress_periph_stream(
        periph_tokens: Tensor,
        periph_coords: Tensor,
        periph_deepstack: list[Tensor] | None,
        max_tokens: int,
    ) -> tuple[Tensor, Tensor, list[Tensor] | None]:
        """Evenly subsample Stream 1 down to at most ``max_tokens`` preserving coords & DeepStack."""
        N = int(periph_tokens.shape[0])
        cap = int(max_tokens)
        if cap <= 0:
            empty_tok = periph_tokens.new_empty((0, periph_tokens.shape[-1]))
            empty_coords = periph_coords.new_empty((0, 3), dtype=torch.long)
            empty_ds = (
                [d.new_empty((0, d.shape[-1])) for d in periph_deepstack]
                if periph_deepstack is not None
                else None
            )
            return empty_tok, empty_coords, empty_ds
        if N <= cap:
            return periph_tokens, periph_coords, periph_deepstack
        if cap == 1:
            idx = torch.zeros(1, dtype=torch.long, device=periph_tokens.device)
        else:
            idx = torch.linspace(0, N - 1, cap, device=periph_tokens.device).round().long()
            idx = idx.clamp(0, N - 1)
        idx_c = idx.to(periph_coords.device)
        ds_out = (
            [d.index_select(0, idx.to(d.device)) for d in periph_deepstack]
            if periph_deepstack is not None
            else None
        )
        return periph_tokens.index_select(0, idx), periph_coords.index_select(0, idx_c), ds_out

    def assemble_dual_stream(
        self,
        periph_tokens: Tensor,
        periph_coords: Tensor,
        periph_deepstack: list[Tensor] | None,
        foveal_tokens: Tensor,
        foveal_coords: Tensor,
        foveal_deepstack: list[Tensor] | None,
        *,
        foveal_gates: Tensor | None = None,
        periph_grid_shw: tuple[int, int, int] | None = None,
        target_grid_thw: tuple[int, int, int] | None = None,
        n_ctx_override: int | None = None,
    ) -> DualStreamTokens:
        """Compress Stream 1, adapt both streams, align M-RoPE coords & DeepStack, and concatenate."""
        p_tok = _flatten_stream_tokens(periph_tokens, "periph_tokens")
        p_coords = _flatten_coords(periph_coords, "periph_coords")
        if int(p_tok.shape[0]) != int(p_coords.shape[0]):
            raise ValueError(
                f"periph tokens ({p_tok.shape[0]}) and coords ({p_coords.shape[0]}) count mismatch"
            )
        p_ds = (
            [_flatten_stream_tokens(d, "periph_deepstack[i]") for d in periph_deepstack]
            if periph_deepstack is not None
            else None
        )
        if p_ds is not None:
            for d in p_ds:
                if int(d.shape[0]) != int(p_tok.shape[0]):
                    raise ValueError(
                        f"periph deepstack ({d.shape[0]}) != periph tokens ({p_tok.shape[0]})"
                    )

        eff_ctx_budget = self.cfg.n_ctx_budget if n_ctx_override is None else int(n_ctx_override)
        p_tok, p_coords, p_ds = self.compress_periph_stream(p_tok, p_coords, p_ds, eff_ctx_budget)
        if periph_grid_shw is not None and target_grid_thw is not None and int(p_coords.shape[0]) > 0:
            S_c, Hc, Wc = (int(v) for v in periph_grid_shw)
            T_tgt, H_tgt, W_tgt = (int(v) for v in target_grid_thw)
            if S_c == 1:
                t_new = torch.zeros_like(p_coords[:, 0], dtype=torch.long)
            else:
                t_new = (
                    torch.round(p_coords[:, 0].float() * max(0, T_tgt - 1) / max(1, S_c - 1))
                    .long()
                    .clamp(0, max(0, T_tgt - 1))
                )
            y_new = (
                torch.floor((p_coords[:, 1].float() + 0.5) * H_tgt / max(1, Hc))
                .long()
                .clamp(0, max(0, H_tgt - 1))
            )
            x_new = (
                torch.floor((p_coords[:, 2].float() + 0.5) * W_tgt / max(1, Wc))
                .long()
                .clamp(0, max(0, W_tgt - 1))
            )
            p_coords = torch.stack([t_new, y_new, x_new], dim=-1)
        if int(p_tok.shape[0]) > 0:
            p_tok = self.periph_adapter(p_tok)

        f_tok = _flatten_stream_tokens(foveal_tokens, "foveal_tokens")
        f_coords = _flatten_coords(foveal_coords, "foveal_coords")
        f_ds = (
            [_flatten_stream_tokens(d, "foveal_deepstack[i]") for d in foveal_deepstack]
            if foveal_deepstack is not None
            else None
        )
        if f_ds is not None:
            for d in f_ds:
                if int(d.shape[0]) != int(f_tok.shape[0]):
                    raise ValueError(
                        f"foveal deepstack ({d.shape[0]}) != foveal tokens ({f_tok.shape[0]})"
                    )

        n_fov = int(f_tok.shape[0])
        k_coords = int(f_coords.shape[0])
        perm: Tensor | None = None
        tpr = 1
        if n_fov > 0 and k_coords > 0 and n_fov != k_coords:
            if n_fov % k_coords != 0:
                raise ValueError(
                    f"foveal tokens ({n_fov}) is not a multiple of foveal coords ({k_coords})"
                )
            tpr = n_fov // k_coords
            perm, f_coords_exp = sort_visual_tokens_raster(f_coords.to(f_tok.device), tokens_per_region=tpr)
            f_tok = f_tok.index_select(0, perm.to(f_tok.device))
            if f_ds is not None:
                f_ds = [d.index_select(0, perm.to(d.device)) for d in f_ds]
            f_coords = f_coords_exp
        elif n_fov != k_coords:
            raise ValueError(f"foveal tokens ({n_fov}) and coords ({k_coords}) count mismatch")

        if int(f_tok.shape[0]) > 0:
            f_tok = self.foveal_adapter(f_tok)

        if foveal_gates is not None and n_fov > 0:
            g = foveal_gates.reshape(-1)
            if int(g.numel()) == k_coords and tpr > 1:
                g = g.repeat_interleave(tpr)
            elif int(g.numel()) != n_fov:
                raise ValueError(
                    f"foveal_gates must have {n_fov} (or {k_coords}) elements, got {int(g.numel())}"
                )
            if perm is not None:
                g = g.index_select(0, perm.to(g.device))
            st_g = (1.0 + (g - g.detach())).to(device=f_tok.device, dtype=f_tok.dtype)
            f_tok = f_tok * st_g[:, None]

        n_p = int(p_tok.shape[0])
        ds_out: list[Tensor] | None
        if p_ds is None and f_ds is None:
            ds_out = None
        elif p_ds is not None and f_ds is None:
            ds_out = [
                torch.cat(
                    [dp, torch.zeros((n_fov, dp.shape[-1]), device=dp.device, dtype=dp.dtype)],
                    dim=0,
                )
                for dp in p_ds
            ]
        elif p_ds is None and f_ds is not None:
            ds_out = [
                torch.cat(
                    [torch.zeros((n_p, df.shape[-1]), device=df.device, dtype=df.dtype), df],
                    dim=0,
                )
                for df in f_ds
            ]
        else:
            assert p_ds is not None and f_ds is not None
            if len(p_ds) != len(f_ds):
                raise ValueError(f"deepstack layer count mismatch: {len(p_ds)} vs {len(f_ds)}")
            ds_out = [
                torch.cat([dp, df.to(device=dp.device, dtype=dp.dtype)], dim=0)
                for dp, df in zip(p_ds, f_ds)
            ]

        tokens = torch.cat([p_tok, f_tok.to(device=p_tok.device, dtype=p_tok.dtype)], dim=0)
        coords_tyx = torch.cat(
            [p_coords.to(device=p_tok.device), f_coords.to(device=p_tok.device)], dim=0
        ).long()
        return DualStreamTokens(
            tokens=tokens,
            deepstack=ds_out,
            coords_tyx=coords_tyx,
            n_periph=n_p,
            n_foveal=n_fov,
        )

    def select_foveal_mask(
        self,
        student_logits_shw: Tensor,
        coarse_scene_keys: Tensor,
        valid_mask: Tensor,
        k_regions: int,
        T: int,
        *,
        bu_frac: float | None = None,
        grid_h: int = 8,
        grid_w: int = 8,
        hindsight_mask_prob: float | None = None,
        training: bool = False,
        mode: Literal["unified_kf", "sparse_foveal"] = "sparse_foveal",
        min_frame_gap: int = 4,
        content_only: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Select exact ``k_regions`` foveal macro-regions combining BU diversity and router logits."""
        if mode not in ("unified_kf", "sparse_foveal"):
            raise ValueError(f"mode must be 'unified_kf' or 'sparse_foveal', got {mode!r}")
        R = int(grid_h) * int(grid_w)
        k_tot = int(k_regions)
        if not 1 <= k_tot <= int(T) * R:
            raise ValueError(f"k_regions must be in [1, {int(T) * R}], got {k_regions}")

        eff_bu = self.cfg.bu_codec_frac if bu_frac is None else float(bu_frac)
        eff_hm = self.cfg.hindsight_mask_prob if hindsight_mask_prob is None else float(hindsight_mask_prob)
        dev = student_logits_shw.device

        probs_shw = F.softmax(student_logits_shw.detach().float().flatten(), dim=0).view_as(student_logits_shw)
        hindsight_masked = False
        if training and eff_hm > 0.0 and float(torch.rand(()).item()) < eff_hm:
            flat = probs_shw.clone().reshape(-1)
            k_drop = max(1, flat.numel() // 4)
            top_idx = torch.topk(flat, k=min(k_drop, flat.numel())).indices
            flat[top_idx] = 0.0
            probs_shw = flat.view_as(probs_shw)
            hindsight_masked = True

        S = int(probs_shw.shape[0])
        t_stride = 2 if (S < int(T) and 2 * S >= int(T)) else 1
        region_scores = upsample_scout_attention_to_regions(
            probs_shw,
            int(T),
            grid_h=grid_h,
            grid_w=grid_w,
            valid_mask=valid_mask.to(dev),
            temporal_stride=t_stride,
            content_only=content_only,
        )

        if mode == "unified_kf":
            mask, kinfo = build_unified_scout_kf_mask(
                region_scores,
                coarse_scene_keys.to(dev),
                valid_mask.to(dev),
                k_tot,
                bu_kf_frac=eff_bu,
                grid_h=grid_h,
                grid_w=grid_w,
                min_frame_gap=min_frame_gap,
            )
            valid_2d = _normalize_valid_mask(valid_mask, int(T), R, dev)
            k_bu_actual = sum(int(valid_2d[t].sum().item()) for t in kinfo["bu_kf_frames"])
            info: dict[str, Any] = {
                **kinfo,
                "mode": mode,
                "hindsight_masked": hindsight_masked,
                "k_bu": min(k_tot, k_bu_actual),
                "k_td": max(0, k_tot - min(k_tot, k_bu_actual)),
            }
            return mask, info

        # mode == "sparse_foveal"
        valid_2d = _normalize_valid_mask(valid_mask, int(T), R, dev)
        k_bu_target = max(0, min(k_tot, round(eff_bu * k_tot)))
        bu_mask = torch.zeros(int(T), R, dtype=torch.bool, device=dev)
        bu_kf_frames: list[int] = []
        if k_bu_target > 0:
            scene_keys_T = _expand_coarse_scene_keys(coarse_scene_keys, int(T), dev)
            v_per_frame = int(valid_2d[0].sum().item())
            n_bu_kf = min(int(T), k_bu_target // max(1, v_per_frame)) if v_per_frame > 0 else 0
            if n_bu_kf > 0:
                bu_kf_frames = select_novelty_keyframes(
                    scene_keys_T,
                    None,
                    valid_2d,
                    n_bu_kf,
                    min_frame_gap=max(int(min_frame_gap), int(T) // (2 * max(1, n_bu_kf))),
                )
                for t in bu_kf_frames:
                    if int(bu_mask.sum().item()) + int(valid_2d[t].sum().item()) <= k_bu_target:
                        bu_mask[t] = valid_2d[t]
            rem_bu = k_bu_target - int(bu_mask.sum().item())
            if rem_bu > 0:
                n_extra_frames = min(int(T), max(1, math.ceil(rem_bu / max(1, v_per_frame))))
                cand_frames = select_novelty_keyframes(
                    scene_keys_T, None, valid_2d, n_extra_frames, min_frame_gap=1
                )
                bu_prior = torch.zeros(int(T), R, dtype=torch.float32, device=dev)
                for rank_i, t in enumerate(cand_frames):
                    bu_prior[t] = float(len(cand_frames) - rank_i)
                bu_mask = bu_mask | _select_exact_topk(bu_prior, valid_2d, bu_mask, rem_bu)

        n_bu = int(bu_mask.sum().item())
        k_td = k_tot - n_bu
        td_mask = (
            _select_exact_topk(region_scores, valid_2d, bu_mask, k_td)
            if k_td > 0
            else torch.zeros_like(bu_mask)
        )
        mask = bu_mask | td_mask
        assert int(mask.sum().item()) == k_tot, f"expected {k_tot}, got {int(mask.sum().item())}"
        info = {
            "mode": mode,
            "hindsight_masked": hindsight_masked,
            "k_bu": n_bu,
            "k_td": k_td,
            "bu_kf_frames": bu_kf_frames,
            "unique_frames": int(mask.any(dim=1).sum().item()),
        }
        return mask, info
