"""Sparse Foveal ViT: native-resolution encoding of only the routed macro-regions.

Geometry (defaults): 512x512 native frames, 16px patches -> 32x32 patch grid, 8x8 macro
regions -> each region is 64x64 px = 4x4 = 16 patches (``P_r``), merged 2x2 -> 4 tokens.

Only the ``K`` routed ``(t, r)`` regions are patchified and fed to the transformer.  Two
attention layouts are supported:

* ``use_per_frame_varlen=True`` (default): **per-frame block-diagonal attention** - a
  patch of frame ``t`` only attends to the other *selected* patches of frame ``t``.  This
  matches 2D-ViT pretraining (one image per sequence) and, compared to joint attention over
  all ``K * P_r`` tokens, cuts attention FLOPs by ~``T``x.  Implementations:
  ``attn_impl="mask"`` (SDPA with a block-diagonal boolean mask, works everywhere),
  ``attn_impl="padded"`` (packs each frame into its own padded sequence; real FLOP savings
  with SDPA on CPU/CUDA), ``attn_impl="flash_varlen"`` (``flash_attn_varlen_func`` with
  ``cu_seqlens`` when FlashAttention is installed on CUDA; falls back to ``padded``).
* ``use_per_frame_varlen=False``: joint sparse attention across all selected tokens of the
  chunk with **3D RoPE** over ``(t, y, x)`` - the OneVision-Encoder native codec layout.

Backbones: ``"stub"`` (real lightweight sparse ViT, CPU friendly), ``"onevision_large"``
and ``"qwen3_vl_4b"`` (lazy Hugging Face loaders; never touched in stub mode).
"""

from __future__ import annotations

import contextlib
import inspect
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:  # pragma: no cover
    from jepacodec.config import FovealConfig, GridConfig

__all__ = [
    "FovealOutput",
    "SparseFovealViT",
    "extract_region_patches",
    "evaluate_sparse_retention",
    "build_block_diagonal_mask",
    "pair_frames_temporal",
]


@dataclass
class FovealOutput:
    """Foveal tokens for the ``K`` selected regions.

    Attributes:
        region_tokens: ``[B, K, 4, D_fov]`` tokens after the 2x2 spatial merger.
        patch_tokens: ``[B, K, P_r, D_fov]`` raw per-patch tokens (row-major inside the region).
        coords_tyx: ``[B, K, 3]`` ``(t, region_row, region_col)`` of each selected region.
            ``t`` is a frame index, or a temporal-group index in native video mode.
        deepstack_tokens: optional list (one entry per DeepStack layer) of ``[B, K, 4, D_fov]``
            merged intermediate features (``backbone="qwen3_vl_4b"`` only).
        grid_thw: optional ``[B, 3]`` native ``(T_g, H_patches, W_patches)`` grid of the clip, as
            Qwen3-VL's LLM expects it for M-RoPE (``backbone="qwen3_vl_4b"`` only).
    """

    region_tokens: Tensor
    patch_tokens: Tensor
    coords_tyx: Tensor
    deepstack_tokens: list[Tensor] | None = None
    grid_thw: Tensor | None = None

    @property
    def k(self) -> int:
        return int(self.region_tokens.shape[1])


def _cfg(cfg: Any, name: str, default: Any) -> Any:
    return getattr(cfg, name, default) if cfg is not None else default


# --------------------------------------------------------------------------------------
# Patch extraction
# --------------------------------------------------------------------------------------


def extract_region_patches(
    frames: Tensor,
    topk_t: Tensor,
    topk_r: Tensor,
    grid_h: int,
    grid_w: int,
    patch_size: int,
) -> tuple[Tensor, Tensor]:
    """Gather native-resolution pixels of the selected regions and patchify them.

    Args:
        frames: ``[B, T, C, H, W]``.
        topk_t, topk_r: ``[B, K]`` frame / region index of each selected region.

    Returns:
        patches: ``[B, K, P_r, C * p * p]`` flattened patches (row-major inside each region).
        pos_tyx: ``[B, K, P_r, 3]`` global ``(t, patch_row, patch_col)`` of every patch.
    """
    B, T, C, H, W = frames.shape
    if H % grid_h or W % grid_w:
        raise ValueError(f"Frame {H}x{W} not divisible by region grid {grid_h}x{grid_w}")
    rh, rw = H // grid_h, W // grid_w
    p = patch_size
    if rh % p or rw % p:
        raise ValueError(f"Region {rh}x{rw} px not divisible by patch size {p}")
    ph, pw = rh // p, rw // p
    K = topk_t.shape[1]
    R = grid_h * grid_w

    # Gather only the K selected region crops: [B, K, C, rh, rw].
    regions = frames.reshape(B, T, C, grid_h, rh, grid_w, rw)
    ry = torch.div(topk_r, grid_w, rounding_mode="floor")
    rx = topk_r % grid_w
    b_idx = torch.arange(B, device=frames.device).view(B, 1).expand(B, K)
    crops = regions.permute(0, 1, 3, 5, 2, 4, 6)[b_idx, topk_t, ry, rx]  # [B, K, C, rh, rw]

    patches = crops.reshape(B, K, C, ph, p, pw, p).permute(0, 1, 3, 5, 2, 4, 6)
    patches = patches.reshape(B, K, ph * pw, C * p * p)

    iy = torch.arange(ph, device=frames.device).view(ph, 1).expand(ph, pw).reshape(-1)
    ix = torch.arange(pw, device=frames.device).view(1, pw).expand(ph, pw).reshape(-1)
    pos_y = ry.unsqueeze(-1) * ph + iy.view(1, 1, -1)
    pos_x = rx.unsqueeze(-1) * pw + ix.view(1, 1, -1)
    pos_t = topk_t.unsqueeze(-1).expand_as(pos_y)
    pos = torch.stack([pos_t, pos_y, pos_x], dim=-1)  # [B, K, P_r, 3]
    del R
    return patches, pos


def build_block_diagonal_mask(segment_ids: Tensor) -> Tensor:
    """``[B, N]`` segment ids -> ``[B, 1, N, N]`` bool mask (True = may attend)."""
    return (segment_ids.unsqueeze(-1) == segment_ids.unsqueeze(-2)).unsqueeze(1)


# --------------------------------------------------------------------------------------
# Rotary position embeddings (2D per-frame / 3D spatiotemporal)
# --------------------------------------------------------------------------------------


def _rope_freqs(n_pairs: int, base: float, device: torch.device) -> Tensor:
    return 1.0 / (base ** (torch.arange(n_pairs, device=device, dtype=torch.float32) / max(1, n_pairs)))


def _axis_split(head_dim: int, n_axes: int) -> list[int]:
    """Split ``head_dim // 2`` rotation pairs across axes (OneVision-style 4:6:6 for 3D)."""
    pairs = head_dim // 2
    if n_axes == 2:
        a = pairs // 2
        return [a, pairs - a]
    ratios = (4, 6, 6)
    sizes = [pairs * r // 16 for r in ratios]
    sizes[-1] += pairs - sum(sizes)
    return sizes


def rope_cos_sin(pos: Tensor, head_dim: int, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    """Multi-axis RoPE tables.

    Args:
        pos: ``[B, N, A]`` integer positions for ``A`` axes (2 = (y, x), 3 = (t, y, x)).
    Returns:
        cos, sin: ``[B, 1, N, head_dim]``.
    """
    B, N, A = pos.shape
    sizes = _axis_split(head_dim, A)
    angles = []
    for a, n_pairs in enumerate(sizes):
        if n_pairs == 0:
            continue
        freqs = _rope_freqs(n_pairs, base, pos.device)
        angles.append(pos[..., a].float().unsqueeze(-1) * freqs)  # [B, N, n_pairs]
    ang = torch.cat(angles, dim=-1)  # [B, N, head_dim // 2]
    pad = head_dim // 2 - ang.shape[-1]
    if pad > 0:
        ang = F.pad(ang, (0, pad))
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos().unsqueeze(1), ang.sin().unsqueeze(1)


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    return x * cos.to(x.dtype) + _rotate_half(x) * sin.to(x.dtype)


def sincos_2d(pos_yx: Tensor, dim: int, base: float = 10000.0) -> Tensor:
    """Absolute 2D sinusoidal embedding ``[..., 2] -> [..., dim]`` (ViT/MAE style)."""
    quarter = dim // 4
    freqs = _rope_freqs(quarter, base, pos_yx.device)
    outs = []
    for a in range(2):
        ang = pos_yx[..., a].float().unsqueeze(-1) * freqs
        outs += [ang.sin(), ang.cos()]
    emb = torch.cat(outs, dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


# --------------------------------------------------------------------------------------
# Stub sparse ViT
# --------------------------------------------------------------------------------------


def _flash_varlen_available() -> bool:
    try:
        import flash_attn  # noqa: F401
    except Exception:
        return False
    return torch.cuda.is_available()


class _Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"embed_dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor], layout: "_AttnLayout") -> Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # [B, H, N, hd]
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        out = layout.attend(q, k, v)  # [B, H, N, hd]
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


class _Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor], layout: "_AttnLayout") -> Tensor:
        x = x + self.attn(self.norm1(x), rope, layout)
        return x + self.mlp(self.norm2(x))


class _AttnLayout:
    """Encapsulates how tokens attend: joint, block-diagonal mask, padded per-frame, varlen."""

    def __init__(self, segment_ids: Tensor | None, impl: str) -> None:
        self.segment_ids = segment_ids
        self.impl = impl
        self.mask: Tensor | None = None
        if segment_ids is None:
            return
        if impl == "flash_varlen" and not _flash_varlen_available():
            self.impl = "padded"
        if self.impl == "mask":
            self.mask = build_block_diagonal_mask(segment_ids)
        elif self.impl in ("padded", "flash_varlen"):
            self._prepare_packing(segment_ids)
        else:
            raise ValueError(f"Unknown attn_impl {impl!r}")

    def _prepare_packing(self, seg: Tensor) -> None:
        B, N = seg.shape
        device = seg.device
        n_seg_per_b = int(seg.max().item()) + 1 if seg.numel() else 1
        gid = (torch.arange(B, device=device).view(B, 1) * n_seg_per_b + seg).reshape(-1)  # [B*N]
        order = torch.argsort(gid, stable=True)
        gid_sorted = gid[order]
        uniq, counts = torch.unique_consecutive(gid_sorted, return_counts=True)
        starts = torch.cumsum(counts, 0) - counts
        seg_index = torch.repeat_interleave(torch.arange(len(uniq), device=device), counts)
        within = torch.arange(gid_sorted.numel(), device=device) - starts[seg_index]
        self.order = order
        self.seg_index = seg_index
        self.within = within
        self.num_segments = len(uniq)
        self.max_len = int(counts.max().item())
        self.counts = counts
        self.cu_seqlens = F.pad(torch.cumsum(counts, 0), (1, 0)).to(torch.int32)
        valid = torch.zeros(self.num_segments, self.max_len, dtype=torch.bool, device=device)
        valid[seg_index, within] = True
        self.key_valid = valid[:, None, None, :]  # [S, 1, 1, L]
        self.B, self.N = B, N

    def _pack(self, x: Tensor) -> Tensor:
        """``[B, H, N, hd]`` -> ``[S, H, L, hd]``."""
        B, H, N, hd = x.shape
        flat = x.permute(0, 2, 1, 3).reshape(B * N, H, hd)[self.order]
        out = x.new_zeros(self.num_segments, self.max_len, H, hd)
        out[self.seg_index, self.within] = flat
        return out.permute(0, 2, 1, 3)

    def _unpack(self, y: Tensor, H: int, hd: int) -> Tensor:
        flat_sorted = y.permute(0, 2, 1, 3)[self.seg_index, self.within]  # [B*N, H, hd]
        flat = torch.empty_like(flat_sorted)
        flat[self.order] = flat_sorted
        return flat.view(self.B, self.N, H, hd).permute(0, 2, 1, 3)

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if self.segment_ids is None:
            return F.scaled_dot_product_attention(q, k, v)
        if self.impl == "mask":
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)
        B, H, N, hd = q.shape
        if self.impl == "flash_varlen":  # pragma: no cover - requires CUDA + flash_attn
            from flash_attn import flash_attn_varlen_func

            def flat(x: Tensor) -> Tensor:
                return x.permute(0, 2, 1, 3).reshape(B * N, H, hd)[self.order]

            out = flash_attn_varlen_func(
                flat(q).half() if q.dtype == torch.float32 else flat(q),
                flat(k).half() if k.dtype == torch.float32 else flat(k),
                flat(v).half() if v.dtype == torch.float32 else flat(v),
                self.cu_seqlens, self.cu_seqlens, self.max_len, self.max_len,
            ).to(q.dtype)
            res = torch.empty_like(out)
            res[self.order] = out
            return res.view(B, N, H, hd).permute(0, 2, 1, 3)
        y = F.scaled_dot_product_attention(
            self._pack(q), self._pack(k), self._pack(v), attn_mask=self.key_valid
        )
        return self._unpack(y, H, hd)


class _PatchMerger2x2(nn.Module):
    """Qwen-VL style 2x2 spatial merger: 4 neighbouring patch tokens -> 1 token."""

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.mlp = nn.Sequential(nn.Linear(4 * dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, out_dim))

    def forward(self, x: Tensor, ph: int, pw: int) -> Tensor:
        # x: [B, K, ph*pw, D] row-major -> [B, K, (ph/2)*(pw/2), out_dim]
        B, K, P, D = x.shape
        x = x.view(B, K, ph // 2, 2, pw // 2, 2, D).permute(0, 1, 2, 4, 3, 5, 6)
        x = x.reshape(B, K, (ph // 2) * (pw // 2), 4 * D)
        return self.mlp(self.norm(x))


class _StubSparseViT(nn.Module):
    def __init__(self, patch_dim: int, dim: int, depth: int, num_heads: int, use_abs_pos: bool = True) -> None:
        super().__init__()
        self.patch_embed = nn.Linear(patch_dim, dim)
        self.blocks = nn.ModuleList([_Block(dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.use_abs_pos = use_abs_pos
        self.head_dim = dim // num_heads
        self.dim = dim

    def forward(self, patches: Tensor, pos_tyx: Tensor, segment_ids: Tensor | None, attn_impl: str) -> Tensor:
        """patches ``[B, N, patch_dim]``, pos ``[B, N, 3]`` -> ``[B, N, D]``."""
        x = self.patch_embed(patches)
        if self.use_abs_pos:
            x = x + sincos_2d(pos_tyx[..., 1:], self.dim).to(x.dtype)
        rope_pos = pos_tyx[..., 1:] if segment_ids is not None else pos_tyx  # 2D vs 3D RoPE
        rope = rope_cos_sin(rope_pos, self.head_dim)
        layout = _AttnLayout(segment_ids, attn_impl)
        for blk in self.blocks:
            x = blk(x, rope, layout)
        return self.norm(x)


# --------------------------------------------------------------------------------------
# Public module
# --------------------------------------------------------------------------------------


def pair_frames_temporal(frames: Tensor, temporal_patch_size: int = 2) -> Tensor:
    """Group consecutive frames into native video temporal patches.

    ``[B, T, C, H, W] -> [B, T_g, tps, C, H, W]`` with ``T_g = ceil(T / tps)``: frames
    ``(tps*g, ..., tps*g + tps - 1)`` form group ``g``; an incomplete last group is padded by
    repeating the last frame (what the Qwen-VL video processor does).
    """
    if frames.dim() != 5:
        raise ValueError(f"frames must be [B, T, C, H, W], got {tuple(frames.shape)}")
    tps = int(temporal_patch_size)
    B, T = frames.shape[:2]
    pad = (-T) % tps
    if pad:
        frames = torch.cat([frames, frames[:, -1:].expand(B, pad, *frames.shape[2:])], dim=1)
    return frames.reshape(B, -1, tps, *frames.shape[2:])


class SparseFovealViT(nn.Module):
    """Native-resolution sparse ViT over the routed ``(t, r)`` macro-regions.

    Args:
        cfg: ``FovealConfig`` (``backbone``, ``model_id``, ``embed_dim``, ``depth``,
            ``num_heads``, ``use_per_frame_varlen``, optional ``native_video_mode``).
        grid_cfg: ``GridConfig`` (``native_size``, ``patch_size``, ``grid_h``, ``grid_w``).
        attn_impl: per-frame attention implementation: ``"mask"`` | ``"padded"`` | ``"flash_varlen"``.
        native_video_mode: ``False`` (default): every frame is its own time slot (Qwen3-VL
            *image* mode, the frame is duplicated over the temporal patch).  ``True``: Qwen3-VL
            native *video* mode - consecutive frames ``(2g, 2g + 1)`` form one temporal patch
            (``temporal_patch_size = 2``), so there are ``T_g = ceil(T / 2)`` time slots and
            ``topk_t`` indexes temporal groups (odd ``T`` is padded with the last frame).  The
            stub backbone emulates this by averaging each frame pair.  ``None`` reads
            ``cfg.native_video_mode`` (default ``False``).
    """

    temporal_patch_size: int = 2

    def __init__(
        self,
        cfg: "FovealConfig | Any" = None,
        grid_cfg: "GridConfig | Any" = None,
        attn_impl: str = "padded",
        in_channels: int = 3,
        native_video_mode: bool | None = None,
    ) -> None:
        super().__init__()
        self.backbone_name: str = str(_cfg(cfg, "backbone", "stub"))
        self.model_id: str | None = _cfg(cfg, "model_id", None)
        self.embed_dim = int(_cfg(cfg, "embed_dim", 1024))
        self.depth = int(_cfg(cfg, "depth", 24))
        self.num_heads = int(_cfg(cfg, "num_heads", 16))
        self.use_per_frame_varlen = bool(_cfg(cfg, "use_per_frame_varlen", True))
        self.attn_impl = attn_impl
        if native_video_mode is None:
            native_video_mode = bool(_cfg(cfg, "native_video_mode", False))
        if native_video_mode and self.backbone_name == "onevision_large":
            warnings.warn("native_video_mode applies to qwen3_vl_4b / stub only; ignored for onevision_large")
            native_video_mode = False
        self.native_video_mode = bool(native_video_mode)

        self.native_size = int(_cfg(grid_cfg, "native_size", 512))
        self.patch_size = int(_cfg(grid_cfg, "patch_size", 16))
        self.grid_h = int(_cfg(grid_cfg, "grid_h", 8))
        self.grid_w = int(_cfg(grid_cfg, "grid_w", 8))
        self.in_channels = in_channels
        self.region_px_h = self.native_size // self.grid_h
        self.region_px_w = self.native_size // self.grid_w
        self.ph = self.region_px_h // self.patch_size
        self.pw = self.region_px_w // self.patch_size
        if self.ph % 2 or self.pw % 2:
            raise ValueError(f"Region patch grid {self.ph}x{self.pw} must be even for the 2x2 merger")
        self.patches_per_region = self.ph * self.pw
        self.tokens_per_region = (self.ph // 2) * (self.pw // 2)

        self._hf: _HFBackbone | None = None
        if self.backbone_name == "stub":
            patch_dim = in_channels * self.patch_size * self.patch_size
            self.vit = _StubSparseViT(patch_dim, self.embed_dim, self.depth, self.num_heads)
            self.merger = _PatchMerger2x2(self.embed_dim, self.embed_dim)
        elif self.backbone_name in ("onevision_large", "qwen3_vl_4b"):
            self.vit = None
            self.merger = None
        else:
            raise ValueError(f"Unknown foveal backbone {self.backbone_name!r}")

    # ------------------------------------------------------------------ utils
    @property
    def out_dim(self) -> int:
        if self._hf is not None:
            return self._hf.out_dim
        return self.embed_dim

    @property
    def num_regions(self) -> int:
        return self.grid_h * self.grid_w

    def num_time_slots(self, num_frames: int) -> int:
        """Number of addressable time slots: ``T`` (image mode) or ``ceil(T / 2)`` (video mode)."""
        if self.native_video_mode:
            return -(-int(num_frames) // self.temporal_patch_size)
        return int(num_frames)

    def _prepare_frames(self, frames: Tensor) -> Tensor:
        if frames.dim() != 5:
            raise ValueError(f"frames must be [B, T, C, H, W], got {tuple(frames.shape)}")
        B, T, C, H, W = frames.shape
        if (H, W) != (self.native_size, self.native_size):
            frames = F.interpolate(
                frames.reshape(B * T, C, H, W), size=(self.native_size, self.native_size),
                mode="bilinear", align_corners=False, antialias=True,
            ).view(B, T, C, self.native_size, self.native_size)
        return frames

    def _time_slot_frames(self, frames: Tensor) -> Tensor:
        """``[B, T, ...]`` -> ``[B, S, ...]`` one image per time slot (pair-mean in video mode)."""
        if not self.native_video_mode:
            return frames
        return pair_frames_temporal(frames, self.temporal_patch_size).mean(dim=2)

    def _hf_backbone(self) -> "_HFBackbone":
        if self._hf is None:
            if self.backbone_name == "onevision_large":
                self._hf = _OneVisionBackbone(self.model_id or "lmms-lab-encoder/onevision-encoder-large", self)
            else:
                self._hf = _Qwen3VLBackbone(self.model_id or "Qwen/Qwen3-VL-4B-Instruct", self)
        return self._hf

    def _coords(self, topk_t: Tensor, topk_r: Tensor) -> Tensor:
        return torch.stack(
            [topk_t, torch.div(topk_r, self.grid_w, rounding_mode="floor"), topk_r % self.grid_w], dim=-1
        )

    # --------------------------------------------------------------- forward
    def forward(
        self, frames: Tensor, topk_t: Tensor, topk_r: Tensor, *, sorted_by_time: bool = False
    ) -> FovealOutput:
        """Encode only the selected regions.

        All ``K`` regions of all ``T`` frames are encoded in ONE packed forward (time slots are
        delimited by ``cu_seqlens`` / segment ids), for any ``T``.

        Args:
            frames: ``[B, T, 3, H, W]`` native-resolution frames (resized to ``native_size`` if needed).
            topk_t, topk_r: ``[B, K]`` selected time-slot / region indices (``topk_t`` indexes
                frames, or temporal groups in native video mode).
            sorted_by_time: caller guarantee that ``topk_t`` is non-decreasing along ``K`` for every
                batch row (e.g. ``idx.sort()`` over flat ``t * R + r`` indices).  Lets the
                ``qwen3_vl_4b`` backbone skip its GPU->CPU "needs sorting?" check.  Passing ``True``
                for unsorted ``topk_t`` is undefined behaviour (wrong attention segments).
        """
        frames = self._prepare_frames(frames)
        B = frames.shape[0]
        K = topk_t.shape[1]
        topk_t = topk_t.long()
        topk_r = topk_r.long()
        slot_frames = self._time_slot_frames(frames)
        patches, pos = extract_region_patches(slot_frames, topk_t, topk_r, self.grid_h, self.grid_w, self.patch_size)
        coords = self._coords(topk_t, topk_r)

        if self.backbone_name != "stub":
            enc = self._hf_backbone().encode(frames, patches, pos, topk_t, topk_r, sorted_by_time=sorted_by_time)
            return FovealOutput(
                region_tokens=enc.region_tokens, patch_tokens=enc.patch_tokens, coords_tyx=coords,
                deepstack_tokens=enc.deepstack_tokens, grid_thw=enc.grid_thw,
            )

        P = self.patches_per_region
        flat_patches = patches.reshape(B, K * P, -1)
        flat_pos = pos.reshape(B, K * P, 3)
        segment_ids = flat_pos[..., 0] if self.use_per_frame_varlen else None
        tokens = self.vit(flat_patches, flat_pos, segment_ids, self.attn_impl)  # [B, K*P, D]
        patch_tokens = tokens.view(B, K, P, -1)
        region_tokens = self.merger(patch_tokens, self.ph, self.pw)
        return FovealOutput(region_tokens=region_tokens, patch_tokens=patch_tokens, coords_tyx=coords)

    def _all_slots(self, frames: Tensor) -> tuple[Tensor, Tensor]:
        B, T = frames.shape[:2]
        R = self.num_regions
        S = self.num_time_slots(T)
        idx = torch.arange(S * R, device=frames.device).unsqueeze(0).expand(B, -1)
        return torch.div(idx, R, rounding_mode="floor"), idx % R

    def forward_dense(self, frames: Tensor) -> FovealOutput:
        """Encode *all* ``S * R`` regions through the sparse path (``K = S * R``)."""
        topk_t, topk_r = self._all_slots(frames)
        return self.forward(frames, topk_t, topk_r)

    def forward_native_dense(self, frames: Tensor) -> FovealOutput:
        """Independent dense reference: the backbone's own *native* dense forward.

        For HF backbones this calls the upstream model the way it is meant to be called (no
        sparse indexing, no custom attention packing) and re-orders its outputs into
        macro-region-major ``[B, S * R, ...]`` order, so it exposes packing / ordering bugs
        of the sparse path.  The stub has no separate native path and falls back to
        :meth:`forward_dense`.
        """
        frames = self._prepare_frames(frames)
        if self.backbone_name == "stub":
            return self.forward_dense(frames)
        hf = self._hf_backbone()
        if not hasattr(hf, "encode_native_dense"):
            return self.forward_dense(frames)
        enc = hf.encode_native_dense(frames)
        topk_t, topk_r = self._all_slots(frames)
        dev = enc.region_tokens.device
        return FovealOutput(
            region_tokens=enc.region_tokens, patch_tokens=enc.patch_tokens,
            coords_tyx=self._coords(topk_t.to(dev), topk_r.to(dev)),
            deepstack_tokens=enc.deepstack_tokens, grid_thw=enc.grid_thw,
        )

    def forward_rectangular_dense(self, frames: Tensor) -> FovealOutput:
        """Padding-free dense encoding of a (possibly non-square) clip at its own resolution.

        Unlike :meth:`forward_dense` the frames are NOT resized to ``native_size`` and there is
        no macro-region grid: every merged token is its own 1-token entry in native raster
        ``(t, y, x)`` order (``tokens_per_region = 1``).

        Args:
            frames: ``[B, T, 3, H, W]`` in ``[0, 1]`` with ``H`` and ``W`` divisible by
                ``2 * patch_size`` (e.g. ``224 x 384`` -> ``7 x 12 = 84`` merged tokens / frame).

        Returns:
            ``FovealOutput`` with ``N = S * Hm * Wm`` (``S`` time slots, ``Hm = H / (2p)``,
            ``Wm = W / (2p)``): ``region_tokens [B, N, 1, D_out]``, ``patch_tokens [B, N, 4, D_patch]``
            (the 2x2 patches of each merged token, row-major), ``coords_tyx [B, N, 3]`` merged-grid
            ``(t, y, x)``, ``deepstack_tokens`` (list of ``[B, N, 1, D_out]``, Qwen only) and
            ``grid_thw [B, 3] = [[S, Hp, Wp]] * B``.  Pass ``coords_tyx=out.coords_tyx[0]`` with
            ``tokens_per_region=1`` to the Qwen3-VL oracle.
        """
        if frames.dim() != 5:
            raise ValueError(f"frames must be [B, T, C, H, W], got {tuple(frames.shape)}")
        B, T, C, H, W = frames.shape
        unit = 2 * self.patch_size
        if H % unit or W % unit:
            raise ValueError(f"frame {H}x{W} must be divisible by 2 * patch_size = {unit}")
        if self.backbone_name == "stub":
            enc = self._stub_rectangular_dense(frames)
        else:
            hf = self._hf_backbone()
            if not hasattr(hf, "encode_rectangular_dense"):
                raise NotImplementedError(f"forward_rectangular_dense is not supported for {self.backbone_name!r}")
            enc = hf.encode_rectangular_dense(frames)
        region_tokens, deepstack, patch_tokens, grid_thw = enc
        S = self.num_time_slots(T)  # host-side (no device sync on grid_thw)
        Hm, Wm = H // unit, W // unit
        dev = region_tokens.device
        t = torch.arange(S, device=dev).view(S, 1, 1).expand(S, Hm, Wm)
        y = torch.arange(Hm, device=dev).view(1, Hm, 1).expand(S, Hm, Wm)
        x = torch.arange(Wm, device=dev).view(1, 1, Wm).expand(S, Hm, Wm)
        coords = torch.stack([t, y, x], dim=-1).reshape(1, S * Hm * Wm, 3).expand(B, -1, -1).contiguous()
        return FovealOutput(
            region_tokens=region_tokens, patch_tokens=patch_tokens, coords_tyx=coords,
            deepstack_tokens=deepstack, grid_thw=grid_thw,
        )

    def _stub_rectangular_dense(self, frames: Tensor) -> tuple[Tensor, None, Tensor, Tensor]:
        """Stub patch-embed + transformer + 2x2 merger over the full ``(Hp, Wp)`` grid of each slot."""
        B, T, C, H, W = frames.shape
        p = self.patch_size
        Hp, Wp = H // p, W // p
        slot_frames = self._time_slot_frames(frames)
        S = slot_frames.shape[1]
        # Each time slot is one "region" covering the whole frame: row-major patches + (t, y, x).
        topk_t = torch.arange(S, device=frames.device).unsqueeze(0).expand(B, S)
        topk_r = torch.zeros_like(topk_t)
        patches, pos = extract_region_patches(slot_frames, topk_t, topk_r, 1, 1, p)  # [B, S, Hp*Wp, .]
        N = S * Hp * Wp
        flat_pos = pos.reshape(B, N, 3)
        segment_ids = flat_pos[..., 0] if self.use_per_frame_varlen else None
        tokens = self.vit(patches.reshape(B, N, -1), flat_pos, segment_ids, self.attn_impl)  # [B, N, D]
        tokens = tokens.view(B, S, Hp * Wp, -1)
        merged = self.merger(tokens, Hp, Wp)  # [B, S, Hm*Wm, D] raster order
        Hm, Wm = Hp // 2, Wp // 2
        D = tokens.shape[-1]
        win = tokens.view(B, S, Hm, 2, Wm, 2, D).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, S * Hm * Wm, 4, D)
        grid_thw = torch.tensor([[S, Hp, Wp]], device=frames.device).repeat(B, 1)
        return merged.reshape(B, S * Hm * Wm, 1, -1), None, win, grid_thw

    def dense_region_tokens(self, frames: Tensor) -> Tensor:
        """Dense merged tokens reshaped to ``[B, S, R, 4, D_fov]``."""
        B, T = frames.shape[:2]
        out = self.forward_dense(frames)
        return out.region_tokens.view(B, self.num_time_slots(T), self.num_regions, self.tokens_per_region, -1)


# --------------------------------------------------------------------------------------
# Lazy Hugging Face backbones
# --------------------------------------------------------------------------------------


class _Encoded(NamedTuple):
    region_tokens: Tensor
    patch_tokens: Tensor
    deepstack_tokens: list[Tensor] | None = None
    grid_thw: Tensor | None = None


class _HFBackbone:
    out_dim: int = 0

    def encode(
        self, frames: Tensor, patches: Tensor, pos: Tensor, topk_t: Tensor, topk_r: Tensor,
        sorted_by_time: bool = False,
    ) -> _Encoded:  # pragma: no cover - interface
        raise NotImplementedError


def _scatter_dense_to_selected(dense: Tensor, owner: SparseFovealViT, topk_t: Tensor, topk_r: Tensor, ph: int, pw: int) -> Tensor:
    """``dense [B, T, Hp, Wp, D]`` patch grid (global raster order) -> ``[B, K, ph*pw, D]``.

    Rows are the requested ``(topk_t, topk_r)`` regions in the given order; patches are
    row-major inside each region.
    """
    B, T, Hp, Wp, D = dense.shape
    gh, gw = owner.grid_h, owner.grid_w
    reg = dense.reshape(B, T, gh, ph, gw, pw, D).permute(0, 1, 2, 4, 3, 5, 6)
    b_idx = torch.arange(B, device=dense.device).view(B, 1).expand_as(topk_t)
    sel = reg[b_idx, topk_t, torch.div(topk_r, gw, rounding_mode="floor"), topk_r % gw]
    return sel.reshape(B, topk_t.shape[1], ph * pw, D)


def _raster_to_region_major(dense: Tensor, gh: int, gw: int) -> Tensor:
    """``[B, S, Hp, Wp, D]`` raster grid -> ``[B, S * gh * gw, (Hp/gh) * (Wp/gw), D]``."""
    B, S, Hp, Wp, D = dense.shape
    ph, pw = Hp // gh, Wp // gw
    x = dense.reshape(B, S, gh, ph, gw, pw, D).permute(0, 1, 2, 4, 3, 5, 6)
    return x.reshape(B, S * gh * gw, ph * pw, D)


def _merge_2x2_mean(patch_tokens: Tensor, ph: int, pw: int) -> Tensor:
    B, K, P, D = patch_tokens.shape
    x = patch_tokens.reshape(B, K, ph // 2, 2, pw // 2, 2, D).mean(dim=(3, 5))
    return x.reshape(B, K, (ph // 2) * (pw // 2), D)


def _last_hidden(out: Any) -> Tensor:
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


class _OneVisionBackbone(_HFBackbone):
    """Lazy ``lmms-lab-encoder/onevision-encoder-large`` adapter.

    OneVision-Encoder natively consumes sparse codec-style patch layouts with 3D RoPE
    (4:6:6 split over t/h/w).  When the remote-code ``forward`` exposes ``visible_indices``
    the selected patch indices are passed and only those patches are encoded.

    **Upstream quirk (handled here):** ``modeling_onevision_encoder.py`` only gathers the
    patches at ``visible_indices`` when ``num_visible != total_patches``.  With a *full* keep
    the indices are silently ignored and the hidden states come back in global raster order
    ``[B, T*Hp*Wp, D]``, not in the macro-region-major order we asked for.  So a full keep
    (or a model without a sparse argument) runs the native dense forward *without*
    ``visible_indices`` and gathers the requested regions from the raster grid explicitly;
    ``visible_indices`` is passed only in true sparse mode (``K * P < T * Hp * Wp``), where
    upstream does honour the order.

    Args:
        model: optional pre-built module (tests / custom checkpoints); otherwise loaded with
            ``AutoModel.from_pretrained(model_id, trust_remote_code=True)``.
    """

    def __init__(self, model_id: str, owner: SparseFovealViT, model: nn.Module | None = None) -> None:
        if model is None:  # pragma: no cover - requires HF download
            from transformers import AutoModel

            model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        self.owner = owner
        self.model = model.eval()
        self.model.requires_grad_(False)
        cfg = getattr(self.model, "config", None)
        self.out_dim = int(getattr(cfg, "hidden_size", owner.embed_dim))
        self.hf_patch = int(getattr(cfg, "patch_size", owner.patch_size))
        params = inspect.signature(self.model.forward).parameters
        self.sparse_kw = next((n for n in ("visible_indices", "patch_positions") if n in params), None)
        mean = getattr(cfg, "image_mean", (0.48145466, 0.4578275, 0.40821073))
        std = getattr(cfg, "image_std", (0.26862954, 0.26130258, 0.27577711))
        self.mean = torch.tensor(mean).view(1, 3, 1, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1, 1)
        if self.hf_patch != owner.patch_size:
            warnings.warn(f"OneVision patch size {self.hf_patch} != grid patch size {owner.patch_size}")

    def _video(self, frames: Tensor) -> Tensor:
        target_dev = frames.device
        target_dtype = torch.bfloat16 if (target_dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        cur_p = next(self.model.parameters(), None)
        if cur_p is not None and (cur_p.device != target_dev or cur_p.dtype != target_dtype):
            self.model.to(device=target_dev, dtype=target_dtype)
        video = frames.permute(0, 2, 1, 3, 4)  # [B, C, T, H, W]
        video = (video - self.mean.to(target_dev)) / self.std.to(target_dev)
        return video.to(target_dtype)

    def _dense_hidden(self, video: Tensor) -> Tensor:
        """Native dense forward (no ``visible_indices``) -> raster grid ``[B, T, Hp, Wp, D]``."""
        o = self.owner
        B, C, T = video.shape[:3]
        Hp = Wp = o.native_size // o.patch_size
        N = T * Hp * Wp
        hidden: Tensor | None
        try:
            hidden = _last_hidden(self.model(pixel_values=video))
        except Exception as e:  # noqa: BLE001 - model without native video support
            warnings.warn(f"OneVision native video forward failed ({e!r}); using per-frame image forward")
            hidden = None
        if hidden is None or hidden.dim() != 3 or hidden.shape[1] < N:
            imgs = video.permute(0, 2, 1, 3, 4).reshape(B * T, C, o.native_size, o.native_size)
            hidden = _last_hidden(self.model(pixel_values=imgs))
            return hidden[:, -Hp * Wp:].reshape(B, T, Hp, Wp, -1)
        return hidden[:, -N:].reshape(B, T, Hp, Wp, -1)

    @torch.no_grad()
    def encode_native_dense(self, frames: Tensor) -> _Encoded:
        o = self.owner
        hidden = self._dense_hidden(self._video(frames))
        patch_tokens = _raster_to_region_major(hidden, o.grid_h, o.grid_w)  # [B, T*R, P, D]
        return _Encoded(_merge_2x2_mean(patch_tokens, o.ph, o.pw).float(), patch_tokens.float())

    encode_native = encode_native_dense  # alias used by scripts/run_p0_p1_real_eval.py

    @torch.no_grad()
    def encode(self, frames, patches, pos, topk_t, topk_r, sorted_by_time: bool = False) -> _Encoded:
        del sorted_by_time  # OneVision passes explicit indices; no packing order to check
        o = self.owner
        video = self._video(frames)
        dev = video.device
        B, K = topk_t.shape
        P = o.patches_per_region
        Hp = Wp = o.native_size // o.patch_size
        T = frames.shape[1]
        full_keep = K * P >= T * Hp * Wp
        if self.sparse_kw is not None and not full_keep:
            flat_pos = pos.reshape(B, K * P, 3).to(dev)
            if self.sparse_kw == "visible_indices":
                arg = flat_pos[..., 0] * (Hp * Wp) + flat_pos[..., 1] * Wp + flat_pos[..., 2]
            else:
                arg = flat_pos
            hidden = _last_hidden(self.model(pixel_values=video, **{self.sparse_kw: arg}))
            if hidden.shape[1] == K * P:
                patch_tokens = hidden.reshape(B, K, P, -1)
                return _Encoded(_merge_2x2_mean(patch_tokens, o.ph, o.pw).float(), patch_tokens.float())
            warnings.warn("OneVision sparse forward returned unexpected token count; using dense fallback")
        # Full keep / no sparse argument: native dense forward WITHOUT visible_indices (upstream
        # would otherwise skip its gather and return raster order), then explicit raster gather.
        hidden = self._dense_hidden(video)
        patch_tokens = _scatter_dense_to_selected(hidden, o, topk_t.to(dev), topk_r.to(dev), o.ph, o.pw)
        return _Encoded(_merge_2x2_mean(patch_tokens, o.ph, o.pw).float(), patch_tokens.float())


def _qwen_vision_helpers() -> tuple[Callable[..., Any] | None, Callable[..., Any] | None]:
    """``(get_vision_interpolation_indices_and_weights, get_vision_position_ids)`` if available."""
    import importlib

    for mod in ("transformers.vision_utils", "transformers.models.qwen3_vl.modeling_qwen3_vl"):
        try:
            m = importlib.import_module(mod)
        except Exception:  # noqa: BLE001
            continue
        interp = getattr(m, "get_vision_interpolation_indices_and_weights", None)
        posf = getattr(m, "get_vision_position_ids", None)
        if interp is not None and posf is not None:
            return interp, posf
    return None, None


class _Qwen3VLBackbone(_HFBackbone):
    """Lazy Qwen3-VL vision tower with sparse patch indexing + per-slot varlen attention.

    The tower's patch embedding, interpolated absolute position embedding and 2D RoPE are
    computed for the full per-time-slot grid, then *indexed* down to the selected patches
    (in Qwen's 2x2 merge-window order so the native merger stays valid).  ``cu_seqlens``
    delimit time slots, so each slot's selected patches attend only among themselves, which
    is the native layout: a ``[T_g, Hp, Wp]`` video is attended temporal-patch by temporal-patch.

    * Image mode (default): every frame is duplicated over ``temporal_patch_size``.
    * Native video mode (``owner.native_video_mode``): frames ``(2g, 2g+1)`` form the
      temporal patch of group ``g``.
    * DeepStack: the intermediate features of the ``v.deepstack_visual_indexes`` layers are
      merged by ``v.deepstack_merger_list`` and returned per region (``[B, K, 4, D_out]``).
    * Gradients: the tower is frozen at load.  The patch-embed/blocks pass runs under
      ``no_grad`` only while none of its parameters requires grad; ``v.merger`` and the
      DeepStack mergers always run outside ``no_grad`` so merger-only / adapter training works.

    Args:
        visual: optional pre-built ``Qwen3VLVisionModel`` (tests / custom checkpoints).
    """

    def __init__(self, model_id: str, owner: SparseFovealViT, visual: nn.Module | None = None) -> None:
        if visual is None:  # pragma: no cover - requires HF download
            import transformers

            cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
            if cls is None:
                raise ImportError("transformers with Qwen3-VL support is required for backbone='qwen3_vl_4b'")
            full = cls.from_pretrained(model_id, torch_dtype="auto")
            visual = getattr(getattr(full, "model", full), "visual", None) or getattr(full, "visual")
            del full
        self.owner = owner
        self.visual = visual.eval()
        self.visual.requires_grad_(False)
        vcfg = self.visual.config
        self.hf_patch = int(getattr(vcfg, "patch_size", 16))
        self.tps = int(getattr(vcfg, "temporal_patch_size", 2))
        self.merge = int(getattr(vcfg, "spatial_merge_size", 2))
        self.out_dim = int(getattr(vcfg, "out_hidden_size", getattr(vcfg, "hidden_size", owner.embed_dim)))
        if self.hf_patch != owner.patch_size or self.merge != 2:
            raise ValueError("Qwen3-VL adapter expects patch_size == grid patch size and spatial_merge_size == 2")
        owner.temporal_patch_size = self.tps

    # ------------------------------------------------------------------ helpers
    def _prepare(self, frames: Tensor) -> tuple[torch.device, torch.dtype]:
        v = self.visual
        target_dev = frames.device
        target_dtype = torch.bfloat16 if (target_dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        cur_p = next(v.parameters())
        trainable = any(p.requires_grad for p in v.parameters())
        if cur_p.device != target_dev:
            v.to(device=target_dev)
        if cur_p.dtype != target_dtype and not trainable:  # never recast trainable params
            v.to(dtype=target_dtype)
        return target_dev, v.patch_embed.proj.weight.dtype

    def _patch_view(self, frames: Tensor) -> tuple[Tensor, int]:
        """``[B, T, C, H, W]`` -> (un-normalised strided VIEW
        ``[B*S, Hp/m, Wp/m, m, m, C, tps, p, p]``, ``S``) - no copy in image mode.

        Index ``[slot, wy, wx, iy, ix]`` is the patch at row ``wy*m + iy``, col ``wx*m + ix`` of
        time slot ``slot``; flattening dims 1..4 gives Qwen's merge-window order.
        """
        o = self.owner
        p, m, tps = self.hf_patch, self.merge, self.tps
        B, T, C, H, W = frames.shape
        Hp, Wp = H // p, W // p
        if o.native_video_mode:
            g = pair_frames_temporal(frames, tps)  # [B, S, tps, C, H, W]
        else:
            g = frames.unsqueeze(2).expand(B, T, tps, C, H, W)  # duplicated frame (stride 0)
        S = g.shape[1]
        g = g.reshape(B, S, tps, C, Hp // m, m, p, Wp // m, m, p).permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
        return g.reshape(B * S, Hp // m, Wp // m, m, m, C, tps, p, p), S

    def _patchify(self, frames: Tensor, dtype: torch.dtype) -> tuple[Tensor, int]:
        """``[B, T, C, H, W]`` -> (``[B*S*Hp*Wp, C*tps*p*p]`` in Qwen merge-window order, ``S``).

        ``Hp, Wp = H // p, W // p`` (``native_size`` for prepared square frames; any
        ``m * p``-divisible size for :meth:`encode_rectangular_dense`).
        """
        g, S = self._patch_view(frames)
        x = (g - 0.5) / 0.5  # Qwen normalisation (mean = std = 0.5)
        return x.reshape(-1, math.prod(x.shape[5:])).to(dtype), S

    def _gather_patches(self, frames: Tensor, gidx: Tensor, dtype: torch.dtype, Hp: int, Wp: int) -> tuple[Tensor, int]:
        """Exactly ``_patchify(frames)[0][gidx]`` without materialising the full clip's patches."""
        m = self.merge
        g, S = self._patch_view(frames)
        hw = Hp * Wp
        slot = torch.div(gidx, hw, rounding_mode="floor")
        local = gidx - slot * hw
        win = torch.div(local, m * m, rounding_mode="floor")
        inner = local - win * (m * m)
        Wm = Wp // m
        wy = torch.div(win, Wm, rounding_mode="floor")
        wx = win - wy * Wm
        iy = torch.div(inner, m, rounding_mode="floor")
        ix = inner - iy * m
        sel = (g[slot, wy, wx, iy, ix] - 0.5) / 0.5  # [N, C, tps, p, p]
        return sel.reshape(gidx.numel(), -1).to(dtype), S

    def _position_embeddings(
        self, grid_thw: Tensor, gidx: Tensor | None, hidden: Tensor
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Add the interpolated absolute position embedding and build RoPE (cos, sin) for ``gidx``."""
        v = self.visual

        eff_grid = grid_thw
        eff_idx = gidx
        if gidx is not None and grid_thw.shape[0] > 1 and bool((grid_thw == grid_thw[:1]).all()):
            single_grid = grid_thw[:1]
            frame_tokens = int(single_grid[0].prod().item())
            if frame_tokens > 0:
                eff_grid = single_grid
                eff_idx = torch.remainder(gidx, frame_tokens)

        def sel(x: Tensor) -> Tensor:
            return x if eff_idx is None else x[eff_idx]

        interp_fn, posid_fn = _qwen_vision_helpers()
        if interp_fn is not None and (hasattr(v, "rotary_emb") or hasattr(v, "rotary_pos_emb")):
            interp_params = inspect.signature(interp_fn).parameters
            interp_kw: dict[str, Any] = {
                "num_grid_per_side": v.num_grid_per_side,
                "mode": getattr(v, "interpolation_mode", "bilinear"),
                "align_corners": getattr(v, "interpolation_align_corners", False),
                "spatial_merge_size": v.config.spatial_merge_size,
            }
            if "kwargs" in interp_params:
                interp_kw["kwargs"] = {}
            interp_kw = {k: val for k, val in interp_kw.items() if k in interp_params}
            interp_indices, interp_weights = interp_fn(eff_grid, **interp_kw)

            posid_params = inspect.signature(posid_fn).parameters
            posid_kw: dict[str, Any] = {}
            if "kwargs" in posid_params:
                posid_kw["kwargs"] = {}
            position_ids = posid_fn(eff_grid, v.spatial_merge_size, **posid_kw)
            pos_embeds = (v.pos_embed(sel(interp_indices)) * sel(interp_weights)[:, :, None]).sum(1)
            hidden = hidden + pos_embeds.to(hidden.dtype)
            if hasattr(v, "rotary_emb"):  # variants whose rotary module returns (cos, sin)
                return hidden, v.rotary_emb(hidden, sel(position_ids))
            rot = v.rotary_pos_emb(sel(position_ids)).reshape(hidden.shape[0], -1)
        else:  # transformers 4.x
            pos_embeds = v.fast_pos_embed_interpolate(eff_grid) if hasattr(v, "fast_pos_embed_interpolate") else None
            if pos_embeds is not None:
                hidden = hidden + sel(pos_embeds.reshape(-1, hidden.shape[-1])).to(hidden.dtype)
            rot = sel(v.rot_pos_emb(eff_grid).reshape(int(eff_grid.prod(-1).sum()), -1))
        emb = torch.cat([rot, rot], dim=-1)
        return hidden, (emb.cos(), emb.sin())

    def _block_kwargs(self, cu_seqlens: Tensor, max_seqlen: int, position_embeddings: Any) -> dict[str, Any]:
        params = inspect.signature(self.visual.blocks[0].forward).parameters
        kw: dict[str, Any] = {"cu_seqlens": cu_seqlens, "position_embeddings": position_embeddings}
        if "max_seqlen" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kw["max_seqlen"] = max_seqlen
        return kw

    def _tower_frozen(self) -> bool:
        v = self.visual
        mods = [v.patch_embed, v.blocks] + ([v.pos_embed] if hasattr(v, "pos_embed") else [])
        return not any(p.requires_grad for mod in mods for p in mod.parameters())

    def _deepstack_layers(self) -> list[int]:
        v = self.visual
        if not hasattr(v, "deepstack_visual_indexes") or not hasattr(v, "deepstack_merger_list"):
            return []
        return [int(i) for i in v.deepstack_visual_indexes]

    # ------------------------------------------------------------------ sparse
    def encode(self, frames, patches, pos, topk_t, topk_r, sorted_by_time: bool = False) -> _Encoded:
        o, v = self.owner, self.visual
        dev, dtype = self._prepare(frames)
        B, K = topk_t.shape
        p, m = self.hf_patch, self.merge
        Hp = Wp = o.native_size // p
        P = o.patches_per_region
        frames = frames.to(dev)
        S = o.num_time_slots(frames.shape[1])
        grid_thw = torch.tensor([[1, Hp, Wp]], device=dev).repeat(B * S, 1)

        # Index of each selected patch in merge-window order within its time slot.
        py, px = pos[..., 1].to(dev), pos[..., 2].to(dev)  # [B, K, P] (row-major in region)
        win = (py // m) * (Wp // m) + (px // m)
        inner = (py % m) * m + (px % m)
        local = win * (m * m) + inner
        order = torch.argsort(local, dim=-1)  # region patches -> merge-window order
        local = torch.gather(local, -1, order)
        frame_id = torch.arange(B, device=dev).view(B, 1) * S + topk_t.to(dev)  # [B, K]
        # Per-slot contiguous ordering for cu_seqlens even if caller passed unsorted topk_t.
        flat_frame = frame_id.reshape(-1)
        # ``sorted_by_time`` skips this GPU->CPU sync (caller guarantees non-decreasing topk_t;
        # frame_id = b * S + t is then globally non-decreasing too).
        if sorted_by_time or flat_frame.numel() <= 1:
            need_sort = False
        else:
            need_sort = bool((flat_frame[1:] < flat_frame[:-1]).any())
        if need_sort:
            region_order = torch.argsort(flat_frame, stable=True)
            inv_order = torch.empty_like(region_order)
            inv_order[region_order] = torch.arange(region_order.numel(), device=dev)
            frame_sorted = flat_frame[region_order]
            local_sorted = local.reshape(B * K, -1)[region_order]
        else:
            frame_sorted = flat_frame
            local_sorted = local.reshape(B * K, -1)
        gidx = (frame_sorted.unsqueeze(-1) * (Hp * Wp) + local_sorted).reshape(-1)

        seg = frame_sorted.unsqueeze(-1).expand(-1, P).reshape(-1)
        _, counts = torch.unique_consecutive(seg, return_counts=True)
        cu_seqlens = F.pad(torch.cumsum(counts, 0), (1, 0)).to(torch.int32)
        max_seqlen = int(counts.max().item())  # one int for flash-attn varlen (single sync)
        ds_layers = self._deepstack_layers()
        ds_hidden: list[tuple[int, Tensor]] = []

        ctx = torch.no_grad() if self._tower_frozen() else contextlib.nullcontext()
        with ctx:
            # Gather BEFORE patch_embed (and before normalising / materialising the clip's
            # patches) so dropped patches never pay memory or embedding compute.
            sel_patches, _ = self._gather_patches(frames, gidx, dtype, Hp, Wp)
            hidden = v.patch_embed(sel_patches)
            hidden, position_embeddings = self._position_embeddings(grid_thw, gidx, hidden)
            blk_kw = self._block_kwargs(cu_seqlens, max_seqlen, position_embeddings)
            for layer_num, blk in enumerate(v.blocks):
                hidden = blk(hidden, **blk_kw)
                if layer_num in ds_layers:
                    ds_hidden.append((ds_layers.index(layer_num), hidden))
        # Mergers outside no_grad: a trainable merger / DeepStack merger receives gradients.
        merged = v.merger(hidden)  # [B*K*4, out_dim]
        deepstack = [v.deepstack_merger_list[i](h) for i, h in ds_hidden]

        def regions(x: Tensor, n: int) -> Tensor:
            x = x.reshape(B * K, n, -1)
            return x[inv_order] if need_sort else x

        patch_tokens = regions(hidden, P)
        # Back to row-major patch order inside each region (FovealOutput contract).
        inv_p = torch.argsort(order.reshape(B * K, P), dim=-1)
        patch_tokens = torch.gather(patch_tokens, 1, inv_p.unsqueeze(-1).expand_as(patch_tokens))
        region_tokens = regions(merged, P // 4)
        ds_out = [regions(d, P // 4).reshape(B, K, P // 4, -1).float() for d in deepstack]
        native_grid = torch.tensor([[S, Hp, Wp]], device=dev).repeat(B, 1)
        return _Encoded(
            region_tokens.reshape(B, K, P // 4, -1).float(),
            patch_tokens.reshape(B, K, P, -1).float(),
            ds_out or None,
            native_grid,
        )

    # ------------------------------------------------------------------ native
    @torch.no_grad()
    def encode_native_dense(self, frames: Tensor) -> _Encoded:
        """Standard ``Qwen3VLVisionModel.forward(pixel_values, grid_thw)`` on the whole clip.

        ``pooler_output`` (merged tokens), ``last_hidden_state`` (patch tokens) and
        ``deepstack_features`` are remapped from Qwen's frame-wide merge-window order to
        macro-region-major ``[B, S*R, ...]`` order (patches row-major inside each region).
        """
        o, v = self.owner, self.visual
        dev, dtype = self._prepare(frames)
        B = frames.shape[0]
        p, m = self.hf_patch, self.merge
        Hp = Wp = o.native_size // p
        Hm, Wm = Hp // m, Wp // m
        flat_all, S = self._patchify(frames.to(dev), dtype)
        grid_thw = torch.tensor([[S, Hp, Wp]], device=dev).repeat(B, 1)
        merged, patch, deepstack = self._run_native(flat_all, grid_thw)

        gh, gw = o.grid_h, o.grid_w

        def merged_to_regions(x: Tensor) -> Tensor:  # [B*S*Hm*Wm, D] -> [B, S*R, 4, D]
            return _raster_to_region_major(x.reshape(B, S, Hm, Wm, -1), gh, gw)

        patch_grid = patch.reshape(B, S, Hm, Wm, m, m, -1).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, S, Hp, Wp, -1)
        return _Encoded(
            merged_to_regions(merged).float(),
            _raster_to_region_major(patch_grid, gh, gw).float(),
            [merged_to_regions(d).float() for d in deepstack] or None,
            grid_thw,
        )

    encode_native = encode_native_dense  # alias used by scripts/run_p0_p1_real_eval.py

    def _run_native(self, flat_all: Tensor, grid_thw: Tensor) -> tuple[Tensor, Tensor, list[Tensor]]:
        """Unmodified ``visual(pixel_values, grid_thw)`` -> (merged, pre-merger patch, DeepStack)."""
        v = self.visual
        captured: dict[str, Tensor] = {}

        def _hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            captured["patch"] = args[0]

        handle = v.merger.register_forward_pre_hook(_hook)
        try:
            out = v(flat_all, grid_thw=grid_thw)
        finally:
            handle.remove()
        if getattr(out, "pooler_output", None) is not None:
            merged = out.pooler_output
            deepstack = list(getattr(out, "deepstack_features", None) or [])
        elif isinstance(out, (tuple, list)):  # transformers 4.x: (merged, deepstack_features)
            merged = out[0]
            deepstack = list(out[1]) if len(out) > 1 and out[1] is not None else []
        else:
            merged, deepstack = out, []
        patch = captured.get("patch")
        if patch is None:
            patch = _last_hidden(out)
        return merged, patch, deepstack

    @torch.no_grad()
    def encode_rectangular_dense(self, frames: Tensor) -> tuple[Tensor, list[Tensor] | None, Tensor, Tensor]:
        """Native dense forward of a non-square clip at its own resolution (no letterbox, no resize).

        ``frames [B, T, 3, H, W]`` with ``H, W`` divisible by ``hf_patch * merge``; the clip is
        patchified at ``(Hp, Wp) = (H / p, W / p)`` (``owner.native_video_mode`` respected) and
        run through the unmodified ``visual(pixel_values, grid_thw=[[S, Hp, Wp]] * B)``.

        Returns:
            ``(region_tokens [B, N, 1, D_out], deepstack (list of [B, N, 1, D_out]) | None,
            patch_tokens [B, N, 4, D_patch], grid_thw [B, 3])`` with ``N = S * Hm * Wm`` merged
            tokens in Qwen's native raster ``(t, y, x)`` order.
        """
        dev, dtype = self._prepare(frames)
        B, T, C, H, W = frames.shape
        p, m = self.hf_patch, self.merge
        if H % (p * m) or W % (p * m):
            raise ValueError(f"frame {H}x{W} must be divisible by patch_size * merge = {p * m}")
        Hp, Wp = H // p, W // p
        flat_all, S = self._patchify(frames.to(dev), dtype)
        grid_thw = torch.tensor([[S, Hp, Wp]], device=dev).repeat(B, 1)
        merged, patch, deepstack = self._run_native(flat_all, grid_thw)
        N = S * (Hp // m) * (Wp // m)
        return (
            merged.reshape(B, N, 1, -1).float(),
            [d.reshape(B, N, 1, -1).float() for d in deepstack] or None,
            patch.reshape(B, N, m * m, -1).float(),
            grid_thw,
        )


# --------------------------------------------------------------------------------------
# Day-1 sanity check
# --------------------------------------------------------------------------------------


def _centered_cos(x: Tensor, ref: Tensor, mu: Tensor) -> Tensor:
    return F.cosine_similarity(x - mu, ref - mu, dim=-1)


def _rel_l2(x: Tensor, ref: Tensor) -> Tensor:
    return (x - ref).norm(dim=-1) / (ref.norm(dim=-1) + 1e-8)


@torch.no_grad()
def evaluate_sparse_retention(
    vit: SparseFovealViT,
    frames: Tensor,
    keep_ratios: Sequence[float] = (1.0, 0.5, 0.25, 0.21),
    seed: int = 0,
    selector: Callable[[int, int, int, torch.Generator], Tensor] | None = None,
) -> dict[float, dict[str, float]]:
    """Sparse forward vs an independent *native dense* reference on the kept regions.

    For each keep ratio a random (or ``selector``-provided) subset of ``(t, r)`` regions is
    encoded sparsely; their tokens are compared with the same regions' tokens from
    ``vit.forward_native_dense`` (the backbone's own dense forward, remapped to region order;
    the stub falls back to ``forward_dense``).  A keep ratio just below 1 (e.g. 0.998, one
    dropped region) catches discontinuities between the full-keep and sparse code paths.

    Metrics per keep ratio:

    * ``region_cos`` / ``region_cos_min`` / ``patch_cos``: plain cosine (mean / min / mean).
    * ``region_cos_centered`` / ``patch_cos_centered``: cosine after subtracting the dense
      per-time-slot mean token (removes shared-direction inflation of plain cosine).
    * ``region_rel_l2`` / ``patch_rel_l2``: mean ``||sparse - dense|| / (||dense|| + 1e-8)``.
    * ``region_norm_ratio``: mean ``||sparse|| / (||dense|| + 1e-8)``.
    * ``patch_top1_retrieval``: fraction of kept patches whose most cosine-similar dense patch
      of the same time slot is their own dense counterpart (exact ties count as correct).
    * ``deepstack_cos`` (only when the backbone returns DeepStack features).
    * ``k``: number of kept regions.
    """
    was_training = vit.training
    vit.eval()
    frames = vit._prepare_frames(frames)
    B, T = frames.shape[:2]
    R = vit.num_regions
    S = vit.num_time_slots(T)
    N = S * R
    tpr, P = vit.tokens_per_region, vit.patches_per_region
    dense = vit.forward_native_dense(frames)
    dense_regions = dense.region_tokens.float().reshape(B, N, tpr, -1)
    dense_patches = dense.patch_tokens.float().reshape(B, N, P, -1)
    dev = dense_regions.device
    mu_r = dense_regions.reshape(B, S, R * tpr, -1).mean(dim=2)  # [B, S, D]
    mu_p = dense_patches.reshape(B, S, R * P, -1).mean(dim=2)
    dense_p_unit = F.normalize(dense_patches.reshape(B, S, R * P, -1), dim=-1)
    dense_ds = [d.float().reshape(B, N, tpr, -1) for d in (dense.deepstack_tokens or [])]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    results: dict[float, dict[str, float]] = {}
    for ratio in keep_ratios:
        k = max(1, min(N, int(round(ratio * N))))
        if selector is not None:
            idx = selector(B, N, k, gen).to(frames.device)
        else:
            idx = torch.stack([torch.randperm(N, generator=gen)[:k] for _ in range(B)]).to(frames.device)
        idx, _ = idx.sort(dim=-1)
        out = vit(frames, torch.div(idx, R, rounding_mode="floor"), idx % R)
        idx = idx.to(dev)
        t_idx = torch.div(idx, R, rounding_mode="floor")
        gi = idx.view(B, k, 1, 1)
        ref_r = torch.gather(dense_regions, 1, gi.expand(-1, -1, *dense_regions.shape[2:]))
        ref_p = torch.gather(dense_patches, 1, gi.expand(-1, -1, *dense_patches.shape[2:]))
        sp_r = out.region_tokens.float().to(dev)
        sp_p = out.patch_tokens.float().to(dev)
        b_idx = torch.arange(B, device=dev).view(B, 1).expand(B, k)
        m_r = mu_r[b_idx, t_idx].unsqueeze(2)  # [B, k, 1, D]
        m_p = mu_p[b_idx, t_idx].unsqueeze(2)
        cos_r = F.cosine_similarity(sp_r, ref_r, dim=-1)
        cos_p = F.cosine_similarity(sp_p, ref_p, dim=-1)

        correct, total = 0, 0
        sp_unit = F.normalize(sp_p, dim=-1)
        for b in range(B):
            for s in torch.unique(t_idx[b]).tolist():
                sel = t_idx[b] == s
                q = sp_unit[b, sel].reshape(-1, sp_unit.shape[-1])  # [n*P, D]
                target = ((idx[b, sel] % R).unsqueeze(-1) * P + torch.arange(P, device=dev)).reshape(-1)
                sims = q @ dense_p_unit[b, s].T  # [n*P, R*P]
                own = sims.gather(1, target.unsqueeze(1)).squeeze(1)
                correct += int((own >= sims.max(dim=1).values - 1e-6).sum())
                total += int(q.shape[0])

        res = {
            "region_cos": float(cos_r.mean()),
            "region_cos_min": float(cos_r.min()),
            "patch_cos": float(cos_p.mean()),
            "region_cos_centered": float(_centered_cos(sp_r, ref_r, m_r).mean()),
            "patch_cos_centered": float(_centered_cos(sp_p, ref_p, m_p).mean()),
            "region_rel_l2": float(_rel_l2(sp_r, ref_r).mean()),
            "patch_rel_l2": float(_rel_l2(sp_p, ref_p).mean()),
            "region_norm_ratio": float((sp_r.norm(dim=-1) / (ref_r.norm(dim=-1) + 1e-8)).mean()),
            "patch_top1_retrieval": correct / max(1, total),
            "k": float(k),
        }
        if dense_ds and out.deepstack_tokens:
            ds_cos = [
                F.cosine_similarity(
                    sd.float().to(dev), torch.gather(dd, 1, gi.expand(-1, -1, *dd.shape[2:])), dim=-1
                ).mean()
                for sd, dd in zip(out.deepstack_tokens, dense_ds)
            ]
            res["deepstack_cos"] = float(torch.stack(ds_cos).mean())
        results[float(ratio)] = res
    vit.train(was_training)
    return results
