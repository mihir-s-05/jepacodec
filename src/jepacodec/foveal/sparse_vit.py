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

import inspect
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Sequence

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
]


@dataclass
class FovealOutput:
    """Foveal tokens for the ``K`` selected regions.

    Attributes:
        region_tokens: ``[B, K, 4, D_fov]`` tokens after the 2x2 spatial merger.
        patch_tokens: ``[B, K, P_r, D_fov]`` raw per-patch tokens (row-major inside the region).
        coords_tyx: ``[B, K, 3]`` ``(t, region_row, region_col)`` of each selected region.
    """

    region_tokens: Tensor
    patch_tokens: Tensor
    coords_tyx: Tensor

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


class SparseFovealViT(nn.Module):
    """Native-resolution sparse ViT over the routed ``(t, r)`` macro-regions.

    Args:
        cfg: ``FovealConfig`` (``backbone``, ``model_id``, ``embed_dim``, ``depth``,
            ``num_heads``, ``use_per_frame_varlen``).
        grid_cfg: ``GridConfig`` (``native_size``, ``patch_size``, ``grid_h``, ``grid_w``).
        attn_impl: per-frame attention implementation: ``"mask"`` | ``"padded"`` | ``"flash_varlen"``.
        device / dtype: forwarded to the lazy HF loaders.
    """

    def __init__(
        self,
        cfg: "FovealConfig | Any" = None,
        grid_cfg: "GridConfig | Any" = None,
        attn_impl: str = "padded",
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.backbone_name: str = str(_cfg(cfg, "backbone", "stub"))
        self.model_id: str | None = _cfg(cfg, "model_id", None)
        self.embed_dim = int(_cfg(cfg, "embed_dim", 1024))
        self.depth = int(_cfg(cfg, "depth", 24))
        self.num_heads = int(_cfg(cfg, "num_heads", 16))
        self.use_per_frame_varlen = bool(_cfg(cfg, "use_per_frame_varlen", True))
        self.attn_impl = attn_impl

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

    def _hf_backbone(self) -> "_HFBackbone":
        if self._hf is None:
            if self.backbone_name == "onevision_large":
                self._hf = _OneVisionBackbone(self.model_id or "lmms-lab-encoder/onevision-encoder-large", self)
            else:
                self._hf = _Qwen3VLBackbone(self.model_id or "Qwen/Qwen3-VL-4B-Instruct", self)
        return self._hf

    # --------------------------------------------------------------- forward
    def forward(self, frames: Tensor, topk_t: Tensor, topk_r: Tensor) -> FovealOutput:
        """Encode only the selected regions.

        Args:
            frames: ``[B, T, 3, H, W]`` native-resolution frames (resized to ``native_size`` if needed).
            topk_t, topk_r: ``[B, K]`` selected frame / region indices.
        """
        frames = self._prepare_frames(frames)
        B, T = frames.shape[:2]
        K = topk_t.shape[1]
        topk_t = topk_t.long()
        topk_r = topk_r.long()
        patches, pos = extract_region_patches(frames, topk_t, topk_r, self.grid_h, self.grid_w, self.patch_size)
        coords = torch.stack(
            [topk_t, torch.div(topk_r, self.grid_w, rounding_mode="floor"), topk_r % self.grid_w], dim=-1
        )

        if self.backbone_name != "stub":
            region_tokens, patch_tokens = self._hf_backbone().encode(frames, patches, pos, topk_t, topk_r)
            return FovealOutput(region_tokens=region_tokens, patch_tokens=patch_tokens, coords_tyx=coords)

        P = self.patches_per_region
        flat_patches = patches.reshape(B, K * P, -1)
        flat_pos = pos.reshape(B, K * P, 3)
        segment_ids = flat_pos[..., 0] if self.use_per_frame_varlen else None
        tokens = self.vit(flat_patches, flat_pos, segment_ids, self.attn_impl)  # [B, K*P, D]
        patch_tokens = tokens.view(B, K, P, -1)
        region_tokens = self.merger(patch_tokens, self.ph, self.pw)
        return FovealOutput(region_tokens=region_tokens, patch_tokens=patch_tokens, coords_tyx=coords)

    def forward_dense(self, frames: Tensor) -> FovealOutput:
        """Encode *all* ``T * R`` regions (dense reference / Taylor-oracle targets)."""
        B, T = frames.shape[:2]
        R = self.grid_h * self.grid_w
        idx = torch.arange(T * R, device=frames.device).unsqueeze(0).expand(B, -1)
        return self.forward(frames, torch.div(idx, R, rounding_mode="floor"), idx % R)

    def dense_region_tokens(self, frames: Tensor) -> Tensor:
        """Dense merged tokens reshaped to ``[B, T, R, 4, D_fov]``."""
        B, T = frames.shape[:2]
        out = self.forward_dense(frames)
        return out.region_tokens.view(B, T, self.grid_h * self.grid_w, self.tokens_per_region, -1)


# --------------------------------------------------------------------------------------
# Lazy Hugging Face backbones
# --------------------------------------------------------------------------------------


class _HFBackbone:
    out_dim: int = 0

    def encode(
        self, frames: Tensor, patches: Tensor, pos: Tensor, topk_t: Tensor, topk_r: Tensor
    ) -> tuple[Tensor, Tensor]:  # pragma: no cover - interface
        raise NotImplementedError


def _scatter_dense_to_selected(dense: Tensor, owner: SparseFovealViT, topk_t: Tensor, topk_r: Tensor, ph: int, pw: int) -> Tensor:
    """``dense [B, T, Hp, Wp, D]`` patch grid -> ``[B, K, ph*pw, D]`` for selected regions."""
    B, T, Hp, Wp, D = dense.shape
    gh, gw = owner.grid_h, owner.grid_w
    reg = dense.view(B, T, gh, ph, gw, pw, D).permute(0, 1, 2, 4, 3, 5, 6)
    b_idx = torch.arange(B, device=dense.device).view(B, 1).expand_as(topk_t)
    sel = reg[b_idx, topk_t, torch.div(topk_r, gw, rounding_mode="floor"), topk_r % gw]
    return sel.reshape(B, topk_t.shape[1], ph * pw, D)


def _merge_2x2_mean(patch_tokens: Tensor, ph: int, pw: int) -> Tensor:
    B, K, P, D = patch_tokens.shape
    x = patch_tokens.view(B, K, ph // 2, 2, pw // 2, 2, D).mean(dim=(3, 5))
    return x.reshape(B, K, (ph // 2) * (pw // 2), D)


class _OneVisionBackbone(_HFBackbone):  # pragma: no cover - requires HF download
    """Lazy ``lmms-lab-encoder/onevision-encoder-large`` adapter.

    OneVision-Encoder natively consumes sparse codec-style patch layouts with 3D RoPE
    (4:6:6 split over t/h/w).  If the remote-code ``forward`` exposes a sparse-position
    argument (``patch_positions`` / ``visible_indices``) we pass the selected patch
    coordinates and only selected patches are encoded; otherwise we fall back to a dense
    forward and gather the selected regions (correct but without compute savings).
    """

    def __init__(self, model_id: str, owner: SparseFovealViT) -> None:
        from transformers import AutoModel

        self.owner = owner
        self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True).eval()
        cfg = self.model.config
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

    @torch.no_grad()
    def encode(self, frames, patches, pos, topk_t, topk_r):
        o = self.owner
        target_dev = frames.device
        target_dtype = torch.bfloat16 if (target_dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        cur_p = next(self.model.parameters())
        if cur_p.device != target_dev or cur_p.dtype != target_dtype:
            self.model.to(device=target_dev, dtype=target_dtype)
        dev, dtype = target_dev, target_dtype
        video = frames.permute(0, 2, 1, 3, 4).to(dev)  # [B, C, T, H, W]
        video = ((video - self.mean.to(dev)) / self.std.to(dev)).to(dtype)
        B, K = topk_t.shape
        P = o.patches_per_region
        Hp = Wp = o.native_size // o.patch_size
        T = frames.shape[1]
        if self.sparse_kw is not None:
            flat_pos = pos.reshape(B, K * P, 3).to(dev)
            if self.sparse_kw == "visible_indices":
                arg = flat_pos[..., 0] * (Hp * Wp) + flat_pos[..., 1] * Wp + flat_pos[..., 2]
            else:
                arg = flat_pos
            out = self.model(pixel_values=video, **{self.sparse_kw: arg})
            hidden = out.last_hidden_state
            if hidden.shape[1] == K * P:
                patch_tokens = hidden.view(B, K, P, -1)
                return _merge_2x2_mean(patch_tokens, o.ph, o.pw).float(), patch_tokens.float()
            warnings.warn("OneVision sparse forward returned unexpected token count; using dense fallback")
        # Dense fallback: per-frame image forward, then gather selected regions.
        imgs = video.permute(0, 2, 1, 3, 4).reshape(B * T, 3, o.native_size, o.native_size)
        hidden = self.model(pixel_values=imgs).last_hidden_state
        hidden = hidden[:, -Hp * Wp:].reshape(B, T, Hp, Wp, -1)
        patch_tokens = _scatter_dense_to_selected(hidden, o, topk_t.to(dev), topk_r.to(dev), o.ph, o.pw)
        return _merge_2x2_mean(patch_tokens, o.ph, o.pw).float(), patch_tokens.float()


class _Qwen3VLBackbone(_HFBackbone):  # pragma: no cover - requires HF download
    """Lazy Qwen3-VL vision tower with sparse patch indexing + per-frame varlen attention.

    The tower's patch embedding, interpolated absolute position embedding and 2D RoPE are
    computed for the full per-frame grid, then *indexed* down to the selected patches (in
    Qwen's 2x2 merge-window order so the native merger stays valid).  ``cu_seqlens`` delimit
    frames, so each frame's selected patches attend only among themselves.
    """

    def __init__(self, model_id: str, owner: SparseFovealViT) -> None:
        import transformers

        self.owner = owner
        cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
        if cls is None:
            raise ImportError("transformers with Qwen3-VL support is required for backbone='qwen3_vl_4b'")
        full = cls.from_pretrained(model_id, torch_dtype="auto")
        visual = getattr(getattr(full, "model", full), "visual", None) or getattr(full, "visual")
        self.visual = visual.eval()
        del full
        vcfg = self.visual.config
        self.hf_patch = int(getattr(vcfg, "patch_size", 16))
        self.tps = int(getattr(vcfg, "temporal_patch_size", 2))
        self.merge = int(getattr(vcfg, "spatial_merge_size", 2))
        self.out_dim = int(getattr(vcfg, "out_hidden_size", getattr(vcfg, "hidden_size", owner.embed_dim)))
        if self.hf_patch != owner.patch_size or self.merge != 2:
            raise ValueError("Qwen3-VL adapter expects patch_size == grid patch size and spatial_merge_size == 2")

    @torch.no_grad()
    def encode(self, frames, patches, pos, topk_t, topk_r):
        o, v = self.owner, self.visual
        target_dev = frames.device
        target_dtype = torch.bfloat16 if (target_dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        cur_p = next(v.parameters())
        if cur_p.device != target_dev or cur_p.dtype != target_dtype:
            v.to(device=target_dev, dtype=target_dtype)
        dev, dtype = target_dev, target_dtype
        B, K = topk_t.shape
        T = frames.shape[1]
        p, m = self.hf_patch, self.merge
        Hp = Wp = o.native_size // p
        # Qwen normalisation (mean = std = 0.5).
        x = (frames.to(dev) - 0.5) / 0.5
        # Per-frame image patches in Qwen merge-window order: [B, T, Hp/m, Wp/m, m, m, C*tps*p*p].
        xi = x.reshape(B, T, 3, Hp // m, m, p, Wp // m, m, p).permute(0, 1, 3, 6, 4, 7, 2, 5, 8)
        xi = xi.unsqueeze(-3).expand(*xi.shape[:7], self.tps, p, p)  # duplicate frame temporally
        flat_all = xi.reshape(B * T, Hp * Wp, 3 * self.tps * p * p).to(dtype)

        grid_thw = torch.tensor([[1, Hp, Wp]], device=dev).repeat(B * T, 1)

        # Index of each selected patch in merge-window order within its frame.
        py, px = pos[..., 1].to(dev), pos[..., 2].to(dev)  # [B, K, P]
        win = (py // m) * (Wp // m) + (px // m)
        inner = (py % m) * m + (px % m)
        local = win * (m * m) + inner
        # Reorder each region's patches into merge-window order for the native merger.
        order = torch.argsort(local, dim=-1)
        local = torch.gather(local, -1, order)
        frame_id = (torch.arange(B, device=dev).view(B, 1) * T + topk_t.to(dev))  # [B, K]
        # Ensure per-frame contiguous ordering for cu_seqlens even if caller passed unsorted topk_t.
        flat_frame = frame_id.reshape(-1)
        need_sort = bool((flat_frame[1:] < flat_frame[:-1]).any()) if flat_frame.numel() > 1 else False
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

        # Index BEFORE patch_embed so dropped patches never pay embedding compute.
        hidden = v.patch_embed(flat_all.reshape(-1, flat_all.shape[-1])[gidx])

        # Support both transformers 5.x (rotary_emb + get_vision_*) and 4.x (rot_pos_emb).
        if hasattr(v, "rotary_emb"):
            from transformers.models.qwen3_vl.modeling_qwen3_vl import (
                get_vision_interpolation_indices_and_weights,
                get_vision_position_ids,
            )

            interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
                grid_thw,
                num_grid_per_side=v.num_grid_per_side,
                mode=v.interpolation_mode,
                align_corners=v.interpolation_align_corners,
                spatial_merge_size=v.config.spatial_merge_size,
                kwargs={},
            )
            position_ids = get_vision_position_ids(grid_thw, v.spatial_merge_size, kwargs={})
            pos_embeds = (v.pos_embed(interp_indices[gidx]) * interp_weights[gidx, :, None]).sum(1)
            hidden = hidden + pos_embeds.to(hidden.dtype)
            position_embeddings = v.rotary_emb(hidden, position_ids[gidx])
        else:
            pos_embeds = v.fast_pos_embed_interpolate(grid_thw) if hasattr(v, "fast_pos_embed_interpolate") else None
            if pos_embeds is not None:
                hidden = hidden + pos_embeds.reshape(-1, hidden.shape[-1])[gidx]
            rot = v.rot_pos_emb(grid_thw).reshape(B * T * Hp * Wp, -1)[gidx]
            emb = torch.cat([rot, rot], dim=-1)
            position_embeddings = (emb.cos(), emb.sin())

        seg = frame_sorted.unsqueeze(-1).expand(-1, o.patches_per_region).reshape(-1)
        _, counts = torch.unique_consecutive(seg, return_counts=True)
        cu_seqlens = F.pad(torch.cumsum(counts, 0), (1, 0)).to(torch.int32)
        max_seqlen = int(counts.max().item())
        blk_params = inspect.signature(v.blocks[0].forward).parameters
        blk_kw: dict[str, Any] = {"cu_seqlens": cu_seqlens, "position_embeddings": position_embeddings}
        if "max_seqlen" in blk_params:
            blk_kw["max_seqlen"] = max_seqlen
        for blk in v.blocks:
            hidden = blk(hidden, **blk_kw)
        merged = v.merger(hidden)  # [B*K*4, out_dim]
        P = o.patches_per_region
        patch_tokens = hidden.view(B * K, P, -1)
        region_tokens = merged.view(B * K, P // 4, -1)
        if need_sort:
            patch_tokens = patch_tokens[inv_order]
            region_tokens = region_tokens[inv_order]
        return region_tokens.view(B, K, P // 4, -1).float(), patch_tokens.view(B, K, P, -1).float()


# --------------------------------------------------------------------------------------
# Day-1 sanity check
# --------------------------------------------------------------------------------------


@torch.no_grad()
def evaluate_sparse_retention(
    vit: SparseFovealViT,
    frames: Tensor,
    keep_ratios: Sequence[float] = (1.0, 0.5, 0.25, 0.21),
    seed: int = 0,
    selector: Callable[[int, int, int, torch.Generator], Tensor] | None = None,
) -> dict[float, dict[str, float]]:
    """Cosine similarity of kept-region features: sparse forward vs dense forward.

    For each keep ratio a random (or ``selector``-provided) subset of ``(t, r)`` regions is
    encoded sparsely; their ``region_tokens`` / ``patch_tokens`` are compared with the same
    regions' tokens from the dense pass.  A retention close to 1.0 at 21-25% keep means the
    backbone tolerates sparse context (the Day-1 sparse-ViT sanity check).

    Returns:
        ``{keep_ratio: {"region_cos": mean, "region_cos_min": min, "patch_cos": mean, "k": K}}``.
    """
    was_training = vit.training
    vit.eval()
    frames = vit._prepare_frames(frames)
    B, T = frames.shape[:2]
    R = vit.grid_h * vit.grid_w
    dense = vit.forward_dense(frames)
    dense_regions = dense.region_tokens.view(B, T * R, vit.tokens_per_region, -1)
    dense_patches = dense.patch_tokens.view(B, T * R, vit.patches_per_region, -1)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    results: dict[float, dict[str, float]] = {}
    for ratio in keep_ratios:
        k = max(1, min(T * R, int(round(ratio * T * R))))
        if selector is not None:
            idx = selector(B, T * R, k, gen).to(frames.device)
        else:
            idx = torch.stack([torch.randperm(T * R, generator=gen)[:k] for _ in range(B)]).to(frames.device)
        idx, _ = idx.sort(dim=-1)
        out = vit(frames, torch.div(idx, R, rounding_mode="floor"), idx % R)
        gi = idx.view(B, k, 1, 1)
        ref_r = torch.gather(dense_regions, 1, gi.expand(-1, -1, *dense_regions.shape[2:]))
        ref_p = torch.gather(dense_patches, 1, gi.expand(-1, -1, *dense_patches.shape[2:]))
        cos_r = F.cosine_similarity(out.region_tokens.float(), ref_r.float(), dim=-1)
        cos_p = F.cosine_similarity(out.patch_tokens.float(), ref_p.float(), dim=-1)
        results[float(ratio)] = {
            "region_cos": float(cos_r.mean()),
            "region_cos_min": float(cos_r.min()),
            "patch_cos": float(cos_p.mean()),
            "k": float(k),
        }
    vit.train(was_training)
    return results
