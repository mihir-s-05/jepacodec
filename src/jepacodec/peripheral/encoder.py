"""Pluggable peripheral encoder: frames -> per-region (and 2x2 sub-patch) latents.

Backbones
---------
``"stub"``
    CPU-friendly, deterministic, *content-preserving* encoder that needs no
    downloads. A 16x16-stride conv whose fixed init is "4x4 block-average
    pooling followed by a semi-orthogonal projection" (an isometry of the
    4x4x3 = 48-D local colour/layout descriptor into ``embed_dim``), followed
    by two pre-norm Transformer layers with zero-initialised residual branches.
    Untrained it is therefore an exact, purely local, distance-preserving map of
    patch content (same content -> same latent, regardless of position), so the
    synthetic Day-1 diagnostics behave meaningfully. It remains fully trainable.
``"dinov2_vits14"``
    Lazy HF ``AutoModel.from_pretrained("facebook/dinov2-small")`` (patch 14).
    ``grid.peripheral_size`` is snapped to a multiple of 14, e.g. 224 -> 16x16
    patch tokens = exactly 2x2 sub-patches per macro-region of an 8x8 grid.
``"dinov3_vits16"``
    Lazy HF ``AutoModel.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m")``.
    A 256x256 input yields 16x16 = 256 patch tokens, reshaped into the 8x8 grid
    of macro-regions x 2x2 sub-patches.
``"vjepa21_vitb16"``
    Lazy HF/torch loader for a V-JEPA 2.x ViT-B/16 video encoder (tubelet = 2).
    Temporal tokens (T/2) are linearly interpolated back to T frames for
    ``region_latents`` / ``subpatch_latents``; the native tubelet-level region
    latents are kept in ``PeripheralOutput.tubelet_latents`` (with
    ``temporal_stride`` = tubelet size). Temporal surprise must be computed on those
    (:func:`compute_native_temporal_surprise`): adjacent-frame cosine change on the
    interpolated latents aliases (even/odd frame boundaries get unequal step sizes).

For every HF backbone the input resolution honours ``grid.peripheral_size``
(snapped to the nearest positive multiple of the backbone patch size); when the
resulting patch grid is not ``2*gh x 2*gw`` it is bilinearly resampled to it in
:func:`subpatch_grid_to_regions` (``native_patch_grid`` records the real one).
When the backbone width differs from ``embed_dim`` a bias-free, semi-orthogonal
``out_proj`` seeded by ``PeripheralConfig.proj_seed`` is used, so every arm gets
the identical projection independent of module construction order / global RNG.

Region / sub-patch layout: region ``r = gy * grid_w + gx``; sub-patches are
ordered (top-left, top-right, bottom-left, bottom-right).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import GridConfig, PeripheralConfig

DINOV2_VITS14_ID = "facebook/dinov2-small"
DINOV3_VITS16_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"
# NOTE: override via PeripheralConfig.model_id if the hub name of the V-JEPA 2.1
# ViT-B/16 checkpoint differs in your environment (e.g. a local path).
VJEPA21_VITB16_ID = "apiantonio/vjepa2.1-vit-base-384"

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

HF_BACKBONES: tuple[str, ...] = ("dinov2_vits14", "dinov3_vits16", "vjepa21_vitb16")
_HF_PATCH_SIZE = {"dinov2_vits14": 14, "dinov3_vits16": 16, "vjepa21_vitb16": 16}
_HF_DEFAULT_ID = {
    "dinov2_vits14": DINOV2_VITS14_ID,
    "dinov3_vits16": DINOV3_VITS16_ID,
    "vjepa21_vitb16": VJEPA21_VITB16_ID,
}


def snap_to_multiple(size: float, multiple: int) -> int:
    """Nearest positive multiple of ``multiple`` to ``size`` (at least ``multiple``)."""
    return max(int(multiple), int(round(float(size) / multiple)) * int(multiple))


def seeded_semi_orthogonal_linear(in_features: int, out_features: int, seed: int) -> nn.Linear:
    """Bias-free ``nn.Linear`` with semi-orthogonal weights from a local seeded generator.

    Independent of the global RNG state, so identical across arms / construction orders.
    """
    lin = nn.Linear(in_features, out_features, bias=False)
    gen = torch.Generator().manual_seed(int(seed))
    a = torch.randn(max(out_features, in_features), min(out_features, in_features), generator=gen)
    q, _ = torch.linalg.qr(a)
    w = q if out_features >= in_features else q.t()  # [out, in]
    with torch.no_grad():
        lin.weight.copy_(w[:out_features, :in_features])
    return lin


@dataclass
class PeripheralOutput:
    region_latents: Tensor  # [B, T, R, D]
    subpatch_latents: Tensor  # [B, T, R, 4, D]
    # [B, T_g, R, D] native tubelet-level region latents before temporal interpolation
    # (video backbones only; ``None`` for image backbones / the stub).
    tubelet_latents: Tensor | None = None
    # Frames per native temporal token (V-JEPA 2.1: tubelet size 2; image backbones: 1).
    temporal_stride: int = 1


def _cosine_change(z: Tensor, t_dim: int) -> Tensor:
    """``d[0] = 0``, ``d[g] = 1 - cos(z[g], z[g-1])`` along ``t_dim`` (feature dim last)."""
    zf = z.float()
    n = zf.shape[t_dim]
    d = torch.zeros(zf.shape[:-1], dtype=zf.dtype, device=zf.device)
    if n > 1:
        cur = zf.narrow(t_dim, 1, n - 1)
        prev = zf.narrow(t_dim, 0, n - 1)
        d.narrow(t_dim, 1, n - 1).copy_(1.0 - F.cosine_similarity(cur, prev, dim=-1, eps=1e-8))
    return d


def compute_native_temporal_surprise(
    out: "PeripheralOutput | Tensor",
    temporal_stride: int = 1,
    num_frames: int | None = None,
    mode: str = "pair_shared",
) -> Tensor:
    """Adjacent-step cosine surprise computed at the backbone's *native* temporal resolution.

    Args:
        out: a :class:`PeripheralOutput` (uses ``tubelet_latents`` + ``temporal_stride`` when
            present, else ``region_latents`` with stride 1), or a raw latent tensor ``z`` of
            shape ``[B, T_g, R, D]`` or ``[T_g, R, D]`` (then ``temporal_stride`` applies).
        temporal_stride: frames per native temporal token for a raw tensor input.
        num_frames: output frame count when ``temporal_stride > 1``
            (default ``T_g * temporal_stride``; for a ``PeripheralOutput`` the default is the
            frame count of ``region_latents``).
        mode: how a stride > 1 is expanded back to frames.
            ``"pair_shared"`` repeats each tubelet's scalar over its ``temporal_stride`` frames
            (group 0 is all zeros); ``"linear"`` linearly interpolates the scalar
            (``align_corners=False``) and sets frame 0 to ``0``.

    Returns:
        ``[B, T, R]`` (or ``[T, R]`` matching an unbatched input) float surprise, where
        ``d[0] = 0`` and ``d[g] = 1 - cos(z[g], z[g-1])``.
    """
    if mode not in ("pair_shared", "linear"):
        raise ValueError(f"mode must be 'pair_shared' or 'linear', got {mode!r}")
    if isinstance(out, PeripheralOutput):
        if out.tubelet_latents is not None:
            z, stride = out.tubelet_latents, int(out.temporal_stride)
        else:
            z, stride = out.region_latents, 1
        if num_frames is None and stride > 1:
            num_frames = int(out.region_latents.shape[-3])
    else:
        z, stride = out, int(temporal_stride)
    if z.dim() not in (3, 4):
        raise ValueError(f"latents must be [B, T_g, R, D] or [T_g, R, D], got {tuple(z.shape)}")
    if stride < 1:
        raise ValueError(f"temporal_stride must be >= 1, got {stride}")
    t_dim = z.dim() - 3
    d = _cosine_change(z, t_dim)  # [B, T_g, R] or [T_g, R]
    if stride == 1:
        if num_frames is not None and num_frames != d.shape[t_dim]:
            raise ValueError(f"num_frames={num_frames} != T={d.shape[t_dim]} at temporal_stride=1")
        return d
    tg = d.shape[t_dim]
    n = int(num_frames) if num_frames is not None else tg * stride
    if n < 1:
        raise ValueError("num_frames must be >= 1")
    if mode == "pair_shared":
        rep = d.repeat_interleave(stride, dim=t_dim)
        if n > rep.shape[t_dim]:  # pad by repeating the last tubelet's value
            last = rep.narrow(t_dim, rep.shape[t_dim] - 1, 1)
            rep = torch.cat([rep] + [last] * (n - rep.shape[t_dim]), dim=t_dim)
        return rep.narrow(t_dim, 0, n).contiguous()
    # linear
    x = d.movedim(t_dim, -1)  # [..., R, T_g]
    shp = x.shape
    y = F.interpolate(x.reshape(1, -1, tg), size=n, mode="linear", align_corners=False)
    y = y.reshape(*shp[:-1], n).movedim(-1, t_dim).contiguous()
    y.narrow(t_dim, 0, 1).zero_()
    return y


def subpatch_grid_to_regions(feat: Tensor, grid_h: int, grid_w: int) -> Tensor:
    """[N, D, 2*gh, 2*gw] -> [N, R, 4, D] with sub-patch order (TL, TR, BL, BR)."""
    n, d, hh, ww = feat.shape
    if hh != 2 * grid_h or ww != 2 * grid_w:
        feat = F.interpolate(feat, size=(2 * grid_h, 2 * grid_w), mode="bilinear", align_corners=False)
    feat = feat.view(n, d, grid_h, 2, grid_w, 2).permute(0, 2, 4, 3, 5, 1)  # N, gh, gw, 2, 2, D
    return feat.reshape(n, grid_h * grid_w, 4, d)


def tokens_to_subpatch_grid(tokens: Tensor, hp: int, wp: int) -> Tensor:
    """[N, hp*wp, D] patch tokens (row-major) -> [N, D, hp, wp]."""
    n, _, d = tokens.shape
    return tokens.transpose(1, 2).reshape(n, d, hp, wp)


def _zero_init_residual(layer: nn.TransformerEncoderLayer) -> None:
    nn.init.zeros_(layer.self_attn.out_proj.weight)
    nn.init.zeros_(layer.self_attn.out_proj.bias)
    nn.init.zeros_(layer.linear2.weight)
    nn.init.zeros_(layer.linear2.bias)


class _StubBackbone(nn.Module):
    """Deterministic content-preserving strided-conv + 2-layer ViT stub."""

    def __init__(self, embed_dim: int, patch_size: int, num_layers: int = 2, num_heads: int = 4, seed: int = 0):
        super().__init__()
        self.patch_size = patch_size
        pool = 4 if patch_size % 4 == 0 else 1
        cells = (patch_size // pool) ** 2
        in_feat = 3 * cells
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        gen = torch.Generator().manual_seed(seed)
        # Semi-orthogonal projection of the pooled descriptor (isometric when embed_dim >= in_feat).
        a = torch.randn(max(embed_dim, in_feat), min(embed_dim, in_feat), generator=gen)
        q, _ = torch.linalg.qr(a)
        proj = q if embed_dim >= in_feat else q.t()  # [embed_dim, in_feat]
        proj = proj[:embed_dim, :in_feat] * math.sqrt(embed_dim / in_feat)
        # Conv weight == block-average pooling (pool x pool) followed by proj.
        w = proj.view(embed_dim, 3, patch_size // pool, 1, patch_size // pool, 1)
        w = w.expand(embed_dim, 3, patch_size // pool, pool, patch_size // pool, pool)
        w = w.reshape(embed_dim, 3, patch_size, patch_size) / float(pool * pool)
        with torch.no_grad():
            self.patch_embed.weight.copy_(w)
            self.patch_embed.bias.zero_()
        heads = num_heads if embed_dim % num_heads == 0 else 1
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    embed_dim, heads, dim_feedforward=2 * embed_dim, dropout=0.0,
                    activation="gelu", batch_first=True, norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        for blk in self.blocks:
            _zero_init_residual(blk)

    def forward(self, x: Tensor) -> Tensor:
        """x: [N, 3, H, W] in [0,1] -> [N, D, H/p, W/p]."""
        feat = self.patch_embed(x * 2.0 - 1.0)  # centred so latents are signed
        n, d, hp, wp = feat.shape
        tok = feat.flatten(2).transpose(1, 2)
        for blk in self.blocks:
            tok = blk(tok)
        return tok.transpose(1, 2).reshape(n, d, hp, wp)


class PeripheralEncoder(nn.Module):
    """Frames [B, T, 3, H, W] in [0,1] -> PeripheralOutput."""

    def __init__(self, cfg: PeripheralConfig | None = None, grid: GridConfig | None = None, freeze_backbone: bool = True):
        super().__init__()
        self.cfg = cfg or PeripheralConfig()
        self.grid = grid or GridConfig()
        self.backbone_name = self.cfg.backbone
        self.embed_dim = self.cfg.embed_dim
        self.freeze_backbone = freeze_backbone
        gh, gw = self.grid.grid_h, self.grid.grid_w
        self.periph_patch_size = _HF_PATCH_SIZE.get(self.backbone_name, self.grid.patch_size)
        if self.backbone_name in HF_BACKBONES:
            # Honour grid.peripheral_size (long side), snapped to the backbone patch size.
            p = self.periph_patch_size
            side = float(self.grid.peripheral_size)
            longest = max(gh, gw)
            self.input_hw = (snap_to_multiple(side * gh / longest, p), snap_to_multiple(side * gw / longest, p))
        else:
            # Stub: exact 2x2 sub-patches per macro-region (legacy geometry).
            self.input_hw = (2 * gh * self.grid.patch_size, 2 * gw * self.grid.patch_size)
        self.native_patch_grid: tuple[int, int] = (
            self.input_hw[0] // self.periph_patch_size,
            self.input_hw[1] // self.periph_patch_size,
        )
        self.out_proj: nn.Module = nn.Identity()
        self.hf_model: nn.Module | None = None  # lazily populated on first forward / load_backbone()
        # Scratch state written by _encode_vjepa (native tubelet grid + tubelet size).
        self._last_tubelet_feat: Tensor | None = None
        self._last_temporal_stride: int = 1

        if self.backbone_name == "stub":
            self.stub = _StubBackbone(self.embed_dim, self.grid.patch_size)
        elif self.backbone_name in HF_BACKBONES:
            self.register_buffer("img_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("img_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        else:
            raise ValueError(f"unknown peripheral backbone {self.backbone_name!r}")

    # ---------------------------------------------------------------- loaders
    def load_backbone(self) -> nn.Module | None:
        """Eagerly load HF weights (no-op for the stub). Call before building an optimizer."""
        return None if self.backbone_name == "stub" else self._load_hf()

    def _load_hf(self) -> nn.Module:
        if self.hf_model is not None:
            return self.hf_model
        try:
            from transformers import AutoModel  # noqa: PLC0415
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("HF peripheral backbones need `pip install jepacodec[hf]`") from e
        model_id = self.cfg.model_id or _HF_DEFAULT_ID[self.backbone_name]
        model = AutoModel.from_pretrained(model_id, trust_remote_code=self.backbone_name == "vjepa21_vitb16")
        model.eval()
        if self.freeze_backbone:
            model.requires_grad_(False)
        hidden = getattr(model.config, "hidden_size", None) or getattr(model.config, "embed_dim", None)
        if hidden is None:
            raise RuntimeError(f"cannot infer hidden size of {model_id}")
        if hidden != self.embed_dim:
            self.out_proj = seeded_semi_orthogonal_linear(
                int(hidden), self.embed_dim, int(getattr(self.cfg, "proj_seed", 0))
            )
        else:
            self.out_proj = nn.Identity()
        dev = self._device()
        model.to(dev)
        self.out_proj.to(dev)
        self.hf_model = model
        return model

    def _device(self) -> torch.device:
        for t in list(self.parameters()) + list(self.buffers()):
            return t.device
        return torch.device("cpu")

    def _normalize(self, x: Tensor) -> Tensor:
        return (x - self.img_mean.to(x)) / self.img_std.to(x)

    # ------------------------------------------------------------ backbones
    def _encode_stub(self, x: Tensor) -> Tensor:
        return self.stub(x)

    def _encode_image(self, x: Tensor) -> Tensor:
        """Image backbones (DINOv2 / DINOv3): [N, 3, H, W] -> [N, D, hp, wp]."""
        model = self._load_hf()
        dev = x.device
        if next(model.parameters()).device != dev:
            model.to(dev)
            self.out_proj.to(dev)
        p = int(getattr(model.config, "patch_size", self.periph_patch_size))
        hp, wp = x.shape[-2] // p, x.shape[-1] // p
        ctx = torch.no_grad() if self.freeze_backbone else torch.enable_grad()
        with ctx:
            out = model(pixel_values=self._normalize(x))
            tokens = out.last_hidden_state[:, -hp * wp :]  # drop CLS + register tokens
        self.native_patch_grid = (hp, wp)
        tokens = self.out_proj(tokens)
        return tokens_to_subpatch_grid(tokens, hp, wp)

    _encode_dinov3 = _encode_image  # backward-compatible alias

    def _encode_vjepa(self, frames: Tensor) -> Tensor:
        """frames [B, T, 3, H, W] -> [B*T, D, hp, wp].

        Side effect: the native tubelet-level patch grid ``[B*T_g, D, hp, wp]`` (after
        ``out_proj``, before temporal interpolation) is stored in
        ``self._last_tubelet_feat`` and the tubelet size in ``self._last_temporal_stride``.
        """
        model = self._load_hf()
        dev = frames.device
        if next(model.parameters()).device != dev:
            model.to(dev)
            self.out_proj.to(dev)
        b, t = frames.shape[:2]
        p = int(getattr(model.config, "patch_size", self.periph_patch_size))
        t_stride = max(1, int(getattr(model.config, "tubelet_size", 2) or 2))
        hp, wp = frames.shape[-2] // p, frames.shape[-1] // p
        self.native_patch_grid = (hp, wp)
        x = self._normalize(frames.flatten(0, 1)).view_as(frames)
        if t % t_stride:  # pad with the last frame up to a whole number of tubelets
            x = torch.cat([x] + [x[:, -1:]] * (t_stride - t % t_stride), dim=1)
        tt = x.shape[1] // t_stride
        ctx = torch.no_grad() if self.freeze_backbone else torch.enable_grad()
        with ctx:
            try:
                out = model(pixel_values_videos=x, skip_predictor=True)
            except TypeError:
                out = model(pixel_values_videos=x)
            tokens = out.last_hidden_state[:, -tt * hp * wp :]
        d = tokens.shape[-1]
        tokens = tokens.reshape(b, tt, hp * wp, d)
        # Native tubelet-level tokens (no temporal interpolation): used for temporal surprise.
        self._last_tubelet_feat = tokens_to_subpatch_grid(self.out_proj(tokens).flatten(0, 1), hp, wp)
        self._last_temporal_stride = t_stride
        # interpolate tubelet tokens (T/stride) back to T frames, aligned at tubelet centres
        tok = tokens.permute(0, 2, 3, 1).reshape(b, hp * wp * d, tt)
        tok = F.interpolate(tok, size=x.shape[1], mode="linear", align_corners=False)[..., :t]
        tokens = tok.reshape(b, hp * wp, d, t).permute(0, 3, 1, 2)  # B, T, P, d
        tokens = self.out_proj(tokens).flatten(0, 1)
        return tokens_to_subpatch_grid(tokens, hp, wp)

    # --------------------------------------------------------------- forward
    def forward(self, frames: Tensor) -> PeripheralOutput:
        if frames.dim() != 5 or frames.shape[2] != 3:
            raise ValueError(f"frames must be [B, T, 3, H, W], got {tuple(frames.shape)}")
        b, t = frames.shape[:2]
        if tuple(frames.shape[-2:]) != self.input_hw:
            flat = F.interpolate(frames.flatten(0, 1), size=self.input_hw, mode="bilinear",
                                 align_corners=False, antialias=True)
            frames = flat.view(b, t, 3, *self.input_hw)
        tubelet_latents: Tensor | None = None
        temporal_stride = 1
        gh, gw = self.grid.grid_h, self.grid.grid_w
        if self.backbone_name == "stub":
            feat = self._encode_stub(frames.flatten(0, 1))
        elif self.backbone_name in ("dinov2_vits14", "dinov3_vits16"):
            feat = self._encode_image(frames.flatten(0, 1))
        else:
            feat = self._encode_vjepa(frames)
            tfeat = self._last_tubelet_feat
            self._last_tubelet_feat = None
            temporal_stride = int(self._last_temporal_stride)
            tsub = subpatch_grid_to_regions(tfeat, gh, gw)  # [B*T_g, R, 4, D]
            tubelet_latents = tsub.view(b, -1, *tsub.shape[1:]).mean(dim=3)  # [B, T_g, R, D]
        sub = subpatch_grid_to_regions(feat, gh, gw)  # [BT, R, 4, D]
        sub = sub.view(b, t, *sub.shape[1:])
        return PeripheralOutput(
            region_latents=sub.mean(dim=3),
            subpatch_latents=sub,
            tubelet_latents=tubelet_latents,
            temporal_stride=temporal_stride,
        )


__all__ = [
    "PeripheralOutput",
    "compute_native_temporal_surprise",
    "PeripheralEncoder",
    "HF_BACKBONES",
    "DINOV2_VITS14_ID",
    "DINOV3_VITS16_ID",
    "snap_to_multiple",
    "seeded_semi_orthogonal_linear",
    "VJEPA21_VITB16_ID",
    "subpatch_grid_to_regions",
    "tokens_to_subpatch_grid",
]
