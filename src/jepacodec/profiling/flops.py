"""Analytical FLOP and LLM visual-token parity calculator for the Phase 0 pilot.

Conventions
-----------
* 1 multiply-accumulate = 2 FLOPs. Norms, activations, softmax and biases are ignored
  (they are < 1% of a ViT layer), as in the standard ``6ND`` / ``2ND`` accounting.
* ViT layer with ``L`` tokens, width ``D``, MLP ratio ``m``:

  - QKV + output projections: ``8 * L * D^2``
  - MLP (two matmuls):        ``2 * 2 * L * D * (m * D)``
  - attention (QK^T and AV):  ``4 * L_blk^2 * D`` per attention block, times ``num_blocks``
  - patch embedding (once):   ``2 * L * C * p^2 * D``

  Reference values: ViT-L/14 @ 448 px = 722.7 GFLOPs/frame, ViT-S/14 @ 224 px =
  12.19 GFLOPs/frame.
* LLM prefill over ``L`` visual tokens: ``2 * N_non_embed * L`` (linear) plus
  ``2 * n_layers * L^2 * d_model`` (causal attention: QK^T + AV at half density).
  Reference: 7B (6.5e9 non-embedding params, 28 x 3584) over a 60 s window at
  256 tok/s = 4,117 GFLOPs/s.

All per-second rates use the Phase 0 grid: ``fps`` frames/s, ``chunk_frames`` frames per
routing chunk, ``R = grid_h * grid_w`` macro-regions and a matched budget of ``K`` regions
per chunk, each region giving ``tokens_per_region`` LLM tokens after the 2x2 merger.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from torch import Tensor

GIGA = 1e9
OVERHEAD_GATE = 0.20  # peripheral stack must cost < 20% of the A-strided vision tower
BASELINE_ARM = "A-strided-hi-res"
PARITY_ARMS: tuple[str, ...] = ("A-dense", "A-strided-hi-res", "A-strided-hi-fps", "B", "D", "E-lite", "E")
SPARSE_ARMS: tuple[str, ...] = ("B", "D", "E-lite", "E")

# Reference values the calculator is checked against (GFLOPs).
REFERENCE_VALUES: dict[str, float] = {
    "vitl14_448_gflops_per_frame": 722.8,
    "vits14_224_gflops_per_frame": 12.18,
    "llm7b_prefill_60s_256tps_gflops_per_s": 4117.0,
}


# --------------------------------------------------------------------------------------
# Primitive FLOP formulas
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ViTFlops:
    """Per-forward FLOP breakdown of a ViT (raw FLOPs, not GFLOPs)."""

    qkv_out: float
    mlp: float
    attention: float
    patch_embed: float

    @property
    def linear(self) -> float:
        return self.qkv_out + self.mlp

    @property
    def total(self) -> float:
        return self.qkv_out + self.mlp + self.attention + self.patch_embed


def vit_flops_breakdown(
    num_tokens: float,
    embed_dim: int,
    depth: int,
    mlp_ratio: float = 4.0,
    patch_size: int = 14,
    in_channels: int = 3,
    num_attn_blocks: int = 1,
    attn_tokens_per_block: float | None = None,
    tubelet_size: int = 1,
) -> ViTFlops:
    """FLOP breakdown of one ViT forward over ``num_tokens`` tokens.

    ``num_attn_blocks`` / ``attn_tokens_per_block`` describe block-diagonal attention: the
    ``L`` tokens are split into ``num_attn_blocks`` independent sequences of
    ``attn_tokens_per_block`` tokens (default ``L / num_attn_blocks``). One block is full
    attention; ``T`` blocks is per-frame varlen packing.
    """
    L = float(num_tokens)
    D = float(embed_dim)
    if L < 0 or D <= 0 or depth < 0:
        raise ValueError("num_tokens must be >= 0, embed_dim > 0, depth >= 0")
    nb = max(1, int(num_attn_blocks))
    blk = L / nb if attn_tokens_per_block is None else float(attn_tokens_per_block)
    qkv_out = depth * 8.0 * L * D * D
    mlp = depth * 2.0 * 2.0 * L * D * (mlp_ratio * D)
    attention = depth * 4.0 * blk * blk * D * nb
    patch_embed = 2.0 * L * in_channels * patch_size * patch_size * tubelet_size * D
    return ViTFlops(qkv_out=qkv_out, mlp=mlp, attention=attention, patch_embed=patch_embed)


def compute_vit_flops(
    num_tokens: float,
    embed_dim: int,
    depth: int,
    mlp_ratio: float = 4.0,
    patch_size: int = 14,
    in_channels: int = 3,
    num_attn_blocks: int = 1,
    attn_tokens_per_block: float | None = None,
    tubelet_size: int = 1,
) -> float:
    """Total FLOPs of one ViT forward (see :func:`vit_flops_breakdown`)."""
    return vit_flops_breakdown(
        num_tokens, embed_dim, depth, mlp_ratio, patch_size, in_channels,
        num_attn_blocks, attn_tokens_per_block, tubelet_size,
    ).total


def compute_llm_prefill_flops(
    num_tokens: float,
    non_embed_params: float = 6.5e9,
    num_layers: int = 28,
    embed_dim: int = 3584,
) -> float:
    """Prefill FLOPs: ``2 * N * L`` (linear) + ``2 * n_layers * L^2 * d`` (causal attention)."""
    L = float(num_tokens)
    return 2.0 * non_embed_params * L + 2.0 * num_layers * L * L * embed_dim


def compute_sobel_flops(height: int, width: int, align_downsample: int = 64, refine_crop: int = 128) -> float:
    """Approximate FLOPs of the motion-compensated Sobel sensor for one frame pair."""
    n = float(height * width)
    per_px = (
        5.0  # RGB -> luma
        + 2.0 * (2 * 9 * 2 + 4)  # Sobel x/y (3x3 conv) + magnitude, current and warped previous
        + 12.0  # bilinear warp + validity mask
        + 6.0  # |delta|, masking, erosion, region pooling
        + 2.0  # area downsample for coarse alignment
    )

    def fft_corr(side: int) -> float:
        m = float(min(side, height) * min(side, width))
        # 2 forward rFFT2 + 1 inverse, ~2.5 m log2 m each, plus spectrum normalisation.
        return 3.0 * 2.5 * m * math.log2(max(m, 2.0)) + 10.0 * m

    return per_px * n + fft_corr(align_downsample) + fft_corr(refine_crop)


def compute_actual_sparse_attn_flops(
    counts_per_frame: "Sequence[int] | Tensor",
    patches_per_region: int,
    embed_dim: int,
    depth: int,
) -> dict[str, float]:
    """Exact attention FLOPs of a per-frame block-diagonal sparse ViT for a *realised* routing.

    The analytical budget table assumes the ``K`` selected regions are spread evenly over the
    ``T`` frames of a chunk (``K / T`` per frame). A real router is free to spend its budget
    unevenly (e.g. everything on a hard cut), and per-frame attention cost is quadratic in the
    per-frame token count, so the realised cost is ``sum_t (n_t * P)^2``, not ``T * (K P / T)^2``.

    Args:
        counts_per_frame: ``n_t``, number of selected regions in each frame (``[T]``; a
            ``[B, T]`` tensor is summed over the batch element-wise per row).
        patches_per_region: ``P``, ViT tokens per region (e.g. 16 for 64 px regions, p=16).
        embed_dim, depth: width / number of layers of the foveal ViT.

    Returns:
        ``actual_gflops`` (per-frame block-diagonal, ``depth * 4 D * sum_t (n_t P)^2``),
        ``balanced_gflops`` (same ``sum n_t`` spread evenly: lower bound),
        ``crossframe_gflops`` (one joint block over all ``sum n_t * P`` tokens),
        ``imbalance_factor = actual / balanced`` (>= 1) and
        ``actual_vs_crossframe_ratio = actual / crossframe`` (in ``[1/T, 1]``).
    """
    if hasattr(counts_per_frame, "detach"):  # torch.Tensor without importing torch here
        t = counts_per_frame.detach().cpu()
        rows = [t.tolist()] if t.dim() <= 1 else t.reshape(-1, t.shape[-1]).tolist()
    else:
        rows = [list(counts_per_frame)]
    if patches_per_region <= 0 or embed_dim <= 0 or depth < 0:
        raise ValueError("patches_per_region and embed_dim must be > 0, depth >= 0")
    P, scale = float(patches_per_region), depth * 4.0 * float(embed_dim)
    actual = balanced = crossframe = 0.0
    for row in rows:
        counts = [float(c) for c in row]
        if any(c < 0 for c in counts):
            raise ValueError("counts_per_frame must be non-negative")
        T = max(1, len(counts))
        n = sum(counts)
        actual += scale * sum((c * P) ** 2 for c in counts)
        balanced += scale * T * (n * P / T) ** 2
        crossframe += scale * (n * P) ** 2
    return {
        "actual_gflops": actual / GIGA,
        "balanced_gflops": balanced / GIGA,
        "crossframe_gflops": crossframe / GIGA,
        "imbalance_factor": actual / balanced if balanced > 0 else 1.0,
        "actual_vs_crossframe_ratio": actual / crossframe if crossframe > 0 else 0.0,
    }


def compute_predictor_flops(
    num_frames: int, num_regions: int, embed_dim: int, num_layers: int, mlp_ratio: float = 4.0
) -> float:
    """FLOPs of one factorised JEPA predictor pass over a ``T x R`` chunk."""
    T, R, D = float(num_frames), float(num_regions), float(embed_dim)
    L = T * R
    per_layer = (
        2 * 8.0 * L * D * D  # temporal + spatial attention projections
        + 4.0 * T * T * D * R  # temporal attention (R sequences of T)
        + 4.0 * R * R * D * T  # spatial attention (T sequences of R)
        + 2.0 * 2.0 * L * D * (mlp_ratio * D)
    )
    return num_layers * per_layer + 2.0 * L * D * D  # + output head


def compute_memory_flops(
    kind: str,
    num_regions: int,
    in_dim: int,
    mem_dim: int = 256,
    hidden_dim: int = 512,
    bank_size: int = 4096,
    num_readout_tokens: int = 8,
) -> float:
    """Per-frame FLOPs of the long-term memory (``"cosine"`` bank or ``"titans"`` MAC)."""
    R, Din, m, h = float(num_regions), float(in_dim), float(mem_dim), float(hidden_dim)
    if kind == "none":
        return 0.0
    readout = 2 * 2.0 * num_readout_tokens * R * m
    if kind == "cosine":
        return (
            2.0 * R * Din * m  # projection
            + 2.0 * R * bank_size * m  # similarity against the bank
            + 2.0 * R * R * m  # intra-frame de-duplication
            + readout
            + 8.0 * R * m  # EMA refresh / insertion
        )
    if kind == "scene":
        scene_slots = min(float(bank_size), 128.0)
        return (
            2.0 * R * Din * m  # projection
            + 2.0 * scene_slots * m  # Stage 1: scene-key cosine retrieval
            + 2.0 * R * 9.0 * m  # Stage 2: 3x3 motion-compensated local similarity
            + readout
            + 8.0 * R * m  # EMA refresh
        )
    if kind == "titans":
        mlp_fwd = 2.0 * R * (m * h + h * m)
        return (
            2.0 * R * (2 * Din) * m  # key projection from (latent, ring context)
            + 2.0 * R * Din * m  # value projection
            + mlp_fwd  # retrieval / surprise
            + 2.0 * mlp_fwd  # gradient of the associative loss
            + 6.0 * (m * h + h * m)  # momentum + forgetting update of the memory MLP
            + readout
        )
    raise ValueError(f"unknown memory kind {kind!r}")


# --------------------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ViTSpec:
    name: str
    embed_dim: int
    depth: int
    image_size: int
    patch_size: int
    mlp_ratio: float = 4.0
    in_channels: int = 3
    tubelet_size: int = 1  # >1: video tubelets (tokens shared by `tubelet_size` frames)
    patch_embed_tubelet: int = 1  # input frames per patch at embedding time
    extra_tokens: int = 0  # CLS / register tokens

    @property
    def patches_per_frame(self) -> int:
        return (self.image_size // self.patch_size) ** 2


@dataclass(frozen=True)
class LLMSpec:
    name: str
    non_embed_params: float
    num_layers: int
    embed_dim: int


@dataclass(frozen=True)
class Phase0Preset:
    name: str
    peripheral: ViTSpec
    foveal: ViTSpec
    llm: LLMSpec
    peripheral_is_video: bool = False  # True: one joint attention block per chunk (V-JEPA)
    fps: float = 4.0
    chunk_frames: int = 8
    grid_h: int = 8
    grid_w: int = 8
    k: int = 108
    tokens_per_region: int = 4
    predictor_dim: int = 384
    predictor_layers: int = 4
    mem_dim: int = 256
    mem_hidden_dim: int = 512
    bank_size: int = 4096
    num_readout_tokens: int = 8

    @property
    def num_regions(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def chunk_seconds(self) -> float:
        return self.chunk_frames / self.fps


LLM_7B = LLMSpec("Qwen2-7B (OneVision-7B LLM)", 6.5e9, 28, 3584)
LLM_QWEN3_4B = LLMSpec("Qwen3-4B (Qwen3-VL-4B LLM)", 3.6e9, 36, 2560)

DINOV3_VITS16 = ViTSpec("DINOv3 ViT-S/16 @256", 384, 12, 256, 16, extra_tokens=5)
VJEPA21_VITB16_192 = ViTSpec("V-JEPA 2.1 ViT-B/16 @192", 768, 12, 192, 16, tubelet_size=2, patch_embed_tubelet=2)
VJEPA21_VITB16_256 = ViTSpec("V-JEPA 2.1 ViT-B/16 @256", 768, 12, 256, 16, tubelet_size=2, patch_embed_tubelet=2)
ONEVISION_LARGE = ViTSpec("OneVision-Encoder-L/16 @512", 1024, 24, 512, 16)
QWEN3VL_VIT = ViTSpec("Qwen3-VL ViT/16 @512", 1024, 24, 512, 16, patch_embed_tubelet=2)
VITL14_448 = ViTSpec("ViT-L/14 @448", 1024, 24, 448, 14)
VITS14_224 = ViTSpec("ViT-S/14 @224", 384, 12, 224, 14)
DINOV2_VITS14 = ViTSpec("DINOv2 ViT-S/14 @224", 384, 12, 224, 14, extra_tokens=1)

# Exact 25% keep: K = 128 of T*R = 8*64 regions -> 512 LLM tokens/chunk, i.e. exactly 2 full
# 512 px frames (A-strided-hi-res) or 8 full 256 px frames (spatial downsample) per chunk.
K_25PCT = 128

PRESETS: dict[str, Phase0Preset] = {
    "onevision_dinov3": Phase0Preset("onevision_dinov3", DINOV3_VITS16, ONEVISION_LARGE, LLM_7B),
    "qwen3vl_dinov3": Phase0Preset("qwen3vl_dinov3", DINOV3_VITS16, QWEN3VL_VIT, LLM_QWEN3_4B),
    "qwen3vl_vjepa21_192": Phase0Preset(
        "qwen3vl_vjepa21_192", VJEPA21_VITB16_192, QWEN3VL_VIT, LLM_QWEN3_4B, peripheral_is_video=True
    ),
    "qwen3vl_vjepa21_256": Phase0Preset(
        "qwen3vl_vjepa21_256", VJEPA21_VITB16_256, QWEN3VL_VIT, LLM_QWEN3_4B, peripheral_is_video=True
    ),
    "reference_vitl14_448": Phase0Preset("reference_vitl14_448", VITS14_224, VITL14_448, LLM_7B),
    "onevision_dinov2": Phase0Preset("onevision_dinov2", DINOV2_VITS14, VITL14_448, LLM_7B),
    "qwen3vl_dinov2_224": Phase0Preset("qwen3vl_dinov2_224", DINOV2_VITS14, QWEN3VL_VIT, LLM_QWEN3_4B),
    "qwen3vl_dinov2_25pct": Phase0Preset(
        "qwen3vl_dinov2_25pct", DINOV2_VITS14, QWEN3VL_VIT, LLM_QWEN3_4B, k=K_25PCT
    ),
    "qwen3vl_vjepa21_192_25pct": Phase0Preset(
        "qwen3vl_vjepa21_192_25pct", VJEPA21_VITB16_192, QWEN3VL_VIT, LLM_QWEN3_4B,
        peripheral_is_video=True, k=K_25PCT,
    ),
}


def _vit_frame_flops(spec: ViTSpec) -> float:
    """One full image/frame forward of an image ViT."""
    return compute_vit_flops(
        spec.patches_per_frame + spec.extra_tokens, spec.embed_dim, spec.depth, spec.mlp_ratio,
        spec.patch_size, spec.in_channels, tubelet_size=spec.patch_embed_tubelet,
    )


def reference_flops() -> dict[str, float]:
    """The three reference quantities (GFLOPs) the calculator is validated against."""
    return {
        "vitl14_448_gflops_per_frame": _vit_frame_flops(VITL14_448) / GIGA,
        "vits14_224_gflops_per_frame": _vit_frame_flops(VITS14_224) / GIGA,
        "llm7b_prefill_60s_256tps_gflops_per_s": compute_llm_prefill_flops(256 * 60.0) / 60.0 / GIGA,
    }


# --------------------------------------------------------------------------------------
# Budget report
# --------------------------------------------------------------------------------------


@dataclass
class ComponentCost:
    name: str
    gflops_per_frame: float
    gflops_per_s: float
    pct_of_strided_vision: float
    detail: str = ""


@dataclass
class ArmParityRow:
    arm: str
    vision_gflops_per_s: float  # peripheral stack + foveal tower
    peripheral_gflops_per_s: float
    foveal_gflops_per_s: float
    llm_tokens_per_s: float
    llm_prefill_gflops_per_s: float  # prefill of a `video_seconds` window, amortised per second
    total_gflops_per_s: float
    relative_cost: float  # total vs A-strided-hi-res
    k_headroom: float | None = None  # max K' / K at the A-strided vision budget (current layout)
    k_headroom_crossframe: float | None = None  # same with cross-frame (joint) attention
    k_headroom_varlen: float | None = None  # same with per-frame varlen attention


@dataclass
class BudgetReport:
    preset: str
    use_per_frame_varlen: bool
    video_seconds: float
    fps: float
    chunk_frames: int
    num_regions: int
    k: int
    tokens_per_region: int
    peripheral_backbone: str
    foveal_backbone: str
    llm: str
    components: list[ComponentCost]
    rows: list[ArmParityRow]
    peripheral_gflops_per_s: float
    strided_vision_gflops_per_s: float
    peripheral_pct_of_strided_vision: float
    overhead_gate_threshold: float
    overhead_gate_passed: bool
    foveal_attn_varlen_gflops_per_chunk: float
    foveal_attn_crossframe_gflops_per_chunk: float
    varlen_attn_ratio: float
    reference: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def row(self, arm: str) -> ArmParityRow:
        for r in self.rows:
            if r.arm == arm:
                return r
        raise KeyError(arm)

    def component(self, name: str) -> ComponentCost:
        for c in self.components:
            if c.name == name:
                return c
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _peripheral_costs(p: Phase0Preset) -> dict[str, float]:
    """Per-second FLOPs of each peripheral component."""
    spec = p.peripheral
    if p.peripheral_is_video:
        tok_per_chunk = (p.chunk_frames / spec.tubelet_size) * spec.patches_per_frame
        enc_chunk = compute_vit_flops(
            tok_per_chunk, spec.embed_dim, spec.depth, spec.mlp_ratio, spec.patch_size,
            spec.in_channels, num_attn_blocks=1, tubelet_size=spec.patch_embed_tubelet,
        )
        enc_per_s = enc_chunk / p.chunk_seconds
        tok_per_s = tok_per_chunk / p.chunk_seconds
    else:
        enc_per_s = _vit_frame_flops(spec) * p.fps
        tok_per_s = spec.patches_per_frame * p.fps
    if spec.embed_dim != p.predictor_dim:  # out_proj to the predictor width
        enc_per_s += 2.0 * tok_per_s * spec.embed_dim * p.predictor_dim
    R = p.num_regions
    pred = compute_predictor_flops(p.chunk_frames, R, p.predictor_dim, p.predictor_layers) / p.chunk_seconds
    mem_kw = dict(
        num_regions=R, in_dim=p.predictor_dim, mem_dim=p.mem_dim, hidden_dim=p.mem_hidden_dim,
        bank_size=p.bank_size, num_readout_tokens=p.num_readout_tokens,
    )
    native = p.foveal.image_size
    return {
        "sobel": compute_sobel_flops(native, native) * p.fps,
        "encoder": enc_per_s,
        "predictor": pred,
        "cosine": compute_memory_flops("cosine", **mem_kw) * p.fps,
        "titans": compute_memory_flops("titans", **mem_kw) * p.fps,
    }


def _merger_flops_per_token(p: Phase0Preset) -> float:
    d = p.foveal.embed_dim
    return 2.0 * (4 * d * 4 * d + 4 * d * p.llm.embed_dim)


def _foveal_sparse_per_s(p: Phase0Preset, k: float, varlen: bool) -> float:
    """Packed sparse foveal ViT over ``k`` regions per chunk (+ 2x2 merger), FLOPs/s."""
    spec = p.foveal
    P = spec.patches_per_frame / p.num_regions
    L = k * P
    blocks = p.chunk_frames if varlen else 1
    chunk = compute_vit_flops(
        L, spec.embed_dim, spec.depth, spec.mlp_ratio, spec.patch_size, spec.in_channels,
        num_attn_blocks=blocks, attn_tokens_per_block=L / blocks, tubelet_size=spec.patch_embed_tubelet,
    )
    chunk += k * p.tokens_per_region * _merger_flops_per_token(p)
    return chunk / p.chunk_seconds


def _foveal_full_frames_per_s(p: Phase0Preset, frames_per_s: float) -> float:
    per_frame = _vit_frame_flops(p.foveal)
    tokens_per_frame = p.num_regions * p.tokens_per_region
    return frames_per_s * (per_frame + tokens_per_frame * _merger_flops_per_token(p))


def _foveal_attention_chunk(p: Phase0Preset, varlen: bool) -> float:
    spec = p.foveal
    L = p.k * spec.patches_per_frame / p.num_regions
    blocks = p.chunk_frames if varlen else 1
    return vit_flops_breakdown(
        L, spec.embed_dim, spec.depth, spec.mlp_ratio, spec.patch_size,
        num_attn_blocks=blocks, attn_tokens_per_block=L / blocks,
    ).attention


def _arm_peripheral(arm: str, pc: dict[str, float]) -> float:
    if arm == "B":
        return pc["sobel"]
    base = pc["sobel"] + pc["encoder"] + pc["predictor"]
    if arm == "D":
        return base
    if arm == "E-lite":
        return base + pc["cosine"]
    if arm == "E":
        return base + pc["titans"]
    return 0.0


def _k_headroom(p: Phase0Preset, peripheral: float, budget: float, varlen: bool) -> float:
    """Largest K' <= T*R with peripheral + foveal(K') <= budget, as a multiple of K."""
    k_max = p.chunk_frames * p.num_regions
    if peripheral + _foveal_sparse_per_s(p, 1, varlen) > budget:
        return 0.0
    lo, hi = 1, k_max
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if peripheral + _foveal_sparse_per_s(p, mid, varlen) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo / p.k


def compute_phase0_budget_table(
    preset: str = "onevision_dinov3",
    use_per_frame_varlen: bool = True,
    video_seconds: float = 60.0,
    k: int | None = None,
    fps: float | None = None,
    chunk_frames: int | None = None,
) -> BudgetReport:
    """Component breakdown + matched-budget FLOP / LLM-token parity table for a preset."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; expected one of {tuple(PRESETS)}")
    p = PRESETS[preset]
    overrides: dict[str, Any] = {}
    if k is not None:
        overrides["k"] = int(k)
    if fps is not None:
        overrides["fps"] = float(fps)
    if chunk_frames is not None:
        overrides["chunk_frames"] = int(chunk_frames)
    if overrides:
        p = Phase0Preset(**{**p.__dict__, **overrides})
    R, T, K = p.num_regions, p.chunk_frames, p.k
    if not 1 <= K <= T * R:
        raise ValueError(f"k={K} must be in [1, {T * R}]")
    varlen = bool(use_per_frame_varlen)

    def prefill_per_s(tok_per_s: float) -> float:
        n = tok_per_s * video_seconds
        llm = p.llm
        return compute_llm_prefill_flops(n, llm.non_embed_params, llm.num_layers, llm.embed_dim) / video_seconds

    pc = _peripheral_costs(p)
    sparse_tok = K * p.tokens_per_region / p.chunk_seconds
    strided_frames_per_s = K / (R * p.chunk_seconds)  # exact token parity with the sparse arms
    foveal_strided = _foveal_full_frames_per_s(p, strided_frames_per_s)
    foveal_sparse = _foveal_sparse_per_s(p, K, varlen)

    vision: dict[str, tuple[float, float, float]] = {  # arm -> (peripheral, foveal, tokens/s)
        "A-dense": (0.0, _foveal_full_frames_per_s(p, p.fps), p.fps * R * p.tokens_per_region),
        "A-strided-hi-res": (0.0, foveal_strided, sparse_tok),
        "A-strided-hi-fps": (0.0, foveal_sparse, sparse_tok),
    }
    for arm in SPARSE_ARMS:
        vision[arm] = (_arm_peripheral(arm, pc), foveal_sparse, sparse_tok)

    strided_total = foveal_strided + prefill_per_s(sparse_tok)
    rows: list[ArmParityRow] = []
    for arm in PARITY_ARMS:
        per, fov, tok = vision[arm]
        llm = prefill_per_s(tok)
        total = per + fov + llm
        row = ArmParityRow(
            arm=arm,
            vision_gflops_per_s=(per + fov) / GIGA,
            peripheral_gflops_per_s=per / GIGA,
            foveal_gflops_per_s=fov / GIGA,
            llm_tokens_per_s=tok,
            llm_prefill_gflops_per_s=llm / GIGA,
            total_gflops_per_s=total / GIGA,
            relative_cost=total / strided_total,
        )
        if arm in SPARSE_ARMS or arm == "A-strided-hi-fps":
            row.k_headroom_varlen = _k_headroom(p, per, foveal_strided, True)
            row.k_headroom_crossframe = _k_headroom(p, per, foveal_strided, False)
            row.k_headroom = row.k_headroom_varlen if varlen else row.k_headroom_crossframe
        elif arm == BASELINE_ARM:
            row.k_headroom = row.k_headroom_varlen = row.k_headroom_crossframe = 1.0
        rows.append(row)

    peripheral_total = pc["sobel"] + pc["encoder"] + pc["predictor"] + pc["titans"]
    pct = lambda x: 100.0 * x / foveal_strided  # noqa: E731
    pspec = p.peripheral
    enc_detail = (
        f"{pspec.name}, joint attention over {int(T / pspec.tubelet_size * pspec.patches_per_frame)} tok/chunk"
        if p.peripheral_is_video
        else f"{pspec.name}, {pspec.patches_per_frame + pspec.extra_tokens} tok/frame"
    )
    components = [
        ComponentCost("Sobel tripwire", pc["sobel"] / p.fps / GIGA, pc["sobel"] / GIGA, pct(pc["sobel"]),
                      f"motion-compensated Y-Sobel @ {p.foveal.image_size}px"),
        ComponentCost("Peripheral encoder", pc["encoder"] / p.fps / GIGA, pc["encoder"] / GIGA,
                      pct(pc["encoder"]), enc_detail),
        ComponentCost("JEPA predictor", pc["predictor"] / p.fps / GIGA, pc["predictor"] / GIGA,
                      pct(pc["predictor"]), f"{p.predictor_layers} factorised blocks, {T}x{R} tokens, D={p.predictor_dim}"),
        ComponentCost("Cosine memory (E-lite)", pc["cosine"] / p.fps / GIGA, pc["cosine"] / GIGA,
                      pct(pc["cosine"]), f"bank {p.bank_size} x {p.mem_dim}"),
        ComponentCost("Titans memory (E)", pc["titans"] / p.fps / GIGA, pc["titans"] / GIGA,
                      pct(pc["titans"]), f"MLP {p.mem_dim}-{p.mem_hidden_dim}-{p.mem_dim} + online update"),
        ComponentCost("Peripheral subtotal (E stack)", peripheral_total / p.fps / GIGA, peripheral_total / GIGA,
                      pct(peripheral_total), f"gate: < {OVERHEAD_GATE:.0%} of A-strided vision"),
        ComponentCost("Packed foveal ViT", foveal_sparse / p.fps / GIGA, foveal_sparse / GIGA, pct(foveal_sparse),
                      f"{p.foveal.name}, K={K}/chunk, {'per-frame varlen' if varlen else 'cross-frame joint'} attention"),
        ComponentCost("A-strided vision (reference)", foveal_strided / p.fps / GIGA, foveal_strided / GIGA, 100.0,
                      f"{strided_frames_per_s:.3f} full frames/s at token parity"),
    ]

    attn_v = _foveal_attention_chunk(p, True)
    attn_x = _foveal_attention_chunk(p, False)
    ratio = peripheral_total / foveal_strided
    return BudgetReport(
        preset=p.name,
        use_per_frame_varlen=varlen,
        video_seconds=float(video_seconds),
        fps=p.fps,
        chunk_frames=T,
        num_regions=R,
        k=K,
        tokens_per_region=p.tokens_per_region,
        peripheral_backbone=p.peripheral.name,
        foveal_backbone=p.foveal.name,
        llm=p.llm.name,
        components=components,
        rows=rows,
        peripheral_gflops_per_s=peripheral_total / GIGA,
        strided_vision_gflops_per_s=foveal_strided / GIGA,
        peripheral_pct_of_strided_vision=100.0 * ratio,
        overhead_gate_threshold=OVERHEAD_GATE,
        overhead_gate_passed=ratio < OVERHEAD_GATE,
        foveal_attn_varlen_gflops_per_chunk=attn_v / GIGA,
        foveal_attn_crossframe_gflops_per_chunk=attn_x / GIGA,
        varlen_attn_ratio=attn_v / attn_x,
        reference=reference_flops(),
        notes=[
            "Token parity: A-strided-hi-res encodes K/R full frames per chunk; every non-dense arm emits "
            f"K*{p.tokens_per_region} LLM tokens per {p.chunk_seconds:g}s chunk.",
            "K headroom = largest K' whose peripheral + foveal FLOPs fit the A-strided vision budget, over K.",
            "Memory readout tokens are excluded from the LLM token count.",
        ],
    )


# --------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------


def _g(x: float) -> str:
    if x >= 100:
        return f"{x:,.0f}"
    if x >= 1:
        return f"{x:,.2f}"
    return f"{x:.3f}"


def format_budget_markdown(report: BudgetReport) -> str:
    """Render a :class:`BudgetReport` as Markdown tables."""
    r = report
    lines = [
        f"### Phase 0 budget: `{r.preset}`",
        "",
        f"Peripheral: {r.peripheral_backbone} | Foveal: {r.foveal_backbone} | LLM: {r.llm}  ",
        f"{r.fps:g} FPS, {r.chunk_frames}-frame chunks, R={r.num_regions}, K={r.k} regions/chunk, "
        f"{'per-frame varlen' if r.use_per_frame_varlen else 'cross-frame'} foveal attention, "
        f"{r.video_seconds:g}s prefill window",
        "",
        "| Component | GFLOPs/frame | GFLOPs/s | % of A-strided vision | Detail |",
        "|---|---:|---:|---:|---|",
    ]
    for c in r.components:
        lines.append(
            f"| {c.name} | {_g(c.gflops_per_frame)} | {_g(c.gflops_per_s)} | {c.pct_of_strided_vision:.1f}% | {c.detail} |"
        )
    verdict = "PASS" if r.overhead_gate_passed else "FAIL"
    lines += [
        "",
        f"**Overhead gate:** peripheral = {r.peripheral_pct_of_strided_vision:.1f}% of A-strided vision "
        f"(< {r.overhead_gate_threshold:.0%}) -> **{verdict}**  ",
        f"**Foveal attention:** per-frame varlen {_g(r.foveal_attn_varlen_gflops_per_chunk)} vs cross-frame "
        f"{_g(r.foveal_attn_crossframe_gflops_per_chunk)} GFLOPs/chunk ({r.varlen_attn_ratio:.3f}x)",
        "",
        "| Arm | Vision GFLOPs/s | LLM tok/s | LLM prefill GFLOPs/s | Total GFLOPs/s | Rel. cost | K headroom (varlen / cross-frame) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in r.rows:
        if row.k_headroom_varlen is None:
            head = "-"
        else:
            head = f"{row.k_headroom_varlen:.2f}x / {row.k_headroom_crossframe:.2f}x"
        lines.append(
            f"| {row.arm} | {_g(row.vision_gflops_per_s)} | {row.llm_tokens_per_s:,.0f} | "
            f"{_g(row.llm_prefill_gflops_per_s)} | {_g(row.total_gflops_per_s)} | {row.relative_cost:.3f} | {head} |"
        )
    if r.reference:
        ref = r.reference
        lines += [
            "",
            f"Reference check: ViT-L/14@448 = {ref['vitl14_448_gflops_per_frame']:.1f} GFLOPs/frame, "
            f"ViT-S/14@224 = {ref['vits14_224_gflops_per_frame']:.2f} GFLOPs/frame, "
            f"7B prefill (60s @ 256 tok/s) = {ref['llm7b_prefill_60s_256tps_gflops_per_s']:,.0f} GFLOPs/s",
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Wall clock
# --------------------------------------------------------------------------------------


def measure_wall_clock(fn: Callable[[], Any], warmup: int = 2, iters: int = 5, device: str = "cpu") -> dict[str, Any]:
    """Time ``fn()`` (milliseconds). Synchronises CUDA around every call on CUDA devices."""
    use_cuda = str(device).startswith("cuda")
    sync: Callable[[], None] = lambda: None  # noqa: E731
    if use_cuda:
        import torch

        if torch.cuda.is_available():
            sync = torch.cuda.synchronize
    for _ in range(max(0, int(warmup))):
        fn()
    sync()
    times: list[float] = []
    for _ in range(max(1, int(iters))):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": statistics.fmean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "std_ms": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "iters": len(times),
        "warmup": int(warmup),
        "device": str(device),
        "times_ms": times,
    }


__all__ = [
    "GIGA",
    "OVERHEAD_GATE",
    "PARITY_ARMS",
    "SPARSE_ARMS",
    "REFERENCE_VALUES",
    "PRESETS",
    "DINOV2_VITS14",
    "K_25PCT",
    "ViTFlops",
    "ViTSpec",
    "LLMSpec",
    "Phase0Preset",
    "ComponentCost",
    "ArmParityRow",
    "BudgetReport",
    "vit_flops_breakdown",
    "compute_vit_flops",
    "compute_llm_prefill_flops",
    "compute_sobel_flops",
    "compute_actual_sparse_attn_flops",
    "compute_predictor_flops",
    "compute_memory_flops",
    "reference_flops",
    "compute_phase0_budget_table",
    "format_budget_markdown",
    "measure_wall_clock",
]
