#!/usr/bin/env python
"""P1.5 evaluation & profiling suite: strong controls, fair semantic routing, sparse-encoding
mechanism diagnostics, observation-rate scaling and a warmed-up efficiency profiler.

Sprints (``--sprint``)
----------------------
``a``  Strong controls + geometric / padding / phase ablations at 25% (1,024 LLM tokens, T=16):
       temporal-stride phases p0..p3 + centre, 256 px letterbox / padding-free rectangular
       downsampling, uniform seeds, valid-region uniform / lattice / 2x2 blocks, Sobel signal
       ablations (static, raw diff, uncompensated, motion-compensated), the reserve sweep, exact
       per-frame Sobel, and two count-preserving Sobel controls (spatially shuffled,
       coherently translated). Every arm is compared to the *phase-averaged* temporal stride.
``b``  Fair semantic routing: DINOv2 / V-JEPA surprise blended with Sobel at identical coverage
       reserve (``lam`` sweep), the V-JEPA tubelet fix (``pair_shared``) vs the legacy
       interpolated signal, per-frame caps, full-clip K=256 vs 2 x K=128 and a chunk-sequential
       (causal) stateful DINOv2 arm. Compared to ``sobel_outlier_r025``.
``c``  Mask-dependent sparse-encoding loss: ``dense_gather_<p>`` vs ``sparse_encode_<p>`` on the
       *same* masks + selected-region representation retention + difference-in-differences.
``d``  Native-video parity (HF native video path vs our custom dense paths) and observation-rate
       scaling ``T in {4, 8, 16, 32, 64}`` at a fixed 256 regions (1,024 tokens).
``f``  Warmed-up end-to-end efficiency profiler (median / p95 per stage).

P1.6 batches (``--sprint batchN``)
---------------------------------
``batch0``  Evaluation integrity: answer-balanced subset; MCQ scoring-protocol comparison
            (``legacy_split_space`` / ``answer_colon_space`` / ``no_prefix``) + free-form greedy
            generation agreement; 4-stage native-video parity (HF native video, HF visual
            features on our scaffold, custom native dense, full-keep sparse) with real timestamps.
``batch1``  Historical P1 interaction reconstruction: ``{dense_gather, sparse_encode}`` for
            full-canvas vs valid-region uniform seeds, full-grid MAD (``_all``), valid MAD and
            Sobel-B; ``L(P) = Acc(sparse) - Acc(gather)`` and ``I_original / I_valid / I_sobel_b``.
``batch2``  Decisive dynamic-task comparison incl. equal-budget rectangular dense baselines
            (``rect_dense_t4/t8``), count-preserving Sobel-B controls and signal ablations.
``batch3``  Spatial coherence vs centre prior at fixed 256 regions, ``T in {16, 32, 64}``.
``batch4``  3-scenario efficiency profiler (``gpu_resident`` / ``host_resident`` / ``file_to_answer``).

Scoring metadata (every MCQ record): ``scoring_protocol``, ``candidate_prob_mass``,
``centered_logprobs``, ``is_tie``, ``tied_indices`` and ``fractional_correct``
(``1 / len(tied_indices)`` when the answer is among the tied top choices).

Engineering contract
--------------------
* **Isolated per-arm timing**: an arm only reports the sensors / peripheral encoders / router /
  vision forward / LLM call *it* needs (``uniform_s0`` has ``sensor_ms == 0``). Per-video
  results are cached (O(1) RAM, one video at a time) but each arm reports the measured cost of
  the resources it uses, never of resources only other arms use.
* All Sobel sensors run on ``backend.device``.
* Routed arms encode every selected ``(t, r)`` of the clip in **one** packed sparse forward,
  while masks are still computed chunk by chunk (``K=128`` per 8-frame chunk) unless full-clip.
* Rich JSONL records (see :func:`make_record`), video-clustered paired bootstrap summaries.

``--dry-run-stub`` runs offline on CPU with a tiny stub ViT, a hashed MCQ scorer and synthetic
clips (half of them letterboxed so valid-region policies are exercised).

Examples::

    python scripts/run_p15_suite.py --sprint a --dry-run-stub --out-dir results/p15_stub
    python scripts/run_p15_suite.py --sprint b --manifest /data/manifest_dev.jsonl --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import re
import statistics
import sys
import time
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

from jepacodec.benchmarks import generate_micro_events_clip, generate_recurring_cuts_clip  # noqa: E402
from jepacodec.benchmarks.real_video import (  # noqa: E402
    LETTERS,
    VideoQAExample,
    decode_video_frames_rectangular,
    decode_video_frames_with_meta,
    letterbox_frames,
    letterbox_frames_with_meta,
    resize_frames_rectangular,
    uniform_frame_indices,
    valid_region_mask_from_shape,
)
from jepacodec.peripheral.encoder import PeripheralOutput, compute_native_temporal_surprise  # noqa: E402
from jepacodec.profiling import PRESETS, compute_actual_sparse_attn_flops  # noqa: E402
from jepacodec.routing.mask_policies import (  # noqa: E402
    compute_mask_diagnostics,
    mask_blended_semantic_sobel,
    mask_center_prior_independent,
    mask_contiguous_blocks,
    aggregate_temporal_pairs,
    mask_disjoint_blocks,
    mask_matched_quota_disjoint_blocks,
    mask_regular_lattice,
    mask_sobel_b,
    mask_sobel_b_blocks,
    mask_sobel_fixed_per_frame,
    mask_sobel_outlier,
    mask_spatially_shuffled,
    mask_translated_coherent,
    mask_uniform,
)
from jepacodec.sensors.sobel import (  # noqa: E402
    MotionCompensatedSobelSensor,
    compute_raw_frame_diff,
    compute_static_sobel_magnitude,
    compute_uncompensated_sobel_diff,
)

# --------------------------------------------------------------------------------------
# Arm catalogue
# --------------------------------------------------------------------------------------

SPRINT_A_ARMS: tuple[str, ...] = (
    "temporal_stride_p0", "temporal_stride_p1", "temporal_stride_p2", "temporal_stride_p3",
    "temporal_stride_center", "spatial_downsample", "spatial_downsample_rect",
    "uniform_s0", "uniform_s1", "uniform_s2", "uniform_valid", "regular_lattice_valid",
    "contiguous_blocks_valid", "static_sobel_mag", "raw_frame_diff", "uncomp_sobel_diff", "sobel_b",
    "sobel_outlier_r0", "sobel_outlier_r0125", "sobel_outlier_r025", "sobel_outlier_r050",
    "sobel_fixed_per_frame", "sobel_spatially_shuffled", "sobel_translated",
)
SPRINT_B_ARMS: tuple[str, ...] = (
    "sobel_outlier_r025",
    "dinov2_lam010", "dinov2_lam025", "dinov2_lam050", "dinov2_lam100",
    "vjepa_fixed_lam010", "vjepa_fixed_lam025", "vjepa_fixed_lam050", "vjepa_fixed_lam100",
    "vjepa_legacy_lam050", "dinov2_lam025_cap24", "vjepa_fixed_lam025_cap24",
    "sobel_fullclip_k256", "dinov2_stateful_k128",
)
SPRINT_C_POLICIES: tuple[str, ...] = (
    "uniform_s0", "uniform_valid", "contiguous_blocks_valid", "static_sobel_mag", "sobel_b", "sobel_outlier_r025",
)
SPRINT_C_ARMS: tuple[str, ...] = tuple(f"{m}_{p}" for p in SPRINT_C_POLICIES for m in ("dense_gather", "sparse_encode"))
SPRINT_D_POLICIES: tuple[str, ...] = ("uniform_valid", "contiguous_blocks_valid", "static_sobel_mag", "sobel_outlier_r025")
SPRINT_F_ARMS: tuple[str, ...] = (
    "dense_full", "temporal_stride_p0", "spatial_downsample", "spatial_downsample_rect",
    "sobel_outlier_r025", "dinov2_lam025", "vjepa_fixed_lam025",
)
SCORING_PROTOCOLS: tuple[str, ...] = ("answer_colon_space", "no_prefix", "legacy_split_space")
DEFAULT_SCORING_PROTOCOL = "answer_colon_space"
BATCH0_ARMS: tuple[str, ...] = ("text_only", "temporal_stride_p0", "uniform_valid", "sobel_b")
BATCH0_PROTOCOLS: tuple[str, ...] = ("legacy_split_space", "answer_colon_space", "no_prefix")
PARITY_STAGES: tuple[str, ...] = ("stage1_hf_native", "stage2_hf_features_scaffold", "stage3_custom_native_dense",
                                  "stage4_fullkeep_sparse")
UNIFORM_ALL_SEEDS = tuple(f"uniform_s{i}" for i in range(3))
UNIFORM_VALID_SEEDS = tuple(f"uniform_valid_s{i}" for i in range(3))
BATCH1_POLICIES: tuple[str, ...] = (
    *UNIFORM_ALL_SEEDS, *UNIFORM_VALID_SEEDS, "sobel_outlier_r025_all", "sobel_outlier_r025", "sobel_b",
)
BATCH1_ARMS: tuple[str, ...] = tuple(f"{m}_{p}" for p in BATCH1_POLICIES for m in ("dense_gather", "sparse_encode"))
BATCH2_ARMS: tuple[str, ...] = (
    "text_only", "dense_full", "temporal_stride_p0", "temporal_stride_p1", "temporal_stride_p2", "temporal_stride_p3",
    "rect_dense_t4", "rect_dense_t8", "spatial_downsample_rect", *UNIFORM_VALID_SEEDS, "regular_lattice_valid",
    "sobel_b", "sobel_b_spatially_shuffled", "sobel_b_translated", "sobel_b_raw_diff", "sobel_b_uncomp_diff",
    "sobel_outlier_r025", "dinov2_lam100",
)
BATCH3_SEEDED: tuple[str, ...] = (
    "uniform_valid", "contiguous_blocks_valid", "disjoint_blocks_valid", "center_prior_indep_valid",
)
BATCH3_POLICIES: tuple[str, ...] = (
    *(f"{p}_s{i}" for p in BATCH3_SEEDED for i in range(3)), "sobel_b_blocks", "sobel_b",
)
BATCH4_ARMS: tuple[str, ...] = (
    "dense_full", "temporal_stride_p0", "rect_dense_t4", "rect_dense_t8", "spatial_downsample_rect",
    "uniform_valid", "sobel_b", "sobel_outlier_r025", "dinov2_lam100",
)
PRE_E_ARMS: tuple[str, ...] = (
    "dense_gather_regular_lattice_valid", "sparse_encode_regular_lattice_valid",
    "dense_gather_regular_lattice_valid_p1", "sparse_encode_regular_lattice_valid_p1",
)
PRE_E_PARTIAL_MASKS: tuple[str, ...] = ("irregular", "empty_mid_group", "empty_last_group")
E1_POLICIES: tuple[str, ...] = (*UNIFORM_VALID_SEEDS, "regular_lattice_valid", "sobel_outlier_r025", "sobel_b")
E1_ARMS: tuple[str, ...] = (
    "text_only", "dense_full", "rect_dense_t4",
    *(f"{m}_{p}" for p in E1_POLICIES for m in ("dense_gather", "sparse_encode")),
    "sobel_b_spatially_shuffled", "sobel_b_translated",
)
E2_ARMS: tuple[str, ...] = (
    "text_only", "dense_full", "rect_dense_t4", *UNIFORM_VALID_SEEDS, "regular_lattice_valid", "sobel_outlier_r025",
    "sobel_b",
)
MQ_TILES_SEEDS = tuple(f"sobel_b_blocks_matched_quota_tiles_s{i}" for i in range(3))
MQ_CELLS_SEEDS = tuple(f"sobel_b_matched_quota_cells_s{i}" for i in range(3))
DISJOINT_SEEDS = tuple(f"disjoint_blocks_valid_s{i}" for i in range(3))
E3_ARMS_SMALL: tuple[str, ...] = (
    "text_only", "dense_full", "rect_dense_t4", "rect_dense_t8", *UNIFORM_VALID_SEEDS, "regular_lattice_valid",
    "sobel_b", "sobel_outlier_r025", "sobel_b_blocks", *MQ_TILES_SEEDS,
)
E3_ARMS_MID: tuple[str, ...] = (
    *UNIFORM_VALID_SEEDS, "regular_lattice_valid", *DISJOINT_SEEDS, "sobel_b", "sobel_b_blocks", *MQ_TILES_SEEDS,
)
E3_ARMS_LARGE: tuple[str, ...] = (*UNIFORM_VALID_SEEDS, "regular_lattice_valid", "sobel_b", *MQ_CELLS_SEEDS)
E3_TASKS: tuple[str, ...] = ("object_shuffle", "action_count")
E3_SEEDED_AVGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("uniform_valid_avg", UNIFORM_VALID_SEEDS), ("disjoint_blocks_valid_avg", DISJOINT_SEEDS),
    ("sobel_b_blocks_matched_quota_tiles_avg", MQ_TILES_SEEDS), ("sobel_b_matched_quota_cells_avg", MQ_CELLS_SEEDS),
)
E4_POLICIES: tuple[str, ...] = (*UNIFORM_VALID_SEEDS, "regular_lattice_valid", "sobel_outlier_r025", "sobel_b")
E4_DENSE_SUB_ARM = "dense_native_16f_valid"
E4_ARMS: tuple[str, ...] = (
    E4_DENSE_SUB_ARM, *(f"{m}_native_{p}" for p in E4_POLICIES for m in ("dense_gather", "sparse_encode")),
)
B4_SCENARIOS: tuple[str, ...] = ("gpu_resident", "host_resident", "file_to_answer")
B4_STAGES: tuple[str, ...] = (
    "decode_ms", "transfer_ms", "sensor_ms", "peripheral_ms", "router_ms", "select_pack_ms", "vision_ms", "llm_ms",
    "total_ms", "peak_vram_mb",
)
SPRINT_DEFAULT_ARMS: dict[str, tuple[str, ...]] = {
    "a": SPRINT_A_ARMS, "b": SPRINT_B_ARMS, "c": SPRINT_C_ARMS, "d": SPRINT_D_POLICIES, "f": SPRINT_F_ARMS,
    "batch0": BATCH0_ARMS, "batch1": BATCH1_ARMS, "batch2": BATCH2_ARMS, "batch3": BATCH3_POLICIES,
    "batch4": BATCH4_ARMS, "pre_e": PRE_E_ARMS, "e1": E1_ARMS, "e2": E2_ARMS, "e3": E3_ARMS_SMALL, "e4": E4_ARMS,
}
ANCHOR_ARM = "sobel_outlier_r025"
STRIDE_PHASE_ARMS = tuple(f"temporal_stride_p{p}" for p in range(4))
STRIDE_AVG_ARM = "temporal_stride_avg"
UNIFORM_VALID_AVG_ARM = "uniform_valid_avg"
DENSE_BASELINE_CANDIDATES: tuple[str, ...] = (
    STRIDE_AVG_ARM, "rect_dense_t4", "rect_dense_t8", "spatial_downsample_rect", "spatial_downsample",
    "temporal_stride_center",
)
F_STAGES: tuple[str, ...] = (
    "decode_ms", "sensor_ms", "peripheral_ms", "select_pack_ms", "vision_ms", "llm_ms", "total_ms", "peak_vram_mb",
)
SCORE_META_KEYS: tuple[str, ...] = (
    "scoring_protocol", "candidate_prob_mass", "centered_logprobs", "is_tie", "tied_indices",
)
TIE_TOL = 1e-6


@dataclass(frozen=True)
class ArmSpec:
    """Parsed arm name. ``kind`` selects the pipeline, the rest parameterises routed arms."""

    name: str
    kind: str  # text_only | dense_full | temporal_stride | spatial_downsample | spatial_downsample_rect | routed
    encode: str = "sparse"  # sparse | gather (routed arms)
    policy: str = ""  # uniform | lattice | blocks | sobel_b | outlier | fixed | shuffled | translated | blended
    mask_key: str = ""  # routed policy name without the dense_gather_/sparse_encode_ prefix
    stride_phase: int = 0  # -1 = centre of bin
    seed_idx: int = 0
    use_valid: bool = True
    signal: str | None = None  # mc | static | raw | uncomp | stateful_mc
    semantic: str | None = None  # dinov2 | vjepa_fixed | vjepa_legacy | stateful_dinov2
    reserve: float = 0.25
    lam: float = 0.0
    cap: int | None = None
    k_override: int | None = None
    fullclip: bool = False
    rect_T: int = 0  # rect_dense: number of padding-free frames decoded
    lattice_phase: int | None = None  # regular_lattice_valid_p<N>: explicit lattice phase

    @property
    def signals(self) -> tuple[str, ...]:
        return tuple(s for s in (self.signal, self.semantic) if s)


def _tag_float(digits: str) -> float:
    """``r0125 -> 0.125``, ``r025 -> 0.25``, ``lam100 -> 1.0``: first digit is the integer part."""
    return float(digits[0] + "." + digits[1:]) if len(digits) > 1 else float(digits)


def parse_arm(name: str) -> ArmSpec:
    """Arm name -> :class:`ArmSpec` (raises ``ValueError`` on unknown names)."""
    n = name.strip()
    if n in ("text_only", "dense_full", "spatial_downsample", "spatial_downsample_rect"):
        return ArmSpec(n, n)
    if n == "temporal_stride_center":
        return ArmSpec(n, "temporal_stride", stride_phase=-1)
    m = re.fullmatch(r"temporal_stride_p(\d+)", n)
    if m:
        return ArmSpec(n, "temporal_stride", stride_phase=int(m.group(1)))
    m = re.fullmatch(r"rect_dense_t(\d+)", n)
    if m:
        if int(m.group(1)) < 1:
            raise ValueError(f"unknown arm {name!r}")
        return ArmSpec(n, "rect_dense", rect_T=int(m.group(1)))
    encode = "sparse"
    base = n
    for prefix, enc in (("dense_gather_", "gather"), ("sparse_encode_", "sparse")):
        if n.startswith(prefix):
            base, encode = n[len(prefix):], enc
    if n == E4_DENSE_SUB_ARM:  # e4: dense native video on T // 2 frames, every valid region kept
        return ArmSpec(n, "native_dense_sub", policy="all_valid", mask_key="all_valid")
    if base.startswith("native_") and n != base:  # e4: {dense_gather,sparse_encode}_native_<policy>
        inner = parse_arm(base[len("native_"):])
        if inner.kind != "routed" or inner.name.startswith(("dense_gather_", "sparse_encode_")):
            raise ValueError(f"unknown arm {name!r}")
        return replace(inner, name=n, kind="native_routed", encode=encode)
    kw: dict[str, Any] = {"kind": "routed", "encode": encode, "mask_key": base}
    m = re.fullmatch(r"regular_lattice_valid_p(\d+)", base)
    if m:
        return ArmSpec(n, policy="lattice", lattice_phase=int(m.group(1)), **kw)
    m = re.fullmatch(r"(sobel_b_blocks_matched_quota_tiles|sobel_b_matched_quota_cells|sobel_b_spatially_shuffled|"
                     r"sobel_b_translated)(?:_s(\d+))?", base)
    if m:
        pol = {"sobel_b_blocks_matched_quota_tiles": "sobel_b_mq_tiles", "sobel_b_matched_quota_cells": "sobel_b_mq_cells",
               "sobel_b_spatially_shuffled": "sobel_b_shuffled", "sobel_b_translated": "sobel_b_translated"}[m.group(1)]
        return ArmSpec(n, policy=pol, signal="mc", seed_idx=int(m.group(2) or 0), **kw)
    m = re.fullmatch(r"uniform_s(\d+)", base)
    if m:
        return ArmSpec(n, policy="uniform", seed_idx=int(m.group(1)), use_valid=False, **kw)
    simple = {
        "uniform_valid": dict(policy="uniform"),
        "regular_lattice_valid": dict(policy="lattice"),
        "contiguous_blocks_valid": dict(policy="blocks"),
        "static_sobel_mag": dict(policy="outlier", signal="static"),
        "raw_frame_diff": dict(policy="outlier", signal="raw"),
        "uncomp_sobel_diff": dict(policy="outlier", signal="uncomp"),
        "sobel_b": dict(policy="sobel_b", signal="mc"),
        "sobel_fixed_per_frame": dict(policy="fixed", signal="mc"),
        "sobel_spatially_shuffled": dict(policy="shuffled", signal="mc"),
        "sobel_translated": dict(policy="translated", signal="mc"),
        # P1.6 Sobel-B controls / ablations (count-preserving controls are built on the sobel_b mask)
        "sobel_b_raw_diff": dict(policy="sobel_b", signal="raw"),
        "sobel_b_uncomp_diff": dict(policy="sobel_b", signal="uncomp"),
        "sobel_b_blocks": dict(policy="sobel_b_blocks", signal="mc"),
        "disjoint_blocks_valid": dict(policy="disjoint"),
        "center_prior_indep_valid": dict(policy="center_prior"),
    }
    if base in simple:
        return ArmSpec(n, **simple[base], **kw)
    m = re.fullmatch(r"(uniform_valid|contiguous_blocks_valid|disjoint_blocks_valid|center_prior_indep_valid)_s(\d+)", base)
    if m:
        pol = {"uniform_valid": "uniform", "contiguous_blocks_valid": "blocks", "disjoint_blocks_valid": "disjoint",
               "center_prior_indep_valid": "center_prior"}[m.group(1)]
        return ArmSpec(n, policy=pol, seed_idx=int(m.group(2)), **kw)
    m = re.fullmatch(r"sobel_outlier_r(\d+)(_all)?", base)
    if m:  # ``_all``: historical P1 full-grid MAD statistics + reserve (padding cells eligible)
        return ArmSpec(n, policy="outlier", signal="mc", reserve=_tag_float(m.group(1)), use_valid=not m.group(2),
                       **kw)
    m = re.fullmatch(r"sobel_fullclip_k(\d+)", base)
    if m:
        return ArmSpec(n, policy="outlier", signal="mc", k_override=int(m.group(1)), fullclip=True, **kw)
    m = re.fullmatch(r"(dinov2|vjepa_fixed)_fullclip_k(\d+)", base)
    if m:
        return ArmSpec(n, policy="blended", signal="mc", semantic=m.group(1), lam=0.25,
                       k_override=int(m.group(2)), fullclip=True, **kw)
    m = re.fullmatch(r"dinov2_stateful_k(\d+)", base)
    if m:
        return ArmSpec(n, policy="blended", signal="stateful_mc", semantic="stateful_dinov2", lam=0.25,
                       k_override=int(m.group(1)), **kw)
    m = re.fullmatch(r"(dinov2|vjepa_fixed|vjepa_legacy)_lam(\d+)(?:_cap(\d+))?", base)
    if m:
        return ArmSpec(n, policy="blended", signal="mc", semantic=m.group(1), lam=_tag_float(m.group(2)),
                       cap=int(m.group(3)) if m.group(3) else None, **kw)
    raise ValueError(f"unknown arm {name!r}")


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------


def _stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFF_FFFF


def _gen(*parts: Any) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(_stable_seed(*parts))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_mb(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def timed(device: torch.device, fn: Callable[[], Any]) -> tuple[Any, float]:
    _sync(device)
    t0 = time.perf_counter()
    out = fn()
    _sync(device)
    return out, (time.perf_counter() - t0) * 1000.0


def _jsonable(x: Any) -> Any:
    if isinstance(x, Tensor):
        return x.detach().cpu().tolist() if x.numel() != 1 or x.dim() else x.item()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item") and callable(x.item) and not isinstance(x, (str, bytes)):
        try:
            return x.item()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _coords(mask: Tensor, grid_w: int) -> Tensor:
    t, r = mask.nonzero(as_tuple=True)
    return torch.stack([t, r // grid_w, r % grid_w], -1)


def _adjacent_surprise(z: Tensor) -> Tensor:
    """``[T, R, D] -> [T, R]``: ``1 - cos(z_t, z_{t-1})``, frame 0 = 0."""
    return compute_native_temporal_surprise(z, temporal_stride=1)


def _call_supported(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` dropping keyword arguments its signature does not accept."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return fn(*args, **kwargs)
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


def _local_region_mask_to_native_visual_keep_mask(region_mask: Tensor, grid_h: int, grid_w: int,
                                                  tokens_per_region: int = 4) -> Tensor:
    """``[T_g, R]`` region mask -> keep mask over HF native raster visual tokens ``(t, y, x)``."""
    side = int(round(math.sqrt(tokens_per_region)))
    rm = region_mask.bool().reshape(region_mask.shape[0], int(grid_h), int(grid_w))
    return rm.repeat_interleave(side, dim=1).repeat_interleave(side, dim=2).reshape(-1)


def _local_reorder_sparse_region_tokens_for_hf_scaffold(
        region_tokens: Tensor, deepstack_tokens: Sequence[Tensor] | None, coords_tyx: Tensor,
        tokens_per_region: int = 4) -> tuple[Tensor, list[Tensor] | None]:
    """Region-major ``[K, tpr, D]`` tokens -> ``[K * tpr, D]`` in HF native raster order."""
    from jepacodec.oracle.taylor import sort_visual_tokens_raster  # noqa: PLC0415

    coords = coords_tyx[0] if coords_tyx.dim() == 3 else coords_tyx
    vis = region_tokens.reshape(-1, region_tokens.shape[-1])
    ds = [d.reshape(-1, d.shape[-1]) for d in deepstack_tokens] if deepstack_tokens else None
    if vis.shape[0] == 0:
        return vis, ds
    perm, _ = sort_visual_tokens_raster(coords, tokens_per_region)
    return vis[perm.to(vis.device)], ([d[perm.to(d.device)] for d in ds] if ds else None)


try:  # prefer the oracle's implementations (identical semantics) when this checkout has them
    from jepacodec.oracle.taylor import region_mask_to_native_visual_keep_mask  # noqa: E402
except ImportError:  # pragma: no cover - older oracle
    region_mask_to_native_visual_keep_mask = _local_region_mask_to_native_visual_keep_mask
try:
    from jepacodec.oracle.taylor import reorder_sparse_region_tokens_for_hf_scaffold  # noqa: E402
except ImportError:  # pragma: no cover - older oracle
    reorder_sparse_region_tokens_for_hf_scaffold = _local_reorder_sparse_region_tokens_for_hf_scaffold


def _raster_to_regions(tokens: Tensor, G: int, gh: int, gw: int, side: int) -> Tensor:
    """HF native raster tokens ``[G * gh*side * gw*side, D]`` -> region-major ``[G, R, tpr, D]``."""
    D = tokens.shape[-1]
    x = tokens.reshape(G, gh, side, gw, side, D).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(G, gh * gw, side * side, D)


def _to_logits(out: Any) -> Tensor:
    if isinstance(out, dict):
        out = out.get("logprobs", out.get("scores", out.get("choice_logits")))
    return torch.as_tensor(out, dtype=torch.float32).flatten().cpu()


def normalize_answer(s: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", str(s).lower()).split())


def containment_match(answer: str, prediction: str) -> bool:
    """MME-VideoOCR ``containment_match``: normalised ground truth contained in the prediction."""
    a, p = normalize_answer(answer), normalize_answer(prediction)
    return bool(a) and a in p


# -- Unicode-aware direct-recognition metrics (P1.7) --------------------------------------
# ``normalize_answer`` / ``containment_match`` above are the benchmark-compatible (ASCII-only,
# unbounded substring) scorers and stay untouched. The metrics below keep every Unicode letter /
# digit / combining mark (CJK, accented, Cyrillic, ...), so non-Latin answers are no longer
# normalised away to the empty string.

# Scripts written without spaces between words: no word boundary is enforced next to them.
_UNSPACED_RANGES: tuple[tuple[int, int], ...] = (
    (0x0E00, 0x0EFF),  # Thai, Lao
    (0x0F00, 0x0FFF),  # Tibetan
    (0x1000, 0x109F),  # Myanmar
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x1780, 0x17FF),  # Khmer
    (0x2E80, 0x10FFFF),  # CJK radicals / ideographs, kana, Hangul syllables, ... (and everything above)
)


def _is_word_char(c: str) -> bool:
    return unicodedata.category(c)[0] in "LNM"


def _is_spaced_word_char(c: str) -> bool:
    """A word character of a space-delimited script (Latin, digits, Greek, Cyrillic, Arabic,
    Devanagari, ...): adjacent such characters glue a match into a longer word."""
    if not _is_word_char(c):
        return False
    o = ord(c)
    return not any(lo <= o <= hi for lo, hi in _UNSPACED_RANGES)


def unicode_normalize_answer(text: str) -> str:
    """NFKC + casefold; every character that is not a Unicode letter / digit / combining mark
    (punctuation, symbols, ``_``, whitespace) becomes a separator; whitespace collapsed."""
    s = unicodedata.normalize("NFKC", str(text)).casefold()
    s = "".join(c if _is_word_char(c) else " " for c in s)
    return " ".join(s.split())


def unicode_exact_match(gold: str, pred: str) -> bool:
    g = unicode_normalize_answer(gold)
    return bool(g) and g == unicode_normalize_answer(pred)


def boundary_containment_match(gold: str, pred: str) -> bool:
    """Containment on :func:`unicode_normalize_answer` with word boundaries.

    An occurrence of the gold string only counts if it is not glued to a neighbouring word
    character of a *space-delimited* script: ``"12"`` does not match ``"3124"`` and ``"a"`` does
    not match ``"apple"``, but ``"12"`` matches ``"the answer is 12."`` and ``"12/24"``. Scripts
    written without spaces (CJK ideographs, kana, Hangul, Thai, ...) impose no boundary on either
    side, so ``"东京"`` matches ``"在东京塔"`` and ``"12"`` matches ``"答案是12"``. This is the
    ``(?<!\\w)g(?!\\w)`` rule of ``re.UNICODE`` restricted to space-delimited scripts.
    """
    g, p = unicode_normalize_answer(gold), unicode_normalize_answer(pred)
    if not g:
        return False
    i = p.find(g)
    while i >= 0:
        before = p[i - 1] if i > 0 else ""
        after = p[i + len(g)] if i + len(g) < len(p) else ""
        ok_l = not (before and _is_spaced_word_char(g[0]) and _is_spaced_word_char(before))
        ok_r = not (after and _is_spaced_word_char(g[-1]) and _is_spaced_word_char(after))
        if ok_l and ok_r:
            return True
        i = p.find(g, i + 1)
    return False


def char_edit_similarity(gold: str, pred: str) -> float:
    """``1 - Levenshtein(g, p) / max(len(g), len(p))`` on :func:`unicode_normalize_answer`
    (``1.0`` if both are empty, ``0.0`` if exactly one is)."""
    g, p = unicode_normalize_answer(gold), unicode_normalize_answer(pred)
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    prev = list(range(len(p) + 1))
    for i, cg in enumerate(g, 1):
        cur = [i] + [0] * len(p)
        for j, cp in enumerate(p, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cg != cp))
        prev = cur
    return 1.0 - prev[-1] / max(len(g), len(p))


DIRECT_METRICS: tuple[str, ...] = ("boundary_correct", "correct", "unicode_exact", "char_edit_sim")


def direct_metrics(answers: Sequence[str], pred_text: str | None) -> dict[str, Any]:
    """Every direct-recognition metric of one prediction against all accepted answers."""
    pred = pred_text or ""
    return {
        "correct": any(containment_match(a, pred) for a in answers),
        "boundary_correct": any(boundary_containment_match(a, pred) for a in answers),
        "unicode_exact": any(unicode_exact_match(a, pred) for a in answers),
        "char_edit_sim": max((char_edit_similarity(a, pred) for a in answers), default=0.0),
        "is_empty_pred": not bool(unicode_normalize_answer(pred)),
    }


def _accepts(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def parse_mcq_answer(text: str | None, choices: Sequence[str]) -> int:
    """Free-form answer -> choice index (``-1`` if unparseable).

    Priority: a leading option letter (``"B"``, ``"(B)"``, ``"B. foo"``), then ``"answer (is) B"``,
    then a unique normalised choice-text containment match.
    """
    if not text:
        return -1
    n = len(choices)
    s = str(text).strip()
    for pat, flags in ((r"^\(?([A-Z])(?:[\.\):,]|\s|$)", 0), (r"answer\s*(?:is)?\s*[:\-]?\s*\(?([A-Z])\b", re.IGNORECASE)):
        m = re.search(pat, s, flags)
        if m:
            idx = ord(m.group(1).upper()) - ord("A")
            if 0 <= idx < n:
                return idx
    hits = [i for i, c in enumerate(choices) if containment_match(str(c), s)]
    return hits[0] if len(hits) == 1 else -1


def build_score_meta(logits: Tensor, protocol: str | None, provided: dict[str, Any] | None = None,
                     mass_logprobs: Tensor | None = None) -> dict[str, Any]:
    """Rich MCQ score metadata; values the scorer provided win over the derived ones.

    ``candidate_prob_mass`` = total probability of the candidate letters (``exp`` of
    ``mass_logprobs``, defaulting to ``logits`` which must then be true log-probabilities);
    ``centered_logprobs`` = logprobs minus their mean (removes the shared prefix offset);
    ``tied_indices`` = choices within ``TIE_TOL`` of the maximum.
    """
    lp = logits.double().flatten().cpu()
    mx = float(lp.max())
    tied = [i for i, v in enumerate(lp.tolist()) if v >= mx - TIE_TOL]
    ml = lp if mass_logprobs is None else mass_logprobs.double().flatten().cpu()
    meta: dict[str, Any] = {
        "scoring_protocol": protocol or DEFAULT_SCORING_PROTOCOL,
        "candidate_prob_mass": float(ml.exp().sum()),
        "centered_logprobs": [float(v) for v in (lp - lp.mean()).tolist()],
        "is_tie": len(tied) > 1,
        "tied_indices": tied,
    }
    for k in SCORE_META_KEYS:
        if provided and provided.get(k) is not None:
            meta[k] = _jsonable(provided[k])
    meta["tied_indices"] = [int(i) for i in meta["tied_indices"]]
    meta["is_tie"] = bool(meta["is_tie"])
    return meta


# --------------------------------------------------------------------------------------
# Examples, sources and clips
# --------------------------------------------------------------------------------------


@dataclass
class DirectExample:
    """Open-ended direct-recognition item (``eval_method == "containment_match"``)."""

    example_id: str
    dataset: str
    task: str
    video_id: str
    video_path: str
    question: str
    answer_text: str
    split: str = "holdout"
    metadata: dict[str, Any] = field(default_factory=dict)
    choices: list[str] = field(default_factory=list)
    answer_idx: int = -1

    @property
    def is_direct(self) -> bool:
        return True


def is_direct(ex: Any) -> bool:
    return bool(getattr(ex, "is_direct", False))


@dataclass
class ClipSource:
    video_id: str
    video_path: str = ""
    synth: dict[str, Any] | None = None  # {"kind", "seed", "name", "letterbox"}


@dataclass
class Item:
    ex: Any  # VideoQAExample | DirectExample
    src: ClipSource


@dataclass
class Clip:
    frames: Tensor  # [T, 3, S, S] uint8 (letterboxed square); float on device when GPU-resident
    valid: Tensor  # [R] bool
    rect: Tensor | None  # [T, 3, h, w] uint8 padding-free rectangular frames
    decode_ms: float
    rect_decode_ms: float = 0.0
    timestamps: list[float] = field(default_factory=list)  # seconds, one per square frame
    rect_timestamps: list[float] = field(default_factory=list)
    src: ClipSource | None = None
    # positions (in [0, T)) of the stored square frames when only a subset was decoded
    frame_positions: list[int] | None = None
    # (T_rect, tokens_per_frame) -> (frames [T_rect, 3, h, w], timestamps, decode_ms) for rect_dense arms
    extra_rect: dict[tuple[int, int], tuple[Tensor, list[float], float]] = field(default_factory=dict)


def _to_u8(x: Tensor) -> Tensor:
    return (x.clamp(0, 1) * 255.0).round().to(torch.uint8)


def _to_float(x: Tensor) -> Tensor:
    return x.float() / 255.0 if x.dtype == torch.uint8 else x.float()


def _synthetic_clip(spec: dict[str, Any], T: int, size: int, grid: int) -> Tensor:
    n_gen = max(16, T)
    if spec["kind"] == "cuts":
        clip = generate_recurring_cuts_clip(spec["seed"], num_frames=n_gen, image_size=size,
                                            cut_phase_offset=spec.get("phase", 1), name=spec["name"])
    else:
        clip = generate_micro_events_clip(spec["seed"], num_frames=n_gen, image_size=size, name=spec["name"])
    del grid
    return clip.frames[uniform_frame_indices(n_gen, T)] if n_gen != T else clip.frames


def _synthetic_times(T: int) -> list[float]:
    return [i / 2.0 for i in range(T)]


def _synthetic_content(spec: dict[str, Any], T: int, S: int, g: int) -> tuple[Tensor, Tensor, Tensor]:
    """(letterboxed square frames, real-content frames, valid ``[R]``) of a synthetic clip, float."""
    frames = _synthetic_clip(spec, T, S, g)  # [T, 3, S, S] float
    if spec.get("letterbox"):
        content = frames[:, :, S // 4 : S - S // 4, :]  # 2:1 landscape content
        return letterbox_frames(content, S), content, valid_region_mask_from_shape(
            content.shape[-2], content.shape[-1], S, g, g)
    return frames, frames, torch.ones(g * g, dtype=torch.bool)


def _decode_subset_pyav(path: str, num_frames: int, positions: Sequence[int]) -> tuple[Tensor, list[float]]:
    """Decode only ``positions`` of the ``num_frames`` uniform (TSN-centre) samples: frames are
    streamed until the last wanted one and only the wanted frames are converted to RGB."""
    import av  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    with av.open(path) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or 0.0) or 25.0
        total = int(stream.frames or 0)
        if total <= 0:
            raise RuntimeError("unknown frame count")
        wanted = uniform_frame_indices(total, num_frames)
        need = {wanted[p] for p in positions}
        got: dict[int, Any] = {}
        for i, fr in enumerate(container.decode(stream)):
            if i in need:
                got[i] = (fr.to_ndarray(format="rgb24"), float(fr.time) if fr.time is not None else i / rate)
            if i >= max(need):
                break
        if len(got) < len(need):
            raise RuntimeError("short decode")
    picked = [got[wanted[p]] for p in positions]
    arr = torch.from_numpy(np.stack([p[0] for p in picked])).permute(0, 3, 1, 2)
    return arr.float() / 255.0, [p[1] for p in picked]


def load_rect_frames(src: ClipSource, T: int, tokens_per_frame: int, args: argparse.Namespace
                     ) -> tuple[Tensor, list[float], float]:
    """Padding-free rectangular ``T``-frame decode: (uint8 ``[T, 3, h, w]``, timestamps, decode ms)."""
    t0 = time.perf_counter()
    if src.synth is not None:
        _, content, _ = _synthetic_content(src.synth, T, args.native_size, args.grid)
        rect = resize_frames_rectangular(content, target_tokens_per_frame=tokens_per_frame,
                                         patch_size=args.patch_size, merge_size=2)
        times = _synthetic_times(T)
    else:
        rect, times = decode_video_frames_rectangular(src.video_path, num_frames=T, target_tokens_per_frame=tokens_per_frame,
                                                      patch_size=args.patch_size, merge_size=2)
    rect = _to_u8(rect)
    return rect, [float(t) for t in times], (time.perf_counter() - t0) * 1000.0


def load_clip(src: ClipSource, T: int, args: argparse.Namespace, rect_tokens_per_frame: int | None,
              square: bool = True, frame_subset: Sequence[int] | None = None) -> Clip:
    """Decode / generate ``T`` frames (+ the valid-region mask, timestamps and optional
    rectangular frames).

    ``square=False`` skips the letterboxed decode (an arm that only needs the rectangular frames).
    ``frame_subset`` decodes only those positions of the ``T`` uniform samples (e.g. the 4 frames of
    a temporal-stride arm); ``Clip.frame_positions`` then records them.
    """
    S, g = args.native_size, args.grid
    subset = sorted({int(p) for p in frame_subset}) if frame_subset is not None else None
    if src.synth is not None:
        t0 = time.perf_counter()
        frames, content, valid = _synthetic_content(src.synth, T, S, g)
        times = _synthetic_times(T)
        if subset is not None:
            frames, times = frames[subset], [times[p] for p in subset]
        decode_ms = (time.perf_counter() - t0) * 1000.0
        rect, rect_ms = None, 0.0
        if rect_tokens_per_frame:
            t1 = time.perf_counter()
            rect = _to_u8(resize_frames_rectangular(content, target_tokens_per_frame=rect_tokens_per_frame,
                                                    patch_size=args.patch_size, merge_size=2))
            rect_ms = (time.perf_counter() - t1) * 1000.0
            if not square:  # the rect-only arm pays for producing its source frames
                rect_ms, decode_ms = rect_ms + decode_ms, 0.0
        if not square:
            frames, times = frames[:0], []
        return Clip(_to_u8(frames), valid.bool().flatten().cpu(), rect, decode_ms, rect_ms,
                    timestamps=times, rect_timestamps=_synthetic_times(T) if rect is not None else [], src=src,
                    frame_positions=subset)
    t0 = time.perf_counter()
    times: list[float] = []
    if square and subset is not None:
        try:
            raw, times = _decode_subset_pyav(src.video_path, T, subset)
        except Exception:  # noqa: BLE001 - fall back to the full uniform decode, then select
            frames_all, times_all, meta = decode_video_frames_with_meta(src.video_path, num_frames=T, target_size=S)
            frames, times = frames_all[subset], [times_all[p] for p in subset]
        else:
            frames, meta = letterbox_frames_with_meta(raw, S)
        valid = meta.valid_region_mask(g, g)
    elif square:
        frames, times, meta = decode_video_frames_with_meta(src.video_path, num_frames=T, target_size=S)
        valid = meta.valid_region_mask(g, g)
    else:
        frames, valid = torch.zeros(0, 3, S, S), torch.ones(g * g, dtype=torch.bool)
    decode_ms = (time.perf_counter() - t0) * 1000.0 if square else 0.0
    rect, rect_ms, rect_times = None, 0.0, []
    if rect_tokens_per_frame:
        t1 = time.perf_counter()
        rect, rect_times = decode_video_frames_rectangular(src.video_path, num_frames=T,
                                                           target_tokens_per_frame=rect_tokens_per_frame,
                                                           patch_size=args.patch_size, merge_size=2)
        rect = _to_u8(rect)
        rect_ms = (time.perf_counter() - t1) * 1000.0
    return Clip(_to_u8(frames), valid.bool().flatten().cpu(), rect, decode_ms, rect_ms,
                timestamps=[float(t) for t in times], rect_timestamps=[float(t) for t in rect_times], src=src,
                frame_positions=subset if square else None)


def interleave_by_task(items: Sequence[Item]) -> list[Item]:
    """Round-robin over tasks (stable within a task) so ``--max-examples`` covers every task."""
    by_task: dict[str, list[Item]] = {}
    for it in items:
        by_task.setdefault(f"{it.ex.dataset}/{it.ex.task}", []).append(it)
    queues = [by_task[k] for k in sorted(by_task)]
    out: list[Item] = []
    i = 0
    while any(i < len(q) for q in queues):
        out.extend(q[i] for q in queues if i < len(q))
        i += 1
    return out


def synthetic_items(n: int, seed: int) -> list[Item]:
    """Offline stand-ins: recurring-cut / micro-event clips, 2 MCQs each; odd clips letterboxed 2:1."""
    out: list[Item] = []
    for c in range(max(1, math.ceil(n / 2))):
        kind = "cuts" if c % 2 == 0 else "micro"
        name = f"syn_{kind}_{c:02d}"
        spec = {"kind": kind, "seed": seed + c, "name": name, "phase": 1 + c % 3, "letterbox": c % 2 == 1}
        src = ClipSource(f"synthetic:{name}", "", spec)
        if kind == "cuts":
            qa = [("How many distinct rooms appear in the video?", ["1", "2", "3", "4"], 1),
                  ("Does the camera cut back to a room it already showed?", ["yes", "no"], 0)]
        else:
            qa = [("How many brief indicator flashes happen?", ["3", "4", "5", "6", "7"], (seed + c) % 5),
                  ("Is any indicator lit on the first frame?", ["yes", "no"], 1)]
        for j, (q, choices, ans) in enumerate(qa):
            if len(out) >= n:
                break
            ex = VideoQAExample(example_id=f"synthetic:{name}:{j}", dataset="synthetic", task=f"synthetic_{kind}",
                                video_id=src.video_id, video_path="", question=q, choices=choices, answer_idx=ans,
                                answer_letter=LETTERS[ans], split="dev", metadata={"synthetic": True})
            out.append(Item(ex, src))
    return out


def load_manifest_items(path: str | Path, force_direct: bool = False) -> list[Any]:
    """JSONL manifest -> MCQ :class:`VideoQAExample` and/or :class:`DirectExample` items."""
    out: list[Any] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            method = d.get("eval_method") or (d.get("metadata") or {}).get("eval_method")
            if force_direct or method == "containment_match" or len(d.get("choices") or []) < 2:
                out.append(DirectExample(
                    example_id=str(d["example_id"]), dataset=str(d.get("dataset", "-")), task=str(d.get("task", "-")),
                    video_id=str(d["video_id"]), video_path=str(d.get("video_path", "")), question=str(d["question"]),
                    answer_text=str(d.get("answer_text", d.get("answer", ""))), split=str(d.get("split", "holdout")),
                    metadata=dict(d.get("metadata") or {}),
                ))
            else:
                out.append(VideoQAExample.from_dict(d))
    return out


def _group_videos_adjacent(items: Sequence[Item]) -> list[Item]:
    first_seen = {v: i for i, v in reversed(list(enumerate(it.ex.video_id for it in items)))}
    return sorted(items, key=lambda it: first_seen[it.ex.video_id])  # questions of a video adjacent


def load_items(args: argparse.Namespace, pool: bool = False) -> list[Item]:
    """``--max-examples`` items (questions of a video adjacent). ``pool=True`` returns the whole
    (task-interleaved) candidate pool instead, for a later balanced sub-selection."""
    if not args.manifest:
        return synthetic_items(4 * args.max_examples if pool else args.max_examples, args.seed)
    exs = load_manifest_items(args.manifest, force_direct=args.direct_recognition)
    if args.tasks:
        keep = set(args.tasks.split(","))
        exs = [e for e in exs if e.task in keep]
    items = interleave_by_task([Item(e, ClipSource(e.video_id, e.video_path)) for e in exs])
    return items if pool else _group_videos_adjacent(items[: args.max_examples])


def answer_balanced(items: Sequence[Item], n: int) -> list[Item]:
    """MCQ items balanced over the gold answer position: round-robin over ``answer_idx`` buckets
    (``0, 1, 2, 3, ...``; task-interleaved order kept within a bucket), then videos made adjacent."""
    buckets: dict[int, list[Item]] = {}
    for it in items:
        if not is_direct(it.ex):
            buckets.setdefault(int(it.ex.answer_idx), []).append(it)
    keys = sorted(buckets)
    out: list[Item] = []
    i = 0
    while len(out) < n and any(i < len(buckets[k]) for k in keys):
        for k in keys:
            if i < len(buckets[k]) and len(out) < n:
                out.append(buckets[k][i])
        i += 1
    return _group_videos_adjacent(out)


def group_by_video(items: Sequence[Item]) -> list[list[Item]]:
    groups: list[list[Item]] = []
    for it in items:
        if groups and groups[-1][0].ex.video_id == it.ex.video_id:
            groups[-1].append(it)
        else:
            groups.append([it])
    return groups


# --------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------


@dataclass
class VisualBundle:
    tokens: Tensor  # [..., tpr, D]
    deepstack: list[Tensor] | None = None


def _flat(bundle: VisualBundle) -> tuple[Tensor, list[Tensor] | None]:
    tok = bundle.tokens.reshape(-1, bundle.tokens.shape[-1])
    ds = [d.reshape(-1, d.shape[-1]) for d in bundle.deepstack] if bundle.deepstack else None
    return tok, ds


class StubMCQScorer:
    """Deterministic stand-in for the LLM: hashed text embeddings + projected visual mean."""

    def __init__(self, vis_dim: int, dim: int = 64, seed: int = 0) -> None:
        self.dim = dim
        self.proj = torch.randn(vis_dim, dim, generator=_gen("stub-scorer", seed)) / math.sqrt(vis_dim)

    def _text(self, text: str) -> Tensor:
        return torch.randn(self.dim, generator=_gen("stub-text", text))

    def context(self, question: str, visual_tokens: Tensor | None, protocol: str | None = None) -> Tensor:
        ctx = 0.5 * self._text(question)
        if protocol and protocol != DEFAULT_SCORING_PROTOCOL:  # each protocol = a slightly different prompt
            ctx = ctx + 0.25 * self._text(f"protocol:{protocol}")
        if visual_tokens is not None and visual_tokens.numel() > 0:
            v = visual_tokens.float().reshape(-1, visual_tokens.shape[-1]).mean(0).cpu() @ self.proj
            ctx = ctx + v / (v.norm() + 1e-6) * math.sqrt(self.dim)
        return ctx

    def score(self, question: str, choices: Sequence[str], visual_tokens: Tensor | None,
              protocol: str | None = None) -> Tensor:
        ctx = self.context(question, visual_tokens, protocol)
        return torch.stack([ctx @ self._text(c) / math.sqrt(self.dim) for c in choices])

    def mass_logprobs(self, scores: Tensor) -> Tensor:
        """Stub 'vocabulary': the choice scores plus one fixed non-candidate logit (0)."""
        return torch.log_softmax(torch.cat([scores.double(), torch.zeros(1, dtype=torch.float64)]), 0)[:-1]

    def generate(self, question: str, visual_tokens: Tensor | None) -> str:
        words = [w for w in re.split(r"\W+", question) if w] or ["none"]
        ctx = self.context(question, visual_tokens)
        return words[int(ctx.abs().argmax()) % len(words)]


class StubBackend:
    """Tiny real sparse ViTs (shared weights) + hashed MCQ scorer, CPU friendly."""

    name = "stub"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.foveal.sparse_vit import SparseFovealViT  # noqa: PLC0415

        self.device = device
        self.grid = args.grid
        cfg = SimpleNamespace(backbone="stub", model_id=None, embed_dim=args.stub_dim, depth=args.stub_depth,
                              num_heads=args.stub_heads, use_per_frame_varlen=True)
        hi = SimpleNamespace(native_size=args.native_size, patch_size=args.patch_size, grid_h=args.grid, grid_w=args.grid)
        lo = SimpleNamespace(native_size=args.native_size // 2, patch_size=args.patch_size,
                             grid_h=args.grid // 2, grid_w=args.grid // 2)
        torch.manual_seed(args.seed)
        self.vit = SparseFovealViT(cfg, hi, attn_impl="padded").to(device).eval()
        sd = self.vit.state_dict()
        self.vit_low = SparseFovealViT(cfg, lo, attn_impl="padded").to(device).eval()
        self.vit_low.load_state_dict(sd, strict=False)
        self.vit_video = SparseFovealViT(cfg, hi, attn_impl="padded", native_video_mode=True).to(device).eval()
        self.vit_video.load_state_dict(sd, strict=False)
        # independent attention implementation = "native" reference for the stub self-check
        self.vit_video_ref = SparseFovealViT(cfg, hi, attn_impl="mask", native_video_mode=True).to(device).eval()
        self.vit_video_ref.load_state_dict(sd, strict=False)
        self.scorer = StubMCQScorer(args.stub_dim, seed=args.seed)
        self.tokens_per_region = self.vit.tokens_per_region
        self._sparse_kw = {"sorted_by_time": True} if "sorted_by_time" in inspect.signature(self.vit.forward).parameters else {}

    # -- vision ---------------------------------------------------------------------
    @staticmethod
    def _unpack_dense(out: Any, T: int, R: int) -> VisualBundle:
        tpr = out.region_tokens.shape[2]
        tok = out.region_tokens[0].reshape(T, R, tpr, -1)
        ds = [d[0].reshape(T, R, tpr, -1) for d in out.deepstack_tokens] if out.deepstack_tokens else None
        return VisualBundle(tok, ds)

    @torch.no_grad()
    def encode_dense(self, frames: Tensor) -> VisualBundle:
        """``[T, 3, S, S]`` (on device) -> ``[T, R, tpr, D]``."""
        return self._unpack_dense(self.vit.forward_dense(frames[None]), frames.shape[0], self.vit.num_regions)

    @torch.no_grad()
    def encode_sparse(self, frames: Tensor, t_idx: Tensor, r_idx: Tensor) -> VisualBundle:
        """ONE packed sparse forward over all selected ``(t, r)`` of the clip -> ``[K, tpr, D]``."""
        dev = frames.device
        out = self.vit(frames[None], t_idx[None].to(dev), r_idx[None].to(dev), **self._sparse_kw)
        return VisualBundle(out.region_tokens[0], [d[0] for d in out.deepstack_tokens] if out.deepstack_tokens else None)

    @torch.no_grad()
    def encode_lowres(self, frames: Tensor) -> VisualBundle:
        S = self.vit_low.native_size
        low = F.interpolate(frames.float(), size=(S, S), mode="bilinear", align_corners=False, antialias=True)
        return self._unpack_dense(self.vit_low.forward_dense(low[None]), frames.shape[0], self.vit_low.num_regions)

    @torch.no_grad()
    def encode_rect(self, frames: Tensor) -> tuple[VisualBundle, Tensor]:
        """Padding-free rectangular frames ``[T, 3, h, w]`` -> (``[N, 1, D]`` tokens, coords ``[N, 3]``)."""
        out = self.vit.forward_rectangular_dense(frames[None])
        ds = [d[0] for d in out.deepstack_tokens] if out.deepstack_tokens else None
        return VisualBundle(out.region_tokens[0], ds), out.coords_tyx[0]

    @torch.no_grad()
    def encode_video(self, frames: Tensor, native: bool) -> tuple[VisualBundle, Tensor, Tensor | None]:
        """Native video mode (``temporal_patch_size=2``): custom dense or native dense reference."""
        vit = self.vit_video_ref if native else self.vit_video
        out = vit.forward_native_dense(frames[None]) if native else vit.forward_dense(frames[None])
        ds = [d[0] for d in out.deepstack_tokens] if out.deepstack_tokens else None
        return VisualBundle(out.region_tokens[0], ds), out.coords_tyx[0], out.grid_thw

    # -- language -------------------------------------------------------------------
    def score(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None, deepstack: Sequence[Tensor] | None = None,
              tokens_per_region: int | None = None, grid_thw: Tensor | None = None,
              scoring_protocol: str | None = None) -> Tensor:
        del coords, deepstack, tokens_per_region, grid_thw
        return self.scorer.score(ex.question, ex.choices, tokens, scoring_protocol)

    def score_detailed(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None,
                       deepstack: Sequence[Tensor] | None = None, tokens_per_region: int | None = None,
                       grid_thw: Tensor | None = None, scoring_protocol: str | None = None) -> dict[str, Any]:
        """``{"logits": [C] tensor, **score metadata}`` (see :func:`build_score_meta`)."""
        s = self.score(ex, tokens, coords, deepstack, tokens_per_region, grid_thw, scoring_protocol)
        return {"logits": s, **build_score_meta(s, scoring_protocol, mass_logprobs=self.scorer.mass_logprobs(s))}

    @torch.no_grad()
    def score_native_hf(self, ex: Any, frames: Tensor, timestamps: Sequence[float] | None = None,
                        scoring_protocol: str | None = None) -> Tensor:
        """Stub stand-in for HF native video scoring: independent attention implementation."""
        del timestamps
        bundle, _, _ = self.encode_video(frames.to(self.device), native=True)
        return self.scorer.score(ex.question, ex.choices, bundle.tokens, scoring_protocol)

    def generate_text_detailed(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None,
                               deepstack: Sequence[Tensor] | None = None, tokens_per_region: int | None = None,
                               max_new_tokens: int = 32, *, fixed_grid_thw: Sequence[int] | None = None) -> dict[str, Any]:
        """``{"text", "num_generated_tokens", "hit_max_tokens"}`` (stub: one whitespace token per word)."""
        del coords, deepstack, tokens_per_region, fixed_grid_thw
        text = self.scorer.generate(ex.question, tokens)
        n = len(text.split())
        return {"text": text, "num_generated_tokens": n, "hit_max_tokens": n >= max_new_tokens}

    def generate_text(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None,
                      deepstack: Sequence[Tensor] | None = None, tokens_per_region: int | None = None) -> str:
        return self.generate_text_detailed(ex, tokens, coords, deepstack, tokens_per_region)["text"]

    def generate_mcq_answer(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None,
                            deepstack: Sequence[Tensor] | None = None, tokens_per_region: int | None = None
                            ) -> dict[str, Any]:
        """Free-form (greedy) answer to the MCQ prompt -> ``{"gen_text", "gen_idx"}``."""
        del coords, deepstack, tokens_per_region
        s = self.scorer.score(ex.question, ex.choices, tokens, "free_generation")
        idx = int(s.argmax())
        text = f"{LETTERS[idx]}. {ex.choices[idx]}"
        return {"gen_text": text, "gen_idx": parse_mcq_answer(text, ex.choices)}

    @torch.no_grad()
    def parity_stages(self, ex: Any, frames: Tensor, timestamps: Sequence[float] | None = None,
                      scoring_protocol: str | None = None) -> dict[str, Any]:
        """4-stage native-video parity self-check -> ``{stage: [C] logits}`` (+ ``"errors"``).

        Stub mapping: (1) the independent (mask-attention) native dense tower scored as the
        "HF native" reference; (2) the same features replayed through the scaffold; (3) the
        custom (padded-attention) ``forward_native_dense``; (4) full-keep sparse forward."""
        del timestamps
        fr = frames.to(self.device).float()
        q, ch, p = ex.question, ex.choices, scoring_protocol
        ref, _, _ = self.encode_video(fr, native=True)
        out: dict[str, Any] = {"errors": {}}
        out["stage1_hf_native"] = self.scorer.score(q, ch, ref.tokens, p)
        out["stage2_hf_features_scaffold"] = self.scorer.score(q, ch, _flat(ref)[0], p)
        o3 = self.vit_video.forward_native_dense(fr[None])
        out["stage3_custom_native_dense"] = self.scorer.score(q, ch, o3.region_tokens[0], p)
        t_idx, r_idx = self.vit_video._all_slots(fr[None])
        o4 = self.vit_video(fr[None], t_idx, r_idx, **self._sparse_kw)
        out["stage4_fullkeep_sparse"] = self.scorer.score(q, ch, o4.region_tokens[0], p)
        return out

    # -- native video mode on temporal groups (pre_e integrity, e4) ----------------------
    def _stub_seq_len(self, ex: Any, n_vis: int, groups: int) -> int:
        """Stub prompt length: words of question + options, visual tokens and, per temporal group,
        a ``<t seconds>`` timestamp + ``<|vision_start|>`` / ``<|vision_end|>`` delimiters."""
        text = " ".join([ex.question, *[str(c) for c in ex.choices]])
        return len([w for w in re.split(r"\W+", text) if w]) + int(n_vis) + 3 * int(groups)

    @torch.no_grad()
    def _native_dense_regions(self, frames: Tensor) -> VisualBundle:
        """Dense native-video tower -> region-major ``[G, R, tpr, D]`` (+ DeepStack)."""
        out = self.vit_video.forward_dense(frames[None])
        G, R = self.vit_video.num_time_slots(frames.shape[0]), self.vit_video.num_regions
        tpr = out.region_tokens.shape[-2]
        ds = [d[0].reshape(G, R, tpr, -1) for d in out.deepstack_tokens] if out.deepstack_tokens else None
        return VisualBundle(out.region_tokens[0].reshape(G, R, tpr, -1), ds)

    @torch.no_grad()
    def native_partial_mask_check(self, ex: Any, frames: Tensor, timestamps: Sequence[float] | None,
                                  masks: dict[str, Tensor], scoring_protocol: str | None = None) -> dict[str, Any]:
        """Per partial ``[G, R]`` mask: full native features + raster keep-mask vs an explicit region
        gather re-ordered to raster (stub: features from :meth:`_native_dense_regions`)."""
        del timestamps
        fr = frames.to(self.device).float()
        reg = self._native_dense_regions(fr)
        G, R, tpr, _ = reg.tokens.shape
        side = int(round(math.sqrt(tpr)))
        full = reg.tokens.reshape(G, self.grid, self.grid, side, side, -1).permute(0, 1, 3, 2, 4, 5).reshape(
            -1, reg.tokens.shape[-1])  # HF-like raster order
        out: dict[str, Any] = {}
        for name, m in masks.items():
            keep = region_mask_to_native_visual_keep_mask(m, self.grid, self.grid, tpr).to(full.device)
            a = full[keep]
            b, _ = reorder_sparse_region_tokens_for_hf_scaffold(reg.tokens[m.to(reg.tokens.device)], None,
                                                                _coords(m, self.grid).to(full.device), tpr)
            la = self.scorer.score(ex.question, ex.choices, a, scoring_protocol)
            lb = self.scorer.score(ex.question, ex.choices, b, scoring_protocol)
            out[name] = _partial_check_row(a, b, la, lb, m, keep)
        return out

    @torch.no_grad()
    def native_video_score(self, ex: Any, frames: Tensor, timestamps: Sequence[float] | None, mask: Tensor,
                           encode: str, scoring_protocol: str | None = None, cache: "VideoCache | None" = None,
                           frames_key: Any = (), mask_key: Any = None) -> dict[str, Any]:
        """Score an MCQ on the ``[G, R]`` temporal-group mask in native video mode.

        ``encode="gather"``: dense native tower, selected regions gathered; ``"sparse"``: ONE packed
        sparse forward of the selected ``(group, region)`` slots (+ retention vs the dense tokens).
        Tokens are re-ordered to native raster order before scoring."""
        del timestamps
        cache = cache or VideoCache("-", enabled=False)
        dev, g = self.device, self.grid
        fr = frames.to(dev).float()
        dense, dense_ms = cache.memo(("native_dense", frames_key), lambda: timed(dev, lambda: self._native_dense_regions(fr)))
        G, R, tpr, _ = dense.tokens.shape
        m = mask.bool().cpu()
        res: dict[str, Any] = {}
        if encode == "gather":
            md = m.to(dense.tokens.device)
            bundle, vision_ms = VisualBundle(dense.tokens[md], [d[md] for d in dense.deepstack] if dense.deepstack else None), dense_ms
        else:
            def run_sp() -> VisualBundle:
                t_idx, r_idx = m.nonzero(as_tuple=True)
                enc = self.vit_video(fr[None], t_idx[None].to(dev), r_idx[None].to(dev), **self._sparse_kw)
                return VisualBundle(enc.region_tokens[0], [d[0] for d in enc.deepstack_tokens] if enc.deepstack_tokens else None)

            if mask_key is not None:
                bundle, vision_ms = cache.memo(("native_sparse", frames_key, mask_key), lambda: timed(dev, run_sp))
            else:
                bundle, vision_ms = timed(dev, run_sp)
            res.update(retention_metrics(bundle, dense, m))
        vis, _ = reorder_sparse_region_tokens_for_hf_scaffold(bundle.tokens, bundle.deepstack, _coords(m, g).to(dev), tpr)
        logits, llm_ms = timed(dev, lambda: self.scorer.score(ex.question, ex.choices, vis, scoring_protocol))
        res.update({"logits": logits, **build_score_meta(logits, scoring_protocol, mass_logprobs=self.scorer.mass_logprobs(logits)),
                    "num_visual_tokens": int(vis.shape[0]), "total_seq_len": self._stub_seq_len(ex, vis.shape[0], G),
                    "vision_ms": vision_ms, "llm_ms": llm_ms, "num_time_groups": G})
        return res


def _partial_check_row(a: Tensor, b: Tensor, la: Any, lb: Any, mask: Tensor, keep: Tensor) -> dict[str, Any]:
    la, lb = _to_logits(la).double(), _to_logits(lb).double()
    feat = float((a.float() - b.float().to(a.device)).abs().max()) if a.numel() and a.shape == b.shape else (
        0.0 if a.shape == b.shape else float("inf"))
    return {"n_regions": int(mask.sum()), "n_tokens": int(keep.sum()), "groups_empty": int((mask.sum(1) == 0).sum()),
            "max_abs_diff": feat, "max_abs_dlogit": float((la - lb).abs().max()),
            "agree": int(la.argmax()) == int(lb.argmax())}


class Qwen3VLBackend(StubBackend):  # pragma: no cover - needs HF weights + a GPU
    """Qwen3-VL-4B: ONE set of weights shared by ``vit``, ``vit_low``, ``vit_video`` and the oracle."""

    name = "qwen3vl"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.foveal.sparse_vit import SparseFovealViT, _Qwen3VLBackbone  # noqa: PLC0415
        from jepacodec.oracle.taylor import Qwen3VLTaylorOracle  # noqa: PLC0415

        self.device = device
        self.grid = args.grid
        model_id = args.model_id or Qwen3VLTaylorOracle.DEFAULT_MODEL_ID
        self.oracle = Qwen3VLTaylorOracle(model_id=model_id, device=device).load()
        visual = getattr(getattr(self.oracle.model, "model", self.oracle.model), "visual", None)
        if visual is None:
            visual = getattr(self.oracle.model, "visual")
        cfg = SimpleNamespace(backbone="qwen3_vl_4b", model_id=model_id, embed_dim=1024, depth=24, num_heads=16,
                              use_per_frame_varlen=True)
        hi = SimpleNamespace(native_size=args.native_size, patch_size=args.patch_size, grid_h=args.grid, grid_w=args.grid)
        lo = SimpleNamespace(native_size=args.native_size // 2, patch_size=args.patch_size,
                             grid_h=args.grid // 2, grid_w=args.grid // 2)

        def make(grid: Any, video: bool) -> Any:
            vit = SparseFovealViT(cfg, grid, native_video_mode=video).to(device).eval()
            vit._hf = _Qwen3VLBackbone(model_id, vit, visual=visual)
            return vit

        self.vit = make(hi, False)
        self.vit_low = make(lo, False)
        self.vit_video = make(hi, True)
        self.vit_video_ref = self.vit_video
        self.tokens_per_region = self.vit.tokens_per_region
        self._sparse_kw = {"sorted_by_time": True} if "sorted_by_time" in inspect.signature(self.vit.forward).parameters else {}

    def encode_video(self, frames: Tensor, native: bool) -> tuple[VisualBundle, Tensor, Tensor | None]:
        out = self.vit_video.forward_native_dense(frames[None]) if native else self.vit_video.forward_dense(frames[None])
        ds = [d[0] for d in out.deepstack_tokens] if out.deepstack_tokens else None
        return VisualBundle(out.region_tokens[0], ds), out.coords_tyx[0], out.grid_thw

    def score_detailed(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None,
                       deepstack: Sequence[Tensor] | None = None, tokens_per_region: int | None = None,
                       grid_thw: Tensor | None = None, scoring_protocol: str | None = None,
                       fixed_grid_thw: Sequence[int] | None = None) -> dict[str, Any]:
        fn = self.oracle.score_mcq_choices
        proto = scoring_protocol or DEFAULT_SCORING_PROTOCOL
        kw: dict[str, Any] = {} if fixed_grid_thw is None or tokens is None else {"fixed_grid_thw": tuple(fixed_grid_thw)}
        out = _call_supported(
            fn, question=ex.question, choices=list(ex.choices), visual_tokens=tokens,
            deepstack_tokens=deepstack, coords_tyx=coords, text_only=tokens is None,
            tokens_per_region=tokens_per_region or self.tokens_per_region, scoring_protocol=proto, **kw,
        )
        logits = _to_logits(out)
        applied = proto if _accepts(fn, "scoring_protocol") else "oracle_default"
        return {"logits": logits, **build_score_meta(logits, applied, out if isinstance(out, dict) else None)}

    def score(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None, deepstack: Sequence[Tensor] | None = None,
              tokens_per_region: int | None = None, grid_thw: Tensor | None = None,
              scoring_protocol: str | None = None) -> Tensor:
        return self.score_detailed(ex, tokens, coords, deepstack, tokens_per_region, grid_thw, scoring_protocol)["logits"]

    def score_native_hf(self, ex: Any, frames: Tensor, timestamps: Sequence[float] | None = None,
                        scoring_protocol: str | None = None) -> Tensor:
        return _to_logits(_call_supported(
            self.oracle.score_mcq_native_hf, frames.float().cpu(), ex.question, list(ex.choices), fps=2.0,
            native_video_mode=True, timestamps_sec=list(timestamps) if timestamps else None,
            scoring_protocol=scoring_protocol or DEFAULT_SCORING_PROTOCOL))

    def generate_mcq_answer(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None,
                            deepstack: Sequence[Tensor] | None = None, tokens_per_region: int | None = None
                            ) -> dict[str, Any]:
        fn = getattr(self.oracle, "generate_mcq_answer", None)
        if fn is None:  # older oracle: greedy decode of the MCQ prompt through our own loop
            opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(ex.choices))
            q = SimpleNamespace(question=f"{ex.question}\n{opts}\nAnswer with the option's letter.")
            text = self.generate_text(q, tokens, coords, deepstack, tokens_per_region)
            return {"gen_text": text, "gen_idx": parse_mcq_answer(text, ex.choices)}
        out = _call_supported(fn, question=ex.question, choices=list(ex.choices), foveal_tokens=tokens,
                              deepstack_tokens=deepstack, coords_tyx=coords, text_only=tokens is None,
                              tokens_per_region=tokens_per_region or self.tokens_per_region,
                              scoring_protocol="no_prefix")
        idx = None
        if isinstance(out, dict):
            text = str(out.get("text") or out.get("generated_text") or out.get("answer") or "")
            idx = out.get("pred_idx", out.get("parsed_idx"))
        else:
            text = str(out)
        if idx is None or int(idx) < 0:
            idx = parse_mcq_answer(text, ex.choices)
        return {"gen_text": text, "gen_idx": int(idx)}

    @staticmethod
    def _unpack_hf_features(feats: Any) -> tuple[Tensor, list[Tensor] | None]:
        if isinstance(feats, dict):
            vis = next(feats[k] for k in ("visual_tokens", "video_embeds", "embeds", "tokens") if k in feats)
            ds = next((feats[k] for k in ("deepstack_tokens", "deepstack", "deepstack_embeds") if k in feats), None)
            return vis, (list(ds) if ds is not None else None)
        if isinstance(feats, (tuple, list)):
            return feats[0], (list(feats[1]) if len(feats) > 1 and feats[1] is not None else None)
        return feats, None

    @torch.no_grad()
    def parity_stages(self, ex: Any, frames: Tensor, timestamps: Sequence[float] | None = None,
                      scoring_protocol: str | None = None) -> dict[str, Any]:
        """Stage 1 HF native video; 2 HF visual features replayed on the HF-input scaffold
        (:meth:`prepare_native_hf_mcq_inputs` + :meth:`extract_hf_visual_features` +
        :meth:`score_mcq_from_hf_scaffold`); 3 our ``forward_native_dense`` reordered to raster on that
        scaffold; 4 our packed sparse forward over every ``(slot, region)`` (full keep), raster
        ordered, scored through the scaffold's keep-mask path with an all-``True`` mask."""
        from jepacodec.oracle.taylor import sort_visual_tokens_raster  # noqa: PLC0415

        o, proto = self.oracle, scoring_protocol or DEFAULT_SCORING_PROTOCOL
        ts = list(timestamps) if timestamps else None
        out: dict[str, Any] = {"errors": {}}

        def stage(name: str, fn: Callable[[], Any]) -> None:
            try:
                out[name] = _to_logits(fn())
            except Exception as e:  # noqa: BLE001 - a missing / failing stage is reported, not fatal
                out["errors"][name] = f"{type(e).__name__}: {e}"

        stage("stage1_hf_native", lambda: self.score_native_hf(ex, frames, ts, proto))
        try:
            inputs = _call_supported(o.prepare_native_hf_mcq_inputs, frames.float().cpu(), ex.question, list(ex.choices),
                                     fps=2.0, timestamps_sec=ts, scoring_protocol=proto, native_video_mode=True)
        except Exception as e:  # noqa: BLE001
            for name in PARITY_STAGES[1:]:
                out["errors"][name] = f"prepare_native_hf_mcq_inputs: {type(e).__name__}: {e}"
            return out

        def scaffold(vis: Tensor, ds: list[Tensor] | None, keep: Tensor | None = None) -> Any:
            if keep is None:
                return o.score_mcq_from_hf_scaffold(inputs, vis, ds)
            return o.score_mcq_from_hf_scaffold(inputs, vis, ds, keep_visual_mask=keep)

        def hf_feats() -> Any:
            return scaffold(*self._unpack_hf_features(o.extract_hf_visual_features(inputs)))

        def ours(sparse: bool) -> Any:
            fr = frames.to(self.device).float()[None]
            if sparse:
                t_idx, r_idx = self.vit_video._all_slots(fr)
                enc = self.vit_video(fr, t_idx, r_idx, **self._sparse_kw)
            else:
                enc = self.vit_video.forward_native_dense(fr)
            tpr = enc.region_tokens.shape[-2]
            perm, _ = sort_visual_tokens_raster(enc.coords_tyx[0].to(self.device), tpr)
            tok = enc.region_tokens[0].reshape(-1, enc.region_tokens.shape[-1])[perm.to(enc.region_tokens.device)]
            ds = ([d[0].reshape(-1, d.shape[-1])[perm.to(d.device)] for d in enc.deepstack_tokens]
                  if enc.deepstack_tokens else None)
            # stage 4 also routes through the scaffold's sparse (keep-mask) path with every token kept
            keep = torch.ones(tok.shape[0], dtype=torch.bool, device=tok.device) if sparse else None
            return scaffold(tok, ds, keep)

        stage("stage2_hf_features_scaffold", hf_feats)
        stage("stage3_custom_native_dense", lambda: ours(False))
        stage("stage4_fullkeep_sparse", lambda: ours(True))
        return out

    def generate_text(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None,
                      deepstack: Sequence[Tensor] | None = None, tokens_per_region: int | None = None,
                      max_new_tokens: int = 32) -> str:
        return self.generate_text_detailed(ex, tokens, coords, deepstack, tokens_per_region, max_new_tokens)["text"]

    @torch.no_grad()
    def generate_text_detailed(self, ex: Any, tokens: Tensor | None, coords: Tensor | None = None,
                               deepstack: Sequence[Tensor] | None = None, tokens_per_region: int | None = None,
                               max_new_tokens: int = 32, *, use_kv_cache: bool = True,
                               fixed_grid_thw: Sequence[int] | None = None) -> dict[str, Any]:
        """Greedy decoding with the same native conditioning as ``score_mcq_choices`` (KV-cached on
        ``language_model`` when available, with exact uncached fallback) -> ``{"text",
        "num_generated_tokens", "hit_max_tokens"}`` (``hit_max_tokens``: no EOS within
        ``max_new_tokens``, i.e. the answer may be truncated)."""
        from jepacodec.oracle.taylor import sort_visual_tokens_raster  # noqa: PLC0415

        o = self.oracle
        tpr = tokens_per_region or self.tokens_per_region
        vis = tokens.reshape(-1, tokens.shape[-1]) if tokens is not None else None
        ds = [d.reshape(-1, d.shape[-1]) for d in deepstack] if (vis is not None and deepstack) else None
        pos_coords, pos_tpr = coords, tpr
        if vis is not None and coords is not None and tpr > 1:
            perm, pos_coords = sort_visual_tokens_raster(coords.to(o.device), tpr)
            vis = vis[perm.to(vis.device)]
            ds = [d[perm.to(d.device)] for d in ds] if ds else None
            pos_tpr = 1
        n_vis = int(vis.shape[0]) if vis is not None else 0
        prompt = o._user_prompt(f"{ex.question}\nAnswer briefly.", n_vis)
        ids, vmask = o._tokenize_prompt(prompt, n_vis)
        tok = o.processor.tokenizer
        eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
        new: list[int] = []
        stopped = False

        fixed_kw: dict[str, Any] = (
            {"fixed_grid_thw": tuple(fixed_grid_thw)} if fixed_grid_thw is not None and vis is not None else {}
        )
        lm = getattr(getattr(o.model, "model", None), "language_model", None) if use_kv_cache else None
        if lm is not None and max_new_tokens > 0:
            lm_params = inspect.signature(lm.forward).parameters
            if "use_cache" in lm_params and "past_key_values" in lm_params:
                pos0 = o.position_ids(ids, vmask, coords_tyx=pos_coords if vis is not None else None,
                                      tokens_per_region=pos_tpr, **fixed_kw)
                emb0 = o._embed(ids, vmask, vis)
                attn = torch.ones_like(ids)
                kw: dict[str, Any] = {"inputs_embeds": emb0, "attention_mask": attn, "use_cache": True}
                if pos0 is not None:
                    kw["position_ids"] = pos0
                if ds and "deepstack_visual_embeds" in lm_params and bool(vmask.any()):
                    kw["visual_pos_masks"] = vmask
                    kw["deepstack_visual_embeds"] = [d.to(emb0.device, emb0.dtype) for d in ds]
                out = lm(**kw)
                past = getattr(out, "past_key_values", None)
                if past is not None:
                    nxt = int(o._logits_at(out.last_hidden_state, torch.tensor([ids.shape[1] - 1], device=o.device))[0, 0].argmax())
                    next_pos_val = int(pos0.max().item()) + 1 if pos0 is not None else int(ids.shape[1])
                    embed_tok = o.model.get_input_embeddings()
                    for step in range(max_new_tokens):
                        if nxt in eos:
                            stopped = True
                            break
                        new.append(nxt)
                        if step + 1 >= max_new_tokens:
                            break
                        step_id = torch.tensor([[nxt]], device=o.device, dtype=ids.dtype)
                        attn = torch.cat([attn, torch.ones((1, 1), device=o.device, dtype=attn.dtype)], dim=1)
                        step_kw: dict[str, Any] = {
                            "inputs_embeds": embed_tok(step_id), "attention_mask": attn,
                            "past_key_values": past, "use_cache": True,
                        }
                        if pos0 is not None:
                            step_kw["position_ids"] = torch.full((pos0.shape[0], 1, 1), next_pos_val,
                                                                 dtype=pos0.dtype, device=o.device)
                        out = lm(**step_kw)
                        past = out.past_key_values
                        next_pos_val += 1
                        nxt = int(o._logits_at(out.last_hidden_state, torch.tensor([0], device=o.device))[0, 0].argmax())
                    return {"text": tok.decode(new, skip_special_tokens=True), "num_generated_tokens": len(new),
                            "hit_max_tokens": not stopped and len(new) >= max_new_tokens}

        for _ in range(max_new_tokens):
            m = torch.zeros_like(ids, dtype=torch.bool)
            m[:, : vmask.shape[1]] = vmask
            pos = o.position_ids(ids, m, coords_tyx=pos_coords if vis is not None else None, tokens_per_region=pos_tpr,
                                 **fixed_kw)
            hidden = o._hidden_states(o._embed(ids, m, vis), torch.ones_like(ids), pos, m, ds)
            nxt = int(o._logits_at(hidden, torch.tensor([ids.shape[1] - 1], device=o.device))[0, 0].argmax())
            if nxt in eos:
                stopped = True
                break
            new.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=o.device)], dim=1)
        return {"text": tok.decode(new, skip_special_tokens=True), "num_generated_tokens": len(new),
                "hit_max_tokens": not stopped and len(new) >= max_new_tokens}

    # -- native video mode on the Stage 4 HF scaffold (pre_e integrity, e4) --------------
    def _native_scaffold(self, ex: Any, frames: Tensor, timestamps: Sequence[float] | None,
                         scoring_protocol: str | None) -> dict[str, Any]:
        return _call_supported(self.oracle.prepare_native_hf_mcq_inputs, frames.float().cpu(), ex.question,
                               list(ex.choices), fps=2.0, timestamps_sec=list(timestamps) if timestamps else None,
                               scoring_protocol=scoring_protocol or DEFAULT_SCORING_PROTOCOL, native_video_mode=True)

    def _hf_feats_flat(self, inputs: dict[str, Any]) -> tuple[Tensor, list[Tensor] | None]:
        vis, ds = self._unpack_hf_features(self.oracle.extract_hf_visual_features(inputs))
        return vis.reshape(-1, vis.shape[-1]), ([d.reshape(-1, d.shape[-1]) for d in ds] if ds else None)

    @torch.no_grad()
    def native_partial_mask_check(self, ex: Any, frames: Tensor, timestamps: Sequence[float] | None,
                                  masks: dict[str, Tensor], scoring_protocol: str | None = None) -> dict[str, Any]:
        """HF features + ``keep_visual_mask`` vs explicitly gathered (region-major -> raster) features,
        both scored through :meth:`score_mcq_from_hf_scaffold` with the same keep mask."""
        o, g, tpr = self.oracle, self.grid, self.tokens_per_region
        side = int(round(math.sqrt(tpr)))
        inputs = self._native_scaffold(ex, frames, timestamps, scoring_protocol)
        vis, ds = self._hf_feats_flat(inputs)
        out: dict[str, Any] = {}
        for name, m in masks.items():
            G = int(m.shape[0])
            keep = region_mask_to_native_visual_keep_mask(m, g, g, tpr).to(vis.device)
            md = m.bool().to(vis.device)
            reg = _raster_to_regions(vis, G, g, g, side)[md]
            reg_ds = [_raster_to_regions(d, G, g, g, side)[md.to(d.device)] for d in ds] if ds else None
            b, b_ds = reorder_sparse_region_tokens_for_hf_scaffold(reg, reg_ds, _coords(m.cpu(), g).to(vis.device), tpr)
            la = o.score_mcq_from_hf_scaffold(inputs, vis, ds, keep_visual_mask=keep)
            lb = o.score_mcq_from_hf_scaffold(inputs, b, b_ds, keep_visual_mask=keep)
            out[name] = _partial_check_row(vis[keep], b, la, lb, m, keep)
        return out

    @torch.no_grad()
    def native_video_score(self, ex: Any, frames: Tensor, timestamps: Sequence[float] | None, mask: Tensor,
                           encode: str, scoring_protocol: str | None = None, cache: "VideoCache | None" = None,
                           frames_key: Any = (), mask_key: Any = None) -> dict[str, Any]:
        """Stage 4 HF native-video scaffold (real timestamps), built once per (video, question):
        ``gather`` = HF visual features + region keep mask; ``sparse`` = our packed sparse
        ``vit_video`` forward of the selected ``(group, region)`` slots re-ordered to raster."""
        cache = cache or VideoCache("-", enabled=False)
        o, dev, g, tpr = self.oracle, self.device, self.grid, self.tokens_per_region
        proto = scoring_protocol or DEFAULT_SCORING_PROTOCOL
        inputs = cache.memo(("native_scaffold", frames_key, ex.example_id, proto),
                            lambda: self._native_scaffold(ex, frames, timestamps, proto))
        (full, full_ds), feat_ms = cache.memo(("native_hf_feats", frames_key),
                                              lambda: timed(dev, lambda: self._hf_feats_flat(inputs)))
        m = mask.bool().cpu()
        G = int(m.shape[0])
        keep = region_mask_to_native_visual_keep_mask(m, g, g, tpr).to(full.device)
        res: dict[str, Any] = {}
        if encode == "gather":
            vis, ds, vision_ms = full, full_ds, feat_ms
        else:
            def run_sp() -> tuple[Tensor, list[Tensor] | None]:
                fr = frames.to(dev).float()[None]
                t_idx, r_idx = m.nonzero(as_tuple=True)
                enc = self.vit_video(fr, t_idx[None].to(dev), r_idx[None].to(dev), **self._sparse_kw)
                return reorder_sparse_region_tokens_for_hf_scaffold(enc.region_tokens, enc.deepstack_tokens,
                                                                    enc.coords_tyx, tpr)

            if mask_key is not None:
                (vis, ds), vision_ms = cache.memo(("native_sparse", frames_key, mask_key), lambda: timed(dev, run_sp))
            else:
                (vis, ds), vision_ms = timed(dev, run_sp)
            ref = full[keep].float()
            sp = vis.float().to(ref.device)
            res.update({
                "region_cos": float(F.cosine_similarity(sp, ref, dim=-1).mean()),
                "region_rel_l2": float(((sp - ref).norm(dim=-1) / (ref.norm(dim=-1) + 1e-8)).mean()),
                "region_norm_ratio": float((sp.norm(dim=-1) / (ref.norm(dim=-1) + 1e-8)).mean()),
                "deepstack_cos": float(torch.stack([F.cosine_similarity(s.float().to(ref.device), d[keep].float(), dim=-1).mean()
                                                    for s, d in zip(ds, full_ds)]).mean()) if ds and full_ds else None,
            })
        out, llm_ms = timed(dev, lambda: o.score_mcq_from_hf_scaffold(inputs, vis, ds, keep_visual_mask=keep))
        logits = _to_logits(out)
        n_kept = int(keep.sum())
        total = int(inputs["input_ids"].shape[-1]) - int(inputs["num_visual_tokens"]) + n_kept
        if isinstance(out, dict) and out.get("total_seq_len") is not None:
            total = int(out["total_seq_len"])
        res.update({"logits": logits, **build_score_meta(logits, proto, out if isinstance(out, dict) else None),
                    "num_visual_tokens": n_kept, "total_seq_len": total, "vision_ms": vision_ms, "llm_ms": llm_ms,
                    "num_time_groups": G})
        return res


def build_backend(args: argparse.Namespace, device: torch.device) -> StubBackend:
    if args.dry_run_stub or args.backend == "stub":
        return StubBackend(args, device)
    return Qwen3VLBackend(args, device)  # pragma: no cover


# --------------------------------------------------------------------------------------
# Peripheral encoders (router semantic signals)
# --------------------------------------------------------------------------------------


class StubDinoFeatures:
    """Frozen random projection of 4x4-pooled RGB per region (image backbone, stride 1)."""

    def __init__(self, name: str, grid: int, device: torch.device, dim: int = 64) -> None:
        self.grid = grid
        self.proj = (torch.randn(48, dim, generator=_gen("stub-periph", name)) / math.sqrt(48)).to(device)

    def latents(self, frames: Tensor) -> Tensor:
        T, g = frames.shape[0], self.grid
        x = F.adaptive_avg_pool2d(frames.float(), (4 * g, 4 * g))
        x = x.view(T, 3, g, 4, g, 4).permute(0, 2, 4, 1, 3, 5).reshape(T, g * g, 48)
        return F.layer_norm(x @ self.proj, (self.proj.shape[1],))

    @torch.no_grad()
    def __call__(self, frames: Tensor) -> PeripheralOutput:
        z = self.latents(frames)[None]
        return PeripheralOutput(region_latents=z, subpatch_latents=z.unsqueeze(3).expand(-1, -1, -1, 4, -1))


class StubVJEPAFeatures(StubDinoFeatures):
    """Video backbone stand-in: tubelet = 2 frames (pair-mean latents), legacy linear interpolation."""

    @torch.no_grad()
    def __call__(self, frames: Tensor) -> PeripheralOutput:
        z = self.latents(frames)  # [T, R, D]
        T, R, D = z.shape
        if T % 2:
            z = torch.cat([z, z[-1:]], 0)
        tub = z.view(-1, 2, R, D).mean(1)  # [T_g, R, D]
        tg = tub.shape[0]
        lin = F.interpolate(tub.permute(1, 2, 0).reshape(1, R * D, tg), size=2 * tg, mode="linear", align_corners=False)
        region = lin.reshape(R, D, 2 * tg).permute(2, 0, 1)[:T][None]
        return PeripheralOutput(region_latents=region, subpatch_latents=region.unsqueeze(3).expand(-1, -1, -1, 4, -1),
                                tubelet_latents=tub[None], temporal_stride=2)


class HFPeripheral:  # pragma: no cover - needs HF weights
    def __init__(self, backbone: str, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.config import GridConfig, PeripheralConfig  # noqa: PLC0415
        from jepacodec.peripheral.encoder import PeripheralEncoder  # noqa: PLC0415

        size = 192 if backbone == "vjepa21_vitb16" else 224
        grid = GridConfig(native_size=args.native_size, peripheral_size=size, grid_h=args.grid, grid_w=args.grid,
                          chunk_frames=args.chunk_frames)
        self.enc = PeripheralEncoder(PeripheralConfig(backbone=backbone), grid).to(device).eval()
        self.enc.load_backbone()

    @torch.no_grad()
    def __call__(self, frames: Tensor) -> PeripheralOutput:
        return self.enc(frames[None].float())


class Peripherals:
    """Lazily built peripheral encoders, keyed ``dinov2`` / ``vjepa``."""

    def __init__(self, backend: StubBackend, args: argparse.Namespace) -> None:
        self.backend, self.args = backend, args
        self._mods: dict[str, Callable[[Tensor], PeripheralOutput]] = {}

    def get(self, name: str) -> Callable[[Tensor], PeripheralOutput]:
        if name not in self._mods:
            dev, g = self.backend.device, self.args.grid
            if self.backend.name == "stub":
                self._mods[name] = (StubDinoFeatures("dinov2_vits14", g, dev) if name == "dinov2"
                                    else StubVJEPAFeatures("vjepa21_vitb16", g, dev))
            else:  # pragma: no cover
                self._mods[name] = HFPeripheral("dinov2_vits14" if name == "dinov2" else "vjepa21_vitb16", self.args, dev)
        return self._mods[name]


# --------------------------------------------------------------------------------------
# Per-video cache, signals and routing
# --------------------------------------------------------------------------------------


@dataclass
class Geometry:
    T: int
    chunk: int
    R: int
    grid: int
    k_chunk: int  # regions per chunk at --keep
    k_total: int  # regions per clip at --keep
    tpr: int
    P_target: int
    D_target: int
    depth_target: int

    @property
    def budget_tokens(self) -> int:
        return self.k_total * self.tpr


def make_geometry(args: argparse.Namespace, backend: StubBackend, T: int | None = None) -> Geometry:
    T = T or args.num_frames
    R = args.grid * args.grid
    C = min(args.chunk_frames, T)
    spec = PRESETS[args.flops_preset].foveal
    P = (spec.image_size // args.grid // spec.patch_size) ** 2
    return Geometry(T, C, R, args.grid, int(round(args.keep * C * R)), int(round(args.keep * T * R)),
                    backend.tokens_per_region, P, spec.embed_dim, spec.depth)


class VideoCache:
    """One video at a time. ``memo`` stores ``(value, ms)`` so every arm can report the
    *isolated* cost of each resource it uses, whichever arm happened to compute it first."""

    def __init__(self, video_id: str, enabled: bool = True) -> None:
        self.video_id = video_id
        self.enabled = enabled
        self._store: dict[Any, Any] = {}

    def memo(self, key: Any, fn: Callable[[], Any]) -> Any:
        if not self.enabled:
            return fn()
        if key not in self._store:
            self._store[key] = fn()
        return self._store[key]


SENSOR_SIGNALS = {"mc", "static", "raw", "uncomp", "stateful_mc"}


class Context:
    """Everything an arm needs for one (video, T)."""

    def __init__(self, backend: StubBackend, args: argparse.Namespace, periph: Peripherals, geo: Geometry,
                 clip: Clip, video_id: str, cache: VideoCache) -> None:
        self.backend, self.args, self.periph, self.geo = backend, args, periph, geo
        self.clip, self.video_id, self.cache = clip, video_id, cache
        self.dev = backend.device
        self.sensor = MotionCompensatedSobelSensor(grid_h=geo.grid, grid_w=geo.grid).to(self.dev)
        self._dev_frames: Tensor | None = None
        self.frames_transfer_ms = 0.0

    @staticmethod
    def _upload(x: Tensor, dev: torch.device) -> Tensor:
        """ONE host->device copy (uint8 when host-resident) + float conversion on the device."""
        return _to_float(x.to(dev, non_blocking=x.device.type == "cpu" and dev.type == "cuda"))

    def frames(self) -> Tensor:
        """``[T, 3, S, S]`` float frames on ``backend.device``, transferred exactly once per Context
        (also when the per-video cache is disabled); the transfer cost is ``frames_transfer_ms``."""
        if self._dev_frames is None:
            if self.clip.frame_positions is not None:
                raise RuntimeError("only a frame subset was decoded for this clip")
            self._dev_frames, self.frames_transfer_ms = timed(self.dev, lambda: self._upload(self.clip.frames, self.dev))
        return self._dev_frames

    def frames_subset(self, idx: Sequence[int]) -> tuple[Tensor, float]:
        """Frames ``idx`` on device + the transfer ms they needed: only those frames are copied
        unless the whole clip is already device-resident."""
        if self._dev_frames is not None:
            return self._dev_frames[list(idx)], 0.0
        src = self.clip.frames
        if self.clip.frame_positions is not None:
            pos = {p: i for i, p in enumerate(self.clip.frame_positions)}
            sel = [pos[p] for p in idx]
        else:
            sel = list(idx)
        return timed(self.dev, lambda: self._upload(src[sel], self.dev))

    def rect_frames(self, T_rect: int, tokens_per_frame: int) -> tuple[Tensor, list[float], float]:
        """Padding-free ``T_rect``-frame rectangular clip (memoised on the clip) + its decode ms."""
        key = (int(T_rect), int(tokens_per_frame))
        if key not in self.clip.extra_rect:
            if self.clip.src is None:
                raise RuntimeError("clip has no source to decode rectangular frames from")
            self.clip.extra_rect[key] = load_rect_frames(self.clip.src, T_rect, tokens_per_frame, self.args)
        return self.clip.extra_rect[key]

    def _t(self, fn: Callable[[], Any]) -> tuple[Any, float]:
        return timed(self.dev, fn)

    # -- signals: each returns (cpu [T, R] tensor, {"sensor_ms": .., "peripheral_ms": ..}) -------------
    def signal(self, name: str) -> tuple[Tensor, dict[str, float]]:
        return self.cache.memo(("sig", self.geo.T, name), lambda: self._compute_signal(name))

    def _periph_out(self, which: str) -> tuple[PeripheralOutput, float]:
        return self.cache.memo(("periph", self.geo.T, which), lambda: self._t(lambda: self.periph.get(which)(self.frames())))

    @torch.no_grad()
    def _compute_signal(self, name: str) -> tuple[Tensor, dict[str, float]]:
        g = self.geo.grid
        fr = self.frames()
        if name == "mc":
            self.sensor.reset()
            e, ms = self._t(lambda: self.sensor(fr[None]).energy[0])
            self.sensor.reset()
            return e.float().cpu(), {"sensor_ms": ms}
        if name in ("static", "raw", "uncomp"):
            fn = {"static": compute_static_sobel_magnitude, "raw": compute_raw_frame_diff,
                  "uncomp": compute_uncompensated_sobel_diff}[name]
            e, ms = self._t(lambda: fn(fr[None], grid_h=g, grid_w=g)[0])
            return e.float().cpu(), {"sensor_ms": ms}
        if name == "dinov2":
            out, p_ms = self._periph_out("dinov2")
            s, s_ms = self._t(lambda: compute_native_temporal_surprise(out)[0])
            return s.float().cpu(), {"peripheral_ms": p_ms + s_ms}
        if name in ("vjepa_fixed", "vjepa_legacy"):
            out, p_ms = self._periph_out("vjepa")
            if name == "vjepa_fixed":
                s, s_ms = self._t(lambda: compute_native_temporal_surprise(out, mode="pair_shared")[0])
            else:  # legacy: adjacent-frame cosine on the temporally interpolated latents
                s, s_ms = self._t(lambda: _adjacent_surprise(out.region_latents[0]))
            return s.float().cpu(), {"peripheral_ms": p_ms + s_ms}
        if name in ("stateful_mc", "stateful_dinov2"):
            (mc, sem), ms = self.cache.memo(("stateful", self.geo.T), self._stateful)
            return (mc if name == "stateful_mc" else sem), ms
        raise ValueError(f"unknown signal {name!r}")

    def _stateful(self) -> tuple[tuple[Tensor, Tensor], dict[str, float]]:
        """Chunk-sequential causal encoding: each chunk only sees its own frames + carried state."""
        fr, C, T = self.frames(), self.geo.chunk, self.geo.T
        enc = self.periph.get("dinov2")
        self.sensor.reset()
        prev_frame: Tensor | None = None
        prev_lat: Tensor | None = None
        mcs, sems, sensor_ms, periph_ms = [], [], 0.0, 0.0
        with torch.no_grad():
            for c0 in range(0, T, C):
                x = fr[c0 : c0 + C]
                e, ms = self._t(lambda x=x, pf=prev_frame: self.sensor(
                    x[None], prev_frame=None if pf is None else pf[None]).energy[0])
                sensor_ms += ms
                lat, ms = self._t(lambda x=x: enc(x).region_latents[0])
                pl = prev_lat
                s, ms2 = self._t(lambda lat=lat, pl=pl: _adjacent_surprise(
                    lat if pl is None else torch.cat([pl[None], lat], 0)))
                periph_ms += ms + ms2
                mcs.append(e.float().cpu())
                sems.append((s if pl is None else s[1:]).float().cpu())
                prev_frame, prev_lat = x[-1], lat[-1]
        self.sensor.reset()
        return (torch.cat(mcs, 0), torch.cat(sems, 0)), {"sensor_ms": sensor_ms, "peripheral_ms": periph_ms}

    # -- routing ------------------------------------------------------------------------
    def route_segment(self, spec: ArmSpec, sig: dict[str, Tensor], k: int, Tc: int, c0: int) -> Tensor:
        g, R = self.geo.grid, self.geo.R
        valid = self.clip.valid if spec.use_valid else None
        key = (self.args.seed, self.video_id, self.geo.T, c0)
        phase = _stable_seed(*key, "phase") % R
        seed = _stable_seed(*key, "seed", spec.seed_idx)
        cap = spec.cap if spec.cap is not None else self.args.max_per_frame
        p = spec.policy
        if p == "uniform":
            return mask_uniform(Tc, R, k, seed=seed, valid_mask=valid)
        if p == "lattice":
            lp = phase if spec.lattice_phase is None else spec.lattice_phase
            return mask_regular_lattice(Tc, g, g, k, phase=lp, valid_mask=valid)
        if p == "blocks":
            return mask_contiguous_blocks(Tc, g, g, k, block_h=2, block_w=2, seed=seed, valid_mask=valid)
        if p == "disjoint":
            return mask_disjoint_blocks(Tc, g, g, k, block_h=2, block_w=2, seed=seed, valid_mask=valid)
        if p == "center_prior":
            return mask_center_prior_independent(Tc, g, g, k, block_h=2, block_w=2, seed=seed, valid_mask=valid)
        s = sig[spec.signal]  # type: ignore[index]
        if p == "sobel_b":
            return mask_sobel_b(s, k, valid_mask=valid)
        if p == "sobel_b_blocks":
            return mask_sobel_b_blocks(s, k, 2, 2, valid, grid_h=g, grid_w=g)
        if p == "sobel_b_mq_tiles":  # random disjoint 2x2 tiles at sobel_b_blocks' exact per-frame counts
            ref = mask_sobel_b_blocks(s, k, 2, 2, valid, grid_h=g, grid_w=g)
            return mask_matched_quota_disjoint_blocks(
                ref, grid_h=g, grid_w=g, block_h=2, block_w=2,
                seed=_stable_seed(self.video_id, c0, "matched_quota_tiles", spec.seed_idx), valid_mask=valid)
        if p == "sobel_b_mq_cells":  # random cells at sobel_b's exact per-frame counts
            ref = mask_sobel_b(s, k, valid_mask=valid)
            return mask_spatially_shuffled(ref, seed=_stable_seed(self.video_id, c0, "matched_quota_cells", spec.seed_idx),
                                           valid_mask=valid)
        if p in ("sobel_b_shuffled", "sobel_b_translated"):  # exact sobel_b per-frame counts
            m = mask_sobel_b(s, k, valid_mask=valid)
            if p == "sobel_b_shuffled":
                return mask_spatially_shuffled(m, seed=seed, valid_mask=valid)
            return mask_translated_coherent(m, g, g, seed=seed, valid_mask=valid)
        if p == "fixed":
            return mask_sobel_fixed_per_frame(s, k, grid_h=g, grid_w=g, valid_mask=valid)
        if p in ("outlier", "shuffled", "translated"):
            reserve = spec.reserve if p == "outlier" else 0.25
            m = mask_sobel_outlier(s, k, reserve=reserve, phase=phase, grid_h=g, grid_w=g, valid_mask=valid,
                                   max_per_frame=cap)
            if p == "shuffled":
                return mask_spatially_shuffled(m, seed=seed, valid_mask=valid)
            if p == "translated":
                return mask_translated_coherent(m, g, g, seed=seed, valid_mask=valid)
            return m
        if p == "blended":
            return mask_blended_semantic_sobel(s, sig[spec.semantic], k, lam=spec.lam, reserve=spec.reserve, phase=phase,  # type: ignore[index]
                                               grid_h=g, grid_w=g, valid_mask=valid, max_per_frame=cap)
        raise ValueError(f"unknown policy {p!r}")

    def mask(self, spec: ArmSpec, fullclip: bool | None = None, k_total: int | None = None) -> tuple[Tensor, dict[str, Any]]:
        """Full-clip ``[T, R]`` mask (memoised per policy) + router metadata (incl. isolated signal costs)."""
        fullclip = spec.fullclip if fullclip is None else fullclip
        sigs, costs = {}, {"sensor_ms": 0.0, "peripheral_ms": 0.0}
        for s in spec.signals:
            sigs[s], c = self.signal(s)
            for kk, v in c.items():
                costs[kk] += v
        T, C, R = self.geo.T, self.geo.chunk, self.geo.R
        n_valid = int(self.clip.valid.sum()) if spec.use_valid else R
        segments = [(0, T)] if fullclip else [(c0, min(T, c0 + C)) for c0 in range(0, T, C)]

        def build() -> tuple[Tensor, bool, int]:
            masks, capped, cap_total = [], False, 0
            for c0, c1 in segments:
                Tc = c1 - c0
                if spec.k_override:
                    k = spec.k_override
                elif fullclip:
                    k = k_total or self.geo.k_total
                else:
                    k = self.geo.k_chunk
                cap_total += Tc * n_valid
                if k > Tc * n_valid:
                    k, capped = Tc * n_valid, True
                sig_c = {n: v[c0:c1] for n, v in sigs.items()}
                masks.append(self.route_segment(spec, sig_c, k, Tc, c0).to("cpu").bool().reshape(Tc, R))
            return torch.cat(masks, 0), capped, cap_total

        key = ("mask", T, spec.mask_key, fullclip, k_total)
        (m, capped, capacity), router_ms = self.cache.memo(key, lambda: timed(torch.device("cpu"), build))
        return m, {**costs, "router_ms": router_ms, "budget_capped": capped, "region_capacity": capacity,
                   "routing_scope": "fullclip" if fullclip else f"chunk{C}"}


class GroupContext(Context):
    """Routing on the ``[ceil(T / 2), R]`` temporal-group grid of Qwen3-VL native video mode.

    Signals are computed per frame on the parent ``T``-frame :class:`Context` (e.g. GPU Sobel on all
    ``T`` source frames) and pair-aggregated with :func:`aggregate_temporal_pairs` (``mode="max"``),
    so group ``g`` scores frames ``(2g, 2g + 1)``; every mask policy then runs unchanged on the
    group grid (``geo.T = T_groups``, chunks of ``geo.chunk`` groups)."""

    def __init__(self, parent: Context, geo: Geometry) -> None:
        super().__init__(parent.backend, parent.args, parent.periph, geo, parent.clip, parent.video_id,
                         VideoCache(parent.video_id))
        self.parent = parent

    def frames(self) -> Tensor:
        return self.parent.frames()

    def signal(self, name: str) -> tuple[Tensor, dict[str, float]]:
        def agg() -> tuple[Tensor, dict[str, float]]:
            sig, costs = self.parent.signal(name)
            return aggregate_temporal_pairs(sig, mode="max"), dict(costs)

        return self.cache.memo(("group_sig", name), agg)


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------


def flop_fields(counts: Sequence[float], geo: Geometry, chunk: int | None = None) -> dict[str, Any]:
    chunk = chunk or geo.chunk
    acc = {"actual_gflops": 0.0, "balanced_gflops": 0.0, "crossframe_gflops": 0.0}
    for c0 in range(0, len(counts), chunk):  # attention never crosses chunks
        seg = [float(c) for c in counts[c0 : c0 + chunk]]
        if not seg:
            continue
        f = compute_actual_sparse_attn_flops(seg, geo.P_target, geo.D_target, geo.depth_target)
        for key in acc:
            acc[key] += f[key]
    return {
        "actual_attn_gflops": acc["actual_gflops"], "balanced_attn_gflops": acc["balanced_gflops"],
        "crossframe_attn_gflops": acc["crossframe_gflops"],
        "imbalance_factor": acc["actual_gflops"] / acc["balanced_gflops"] if acc["balanced_gflops"] > 0 else 1.0,
    }


def make_record(ex: Any, arm: str, sprint: str, logits: Tensor | None, pred_text: str | None, counts: Sequence[float],
                n_tokens: int, diag: dict[str, Any], stages: dict[str, float], geo: Geometry,
                extra: dict[str, Any] | None = None, flop_chunk: int | None = None) -> dict[str, Any]:
    dm: dict[str, Any] = {}
    if is_direct(ex):
        pred_idx, margin, choice_logits = -1, None, []
        answers = [ex.answer_text] + [str(a) for a in ex.metadata.get("answer_alternatives", [])]
        dm = direct_metrics(answers, pred_text)
        correct = dm["correct"]  # benchmark-compatible (ASCII-normalised, unbounded) containment
    else:
        scores = logits.float().cpu()  # type: ignore[union-attr]
        pred_idx = int(scores.argmax())
        others = torch.cat([scores[: ex.answer_idx], scores[ex.answer_idx + 1 :]])
        margin = float(scores[ex.answer_idx] - others.max()) if others.numel() else 0.0
        correct = pred_idx == ex.answer_idx
        choice_logits = [float(v) for v in scores]
    st = {k: float(stages.get(k, 0.0)) for k in ("decode_ms", "transfer_ms", "sensor_ms", "peripheral_ms", "router_ms",
                                                 "select_pack_ms", "vision_ms", "llm_ms")}
    st["wall_clock_ms"] = sum(st[k] for k in ("sensor_ms", "peripheral_ms", "router_ms", "select_pack_ms",
                                              "vision_ms", "llm_ms"))
    rec: dict[str, Any] = {
        "sprint": sprint, "example_id": ex.example_id, "video_id": ex.video_id, "dataset": ex.dataset, "task": ex.task,
        "arm": arm, "num_frames": geo.T, "pred_idx": pred_idx, "answer_idx": int(getattr(ex, "answer_idx", -1)),
        "correct": bool(correct), "margin": margin, "choice_logits": choice_logits,
        "selected_regions": _num(sum(float(c) for c in counts)),
        "selected_tokens": int(n_tokens), **flop_fields(counts, geo, flop_chunk), **st,
        "peak_vram_mb": float(stages.get("peak_vram_mb", 0.0)),
    }
    if is_direct(ex):
        rec.update({"eval_method": "containment_match", "pred_text": pred_text, "answer_text": ex.answer_text, **dm,
                    "hit_max_tokens": bool((extra or {}).get("hit_max_tokens", False)),
                    "num_generated_tokens": int((extra or {}).get("num_generated_tokens", 0))})
    rec.update(_jsonable(diag))
    rec["counts_per_frame"] = [_num(float(c)) for c in counts]
    rec.update(_jsonable(extra or {}))
    if is_direct(ex):
        rec["fractional_correct"] = float(correct)
    else:  # scorer-provided metadata (in ``extra``) wins; otherwise derived from the logits
        derived = build_score_meta(scores, rec.get("scoring_protocol"))
        derived["candidate_prob_mass"] = None  # raw logits alone are not vocabulary log-probabilities
        for k in SCORE_META_KEYS:
            if rec.get(k) is None:
                rec[k] = derived[k]
        tied = [int(i) for i in rec["tied_indices"]]
        rec["fractional_correct"] = 1.0 / len(tied) if int(ex.answer_idx) in tied else 0.0
    return rec


def _num(x: float) -> int | float:
    return int(x) if float(x).is_integer() else float(x)


def interior_cells(gh: int, gw: int, valid: Tensor | None) -> Tensor:
    """``[R]`` bool: valid cells strictly inside the valid bounding box (not on its border)."""
    v = torch.ones(gh * gw, dtype=torch.bool) if valid is None else valid.bool().flatten().cpu()
    cells = v.nonzero().flatten().tolist() or list(range(gh * gw))
    ys, xs = [c // gw for c in cells], [c % gw for c in cells]
    y0, y1, x0, x1 = min(ys), max(ys), min(xs), max(xs)
    out = torch.zeros(gh * gw, dtype=torch.bool)
    for c in cells:
        y, x = divmod(c, gw)
        out[c] = y0 < y < y1 and x0 < x < x1
    return out & v


def center_cell_fraction(mask: Tensor, gh: int, gw: int, valid: Tensor | None) -> float:
    """Fraction of selected cells that are interior (off the valid region's border): the centre
    bias of a policy (uniform on a 4x8 valid band: 12/32 = 0.375)."""
    m = mask.bool().cpu()
    total = int(m.sum())
    return float((m & interior_cells(gh, gw, valid)[None]).sum()) / total if total else 0.0


def _diag(mask: Tensor, gh: int, gw: int, valid: Tensor | None) -> dict[str, Any]:
    d = _jsonable(compute_mask_diagnostics(mask, grid_h=gh, grid_w=gw, valid_mask=valid))
    d["center_cell_fraction"] = center_cell_fraction(mask, gh, gw, valid)
    return d


def _valid_lowres(valid: Tensor, grid: int) -> Tensor:
    g2 = grid // 2
    return valid.float().view(g2, 2, g2, 2).mean((1, 3)).flatten() >= 0.5


def retention_metrics(sparse: VisualBundle, dense: VisualBundle, mask: Tensor) -> dict[str, Any]:
    """Selected-region representation retention: sparse vs dense tokens of the exact routed mask."""
    m = mask.to(dense.tokens.device)
    ref = dense.tokens[m].float()  # [K, tpr, D] (row-major (t, r) = mask.nonzero order)
    sp = sparse.tokens.float().to(ref.device)
    t_idx = mask.nonzero(as_tuple=True)[0].to(ref.device)
    mu = dense.tokens.float().mean(dim=(1, 2))[t_idx].unsqueeze(1)  # per-frame dense mean token
    out: dict[str, Any] = {
        "region_cos": float(F.cosine_similarity(sp, ref, dim=-1).mean()),
        "region_cos_centered": float(F.cosine_similarity(sp - mu, ref - mu, dim=-1).mean()),
        "region_rel_l2": float(((sp - ref).norm(dim=-1) / (ref.norm(dim=-1) + 1e-8)).mean()),
        "region_norm_ratio": float((sp.norm(dim=-1) / (ref.norm(dim=-1) + 1e-8)).mean()),
        "deepstack_cos": None,
    }
    if sparse.deepstack and dense.deepstack:
        out["deepstack_cos"] = float(torch.stack([
            F.cosine_similarity(s.float().to(ref.device), d[m].float(), dim=-1).mean()
            for s, d in zip(sparse.deepstack, dense.deepstack)
        ]).mean())
    return out


# --------------------------------------------------------------------------------------
# Arm execution
# --------------------------------------------------------------------------------------


def stride_frames(geo: Geometry, phase: int, keep: float) -> list[int]:
    n = max(1, int(round(keep * geo.T)))
    step = geo.T / n
    off = step / 2 if phase < 0 else phase
    return [min(geo.T - 1, int(math.floor(off + i * step))) for i in range(n)]


def _rect_parts(coords: Tensor, T_frames: int, tpr: int) -> tuple[list[float], Tensor, int, int]:
    """Per-frame equivalent native regions, occupancy mask and grid of padding-free rect tokens."""
    c = coords.cpu()
    hm, wm = int(c[:, 1].max()) + 1, int(c[:, 2].max()) + 1
    per_frame = torch.bincount(c[:, 0].long(), minlength=T_frames)[:T_frames]
    counts = [float(n) / tpr for n in per_frame.tolist()]  # equivalent native regions
    full = torch.zeros(T_frames, hm * wm, dtype=torch.bool)
    full[c[:, 0].long(), (c[:, 1] * wm + c[:, 2]).long()] = True
    return counts, full, hm, wm


RETENTION_SPRINTS = ("c", "batch1", "pre_e", "e1", "e4")


def run_arm(spec: ArmSpec, ex: Any, ctx: Context, sprint: str, extra: dict[str, Any] | None = None,
            fullclip: bool | None = None, k_total: int | None = None, arm_label: str | None = None,
            scoring_protocol: str | None = None, gen_mcq: bool = False) -> dict[str, Any]:
    """Run one arm on one question with isolated stage accounting.

    Device frames are transferred once (``transfer_ms``, reported to every arm that needs them and
    kept out of ``wall_clock_ms``); temporal-stride / rectangular arms only copy their own frames.
    ``gen_mcq`` additionally runs free-form greedy generation on the same visual tokens.
    """
    b, geo, dev, args, clip = ctx.backend, ctx.geo, ctx.dev, ctx.args, ctx.clip
    g, R, T = geo.grid, geo.R, geo.T
    proto = scoring_protocol or getattr(args, "scoring_protocol", None) or DEFAULT_SCORING_PROTOCOL
    st: dict[str, float] = {"decode_ms": clip.decode_ms, "transfer_ms": 0.0}
    info: dict[str, Any] = dict(extra or {})
    _reset_peak(dev)
    flop_chunk: int | None = None

    def llm(tokens: Tensor | None, coords: Tensor | None, ds: list[Tensor] | None, tpr: int | None = None) -> tuple[Tensor | None, str | None]:
        if is_direct(ex):
            gen_d = getattr(b, "generate_text_detailed", None)
            if gen_d is not None:
                gd, ms = timed(dev, lambda: gen_d(ex, tokens, coords, ds, tpr))
                txt = str(gd.get("text", ""))
                info["num_generated_tokens"] = int(gd.get("num_generated_tokens", 0))
                info["hit_max_tokens"] = bool(gd.get("hit_max_tokens", False))
            else:  # pragma: no cover - minimal backends
                txt, ms = timed(dev, lambda: b.generate_text(ex, tokens, coords, ds, tpr))
            st["llm_ms"] = ms
            return None, txt
        detailed = getattr(b, "score_detailed", None)
        fixed: dict[str, Any] = {}
        if getattr(args, "fixed_mrope_extent", False) and tokens is not None and tpr is None:
            side = int(round(math.sqrt(geo.tpr)))
            fixed = {"fixed_grid_thw": (geo.T, geo.grid * side, geo.grid * side)}
            info["fixed_grid_thw"] = list(fixed["fixed_grid_thw"])
        if detailed is not None:
            out, ms = timed(dev, lambda: _call_supported(detailed, ex, tokens, coords, ds, tokens_per_region=tpr,
                                                         scoring_protocol=proto, **fixed))
            s = out.pop("logits")
            info.update(out)
        else:  # pragma: no cover - minimal backends
            s, ms = timed(dev, lambda: b.score(ex, tokens, coords, ds, tokens_per_region=tpr))
            info["scoring_protocol"] = proto
        st["llm_ms"] = ms
        if gen_mcq:
            gen, gms = timed(dev, lambda: b.generate_mcq_answer(ex, tokens, coords, ds, tpr))
            gi = int(gen.get("gen_idx", -1))
            info.update({"gen_text": gen.get("gen_text"), "gen_idx": gi, "gen_ms": gms,
                         "gen_agree": gi == int(torch.as_tensor(s).argmax()), "gen_correct": gi == int(ex.answer_idx),
                         "gen_parsed": gi >= 0})
        return s, None

    def square() -> Tensor:
        fr = ctx.frames()
        st["transfer_ms"] = ctx.frames_transfer_ms
        return fr

    if spec.kind == "text_only":
        st["decode_ms"] = 0.0
        logits, txt = llm(None, None, None)
        counts, n_tok, diag = [0] * T, 0, _diag(torch.zeros(T, R, dtype=torch.bool), g, g, clip.valid)
    elif spec.kind == "dense_full":
        fr = square()
        dense, st["vision_ms"] = ctx.cache.memo(("dense", T), lambda: timed(dev, lambda: b.encode_dense(fr)))
        full = torch.ones(T, R, dtype=torch.bool)
        (tok, ds, coords), st["select_pack_ms"] = timed(dev, lambda: (*_flat(dense), _coords(full, g).to(dev)))
        logits, txt = llm(tok, coords, ds)
        counts, n_tok, diag = [R] * T, tok.shape[0], _diag(full, g, g, clip.valid)
    elif spec.kind == "temporal_stride":
        idx = stride_frames(geo, spec.stride_phase, args.keep)
        sel = torch.zeros(T, R, dtype=torch.bool)
        sel[idx] = True
        fr_sel, st["transfer_ms"] = ctx.frames_subset(idx)
        bundle, st["vision_ms"] = ctx.cache.memo(("stride", T, tuple(idx)),
                                                 lambda: timed(dev, lambda: b.encode_dense(fr_sel)))
        (tok, ds, coords), st["select_pack_ms"] = timed(dev, lambda: (*_flat(bundle), _coords(sel, g).to(dev)))
        logits, txt = llm(tok, coords, ds)
        counts, n_tok, diag = sel.sum(1).tolist(), tok.shape[0], _diag(sel, g, g, clip.valid)
        info["stride_frames"] = idx
        if clip.timestamps and clip.frame_positions is None:
            info["stride_timestamps"] = [clip.timestamps[i] for i in idx]
    elif spec.kind == "spatial_downsample":
        fr = square()
        bundle, st["vision_ms"] = ctx.cache.memo(("lowres", T), lambda: timed(dev, lambda: b.encode_lowres(fr)))
        g2 = g // 2
        full = torch.ones(T, g2 * g2, dtype=torch.bool)
        (tok, ds, coords), st["select_pack_ms"] = timed(dev, lambda: (*_flat(bundle), _coords(full, g2).to(dev)))
        logits, txt = llm(tok, coords, ds)
        counts, n_tok = [g2 * g2] * T, tok.shape[0]
        diag = _diag(full, g2, g2, _valid_lowres(clip.valid, g))
    elif spec.kind in ("spatial_downsample_rect", "rect_dense"):
        if spec.kind == "spatial_downsample_rect":
            if clip.rect is None:
                raise RuntimeError("rectangular frames were not loaded for spatial_downsample_rect")
            T_r, rect_u8, st["decode_ms"] = T, clip.rect, clip.rect_decode_ms  # only the rectangular decode
            key = ("rect", T)
        else:  # rect_dense_t<N>: N padding-free frames at budget // N tokens each
            T_r = spec.rect_T
            tpf = geo.budget_tokens // T_r
            if tpf < 1:
                raise ValueError(f"{spec.name}: budget {geo.budget_tokens} tokens < {T_r} frames")
            rect_u8, rect_ts, st["decode_ms"] = ctx.rect_frames(T_r, tpf)
            key = ("rect_dense", T_r, tpf)
            info.update({"rect_num_frames": T_r, "rect_tokens_per_frame_target": tpf, "rect_timestamps": rect_ts})
        rect_dev, st["transfer_ms"] = timed(dev, lambda: Context._upload(rect_u8, dev))
        (bundle, coords), st["vision_ms"] = ctx.cache.memo(key, lambda: timed(dev, lambda: b.encode_rect(rect_dev)))
        (tok, ds), st["select_pack_ms"] = timed(dev, lambda: _flat(bundle))
        logits, txt = llm(tok, coords.to(dev), ds, tpr=1)
        n_tok = tok.shape[0]
        counts, full, hm, wm = _rect_parts(coords, T_r, geo.tpr)
        diag = _diag(full, hm, wm, None)
        info["rect_grid_hw"] = [hm, wm]
        if spec.kind == "rect_dense":
            flop_chunk = min(geo.chunk, T_r)
    elif spec.kind == "routed":
        mask, rinfo = ctx.mask(spec, fullclip=fullclip, k_total=k_total)
        st.update({k: rinfo.pop(k) for k in ("sensor_ms", "peripheral_ms", "router_ms")})
        st["transfer_ms"] = ctx.frames_transfer_ms
        info.update(rinfo)
        info["policy"] = spec.mask_key
        info["encode"] = spec.encode
        if fullclip or spec.fullclip:
            flop_chunk = T
        if spec.encode == "gather":
            fr = square()
            dense, st["vision_ms"] = ctx.cache.memo(("dense", T), lambda: timed(dev, lambda: b.encode_dense(fr)))

            def pack_g() -> tuple[Tensor, list[Tensor] | None, Tensor]:
                m = mask.to(dense.tokens.device)
                gb = VisualBundle(dense.tokens[m], [d[m] for d in dense.deepstack] if dense.deepstack else None)
                return (*_flat(gb), _coords(mask, g).to(dev))

            (tok, ds, coords), st["select_pack_ms"] = timed(dev, pack_g)
        else:
            fr = square()
            (t_idx, r_idx, coords), pack_ms = timed(dev, lambda: (*mask.nonzero(as_tuple=True), _coords(mask, g).to(dev)))
            sparse, st["vision_ms"] = ctx.cache.memo(("sparse", T, spec.mask_key, fullclip, k_total),
                                                     lambda: timed(dev, lambda: b.encode_sparse(fr, t_idx, r_idx)))
            (tok, ds), ms2 = timed(dev, lambda: _flat(sparse))
            st["select_pack_ms"] = pack_ms + ms2
            if sprint in RETENTION_SPRINTS:
                dense = ctx.cache.memo(("dense", T), lambda: timed(dev, lambda: b.encode_dense(fr)))[0]
                info.update(ctx.cache.memo(("retention", T, spec.mask_key), lambda: retention_metrics(sparse, dense, mask)))
        logits, txt = llm(tok, coords, ds)
        counts, n_tok, diag = mask.sum(1).tolist(), tok.shape[0], _diag(mask, g, g, clip.valid)
    else:  # pragma: no cover
        raise ValueError(spec.kind)
    st["peak_vram_mb"] = _peak_mb(dev)
    return make_record(ex, arm_label or spec.name, sprint, logits, txt, counts, n_tok, diag, st, geo, info, flop_chunk)


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def cluster_bootstrap(values: dict[str, tuple[str, float]], n_boot: int, seed: int, alpha: float = 0.05) -> dict[str, Any]:
    """Mean of per-question ``values`` with a video-clustered percentile bootstrap CI."""
    by_vid: dict[str, list[float]] = {}
    for _, (vid, v) in sorted(values.items()):
        by_vid.setdefault(vid, []).append(float(v))
    order = sorted(by_vid)
    s = torch.tensor([sum(by_vid[v]) for v in order], dtype=torch.float64)
    n = torch.tensor([float(len(by_vid[v])) for v in order], dtype=torch.float64)
    mean = float(s.sum() / n.sum())
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randint(0, len(order), (int(n_boot), len(order)), generator=g)
    boot = s[idx].sum(1) / n[idx].sum(1)
    lo, hi = torch.quantile(boot, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)).tolist()
    return {"diff": mean, "ci95_lo": float(lo), "ci95_hi": float(hi), "p_le_0": float((boot <= 0).double().mean()),
            "n_videos": len(order), "n_questions": int(n.sum()), "n_boot": int(n_boot)}


def _by_arm(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in records:
        out.setdefault(r["arm"], {})[str(r["example_id"])] = r
    return out


def compare(by_arm: dict[str, dict[str, dict[str, Any]]], a: str, b: str, question: str, n_boot: int, seed: int,
            metric: str = "correct") -> dict[str, Any] | None:
    """Paired, video-clustered bootstrap of ``metric(a) - metric(b)`` (default: accuracy)."""
    if a not in by_arm or b not in by_arm or a == b:
        return None
    common = sorted(e for e in set(by_arm[a]) & set(by_arm[b])
                    if by_arm[a][e].get(metric) is not None and by_arm[b][e].get(metric) is not None)
    if not common:
        return None
    vals = {e: (str(by_arm[a][e]["video_id"]), float(by_arm[a][e][metric]) - float(by_arm[b][e][metric])) for e in common}
    ci = cluster_bootstrap(vals, n_boot, seed)
    acc_a = statistics.fmean(float(by_arm[a][e][metric]) for e in common)
    acc_b = statistics.fmean(float(by_arm[b][e][metric]) for e in common)
    out = {"a": a, "b": b, "question": question, "acc_a": acc_a, "acc_b": acc_b, **ci}
    if metric != "correct":
        out["metric"] = metric
    return out


def did(by_arm: dict[str, dict[str, dict[str, Any]]], policy: str, base: str, n_boot: int, seed: int) -> dict[str, Any] | None:
    """(sparse - dense)_policy - (sparse - dense)_base, clustered by video."""
    arms = [f"sparse_encode_{policy}", f"dense_gather_{policy}", f"sparse_encode_{base}", f"dense_gather_{base}"]
    if policy == base or any(a not in by_arm for a in arms):
        return None
    common = sorted(set.intersection(*(set(by_arm[a]) for a in arms)))
    if not common:
        return None

    def v(e: str, key: str) -> float:
        sp, dg, su, du = (float(by_arm[a][e][key] or 0.0) for a in arms)
        return (sp - dg) - (su - du)

    ci = cluster_bootstrap({e: (str(by_arm[arms[0]][e]["video_id"]), v(e, "correct")) for e in common}, n_boot, seed)
    return {"policy": policy, "base": base, "did_acc": ci["diff"], "ci95_lo": ci["ci95_lo"], "ci95_hi": ci["ci95_hi"],
            "did_margin": statistics.fmean(v(e, "margin") for e in common), "n_videos": ci["n_videos"],
            "n_questions": ci["n_questions"]}


def _mean(rs: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rs if r.get(key) is not None and isinstance(r.get(key), (int, float, bool))]
    return statistics.fmean(vals) if vals else None


ROW_KEYS = (
    ("acc", "correct"), ("frac_acc", "fractional_correct"), ("margin", "margin"),
    ("prob_mass", "candidate_prob_mass"), ("tie_rate", "is_tie"), ("center_fraction", "center_cell_fraction"),
    ("transfer_ms", "transfer_ms"), ("tokens", "selected_tokens"), ("regions", "selected_regions"),
    ("padding_fraction", "padding_fraction"), ("mean_neighbors", "mean_selected_neighbors"),
    ("even_frame_fraction", "even_frame_fraction"), ("frame_entropy", "frame_entropy"),
    ("components", "num_connected_components"), ("imbalance", "imbalance_factor"), ("attn_gflops", "actual_attn_gflops"),
    ("sensor_ms", "sensor_ms"), ("peripheral_ms", "peripheral_ms"), ("router_ms", "router_ms"),
    ("vision_ms", "vision_ms"), ("llm_ms", "llm_ms"), ("wall_ms", "wall_clock_ms"),
    ("region_cos", "region_cos"), ("region_cos_centered", "region_cos_centered"), ("region_rel_l2", "region_rel_l2"),
    ("region_norm_ratio", "region_norm_ratio"), ("deepstack_cos", "deepstack_cos"),
    ("boundary_acc", "boundary_correct"), ("unicode_exact_acc", "unicode_exact"), ("char_edit_sim", "char_edit_sim"),
    ("empty_pred_rate", "is_empty_pred"), ("hit_max_tokens_rate", "hit_max_tokens"),
    ("total_seq_len", "total_seq_len"),
)


def arm_rows(records: Sequence[dict[str, Any]], arms: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(r["arm"], []).append(r)
    rows = []
    for arm in list(arms) + sorted(set(groups) - set(arms)):
        rs = groups.get(arm)
        if not rs:
            continue
        row: dict[str, Any] = {"arm": arm, "n": len(rs)}
        for out_key, key in ROW_KEYS:
            row[out_key] = _mean(rs, key)
        rows.append(row)
    return rows


AVG_KEYS = ("correct", "margin", "fractional_correct", "selected_tokens", "padding_fraction", "mean_selected_neighbors",
            "center_cell_fraction", "num_connected_components", "region_cos", "region_cos_centered", "region_rel_l2",
            "region_norm_ratio", "boundary_correct", "unicode_exact", "char_edit_sim", "is_empty_pred", "hit_max_tokens",
            "total_seq_len")


def average_arms(records: Sequence[dict[str, Any]], members: Sequence[str], label: str) -> list[dict[str, Any]]:
    """Pseudo-arm ``label``: per question (present in every member arm), ``correct`` / ``margin`` /
    ``fractional_correct`` and mask diagnostics averaged over the ``members`` (seeds / phases)."""
    by_arm = _by_arm(records)
    if not members or not all(a in by_arm for a in members):
        return []
    out = []
    for e in sorted(set.intersection(*(set(by_arm[a]) for a in members))):
        rs = [by_arm[a][e] for a in members]
        row = {**rs[0], "arm": label, "members": list(members)}
        for key in AVG_KEYS:
            vals = [r.get(key) for r in rs]
            if key == "margin":
                vals = [0.0 if v is None else v for v in vals]
            if vals and all(isinstance(v, (int, float, bool)) for v in vals):
                row[key] = statistics.fmean(float(v) for v in vals)
        out.append(row)
    return out


def phase_averaged_stride(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pseudo-arm ``temporal_stride_avg``: per question, ``correct``/``margin`` averaged over p0..p3."""
    return average_arms(records, STRIDE_PHASE_ARMS, STRIDE_AVG_ARM)


def _fmt(v: Any, spec: str = ".3f") -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return format(v, spec)
    return str(v)


def markdown_table(rows: Sequence[dict[str, Any]], cols: Sequence[tuple[str, str]], title: str) -> str:
    lines = [f"### {title}", "", "| " + " | ".join(h for h, _ in cols) + " |",
             "|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(k)) for _, k in cols) + " |")
    return "\n".join(lines)


ARM_COLS = (("Arm", "arm"), ("N", "n"), ("Acc", "acc"), ("Margin", "margin"), ("Tok", "tokens"),
            ("Pad", "padding_fraction"), ("Nbrs", "mean_neighbors"), ("Even", "even_frame_fraction"),
            ("Imbal", "imbalance"), ("Attn GF", "attn_gflops"), ("Sensor ms", "sensor_ms"),
            ("Periph ms", "peripheral_ms"), ("Vision ms", "vision_ms"), ("LLM ms", "llm_ms"), ("Wall ms", "wall_ms"))
CMP_COLS = (("A", "a"), ("B", "b"), ("Question", "question"), ("Acc A", "acc_a"), ("Acc B", "acc_b"),
            ("Diff", "diff"), ("CI lo", "ci95_lo"), ("CI hi", "ci95_hi"), ("Videos", "n_videos"), ("Q", "n_questions"))


# --------------------------------------------------------------------------------------
# Sprint drivers
# --------------------------------------------------------------------------------------


def resolve_arms(sprint: str, arms_arg: str | None) -> list[str]:
    arms = [a.strip() for a in arms_arg.split(",") if a.strip()] if arms_arg else list(SPRINT_DEFAULT_ARMS[sprint])
    if sprint in ("c", "batch1", "pre_e"):  # bare policies expand to both decomposition arms
        out: list[str] = []
        for a in arms:
            out += [a] if a.startswith(("dense_gather_", "sparse_encode_")) else [f"dense_gather_{a}", f"sparse_encode_{a}"]
        arms = out
    for a in arms:
        parse_arm(a)
    return arms


def evaluate_items(sprint: str, items: Sequence[Item], arms: Sequence[str], backend: StubBackend,
                   args: argparse.Namespace, periph: Peripherals, out_f: Any, T: int | None = None,
                   fullclip: bool | None = None, k_total: int | None = None, label: Callable[[str], str] | None = None,
                   extra: dict[str, Any] | None = None,
                   existing: dict[tuple[str, str], dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    geo = make_geometry(args, backend, T)
    specs = [parse_arm(a) for a in arms]
    rect_tpf = geo.budget_tokens // geo.T if any(s.kind == "spatial_downsample_rect" for s in specs) else None
    records: list[dict[str, Any]] = []
    for group in group_by_video(items):
        if existing is not None:
            needed = [(it, spec, label(spec.name) if label else spec.name)
                      for it in group for spec in specs
                      if (str(it.ex.example_id), label(spec.name) if label else spec.name) not in existing]
            if not needed:
                for it in group:
                    for spec in specs:
                        lbl = label(spec.name) if label else spec.name
                        records.append(existing[(str(it.ex.example_id), lbl)])
                continue
        clip = load_clip(group[0].src, geo.T, args, rect_tpf)
        cache = VideoCache(group[0].ex.video_id)
        ctx = Context(backend, args, periph, geo, clip, group[0].ex.video_id, cache)
        for it in group:
            for spec in specs:
                lbl = label(spec.name) if label else spec.name
                key = (str(it.ex.example_id), lbl)
                if existing is not None and key in existing:
                    records.append(existing[key])
                    continue
                rec = run_arm(spec, it.ex, ctx, sprint, extra=extra, fullclip=fullclip, k_total=k_total,
                              arm_label=label(spec.name) if label else None)
                out_f.write(json.dumps(rec, sort_keys=True) + "\n")
                records.append(rec)
            if args.verbose:
                print(f"  {it.ex.example_id}: " + " ".join(f"{r['arm']}={'Y' if r['correct'] else 'n'}"
                                                         for r in records[-len(specs):]))
        out_f.flush()
        done_ex = len(records) // max(1, len(specs))
        if not args.verbose and len(items) >= 25 and (done_ex % 25 == 0 or done_ex == len(items)):
            print(f"  [sprint {sprint} T={geo.T}] {done_ex}/{len(items)} examples", flush=True)
        del ctx, cache, clip
    return records


def run_sprint_abc(sprint: str, args: argparse.Namespace, backend: StubBackend, items: Sequence[Item],
                   out_dir: Path) -> dict[str, Any]:
    arms = resolve_arms(sprint, args.arms)
    periph = Peripherals(backend, args)
    path = out_dir / f"sprint_{sprint}_records.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        records = evaluate_items(sprint, items, arms, backend, args, periph, f)
    by_arm = _by_arm(records)
    comparisons: list[dict[str, Any]] = []
    extra_md: list[str] = []
    summary: dict[str, Any] = {}

    def add(a: str, b: str, q: str) -> None:
        c = compare(by_arm, a, b, q, args.n_boot, args.seed)
        if c:
            comparisons.append(c)

    if sprint == "a":
        avg = phase_averaged_stride(records)
        if avg:
            by_arm[STRIDE_AVG_ARM] = {str(r["example_id"]): r for r in avg}
        for a in arms:
            if a not in STRIDE_PHASE_ARMS:
                add(a, STRIDE_AVG_ARM, "vs phase-averaged temporal stride")
        for a, b, q in (("uniform_valid", "uniform_s0", "padding avoidance"),
                        ("regular_lattice_valid", "uniform_valid", "lattice vs random"),
                        ("contiguous_blocks_valid", "uniform_valid", "spatial contiguity"),
                        ("spatial_downsample_rect", "spatial_downsample", "letterbox padding cost"),
                        ("sobel_outlier_r025", "uniform_valid", "Sobel selection quality"),
                        ("sobel_spatially_shuffled", "sobel_outlier_r025", "spatial placement (counts fixed)"),
                        ("sobel_translated", "sobel_outlier_r025", "content alignment (shape fixed)"),
                        ("sobel_fixed_per_frame", "sobel_outlier_r025", "per-frame balance"),
                        ("static_sobel_mag", "sobel_outlier_r025", "signal: static edges"),
                        ("raw_frame_diff", "sobel_outlier_r025", "signal: raw diff"),
                        ("uncomp_sobel_diff", "sobel_outlier_r025", "signal: no motion compensation"),
                        ("sobel_b", "sobel_outlier_r025", "global top-K vs outlier+reserve")):
            add(a, b, q)
        for r in ("r0", "r0125", "r050"):
            add(f"sobel_outlier_{r}", "sobel_outlier_r025", "reserve sweep")
        rows = arm_rows(records + avg, list(arms) + ([STRIDE_AVG_ARM] if avg else []))
    elif sprint == "b":
        for a in arms:
            add(a, ANCHOR_ARM, f"vs {ANCHOR_ARM}")
        add("vjepa_fixed_lam050", "vjepa_legacy_lam050", "V-JEPA tubelet fix")
        add("dinov2_stateful_k128", "dinov2_lam025", "causal chunk-sequential vs batched chunk8")
        rows = arm_rows(records, arms)
    else:  # c
        policies = sorted({parse_arm(a).mask_key for a in arms}, key=lambda p: (p not in SPRINT_C_POLICIES, p))
        for p in policies:
            add(f"sparse_encode_{p}", f"dense_gather_{p}", "sparse-encoding loss")
        dids = [d for p in policies for base in ("uniform_s0", "uniform_valid")
                if (d := did(by_arm, p, base, args.n_boot, args.seed))]
        summary["did"] = dids
        rows = arm_rows(records, arms)
        extra_md.append(markdown_table(dids, (("Policy", "policy"), ("Base", "base"), ("DiD acc", "did_acc"),
                                              ("CI lo", "ci95_lo"), ("CI hi", "ci95_hi"), ("DiD margin", "did_margin"),
                                              ("Videos", "n_videos")), "Difference-in-differences (sparse loss vs base)"))
        ret_cols = (("Arm", "arm"), ("N", "n"), ("Acc", "acc"), ("Margin", "margin"), ("cos", "region_cos"),
                    ("cos ctr", "region_cos_centered"), ("rel L2", "region_rel_l2"), ("norm ratio", "region_norm_ratio"),
                    ("DeepStack cos", "deepstack_cos"))
        extra_md.insert(0, markdown_table([r for r in rows if r["arm"].startswith("sparse_encode_")], ret_cols,
                                          "Selected-region representation retention (sparse vs dense, exact masks)"))
    summary.update({"sprint": sprint, "backend": backend.name, "n_examples": len(items), "arms": arms, "rows": rows,
                    "comparisons": comparisons, "manifest": args.manifest or "synthetic",
                    "geometry": make_geometry(args, backend).__dict__})
    md = "\n\n".join([markdown_table(rows, ARM_COLS, f"Sprint {sprint.upper()} arms")] + extra_md
                     + [markdown_table(comparisons, CMP_COLS, "Paired bootstrap (resampled by video_id)")])
    return finish(summary, md, records, path, out_dir, sprint)


def run_sprint_d(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    policies = [a.strip() for a in args.arms.split(",")] if args.arms else list(SPRINT_D_POLICIES)
    for p in policies:
        parse_arm(p)
    frame_counts = [int(x) for x in args.frame_counts.split(",") if x.strip()]
    # 1. native-video parity --------------------------------------------------------
    parity_rows = []
    geo16 = make_geometry(args, backend)
    full16 = torch.ones(geo16.T, geo16.R, dtype=torch.bool)
    coords16 = _coords(full16, geo16.grid).to(backend.device)
    for group in group_by_video(items):
        if len(parity_rows) >= args.parity_examples:
            break
        clip = load_clip(group[0].src, geo16.T, args, None)
        frames = _to_float(clip.frames).to(backend.device)
        img_bundle = backend.encode_dense(frames)
        img_tok, img_ds = _flat(img_bundle)
        vid_bundles = {
            "custom_dense": backend.encode_video(frames, False),
            "native_dense": backend.encode_video(frames, True),
        }
        for it in group:
            if len(parity_rows) >= args.parity_examples or is_direct(it.ex):
                continue
            hf = backend.score_native_hf(it.ex, frames, clip.timestamps, args.scoring_protocol)
            hf_pred = int(hf.argmax())
            row: dict[str, Any] = {
                "example_id": it.ex.example_id, "answer_idx": int(it.ex.answer_idx),
                "hf_pred": hf_pred, "hf_correct": hf_pred == int(it.ex.answer_idx),
            }
            # Compare our P1 image-mode dense path + both native-video dense paths against HF native video.
            s_img = backend.score(it.ex, img_tok, coords16, img_ds, scoring_protocol=args.scoring_protocol)
            d_img = (s_img - hf).abs()
            row.update({
                "custom_image_dense_max_logit_diff": float(d_img.max()),
                "custom_image_dense_mean_logit_diff": float(d_img.mean()),
                "custom_image_dense_agree": int(s_img.argmax()) == hf_pred,
                "custom_image_dense_correct": int(s_img.argmax()) == int(it.ex.answer_idx),
            })
            for label, (bundle, coords, grid_thw) in vid_bundles.items():
                tok, ds = _flat(bundle)
                s = backend.score(it.ex, tok, coords, ds, tokens_per_region=bundle.tokens.shape[-2], grid_thw=grid_thw,
                                  scoring_protocol=args.scoring_protocol)
                diff = (s - hf).abs()
                row.update({
                    f"{label}_max_logit_diff": float(diff.max()),
                    f"{label}_mean_logit_diff": float(diff.mean()),
                    f"{label}_agree": int(s.argmax()) == hf_pred,
                    f"{label}_correct": int(s.argmax()) == int(it.ex.answer_idx),
                })
            parity_rows.append(row)
    parity: dict[str, Any] = {"n": len(parity_rows), "rows": parity_rows}
    if parity_rows:
        parity["hf_native_video_acc"] = statistics.fmean(float(r["hf_correct"]) for r in parity_rows)
    for label in ("custom_image_dense", "custom_dense", "native_dense"):
        if parity_rows:
            parity[label] = {
                "acc": statistics.fmean(float(r[f"{label}_correct"]) for r in parity_rows),
                "hf_acc": parity["hf_native_video_acc"],
                "max_logit_diff": max(r[f"{label}_max_logit_diff"] for r in parity_rows),
                "mean_logit_diff": statistics.fmean(r[f"{label}_mean_logit_diff"] for r in parity_rows),
                "top_answer_agreement": statistics.fmean(float(r[f"{label}_agree"]) for r in parity_rows),
            }
    # 2. fixed-budget observation-rate scaling ---------------------------------------
    periph = Peripherals(backend, args)
    path = out_dir / "sprint_d_records.jsonl"
    records: list[dict[str, Any]] = []
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for T in frame_counts:
            k = min(args.fixed_regions, T * args.grid * args.grid)
            keep = k / (T * args.grid * args.grid)
            records += evaluate_items("d", items, policies, backend, args, periph, f, T=T, fullclip=True, k_total=k,
                                      label=lambda a, T=T: f"{a}@T{T:02d}",
                                      extra={"keep_ratio": keep, "fixed_regions": args.fixed_regions})
    for r in records:
        r["policy_base"] = r["arm"].split("@")[0]
    by_arm = _by_arm(records)
    comparisons = []
    for T in frame_counts:
        for p in policies:
            if p != "uniform_valid":
                c = compare(by_arm, f"{p}@T{T:02d}", f"uniform_valid@T{T:02d}", f"T={T} selection vs uniform_valid",
                            args.n_boot, args.seed)
                if c:
                    comparisons.append(c)
    ref_T = 16 if 16 in frame_counts else frame_counts[len(frame_counts) // 2]
    for T in frame_counts:
        for p in policies:
            if T != ref_T:
                c = compare(by_arm, f"{p}@T{T:02d}", f"{p}@T{ref_T:02d}", f"observation rate T={T} vs T={ref_T}",
                            args.n_boot, args.seed)
                if c:
                    comparisons.append(c)
    arm_order = [f"{p}@T{T:02d}" for T in frame_counts for p in policies]
    rows = arm_rows(records, arm_order)
    for row in rows:
        row["num_frames"] = int(row["arm"].split("@T")[1])
        row["keep_ratio"] = _mean([r for r in records if r["arm"] == row["arm"]], "keep_ratio")
    summary = {"sprint": "d", "backend": backend.name, "n_examples": len(items), "parity": parity,
               "frame_counts": frame_counts, "fixed_regions": args.fixed_regions, "policies": policies,
               "rows": rows, "comparisons": comparisons, "manifest": args.manifest or "synthetic"}
    par_rows = [{"path": k, **parity[k]} for k in ("custom_image_dense", "custom_dense", "native_dense") if k in parity]
    md = "\n\n".join([
        markdown_table(par_rows, (("Path vs HF native video", "path"), ("Acc", "acc"), ("HF Acc", "hf_acc"),
                                  ("Max |dlogit|", "max_logit_diff"), ("Mean |dlogit|", "mean_logit_diff"),
                                  ("Top-1 agree", "top_answer_agreement")),
                       f"Native video parity (n={parity['n']})"),
        markdown_table(rows, (("Arm", "arm"), ("T", "num_frames"), ("Keep", "keep_ratio"), ("N", "n"), ("Acc", "acc"),
                              ("Margin", "margin"), ("Tok", "tokens"), ("Pad", "padding_fraction"),
                              ("Even", "even_frame_fraction"), ("Imbal", "imbalance"), ("Wall ms", "wall_ms")),
                       f"Observation-rate scaling at {args.fixed_regions} regions"),
        markdown_table(comparisons, CMP_COLS, "Paired bootstrap (resampled by video_id)"),
    ])
    return finish(summary, md, records, path, out_dir, "d")


def _pct(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return float("nan")
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def run_sprint_f(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    arms = resolve_arms("f", args.arms)
    periph = Peripherals(backend, args)
    geo = make_geometry(args, backend)
    mcq = [it for it in items if not is_direct(it.ex)] or list(items)
    iters = min(args.iters, len(mcq))
    out: dict[str, Any] = {"sprint": "f", "backend": backend.name, "device": str(backend.device), "warmup": args.warmup,
                           "iters": iters, "num_frames": geo.T, "budget_tokens": geo.budget_tokens, "arms": {}}
    path = out_dir / "sprint_f_records.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for arm in arms:
            spec = parse_arm(arm)
            rect_tpf = geo.budget_tokens // geo.T if spec.kind == "spatial_downsample_rect" else None
            samples: dict[str, list[float]] = {k: [] for k in F_STAGES}
            tokens: list[int] = []
            for i in range(args.warmup + iters):
                it = mcq[i % len(mcq)]
                _reset_peak(backend.device)
                t0 = time.perf_counter()
                # fresh decode every iteration; the rect arm decodes only its rectangular frames
                clip = load_clip(it.src, geo.T, args, rect_tpf, square=rect_tpf is None)
                ctx = Context(backend, args, periph, geo, clip, it.ex.video_id, VideoCache(it.ex.video_id, enabled=False))
                rec = run_arm(spec, it.ex, ctx, "f")
                _sync(backend.device)
                total = (time.perf_counter() - t0) * 1000.0
                if i < args.warmup:
                    continue
                rec["total_ms"] = total
                rec["iteration"] = i - args.warmup
                f.write(json.dumps(rec, sort_keys=True) + "\n")
                tokens.append(rec["selected_tokens"])
                for k in F_STAGES:
                    samples[k].append(float(rec.get(k, 0.0)))
            out["arms"][arm] = {"selected_tokens": statistics.fmean(tokens) if tokens else 0,
                                **{f"{k}_median": statistics.median(v) if v else float("nan") for k, v in samples.items()},
                                **{f"{k}_p95": _pct(v, 0.95) for k, v in samples.items()}}
    (out_dir / "sprint_f_efficiency.json").write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
    rows = [{"arm": a, **v} for a, v in out["arms"].items()]
    cols = [("Arm", "arm"), ("Tok", "selected_tokens")]
    for k in F_STAGES:
        short = k.replace("_ms", "").replace("_mb", " MB")
        cols += [(f"{short} med", f"{k}_median"), (f"{short} p95", f"{k}_p95")]
    md = markdown_table(rows, cols, f"Sprint F warmed-up efficiency (warmup={args.warmup}, iters={iters}, "
                                    f"device={backend.device})")
    (out_dir / "sprint_f_efficiency.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"wrote {path}, {out_dir / 'sprint_f_efficiency.json'} and {out_dir / 'sprint_f_efficiency.md'}")
    return out


# --------------------------------------------------------------------------------------
# P1.6 batch drivers
# --------------------------------------------------------------------------------------


E_SPRINTS: tuple[str, ...] = ("pre_e", "e1", "e2", "e3", "e4")


def _stem(sprint: str) -> str:
    return sprint if sprint.startswith("batch") or sprint in E_SPRINTS else f"sprint_{sprint}"


def _restrict(by_arm: dict[str, dict[str, dict[str, Any]]], ids: set[str]) -> dict[str, dict[str, dict[str, Any]]]:
    return {a: {e: r for e, r in rs.items() if e in ids} for a, rs in by_arm.items()}


def per_task_rows(records: Sequence[dict[str, Any]], arms: Sequence[str]) -> list[dict[str, Any]]:
    """Accuracy / fractional accuracy / margin per ``(arm, dataset, task)``."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r["arm"], str(r["dataset"]), str(r["task"])), []).append(r)
    order = list(arms) + sorted({r["arm"] for r in records} - set(arms))
    rows = []
    for arm in order:
        for key in sorted(k for k in groups if k[0] == arm):
            rs = groups[key]
            rows.append({"arm": arm, "dataset": key[1], "task": key[2], "n": len(rs), "acc": _mean(rs, "correct"),
                         "frac_acc": _mean(rs, "fractional_correct"), "margin": _mean(rs, "margin")})
    return rows


TASK_COLS = (("Arm", "arm"), ("Dataset", "dataset"), ("Task", "task"), ("N", "n"), ("Acc", "acc"),
             ("Frac acc", "frac_acc"), ("Margin", "margin"))
DID_COLS = (("Name", "name"), ("Policy", "policy"), ("Base", "base"), ("DiD acc", "did_acc"), ("CI lo", "ci95_lo"),
            ("CI hi", "ci95_hi"), ("DiD margin", "did_margin"), ("Videos", "n_videos"), ("Q", "n_questions"))


def _write_records(path: Path, append: bool = False) -> Any:
    return path.open("a" if append else "w", encoding="utf-8", newline="\n")


def _prepare_resume(path: Path, resume: bool) -> dict[tuple[str, str], dict[str, Any]] | None:
    """When ``resume=True`` and ``path`` exists, load valid JSONL lines (dropping any truncated tail)
    and rewrite ``path`` cleanly so new records can be appended safely."""
    if not resume or not path.exists():
        return None
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    kept: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            key = (str(rec["example_id"]), str(rec["arm"]))
            if key not in existing:
                existing[key] = rec
                kept.append(json.dumps(rec, sort_keys=True))
    path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8", newline="\n")
    print(f"  [resume] loaded {len(existing)} existing records from {path}", flush=True)
    return existing


# -- batch0: evaluation integrity + 4-stage parity -----------------------------------------


def _stage_pair(a: Tensor, b: Tensor) -> dict[str, Any]:
    a, b = a.double().flatten(), b.double().flatten()
    d = (a - b).abs()
    dc = ((a - a.mean()) - (b - b.mean())).abs()
    return {"agree": int(a.argmax()) == int(b.argmax()), "max_abs_dlogit": float(d.max()),
            "mean_abs_dlogit": float(d.mean()), "max_abs_dlogit_centered": float(dc.max()),
            "mean_abs_dlogit_centered": float(dc.mean())}


def parity_row(backend: StubBackend, ex: Any, frames: Tensor, timestamps: Sequence[float], protocol: str) -> dict[str, Any]:
    """One example of the 4-stage parity diagnostic: every stage vs stage 1 and vs its predecessor."""
    st = backend.parity_stages(ex, frames, list(timestamps), protocol)
    errors = dict(st.pop("errors", {}) or {})
    ans = int(ex.answer_idx)
    row: dict[str, Any] = {"example_id": ex.example_id, "video_id": ex.video_id, "answer_idx": ans,
                           "timestamps_sec": [float(t) for t in timestamps], "errors": errors, "stages": {},
                           "pairs": {}}
    logits = {n: torch.as_tensor(st[n]).float().cpu() for n in PARITY_STAGES if st.get(n) is not None}
    for n, s in logits.items():
        row["stages"][n] = {"logits": [float(v) for v in s], "pred": int(s.argmax()), "correct": int(s.argmax()) == ans}
    for i, n in enumerate(PARITY_STAGES[1:], start=1):
        for ref in dict.fromkeys((PARITY_STAGES[0], PARITY_STAGES[i - 1])):
            if n in logits and ref in logits:
                row["pairs"][f"{n}__vs__{ref}"] = _stage_pair(logits[n], logits[ref])
    return row


def summarize_parity(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rows), "stages": {}, "pairs": {}, "disagreements": [], "errors": {}}
    for n in PARITY_STAGES:
        rs = [r["stages"][n] for r in rows if n in r["stages"]]
        out["stages"][n] = {"n": len(rs), "acc": statistics.fmean(float(s["correct"]) for s in rs) if rs else None}
    keys = sorted({k for r in rows for k in r["pairs"]})
    for k in keys:
        ps = [r["pairs"][k] for r in rows if k in r["pairs"]]
        out["pairs"][k] = {
            "n": len(ps), "top1_agreement": statistics.fmean(float(p["agree"]) for p in ps),
            "max_abs_dlogit": max(p["max_abs_dlogit"] for p in ps),
            "mean_abs_dlogit": statistics.fmean(p["mean_abs_dlogit"] for p in ps),
            "max_abs_dlogit_centered": max(p["max_abs_dlogit_centered"] for p in ps),
            "mean_abs_dlogit_centered": statistics.fmean(p["mean_abs_dlogit_centered"] for p in ps),
        }
    for r in rows:
        if any(not p["agree"] for p in r["pairs"].values()):
            out["disagreements"].append({"example_id": r["example_id"], "answer_idx": r["answer_idx"],
                                         "stages": r["stages"], "pairs": r["pairs"]})
        for n, e in r["errors"].items():
            out["errors"].setdefault(n, []).append({"example_id": r["example_id"], "error": e})
    return out


def run_batch0(args: argparse.Namespace, backend: StubBackend, pool: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    items = answer_balanced(pool, args.max_examples)
    arms = resolve_arms("batch0", args.arms)
    specs = [parse_arm(a) for a in arms]
    protocols = list(BATCH0_PROTOCOLS)
    geo = make_geometry(args, backend)
    periph = Peripherals(backend, args)
    rect_tpf = geo.budget_tokens // geo.T if any(s.kind == "spatial_downsample_rect" for s in specs) else None
    path = out_dir / "batch0_records.jsonl"
    records: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    with _write_records(path) as f:
        for group in group_by_video(items):
            vid = group[0].ex.video_id
            clip = load_clip(group[0].src, geo.T, args, rect_tpf)
            ctx = Context(backend, args, periph, geo, clip, vid, VideoCache(vid))
            for it in group:
                for spec in specs:
                    for proto in protocols:
                        rec = run_arm(spec, it.ex, ctx, "batch0", arm_label=f"{spec.name}@{proto}", scoring_protocol=proto,
                                      gen_mcq=proto == args.scoring_protocol,
                                      extra={"base_arm": spec.name, "eval_protocol": proto})
                        f.write(json.dumps(rec, sort_keys=True) + "\n")
                        records.append(rec)
                if len(parity_rows) < args.parity_examples:
                    parity_rows.append(parity_row(backend, it.ex, ctx.frames(), clip.timestamps, args.scoring_protocol))
            f.flush()
    by_arm = _by_arm(records)
    # Part A: protocol comparison --------------------------------------------------------
    proto_rows = []
    for spec in specs:
        for proto in protocols:
            rs = list(by_arm.get(f"{spec.name}@{proto}", {}).values())
            if not rs:
                continue
            preds = [int(r["pred_idx"]) for r in rs]
            proto_rows.append({
                "arm": spec.name, "protocol": proto, "n": len(rs), "acc": _mean(rs, "correct"),
                "frac_acc": _mean(rs, "fractional_correct"), "prob_mass": _mean(rs, "candidate_prob_mass"),
                "n_ties": sum(bool(r["is_tie"]) for r in rs), "tie_rate": _mean(rs, "is_tie"),
                "margin": _mean(rs, "margin"),
                "pred_letter_dist": {LETTERS[i]: preds.count(i) for i in sorted(set(preds))},
                "gen_agree": _mean(rs, "gen_agree") if "gen_agree" in rs[0] else None,
                "gen_acc": _mean(rs, "gen_correct") if "gen_correct" in rs[0] else None,
                "gen_parse_rate": _mean(rs, "gen_parsed") if "gen_parsed" in rs[0] else None,
            })
    agreement = []
    for spec in specs:
        for i, pa in enumerate(protocols):
            for pb in protocols[i + 1:]:
                a, b = by_arm.get(f"{spec.name}@{pa}", {}), by_arm.get(f"{spec.name}@{pb}", {})
                common = sorted(set(a) & set(b))
                if common:
                    agreement.append({"arm": spec.name, "a": pa, "b": pb, "n": len(common),
                                      "pred_agreement": statistics.fmean(
                                          float(a[e]["pred_idx"] == b[e]["pred_idx"]) for e in common)})
    comparisons = []
    for spec in specs:
        for pb in protocols:
            if pb != args.scoring_protocol:
                c = compare(by_arm, f"{spec.name}@{args.scoring_protocol}", f"{spec.name}@{pb}",
                            f"protocol {args.scoring_protocol} vs {pb}", args.n_boot, args.seed)
                if c:
                    comparisons.append(c)
    answers = [int(it.ex.answer_idx) for it in items]
    parity = summarize_parity(parity_rows)
    summary = {
        "sprint": "batch0", "backend": backend.name, "n_examples": len(items), "arms": arms, "protocols": protocols,
        "default_protocol": args.scoring_protocol,
        "answer_distribution": {LETTERS[i]: answers.count(i) for i in sorted(set(answers))},
        "protocol_rows": proto_rows, "protocol_agreement": agreement, "comparisons": comparisons,
        "parity": parity, "parity_rows": parity_rows, "manifest": args.manifest or "synthetic",
        "geometry": geo.__dict__,
    }
    pair_rows = [{"pair": k, **v} for k, v in parity["pairs"].items()]
    md = "\n\n".join([
        f"Answer distribution of the balanced subset: {summary['answer_distribution']}",
        markdown_table(proto_rows, (("Arm", "arm"), ("Protocol", "protocol"), ("N", "n"), ("Acc", "acc"),
                                    ("Frac acc", "frac_acc"), ("Prob mass", "prob_mass"), ("Ties", "n_ties"),
                                    ("Margin", "margin"), ("Gen agree", "gen_agree"), ("Gen acc", "gen_acc"),
                                    ("Gen parsed", "gen_parse_rate")), "Part A: MCQ scoring protocols"),
        markdown_table(agreement, (("Arm", "arm"), ("A", "a"), ("B", "b"), ("N", "n"),
                                   ("Pred agreement", "pred_agreement")), "Top-1 agreement between protocols"),
        markdown_table(pair_rows, (("Stage pair", "pair"), ("N", "n"), ("Top-1 agree", "top1_agreement"),
                                   ("Max |dlogit|", "max_abs_dlogit"), ("Mean |dlogit|", "mean_abs_dlogit"),
                                   ("Max |dlogit| ctr", "max_abs_dlogit_centered"),
                                   ("Mean |dlogit| ctr", "mean_abs_dlogit_centered")),
                       f"Part B: 4-stage native-video parity (n={parity['n']}, "
                       f"{len(parity['disagreements'])} with a disagreement)"),
        markdown_table(comparisons, CMP_COLS, "Paired bootstrap (resampled by video_id)"),
    ])
    return finish(summary, md, records, path, out_dir, "batch0")


# -- batch1: historical P1 interaction reconstruction -----------------------------------------


B1_INTERACTIONS: tuple[tuple[str, str, str], ...] = (
    ("I_original", "sobel_outlier_r025_all", "uniform_all_avg"),
    ("I_valid", "sobel_outlier_r025", "uniform_valid_avg"),
    ("I_sobel_b", "sobel_b", "uniform_valid_avg"),
)


def run_batch1(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    arms = resolve_arms("batch1", args.arms)
    periph = Peripherals(backend, args)
    path = out_dir / "batch1_records.jsonl"
    existing = _prepare_resume(path, bool(getattr(args, "resume", False)))
    with _write_records(path, append=existing is not None) as f:
        records = evaluate_items("batch1", items, arms, backend, args, periph, f, existing=existing)
    avg: list[dict[str, Any]] = []
    for enc in ("dense_gather", "sparse_encode"):
        avg += average_arms(records, [f"{enc}_{p}" for p in UNIFORM_ALL_SEEDS], f"{enc}_uniform_all_avg")
        avg += average_arms(records, [f"{enc}_{p}" for p in UNIFORM_VALID_SEEDS], f"{enc}_uniform_valid_avg")
    allr = records + avg
    by_arm = _by_arm(allr)
    policies = list(dict.fromkeys(parse_arm(a).mask_key for a in arms)) + ["uniform_all_avg", "uniform_valid_avg"]
    losses = [c for p in policies
              if (c := compare(by_arm, f"sparse_encode_{p}", f"dense_gather_{p}", f"L({p})", args.n_boot, args.seed))]
    comparisons = list(losses)
    for a, b, q in (("dense_gather_uniform_valid_avg", "dense_gather_uniform_all_avg", "padding eligibility (gather)"),
                    ("sparse_encode_uniform_valid_avg", "sparse_encode_uniform_all_avg", "padding eligibility (sparse)"),
                    ("dense_gather_sobel_outlier_r025", "dense_gather_sobel_outlier_r025_all", "valid-region MAD (gather)"),
                    ("sparse_encode_sobel_outlier_r025", "sparse_encode_sobel_outlier_r025_all", "valid-region MAD (sparse)"),
                    ("dense_gather_sobel_b", "dense_gather_sobel_outlier_r025", "Sobel-B vs MAD (gather)"),
                    ("sparse_encode_sobel_b", "sparse_encode_sobel_outlier_r025", "Sobel-B vs MAD (sparse)")):
        c = compare(by_arm, a, b, q, args.n_boot, args.seed)
        if c:
            comparisons.append(c)

    def interactions(bya: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        return [{"name": name, **d} for name, pol, base in B1_INTERACTIONS
                if (d := did(bya, pol, base, args.n_boot, args.seed))]

    inter = interactions(by_arm)
    tasks = sorted({(str(r["dataset"]), str(r["task"])) for r in records})
    per_task_did = []
    for ds, task in tasks:
        ids = {str(r["example_id"]) for r in records if (str(r["dataset"]), str(r["task"])) == (ds, task)}
        for d in interactions(_restrict(by_arm, ids)):
            per_task_did.append({"dataset": ds, "task": task, **d})
    avg_names = sorted({r["arm"] for r in avg})
    rows = arm_rows(allr, list(arms) + avg_names)
    summary = {"sprint": "batch1", "backend": backend.name, "n_examples": len(items), "arms": arms,
               "rows": rows, "losses": losses, "interactions": inter, "per_task_interactions": per_task_did,
               "comparisons": comparisons, "per_task": per_task_rows(allr, list(arms) + avg_names),
               "manifest": args.manifest or "synthetic", "geometry": make_geometry(args, backend).__dict__}
    ret_cols = (("Arm", "arm"), ("N", "n"), ("Acc", "acc"), ("Margin", "margin"), ("Pad", "padding_fraction"),
                ("cos", "region_cos"), ("cos ctr", "region_cos_centered"), ("rel L2", "region_rel_l2"),
                ("norm ratio", "region_norm_ratio"), ("DeepStack cos", "deepstack_cos"))
    md = "\n\n".join([
        markdown_table(rows, ret_cols, "Batch 1 arms (+ multi-seed uniform averages) and representation retention"),
        markdown_table(losses, CMP_COLS, "L(P) = Acc(sparse_encode, P) - Acc(dense_gather, P)"),
        markdown_table(inter, DID_COLS, "Interactions I = L(P) - L(base)"),
        markdown_table(per_task_did, (("Dataset", "dataset"), ("Task", "task")) + DID_COLS, "Per-task interactions"),
        markdown_table(comparisons[len(losses):], CMP_COLS, "Padding eligibility vs adaptive-mask effects"),
    ])
    return finish(summary, md, records, path, out_dir, "batch1")


# -- batch2: decisive dynamic-task comparison ----------------------------------------------


B2_GATES: tuple[tuple[str, str, str, str], ...] = (
    ("G1", "sobel_b", UNIFORM_VALID_AVG_ARM, "selection vs multi-seed uniform_valid"),
    ("G2", "sobel_b", "<strongest_dense>", "vs strongest equal-budget dense baseline"),
    ("G3", "sobel_b", "sobel_b_spatially_shuffled", "spatial placement (per-frame counts fixed)"),
    ("G4", "sobel_b", "sobel_b_translated", "content alignment (shape + counts fixed)"),
    ("G5", "sobel_b", "sobel_b_raw_diff", "signal: motion-compensated vs raw diff"),
    ("G6", "sobel_b", "sobel_b_uncomp_diff", "signal: motion-compensated vs uncompensated"),
    ("G7", "dinov2_lam100", "sobel_b", "semantic surprise vs Sobel-B"),
)


def strongest_dense_baseline(by_arm: dict[str, dict[str, dict[str, Any]]], ref: str = "sobel_b") -> tuple[str | None, list[dict[str, Any]]]:
    """Most accurate equal-budget dense baseline (on the questions it shares with ``ref``)."""
    cands = []
    for a in DENSE_BASELINE_CANDIDATES:
        if a not in by_arm:
            continue
        ids = set(by_arm[a]) & set(by_arm.get(ref, by_arm[a]))
        if ids:
            cands.append({"arm": a, "n": len(ids), "acc": statistics.fmean(float(by_arm[a][e]["correct"]) for e in ids)})
    best = max(cands, key=lambda c: (c["acc"], -DENSE_BASELINE_CANDIDATES.index(c["arm"])))["arm"] if cands else None
    return best, cands


def run_batch2(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    arms = resolve_arms("batch2", args.arms)
    periph = Peripherals(backend, args)
    path = out_dir / "batch2_records.jsonl"
    existing = _prepare_resume(path, bool(getattr(args, "resume", False)))
    with _write_records(path, append=existing is not None) as f:
        records = evaluate_items("batch2", items, arms, backend, args, periph, f, existing=existing)
    avg = phase_averaged_stride(records) + average_arms(records, UNIFORM_VALID_SEEDS, UNIFORM_VALID_AVG_ARM)
    allr = records + avg
    by_arm = _by_arm(allr)
    best, cands = strongest_dense_baseline(by_arm)
    gates = []
    for gid, a, b, q in B2_GATES:
        b = best if b == "<strongest_dense>" else b
        if b is None:
            continue
        c = compare(by_arm, a, b, q, args.n_boot, args.seed)
        if c:
            gates.append({"gate": gid, **c})
    secondary = []
    for ref in (UNIFORM_VALID_AVG_ARM, STRIDE_AVG_ARM):
        for a in arms:
            if a not in UNIFORM_VALID_SEEDS + STRIDE_PHASE_ARMS:
                c = compare(by_arm, a, ref, f"vs {ref}", args.n_boot, args.seed)
                if c:
                    secondary.append(c)
    avg_names = [n for n in (STRIDE_AVG_ARM, UNIFORM_VALID_AVG_ARM) if n in by_arm]
    rows = arm_rows(allr, list(arms) + avg_names)
    per_task = per_task_rows(allr, list(arms) + avg_names)
    summary = {"sprint": "batch2", "backend": backend.name, "n_examples": len(items), "arms": arms, "rows": rows,
               "strongest_dense_baseline": best, "dense_baseline_candidates": cands, "gates": gates,
               "comparisons": secondary, "per_task": per_task, "manifest": args.manifest or "synthetic",
               "geometry": make_geometry(args, backend).__dict__}
    md = "\n\n".join([
        markdown_table(rows, ARM_COLS, "Batch 2 arms (+ phase-averaged stride, multi-seed uniform_valid)"),
        markdown_table(gates, (("Gate", "gate"),) + CMP_COLS, f"Preregistered gates (strongest dense = {best})"),
        markdown_table(per_task, TASK_COLS, "Per-task accuracy"),
        markdown_table(secondary, CMP_COLS, "Secondary paired bootstrap (resampled by video_id)"),
    ])
    return finish(summary, md, records, path, out_dir, "batch2")


# -- batch3: spatial coherence vs centre prior ----------------------------------------------


B3_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("disjoint_blocks_valid_avg", "uniform_valid_avg", "coherence at equal marginals"),
    ("center_prior_indep_valid_avg", "contiguous_blocks_valid_avg", "coherence at matched centre prior (indep - blocks)"),
    ("contiguous_blocks_valid_avg", "uniform_valid_avg", "overlapping blocks (coherence + centre prior)"),
    ("center_prior_indep_valid_avg", "uniform_valid_avg", "centre prior alone"),
    ("sobel_b_blocks", "sobel_b", "content-driven coherence"),
    ("sobel_b_blocks", "disjoint_blocks_valid_avg", "Sobel-scored vs random tiles"),
)


def run_batch3(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    policies = resolve_arms("batch3", args.arms)
    frame_counts = [int(x) for x in args.frame_counts.split(",") if x.strip()]
    periph = Peripherals(backend, args)
    path = out_dir / "batch3_records.jsonl"
    existing = _prepare_resume(path, bool(getattr(args, "resume", False)))
    records: list[dict[str, Any]] = []
    R = args.grid * args.grid
    with _write_records(path, append=existing is not None) as f:
        for T in frame_counts:
            k = min(args.fixed_regions, T * R)
            records += evaluate_items("batch3", items, policies, backend, args, periph, f, T=T, fullclip=True, k_total=k,
                                      label=lambda a, T=T: f"{a}@T{T:02d}",
                                      extra={"keep_ratio": k / (T * R), "fixed_regions": args.fixed_regions},
                                      existing=existing)
    for r in records:
        r["policy_base"] = r["arm"].split("@")[0]
    avg: list[dict[str, Any]] = []
    for T in frame_counts:
        for base in BATCH3_SEEDED:
            members = [f"{base}_s{i}@T{T:02d}" for i in range(3)]
            avg += average_arms(records, [m for m in members if m.split("@")[0] in policies] or members,
                                f"{base}_avg@T{T:02d}")
    allr = records + avg
    by_arm = _by_arm(allr)
    comparisons = []
    for T in frame_counts:
        for a, b, q in B3_COMPARISONS:
            c = compare(by_arm, f"{a}@T{T:02d}", f"{b}@T{T:02d}", f"T={T}: {q}", args.n_boot, args.seed)
            if c:
                comparisons.append(c)
    avg_bases = [f"{b}_avg" for b in BATCH3_SEEDED]
    arm_order = [f"{p}@T{T:02d}" for T in frame_counts for p in list(policies) + avg_bases]
    rows = arm_rows(allr, arm_order)
    for row in rows:
        row["num_frames"] = int(row["arm"].split("@T")[1])
        row["keep_ratio"] = row["num_frames"] and min(args.fixed_regions, row["num_frames"] * R) / (row["num_frames"] * R)
    summary = {"sprint": "batch3", "backend": backend.name, "n_examples": len(items), "policies": policies,
               "frame_counts": frame_counts, "fixed_regions": args.fixed_regions, "rows": rows,
               "comparisons": comparisons, "manifest": args.manifest or "synthetic"}
    md = "\n\n".join([
        markdown_table(rows, (("Arm", "arm"), ("T", "num_frames"), ("Keep", "keep_ratio"), ("N", "n"), ("Acc", "acc"),
                              ("Margin", "margin"), ("Tok", "tokens"), ("Pad", "padding_fraction"),
                              ("Nbrs", "mean_neighbors"), ("Centre frac", "center_fraction"),
                              ("Components", "components")),
                       f"Spatial coherence vs centre prior at {args.fixed_regions} regions"),
        markdown_table(comparisons, CMP_COLS, "Paired bootstrap (resampled by video_id)"),
    ])
    return finish(summary, md, records, path, out_dir, "batch3")


# -- batch4: 3-scenario efficiency profiler ------------------------------------------------


def clip_for_arm(spec: ArmSpec, src: ClipSource, geo: Geometry, args: argparse.Namespace) -> Clip:
    """Decode exactly what ``spec`` needs: stride -> only its frames; rect arms -> only their
    rectangular frames (``rect_dense_tN``: N frames); everything else the full square clip."""
    if spec.kind == "spatial_downsample_rect":
        return load_clip(src, geo.T, args, geo.budget_tokens // geo.T, square=False)
    if spec.kind in ("rect_dense", "text_only"):
        clip = load_clip(src, geo.T, args, None, square=False)
        clip.decode_ms = 0.0
        if spec.kind == "rect_dense":
            tpf = geo.budget_tokens // spec.rect_T
            clip.extra_rect[(spec.rect_T, tpf)] = load_rect_frames(src, spec.rect_T, tpf, args)
        return clip
    if spec.kind == "temporal_stride":
        return load_clip(src, geo.T, args, None, frame_subset=stride_frames(geo, spec.stride_phase, args.keep))
    return load_clip(src, geo.T, args, None)


def make_resident(clip: Clip, device: torch.device | None) -> Clip:
    """Already-decoded clip: zero decode cost; ``device`` given -> float32 frames already on it."""
    clip.decode_ms = clip.rect_decode_ms = 0.0
    if device is not None:
        clip.frames = _to_float(clip.frames.to(device))
        if clip.rect is not None:
            clip.rect = _to_float(clip.rect.to(device))
    clip.extra_rect = {k: (_to_float(v[0].to(device)) if device is not None else v[0], v[1], 0.0)
                       for k, v in clip.extra_rect.items()}
    _sync(device or torch.device("cpu"))
    return clip


def run_batch4(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    arms = resolve_arms("batch4", args.arms)
    periph = Peripherals(backend, args)
    geo = make_geometry(args, backend)
    dev = backend.device
    mcq = [it for it in items if not is_direct(it.ex)] or list(items)
    iters = min(args.iters, len(mcq))
    out: dict[str, Any] = {"sprint": "batch4", "backend": backend.name, "device": str(dev), "warmup": args.warmup,
                           "iters": iters, "num_frames": geo.T, "budget_tokens": geo.budget_tokens,
                           "scenarios": {s: {} for s in B4_SCENARIOS}}
    path = out_dir / "batch4_records.jsonl"
    with _write_records(path) as f:
        for scenario in B4_SCENARIOS:
            for arm in arms:
                spec = parse_arm(arm)
                samples: dict[str, list[float]] = {k: [] for k in B4_STAGES}
                tokens: list[int] = []
                for i in range(args.warmup + iters):
                    it = mcq[i % len(mcq)]
                    clip = None
                    if scenario != "file_to_answer":
                        clip = make_resident(clip_for_arm(spec, it.src, geo, args),
                                             dev if scenario == "gpu_resident" else None)
                    _sync(dev)
                    _reset_peak(dev)
                    t0 = time.perf_counter()
                    if clip is None:  # file -> answer: decode only what the arm needs
                        clip = clip_for_arm(spec, it.src, geo, args)
                    ctx = Context(backend, args, periph, geo, clip, it.ex.video_id,
                                  VideoCache(it.ex.video_id, enabled=False))
                    rec = run_arm(spec, it.ex, ctx, "batch4")
                    _sync(dev)
                    total = (time.perf_counter() - t0) * 1000.0
                    if i < args.warmup:
                        continue
                    rec.update({"scenario": scenario, "total_ms": total, "iteration": i - args.warmup})
                    f.write(json.dumps(rec, sort_keys=True) + "\n")
                    tokens.append(rec["selected_tokens"])
                    for k in B4_STAGES:
                        samples[k].append(float(rec.get(k, 0.0)))
                out["scenarios"][scenario][arm] = {
                    "selected_tokens": statistics.fmean(tokens) if tokens else 0,
                    **{f"{k}_median": statistics.median(v) if v else float("nan") for k, v in samples.items()},
                    **{f"{k}_p95": _pct(v, 0.95) for k, v in samples.items()},
                }
    (out_dir / "batch4_efficiency.json").write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
    cols = [("Arm", "arm"), ("Tok", "selected_tokens")]
    for k in B4_STAGES:
        short = k.replace("_ms", "").replace("_mb", " MB")
        cols += [(f"{short} med", f"{k}_median"), (f"{short} p95", f"{k}_p95")]
    md = "\n\n".join(markdown_table([{"arm": a, **v} for a, v in out["scenarios"][s].items()], cols,
                                    f"Batch 4 {s} (warmup={args.warmup}, iters={iters}, device={dev})")
                     for s in B4_SCENARIOS)
    (out_dir / "batch4_efficiency.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"wrote {path}, {out_dir / 'batch4_efficiency.json'} and {out_dir / 'batch4_efficiency.md'}")
    return out


# --------------------------------------------------------------------------------------
# P1.7 Sprint E drivers (pre_e, e1 - e4)
# --------------------------------------------------------------------------------------


E_INTERACTIONS: tuple[tuple[str, str, str], ...] = (
    ("I_MAD", "sobel_outlier_r025", "uniform_valid_avg"),
    ("I_lattice", "regular_lattice_valid", "uniform_valid_avg"),
    ("I_MAD_minus_I_lattice", "sobel_outlier_r025", "regular_lattice_valid"),  # = L(MAD) - L(lattice)
    ("I_sobel_b", "sobel_b", "uniform_valid_avg"),
)
PRE_E_INTERACTIONS: tuple[tuple[str, str, str], ...] = (
    *E_INTERACTIONS[:3], ("I_lattice_p1", "regular_lattice_valid_p1", "uniform_valid_avg"),
)
PRE_E_PRIOR_ARMS: tuple[str, ...] = tuple(
    f"{m}_{p}" for p in (*UNIFORM_VALID_SEEDS, "sobel_outlier_r025") for m in ("dense_gather", "sparse_encode"))


def _read_records(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def _evaluate_resumable(sprint: str, args: argparse.Namespace, backend: StubBackend, items: Sequence[Item],
                        arms: Sequence[str], path: Path, **kw: Any) -> list[dict[str, Any]]:
    """``evaluate_items`` into ``path`` with ``--resume`` support (already-written pairs are reused)."""
    periph = Peripherals(backend, args)
    existing = _prepare_resume(path, bool(getattr(args, "resume", False)))
    with _write_records(path, append=existing is not None) as f:
        return evaluate_items(sprint, items, arms, backend, args, periph, f, existing=existing, **kw)


def _uniform_avgs(records: Sequence[dict[str, Any]], prefix: str = "") -> list[dict[str, Any]]:
    """``{dense_gather,sparse_encode}_<prefix>uniform_valid_avg`` 3-seed pseudo-arms."""
    out: list[dict[str, Any]] = []
    for enc in ("dense_gather", "sparse_encode"):
        out += average_arms(records, [f"{enc}_{prefix}{p}" for p in UNIFORM_VALID_SEEDS],
                            f"{enc}_{prefix}uniform_valid_avg")
    return out


def _interactions(by_arm: dict[str, dict[str, dict[str, Any]]], table: Sequence[tuple[str, str, str]],
                  args: argparse.Namespace, prefix: str = "") -> list[dict[str, Any]]:
    return [{"name": name, **d} for name, pol, base in table
            if (d := did(by_arm, f"{prefix}{pol}", f"{prefix}{base}", args.n_boot, args.seed))]


def _losses(by_arm: dict[str, dict[str, dict[str, Any]]], policies: Sequence[str], args: argparse.Namespace
            ) -> list[dict[str, Any]]:
    return [c for p in dict.fromkeys(policies)
            if (c := compare(by_arm, f"sparse_encode_{p}", f"dense_gather_{p}", f"L({p})", args.n_boot, args.seed))]


def _cmp_all(by_arm: dict[str, dict[str, dict[str, Any]]], pairs: Sequence[tuple[str, str, str]],
             args: argparse.Namespace, metric: str = "correct") -> list[dict[str, Any]]:
    return [c for a, b, q in pairs if (c := compare(by_arm, a, b, q, args.n_boot, args.seed, metric=metric))]


RET_COLS = (("Arm", "arm"), ("N", "n"), ("Acc", "acc"), ("Margin", "margin"), ("Tok", "tokens"),
            ("Pad", "padding_fraction"), ("cos", "region_cos"), ("cos ctr", "region_cos_centered"),
            ("rel L2", "region_rel_l2"), ("norm ratio", "region_norm_ratio"), ("DeepStack cos", "deepstack_cos"))


# -- pre_e: lattice decomposition + partial-mask Stage 4 integrity ----------------------------


def partial_group_masks(G: int, R: int, seed: int = 0) -> dict[str, Tensor]:
    """The 3 partial ``[G, R]`` masks of the native-video integrity check: ``irregular`` (uneven
    per-group counts, every group non-empty), and the same with the middle / last group emptied."""
    g = torch.Generator().manual_seed(int(seed))
    dens = torch.linspace(0.1, 0.5, max(G, 1))[:G, None]
    irregular = torch.rand(G, R, generator=g) < dens
    irregular[torch.arange(G), torch.arange(G) % R] = True
    mid, last = irregular.clone(), irregular.clone()
    mid[G // 2] = False
    last[G - 1] = False
    return {"irregular": irregular, "empty_mid_group": mid, "empty_last_group": last}


def native_partial_mask_integrity(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item]
                                  ) -> dict[str, Any]:
    """Stage 4 native-video integrity on partial masks: ``full_features + keep_visual_mask`` must
    equal ``explicit_gather_features`` (``max_abs_diff`` of features / logits, top-1 agreement)."""
    mcq = [it for it in items if not is_direct(it.ex)]
    n = min(int(args.parity_examples), len(mcq))
    geo = make_geometry(args, backend)
    G = -(-geo.T // 2)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    clips: dict[str, Clip] = {}
    for it in mcq[:n]:
        vid = it.ex.video_id
        if vid not in clips:
            clips.clear()
            clips[vid] = load_clip(it.src, geo.T, args, None)
        clip = clips[vid]
        masks = partial_group_masks(G, geo.R, _stable_seed(args.seed, vid, "pre_e_partial"))
        try:
            res = backend.native_partial_mask_check(it.ex, _to_float(clip.frames).to(backend.device), clip.timestamps,
                                                    masks, args.scoring_protocol)
        except Exception as e:  # noqa: BLE001 - reported, not fatal
            errors.append({"example_id": it.ex.example_id, "error": f"{type(e).__name__}: {e}"})
            continue
        for name, r in res.items():
            rows.append({"example_id": it.ex.example_id, "video_id": vid, "mask": name, **r})
    per_mask = []
    for name in PRE_E_PARTIAL_MASKS:
        rs = [r for r in rows if r["mask"] == name]
        if rs:
            per_mask.append({"mask": name, "n": len(rs), "max_abs_diff": max(r["max_abs_diff"] for r in rs),
                             "max_abs_dlogit": max(r["max_abs_dlogit"] for r in rs),
                             "agree_rate": statistics.fmean(float(r["agree"]) for r in rs),
                             "mean_tokens": statistics.fmean(r["n_tokens"] for r in rs),
                             "groups_empty": max(r["groups_empty"] for r in rs)})
    return {"n_examples": n, "num_time_groups": G, "native_video_mode": True, "per_mask": per_mask,
            "max_abs_diff": max((r["max_abs_diff"] for r in rows), default=None),
            "agree_rate": statistics.fmean(float(r["agree"]) for r in rows) if rows else None,
            "rows": rows, "errors": errors}


def run_pre_e(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    arms = resolve_arms("pre_e", args.arms)
    path = out_dir / "pre_e_records.jsonl"
    records = _evaluate_resumable("pre_e", args, backend, items, arms, path)
    prior: list[dict[str, Any]] = []
    if args.prior_batch1_records:  # archived Batch 1 uniform_valid seeds + MAD on the same questions
        cur = {(str(r["example_id"]), r["arm"]) for r in records}
        prior = [r for r in _read_records(args.prior_batch1_records)
                 if r.get("arm") in PRE_E_PRIOR_ARMS and (str(r["example_id"]), r["arm"]) not in cur]
    prior_avg = _uniform_avgs(prior)
    allr = prior + prior_avg + records
    by_arm = _by_arm(allr)
    policies = [parse_arm(a).mask_key for a in arms if parse_arm(a).kind == "routed"]
    if prior:
        policies += ["uniform_valid_avg", "sobel_outlier_r025"]
    losses = _losses(by_arm, policies, args)
    inter = _interactions(by_arm, PRE_E_INTERACTIONS, args)
    integrity = native_partial_mask_integrity(args, backend, items)
    names = list(arms) + sorted({r["arm"] for r in prior + prior_avg} - set(arms))
    rows = arm_rows(allr, names)
    summary = {"sprint": "pre_e", "backend": backend.name, "n_examples": len(items), "arms": arms, "rows": rows,
               "losses": losses, "interactions": inter, "prior_batch1_records": args.prior_batch1_records,
               "prior_records_used": len(prior), "native_integrity": integrity,
               "manifest": args.manifest or "synthetic", "geometry": make_geometry(args, backend).__dict__}
    md = "\n\n".join([
        markdown_table(rows, RET_COLS, "Pre-Sprint-E lattice arms (+ archived Batch 1 controls) and retention"),
        markdown_table(losses, CMP_COLS, "L(P) = Acc(sparse_encode, P) - Acc(dense_gather, P)"),
        markdown_table(inter, DID_COLS, "Interactions vs archived Batch 1 (needs --prior-batch1-records)"),
        markdown_table(integrity["per_mask"], (("Mask", "mask"), ("N", "n"), ("Max |dfeat|", "max_abs_diff"),
                                               ("Max |dlogit|", "max_abs_dlogit"), ("Agree", "agree_rate"),
                                               ("Mean tok", "mean_tokens"), ("Empty groups", "groups_empty")),
                       f"Partial-mask Stage 4 native-video integrity (keep mask vs explicit gather, "
                       f"n={integrity['n_examples']}, {len(integrity['errors'])} errors)"),
    ])
    return finish(summary, md, records, path, out_dir, "pre_e")


# -- e1: fresh MME MCQ confirmation -----------------------------------------------------------


def run_e1(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    arms = resolve_arms("e1", args.arms)
    path = out_dir / "e1_records.jsonl"
    records = _evaluate_resumable("e1", args, backend, items, arms, path)
    avg = _uniform_avgs(records)
    allr = records + avg
    by_arm = _by_arm(allr)
    losses = _losses(by_arm, [*E1_POLICIES, "uniform_valid_avg"], args)
    inter = _interactions(by_arm, E_INTERACTIONS, args)
    pairs: list[tuple[str, str, str]] = []
    for enc in ("dense_gather", "sparse_encode"):
        for p in ("uniform_valid_avg", "regular_lattice_valid", "sobel_outlier_r025", "sobel_b"):
            for ref in ("rect_dense_t4", "dense_full"):
                pairs.append((f"{enc}_{p}", ref, f"{enc} {p} vs {ref}"))
        for p in ("regular_lattice_valid", "sobel_outlier_r025", "sobel_b"):
            pairs.append((f"{enc}_{p}", f"{enc}_uniform_valid_avg", f"{enc} {p} vs uniform_valid_avg"))
    pairs += [("sparse_encode_sobel_b", "sobel_b_spatially_shuffled", "Sobel-B placement (per-frame counts fixed)"),
              ("sparse_encode_sobel_b", "sobel_b_translated", "Sobel-B content alignment (shape + counts fixed)")]
    comparisons = _cmp_all(by_arm, pairs, args)
    names = list(arms) + sorted({r["arm"] for r in avg})
    rows = arm_rows(allr, names)
    summary = {"sprint": "e1", "backend": backend.name, "n_examples": len(items), "arms": arms, "rows": rows,
               "losses": losses, "interactions": inter, "comparisons": comparisons,
               "per_task": per_task_rows(allr, names), "manifest": args.manifest or "synthetic",
               "geometry": make_geometry(args, backend).__dict__}
    md = "\n\n".join([
        markdown_table(rows, RET_COLS, "Sprint E1 arms (+ 3-seed uniform_valid averages) and retention"),
        markdown_table(losses, CMP_COLS, "L(P) = Acc(sparse_encode, P) - Acc(dense_gather, P)"),
        markdown_table(inter, DID_COLS, "Interactions I = L(P) - L(base)"),
        markdown_table(comparisons, CMP_COLS, "Paired bootstrap (resampled by video_id)"),
        markdown_table(summary["per_task"], TASK_COLS, "Per-task accuracy"),
    ])
    return finish(summary, md, records, path, out_dir, "e1")


# -- e2: fresh MME direct OCR recognition ---------------------------------------------------


E2_SYNTH_ANSWERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("12", ()), ("STOP", ("stop sign",)), ("东京", ()), ("Café 3", ("cafe 3",)), ("EXIT 24", ()),
)


def synthetic_direct_items(n: int, seed: int) -> list[Item]:
    """Offline direct-recognition stand-ins (realistic OCR strings incl. digits, CJK, accents) on the
    synthetic clips, so ``--sprint e2 --dry-run-stub`` exercises the open-ended generation path."""
    srcs = list({it.src.video_id: it.src for it in synthetic_items(max(1, n), seed)}.values())
    out: list[Item] = []
    for i in range(n):
        ans, alts = E2_SYNTH_ANSWERS[i % len(E2_SYNTH_ANSWERS)]
        src = srcs[(i // 2) % len(srcs)]
        q = f"What text is written on the sign? It reads {ans} or nothing"
        ex = DirectExample(f"synthetic_direct:{i:03d}", "synthetic", "synthetic_direct_ocr", src.video_id, "", q, ans,
                           split="dev", metadata={"synthetic": True, "answer_alternatives": list(alts)})
        out.append(Item(ex, src))
    return _group_videos_adjacent(out)


E2_COLS = (("Arm", "arm"), ("N", "n"), ("Bound acc", "boundary_acc"), ("Contain acc", "acc"),
           ("Uni exact", "unicode_exact_acc"), ("Edit sim", "char_edit_sim"), ("Empty", "empty_pred_rate"),
           ("Hit max", "hit_max_tokens_rate"), ("Tok", "tokens"), ("Wall ms", "wall_ms"))


def run_e2(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    direct = [it for it in items if is_direct(it.ex)]
    if direct and len(direct) < len(items):
        print(f"  [e2] keeping the {len(direct)} direct-recognition items ({len(items) - len(direct)} MCQ dropped)")
        items = direct
    arms = resolve_arms("e2", args.arms)
    path = out_dir / "e2_records.jsonl"
    records = _evaluate_resumable("e2", args, backend, items, arms, path)
    avg = average_arms(records, UNIFORM_VALID_SEEDS, UNIFORM_VALID_AVG_ARM)
    allr = records + avg
    by_arm = _by_arm(allr)
    comparisons: list[dict[str, Any]] = []
    for metric in DIRECT_METRICS:
        pairs = [(a, b, f"{metric}: {a} vs {b}") for a in ("sobel_outlier_r025", "sobel_b", "regular_lattice_valid")
                 for b in (UNIFORM_VALID_AVG_ARM, "rect_dense_t4")]
        comparisons += _cmp_all(by_arm, pairs, args, metric=metric)
    names = list(arms) + ([UNIFORM_VALID_AVG_ARM] if avg else [])
    rows = arm_rows(allr, names)
    summary = {"sprint": "e2", "backend": backend.name, "n_examples": len(items), "arms": arms, "rows": rows,
               "metrics": list(DIRECT_METRICS), "comparisons": comparisons, "per_task": per_task_rows(allr, names),
               "manifest": args.manifest or "synthetic", "geometry": make_geometry(args, backend).__dict__}
    md = "\n\n".join([
        markdown_table(rows, E2_COLS, "Sprint E2 direct recognition (boundary / containment / exact / edit similarity)"),
        markdown_table(comparisons, (("Metric", "metric"),) + CMP_COLS, "Paired bootstrap per metric (by video_id)"),
    ])
    return finish(summary, md, records, path, out_dir, "e2")


# -- e3: fresh MVBench dynamics holdout --------------------------------------------------------


def e3_arm_sets(frame_counts: Sequence[int], arms_arg: str | None) -> dict[int, list[str]]:
    """Per-T arms: smallest T -> :data:`E3_ARMS_SMALL`, largest T (3+ counts) -> :data:`E3_ARMS_LARGE`,
    others -> :data:`E3_ARMS_MID`; ``--arms`` applies the same list to every T."""
    fcs = sorted(frame_counts)
    out: dict[int, list[str]] = {}
    for i, T in enumerate(fcs):
        if arms_arg:
            arms = [a.strip() for a in arms_arg.split(",") if a.strip()]
        elif i == 0:
            arms = list(E3_ARMS_SMALL)
        elif i == len(fcs) - 1 and len(fcs) >= 3:
            arms = list(E3_ARMS_LARGE)
        else:
            arms = list(E3_ARMS_MID)
        for a in arms:
            parse_arm(a)
        out[T] = arms
    return out


def matched_quota_audit(records: Sequence[dict[str, Any]], frame_counts: Sequence[int]) -> list[dict[str, Any]]:
    """Per (T, control): fraction of questions whose matched-quota mask has the reference's exact
    per-frame counts and attention FLOPs (must be 1.0)."""
    by_arm = _by_arm(records)
    out = []
    for T in frame_counts:
        for seeds, ref in ((MQ_TILES_SEEDS, "sobel_b_blocks"), (MQ_CELLS_SEEDS, "sobel_b")):
            r_arm = f"{ref}@T{T:02d}"
            for s in seeds:
                a = f"{s}@T{T:02d}"
                if a not in by_arm or r_arm not in by_arm:
                    continue
                common = sorted(set(by_arm[a]) & set(by_arm[r_arm]))
                if not common:
                    continue
                cnt = [by_arm[a][e]["counts_per_frame"] == by_arm[r_arm][e]["counts_per_frame"] for e in common]
                fl = [math.isclose(float(by_arm[a][e]["actual_attn_gflops"]), float(by_arm[r_arm][e]["actual_attn_gflops"]),
                                   rel_tol=1e-9, abs_tol=1e-12) for e in common]
                out.append({"arm": a, "reference": r_arm, "n": len(common), "counts_match": statistics.fmean(map(float, cnt)),
                            "flops_match": statistics.fmean(map(float, fl))})
    return out


E3_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("sobel_b", "uniform_valid_avg", "Sobel-B vs multi-seed uniform_valid"),
    ("sobel_b", "regular_lattice_valid", "Sobel-B vs lattice"),
    ("sobel_outlier_r025", "uniform_valid_avg", "MAD vs uniform_valid"),
    ("regular_lattice_valid", "uniform_valid_avg", "lattice vs random"),
    ("sobel_b", "rect_dense_t4", "Sobel-B vs rect_dense_t4"),
    ("sobel_b", "rect_dense_t8", "Sobel-B vs rect_dense_t8"),
    ("sobel_b", "dense_full", "Sobel-B vs dense_full"),
    ("sobel_b_blocks", "sobel_b", "content-driven coherence"),
    ("sobel_b_blocks", "sobel_b_blocks_matched_quota_tiles_avg", "Sobel tiles vs random tiles at matched per-frame quota"),
    ("sobel_b_blocks_matched_quota_tiles_avg", "disjoint_blocks_valid_avg", "Sobel per-frame allocation (random tiles)"),
    ("disjoint_blocks_valid_avg", "uniform_valid_avg", "coherence at equal marginals"),
    ("sobel_b", "sobel_b_matched_quota_cells_avg", "Sobel placement vs random cells at matched per-frame quota"),
    ("sobel_b_matched_quota_cells_avg", "uniform_valid_avg", "Sobel per-frame allocation (random cells)"),
)


def run_e3(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    frame_counts = sorted(int(x) for x in args.frame_counts.split(",") if x.strip())
    arm_sets = e3_arm_sets(frame_counts, args.arms)
    path = out_dir / "e3_records.jsonl"
    periph = Peripherals(backend, args)
    existing = _prepare_resume(path, bool(getattr(args, "resume", False)))
    R = args.grid * args.grid
    records: list[dict[str, Any]] = []
    routing: dict[int, str] = {}
    with _write_records(path, append=existing is not None) as f:
        for i, T in enumerate(frame_counts):
            if i == 0:  # standard protocol: chunked routing at --keep
                geo = make_geometry(args, backend, T)
                kw: dict[str, Any] = {"extra": {"keep_ratio": geo.k_total / (T * R), "e3_routing": "chunked"}}
                routing[T] = f"chunked K={geo.k_chunk}/chunk of {geo.chunk}"
            else:  # full-clip, fixed region budget
                k = min(args.fixed_regions, T * R)
                kw = {"fullclip": True, "k_total": k,
                      "extra": {"keep_ratio": k / (T * R), "fixed_regions": args.fixed_regions, "e3_routing": "fullclip"}}
                routing[T] = f"fullclip K={k}"
            records += evaluate_items("e3", items, arm_sets[T], backend, args, periph, f, T=T,
                                      label=lambda a, T=T: f"{a}@T{T:02d}", existing=existing, **kw)
    for r in records:
        r["policy_base"] = r["arm"].split("@")[0]
    avg: list[dict[str, Any]] = []
    for T in frame_counts:
        for name, members in E3_SEEDED_AVGS:
            avg += average_arms(records, [f"{m}@T{T:02d}" for m in members], f"{name}@T{T:02d}")
    allr = records + avg
    by_arm = _by_arm(allr)
    comparisons = [c for T in frame_counts for a, b, q in E3_COMPARISONS
                   if (c := compare(by_arm, f"{a}@T{T:02d}", f"{b}@T{T:02d}", f"T={T}: {q}", args.n_boot, args.seed))]
    audit = matched_quota_audit(records, frame_counts)
    arm_order = [f"{a}@T{T:02d}" for T in frame_counts for a in arm_sets[T] + [n for n, _ in E3_SEEDED_AVGS]]
    rows = arm_rows(allr, arm_order)
    for row in rows:
        row["num_frames"] = int(row["arm"].split("@T")[1])
    per_task = per_task_rows(allr, arm_order)
    summary = {"sprint": "e3", "backend": backend.name, "n_examples": len(items), "arm_sets": arm_sets,
               "frame_counts": frame_counts, "fixed_regions": args.fixed_regions, "routing": routing, "rows": rows,
               "comparisons": comparisons, "matched_quota_audit": audit, "per_task": per_task,
               "manifest": args.manifest or "synthetic"}
    md = "\n\n".join([
        markdown_table(rows, (("Arm", "arm"), ("T", "num_frames"), ("N", "n"), ("Acc", "acc"), ("Margin", "margin"),
                              ("Tok", "tokens"), ("Pad", "padding_fraction"), ("Nbrs", "mean_neighbors"),
                              ("Components", "components"), ("Attn GF", "attn_gflops"), ("Wall ms", "wall_ms")),
                       f"Sprint E3 MVBench dynamics ({', '.join(f'T={t}: {r}' for t, r in routing.items())})"),
        markdown_table(audit, (("Control", "arm"), ("Reference", "reference"), ("N", "n"), ("Counts match", "counts_match"),
                               ("FLOPs match", "flops_match")), "Matched-quota controls: per-frame count / FLOP audit"),
        markdown_table(comparisons, CMP_COLS, "Paired bootstrap (resampled by video_id)"),
        markdown_table(per_task, TASK_COLS, "Per-task accuracy"),
    ])
    return finish(summary, md, records, path, out_dir, "e3")


# -- e4: native-video bridge on the Stage 4 HF scaffold ---------------------------------------


def run_native_arm(spec: ArmSpec, ex: Any, ctx: Context, gctx: GroupContext, label: str,
                   proto: str) -> dict[str, Any]:
    """One e4 arm: route on the ``[T_groups, R]`` group grid (or keep every valid region of a
    ``T // 2``-frame subsample) and score through :meth:`native_video_score`."""
    b, clip, g, R = ctx.backend, ctx.clip, ctx.geo.grid, ctx.geo.R
    T = ctx.geo.T
    st: dict[str, float] = {"decode_ms": clip.decode_ms}
    info: dict[str, Any] = {"native_video_mode": True}
    _reset_peak(b.device)
    if spec.kind == "native_dense_sub":
        idx = list(range(0, T, 2))[: max(1, T // 2)]
        frames, st["transfer_ms"] = ctx.frames_subset(idx)
        ts = [clip.timestamps[i] for i in idx] if clip.timestamps else None
        Gs = -(-len(idx) // 2)
        mask = clip.valid.bool().reshape(1, R).expand(Gs, R).clone()
        geo = make_geometry(ctx.args, b, Gs)
        res = b.native_video_score(ex, frames, ts, mask, "gather", proto, ctx.cache, ("sub", tuple(idx)))
        info.update({"policy": "all_valid", "encode": "gather", "native_frames": idx, "native_num_frames": len(idx)})
    else:
        mask, rinfo = gctx.mask(replace(spec, kind="routed"))
        st.update({k: rinfo.pop(k) for k in ("sensor_ms", "peripheral_ms", "router_ms")})
        frames = ctx.frames()
        st["transfer_ms"] = ctx.frames_transfer_ms
        geo = gctx.geo
        res = b.native_video_score(ex, frames, clip.timestamps or None, mask, spec.encode, proto, ctx.cache,
                                   ("full",), mask_key=spec.mask_key)
        info.update(rinfo)
        info.update({"policy": spec.mask_key, "encode": spec.encode, "native_num_frames": T,
                     "group_signal_aggregation": "max"})
    logits = res.pop("logits")
    st["vision_ms"], st["llm_ms"] = res.pop("vision_ms"), res.pop("llm_ms")
    st["peak_vram_mb"] = _peak_mb(b.device)
    info.update(res)
    info["keep_ratio_groups"] = float(mask.sum()) / float(mask.numel())
    rec = make_record(ex, label, "e4", logits, None, mask.sum(1).tolist(), int(res["num_visual_tokens"]),
                      _diag(mask, g, g, clip.valid), st, geo, info)
    rec["num_frames"] = int(info["native_num_frames"])
    return rec


def run_e4(args: argparse.Namespace, backend: StubBackend, items: Sequence[Item], out_dir: Path) -> dict[str, Any]:
    arms = resolve_arms("e4", args.arms)
    specs = [parse_arm(a) for a in arms]
    bad = [s.name for s in specs if s.kind not in ("native_dense_sub", "native_routed")]
    if bad:
        raise SystemExit(f"--sprint e4 only runs native arms ({E4_DENSE_SUB_ARM}, "
                         f"{{dense_gather,sparse_encode}}_native_<policy>), got {bad}")
    mcq = [it for it in items if not is_direct(it.ex)]
    T = args.num_frames
    G = -(-T // 2)
    geo_T, geo_G = make_geometry(args, backend, T), make_geometry(args, backend, G)
    periph = Peripherals(backend, args)
    path = out_dir / "e4_records.jsonl"
    existing = _prepare_resume(path, bool(getattr(args, "resume", False)))
    records: list[dict[str, Any]] = []
    with _write_records(path, append=existing is not None) as f:
        for group in group_by_video(mcq):
            keys = [(str(it.ex.example_id), s.name) for it in group for s in specs]
            if existing is not None and all(k in existing for k in keys):
                records += [existing[k] for k in keys]
                continue
            vid = group[0].ex.video_id
            clip = load_clip(group[0].src, T, args, None)
            ctx = Context(backend, args, periph, geo_T, clip, vid, VideoCache(vid))
            gctx = GroupContext(ctx, geo_G)
            for it in group:
                for spec in specs:
                    key = (str(it.ex.example_id), spec.name)
                    if existing is not None and key in existing:
                        records.append(existing[key])
                        continue
                    rec = run_native_arm(spec, it.ex, ctx, gctx, spec.name, args.scoring_protocol)
                    f.write(json.dumps(rec, sort_keys=True) + "\n")
                    records.append(rec)
            f.flush()
            del ctx, gctx, clip
    avg = _uniform_avgs(records, prefix="native_")
    allr = records + avg
    by_arm = _by_arm(allr)
    losses = _losses(by_arm, [f"native_{p}" for p in (*E4_POLICIES, "uniform_valid_avg")], args)
    inter = _interactions(by_arm, E_INTERACTIONS, args, prefix="native_")
    pairs = [(f"{enc}_native_{p}", E4_DENSE_SUB_ARM, f"{enc} native {p} vs {E4_DENSE_SUB_ARM}")
             for enc in ("dense_gather", "sparse_encode")
             for p in ("uniform_valid_avg", "regular_lattice_valid", "sobel_outlier_r025", "sobel_b")]
    comparisons = _cmp_all(by_arm, pairs, args)
    names = list(arms) + sorted({r["arm"] for r in avg})
    rows = arm_rows(allr, names)
    summary = {"sprint": "e4", "backend": backend.name, "n_examples": len(mcq), "arms": arms, "num_frames": T,
               "num_time_groups": G, "k_total_groups": geo_G.k_total, "k_chunk_groups": geo_G.k_chunk,
               "group_chunk": geo_G.chunk, "rows": rows, "losses": losses, "interactions": inter,
               "comparisons": comparisons, "per_task": per_task_rows(allr, names),
               "manifest": args.manifest or "synthetic"}
    cols = (("Arm", "arm"), ("N", "n"), ("Acc", "acc"), ("Margin", "margin"), ("Tok", "tokens"),
            ("Seq len", "total_seq_len"), ("Regions", "regions"), ("cos", "region_cos"), ("Vision ms", "vision_ms"),
            ("LLM ms", "llm_ms"))
    md = "\n\n".join([
        markdown_table(rows, cols, f"Sprint E4 native-video bridge (T={T} frames -> {G} temporal groups, "
                                   f"K={geo_G.k_total} regions, K={geo_G.k_chunk}/chunk of {geo_G.chunk} groups)"),
        markdown_table(losses, CMP_COLS, "L(P) = Acc(sparse_encode_native, P) - Acc(dense_gather_native, P)"),
        markdown_table(inter, DID_COLS, "Native-video interactions I = L(P) - L(base)"),
        markdown_table(comparisons, CMP_COLS, "Paired bootstrap (resampled by video_id)"),
    ])
    return finish(summary, md, records, path, out_dir, "e4")


def finish(summary: dict[str, Any], md: str, records: Sequence[dict[str, Any]], path: Path, out_dir: Path,
           sprint: str) -> dict[str, Any]:
    js = out_dir / f"{_stem(sprint)}_summary.json"
    js.write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    (out_dir / f"{_stem(sprint)}_summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print("")
    print(f"wrote {path} ({len(records)} records), {js} and {js.with_suffix('.md')}")
    return summary


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sprint", choices=("a", "b", "c", "d", "f", "batch0", "batch1", "batch2", "batch3", "batch4",
                                         *E_SPRINTS), required=True)
    ap.add_argument("--manifest", default=None, help="JSONL manifest; omit for synthetic clips")
    ap.add_argument("--tasks", default=None, help="comma-separated task filter")
    ap.add_argument("--max-examples", type=int, default=None,
                    help="default 48 (batch0: 64; 4 with --dry-run-stub)")
    ap.add_argument("--scoring-protocol", choices=SCORING_PROTOCOLS, default=DEFAULT_SCORING_PROTOCOL,
                    help="MCQ letter-scoring protocol (batch0 additionally compares all of them)")
    ap.add_argument("--arms", default=None, help="comma-separated arm subset (sprint d: policies; sprint c: policies or arms)")
    ap.add_argument("--backend", choices=("stub", "qwen3vl"), default="qwen3vl")
    ap.add_argument("--dry-run-stub", action="store_true", help="offline CPU stub backend with tiny geometry")
    ap.add_argument("--direct-recognition", action="store_true",
                    help="treat every manifest item as open-ended containment_match (auto-detected otherwise)")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-frames", type=int, default=None, help="default 16 (e4: 32, 16 with --dry-run-stub)")
    ap.add_argument("--chunk-frames", type=int, default=8)
    ap.add_argument("--native-size", type=int, default=None, help="default 512 (128 with --dry-run-stub)")
    ap.add_argument("--patch-size", type=int, default=None, help="default 16 (8 with --dry-run-stub)")
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--max-per-frame", type=int, default=None, help="per-frame cap for outlier / blended routers")
    ap.add_argument("--frame-counts", default=None,
                    help='sprint d: default "4,8,16,32,64" ("4,8,16" stub); batch3 / e3: "16,32,64" ("8,16" stub)')
    ap.add_argument("--fixed-regions", type=int, default=256, help="sprint d fixed region budget (256 x 4 = 1,024 tok)")
    ap.add_argument("--parity-examples", type=int, default=None, help="sprint d; default 32 (4 stub)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--flops-preset", default="qwen3vl_dinov2_25pct", choices=sorted(PRESETS))
    ap.add_argument("--stub-dim", type=int, default=32)
    ap.add_argument("--stub-depth", type=int, default=2)
    ap.add_argument("--stub-heads", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None, help="default results/p15_sprint_<x>")
    ap.add_argument("--resume", action="store_true",
                    help="skip already-written (example_id, arm) pairs (batch1/2/3, pre_e, e1-e4)")
    ap.add_argument("--fixed-mrope-extent", action="store_true",
                    help="pin the M-RoPE text resume offset to the full candidate grid (T, grid*side, grid*side) "
                         "when scoring custom visual tokens (no-op if the oracle does not support it)")
    ap.add_argument("--prior-batch1-records", default=None,
                    help="pre_e: archived batch1_records.jsonl (uniform_valid_s0..s2 + sobel_outlier_r025) for "
                         "I_lattice = L(lattice) - L(U_valid) and I_MAD - I_lattice")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    stub = args.dry_run_stub
    if stub:
        args.backend = "stub"
    b3 = args.sprint in ("batch3", "e3")
    e4 = args.sprint == "e4"
    for name, real, dry in (("max_examples", 64 if args.sprint == "batch0" else 48, 4), ("native_size", 512, 128),
                            ("num_frames", 32 if e4 else 16, 16),
                            ("patch_size", 16, 8),
                            ("frame_counts", "16,32,64" if b3 else "4,8,16,32,64", "8,16" if b3 else "4,8,16"),
                            ("parity_examples", 32, 4)):
        if getattr(args, name) is None:
            setattr(args, name, dry if stub else real)
    if args.out_dir is None:
        args.out_dir = (f"results/p16_{args.sprint}" if args.sprint.startswith("batch")
                        else f"results/p17_{args.sprint}" if args.sprint in E_SPRINTS else f"results/p15_sprint_{args.sprint}")
    if args.num_frames % min(args.chunk_frames, args.num_frames) or args.grid % 2:
        raise SystemExit("--num-frames must be a multiple of --chunk-frames and --grid even")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    backend = build_backend(args, device)
    if args.sprint == "e2" and not args.manifest and args.dry_run_stub:
        items = synthetic_direct_items(args.max_examples, args.seed)
    else:
        items = load_items(args, pool=args.sprint == "batch0")
    geo = make_geometry(args, backend)
    print(f"sprint={args.sprint} backend={backend.name} device={device} items={len(items)} "
          f"source={args.manifest or 'synthetic'} T={args.num_frames}@{args.native_size}px "
          f"budget={geo.k_total} regions = {geo.budget_tokens} LLM tokens (K={geo.k_chunk}/chunk of {geo.chunk})")
    with torch.no_grad():
        if args.sprint in ("a", "b", "c"):
            run_sprint_abc(args.sprint, args, backend, items, out_dir)
        elif args.sprint == "d":
            run_sprint_d(args, backend, items, out_dir)
        elif args.sprint == "f":
            run_sprint_f(args, backend, items, out_dir)
        else:
            {"batch0": run_batch0, "batch1": run_batch1, "batch2": run_batch2, "batch3": run_batch3,
             "batch4": run_batch4, "pre_e": run_pre_e, "e1": run_e1, "e2": run_e2, "e3": run_e3,
             "e4": run_e4}[args.sprint](args, backend, items, out_dir)
    print(f"done in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
