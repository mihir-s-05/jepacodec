#!/usr/bin/env python
"""Phase 5A: Oracle Headroom & Conditional Temporal Acquisition on LVBench + LongVideoBench.

Evaluates 16 frozen-Qwen3-VL-4B arms (or offline CPU stub via ``--dry-run-stub``):

1. ``text_only``    0 visual tokens.
2. ``U4``           4 uniform rectangular frames (252 tok/frame, ~1,008 tok).
3. ``U6``           6 uniform rectangular frames (168 tok/frame, ~1,008 tok).
4. ``U8``           8 uniform rectangular frames (128 tok/frame, ~1,024 tok) + Pass-1
                    ``<|vision_end|>`` contrastive & raw attention hook timing.
5. ``P8``           Content-packed uniform valid-region sparse ViT (``min_valid_frac=0.5``,
                    256 macro-regions = 1,024 tok, matching Stage 2 ``uniform_dense_ctrl``).
6. ``P8_boundary``  Same content-packed uniform sparse ViT with ``min_valid_frac=0.01``
                    (preserves partially valid boundary rows / subtitles at 1,024 tok).
7. ``U8_same_crop`` Crops the exact pixel box covered by ``P8``'s valid mask on the exact
                    same frame timestamps as ``P8``, encoded via dense ``encode_rect(..., 128)``.
8. ``U16``          16 uniform rectangular frames (128 tok/frame, ~2,048 tok).
9. ``D16``          16 uniform full 512px frames (4,096 tok).
10. ``D32``         32 uniform full 512px frames (8,192 tok; ViT chunked in batches of 8).
11. ``O8``          (Oracle) 8 rect frames uniformly inside ``[ref_start_sec, ref_end_sec]``
                    (expanded symmetrically to >= 8s if narrower).
12. ``O4+4``        (Oracle) 4 uniform ``U4`` anchors + 4 rect frames inside ref window
                    (expanded symmetrically to >= 4s if narrower), sorted chronologically.
13. ``R4+4``        4 uniform ``U4`` anchors + 4 burst frames inside a deterministic random
                    window of width ``duration / 8``, sorted chronologically.
14. ``S4+4``        True two-pass cascade: Pass-1 ``U8`` contrastive ``<|vision_end|>``
                    attention (``sink_beta``) picks peak anchor ``t_{k*}``, zooms 4 burst frames
                    at offsets ``(-0.375, -0.125, +0.125, +0.375) * (duration / 8)`` around it,
                    combined with 4 ``U4`` anchors sorted chronologically.
15. ``S4+4_raw``    Identical to ``S4+4`` using raw Pass-1 ``U8`` attention (``beta=0.0``).
16. ``B4+4``        4 uniform ``U4`` anchors + 4 burst frames in the highest-scoring
                    compressed-bitstream window of width ``duration / 8``.

Outputs in ``--out-dir``:
* ``phase5a_records.jsonl`` (resumable per ``(example_id, arm)`` pair)
* ``phase5a_summary.json``
* ``phase5a_summary.md`` (main table, category/task tables, Gate A/B/C tables)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

from jepacodec.benchmarks.real_video import (  # noqa: E402
    LetterboxMeta,
    letterbox_frames_with_meta,
    paired_video_bootstrap_ci,
    resize_frames_rectangular,
)
from jepacodec.routing.long_video import extract_contrastive_visual_attention  # noqa: E402
from jepacodec.sensors.bitstream import BitstreamProfile, parse_bitstream_profile  # noqa: E402
from jepacodec.sensors.targeted_decode import (  # noqa: E402
    DecodeStats,
    decode_timestamps_with_stats,
    probe_video_meta,
)

_SCRIPTS = Path(__file__).resolve().parent


def _load_script(name: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


lv = _load_script("eval_long_video_foveation")
p2f = _load_script("eval_p2_downstream")
stage2 = _load_script("train_stage2_foveated_vlm")

QwenLongVideoBackend = lv.QwenLongVideoBackend
StubLongVideoBackend = lv.StubLongVideoBackend
CrossModalAttentionCollector = lv.CrossModalAttentionCollector
SCORING_PROTOCOL = lv.SCORING_PROTOCOL
stable_seed = lv.stable_seed
timed = lv.timed
_coords = lv._coords
_build_uniform_dense_mask = stage2._build_uniform_dense_mask

ALL_ARMS: tuple[str, ...] = (
    "text_only",
    "U4",
    "U6",
    "U8",
    "P8",
    "P8_boundary",
    "U8_same_crop",
    "U16",
    "D16",
    "D32",
    "O8",
    "O4+4",
    "R4+4",
    "S4+4",
    "S4+4_raw",
    "B4+4",
)
FROZEN_UNIFORM_ARMS: tuple[str, ...] = ("U4", "U6", "U8", "P8", "P8_boundary", "U8_same_crop")
ORACLE_ARMS: tuple[str, ...] = ("O8", "O4+4")
TWO_PASS_ARMS: tuple[str, ...] = ("S4+4", "S4+4_raw")
BURST_OFFSETS: tuple[float, ...] = (-0.375, -0.125, 0.125, 0.375)
PACKED_TARGET_REGIONS = 256  # 256 * 4 = 1,024 visual tokens
REF_HIT_TOL_SEC = 5.0
DENSE_CHUNK_SIZE = 8


# --------------------------------------------------------------------------------------
# Geometry, timestamp, and metric helpers
# --------------------------------------------------------------------------------------


def uniform_timestamps(duration_sec: float, n: int) -> list[float]:
    """TSN-style segment centers inside ``[0, duration_sec]``."""
    if n <= 0:
        return []
    dur = max(0.0, float(duration_sec))
    return [(i + 0.5) * dur / float(n) for i in range(n)]


def expand_window(start_sec: float, end_sec: float, min_width_sec: float, duration_sec: float) -> tuple[float, float]:
    """Clamp ``[start_sec, end_sec]`` to ``[0, duration_sec]``, expanding symmetrically to ``min_width_sec``."""
    dur = max(0.0, float(duration_sec))
    lo = min(dur, max(0.0, float(start_sec)))
    hi = min(dur, max(lo, float(end_sec)))
    target_w = min(dur, max(0.0, float(min_width_sec)))
    if (hi - lo) < target_w:
        mid = 0.5 * (lo + hi)
        lo = mid - 0.5 * target_w
        hi = mid + 0.5 * target_w
        if lo < 0.0:
            hi = min(dur, hi - lo)
            lo = 0.0
        if hi > dur:
            lo = max(0.0, lo - (hi - dur))
            hi = dur
    return float(lo), float(hi)


def window_uniform_timestamps(lo: float, hi: float, n: int) -> list[float]:
    if n <= 0:
        return []
    span = max(0.0, float(hi) - float(lo))
    return [float(lo) + (i + 0.5) * span / float(n) for i in range(n)]


def burst_around_center(center_sec: float, delta_sec: float, duration_sec: float) -> list[float]:
    """4 burst timestamps at offsets ``(-0.375, -0.125, +0.125, +0.375) * delta_sec`` around ``center_sec``."""
    dur = max(0.0, float(duration_sec))
    return [min(dur, max(0.0, float(center_sec) + off * float(delta_sec))) for off in BURST_OFFSETS]


def random_burst_timestamps(duration_sec: float, video_id: str, example_id: str, seed: int) -> list[float]:
    """Deterministic random window of width ``duration / 8`` (NEVER reads ``ref_start``/``ref_end``)."""
    dur = max(0.0, float(duration_sec))
    delta = dur / 8.0
    rng = random.Random(stable_seed("phase5a-R4+4", video_id, example_id, int(seed)))
    max_start = max(0.0, dur - delta)
    start = rng.uniform(0.0, max_start) if max_start > 0.0 else 0.0
    end = min(dur, start + delta)
    return window_uniform_timestamps(start, end, 4)


def best_bitstream_window_center(profile: BitstreamProfile, duration_sec: float) -> float:
    """Highest-scoring sliding window center of width ``duration / 8`` from compressed bitstream."""
    dur = max(0.0, float(duration_sec))
    scores = profile.composite_score.detach().float().cpu()
    B = int(scores.numel())
    if B == 0 or dur <= 0.0 or len(profile.bin_times) == 0:
        return 0.5 * dur
    win_bins = max(1, min(B, round(B / 8.0)))
    # Prefix sum for exact O(B) sliding-window argmax
    cs = torch.zeros(B + 1, dtype=torch.float64)
    cs[1:] = torch.cumsum(scores.double(), dim=0)
    win_sums = cs[win_bins:] - cs[:-win_bins]
    best_i = int(torch.argmax(win_sums).item())
    t_lo = float(profile.bin_times[best_i])
    t_hi = float(profile.bin_times[min(B - 1, best_i + win_bins - 1)])
    return min(dur, max(0.0, 0.5 * (t_lo + t_hi)))


def valid_crop_box_for_mask(
    meta: LetterboxMeta,
    valid_mask_1d: Tensor,
    grid: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return ``((y_lo, y_hi, x_lo, x_hi)_raw, (cy0, cy1, cx0, cx1)_canvas)`` covered by True mask cells."""
    m2d = valid_mask_1d.view(int(grid), int(grid)).bool()
    ys, xs = m2d.nonzero(as_tuple=True)
    if ys.numel() == 0:
        return (0, meta.orig_h, 0, meta.orig_w), (meta.y0, meta.y1, meta.x0, meta.x1)
    r_lo, r_hi = int(ys.min().item()), int(ys.max().item()) + 1
    c_lo, c_hi = int(xs.min().item()), int(xs.max().item()) + 1

    cell = float(meta.target_size) / float(grid)
    cy0 = r_lo * cell
    cy1 = r_hi * cell
    cx0 = c_lo * cell
    cx1 = c_hi * cell

    nh = max(1, meta.y1 - meta.y0)
    nw = max(1, meta.x1 - meta.x0)
    scale_y = float(meta.orig_h) / float(nh)
    scale_x = float(meta.orig_w) / float(nw)

    y_lo = max(0, min(meta.orig_h - 1, round((max(cy0, float(meta.y0)) - float(meta.y0)) * scale_y)))
    y_hi = max(y_lo + 1, min(meta.orig_h, round((min(cy1, float(meta.y1)) - float(meta.y0)) * scale_y)))
    x_lo = max(0, min(meta.orig_w - 1, round((max(cx0, float(meta.x0)) - float(meta.x0)) * scale_x)))
    x_hi = max(x_lo + 1, min(meta.orig_w, round((min(cx1, float(meta.x1)) - float(meta.x0)) * scale_x)))

    return (int(y_lo), int(y_hi), int(x_lo), int(x_hi)), (int(round(cy0)), int(round(cy1)), int(round(cx0)), int(round(cx1)))


def build_packed_uniform_plan(
    orig_h: int,
    orig_w: int,
    native_size: int,
    grid: int,
    min_valid_frac: float,
    duration_sec: float,
    target_regions: int = PACKED_TARGET_REGIONS,
) -> tuple[list[float], Tensor, int, int, LetterboxMeta]:
    """Compute uniform packed timestamps & Stage-2 ``_build_uniform_dense_mask`` for ``P8``/``P8_boundary``.

    Returns:
        ``(timestamps_sec, mask_TR, unique_frames, regions_per_frame, LetterboxMeta)``.
    """
    g = int(grid)
    R = g * g
    meta = LetterboxMeta.from_shape(orig_h, orig_w, int(native_size))
    valid_1d = meta.valid_region_mask(g, g, min_valid_frac=float(min_valid_frac)).bool()
    r_valid = max(1, int(valid_1d.sum().item()))
    n_full = int(target_regions) // r_valid
    rem = int(target_regions) - n_full * r_valid
    n_frames = max(1, n_full + (1 if rem > 0 else 0))

    timestamps = uniform_timestamps(duration_sec, n_frames)
    valid_2d = valid_1d.unsqueeze(0).expand(n_frames, R).contiguous()
    mask, info = _build_uniform_dense_mask(valid_2d, int(target_regions), n_frames, g, g)
    return timestamps, mask.cpu(), int(info["unique_frames"]), r_valid, meta


def _choice_stats(cand_logprobs: Sequence[float]) -> tuple[float, float, float]:
    """Return ``(margin, entropy, top1_prob)`` over candidate logprobs."""
    lp = [float(v) for v in cand_logprobs]
    if not lp:
        return 0.0, 0.0, 0.0
    m = max(lp)
    exps = [math.exp(v - m) for v in lp]
    z = sum(exps) or 1.0
    probs = [e / z for e in exps]
    sorted_lp = sorted(lp, reverse=True)
    margin = float(sorted_lp[0] - sorted_lp[1]) if len(sorted_lp) >= 2 else float(sorted_lp[0])
    entropy = float(-sum(p * math.log(max(p, 1e-12)) for p in probs))
    top1_prob = float(max(probs))
    return margin, entropy, top1_prob


def _get_ref_window(item: Any) -> tuple[float, float] | None:
    """Extract valid ``(ref_start_sec, ref_end_sec)`` from item metadata, or ``None``."""
    meta = getattr(item, "metadata", None) or {}
    rs = meta.get("ref_start_sec")
    re_ = meta.get("ref_end_sec")
    if rs is None or re_ is None:
        return None
    try:
        s, e = float(rs), float(re_)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(s) and math.isfinite(e)) or e < s:
        return None
    return s, e


def _ref_proximity(
    timestamps: Sequence[float],
    ref_win: tuple[float, float] | None,
    *,
    tol_sec: float = REF_HIT_TOL_SEC,
) -> tuple[bool | None, float | None]:
    if ref_win is None or not timestamps:
        return None, None
    s, e = ref_win
    dists = [0.0 if s <= t <= e else min(abs(t - s), abs(t - e)) for t in timestamps]
    min_d = float(min(dists))
    hit = bool(min_d <= float(tol_sec))
    return hit, min_d


def _sort_frame_bundle(
    ts_a: Sequence[float],
    fr_a: Tensor,
    ts_b: Sequence[float],
    fr_b: Tensor,
) -> tuple[list[float], Tensor]:
    """Combine two timestamp/frame groups and sort chronologically by timestamp."""
    pairs: list[tuple[float, Tensor]] = []
    for i, t in enumerate(ts_a):
        pairs.append((float(t), fr_a[i]))
    for i, t in enumerate(ts_b):
        pairs.append((float(t), fr_b[i]))
    pairs.sort(key=lambda p: p[0])
    sorted_ts = [p[0] for p in pairs]
    sorted_fr = torch.stack([p[1] for p in pairs], dim=0)
    return sorted_ts, sorted_fr


def _empty_stats(duration_sec: float = 0.0, orig_h: int = 0, orig_w: int = 0) -> DecodeStats:
    return DecodeStats(
        decode_ms=0.0,
        n_requested_frames=0,
        n_unique_decoded_frames=0,
        n_seeks=0,
        n_decoded_packets=0,
        n_decoded_frames=0,
        bytes_read=0,
        actual_timestamps_sec=[],
        video_duration_sec=float(duration_sec),
        orig_h=int(orig_h),
        orig_w=int(orig_w),
    )


def _merge_stats(a: DecodeStats, b: DecodeStats) -> DecodeStats:
    return DecodeStats(
        decode_ms=float(a.decode_ms + b.decode_ms),
        n_requested_frames=int(a.n_requested_frames + b.n_requested_frames),
        n_unique_decoded_frames=int(a.n_unique_decoded_frames + b.n_unique_decoded_frames),
        n_seeks=int(a.n_seeks + b.n_seeks),
        n_decoded_packets=int(a.n_decoded_packets + b.n_decoded_packets),
        n_decoded_frames=int(a.n_decoded_frames + b.n_decoded_frames),
        bytes_read=int(a.bytes_read + b.bytes_read),
        actual_timestamps_sec=list(a.actual_timestamps_sec) + list(b.actual_timestamps_sec),
        video_duration_sec=float(max(a.video_duration_sec, b.video_duration_sec)),
        orig_h=int(a.orig_h or b.orig_h),
        orig_w=int(a.orig_w or b.orig_w),
    )


# --------------------------------------------------------------------------------------
# Encoding helpers (sparse uint8->GPU fast path, chunked dense ViT, U8 attention hook)
# --------------------------------------------------------------------------------------


def _encode_sparse_u8(
    backend: Any,
    frames_512: Tensor,
    mask_cpu: Tensor,
    grid: int,
    device: torch.device,
) -> tuple[Tensor, list[Tensor] | None, Tensor]:
    """Match Stage 2 ``uint8 -> float on GPU`` sparse ViT path over active frames."""
    frames_u8 = (frames_512.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()
    t_idx, r_idx = mask_cpu.nonzero(as_tuple=True)
    active_t, inv_t = torch.unique(t_idx, sorted=True, return_inverse=True)
    sub_frames = frames_u8[active_t].to(device, non_blocking=True).float().div_(255.0)
    sub_mask = torch.zeros((int(active_t.numel()), int(grid) * int(grid)), dtype=torch.bool)
    sub_mask[inv_t, r_idx] = True
    tok, ds, _ = backend.encode_sparse(sub_frames, sub_mask)
    return tok, ds, _coords(mask_cpu, int(grid)).to(device)


def _encode_dense_chunked(
    backend: Any,
    frames_512: Tensor,
    device: torch.device,
    chunk_size: int = DENSE_CHUNK_SIZE,
) -> tuple[Tensor, list[Tensor] | None, Tensor]:
    """Encode dense 512px frames in GPU chunks (default 8) to keep peak VRAM low for D32."""
    T = int(frames_512.shape[0])
    if T <= chunk_size:
        return backend.encode_dense(frames_512)
    toks: list[Tensor] = []
    coords_list: list[Tensor] = []
    ds_accum: list[list[Tensor]] | None = None
    for s in range(0, T, int(chunk_size)):
        e = min(T, s + int(chunk_size))
        t_c, ds_c, c_c = backend.encode_dense(frames_512[s:e])
        toks.append(t_c)
        c_off = c_c.clone()
        c_off[:, 0] += s
        coords_list.append(c_off)
        if ds_c is not None:
            if ds_accum is None:
                ds_accum = [[] for _ in range(len(ds_c))]
            for li, d_layer in enumerate(ds_c):
                ds_accum[li].append(d_layer)
    cat_tok = torch.cat(toks, dim=0)
    cat_coords = torch.cat(coords_list, dim=0).to(device)
    cat_ds = [torch.cat(lst, dim=0) for lst in ds_accum] if ds_accum is not None else None
    return cat_tok, cat_ds, cat_coords


def _pool_token_attn_to_frames(rel_tokens: Tensor, coords_tyx: Tensor, n_frames: int) -> list[float]:
    """Pool token-level attention ``[N_vis]`` onto ``n_frames`` anchor frames via ``coords_tyx[:, 0]``."""
    out = torch.zeros(int(n_frames), dtype=torch.float64)
    counts = torch.zeros(int(n_frames), dtype=torch.float64)
    t_idx = coords_tyx[:, 0].detach().cpu().long().clamp(0, max(0, int(n_frames) - 1))
    vals = rel_tokens.detach().cpu().double().reshape(-1)
    n = min(int(vals.numel()), int(t_idx.numel()))
    if n > 0:
        out.scatter_add_(0, t_idx[:n], vals[:n])
        counts.scatter_add_(0, t_idx[:n], torch.ones(n, dtype=torch.float64))
    # Mean per frame handles any unequal token counts cleanly; renormalize to sum to 1.
    mean_scores = torch.where(counts > 0, out / counts.clamp_min(1.0), torch.zeros_like(out))
    total = float(mean_scores.sum().item())
    if total > 0.0 and math.isfinite(total):
        mean_scores = mean_scores / total
    else:
        mean_scores = torch.full((int(n_frames),), 1.0 / max(1, int(n_frames)), dtype=torch.float64)
    return [float(v) for v in mean_scores.tolist()]


def _run_u8_attention_hook(
    backend: Any,
    item: Any,
    tokens: Tensor,
    ds: list[Tensor] | None,
    coords: Tensor,
    n_frames: int,
    sink_beta: float,
    device: torch.device,
) -> tuple[list[float], list[float], float]:
    """Capture Pass-1 ``U8`` contrastive (``sink_beta``) and raw (``0.0``) per-anchor attention.

    Returns ``(attn_contrastive, attn_raw, hook_total_ms)``.
    """
    n_vis = int(tokens.shape[0])

    if getattr(backend, "name", "") == "stub":
        def _stub_hook() -> tuple[list[float], list[float]]:
            flat = tokens.reshape(n_vis, -1).float()
            g = torch.Generator(device="cpu").manual_seed(stable_seed("phase5a-u8-attn", item.question))
            q_vec = F.normalize(torch.randn(flat.shape[-1], generator=g, dtype=torch.float32), dim=-1).to(flat.device)
            logits = (F.normalize(flat, dim=-1) @ q_vec) * 4.0
            a_q = F.softmax(logits, dim=-1).view(1, 1, 1, -1)
            a_b = torch.full_like(a_q, 1.0 / max(1, n_vis))
            rel_c, _ = extract_contrastive_visual_attention(a_q, a_b, sink_beta=float(sink_beta))
            rel_r, _ = extract_contrastive_visual_attention(a_q, a_b, sink_beta=0.0)
            return (
                _pool_token_attn_to_frames(rel_c, coords, n_frames),
                _pool_token_attn_to_frames(rel_r, coords, n_frames),
            )

        (attn_c, attn_r), hook_ms = timed(device, _stub_hook)
        return attn_c, attn_r, float(hook_ms)

    # Real Qwen3-VL SDPA pre-hook capture (mirrors QwenLongVideoBackend.run_scout)
    from jepacodec.oracle.taylor import scoring_prefix_and_candidates  # noqa: PLC0415

    o = backend.b.oracle
    _, text = o._mcq_text(item.question, item.choices)
    prefix_str, _ = scoring_prefix_and_candidates(
        [chr(ord("A") + i) for i in range(len(item.choices))], SCORING_PROTOCOL
    )
    prompt = o._user_prompt(text, n_vis) + prefix_str
    ids, vmask = o._tokenize_prompt(prompt, n_vis)
    seq_len = int(ids.shape[1])
    vis_pos = torch.nonzero(vmask[0], as_tuple=False).flatten()
    vis_end = int(vis_pos[-1].item()) + 1
    q_start = min(seq_len - 1, vis_end + 1)
    query_pos = torch.arange(q_start, seq_len, dtype=torch.long)

    def _real_hook() -> tuple[list[float], list[float]]:
        collector = CrossModalAttentionCollector(
            backend._lm_layers, backend._attn_layer_indices, seq_len, vis_pos.cpu(), query_pos, vis_end
        )
        with collector:
            backend.score_mcq(item, tokens, ds, coords, tpr=1, fixed_grid_thw=None)
        rel_c, _ = collector.aggregate(sink_beta=float(sink_beta))
        rel_r, _ = collector.aggregate(sink_beta=0.0)
        return (
            _pool_token_attn_to_frames(rel_c, coords, n_frames),
            _pool_token_attn_to_frames(rel_r, coords, n_frames),
        )

    (attn_c, attn_r), hook_ms = timed(device, _real_hook)
    return attn_c, attn_r, float(hook_ms)


# --------------------------------------------------------------------------------------
# Per-video cache (cold single-query costs logged accurately, work shared across Qs)
# --------------------------------------------------------------------------------------


@dataclass
class EncodedArm:
    tokens: Tensor
    deepstack: list[Tensor] | None
    coords: Tensor
    tpr: int
    n_visual_tokens: int
    stats: DecodeStats
    vision_ms: float
    requested_timestamps_sec: list[float]
    unique_frames: int
    regions_per_frame: int
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VideoCache:
    video_id: str
    video_path: str
    duration_sec: float
    orig_h: int
    orig_w: int
    u4_timestamps: list[float] = field(default_factory=list)
    u4_frames_raw: Tensor | None = None
    u4_stats: DecodeStats | None = None
    u8_timestamps: list[float] = field(default_factory=list)
    u8_frames_raw: Tensor | None = None
    encoded: dict[str, EncodedArm] = field(default_factory=dict)
    bitstream_profile: BitstreamProfile | None = None
    bitstream_index_ms: float = 0.0
    bitstream_peak_center_sec: float | None = None


def _build_video_cache(
    item: Any,
    want_arms: set[str],
    backend: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> VideoCache:
    video_path = str(item.video_path)
    meta = getattr(item, "metadata", None) or {}
    if video_path and Path(video_path).exists():
        probed = probe_video_meta(video_path)
        duration_sec = float(probed["duration_sec"])
        orig_h = int(probed["height"])
        orig_w = int(probed["width"])
    else:
        duration_sec = float(meta.get("duration_sec") or meta.get("duration") or 60.0)
        orig_h = int(meta.get("orig_h") or 180)
        orig_w = int(meta.get("orig_w") or 320)

    vc = VideoCache(
        video_id=str(item.video_id),
        video_path=video_path,
        duration_sec=duration_sec,
        orig_h=orig_h,
        orig_w=orig_w,
    )

    def _decode(ts: Sequence[float]) -> tuple[Tensor, DecodeStats]:
        if video_path and Path(video_path).exists():
            return decode_timestamps_with_stats(video_path, ts, max_side=max(768, int(args.native_size)))
        # Synthetic fallback (only if a caller passes a manifest without real mp4 files)
        n = len(ts)
        g = torch.Generator(device="cpu").manual_seed(stable_seed("phase5a-synth-fr", vc.video_id, n))
        fr = torch.rand((n, 3, max(32, orig_h), max(32, orig_w)), generator=g)
        st = _empty_stats(duration_sec, orig_h, orig_w)
        st.n_requested_frames = n
        st.n_unique_decoded_frames = n
        st.n_decoded_frames = n
        st.actual_timestamps_sec = [float(t) for t in ts]
        return fr, st

    # Store decoder helper via local function; used below.
    vc_u4_needed = bool(want_arms & {"U4", "O4+4", "R4+4", "B4+4"})
    if vc_u4_needed:
        u4_ts = uniform_timestamps(duration_sec, 4)
        u4_fr, u4_st = _decode(u4_ts)
        vc.u4_timestamps = u4_ts
        vc.u4_frames_raw = u4_fr
        vc.u4_stats = u4_st
        if "U4" in want_arms:
            rect = resize_frames_rectangular(u4_fr, target_tokens_per_frame=252, patch_size=args.patch_size, merge_size=2)
            (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
            vc.encoded["U4"] = EncodedArm(
                tokens=tok, deepstack=ds, coords=coords, tpr=1, n_visual_tokens=int(tok.shape[0]),
                stats=u4_st, vision_ms=v_ms, requested_timestamps_sec=u4_ts, unique_frames=4, regions_per_frame=0,
            )

    if "U6" in want_arms:
        ts = uniform_timestamps(duration_sec, 6)
        fr, st = _decode(ts)
        rect = resize_frames_rectangular(fr, target_tokens_per_frame=168, patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
        vc.encoded["U6"] = EncodedArm(
            tokens=tok, deepstack=ds, coords=coords, tpr=1, n_visual_tokens=int(tok.shape[0]),
            stats=st, vision_ms=v_ms, requested_timestamps_sec=ts, unique_frames=6, regions_per_frame=0,
        )

    need_u8 = bool(want_arms & {"U8", "S4+4", "S4+4_raw"})
    if need_u8:
        ts = uniform_timestamps(duration_sec, 8)
        fr, st = _decode(ts)
        vc.u8_timestamps = ts
        vc.u8_frames_raw = fr
        rect = resize_frames_rectangular(fr, target_tokens_per_frame=128, patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
        vc.encoded["U8"] = EncodedArm(
            tokens=tok, deepstack=ds, coords=coords, tpr=1, n_visual_tokens=int(tok.shape[0]),
            stats=st, vision_ms=v_ms, requested_timestamps_sec=ts, unique_frames=8, regions_per_frame=0,
        )

    need_p8 = bool(want_arms & {"P8", "U8_same_crop"})
    if need_p8:
        p8_ts, p8_mask, p8_uniq, p8_rpf, p8_meta = build_packed_uniform_plan(
            orig_h, orig_w, args.native_size, args.grid, 0.5, duration_sec, PACKED_TARGET_REGIONS
        )
        p8_raw, p8_st = _decode(p8_ts)
        p8_valid_1d = p8_meta.valid_region_mask(args.grid, args.grid, min_valid_frac=0.5).bool()
        # Use actual decoded frame shape for crop mapping in case max_side downscaled the frame
        dec_meta = LetterboxMeta.from_shape(int(p8_raw.shape[-2]), int(p8_raw.shape[-1]), int(args.native_size))
        crop_box_raw, crop_box_canvas = valid_crop_box_for_mask(dec_meta, p8_valid_1d, args.grid)

        if "P8" in want_arms:
            p8_512, _ = letterbox_frames_with_meta(p8_raw, args.native_size)
            (tok, ds, coords), v_ms = timed(
                device, lambda f=p8_512, m=p8_mask: _encode_sparse_u8(backend, f, m, args.grid, device)
            )
            vc.encoded["P8"] = EncodedArm(
                tokens=tok, deepstack=ds, coords=coords, tpr=4, n_visual_tokens=int(tok.shape[0] * 4),
                stats=p8_st, vision_ms=v_ms, requested_timestamps_sec=p8_ts,
                unique_frames=p8_uniq, regions_per_frame=p8_rpf,
                extra={"valid_crop_box": list(crop_box_raw), "canvas_crop_box": list(crop_box_canvas)},
            )

        if "U8_same_crop" in want_arms:
            y_lo, y_hi, x_lo, x_hi = crop_box_raw
            cropped = p8_raw[:, :, y_lo:y_hi, x_lo:x_hi].contiguous()
            tpf_same = max(16, round((PACKED_TARGET_REGIONS * 4) / max(1, len(p8_ts))))
            rect = resize_frames_rectangular(
                cropped, target_tokens_per_frame=tpf_same, patch_size=args.patch_size, merge_size=2
            )
            (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
            vc.encoded["U8_same_crop"] = EncodedArm(
                tokens=tok, deepstack=ds, coords=coords, tpr=1, n_visual_tokens=int(tok.shape[0]),
                stats=p8_st, vision_ms=v_ms, requested_timestamps_sec=p8_ts,
                unique_frames=len(p8_ts), regions_per_frame=0,
                extra={"valid_crop_box": list(crop_box_raw), "canvas_crop_box": list(crop_box_canvas)},
            )

    if "P8_boundary" in want_arms:
        pb_ts, pb_mask, pb_uniq, pb_rpf, pb_meta = build_packed_uniform_plan(
            orig_h, orig_w, args.native_size, args.grid, 0.01, duration_sec, PACKED_TARGET_REGIONS
        )
        pb_raw, pb_st = _decode(pb_ts)
        pb_512, _ = letterbox_frames_with_meta(pb_raw, args.native_size)
        pb_valid_1d = pb_meta.valid_region_mask(args.grid, args.grid, min_valid_frac=0.01).bool()
        dec_pb_meta = LetterboxMeta.from_shape(int(pb_raw.shape[-2]), int(pb_raw.shape[-1]), int(args.native_size))
        crop_box_raw, crop_box_canvas = valid_crop_box_for_mask(dec_pb_meta, pb_valid_1d, args.grid)
        (tok, ds, coords), v_ms = timed(
            device, lambda f=pb_512, m=pb_mask: _encode_sparse_u8(backend, f, m, args.grid, device)
        )
        vc.encoded["P8_boundary"] = EncodedArm(
            tokens=tok, deepstack=ds, coords=coords, tpr=4, n_visual_tokens=int(tok.shape[0] * 4),
            stats=pb_st, vision_ms=v_ms, requested_timestamps_sec=pb_ts,
            unique_frames=pb_uniq, regions_per_frame=pb_rpf,
            extra={"valid_crop_box": list(crop_box_raw), "canvas_crop_box": list(crop_box_canvas)},
        )

    if "U16" in want_arms:
        ts = uniform_timestamps(duration_sec, 16)
        fr, st = _decode(ts)
        rect = resize_frames_rectangular(fr, target_tokens_per_frame=128, patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
        vc.encoded["U16"] = EncodedArm(
            tokens=tok, deepstack=ds, coords=coords, tpr=1, n_visual_tokens=int(tok.shape[0]),
            stats=st, vision_ms=v_ms, requested_timestamps_sec=ts, unique_frames=16, regions_per_frame=0,
        )

    if "D16" in want_arms:
        ts = uniform_timestamps(duration_sec, 16)
        fr, st = _decode(ts)
        fr_512, _ = letterbox_frames_with_meta(fr, args.native_size)
        (tok, ds, coords), v_ms = timed(
            device, lambda f=fr_512: _encode_dense_chunked(backend, f, device, chunk_size=DENSE_CHUNK_SIZE)
        )
        vc.encoded["D16"] = EncodedArm(
            tokens=tok, deepstack=ds, coords=coords, tpr=4, n_visual_tokens=int(tok.shape[0] * 4),
            stats=st, vision_ms=v_ms, requested_timestamps_sec=ts, unique_frames=16, regions_per_frame=args.grid * args.grid,
        )

    if "D32" in want_arms:
        ts = uniform_timestamps(duration_sec, 32)
        fr, st = _decode(ts)
        fr_512, _ = letterbox_frames_with_meta(fr, args.native_size)
        (tok, ds, coords), v_ms = timed(
            device, lambda f=fr_512: _encode_dense_chunked(backend, f, device, chunk_size=DENSE_CHUNK_SIZE)
        )
        vc.encoded["D32"] = EncodedArm(
            tokens=tok, deepstack=ds, coords=coords, tpr=4, n_visual_tokens=int(tok.shape[0] * 4),
            stats=st, vision_ms=v_ms, requested_timestamps_sec=ts, unique_frames=32, regions_per_frame=args.grid * args.grid,
        )

    if "B4+4" in want_arms:
        if video_path and Path(video_path).exists():
            bs_prof = parse_bitstream_profile(video_path, num_bins=256)
            vc.bitstream_profile = bs_prof
            vc.bitstream_index_ms = float(bs_prof.parse_ms)
            vc.bitstream_peak_center_sec = best_bitstream_window_center(bs_prof, duration_sec)
        else:
            vc.bitstream_index_ms = 0.0
            vc.bitstream_peak_center_sec = 0.5 * duration_sec

    return vc


# --------------------------------------------------------------------------------------
# Record builder & per-item evaluation
# --------------------------------------------------------------------------------------


def _make_record(
    item: Any,
    vc: VideoCache,
    arm: str,
    logprobs: Sequence[float],
    *,
    final_visual_tokens: int,
    total_visual_tokens_all_passes: int,
    decode_ms: float,
    total_decode_ms_all_passes: float,
    vision_ms: float,
    total_vision_ms_all_passes: float,
    attn_hook_ms: float,
    llm_ms: float,
    total_llm_ms_all_passes: float,
    bitstream_index_ms: float,
    stats: DecodeStats,
    requested_timestamps_sec: Sequence[float],
    burst_timestamps_sec: Sequence[float],
    unique_frames: int,
    regions_per_frame: int,
    ref_win_for_metrics: tuple[float, float] | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = getattr(item, "metadata", None) or {}
    lp = [float(v) for v in logprobs]
    pred_idx = int(max(range(len(lp)), key=lambda i: lp[i])) if lp else -1
    ans_idx = int(item.answer_idx)
    correct = int(pred_idx == ans_idx)
    margin, entropy, top1_prob = _choice_stats(lp)

    ref_ts_to_check = burst_timestamps_sec if burst_timestamps_sec else requested_timestamps_sec
    ref_hit, ref_min_dist = _ref_proximity(ref_ts_to_check, ref_win_for_metrics)

    ref_start = float(ref_win_for_metrics[0]) if ref_win_for_metrics is not None else None
    ref_end = float(ref_win_for_metrics[1]) if ref_win_for_metrics is not None else None
    ref_dur = (ref_end - ref_start) if (ref_start is not None and ref_end is not None) else None
    dur_sec = float(vc.duration_sec)
    ref_frac = (ref_dur / max(dur_sec, 1e-6)) if ref_dur is not None else None
    short_ref: bool | None
    if meta.get("short_ref") is not None:
        short_ref = bool(meta["short_ref"])
    elif ref_dur is not None and ref_frac is not None:
        short_ref = bool((ref_dur <= 60.0) or (ref_frac <= 0.05))
    else:
        short_ref = None

    rec: dict[str, Any] = {
        "example_id": str(item.example_id),
        "video_id": str(item.video_id),
        "dataset": str(item.dataset),
        "category": str(meta.get("category") or meta.get("topic_category") or "-"),
        "task": str(item.task),
        "arm": str(arm),
        "answer_idx": ans_idx,
        "pred_idx": pred_idx,
        "correct": correct,
        "cand_logprobs": lp,
        "margin": float(margin),
        "entropy": float(entropy),
        "top1_prob": float(top1_prob),
        "final_visual_tokens": int(final_visual_tokens),
        "total_visual_tokens_all_passes": int(total_visual_tokens_all_passes),
        "decode_ms": float(decode_ms),
        "total_decode_ms_all_passes": float(total_decode_ms_all_passes),
        "vision_ms": float(vision_ms),
        "total_vision_ms_all_passes": float(total_vision_ms_all_passes),
        "attn_hook_ms": float(attn_hook_ms),
        "llm_ms": float(llm_ms),
        "total_llm_ms_all_passes": float(total_llm_ms_all_passes),
        "bitstream_index_ms": float(bitstream_index_ms),
        "n_seeks": int(stats.n_seeks),
        "n_decoded_packets": int(stats.n_decoded_packets),
        "n_decoded_frames": int(stats.n_decoded_frames),
        "bytes_read": int(stats.bytes_read),
        "requested_timestamps_sec": [float(t) for t in requested_timestamps_sec],
        "burst_timestamps_sec": [float(t) for t in burst_timestamps_sec],
        "unique_frames": int(unique_frames),
        "regions_per_frame": int(regions_per_frame),
        "ref_start_sec": ref_start,
        "ref_end_sec": ref_end,
        "ref_duration_sec": ref_dur,
        "duration_sec": dur_sec,
        "ref_frac": ref_frac,
        "short_ref": short_ref,
        "ref_hit": ref_hit,
        "ref_min_dist_sec": ref_min_dist,
    }
    if extra:
        rec.update(extra)
    return rec


def evaluate_item(
    item: Any,
    vc: VideoCache,
    arms: Sequence[str],
    backend: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, Any]]:
    want = set(arms)
    recs: list[dict[str, Any]] = []
    # Post-hoc metric reference ONLY; never passed to non-oracle arm logic!
    ref_win_metrics = _get_ref_window(item)

    def _decode_targeted(ts: Sequence[float]) -> tuple[Tensor, DecodeStats]:
        if vc.video_path and Path(vc.video_path).exists():
            return decode_timestamps_with_stats(vc.video_path, ts, max_side=max(768, int(args.native_size)))
        n = len(ts)
        g = torch.Generator(device="cpu").manual_seed(stable_seed("phase5a-synth-fr", vc.video_id, item.example_id, n))
        fr = torch.rand((n, 3, max(32, vc.orig_h), max(32, vc.orig_w)), generator=g)
        st = _empty_stats(vc.duration_sec, vc.orig_h, vc.orig_w)
        st.n_requested_frames = n
        st.n_unique_decoded_frames = n
        st.n_decoded_frames = n
        st.actual_timestamps_sec = [float(t) for t in ts]
        return fr, st

    # 1. text_only
    if "text_only" in want:
        out, llm_ms = timed(device, lambda: backend.score_mcq(item, None, None, None, 0, None))
        recs.append(
            _make_record(
                item, vc, "text_only", out["logprobs"],
                final_visual_tokens=0, total_visual_tokens_all_passes=0,
                decode_ms=0.0, total_decode_ms_all_passes=0.0,
                vision_ms=0.0, total_vision_ms_all_passes=0.0,
                attn_hook_ms=0.0, llm_ms=llm_ms, total_llm_ms_all_passes=llm_ms,
                bitstream_index_ms=0.0, stats=_empty_stats(vc.duration_sec, vc.orig_h, vc.orig_w),
                requested_timestamps_sec=[], burst_timestamps_sec=[],
                unique_frames=0, regions_per_frame=0, ref_win_for_metrics=ref_win_metrics,
            )
        )

    # 2. Cached static uniform / packed / dense arms (excluding U8 which also runs attention hook)
    for arm in ("U4", "U6", "P8", "P8_boundary", "U8_same_crop", "U16", "D16", "D32"):
        if arm not in want or arm not in vc.encoded:
            continue
        ea = vc.encoded[arm]
        out, llm_ms = timed(
            device, lambda a=ea: backend.score_mcq(item, a.tokens, a.deepstack, a.coords, a.tpr, None)
        )
        recs.append(
            _make_record(
                item, vc, arm, out["logprobs"],
                final_visual_tokens=ea.n_visual_tokens,
                total_visual_tokens_all_passes=ea.n_visual_tokens,
                decode_ms=ea.stats.decode_ms,
                total_decode_ms_all_passes=ea.stats.decode_ms,
                vision_ms=ea.vision_ms,
                total_vision_ms_all_passes=ea.vision_ms,
                attn_hook_ms=0.0,
                llm_ms=llm_ms,
                total_llm_ms_all_passes=llm_ms,
                bitstream_index_ms=0.0,
                stats=ea.stats,
                requested_timestamps_sec=ea.requested_timestamps_sec,
                burst_timestamps_sec=[],
                unique_frames=ea.unique_frames,
                regions_per_frame=ea.regions_per_frame,
                ref_win_for_metrics=ref_win_metrics,
                extra=ea.extra,
            )
        )

    # 3. Pass-1 U8 (+ optional attention hook when U8/S4+4/S4+4_raw requested)
    need_u8_pass = bool(want & {"U8", "S4+4", "S4+4_raw"})
    u8_attn_contrastive: list[float] | None = None
    u8_attn_raw: list[float] | None = None
    u8_llm_ms = 0.0
    u8_attn_hook_ms = 0.0
    u8_ea: EncodedArm | None = vc.encoded.get("U8")
    if need_u8_pass and u8_ea is not None:
        # Clean U8 LLM forward WITHOUT hook so U8 timing is unpenalized
        u8_out, u8_llm_ms = timed(
            device, lambda a=u8_ea: backend.score_mcq(item, a.tokens, a.deepstack, a.coords, a.tpr, None)
        )
        # Always measure hook overhead explicitly when attention capture is requested (or U8 runs)
        u8_attn_contrastive, u8_attn_raw, hook_total_ms = _run_u8_attention_hook(
            backend, item, u8_ea.tokens, u8_ea.deepstack, u8_ea.coords, 8, float(args.sink_beta), device
        )
        u8_attn_hook_ms = max(0.0, float(hook_total_ms) - float(u8_llm_ms))

        if "U8" in want:
            recs.append(
                _make_record(
                    item, vc, "U8", u8_out["logprobs"],
                    final_visual_tokens=u8_ea.n_visual_tokens,
                    total_visual_tokens_all_passes=u8_ea.n_visual_tokens,
                    decode_ms=u8_ea.stats.decode_ms,
                    total_decode_ms_all_passes=u8_ea.stats.decode_ms,
                    vision_ms=u8_ea.vision_ms,
                    total_vision_ms_all_passes=u8_ea.vision_ms,
                    attn_hook_ms=u8_attn_hook_ms,
                    llm_ms=u8_llm_ms,
                    total_llm_ms_all_passes=u8_llm_ms,
                    bitstream_index_ms=0.0,
                    stats=u8_ea.stats,
                    requested_timestamps_sec=u8_ea.requested_timestamps_sec,
                    burst_timestamps_sec=[],
                    unique_frames=u8_ea.unique_frames,
                    regions_per_frame=0,
                    ref_win_for_metrics=ref_win_metrics,
                    extra={
                        "u8_attn_contrastive": u8_attn_contrastive,
                        "u8_attn_raw": u8_attn_raw,
                    },
                )
            )

    # 4. Oracle arms (ONLY arms allowed to read ref_start_sec / ref_end_sec!)
    if "O8" in want and ref_win_metrics is not None:
        o_lo, o_hi = expand_window(ref_win_metrics[0], ref_win_metrics[1], 8.0, vc.duration_sec)
        o8_ts = window_uniform_timestamps(o_lo, o_hi, 8)
        o8_fr, o8_st = _decode_targeted(o8_ts)
        o8_rect = resize_frames_rectangular(o8_fr, target_tokens_per_frame=128, patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, _hw), v_ms = timed(device, lambda r=o8_rect: backend.encode_rect(r, native_video=False))
        out, llm_ms = timed(device, lambda: backend.score_mcq(item, tok, ds, coords, 1, None))
        n_tok = int(tok.shape[0])
        recs.append(
            _make_record(
                item, vc, "O8", out["logprobs"],
                final_visual_tokens=n_tok, total_visual_tokens_all_passes=n_tok,
                decode_ms=o8_st.decode_ms, total_decode_ms_all_passes=o8_st.decode_ms,
                vision_ms=v_ms, total_vision_ms_all_passes=v_ms,
                attn_hook_ms=0.0, llm_ms=llm_ms, total_llm_ms_all_passes=llm_ms,
                bitstream_index_ms=0.0, stats=o8_st,
                requested_timestamps_sec=o8_ts, burst_timestamps_sec=o8_ts,
                unique_frames=8, regions_per_frame=0, ref_win_for_metrics=ref_win_metrics,
            )
        )

    if "O4+4" in want and ref_win_metrics is not None:
        assert vc.u4_frames_raw is not None and vc.u4_stats is not None
        o_lo, o_hi = expand_window(ref_win_metrics[0], ref_win_metrics[1], 4.0, vc.duration_sec)
        b_ts = window_uniform_timestamps(o_lo, o_hi, 4)
        b_fr, b_st = _decode_targeted(b_ts)
        comb_ts, comb_fr = _sort_frame_bundle(vc.u4_timestamps, vc.u4_frames_raw, b_ts, b_fr)
        comb_st = _merge_stats(vc.u4_stats, b_st)
        rect = resize_frames_rectangular(comb_fr, target_tokens_per_frame=128, patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
        out, llm_ms = timed(device, lambda: backend.score_mcq(item, tok, ds, coords, 1, None))
        n_tok = int(tok.shape[0])
        recs.append(
            _make_record(
                item, vc, "O4+4", out["logprobs"],
                final_visual_tokens=n_tok, total_visual_tokens_all_passes=n_tok,
                decode_ms=comb_st.decode_ms, total_decode_ms_all_passes=comb_st.decode_ms,
                vision_ms=v_ms, total_vision_ms_all_passes=v_ms,
                attn_hook_ms=0.0, llm_ms=llm_ms, total_llm_ms_all_passes=llm_ms,
                bitstream_index_ms=0.0, stats=comb_st,
                requested_timestamps_sec=comb_ts, burst_timestamps_sec=b_ts,
                unique_frames=8, regions_per_frame=0, ref_win_for_metrics=ref_win_metrics,
            )
        )

    # 5. R4+4 (deterministic random burst window; ZERO access to ref_win_metrics)
    if "R4+4" in want:
        assert vc.u4_frames_raw is not None and vc.u4_stats is not None
        r_ts = random_burst_timestamps(vc.duration_sec, vc.video_id, str(item.example_id), int(args.seed))
        r_fr, r_st = _decode_targeted(r_ts)
        comb_ts, comb_fr = _sort_frame_bundle(vc.u4_timestamps, vc.u4_frames_raw, r_ts, r_fr)
        comb_st = _merge_stats(vc.u4_stats, r_st)
        rect = resize_frames_rectangular(comb_fr, target_tokens_per_frame=128, patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
        out, llm_ms = timed(device, lambda: backend.score_mcq(item, tok, ds, coords, 1, None))
        n_tok = int(tok.shape[0])
        recs.append(
            _make_record(
                item, vc, "R4+4", out["logprobs"],
                final_visual_tokens=n_tok, total_visual_tokens_all_passes=n_tok,
                decode_ms=comb_st.decode_ms, total_decode_ms_all_passes=comb_st.decode_ms,
                vision_ms=v_ms, total_vision_ms_all_passes=v_ms,
                attn_hook_ms=0.0, llm_ms=llm_ms, total_llm_ms_all_passes=llm_ms,
                bitstream_index_ms=0.0, stats=comb_st,
                requested_timestamps_sec=comb_ts, burst_timestamps_sec=r_ts,
                unique_frames=8, regions_per_frame=0, ref_win_for_metrics=ref_win_metrics,
            )
        )

    # 6. S4+4 & S4+4_raw (true two-pass cascades using ONLY Pass-1 U8 attention & reusing 4 Pass-1 U8 anchors)
    u8_anchor_idxs = (0, 2, 5, 7)
    for arm, scores in (("S4+4", u8_attn_contrastive), ("S4+4_raw", u8_attn_raw)):
        if arm not in want:
            continue
        assert u8_ea is not None and scores is not None and vc.u8_frames_raw is not None
        peak_k = int(max(range(len(scores)), key=lambda i: scores[i]))
        t_peak = float(u8_ea.requested_timestamps_sec[peak_k])
        delta = vc.duration_sec / 8.0
        b_ts = burst_around_center(t_peak, delta, vc.duration_sec)
        b_fr, b_st = _decode_targeted(b_ts)
        anc_ts = [vc.u8_timestamps[i] for i in u8_anchor_idxs]
        anc_fr = vc.u8_frames_raw[list(u8_anchor_idxs)]
        comb_ts, comb_fr = _sort_frame_bundle(anc_ts, anc_fr, b_ts, b_fr)
        tot_st = _merge_stats(u8_ea.stats, b_st)
        rect = resize_frames_rectangular(comb_fr, target_tokens_per_frame=128, patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
        out, llm_ms = timed(device, lambda: backend.score_mcq(item, tok, ds, coords, 1, None))
        n_tok = int(tok.shape[0])

        recs.append(
            _make_record(
                item, vc, arm, out["logprobs"],
                final_visual_tokens=n_tok,
                total_visual_tokens_all_passes=u8_ea.n_visual_tokens + n_tok,
                decode_ms=b_st.decode_ms,
                total_decode_ms_all_passes=u8_ea.stats.decode_ms + b_st.decode_ms,
                vision_ms=v_ms,
                total_vision_ms_all_passes=u8_ea.vision_ms + v_ms,
                attn_hook_ms=u8_attn_hook_ms,
                llm_ms=llm_ms,
                total_llm_ms_all_passes=u8_llm_ms + u8_attn_hook_ms + llm_ms,
                bitstream_index_ms=0.0,
                stats=tot_st,
                requested_timestamps_sec=comb_ts,
                burst_timestamps_sec=b_ts,
                unique_frames=8,
                regions_per_frame=0,
                ref_win_for_metrics=ref_win_metrics,
                extra={
                    "peak_anchor_idx": peak_k,
                    "peak_anchor_sec": t_peak,
                    "burst_decode_ms": float(b_st.decode_ms),
                    "burst_n_seeks": int(b_st.n_seeks),
                    "burst_n_decoded_frames": int(b_st.n_decoded_frames),
                    "burst_bytes_read": int(b_st.bytes_read),
                },
            )
        )

    # 7. B4+4 (compressed-bitstream peak window; ZERO access to ref_win_metrics)
    if "B4+4" in want:
        assert vc.u4_frames_raw is not None and vc.u4_stats is not None
        center_sec = vc.bitstream_peak_center_sec if vc.bitstream_peak_center_sec is not None else 0.5 * vc.duration_sec
        delta = vc.duration_sec / 8.0
        b_ts = burst_around_center(center_sec, delta, vc.duration_sec)
        b_fr, b_st = _decode_targeted(b_ts)
        comb_ts, comb_fr = _sort_frame_bundle(vc.u4_timestamps, vc.u4_frames_raw, b_ts, b_fr)
        comb_st = _merge_stats(vc.u4_stats, b_st)
        rect = resize_frames_rectangular(comb_fr, target_tokens_per_frame=128, patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
        out, llm_ms = timed(device, lambda: backend.score_mcq(item, tok, ds, coords, 1, None))
        n_tok = int(tok.shape[0])
        recs.append(
            _make_record(
                item, vc, "B4+4", out["logprobs"],
                final_visual_tokens=n_tok, total_visual_tokens_all_passes=n_tok,
                decode_ms=comb_st.decode_ms, total_decode_ms_all_passes=comb_st.decode_ms,
                vision_ms=v_ms, total_vision_ms_all_passes=v_ms,
                attn_hook_ms=0.0, llm_ms=llm_ms, total_llm_ms_all_passes=llm_ms,
                bitstream_index_ms=vc.bitstream_index_ms, stats=comb_st,
                requested_timestamps_sec=comb_ts, burst_timestamps_sec=b_ts,
                unique_frames=8, regions_per_frame=0, ref_win_for_metrics=ref_win_metrics,
                extra={"bitstream_peak_center_sec": float(center_sec)},
            )
        )

    return recs


# --------------------------------------------------------------------------------------
# Summary, Paired Video-Clustered Bootstrap, and Gate A/B/C Analysis
# --------------------------------------------------------------------------------------


def _mean(rs: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rs if r.get(key) is not None and math.isfinite(float(r[key]))]
    return statistics.fmean(vals) if vals else None


def _median(rs: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rs if r.get(key) is not None and math.isfinite(float(r[key]))]
    return statistics.median(vals) if vals else None


def _paired_comparison(
    rs_a: Sequence[dict[str, Any]],
    rs_b: Sequence[dict[str, Any]],
    n_boot: int,
    seed: int = 0,
    subset: str = "all",
) -> dict[str, Any] | None:
    if subset == "short_ref":
        rs_a = [r for r in rs_a if r.get("short_ref") is True]
        rs_b = [r for r in rs_b if r.get("short_ref") is True]
    elif subset == "long_ref":
        rs_a = [r for r in rs_a if r.get("short_ref") is False]
        rs_b = [r for r in rs_b if r.get("short_ref") is False]
    if not rs_a or not rs_b:
        return None
    a_by = {str(r["example_id"]): r for r in rs_a}
    b_by = {str(r["example_id"]): r for r in rs_b}
    common = sorted(set(a_by) & set(b_by))
    if not common:
        return None
    try:
        ci = paired_video_bootstrap_ci(rs_a, rs_b, n_boot=int(n_boot), seed=int(seed))
    except ValueError:
        return None
    b_wrong_a_right = sum(1 for eid in common if (not bool(b_by[eid]["correct"])) and bool(a_by[eid]["correct"]))
    b_right_a_wrong = sum(1 for eid in common if bool(b_by[eid]["correct"]) and (not bool(a_by[eid]["correct"])))
    return {
        "subset": subset,
        **ci,
        "recoverable_errors": int(b_wrong_a_right),
        "oracle_regressions": int(b_right_a_wrong),
    }


def _simulate_uncertainty_gate(
    base_rs: Sequence[dict[str, Any]],
    fb_rs: Sequence[dict[str, Any]],
    base_arm: str,
    fb_arm: str,
    signal: str,  # "margin" (asc) | "entropy" (desc)
    rate: float,
    n_rand_seeds: int = 20,
) -> dict[str, Any] | None:
    b_by = {str(r["example_id"]): r for r in base_rs}
    f_by = {str(r["example_id"]): r for r in fb_rs}
    common = sorted(set(b_by) & set(f_by))
    n = len(common)
    if n == 0:
        return None
    k = min(n, max(0, round(float(rate) * n)))

    # Order by uncertainty (lowest margin first, or highest entropy first)
    if signal == "margin":
        ordered = sorted(common, key=lambda eid: (float(b_by[eid]["margin"]), eid))
    else:
        ordered = sorted(common, key=lambda eid: (-float(b_by[eid]["entropy"]), eid))
    esc_set = set(ordered[:k])

    base_correct = sum(int(bool(b_by[e]["correct"])) for e in common)
    casc_correct = 0
    corrections = 0
    regressions = 0
    conf_wrong = 0
    tot_tok = 0.0

    for eid in common:
        bc = bool(b_by[eid]["correct"])
        fc = bool(f_by[eid]["correct"])
        bt = float(b_by[eid]["total_visual_tokens_all_passes"])
        ft = float(f_by[eid]["total_visual_tokens_all_passes"])
        if eid in esc_set:
            casc_correct += int(fc)
            if (not bc) and fc:
                corrections += 1
            elif bc and (not fc):
                regressions += 1
            # When base_arm is U8 and fb_arm is a U8-based two-pass cascade (S4+4 / S4+4_raw),
            # ft already includes the shared Pass-1 U8 tokens, so avoid double-counting Pass 1.
            if base_arm == "U8" and fb_arm in TWO_PASS_ARMS:
                tot_tok += ft
            else:
                tot_tok += bt + ft
        else:
            casc_correct += int(bc)
            if not bc:
                conf_wrong += 1
            tot_tok += bt

    # Random escalation baseline averaged over 20 deterministic seeds
    rand_accs: list[float] = []
    for sd in range(int(n_rand_seeds)):
        rng = random.Random(stable_seed("phase5a-rand-gate", base_arm, fb_arm, rate, sd))
        r_esc = set(rng.sample(common, k)) if k > 0 else set()
        rc = sum(int(bool(f_by[e]["correct"])) if e in r_esc else int(bool(b_by[e]["correct"])) for e in common)
        rand_accs.append(rc / float(n))

    base_acc = base_correct / float(n)
    casc_acc = casc_correct / float(n)
    rand_acc = statistics.fmean(rand_accs)
    bh_ratio = (float(corrections) / float(regressions)) if regressions > 0 else (float("inf") if corrections > 0 else None)

    return {
        "base_arm": base_arm,
        "fallback_arm": fb_arm,
        "signal": signal,
        "escalation_rate": float(rate),
        "n": int(n),
        "n_escalated": int(k),
        "base_acc": float(base_acc),
        "cascade_acc": float(casc_acc),
        "gain_pp": float((casc_acc - base_acc) * 100.0),
        "rand_cascade_acc": float(rand_acc),
        "vs_rand_pp": float((casc_acc - rand_acc) * 100.0),
        "corrections": int(corrections),
        "regressions": int(regressions),
        "benefit_harm_ratio": None if (bh_ratio is not None and not math.isfinite(bh_ratio)) else bh_ratio,
        "benefit_harm_inf": bool(bh_ratio is not None and not math.isfinite(bh_ratio)),
        "confidently_wrong_frac": float(conf_wrong / float(n)),
        "avg_total_tokens": float(tot_tok / float(n)),
    }


def summarize_phase5a(
    records: Sequence[dict[str, Any]],
    arms: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    for r in records:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    arm_rows: list[dict[str, Any]] = []
    for a in arms:
        rs = by_arm.get(a, [])
        if not rs:
            continue
        short_rs = [r for r in rs if r.get("short_ref") is True]
        long_rs = [r for r in rs if r.get("short_ref") is False]
        hit_rs = [r for r in rs if r.get("ref_hit") is not None]
        med_bytes = _median(rs, "bytes_read")
        arm_rows.append(
            {
                "arm": a,
                "n": len(rs),
                "acc_all": _mean(rs, "correct"),
                "acc_short_ref": _mean(short_rs, "correct"),
                "acc_long_ref": _mean(long_rs, "correct"),
                "n_short_ref": len(short_rs),
                "n_long_ref": len(long_rs),
                "final_tok": _mean(rs, "final_visual_tokens"),
                "total_tok": _mean(rs, "total_visual_tokens_all_passes"),
                "med_decode_ms": _median(rs, "total_decode_ms_all_passes"),
                "med_n_dec_frames": _median(rs, "n_decoded_frames"),
                "med_bytes_mb": (med_bytes / 1e6) if med_bytes is not None else None,
                "med_vision_ms": _median(rs, "total_vision_ms_all_passes"),
                "med_llm_ms": _median(rs, "total_llm_ms_all_passes"),
                "med_attn_hook_ms": _median(rs, "attn_hook_ms"),
                "med_bitstream_index_ms": _median(rs, "bitstream_index_ms"),
                "ref_hit_rate": (sum(1 for r in hit_rs if bool(r["ref_hit"])) / len(hit_rs)) if hit_rs else None,
            }
        )

    # Per-category and per-task tables
    def _group_table(key: str) -> dict[str, dict[str, dict[str, Any]]]:
        vals = sorted({str(r.get(key, "-")) for r in records})
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for v in vals:
            out[v] = {}
            for a in arms:
                sub = [r for r in by_arm.get(a, []) if str(r.get(key, "-")) == v]
                if sub:
                    out[v][a] = {"n": len(sub), "acc": _mean(sub, "correct")}
        return out

    per_category = _group_table("category")
    per_task = _group_table("task")

    # 3a. Gate A checks
    gate_a_pairs = [("O8", "U8"), ("O8", "P8"), ("O4+4", "U8"), ("O4+4", "P8"), ("O4+4", "U4")]
    gate_a_checks: list[dict[str, Any]] = []
    for a, b in gate_a_pairs:
        for subset in ("all", "short_ref"):
            comp = _paired_comparison(by_arm.get(a, []), by_arm.get(b, []), n_boot=n_boot, seed=seed, subset=subset)
            if comp is not None:
                gate_a_checks.append({"a": a, "b": b, **comp})

    # Explicit GATE_A_PASS verdict
    avail_oracles = [a for a in ORACLE_ARMS if by_arm.get(a)]
    avail_uniform = [a for a in FROZEN_UNIFORM_ARMS if by_arm.get(a)]
    gate_a_verdict: dict[str, Any] = {"GATE_A_PASS": None, "reason": "missing oracle or uniform arms"}
    if avail_oracles and avail_uniform:
        best_o = max(avail_oracles, key=lambda a: _mean(by_arm[a], "correct") or -1.0)
        best_u = max(avail_uniform, key=lambda a: _mean(by_arm[a], "correct") or -1.0)
        c_all = _paired_comparison(by_arm[best_o], by_arm[best_u], n_boot=n_boot, seed=seed, subset="all")
        c_short = _paired_comparison(by_arm[best_o], by_arm[best_u], n_boot=n_boot, seed=seed, subset="short_ref")
        if c_all is not None:
            cond_all = float(c_all["diff"]) >= 0.08
            cond_short = (float(c_short["diff"]) >= 0.12) if c_short is not None else False
            cond_ci = float(c_all["ci95_lo"]) > 0.0
            cond_rec = int(c_all["recoverable_errors"]) >= 20
            gate_a_verdict = {
                "GATE_A_PASS": bool(cond_all and cond_short and cond_ci and cond_rec),
                "best_oracle": best_o,
                "best_uniform": best_u,
                "overall_diff": c_all["diff"],
                "overall_ci95_lo": c_all["ci95_lo"],
                "short_ref_diff": c_short["diff"] if c_short is not None else None,
                "recoverable_errors": c_all["recoverable_errors"],
                "criteria": {
                    "overall_ge_8pp": cond_all,
                    "short_ref_ge_12pp": cond_short,
                    "ci95_lo_gt_0": cond_ci,
                    "recoverable_ge_20": cond_rec,
                },
            }

    # 3b. Packing / frame-count controls
    ctrl_pairs = [
        ("P8", "U8"),
        ("P8", "U4"),
        ("U8", "U4"),
        ("P8", "P8_boundary"),
        ("P8", "U8_same_crop"),
        ("U16", "U8"),
        ("D16", "U8"),
        ("D32", "U8"),
    ]
    packing_controls: list[dict[str, Any]] = []
    for a, b in ctrl_pairs:
        comp = _paired_comparison(by_arm.get(a, []), by_arm.get(b, []), n_boot=n_boot, seed=seed, subset="all")
        if comp is not None:
            packing_controls.append({"a": a, "b": b, **comp})

    # 3c. Gate B checks
    gate_b_pairs = [
        ("S4+4", "R4+4"),
        ("S4+4", "S4+4_raw"),
        ("S4+4", "B4+4"),
        ("S4+4", "U8"),
        ("S4+4", "U16"),
        ("B4+4", "R4+4"),
    ]
    gate_b_checks: list[dict[str, Any]] = []
    for a, b in gate_b_pairs:
        comp = _paired_comparison(by_arm.get(a, []), by_arm.get(b, []), n_boot=n_boot, seed=seed, subset="all")
        if comp is not None:
            gate_b_checks.append({"a": a, "b": b, **comp})

    def _hit_rate(arm_name: str) -> float | None:
        rs = [r for r in by_arm.get(arm_name, []) if r.get("ref_hit") is not None]
        if not rs:
            return None
        return sum(1 for r in rs if bool(r["ref_hit"])) / float(len(rs))

    s_hit = _hit_rate("S4+4")
    r_hit = _hit_rate("R4+4")
    hit_rate_ratio = (s_hit / max(r_hit, 1e-6)) if (s_hit is not None and r_hit is not None) else None

    s_acc = _mean(by_arm.get("S4+4", []), "correct")
    u8_acc = _mean(by_arm.get("U8", []), "correct")
    o44_acc = _mean(by_arm.get("O4+4", []), "correct")
    gap_recovered_pct = (
        ((s_acc - u8_acc) / (o44_acc - u8_acc)) * 100.0
        if (s_acc is not None and u8_acc is not None and o44_acc is not None and abs(o44_acc - u8_acc) > 1e-9)
        else None
    )
    gate_b_metrics = {
        "S4+4_hit_rate": s_hit,
        "R4+4_hit_rate": r_hit,
        "hit_rate_ratio": hit_rate_ratio,
        "gap_recovered_pct": gap_recovered_pct,
    }

    # 4. Gate C preview: offline uncertainty-gate cascade table
    gate_c_rows: list[dict[str, Any]] = []
    for base_arm in ("U8", "P8"):
        if not by_arm.get(base_arm):
            continue
        for fb_arm in ("O4+4", "S4+4", "S4+4_raw", "B4+4", "U16", "D16"):
            if not by_arm.get(fb_arm):
                continue
            for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
                for sig in ("margin", "entropy"):
                    row = _simulate_uncertainty_gate(by_arm[base_arm], by_arm[fb_arm], base_arm, fb_arm, sig, rate)
                    if row is not None:
                        gate_c_rows.append(row)

    return {
        "arms": arm_rows,
        "per_category": per_category,
        "per_task": per_task,
        "gate_a_checks": gate_a_checks,
        "gate_a_verdict": gate_a_verdict,
        "packing_controls": packing_controls,
        "gate_b_checks": gate_b_checks,
        "gate_b_metrics": gate_b_metrics,
        "gate_c_cascade": gate_c_rows,
    }


def _fmt(v: Any, fmt: str = ".3f") -> str:
    if v is None:
        return "-"
    return format(float(v), fmt)


def format_phase5a_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    lines = [
        f"# Phase 5A Headroom & Conditional Temporal Acquisition ({meta['backend']})",
        "",
        f"- manifest: `{meta['manifest']}`",
        f"- items: {meta['n_items']} | videos: {meta['n_videos']} | bootstrap draws: {meta['bootstrap_draws']} | wall_s: {meta['wall_s']:.1f}",
        "",
        "## Main Arm Table",
        "",
        "| Arm | N | Acc (all) | Acc (short_ref) | Acc (long_ref) | final_tok | total_tok | med decode_ms | med n_dec_frames | med bytes_MB | med vision_ms | med llm_ms | ref_hit_rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["arms"]:
        lines.append(
            f"| {r['arm']} | {r['n']} | {_fmt(r['acc_all'])} | {_fmt(r['acc_short_ref'])} | {_fmt(r['acc_long_ref'])} | "
            f"{_fmt(r['final_tok'], '.0f')} | {_fmt(r['total_tok'], '.0f')} | {_fmt(r['med_decode_ms'], '.1f')} | "
            f"{_fmt(r['med_n_dec_frames'], '.1f')} | {_fmt(r['med_bytes_mb'], '.2f')} | "
            f"{_fmt(r['med_vision_ms'], '.1f')} | {_fmt(r['med_llm_ms'], '.1f')} | {_fmt(r['ref_hit_rate'])} |"
        )

    # Gate A
    v = summary["gate_a_verdict"]
    lines += [
        "",
        "## Gate A: Oracle Headroom",
        "",
        f"- **GATE_A_PASS**: `{v.get('GATE_A_PASS')}`",
    ]
    if "best_oracle" in v:
        lines.append(
            f"- best_oracle=`{v['best_oracle']}` vs best_uniform=`{v['best_uniform']}` | "
            f"overall={v['overall_diff']:+.3f} (CI95_lo={v['overall_ci95_lo']:+.3f}) | "
            f"short_ref={_fmt(v['short_ref_diff'], '+.3f')} | recoverable={v['recoverable_errors']}"
        )
    if summary["gate_a_checks"]:
        lines += [
            "",
            "| A | B | Subset | Acc A | Acc B | Diff | CI95 | P(<=0) | Recover | Regress | V | Q |",
            "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
        for c in summary["gate_a_checks"]:
            lines.append(
                f"| {c['a']} | {c['b']} | {c['subset']} | {c['acc_a']:.3f} | {c['acc_b']:.3f} | {c['diff']:+.3f} | "
                f"[{c['ci95_lo']:+.3f}, {c['ci95_hi']:+.3f}] | {c['p_le_0']:.3f} | "
                f"{c['recoverable_errors']} | {c['oracle_regressions']} | {c['n_videos']} | {c['n_questions']} |"
            )

    # Packing / frame-count controls
    if summary["packing_controls"]:
        lines += [
            "",
            "## Packing & Frame-Count Controls",
            "",
            "| A | B | Acc A | Acc B | Diff | CI95 | P(<=0) | Recover | Regress | V | Q |",
            "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
        for c in summary["packing_controls"]:
            lines.append(
                f"| {c['a']} | {c['b']} | {c['acc_a']:.3f} | {c['acc_b']:.3f} | {c['diff']:+.3f} | "
                f"[{c['ci95_lo']:+.3f}, {c['ci95_hi']:+.3f}] | {c['p_le_0']:.3f} | "
                f"{c['recoverable_errors']} | {c['oracle_regressions']} | {c['n_videos']} | {c['n_questions']} |"
            )

    # Gate B
    bm = summary["gate_b_metrics"]
    lines += [
        "",
        "## Gate B: Conditional Temporal Acquisition",
        "",
        f"- S4+4 hit_rate: {_fmt(bm['S4+4_hit_rate'])} | R4+4 hit_rate: {_fmt(bm['R4+4_hit_rate'])} | "
        f"hit_rate_ratio: {_fmt(bm['hit_rate_ratio'], '.2f')} | gap_recovered_pct: {_fmt(bm['gap_recovered_pct'], '.1f')}%",
    ]
    if summary["gate_b_checks"]:
        lines += [
            "",
            "| A | B | Acc A | Acc B | Diff | CI95 | P(<=0) | Recover | Regress | V | Q |",
            "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
        for c in summary["gate_b_checks"]:
            lines.append(
                f"| {c['a']} | {c['b']} | {c['acc_a']:.3f} | {c['acc_b']:.3f} | {c['diff']:+.3f} | "
                f"[{c['ci95_lo']:+.3f}, {c['ci95_hi']:+.3f}] | {c['p_le_0']:.3f} | "
                f"{c['recoverable_errors']} | {c['oracle_regressions']} | {c['n_videos']} | {c['n_questions']} |"
            )

    # Gate C preview
    if summary["gate_c_cascade"]:
        lines += [
            "",
            "## Gate C Preview: Offline Uncertainty-Gate Cascade",
            "",
            "| Base | Fallback | Signal | Rate | Base Acc | Cascade Acc | Gain (pp) | Rand Acc | vs Rand (pp) | Corr | Regr | B/H | Conf Wrong | Avg Tok |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in summary["gate_c_cascade"]:
            bh = "inf" if r["benefit_harm_inf"] else _fmt(r["benefit_harm_ratio"], ".2f")
            lines.append(
                f"| {r['base_arm']} | {r['fallback_arm']} | {r['signal']} | {r['escalation_rate']:.1f} | "
                f"{r['base_acc']:.3f} | {r['cascade_acc']:.3f} | {r['gain_pp']:+.2f} | "
                f"{r['rand_cascade_acc']:.3f} | {r['vs_rand_pp']:+.2f} | "
                f"{r['corrections']} | {r['regressions']} | {bh} | {r['confidently_wrong_frac']:.3f} | {r['avg_total_tokens']:.0f} |"
            )

    # Per-category & per-task
    arm_names = [r["arm"] for r in summary["arms"]]
    if summary["per_category"] and arm_names:
        lines += [
            "",
            "## Per-Category Accuracy",
            "",
            "| Category | N | " + " | ".join(arm_names) + " |",
            "|---|---:|" + "|".join("---:" for _ in arm_names) + "|",
        ]
        for cat, amap in summary["per_category"].items():
            n_c = next((v["n"] for v in amap.values()), 0)
            vals = [_fmt(amap.get(a, {}).get("acc")) for a in arm_names]
            lines.append(f"| {cat} | {n_c} | " + " | ".join(vals) + " |")

    if summary["per_task"] and arm_names:
        lines += [
            "",
            "## Per-Task Accuracy",
            "",
            "| Task | N | " + " | ".join(arm_names) + " |",
            "|---|---:|" + "|".join("---:" for _ in arm_names) + "|",
        ]
        for task, amap in summary["per_task"].items():
            n_t = next((v["n"] for v in amap.values()), 0)
            vals = [_fmt(amap.get(a, {}).get("acc")) for a in arm_names]
            lines.append(f"| {task} | {n_t} | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--arms", type=str, default=",".join(ALL_ARMS))
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--max-items", type=int, default=0, help="0 = all items")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--native-size", type=int, default=512)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--sink-beta", type=float, default=0.5)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dry-run-stub", action="store_true")
    ap.add_argument("--stub-dim", type=int, default=64)
    ap.add_argument("--attn-layers", type=str, default="")
    ap.add_argument("--periph-chunk", type=int, default=32)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device("cpu" if args.dry_run_stub else args.device)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ALL_ARMS]
    if bad:
        raise SystemExit(f"unknown arm(s) {bad}; valid: {list(ALL_ARMS)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "phase5a_records.jsonl"

    items = p2f.load_manifest_items(args.manifest, force_direct=False)
    items = [it for it in items if not it.direct]
    if args.max_items and args.max_items > 0:
        items = items[: int(args.max_items)]
    if not items:
        raise SystemExit(f"no MCQ evaluation items found in {args.manifest}")
    groups = p2f.group_by_video(items)

    existing = p2f.read_records(rec_path) if args.resume else []
    done = {(str(r["example_id"]), str(r["arm"])) for r in existing}
    if not args.resume and rec_path.exists():
        rec_path.unlink()

    backend = StubLongVideoBackend(args, device) if args.dry_run_stub else QwenLongVideoBackend(args, device)

    t0 = time.perf_counter()
    records = list(existing)
    n_written = 0

    with rec_path.open("a", encoding="utf-8", newline="\n") as fh:
        for gi, grp in enumerate(groups):
            pending_items: list[tuple[Any, list[str]]] = []
            need_arms_set: set[str] = set()
            for it in grp:
                has_ref = _get_ref_window(it) is not None
                it_arms = [
                    a for a in arms
                    if (it.example_id, a) not in done and (a not in ORACLE_ARMS or has_ref)
                ]
                if it_arms:
                    pending_items.append((it, it_arms))
                    need_arms_set.update(it_arms)
            if not pending_items:
                continue

            vc = _build_video_cache(grp[0], need_arms_set, backend, args, device)
            for it, it_arms in pending_items:
                new_recs = evaluate_item(it, vc, it_arms, backend, args, device)
                for r in new_recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    records.append(r)
                    done.add((str(r["example_id"]), str(r["arm"])))
                    n_written += 1
            fh.flush()
            # Free video cache immediately once all questions on this video finish
            del vc
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if (gi + 1) % 5 == 0 or (gi + 1) == len(groups):
                print(
                    f"[{gi + 1}/{len(groups)} videos] records={len(records)} (+{n_written} new) "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    wall_s = time.perf_counter() - t0
    summary = summarize_phase5a(records, arms, n_boot=int(args.bootstrap_draws), seed=0)
    meta = {
        "manifest": str(args.manifest),
        "backend": backend.name,
        "n_items": len(items),
        "n_videos": len(groups),
        "bootstrap_draws": int(args.bootstrap_draws),
        "seed": int(args.seed),
        "wall_s": float(wall_s),
        "arms": arms,
        "args": vars(args),
    }
    (out_dir / "phase5a_summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = format_phase5a_markdown(summary, meta)
    (out_dir / "phase5a_summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
