"""Reusable 0.2-fps frozen SigLIP peripheral index, explicit-timestamp parser, and GOP-cost retriever."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .targeted_decode import (
    DecodeStats,
    GOPIndex,
    build_gop_index,
    decode_sequential_sampled_with_stats,
    decode_timestamps_with_stats,
    estimate_access_cost,
    snap_timestamps_to_raps,
)

__all__ = [
    "CandidateInterval",
    "SigLIPPeripheralEncoder",
    "StubPeripheralEncoder",
    "VideoPeripheralIndex",
    "build_video_peripheral_index",
    "parse_explicit_timestamps",
    "preprocess_siglip_texts",
    "retrieve_candidate_intervals",
]

# Matches HH:MM:SS or MM:SS (strictly requiring 2 digits for seconds, rejecting ratios like 4:3 or 16:9).
_TS_TOKEN = r"\d{1,2}:\d{2}(?::\d{2})?"

_RANGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\bbetween\s+(?P<t1>{_TS_TOKEN})\s+and\s+(?P<t2>{_TS_TOKEN})(?![\d:])",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bfrom\s+(?P<t1>{_TS_TOKEN})\s+(?:to|[-–—])\s*(?P<t2>{_TS_TOKEN})(?![\d:])",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?<![\d:])(?P<t1>{_TS_TOKEN})\s*(?:[-–—]|\bto\b)\s*(?P<t2>{_TS_TOKEN})(?![\d:])",
        re.IGNORECASE,
    ),
)

_POINT_PATTERN = re.compile(rf"(?<![\d:])(?P<t>{_TS_TOKEN})(?![\d:])")

# Guard against rare 2-digit ratio expressions such as "aspect ratio 16:09" or "16:09 aspect".
_RATIO_BEFORE_RE = re.compile(r"\b(?:aspect\s+ratio|ratio)\s*$", re.IGNORECASE)
_RATIO_AFTER_RE = re.compile(r"^\s*(?:aspect|ratio)\b", re.IGNORECASE)


def _parse_ts_token(token: str) -> float | None:
    parts = token.strip().split(":")
    if len(parts) == 2:
        mm_s, ss_s = parts
        if len(ss_s) != 2:
            return None
        mm, ss = int(mm_s), int(ss_s)
        if ss >= 60:
            return None
        return float(mm * 60 + ss)
    if len(parts) == 3:
        hh_s, mm_s, ss_s = parts
        if len(mm_s) != 2 or len(ss_s) != 2:
            return None
        hh, mm, ss = int(hh_s), int(mm_s), int(ss_s)
        if mm >= 60 or ss >= 60:
            return None
        return float(hh * 3600 + mm * 60 + ss)
    return None


def _is_ratio_context(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 20) : start]
    after = text[end : min(len(text), end + 20)]
    return bool(_RATIO_BEFORE_RE.search(before) or _RATIO_AFTER_RE.search(after))


def _clamp_sec(val: float, duration_sec: float) -> float:
    dur = max(0.0, float(duration_sec))
    if dur > 0.0:
        return min(dur, max(0.0, float(val)))
    return max(0.0, float(val))


def parse_explicit_timestamps(question: str, duration_sec: float) -> list[tuple[float, float]]:
    """Deterministically extract explicit timestamp ranges/points from ``question`` text ONLY.

    Never reads metadata or ground-truth answers. Point timestamps ``t`` are expanded
    symmetrically to ``[t - 4.0, t + 4.0]`` clamped to ``[0, duration_sec]``.
    """
    if not question:
        return []
    text = str(question)
    dur = max(0.0, float(duration_sec))
    occupied: list[tuple[int, int]] = []
    intervals: list[tuple[float, float]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os_ or s >= oe) for os_, oe in occupied)

    for pat in _RANGE_PATTERNS:
        for m in pat.finditer(text):
            ms, me = m.span()
            if _overlaps(ms, me):
                continue
            if _is_ratio_context(text, m.start("t1"), m.end("t1")) or _is_ratio_context(
                text, m.start("t2"), m.end("t2")
            ):
                continue
            t1 = _parse_ts_token(m.group("t1"))
            t2 = _parse_ts_token(m.group("t2"))
            if t1 is None or t2 is None:
                continue
            lo = _clamp_sec(min(t1, t2), dur)
            hi = _clamp_sec(max(t1, t2), dur)
            intervals.append((float(lo), float(hi)))
            occupied.append((ms, me))

    for m in _POINT_PATTERN.finditer(text):
        ms, me = m.span()
        if _overlaps(ms, me):
            continue
        if _is_ratio_context(text, ms, me):
            continue
        t_val = _parse_ts_token(m.group("t"))
        if t_val is None:
            continue
        t_c = _clamp_sec(t_val, dur)
        lo = _clamp_sec(t_c - 4.0, dur)
        hi = _clamp_sec(t_c + 4.0, dur)
        intervals.append((float(lo), float(hi)))
        occupied.append((ms, me))

    dedup = sorted(set(intervals))
    return dedup


def _extract_feature_tensor(out: Any) -> Tensor:
    """Handle both direct Tensor outputs and wrapped ModelOutput objects (transformers 4.57+/5.x)."""
    if isinstance(out, Tensor):
        return out
    pooler = getattr(out, "pooler_output", None)
    if isinstance(pooler, Tensor):
        return pooler
    last_hs = getattr(out, "last_hidden_state", None)
    if isinstance(last_hs, Tensor):
        return last_hs.mean(dim=1)
    if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], Tensor):
        return out[0]
    raise TypeError(f"Unsupported feature output type: {type(out)!r}")


def preprocess_siglip_texts(texts: Sequence[str], model_id: str) -> list[str]:
    """Preprocess text prompts for SigLIP/SigLIP 2 (lowercases for SigLIP 2 models)."""
    is_siglip2 = "siglip2" in str(model_id).lower()
    if is_siglip2:
        return [str(t).lower() for t in texts]
    return [str(t) for t in texts]


def _run_encoder_sanity_check(
    encoder: Any,
    model_id: str,
    sample_frames_tchw: Tensor,
) -> dict[str, Any]:
    """Encode up to 8 frames + 2 dummy prompts and verify finite unit-norm embeddings."""
    frames = sample_frames_tchw[:8]
    n_frames = int(frames.shape[0]) if frames.ndim >= 1 else 0
    if n_frames == 0:
        raise RuntimeError(f"sanity_check({model_id}): received 0 sample frames")

    dummy_texts = ("a person talking indoors", "an outdoor sports stadium")
    img_embs = encoder.encode_images(frames, batch_size=min(8, n_frames))
    txt_embs = encoder.encode_text(dummy_texts, batch_size=2)

    if img_embs.ndim != 2 or txt_embs.ndim != 2:
        raise RuntimeError(
            f"sanity_check({model_id}): expected 2D embeddings, got img={tuple(img_embs.shape)}, txt={tuple(txt_embs.shape)}"
        )
    dim = int(img_embs.shape[1])
    if dim <= 0 or int(txt_embs.shape[1]) != dim:
        raise RuntimeError(
            f"sanity_check({model_id}): invalid/mismatched embedding dim img={tuple(img_embs.shape)}, txt={tuple(txt_embs.shape)}"
        )

    img_f = img_embs.detach().float().cpu()
    txt_f = txt_embs.detach().float().cpu()
    if not torch.isfinite(img_f).all() or not torch.isfinite(txt_f).all():
        raise RuntimeError(f"sanity_check({model_id}): non-finite (NaN/Inf) embedding values detected")

    img_norms = torch.linalg.vector_norm(img_f, dim=-1)
    txt_norms = torch.linalg.vector_norm(txt_f, dim=-1)
    all_norms = torch.cat([img_norms, txt_norms], dim=0)
    if (all_norms - 1.0).abs().max().item() >= 1e-2:
        raise RuntimeError(
            f"sanity_check({model_id}): non-unit L2 norms detected (min={all_norms.min().item():.4f}, max={all_norms.max().item():.4f})"
        )

    if n_frames >= 2:
        sim_ii = img_f @ img_f.T
        tri_idx = torch.triu_indices(n_frames, n_frames, offset=1)
        mean_interframe_cos = float(sim_ii[tri_idx[0], tri_idx[1]].mean().item())
    else:
        mean_interframe_cos = 0.0

    sim_it = img_f @ txt_f.T
    return {
        "model_id": str(model_id),
        "dim": dim,
        "n_frames": n_frames,
        "mean_norm": float(img_norms.mean().item()),
        "mean_interframe_cos": mean_interframe_cos,
        "img_text_cos_min": float(sim_it.min().item()),
        "img_text_cos_max": float(sim_it.max().item()),
    }


def _stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFF_FFFF


class StubPeripheralEncoder:
    """Fast deterministic CPU image/text encoder returning L2-normalized FP16 embeddings."""

    def __init__(self, dim: int = 768, seed: int = 42, model_id: str | None = None) -> None:
        self.dim = int(dim)
        self.seed = int(seed)
        self.model_id = str(model_id) if model_id is not None else f"stub-d{self.dim}-s{self.seed}"
        g = torch.Generator(device="cpu").manual_seed(_stable_seed("stub-periph-img", self.seed, self.dim))
        # Pooled 4x4 RGB descriptor (48 dims) -> dim
        self._img_proj = torch.randn((48, self.dim), generator=g, dtype=torch.float32) / math.sqrt(48.0)

    def encode_images(self, frames_tchw: Tensor, batch_size: int = 64) -> Tensor:
        """Encode ``[N, 3, H, W]`` float tensors in ``[0, 1]`` -> ``[N, D]`` FP16 L2-normalized on CPU."""
        if frames_tchw.numel() == 0 or frames_tchw.shape[0] == 0:
            return torch.empty((0, self.dim), dtype=torch.float16)
        n = int(frames_tchw.shape[0])
        outs: list[Tensor] = []
        bs = max(1, int(batch_size))
        for s in range(0, n, bs):
            chunk = frames_tchw[s : s + bs].detach().float().cpu()
            pooled = F.adaptive_avg_pool2d(chunk, (4, 4)).reshape(chunk.shape[0], 48)
            # Center around 0.5 so constant frames retain discriminative RGB orientation
            feat = (pooled - 0.5) @ self._img_proj
            # Add tiny deterministic norm floor so zero tensors normalize cleanly
            feat = F.normalize(feat, dim=-1, eps=1e-6)
            outs.append(feat.to(torch.float16))
        return torch.cat(outs, dim=0).cpu()

    def encode_text(self, texts: Sequence[str], batch_size: int = 64) -> Tensor:
        """Encode strings -> ``[M, D]`` FP16 L2-normalized on CPU via hashed token bag projection."""
        del batch_size
        if not texts:
            return torch.empty((0, self.dim), dtype=torch.float16)
        outs: list[Tensor] = []
        for txt in texts:
            vec = torch.zeros(self.dim, dtype=torch.float32)
            tokens = re.findall(r"[a-z0-9]+", str(txt).lower())
            if not tokens:
                tokens = ["__empty__"]
            # Unigrams + bigrams so related questions/choices share cosine similarity
            feats = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
            for tok in feats:
                g = torch.Generator(device="cpu").manual_seed(_stable_seed("stub-periph-tok", self.seed, tok))
                vec.add_(torch.randn(self.dim, generator=g, dtype=torch.float32))
            vec = F.normalize(vec, dim=-1, eps=1e-6)
            outs.append(vec.to(torch.float16))
        return torch.stack(outs, dim=0).cpu()

    def sanity_check(self, sample_frames_tchw: Tensor) -> dict[str, Any]:
        """Verify finite unit-norm embeddings on up to 8 sample frames + 2 dummy prompts."""
        return _run_encoder_sanity_check(self, self.model_id, sample_frames_tchw)


class SigLIPPeripheralEncoder:  # pragma: no cover - requires HF weights + GPU
    """Frozen SigLIP / SigLIP 2 image/text encoder returning L2-normalized FP16 embeddings on CPU."""

    def __init__(
        self,
        model_id: str = "google/siglip-base-patch16-224",
        device: torch.device | str | None = None,
    ) -> None:
        from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

        self.model_id = str(model_id)
        self.is_siglip2 = "siglip2" in self.model_id.lower()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        try:
            self.model = AutoModel.from_pretrained(self.model_id, dtype=self.dtype)
        except TypeError:
            self.model = AutoModel.from_pretrained(self.model_id, torch_dtype=self.dtype)

        raw_max_len = getattr(getattr(self.model.config, "text_config", None), "max_position_embeddings", 64)
        self.text_max_length = int(raw_max_len) if (raw_max_len is not None and int(raw_max_len) > 0) else 64

        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_images(self, frames_tchw: Tensor, batch_size: int = 64) -> Tensor:
        """Encode ``[N, 3, H, W]`` float tensors in ``[0, 1]`` -> ``[N, D]`` FP16 L2-normalized on CPU."""
        from PIL import Image  # noqa: PLC0415

        if frames_tchw.numel() == 0 or frames_tchw.shape[0] == 0:
            dim = int(getattr(getattr(self.model, "config", None), "vision_config", None).hidden_size or 768)
            return torch.empty((0, dim), dtype=torch.float16)

        n = int(frames_tchw.shape[0])
        bs = max(1, int(batch_size))
        outs: list[Tensor] = []
        for s in range(0, n, bs):
            chunk = frames_tchw[s : s + bs].detach().float().clamp(0.0, 1.0).cpu()
            arr_u8 = chunk.mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
            pil_imgs = [Image.fromarray(arr_u8[i]) for i in range(arr_u8.shape[0])]
            inputs = self.processor(images=pil_imgs, return_tensors="pt")
            inputs = {
                k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
                for k, v in inputs.items()
            }
            raw_out = self.model.get_image_features(**inputs)
            feats = _extract_feature_tensor(raw_out).float()
            feats = F.normalize(feats, dim=-1, eps=1e-6)
            outs.append(feats.to(torch.float16).cpu())
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str], batch_size: int = 64) -> Tensor:
        """Encode text strings -> ``[M, D]`` FP16 L2-normalized on CPU."""
        if not texts:
            dim = int(getattr(getattr(self.model, "config", None), "text_config", None).hidden_size or 768)
            return torch.empty((0, dim), dtype=torch.float16)

        bs = max(1, int(batch_size))
        outs: list[Tensor] = []
        text_list = [str(t) for t in texts]
        for s in range(0, len(text_list), bs):
            chunk = preprocess_siglip_texts(text_list[s : s + bs], self.model_id)
            inputs = self.processor(
                text=chunk,
                padding="max_length",
                max_length=self.text_max_length,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            raw_out = self.model.get_text_features(**inputs)
            feats = _extract_feature_tensor(raw_out).float()
            feats = F.normalize(feats, dim=-1, eps=1e-6)
            outs.append(feats.to(torch.float16).cpu())
        return torch.cat(outs, dim=0)

    def sanity_check(self, sample_frames_tchw: Tensor) -> dict[str, Any]:
        """Verify finite unit-norm embeddings on up to 8 sample frames + 2 dummy prompts."""
        return _run_encoder_sanity_check(self, self.model_id, sample_frames_tchw)


@dataclass
class VideoPeripheralIndex:
    """Reusable sparse peripheral visual index + compact GOP index for one video."""

    video_id: str
    video_path: str
    duration_sec: float
    ingestion_mode: str
    sample_fps: float
    embeddings: Tensor  # [N, D] float16 L2-normalized on CPU
    timestamps_sec: list[float]
    requested_timestamps_sec: list[float]
    gop_index: GOPIndex
    decode_stats: DecodeStats
    encode_ms: float
    total_build_ms: float
    storage_bytes: int
    storage_mib_per_hr: float
    gap_stats: dict[str, float] = field(default_factory=dict)


def _compute_gap_stats(timestamps_sec: Sequence[float]) -> dict[str, float]:
    ts = sorted(float(t) for t in timestamps_sec)
    if len(ts) < 2:
        return {"median_gap_sec": 0.0, "p95_gap_sec": 0.0, "max_gap_sec": 0.0}
    gaps = sorted(max(0.0, ts[i + 1] - ts[i]) for i in range(len(ts) - 1))
    n = len(gaps)
    mid = n // 2
    med = gaps[mid] if (n % 2 == 1) else 0.5 * (gaps[mid - 1] + gaps[mid])
    p95_i = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "median_gap_sec": float(med),
        "p95_gap_sec": float(gaps[p95_i]),
        "max_gap_sec": float(gaps[-1]),
    }


def _sampled_target_timestamps(duration_sec: float, sample_fps: float) -> list[float]:
    fps = float(sample_fps)
    if fps <= 0.0:
        raise ValueError(f"sample_fps must be > 0, got {sample_fps}")
    step = 1.0 / fps
    dur = max(0.0, float(duration_sec))
    if dur <= 0.0:
        return [0.0]
    targets: list[float] = []
    k = 0
    while True:
        t = k * step
        if t >= dur - 1e-6:
            break
        targets.append(float(t))
        k += 1
    if not targets:
        targets.append(0.0)
    return targets


def build_video_peripheral_index(
    video_id: str,
    video_path: str | Path,
    encoder: Any,
    *,
    ingestion_mode: str = "rap_snapped",
    sample_fps: float = 0.2,
    max_side: int = 384,
    max_snap_disp_sec: float = 2.0,
    batch_size: int = 64,
    gop_index: GOPIndex | None = None,
    seek_penalty_frames: float = 12.0,
) -> VideoPeripheralIndex:
    """Build a reusable peripheral embedding + GOP random-access index for ``video_path``."""
    if ingestion_mode not in ("fixed_5s", "rap_snapped", "sequential"):
        raise ValueError(f"unsupported ingestion_mode: {ingestion_mode!r}")

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(str(path))

    if gop_index is None:
        gop_index = build_gop_index(path)
    gop_ms = float(gop_index.parse_ms)

    dur = float(gop_index.duration_sec)
    snap_extra: dict[str, float] = {}

    if ingestion_mode == "sequential":
        req_ts = _sampled_target_timestamps(dur, sample_fps)
        frames, dec_stats = decode_sequential_sampled_with_stats(path, sample_fps=sample_fps, max_side=max_side)
    elif ingestion_mode == "rap_snapped":
        raw_ts = _sampled_target_timestamps(dur, sample_fps)
        req_ts, snap_extra = snap_timestamps_to_raps(gop_index, raw_ts, max_disp_sec=max_snap_disp_sec)
        frames, dec_stats = decode_timestamps_with_stats(
            path, req_ts, max_side=max_side, gop_index=gop_index, seek_penalty_frames=seek_penalty_frames
        )
    else:  # fixed_5s
        req_ts = _sampled_target_timestamps(dur, sample_fps)
        frames, dec_stats = decode_timestamps_with_stats(
            path, req_ts, max_side=max_side, gop_index=gop_index, seek_penalty_frames=seek_penalty_frames
        )

    t_enc = time.perf_counter()
    emb = encoder.encode_images(frames, batch_size=batch_size)
    if emb.dtype != torch.float16:
        emb = emb.to(torch.float16)
    emb = emb.detach().cpu().contiguous()
    encode_ms = (time.perf_counter() - t_enc) * 1000.0

    actual_ts = [float(t) for t in dec_stats.actual_timestamps_sec]
    gap_stats = _compute_gap_stats(actual_ts)
    if snap_extra:
        gap_stats["snapped_frac"] = float(snap_extra["snapped_frac"])
        gap_stats["mean_abs_disp_sec"] = float(snap_extra["mean_abs_disp_sec"])
    else:
        gap_stats["snapped_frac"] = 0.0
        gap_stats["mean_abs_disp_sec"] = 0.0

    # Exact compact storage: FP16 embeddings + float32 timestamps + compact GOP RAP arrays
    emb_bytes = int(emb.numel() * 2)
    ts_bytes = int(len(actual_ts) * 4)
    n_raps = len(gop_index.rap_times_sec)
    rap_bytes = int(n_raps * (4 + 4 + 8))  # float32 time + int32 pkt idx + int64 byte offset
    storage_bytes = emb_bytes + ts_bytes + rap_bytes
    hours = max(dur / 3600.0, 1e-6)
    storage_mib_per_hr = float((storage_bytes / (1024.0 * 1024.0)) / hours)

    total_build_ms = float(gop_ms + dec_stats.decode_ms + encode_ms)
    return VideoPeripheralIndex(
        video_id=str(video_id),
        video_path=str(path),
        duration_sec=dur,
        ingestion_mode=ingestion_mode,
        sample_fps=float(sample_fps),
        embeddings=emb,
        timestamps_sec=actual_ts,
        requested_timestamps_sec=[float(t) for t in req_ts],
        gop_index=gop_index,
        decode_stats=dec_stats,
        encode_ms=float(encode_ms),
        total_build_ms=total_build_ms,
        storage_bytes=storage_bytes,
        storage_mib_per_hr=storage_mib_per_hr,
        gap_stats=gap_stats,
    )


@dataclass
class CandidateInterval:
    """Retrieved temporal window annotated with similarity and predicted GOP decode cost."""

    start_sec: float
    end_sec: float
    center_sec: float
    score: float
    raw_score: float
    peak_sim: float
    top3_mean_sim: float
    est_decoded_frames: int
    est_seeks: int
    est_payload_bytes: int
    norm_gop_cost: float = 0.0
    rap_aligned_shift_sec: float = 0.0


def _window_uniform_ts(lo: float, hi: float, n: int) -> list[float]:
    if n <= 0:
        return []
    span = max(0.0, float(hi) - float(lo))
    return [float(lo) + (i + 0.5) * span / float(n) for i in range(n)]


def _window_sim_score(
    ts_sorted: Sequence[float],
    sims_sorted: Sequence[float],
    lo: float,
    hi: float,
) -> tuple[float, float, float]:
    """Return ``(score, peak_sim, top3_mean_sim)`` for indexed frames inside ``[lo, hi]``."""
    i_lo = bisect_left(ts_sorted, lo - 1e-6)
    i_hi = bisect_right(ts_sorted, hi + 1e-6)
    if i_lo >= i_hi:
        # Fallback to nearest frame to window center
        mid = 0.5 * (lo + hi)
        pos = bisect_left(ts_sorted, mid)
        cand_idxs: list[int] = []
        if pos > 0:
            cand_idxs.append(pos - 1)
        if pos < len(ts_sorted):
            cand_idxs.append(pos)
        best_i = min(cand_idxs, key=lambda i: abs(ts_sorted[i] - mid))
        v = float(sims_sorted[best_i])
        return v, v, v
    in_vals = sorted(sims_sorted[i_lo:i_hi], reverse=True)
    peak = float(in_vals[0])
    top3 = in_vals[:3]
    top3_mean = float(sum(top3) / float(len(top3)))
    return 0.5 * peak + 0.5 * top3_mean, peak, top3_mean


def retrieve_candidate_intervals(
    index: VideoPeripheralIndex,
    query_emb: Tensor,
    *,
    choice_embs: Tensor | None = None,
    window_sec: float = 20.0,
    top_k: int = 5,
    min_sep_sec: float | None = None,
    cost_lambda: float = 0.0,
    n_frames_per_interval: int = 8,
    seek_penalty_frames: float = 12.0,
) -> tuple[list[CandidateInterval], dict[str, float]]:
    """Retrieve top-K NMS-distinct temporal intervals with optional GOP cost-aware re-ranking."""
    n_idx = len(index.timestamps_sec)
    if n_idx == 0 or index.embeddings.shape[0] == 0:
        return [], {
            "top1_sim": 0.0,
            "top2_sim": 0.0,
            "bg_mean_sim": 0.0,
            "bg_std_sim": 0.0,
            "sim_margin_1_2": 0.0,
            "sim_zscore_top1": 0.0,
            "n_high_sim_intervals": 0.0,
        }

    embs_f = F.normalize(index.embeddings.float().cpu(), dim=-1, eps=1e-6)
    q_f = F.normalize(query_emb.float().cpu().reshape(-1), dim=-1, eps=1e-6)

    if choice_embs is not None and choice_embs.numel() > 0:
        c_f = F.normalize(choice_embs.float().cpu(), dim=-1, eps=1e-6)
        probes = [q_f] + [F.normalize(q_f + c_f[i], dim=-1, eps=1e-6) for i in range(int(c_f.shape[0]))]
        probe_mat = torch.stack(probes, dim=0)  # [1+C, D]
        sims = (embs_f @ probe_mat.T).mean(dim=-1)  # [N]
    else:
        sims = embs_f @ q_f  # [N]

    bg_mean = float(sims.mean().item())
    bg_std = float(sims.std(unbiased=False).item()) if sims.numel() > 1 else 0.0

    # Sort (timestamp, sim) once so window scoring uses O(log N) bisect instead of O(N) scans.
    sims_raw = [float(v) for v in sims.tolist()]
    ts_raw = [float(t) for t in index.timestamps_sec]
    if all(ts_raw[i] <= ts_raw[i + 1] for i in range(len(ts_raw) - 1)):
        ts_sorted = ts_raw
        sims_sorted = sims_raw
    else:
        order = sorted(range(n_idx), key=ts_raw.__getitem__)
        ts_sorted = [ts_raw[i] for i in order]
        sims_sorted = [sims_raw[i] for i in order]

    dur = float(index.duration_sec)
    w = min(dur, max(0.0, float(window_sec))) if dur > 0.0 else float(window_sec)
    half_w = 0.5 * w
    sep = float(min_sep_sec) if min_sep_sec is not None else max(w, 15.0)
    lam = float(cost_lambda)
    raps = index.gop_index.rap_times_sec if index.gop_index is not None else []

    raw_candidates: list[dict[str, Any]] = []
    for t_c in ts_sorted:
        lo = _clamp_sec(t_c - half_w, dur)
        hi = _clamp_sec(lo + w, dur)
        if dur > 0.0 and hi - lo < w:
            lo = _clamp_sec(hi - w, dur)
        base_score, peak_s, top3_s = _window_sim_score(ts_sorted, sims_sorted, lo, hi)
        req_ts = _window_uniform_ts(lo, hi, n_frames_per_interval)
        gop_cost = estimate_access_cost(index.gop_index, req_ts, seek_penalty_frames=seek_penalty_frames)
        raw_candidates.append(
            {
                "lo": lo,
                "hi": hi,
                "center": 0.5 * (lo + hi),
                "raw_score": base_score,
                "peak_sim": peak_s,
                "top3_mean_sim": top3_s,
                "est_decoded_frames": int(gop_cost["est_decoded_frames"]),
                "est_seeks": int(gop_cost["n_seeks"]),
                "est_payload_bytes": int(gop_cost["est_payload_bytes"]),
                "shift_sec": 0.0,
            }
        )

        # When cost_lambda > 0, also check RAP-aligned shifted windows within ±4.0s (O(log R) via bisect).
        if lam > 0.0 and raps:
            seen_los = {round(lo, 3)}
            r_lo = bisect_left(raps, lo - 4.0)
            r_hi = bisect_right(raps, lo + 4.0)
            for rap_t in raps[r_lo:r_hi]:
                s_lo = _clamp_sec(rap_t, dur)
                s_hi = _clamp_sec(s_lo + w, dur)
                if dur > 0.0 and s_hi - s_lo < w:
                    s_lo = _clamp_sec(s_hi - w, dur)
                key = round(s_lo, 3)
                if key in seen_los:
                    continue
                seen_los.add(key)
                s_score, s_peak, s_top3 = _window_sim_score(ts_sorted, sims_sorted, s_lo, s_hi)
                s_req = _window_uniform_ts(s_lo, s_hi, n_frames_per_interval)
                s_cost = estimate_access_cost(index.gop_index, s_req, seek_penalty_frames=seek_penalty_frames)
                raw_candidates.append(
                    {
                        "lo": s_lo,
                        "hi": s_hi,
                        "center": 0.5 * (s_lo + s_hi),
                        "raw_score": s_score,
                        "peak_sim": s_peak,
                        "top3_mean_sim": s_top3,
                        "est_decoded_frames": int(s_cost["est_decoded_frames"]),
                        "est_seeks": int(s_cost["n_seeks"]),
                        "est_payload_bytes": int(s_cost["est_payload_bytes"]),
                        "shift_sec": float(s_lo - lo),
                    }
                )

    if lam > 0.0 and raw_candidates:
        costs = [c["est_decoded_frames"] for c in raw_candidates]
        c_min = float(min(costs))
        c_max = float(max(costs))
        denom = max(c_max - c_min, 1e-6)
        for c in raw_candidates:
            norm_c = ((float(c["est_decoded_frames"]) - c_min) / denom) if (c_max > c_min) else 0.0
            c["norm_gop_cost"] = float(norm_c)
            c["score"] = float(c["raw_score"] - lam * norm_c)
    else:
        for c in raw_candidates:
            c["norm_gop_cost"] = 0.0
            c["score"] = float(c["raw_score"])

    # Deterministic tie-breaking: higher score, higher raw_score, lower GOP cost, earlier center
    raw_candidates.sort(
        key=lambda c: (-c["score"], -c["raw_score"], c["est_decoded_frames"], c["center"])
    )

    selected: list[CandidateInterval] = []
    # Also collect all NMS-distinct candidates for n_high_sim_intervals diagnostic
    all_nms_raw: list[dict[str, Any]] = []
    for c in raw_candidates:
        if all(abs(c["center"] - kept["center"]) >= sep for kept in all_nms_raw):
            all_nms_raw.append(c)
            if len(selected) < max(0, int(top_k)):
                selected.append(
                    CandidateInterval(
                        start_sec=float(c["lo"]),
                        end_sec=float(c["hi"]),
                        center_sec=float(c["center"]),
                        score=float(c["score"]),
                        raw_score=float(c["raw_score"]),
                        peak_sim=float(c["peak_sim"]),
                        top3_mean_sim=float(c["top3_mean_sim"]),
                        est_decoded_frames=int(c["est_decoded_frames"]),
                        est_seeks=int(c["est_seeks"]),
                        est_payload_bytes=int(c["est_payload_bytes"]),
                        norm_gop_cost=float(c["norm_gop_cost"]),
                        rap_aligned_shift_sec=float(c["shift_sec"]),
                    )
                )

    top1_sim = float(selected[0].raw_score) if len(selected) >= 1 else float(sims.max().item())
    top2_sim = float(selected[1].raw_score) if len(selected) >= 2 else (
        float(sorted(sims.tolist(), reverse=True)[1]) if sims.numel() >= 2 else top1_sim
    )
    high_thr = bg_mean + 1.0 * bg_std
    n_high = sum(1 for c in all_nms_raw if c["raw_score"] >= high_thr)

    diagnostics = {
        "top1_sim": top1_sim,
        "top2_sim": top2_sim,
        "bg_mean_sim": bg_mean,
        "bg_std_sim": bg_std,
        "sim_margin_1_2": float(top1_sim - top2_sim),
        "sim_zscore_top1": float((top1_sim - bg_mean) / max(bg_std, 1e-6)),
        "n_high_sim_intervals": float(n_high),
    }
    return selected, diagnostics
