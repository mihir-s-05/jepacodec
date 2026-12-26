#!/usr/bin/env python
"""Phase 6.0 Retrieval Failure-Decomposition Diagnostic (< $2 GPU, zero Qwen, zero training).

Compares a base peripheral encoder (default: ``google/siglip-base-patch16-224``) against a
stronger encoder (default: ``google/siglip2-so400m-patch14-384``) on the EXACT same decoded
frames from a single sequential pass per video, then runs full-depth NMS ranking, zero-training
temporal/residual scoring probes, visual-twin aliasing diagnostics, and renders 4x4 contact
sheets for the recoverable failure set.

FAIL-CLOSED RULE: When ``--dry-run-stub`` is False, missing video files raise
``FileNotFoundError`` immediately before loading any models.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import statistics
import sys
import textwrap
import time
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Any, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

from jepacodec.sensors.peripheral_index import (  # noqa: E402
    SigLIPPeripheralEncoder,
    StubPeripheralEncoder,
    parse_explicit_timestamps,
)
from jepacodec.sensors.targeted_decode import (  # noqa: E402
    build_gop_index,
    decode_sequential_sampled_with_stats,
    decode_timestamps_with_stats,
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


p5a = _load_script("eval_phase5a_headroom")
p2f = p5a.p2f
expand_window = p5a.expand_window
window_uniform_timestamps = p5a.window_uniform_timestamps
_get_ref_window = p5a._get_ref_window
_ref_proximity = p5a._ref_proximity
REF_HIT_TOL_SEC = float(p5a.REF_HIT_TOL_SEC)

QUERY_MODES: tuple[str, ...] = ("question_only", "question_plus_choices")
ENCODER_KEYS: tuple[str, ...] = ("base", "strong")
PROBE_NAMES: tuple[str, ...] = (
    "single_frame",
    "pool3",
    "pool5",
    "local_resid_only",
    "local_resid_blend25",
    "local_resid_blend50",
    "distant_resid_only",
    "distant_resid_blend25",
    "distant_resid_blend50",
    "query_rel_margin50",
    "query_rel_margin100",
    "before_after_shift",
)
SUBSET_NAMES: tuple[str, ...] = (
    "All",
    "no_explicit_ts",
    "strict_short_no_ts",
    "explicit_ts",
    "recoverable_37",
)

_BEFORE_RE = re.compile(r"\b(before|prior to|earlier than|preceding)\b", re.IGNORECASE)
_AFTER_RE = re.compile(r"\b(after|following|next|afterwards)\b", re.IGNORECASE)
_ORDINAL_RE = re.compile(
    r"\b(first|second|third|fourth|fifth|last|final|beginning|end|initial|subsequent|\d+(?:st|nd|rd|th))\b",
    re.IGNORECASE,
)
_IDENTIFIER_RE = re.compile(
    r"(?:\"\s*[^\"]{2,}\s*\"|\b(?:number|no\.|#)\s*\d+\b|\b[A-Z]{2,}\b|\b\d{2,}\b)"
)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _clamp_sec(val: float, duration_sec: float) -> float:
    dur = max(0.0, float(duration_sec))
    if dur > 0.0:
        return min(dur, max(0.0, float(val)))
    return max(0.0, float(val))


def _interval_overlaps(
    lo: float, hi: float, ref_win: tuple[float, float] | None, tol_sec: float = 0.0
) -> bool:
    if ref_win is None:
        return False
    rs, re_ = ref_win
    return bool(lo <= re_ + tol_sec and hi >= rs - tol_sec)


def _interval_distance(
    lo: float, hi: float, ref_win: tuple[float, float] | None
) -> float | None:
    if ref_win is None:
        return None
    rs, re_ = ref_win
    if lo <= re_ and hi >= rs:
        return 0.0
    return float(min(abs(lo - re_), abs(rs - hi)))


def _is_strict_short(ref_win: tuple[float, float] | None) -> bool | None:
    if ref_win is None:
        return None
    return bool((ref_win[1] - ref_win[0]) <= 60.0)


def _mean_vals(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return statistics.fmean(clean) if clean else None


def _median_vals(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return statistics.median(clean) if clean else None


def _fmt(v: Any, spec: str = ".3f") -> str:
    if v is None:
        return "-"
    fv = float(v)
    if not math.isfinite(fv):
        return "inf" if fv > 0 else "-inf"
    return format(fv, spec)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _validate_manifest_videos(items: Sequence[Any], dry_run_stub: bool) -> None:
    if dry_run_stub:
        return
    missing: list[str] = []
    seen: set[str] = set()
    for it in items:
        vp = str(getattr(it, "video_path", "") or "")
        if vp in seen:
            continue
        seen.add(vp)
        if not vp or not Path(vp).exists():
            missing.append(vp or f"<empty video_path for {it.example_id}>")
    if missing:
        sample = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"Fail-closed: {len(missing)} missing video file(s) with --dry-run-stub=False: {sample}"
        )


def _load_phase5b2_tags(path_str: str) -> dict[tuple[str, str], dict[str, Any]]:
    if not path_str:
        return {}
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"--phase5b2-records not found: {path}")
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        by_key[(str(rec["example_id"]), str(rec["arm"]))] = rec
    return by_key


def _lexical_tags(question: str) -> dict[str, bool]:
    q = str(question or "")
    has_before = bool(_BEFORE_RE.search(q))
    has_after = bool(_AFTER_RE.search(q))
    return {
        "has_before": has_before,
        "has_after": has_after,
        "has_before_after": bool(has_before or has_after),
        "has_ordinal": bool(_ORDINAL_RE.search(q)),
        "has_identifier": bool(_IDENTIFIER_RE.search(q)),
    }


def _before_after_shift_sec(question: str) -> float:
    q = str(question or "")
    has_before = bool(_BEFORE_RE.search(q))
    has_after = bool(_AFTER_RE.search(q))
    if has_before and not has_after:
        return -30.0
    if has_after and not has_before:
        return 30.0
    return 0.0


def _build_encoders(args: argparse.Namespace, device: torch.device) -> tuple[Any, Any]:
    if args.dry_run_stub:
        base = StubPeripheralEncoder(
            dim=64, seed=int(args.seed), model_id=f"stub-base-d64-s{int(args.seed)}"
        )
        strong = StubPeripheralEncoder(
            dim=96, seed=int(args.seed) + 101, model_id=f"stub-strong-d96-s{int(args.seed) + 101}"
        )
        return base, strong
    base = SigLIPPeripheralEncoder(model_id=str(args.base_model_id), device=device)  # pragma: no cover
    strong = SigLIPPeripheralEncoder(model_id=str(args.strong_model_id), device=device)  # pragma: no cover
    return base, strong


def _storage_accounting(
    base_embs: Tensor,
    strong_embs: Tensor,
    n_timestamps: int,
    gop_index: Any,
    duration_sec: float,
) -> dict[str, Any]:
    ts_bytes = int(n_timestamps * 4)
    n_raps = len(gop_index.rap_times_sec)
    rap_bytes = int(n_raps * (4 + 4 + 8))
    n_pkts = len(gop_index.pkt_times_sec)
    pkt_bytes = int(n_pkts * (4 + 8))
    hours = max(float(duration_sec) / 3600.0, 1e-6)

    def _for_emb(emb: Tensor) -> dict[str, Any]:
        emb_bytes = int(emb.numel() * 2)
        compact_bytes = emb_bytes + ts_bytes + rap_bytes
        full_with_pkt_bytes = compact_bytes + pkt_bytes
        return {
            "dim": int(emb.shape[1]) if emb.ndim == 2 else 0,
            "emb_bytes": emb_bytes,
            "ts_bytes": ts_bytes,
            "rap_bytes": rap_bytes,
            "pkt_bytes": pkt_bytes,
            "compact_bytes": compact_bytes,
            "full_with_pkt_bytes": full_with_pkt_bytes,
            "compact_mib_per_hr": float((compact_bytes / (1024.0 * 1024.0)) / hours),
            "full_with_pkt_mib_per_hr": float((full_with_pkt_bytes / (1024.0 * 1024.0)) / hours),
        }

    return {
        "n_timestamps": int(n_timestamps),
        "n_raps": int(n_raps),
        "n_packets": int(n_pkts),
        "base": _for_emb(base_embs),
        "strong": _for_emb(strong_embs),
    }


# --------------------------------------------------------------------------------------
# Vectorized representation transforms & full-depth NMS ranking
# --------------------------------------------------------------------------------------


def _prepare_encoder_video_features(
    embs_fp16: Tensor,
    timestamps_sec: Sequence[float],
    *,
    distant_min_gap_sec: float,
    distant_topk: int,
    distant_temp: float,
) -> dict[str, Any]:
    """Precompute sorted embeddings, pooled/residual matrices, and distant-neighbor weights."""
    n = int(embs_fp16.shape[0])
    ts_raw = [float(t) for t in timestamps_sec]
    if n == 0:
        d = int(embs_fp16.shape[1]) if embs_fp16.ndim == 2 else 0
        empty = torch.empty((0, d), dtype=torch.float32)
        return {
            "ts": [],
            "ts_t": torch.empty((0,), dtype=torch.float32),
            "single_frame": empty,
            "pool3": empty,
            "pool5": empty,
            "local_resid_only": empty,
            "local_resid_blend25": empty,
            "local_resid_blend50": empty,
            "distant_resid_only": empty,
            "distant_resid_blend25": empty,
            "distant_resid_blend50": empty,
            "distant_weights": torch.empty((0, 0), dtype=torch.float32),
            "sim_matrix": torch.empty((0, 0), dtype=torch.float32),
            "distant_mask": torch.empty((0, 0), dtype=torch.bool),
            "has_distant_row": torch.empty((0,), dtype=torch.bool),
        }

    if len(ts_raw) != n:
        raise ValueError(f"timestamps length ({len(ts_raw)}) != embeddings rows ({n})")

    order = sorted(range(n), key=ts_raw.__getitem__)
    is_sorted = order == list(range(n))
    if is_sorted:
        ts = ts_raw
        z = F.normalize(embs_fp16.float().cpu(), dim=-1, eps=1e-6)
    else:
        ts = [ts_raw[i] for i in order]
        idx_t = torch.tensor(order, dtype=torch.long)
        z = F.normalize(embs_fp16.index_select(0, idx_t).float().cpu(), dim=-1, eps=1e-6)

    ts_t = torch.tensor(ts, dtype=torch.float32)

    def _mov_avg(mat: Tensor, win: int) -> Tensor:
        half = win // 2
        if n <= 1:
            return mat.clone()
        # Use cumsum for O(N*D) exact centered window mean with clamped boundary counts
        csum = torch.zeros((n + 1, mat.shape[1]), dtype=torch.float32)
        csum[1:] = torch.cumsum(mat, dim=0)
        idxs = torch.arange(n)
        lo = torch.clamp(idxs - half, min=0)
        hi = torch.clamp(idxs + half + 1, max=n)
        counts = (hi - lo).unsqueeze(1).float()
        return F.normalize((csum[hi] - csum[lo]) / counts, dim=-1, eps=1e-6)

    pool3 = _mov_avg(z, 3)
    pool5 = _mov_avg(z, 5)

    # Local residual: neighbors in [t-3..t+3], j != t
    csum_z = torch.zeros((n + 1, z.shape[1]), dtype=torch.float32)
    csum_z[1:] = torch.cumsum(z, dim=0)
    idxs = torch.arange(n)
    lo7 = torch.clamp(idxs - 3, min=0)
    hi7 = torch.clamp(idxs + 4, max=n)
    cnt7_excl = (hi7 - lo7 - 1).unsqueeze(1).float()
    has_local = cnt7_excl.squeeze(1) > 0
    if has_local.any():
        local_sum_excl = (csum_z[hi7] - csum_z[lo7]) - z
        local_mean = torch.where(
            has_local.unsqueeze(1),
            local_sum_excl / torch.clamp(cnt7_excl, min=1.0),
            torch.zeros_like(z),
        )
        r_raw = torch.where(has_local.unsqueeze(1), z - local_mean, z)
        r = F.normalize(r_raw, dim=-1, eps=1e-6)
    else:
        r = z.clone()

    local_resid_only = r
    local_resid_blend25 = F.normalize(z + 0.25 * r, dim=-1, eps=1e-6)
    local_resid_blend50 = F.normalize(z + 0.50 * r, dim=-1, eps=1e-6)

    # Distant visual-twin matrix and soft top-k weights
    sim_mat = z @ z.T  # [N, N]
    dt_mat = (ts_t.unsqueeze(1) - ts_t.unsqueeze(0)).abs()
    distant_mask = dt_mat > float(distant_min_gap_sec)
    has_distant_row = distant_mask.any(dim=1)

    w_mat = torch.zeros((n, n), dtype=torch.float32)
    if has_distant_row.any():
        k_eff = min(max(1, int(distant_topk)), n)
        temp = max(float(distant_temp), 1e-4)
        masked_sims = sim_mat.masked_fill(~distant_mask, -1e9)
        top_vals, top_idxs = torch.topk(masked_sims, k=k_eff, dim=-1)
        valid_top = top_vals > -1e8
        top_logits = (top_vals / temp).masked_fill(~valid_top, -1e9)
        # Only softmax valid rows; zero out rows without any distant neighbor
        row_probs = torch.softmax(top_logits, dim=-1) * valid_top.float()
        row_sums = row_probs.sum(dim=-1, keepdim=True)
        row_probs = torch.where(row_sums > 0, row_probs / torch.clamp(row_sums, min=1e-8), torch.zeros_like(row_probs))
        w_mat.scatter_(1, top_idxs, row_probs)
        c_dist = w_mat @ z
        d_raw = torch.where(has_distant_row.unsqueeze(1), z - c_dist, z)
        d = F.normalize(d_raw, dim=-1, eps=1e-6)
    else:
        d = z.clone()

    distant_resid_only = d
    distant_resid_blend25 = F.normalize(z + 0.25 * d, dim=-1, eps=1e-6)
    distant_resid_blend50 = F.normalize(z + 0.50 * d, dim=-1, eps=1e-6)

    return {
        "ts": ts,
        "ts_t": ts_t,
        "single_frame": z,
        "pool3": pool3,
        "pool5": pool5,
        "local_resid_only": local_resid_only,
        "local_resid_blend25": local_resid_blend25,
        "local_resid_blend50": local_resid_blend50,
        "distant_resid_only": distant_resid_only,
        "distant_resid_blend25": distant_resid_blend25,
        "distant_resid_blend50": distant_resid_blend50,
        "distant_weights": w_mat,
        "sim_matrix": sim_mat,
        "distant_mask": distant_mask,
        "has_distant_row": has_distant_row,
    }


def _make_query_probe_matrix(q_emb: Tensor, choice_embs: Tensor | None) -> Tensor:
    q_f = F.normalize(q_emb.float().cpu().reshape(-1), dim=-1, eps=1e-6)
    if choice_embs is not None and choice_embs.numel() > 0:
        c_f = F.normalize(choice_embs.float().cpu(), dim=-1, eps=1e-6)
        probes = [q_f] + [F.normalize(q_f + c_f[i], dim=-1, eps=1e-6) for i in range(int(c_f.shape[0]))]
        return torch.stack(probes, dim=0)  # [1+C, D]
    return q_f.unsqueeze(0)  # [1, D]


def _score_probe(feat: dict[str, Any], probe_name: str, probe_mat: Tensor) -> Tensor:
    if feat["single_frame"].shape[0] == 0:
        return torch.empty((0,), dtype=torch.float32)
    if probe_name == "before_after_shift":
        return (feat["single_frame"] @ probe_mat.T).mean(dim=-1)
    if probe_name == "query_rel_margin50":
        raw = (feat["single_frame"] @ probe_mat.T).mean(dim=-1)
        return raw - 0.50 * (feat["distant_weights"] @ raw)
    if probe_name == "query_rel_margin100":
        raw = (feat["single_frame"] @ probe_mat.T).mean(dim=-1)
        return raw - 1.00 * (feat["distant_weights"] @ raw)
    mat = feat[probe_name]
    return (mat @ probe_mat.T).mean(dim=-1)


def _window_sim_score_fast(
    ts_sorted: Sequence[float],
    sims_sorted: Sequence[float],
    lo: float,
    hi: float,
) -> tuple[float, float, float]:
    i_lo = bisect_left(ts_sorted, lo - 1e-6)
    i_hi = bisect_right(ts_sorted, hi + 1e-6)
    if i_lo >= i_hi:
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


def _full_nms_windows(
    ts_sorted: Sequence[float],
    sims_tensor: Tensor,
    duration_sec: float,
    *,
    window_sec: float,
    min_sep_sec: float,
) -> list[dict[str, float]]:
    """Score a clamped window centered at every indexed frame and run FULL-depth greedy NMS."""
    n = len(ts_sorted)
    if n == 0:
        return []
    sims_list = [float(v) for v in sims_tensor.tolist()]
    dur = float(duration_sec)
    w = min(dur, max(0.0, float(window_sec))) if dur > 0.0 else float(window_sec)
    half_w = 0.5 * w
    sep = max(0.0, float(min_sep_sec))

    raw: list[dict[str, float]] = []
    for t_c in ts_sorted:
        lo = _clamp_sec(t_c - half_w, dur)
        hi = _clamp_sec(lo + w, dur)
        if dur > 0.0 and hi - lo < w:
            lo = _clamp_sec(hi - w, dur)
        sc, pk, t3 = _window_sim_score_fast(ts_sorted, sims_list, lo, hi)
        raw.append(
            {
                "start_sec": float(lo),
                "end_sec": float(hi),
                "center_sec": float(0.5 * (lo + hi)),
                "score": float(sc),
                "peak_sim": float(pk),
                "top3_mean_sim": float(t3),
            }
        )

    raw.sort(key=lambda c: (-c["score"], c["center_sec"]))
    kept: list[dict[str, float]] = []
    for c in raw:
        if all(abs(c["center_sec"] - k["center_sec"]) >= sep for k in kept):
            kept.append(c)
    return kept


def _apply_before_after_shift(
    all_nms: list[dict[str, float]],
    shift_sec: float,
    duration_sec: float,
    window_sec: float,
    min_sep_sec: float,
) -> list[dict[str, float]]:
    if not all_nms or shift_sec == 0.0:
        return all_nms
    dur = float(duration_sec)
    w = min(dur, max(0.0, float(window_sec))) if dur > 0.0 else float(window_sec)
    half_w = 0.5 * w
    base_top = all_nms[0]
    new_center = _clamp_sec(base_top["center_sec"] + shift_sec, dur)
    lo = _clamp_sec(new_center - half_w, dur)
    hi = _clamp_sec(lo + w, dur)
    if dur > 0.0 and hi - lo < w:
        lo = _clamp_sec(hi - w, dur)
    shifted = {
        "start_sec": float(lo),
        "end_sec": float(hi),
        "center_sec": float(0.5 * (lo + hi)),
        "score": float(base_top["score"]),
        "peak_sim": float(base_top["peak_sim"]),
        "top3_mean_sim": float(base_top["top3_mean_sim"]),
        "shifted_by_sec": float(shift_sec),
    }
    sep = max(0.0, float(min_sep_sec))
    out = [shifted]
    for c in all_nms[1:]:
        if abs(c["center_sec"] - shifted["center_sec"]) >= sep:
            out.append(c)
    return out


def _evaluate_ranks(
    all_nms: Sequence[dict[str, float]],
    ts_sorted: Sequence[float],
    sims_tensor: Tensor,
    ref_win: tuple[float, float] | None,
    *,
    n_frames_per_interval: int = 8,
) -> dict[str, Any]:
    if ref_win is None or not all_nms:
        return {
            "win_rank_overlap": None,
            "win_rank_frame5s": None,
            "frame_rank_5s": None,
            "top1_dist_sec": None,
            "score_gap_top1_minus_ref": None,
            "hit1_frame5s": False,
            "hit3_frame5s": False,
            "top1_start_sec": float(all_nms[0]["start_sec"]) if all_nms else None,
            "top1_end_sec": float(all_nms[0]["end_sec"]) if all_nms else None,
        }

    rs, re_ = ref_win
    win_rank_overlap: int | None = None
    win_rank_frame5s: int | None = None
    best_ref_score: float | None = None
    for rank_i, c in enumerate(all_nms, start=1):
        ov = _interval_overlaps(c["start_sec"], c["end_sec"], ref_win, tol_sec=0.0)
        if ov:
            if win_rank_overlap is None:
                win_rank_overlap = rank_i
            if best_ref_score is None or c["score"] > best_ref_score:
                best_ref_score = float(c["score"])
        if win_rank_frame5s is None:
            pts = window_uniform_timestamps(c["start_sec"], c["end_sec"], n_frames_per_interval)
            fh, _ = _ref_proximity(pts, ref_win, tol_sec=REF_HIT_TOL_SEC)
            if fh:
                win_rank_frame5s = rank_i

    # Individual frame rank descending by similarity
    frame_rank_5s: int | None = None
    if sims_tensor.numel() > 0:
        order = torch.argsort(sims_tensor, descending=True).tolist()
        for rank_i, idx in enumerate(order, start=1):
            t = ts_sorted[idx]
            if rs - REF_HIT_TOL_SEC <= t <= re_ + REF_HIT_TOL_SEC:
                frame_rank_5s = rank_i
                break

    top1_dist = _interval_distance(all_nms[0]["start_sec"], all_nms[0]["end_sec"], ref_win)
    score_gap = (float(all_nms[0]["score"]) - best_ref_score) if best_ref_score is not None else None
    return {
        "win_rank_overlap": win_rank_overlap,
        "win_rank_frame5s": win_rank_frame5s,
        "frame_rank_5s": frame_rank_5s,
        "top1_dist_sec": float(top1_dist) if top1_dist is not None else None,
        "score_gap_top1_minus_ref": score_gap,
        "hit1_frame5s": bool(win_rank_frame5s == 1),
        "hit3_frame5s": bool(win_rank_frame5s is not None and win_rank_frame5s <= 3),
        "top1_start_sec": float(all_nms[0]["start_sec"]),
        "top1_end_sec": float(all_nms[0]["end_sec"]),
    }


def _visual_twin_diagnostics(
    feat: dict[str, Any],
    top1_win: dict[str, float] | None,
    ref_win: tuple[float, float] | None,
    *,
    distant_min_gap_sec: float,
) -> dict[str, float | None]:
    ts = feat["ts"]
    sim_mat = feat["sim_matrix"]
    n = len(ts)
    if n == 0 or ref_win is None or top1_win is None:
        return {
            "ref_vs_top1_vis_sim": None,
            "ref_max_distant_twin_sim": None,
            "ref_distant_twin_ts": None,
            "ref_vs_top1_vis_sim_pct": None,
        }

    rs, re_ = ref_win
    ref_center = 0.5 * (rs + re_)
    ref_idxs = [i for i, t in enumerate(ts) if rs - REF_HIT_TOL_SEC <= t <= re_ + REF_HIT_TOL_SEC]
    if not ref_idxs:
        ref_idxs = [min(range(n), key=lambda i: abs(ts[i] - ref_center))]

    lo1, hi1 = top1_win["start_sec"], top1_win["end_sec"]
    c1 = 0.5 * (lo1 + hi1)
    top1_idxs = [i for i, t in enumerate(ts) if lo1 - 1e-6 <= t <= hi1 + 1e-6]
    if not top1_idxs:
        top1_idxs = [min(range(n), key=lambda i: abs(ts[i] - c1))]

    # Max similarity from any ref frame to any top-1 frame
    sub_rt = sim_mat[ref_idxs][:, top1_idxs]
    ref_vs_top1 = float(sub_rt.max().item())

    # Max similarity from any ref frame to each distant frame (|ts - ref_center| > distant_min_gap_sec)
    dist_idxs = [i for i, t in enumerate(ts) if abs(t - ref_center) > float(distant_min_gap_sec)]
    if not dist_idxs:
        return {
            "ref_vs_top1_vis_sim": ref_vs_top1,
            "ref_max_distant_twin_sim": None,
            "ref_distant_twin_ts": None,
            "ref_vs_top1_vis_sim_pct": None,
        }

    ref_to_dist_max = sim_mat[ref_idxs][:, dist_idxs].max(dim=0).values  # [M_dist]
    best_rel = int(torch.argmax(ref_to_dist_max).item())
    twin_sim = float(ref_to_dist_max[best_rel].item())
    twin_ts = float(ts[dist_idxs[best_rel]])
    pct = float((ref_to_dist_max <= ref_vs_top1 + 1e-7).float().mean().item() * 100.0)
    return {
        "ref_vs_top1_vis_sim": ref_vs_top1,
        "ref_max_distant_twin_sim": twin_sim,
        "ref_distant_twin_ts": twin_ts,
        "ref_vs_top1_vis_sim_pct": pct,
    }


# --------------------------------------------------------------------------------------
# Aggregation helpers
# --------------------------------------------------------------------------------------


def _subset_match(row: dict[str, Any], subset: str) -> bool:
    if subset == "All":
        return True
    if subset == "no_explicit_ts":
        return not bool(row["has_explicit_ts"])
    if subset == "strict_short_no_ts":
        return (not bool(row["has_explicit_ts"])) and (row["strict_short_ref"] is True)
    if subset == "explicit_ts":
        return bool(row["has_explicit_ts"])
    if subset == "recoverable_37":
        return bool(row["is_recoverable_failure"])
    return False


def _rank_depth_summary(ranks: Sequence[int | None]) -> dict[str, Any]:
    n = len(ranks)
    if n == 0:
        return {
            "n": 0,
            "buckets": {"eq_1": 0, "r_2_5": 0, "r_6_20": 0, "r_21_64": 0, "gt_64": 0},
            "bucket_fracs": {"eq_1": None, "r_2_5": None, "r_6_20": None, "r_21_64": None, "gt_64": None},
            "r_1_5": 0,
            "r_1_5_frac": None,
            "unranked": 0,
            "median_rank": None,
            "mrr": None,
            "hit_at": {"1": None, "3": None, "5": None, "10": None, "20": None, "64": None},
        }

    eq_1 = r_2_5 = r_6_20 = r_21_64 = gt_64 = unranked = 0
    finite_ranks: list[float] = []
    rr_sum = 0.0
    hits = {k: 0 for k in (1, 3, 5, 10, 20, 64)}

    for r in ranks:
        if r is None:
            gt_64 += 1
            unranked += 1
            continue
        ri = int(r)
        finite_ranks.append(float(ri))
        rr_sum += 1.0 / float(ri)
        for k in hits:
            if ri <= k:
                hits[k] += 1
        if ri == 1:
            eq_1 += 1
        elif ri <= 5:
            r_2_5 += 1
        elif ri <= 20:
            r_6_20 += 1
        elif ri <= 64:
            r_21_64 += 1
        else:
            gt_64 += 1

    buckets = {
        "eq_1": eq_1,
        "r_2_5": r_2_5,
        "r_6_20": r_6_20,
        "r_21_64": r_21_64,
        "gt_64": gt_64,
    }
    bucket_fracs = {k: float(v) / float(n) for k, v in buckets.items()}
    return {
        "n": n,
        "buckets": buckets,
        "bucket_fracs": bucket_fracs,
        "r_1_5": eq_1 + r_2_5,
        "r_1_5_frac": float(eq_1 + r_2_5) / float(n),
        "unranked": unranked,
        "median_rank": float(statistics.median(finite_ranks)) if finite_ranks else None,
        "mrr": float(rr_sum / float(n)),
        "hit_at": {str(k): float(v) / float(n) for k, v in hits.items()},
    }


def _compute_shuffled_hit1(
    per_q_rows: Sequence[dict[str, Any]],
    groups_by_vid: dict[str, list[dict[str, Any]]],
    *,
    enc_key: str,
    query_mode: str,
    subset: str,
) -> float | None:
    vals: list[float] = []
    for row in per_q_rows:
        if not _subset_match(row, subset):
            continue
        ref_s = row.get("ref_start_sec")
        ref_e = row.get("ref_end_sec")
        if ref_s is None or ref_e is None:
            continue
        ref_win = (float(ref_s), float(ref_e))
        peers = [p for p in groups_by_vid[str(row["video_id"])] if str(p["example_id"]) != str(row["example_id"])]
        if not peers:
            continue
        peer_hits: list[float] = []
        for p in peers:
            res = p["probes"][enc_key][query_mode]["single_frame"]
            lo = res.get("top1_start_sec")
            hi = res.get("top1_end_sec")
            if lo is None or hi is None:
                continue
            pts = window_uniform_timestamps(float(lo), float(hi), 8)
            fh, _ = _ref_proximity(pts, ref_win, tol_sec=REF_HIT_TOL_SEC)
            peer_hits.append(1.0 if fh else 0.0)
        if peer_hits:
            vals.append(statistics.fmean(peer_hits))
    return _mean_vals(vals)


# --------------------------------------------------------------------------------------
# Step C: Contact sheet rendering
# --------------------------------------------------------------------------------------


def _load_pil_font(size: int) -> Any:
    from PIL import ImageFont  # noqa: PLC0415

    for candidate in (
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _tensor_to_pil_tile(frame_chw: Tensor, tile_w: int = 320, tile_h: int = 180) -> Any:
    from PIL import Image, ImageOps  # noqa: PLC0415

    arr = (
        frame_chw.detach()
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    img = Image.fromarray(arr)
    return ImageOps.pad(img, (tile_w, tile_h), color=(20, 20, 24))


def _render_contact_sheets(
    selected_rows: Sequence[dict[str, Any]],
    items_by_id: dict[str, Any],
    out_dir: Path,
    *,
    window_sec: float,
) -> list[str]:
    if not selected_rows:
        return []
    from PIL import Image, ImageDraw  # noqa: PLC0415

    cs_dir = out_dir / "contact_sheets"
    cs_dir.mkdir(parents=True, exist_ok=True)
    font_title = _load_pil_font(15)
    font_body = _load_pil_font(12)
    font_small = _load_pil_font(11)

    tile_w, tile_h = 320, 180
    pad = 8
    label_w = 230
    header_h = 112
    row_h = tile_h + pad
    sheet_w = label_w + 4 * tile_w + 5 * pad
    sheet_h = header_h + 4 * row_h + pad

    # Group by video so each video file is handled cleanly together
    by_vid: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, row in enumerate(selected_rows, start=1):
        by_vid.setdefault(str(row["video_id"]), []).append((idx, row))

    saved_paths: list[str] = []
    for vid, entries in by_vid.items():
        gop_cache = None
        for idx, row in entries:
            eid = str(row["example_id"])
            it = items_by_id[eid]
            vp = str(it.video_path)
            if gop_cache is None and Path(vp).exists():
                gop_cache = build_gop_index(vp)
            dur = float(row["duration_sec"])
            ref_s, ref_e = row.get("ref_start_sec"), row.get("ref_end_sec")
            ref_win = (float(ref_s), float(ref_e)) if (ref_s is not None and ref_e is not None) else None

            base_q = row["probes"]["base"]["question_only"]["single_frame"]
            strong_q = row["probes"]["strong"]["question_only"]["single_frame"]
            twin_b = row["visual_twin"]["base"]

            b_lo = float(base_q["top1_start_sec"] or 0.0)
            b_hi = float(base_q["top1_end_sec"] or min(dur, window_sec))
            s_lo = float(strong_q["top1_start_sec"] or 0.0)
            s_hi = float(strong_q["top1_end_sec"] or min(dur, window_sec))
            if ref_win is not None:
                r_lo, r_hi = expand_window(ref_win[0], ref_win[1], window_sec, dur)
            else:
                r_lo, r_hi = 0.0, min(dur, window_sec)

            twin_ts = twin_b.get("ref_distant_twin_ts")
            if twin_ts is not None:
                w_eff = min(dur, window_sec) if dur > 0 else window_sec
                t_lo = _clamp_sec(float(twin_ts) - 0.5 * w_eff, dur)
                t_hi = _clamp_sec(t_lo + w_eff, dur)
                if dur > 0 and t_hi - t_lo < w_eff:
                    t_lo = _clamp_sec(t_hi - w_eff, dur)
                twin_title = "Strongest Distant Visual Twin"
            else:
                w_eff = min(dur, window_sec) if dur > 0 else window_sec
                t_lo = _clamp_sec(0.5 * dur - 0.5 * w_eff, dur)
                t_hi = _clamp_sec(t_lo + w_eff, dur)
                twin_title = "No Distant Frame (Midpoint)"

            row_specs = [
                (
                    "B/16 Top-1 Winner",
                    b_lo,
                    b_hi,
                    [
                        f"[{b_lo:.1f}s - {b_hi:.1f}s]",
                        f"dist={_fmt(base_q.get('top1_dist_sec'), '.1f')}s  ref_rank={base_q.get('win_rank_frame5s')}",
                        f"vis_sim_to_ref={_fmt(twin_b.get('ref_vs_top1_vis_sim'), '.3f')}",
                        f"pct_vs_dist={_fmt(twin_b.get('ref_vs_top1_vis_sim_pct'), '.1f')}%",
                    ],
                ),
                (
                    "Ground-Truth Reference",
                    r_lo,
                    r_hi,
                    [
                        f"exp=[{r_lo:.1f}s - {r_hi:.1f}s]",
                        f"raw=[{_fmt(ref_s, '.1f')}s - {_fmt(ref_e, '.1f')}s]",
                        f"short={row.get('strict_short_ref')}  rec37={row.get('is_recoverable_failure')}",
                    ],
                ),
                (
                    twin_title,
                    t_lo,
                    t_hi,
                    [
                        f"[{t_lo:.1f}s - {t_hi:.1f}s]",
                        f"twin_ts={_fmt(twin_ts, '.1f')}s",
                        f"max_twin_sim={_fmt(twin_b.get('ref_max_distant_twin_sim'), '.3f')}",
                    ],
                ),
                (
                    "SO400M Top-1 Winner",
                    s_lo,
                    s_hi,
                    [
                        f"[{s_lo:.1f}s - {s_hi:.1f}s]",
                        f"dist={_fmt(strong_q.get('top1_dist_sec'), '.1f')}s  ref_rank={strong_q.get('win_rank_frame5s')}",
                        f"vis_sim_to_ref={_fmt(row['visual_twin']['strong'].get('ref_vs_top1_vis_sim'), '.3f')}",
                        f"pct_vs_dist={_fmt(row['visual_twin']['strong'].get('ref_vs_top1_vis_sim_pct'), '.1f')}%",
                    ],
                ),
            ]

            # Decode all 16 timestamps (4 rows x 4 frames) in ONE batched call per sheet
            all_req_ts: list[float] = []
            for _, lo, hi, _ in row_specs:
                all_req_ts.extend(window_uniform_timestamps(lo, hi, 4))
            frames_16, st_16 = decode_timestamps_with_stats(vp, all_req_ts, max_side=384, gop_index=gop_cache)

            canvas = Image.new("RGB", (sheet_w, sheet_h), color=(18, 20, 26))
            draw = ImageDraw.Draw(canvas)

            # Dark header
            gt_letter = chr(ord("A") + int(it.answer_idx)) if int(it.answer_idx) >= 0 else "?"
            draw.rectangle([(0, 0), (sheet_w, header_h - 4)], fill=(26, 30, 40))
            meta_line = (
                f"#{idx:02d}  {eid}  |  vid={vid} ({dur:.0f}s)  |  "
                f"cat={row.get('category', '-')}  |  task={row.get('task', '-')}  |  GT={gt_letter}"
            )
            draw.text((pad, 6), meta_line, fill=(170, 210, 255), font=font_body)

            q_wrapped = textwrap.wrap(str(it.question), width=135)[:2]
            y_cur = 26
            for q_line in q_wrapped:
                draw.text((pad, y_cur), q_line, fill=(245, 245, 245), font=font_title)
                y_cur += 19

            choice_parts = [
                f"{chr(ord('A') + ci)}) {str(ch)[:42]}" + (" *" if ci == int(it.answer_idx) else "")
                for ci, ch in enumerate(it.choices or [])
            ]
            choices_str = "   |   ".join(choice_parts)
            for c_line in textwrap.wrap(choices_str, width=165)[:2]:
                draw.text((pad, y_cur + 2), c_line, fill=(205, 215, 225), font=font_small)
                y_cur += 15

            for ri, (r_title, _lo, _hi, meta_lines) in enumerate(row_specs):
                y0 = header_h + ri * row_h
                draw.rectangle([(pad, y0), (label_w - pad, y0 + tile_h)], fill=(30, 34, 46))
                title_color = (120, 230, 150) if ri == 1 else ((255, 200, 110) if ri == 2 else (130, 195, 255))
                draw.text((pad + 8, y0 + 14), r_title, fill=title_color, font=font_body)
                ly = y0 + 40
                for ml in meta_lines:
                    draw.text((pad + 8, ly), ml, fill=(220, 224, 232), font=font_small)
                    ly += 20

                for ci in range(4):
                    fi = ri * 4 + ci
                    x0 = label_w + ci * (tile_w + pad)
                    tile = _tensor_to_pil_tile(frames_16[fi], tile_w=tile_w, tile_h=tile_h)
                    canvas.paste(tile, (x0, y0))
                    ts_lbl = f"{st_16.actual_timestamps_sec[fi]:.1f}s" if fi < len(st_16.actual_timestamps_sec) else f"{all_req_ts[fi]:.1f}s"
                    draw.rectangle([(x0 + 4, y0 + 4), (x0 + 62, y0 + 22)], fill=(0, 0, 0))
                    draw.text((x0 + 8, y0 + 6), ts_lbl, fill=(255, 255, 255), font=font_small)

            safe_eid = _SAFE_NAME_RE.sub("_", eid)[:80]
            out_path = cs_dir / f"{idx:02d}_{safe_eid}.jpg"
            canvas.save(out_path, format="JPEG", quality=85)
            saved_paths.append(str(out_path))

    return saved_paths


# --------------------------------------------------------------------------------------
# Markdown report formatter
# --------------------------------------------------------------------------------------


def format_phase6_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Phase 6.0 Retrieval Failure-Decomposition Diagnostic",
        "",
        f"- Manifest: `{meta['manifest']}` ({meta['n_items']} questions, {meta['n_videos']} videos)",
        f"- Base encoder: `{meta['base_model_id']}` | Strong encoder: `{meta['strong_model_id']}`",
        f"- Sampling: `{meta['sample_fps']} fps`, `decode_max_side={meta['decode_max_side']}`, "
        f"`window={meta['window_sec']}s`, `min_sep={meta['min_sep_sec']}s`",
        f"- Distant twin config: `min_gap={meta['distant_min_gap_sec']}s`, `topk={meta['distant_topk']}`, "
        f"`temp={meta['distant_temp']}`",
        f"- Recoverable failures tagged: `{meta['n_recoverable_37']}` | Existing hits tagged: `{meta['n_existing_hit_30']}`",
        f"- Contact sheets rendered: `{meta['n_contact_sheets']}` | Wall time: `{meta['wall_s']:.2f}s`",
        "",
        "## Sanity Checks & Storage Accounting",
        "",
        "| Encoder | Model ID | Dim | Mean Norm | Interframe Cos | Img-Txt Cos [min, max] | Compact MiB/hr | Full (+pkt) MiB/hr | med enc_ms |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for ek in ENCODER_KEYS:
        sc = summary["sanity_checks"].get(ek) or {}
        st = summary["storage"][ek]
        lines.append(
            f"| {ek} | `{sc.get('model_id', '-')}` | {sc.get('dim', '-')} | "
            f"{_fmt(sc.get('mean_norm'), '.4f')} | {_fmt(sc.get('mean_interframe_cos'))} | "
            f"[{_fmt(sc.get('img_text_cos_min'))}, {_fmt(sc.get('img_text_cos_max'))}] | "
            f"{_fmt(st.get('med_compact_mib_per_hr'), '.2f')} | {_fmt(st.get('med_full_with_pkt_mib_per_hr'), '.2f')} | "
            f"{_fmt(st.get('med_encode_ms'), '.1f')} |"
        )

    gates = summary["upgrade_gates"]
    lines += [
        "",
        f"## Astra §5 Retrieval Upgrade Gates (`{gates['eval_subset']}`, N={gates['n']})",
        "",
        f"- **ALL_GATES_PASS**: `{gates['all_pass']}`",
        "",
        "| Metric | Base (B/16) | Strong (SO400M) | Gate Threshold | Pass |",
        "|---|---:|---:|---|---|",
        f"| Hit@1 (q_only) | {_fmt(gates['base_hit1'])} | {_fmt(gates['strong_hit1'])} | >= 0.300 | `{gates['pass_hit1_30']}` |",
        f"| Hit@3 (q_only) | {_fmt(gates['base_hit3'])} | {_fmt(gates['strong_hit3'])} | >= 0.450 | `{gates['pass_hit3_45']}` |",
        f"| Strong - Base Hit@1 | - | {_fmt(gates['strong_minus_base_hit1'], '+.3f')} | >= +0.050 | `{gates['pass_delta_base_5pp']}` |",
        f"| Strong - Shuffled Hit@1 | {_fmt(gates['base_shuf_hit1'])} | {_fmt(gates['strong_shuf_hit1'])} (Δ={_fmt(gates['strong_minus_shuf_hit1'], '+.3f')}) | >= +0.120 | `{gates['pass_delta_shuf_12pp']}` |",
        f"| Compact storage MiB/hr | {_fmt(summary['storage']['base']['med_compact_mib_per_hr'], '.2f')} | {_fmt(gates['strong_compact_mib_per_hr'], '.2f')} | <= 4.00 | `{gates['pass_storage_4mib']}` |",
        "",
        "## Retrieval Depth Buckets (`single_frame`, `question_only`)",
        "",
        "| Encoder | Subset | Metric | N | =1 | 2..5 (1..5) | 6..20 | 21..64 | >64 | med Rank | MRR | Hit@1/3/5/10/20/64 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ek in ENCODER_KEYS:
        for sub in ("strict_short_no_ts", "recoverable_37", "no_explicit_ts", "All"):
            for mkey in ("win_rank_frame5s", "frame_rank_5s"):
                rd = summary["rank_depth"][ek][sub][mkey]
                if rd["n"] == 0:
                    continue
                b = rd["buckets"]
                ha = rd["hit_at"]
                hstr = f"{_fmt(ha['1'], '.2f')}/{_fmt(ha['3'], '.2f')}/{_fmt(ha['5'], '.2f')}/{_fmt(ha['10'], '.2f')}/{_fmt(ha['20'], '.2f')}/{_fmt(ha['64'], '.2f')}"
                lines.append(
                    f"| {ek} | {sub} | {mkey} | {rd['n']} | {b['eq_1']} | {b['r_2_5']} ({rd['r_1_5']}) | "
                    f"{b['r_6_20']} | {b['r_21_64']} | {b['gt_64']} | {_fmt(rd['median_rank'], '.1f')} | "
                    f"{_fmt(rd['mrr'])} | {hstr} |"
                )

    lines += [
        "",
        "## Zero-Training Representation Probes (`strict_short_no_ts`)",
        "",
        "| Encoder | Query Mode | Probe | Hit@1 | Hit@3 | Hit@5 | Hit@20 | med Rank | rec@1 /37 | rec@3 /37 | lost /30 | vids rec |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ek in ENCODER_KEYS:
        for qm in QUERY_MODES:
            for pname in PROBE_NAMES:
                pm = summary["probes"][ek][qm][pname]["strict_short_no_ts"]
                lines.append(
                    f"| {ek} | {qm} | {pname} | {_fmt(pm['hit1'])} | {_fmt(pm['hit3'])} | {_fmt(pm['hit5'])} | "
                    f"{_fmt(pm['hit20'])} | {_fmt(pm['median_rank'], '.1f')} | "
                    f"{pm['recovered_of_37']} | {pm['recovered_top3_of_37']} | "
                    f"{pm['lost_of_30_hits']} | {pm['n_videos_recovered_of_37']} |"
                )

    lines += [
        "",
        "## Visual-Twin Aliasing Summary",
        "",
        "| Encoder | Subset | N | med ref_vs_top1_sim | med max_distant_twin_sim | med top1_sim_pct | frac top1_pct >= 95% |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ek in ENCODER_KEYS:
        for sub in ("strict_short_no_ts", "recoverable_37", "All"):
            vt = summary["visual_twin_summary"][ek][sub]
            if vt["n"] == 0:
                continue
            lines.append(
                f"| {ek} | {sub} | {vt['n']} | {_fmt(vt['med_ref_vs_top1_vis_sim'])} | "
                f"{_fmt(vt['med_ref_max_distant_twin_sim'])} | {_fmt(vt['med_ref_vs_top1_vis_sim_pct'], '.1f')}% | "
                f"{_fmt(vt['frac_pct_ge_95'])} |"
            )

    rec_table = summary.get("recoverable_table", [])
    if rec_table:
        lines += [
            "",
            f"## Recoverable Failure Table ({len(rec_table)} cases)",
            "",
            "| # | example_id | video_id | ref [s] | B/16 rank (dist_s) | SO400M rank (dist_s) | B/16 fr_rank | SO400M fr_rank | B/16 twin_sim (pct) | tags |",
            "|---:|---|---|---|---|---|---:|---:|---|---|",
        ]
        for i, rr in enumerate(rec_table, start=1):
            tags = ",".join(
                k for k in ("BA", "ORD", "ID") if rr.get(f"tag_{k}")
            ) or "-"
            lines.append(
                f"| {i} | `{rr['example_id']}` | `{rr['video_id']}` | "
                f"[{_fmt(rr['ref_start_sec'], '.1f')},{_fmt(rr['ref_end_sec'], '.1f')}] | "
                f"{rr['base_win_rank']} ({_fmt(rr['base_top1_dist_sec'], '.1f')}) | "
                f"{rr['strong_win_rank']} ({_fmt(rr['strong_top1_dist_sec'], '.1f')}) | "
                f"{rr['base_frame_rank']} | {rr['strong_frame_rank']} | "
                f"{_fmt(rr['base_ref_vs_top1_sim'])} ({_fmt(rr['base_ref_vs_top1_pct'], '.0f')}%) | {tags} |"
            )

    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# CLI & main
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--phase5b2-records", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--base-model-id", type=str, default="google/siglip-base-patch16-224")
    ap.add_argument("--strong-model-id", type=str, default="google/siglip2-so400m-patch14-384")
    ap.add_argument("--sample-fps", type=float, default=0.2)
    ap.add_argument("--decode-max-side", type=int, default=768)
    ap.add_argument("--window-sec", type=float, default=20.0)
    ap.add_argument("--min-sep-sec", type=float, default=20.0)
    ap.add_argument("--distant-min-gap-sec", type=float, default=60.0)
    ap.add_argument("--distant-topk", type=int, default=5)
    ap.add_argument("--distant-temp", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--save-embeddings", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--make-contact-sheets", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dry-run-stub", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    t_wall = time.perf_counter()
    device = torch.device("cpu" if args.dry_run_stub else args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_dir = out_dir / "embeddings"
    if args.save_embeddings:
        emb_dir.mkdir(parents=True, exist_ok=True)

    items = p2f.load_manifest_items(args.manifest, force_direct=False)
    items = [it for it in items if not it.direct]
    if args.max_items and args.max_items > 0:
        items = items[: int(args.max_items)]
    if not items:
        raise SystemExit(f"no MCQ evaluation items found in {args.manifest}")

    # Fail-closed validation BEFORE loading any models!
    _validate_manifest_videos(items, bool(args.dry_run_stub))
    p5b2_by_key = _load_phase5b2_tags(str(args.phase5b2_records))
    groups = p2f.group_by_video(items)
    items_by_id = {str(it.example_id): it for it in items}

    base_enc, strong_enc = _build_encoders(args, device)
    encoders = {"base": base_enc, "strong": strong_enc}

    # ------------------------------------------------------------------
    # Step A: Single sequential decode + dual-encoder feature extraction
    # ------------------------------------------------------------------
    video_data: dict[str, dict[str, Any]] = {}
    sanity_checks: dict[str, dict[str, Any]] = {}
    storage_rows: list[dict[str, Any]] = []
    base_enc_times: list[float] = []
    strong_enc_times: list[float] = []

    for gi, grp in enumerate(groups):
        v0 = grp[0]
        vid = str(v0.video_id)
        vp = str(v0.video_path)

        gop = build_gop_index(vp)
        frames, dec_stats = decode_sequential_sampled_with_stats(
            vp, sample_fps=float(args.sample_fps), max_side=int(args.decode_max_side)
        )
        if gi == 0:
            for ek, enc in encoders.items():
                sc = enc.sanity_check(frames[:8])
                sanity_checks[ek] = sc
                print(f"[sanity {ek}] {json.dumps(sc)}", flush=True)

        _sync_if_cuda(device)
        t0_b = time.perf_counter()
        base_embs = base_enc.encode_images(frames, batch_size=int(args.batch_size)).to(torch.float16).cpu().contiguous()
        _sync_if_cuda(device)
        base_ms = (time.perf_counter() - t0_b) * 1000.0

        _sync_if_cuda(device)
        t0_s = time.perf_counter()
        strong_embs = strong_enc.encode_images(frames, batch_size=int(args.batch_size)).to(torch.float16).cpu().contiguous()
        _sync_if_cuda(device)
        strong_ms = (time.perf_counter() - t0_s) * 1000.0

        base_enc_times.append(base_ms)
        strong_enc_times.append(strong_ms)

        dur = float(gop.duration_sec or dec_stats.video_duration_sec)
        actual_ts = [float(t) for t in dec_stats.actual_timestamps_sec]
        storage_stats = _storage_accounting(base_embs, strong_embs, len(actual_ts), gop, dur)
        storage_rows.append(storage_stats)

        dec_stats_dict = {
            "decode_ms": float(dec_stats.decode_ms),
            "n_requested_frames": int(dec_stats.n_requested_frames),
            "n_unique_decoded_frames": int(dec_stats.n_unique_decoded_frames),
            "n_seeks": int(dec_stats.n_seeks),
            "n_decoded_packets": int(dec_stats.n_decoded_packets),
            "n_decoded_frames": int(dec_stats.n_decoded_frames),
            "bytes_read": int(dec_stats.bytes_read),
            "video_packet_payload_bytes": int(dec_stats.video_packet_payload_bytes),
            "max_ts_error_sec": float(dec_stats.max_ts_error_sec),
            "n_distinct_actual_frames": int(dec_stats.n_distinct_actual_frames),
            "n_fallback_frames": int(dec_stats.n_fallback_frames),
        }

        if args.save_embeddings:
            torch.save(
                {
                    "video_id": vid,
                    "duration_sec": dur,
                    "timestamps_sec": actual_ts,
                    "orig_h": int(dec_stats.orig_h),
                    "orig_w": int(dec_stats.orig_w),
                    "base_embs": base_embs,
                    "strong_embs": strong_embs,
                    "decode_stats": dec_stats_dict,
                    "base_encode_ms": float(base_ms),
                    "strong_encode_ms": float(strong_ms),
                    "storage_stats": storage_stats,
                },
                emb_dir / f"{vid}.pt",
            )

        video_data[vid] = {
            "duration_sec": dur,
            "timestamps_sec": actual_ts,
            "base_embs": base_embs,
            "strong_embs": strong_embs,
        }
        del frames
        if (gi + 1) % 5 == 0 or (gi + 1) == len(groups):
            print(
                f"[Step A {gi + 1}/{len(groups)} videos] vid={vid} n_frames={len(actual_ts)} "
                f"dec_ms={dec_stats.decode_ms:.1f} base_ms={base_ms:.1f} strong_ms={strong_ms:.1f}",
                flush=True,
            )

    # Encode all questions & choices once per encoder
    q_texts = [str(it.question) for it in items]
    flat_choices: list[str] = []
    choice_slices: list[tuple[int, int]] = []
    for it in items:
        s_i = len(flat_choices)
        flat_choices.extend(str(c) for c in (it.choices or []))
        choice_slices.append((s_i, len(flat_choices)))

    q_embs_all: dict[str, dict[str, Tensor]] = {}
    c_embs_all: dict[str, dict[str, Tensor]] = {}
    for ek, enc in encoders.items():
        qt = enc.encode_text(q_texts, batch_size=int(args.batch_size)).to(torch.float16).cpu().contiguous()
        ct = (
            enc.encode_text(flat_choices, batch_size=int(args.batch_size)).to(torch.float16).cpu().contiguous()
            if flat_choices
            else torch.empty((0, int(qt.shape[1])), dtype=torch.float16)
        )
        q_embs_all[ek] = {str(it.example_id): qt[i] for i, it in enumerate(items)}
        c_embs_all[ek] = {
            str(it.example_id): ct[choice_slices[i][0] : choice_slices[i][1]]
            for i, it in enumerate(items)
        }

    if args.save_embeddings:
        torch.save(
            {
                "example_ids": [str(it.example_id) for it in items],
                "base_model_id": getattr(base_enc, "model_id", str(args.base_model_id)),
                "strong_model_id": getattr(strong_enc, "model_id", str(args.strong_model_id)),
                "base_q_embs": q_embs_all["base"],
                "strong_q_embs": q_embs_all["strong"],
                "base_choice_embs": c_embs_all["base"],
                "strong_choice_embs": c_embs_all["strong"],
            },
            emb_dir / "queries.pt",
        )

    # ------------------------------------------------------------------
    # Step B: Full-depth retrieval ranking & zero-training probes
    # ------------------------------------------------------------------
    per_q_rows: list[dict[str, Any]] = []
    for grp in groups:
        vid = str(grp[0].video_id)
        vd = video_data[vid]
        dur = float(vd["duration_sec"])
        feats = {
            ek: _prepare_encoder_video_features(
                vd[f"{ek}_embs"],
                vd["timestamps_sec"],
                distant_min_gap_sec=float(args.distant_min_gap_sec),
                distant_topk=int(args.distant_topk),
                distant_temp=float(args.distant_temp),
            )
            for ek in ENCODER_KEYS
        }

        for it in grp:
            eid = str(it.example_id)
            meta_it = getattr(it, "metadata", None) or {}
            ref_win = _get_ref_window(it)
            has_explicit_ts = bool(parse_explicit_timestamps(it.question, dur))
            strict_short_ref = _is_strict_short(ref_win)

            is_recoverable_failure = False
            is_existing_hit_30 = False
            if p5b2_by_key:
                r_idx8 = p5b2_by_key.get((eid, "Index8"))
                r_ora20 = p5b2_by_key.get((eid, "Oracle_fixed20s"))
                if r_idx8 is not None:
                    ss_tag = r_idx8.get("strict_short_ref")
                    if ss_tag is None:
                        ss_tag = strict_short_ref
                    ht_tag = r_idx8.get("has_explicit_ts")
                    if ht_tag is None:
                        ht_tag = has_explicit_ts
                    if ss_tag is True and ht_tag is False:
                        if r_idx8.get("ref_hit_actual") is True:
                            is_existing_hit_30 = True
                        if (
                            r_idx8.get("ref_hit_actual") is False
                            and int(r_idx8.get("correct", 1)) == 0
                            and r_ora20 is not None
                            and int(r_ora20.get("correct", 0)) == 1
                        ):
                            is_recoverable_failure = True

            shift_sec = _before_after_shift_sec(it.question)
            probes_out: dict[str, dict[str, dict[str, dict[str, Any]]]] = {ek: {} for ek in ENCODER_KEYS}
            top32_nms: dict[str, list[dict[str, float]]] = {}
            vis_twin_out: dict[str, dict[str, float | None]] = {}

            for ek in ENCODER_KEYS:
                feat = feats[ek]
                ts_sorted = feat["ts"]
                for qm in QUERY_MODES:
                    ce = c_embs_all[ek][eid] if qm == "question_plus_choices" else None
                    probe_mat = _make_query_probe_matrix(q_embs_all[ek][eid], ce)
                    probes_out[ek][qm] = {}
                    single_nms_cache: list[dict[str, float]] = []
                    single_sims_cache: Tensor = torch.empty((0,), dtype=torch.float32)

                    for pname in PROBE_NAMES:
                        if pname == "before_after_shift":
                            sims_p = single_sims_cache
                            all_nms = _apply_before_after_shift(
                                single_nms_cache,
                                shift_sec,
                                dur,
                                float(args.window_sec),
                                float(args.min_sep_sec),
                            )
                        else:
                            sims_p = _score_probe(feat, pname, probe_mat)
                            all_nms = _full_nms_windows(
                                ts_sorted,
                                sims_p,
                                dur,
                                window_sec=float(args.window_sec),
                                min_sep_sec=float(args.min_sep_sec),
                            )
                            if pname == "single_frame":
                                single_nms_cache = all_nms
                                single_sims_cache = sims_p
                                if qm == "question_only":
                                    top32_nms[ek] = all_nms[:32]
                                    vis_twin_out[ek] = _visual_twin_diagnostics(
                                        feat,
                                        all_nms[0] if all_nms else None,
                                        ref_win,
                                        distant_min_gap_sec=float(args.distant_min_gap_sec),
                                    )

                        probes_out[ek][qm][pname] = _evaluate_ranks(
                            all_nms, ts_sorted, sims_p, ref_win, n_frames_per_interval=8
                        )

            per_q_rows.append(
                {
                    "example_id": eid,
                    "video_id": vid,
                    "dataset": str(it.dataset),
                    "category": str(meta_it.get("category") or meta_it.get("topic_category") or "-"),
                    "task": str(it.task),
                    "duration_sec": dur,
                    "ref_start_sec": float(ref_win[0]) if ref_win is not None else None,
                    "ref_end_sec": float(ref_win[1]) if ref_win is not None else None,
                    "strict_short_ref": strict_short_ref,
                    "has_explicit_ts": has_explicit_ts,
                    "is_recoverable_failure": is_recoverable_failure,
                    "is_existing_hit_30": is_existing_hit_30,
                    "lexical_tags": _lexical_tags(it.question),
                    "probes": probes_out,
                    "visual_twin": vis_twin_out,
                    "top32_nms_base": top32_nms["base"],
                    "top32_nms_strong": top32_nms["strong"],
                }
            )

    # Save per-question JSONL
    per_q_path = out_dir / "phase6_per_question.jsonl"
    with per_q_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in per_q_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------
    groups_by_vid: dict[str, list[dict[str, Any]]] = {}
    for row in per_q_rows:
        groups_by_vid.setdefault(str(row["video_id"]), []).append(row)

    n_rec_37 = sum(1 for r in per_q_rows if r["is_recoverable_failure"])
    n_hit_30 = sum(1 for r in per_q_rows if r["is_existing_hit_30"])

    rank_depth: dict[str, dict[str, dict[str, Any]]] = {}
    for ek in ENCODER_KEYS:
        rank_depth[ek] = {}
        for sub in SUBSET_NAMES:
            sub_rows = [r for r in per_q_rows if _subset_match(r, sub) and r["ref_start_sec"] is not None]
            rank_depth[ek][sub] = {
                "win_rank_frame5s": _rank_depth_summary(
                    [r["probes"][ek]["question_only"]["single_frame"]["win_rank_frame5s"] for r in sub_rows]
                ),
                "win_rank_overlap": _rank_depth_summary(
                    [r["probes"][ek]["question_only"]["single_frame"]["win_rank_overlap"] for r in sub_rows]
                ),
                "frame_rank_5s": _rank_depth_summary(
                    [r["probes"][ek]["question_only"]["single_frame"]["frame_rank_5s"] for r in sub_rows]
                ),
            }

    probes_summary: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for ek in ENCODER_KEYS:
        probes_summary[ek] = {}
        for qm in QUERY_MODES:
            probes_summary[ek][qm] = {}
            for pname in PROBE_NAMES:
                probes_summary[ek][qm][pname] = {}
                for sub in SUBSET_NAMES:
                    sub_rows = [r for r in per_q_rows if _subset_match(r, sub) and r["ref_start_sec"] is not None]
                    rd = _rank_depth_summary([r["probes"][ek][qm][pname]["win_rank_frame5s"] for r in sub_rows])
                    rec_rows = [
                        r
                        for r in per_q_rows
                        if r["is_recoverable_failure"]
                        and r["probes"][ek][qm][pname]["hit1_frame5s"]
                    ]
                    rec_top3_count = sum(
                        1
                        for r in per_q_rows
                        if r["is_recoverable_failure"]
                        and r["probes"][ek][qm][pname]["hit3_frame5s"]
                    )
                    lost_count = sum(
                        1
                        for r in per_q_rows
                        if r["is_existing_hit_30"]
                        and not r["probes"][ek][qm][pname]["hit1_frame5s"]
                    )
                    probes_summary[ek][qm][pname][sub] = {
                        "n": rd["n"],
                        "hit1": rd["hit_at"]["1"],
                        "hit3": rd["hit_at"]["3"],
                        "hit5": rd["hit_at"]["5"],
                        "hit10": rd["hit_at"]["10"],
                        "hit20": rd["hit_at"]["20"],
                        "hit64": rd["hit_at"]["64"],
                        "median_rank": rd["median_rank"],
                        "mrr": rd["mrr"],
                        "recovered_of_37": len(rec_rows),
                        "recovered_top3_of_37": rec_top3_count,
                        "lost_of_30_hits": lost_count,
                        "n_videos_recovered_of_37": len({str(r["video_id"]) for r in rec_rows}),
                    }

    shuffled_controls: dict[str, dict[str, dict[str, float | None]]] = {}
    for ek in ENCODER_KEYS:
        shuffled_controls[ek] = {}
        for qm in QUERY_MODES:
            shuffled_controls[ek][qm] = {
                sub: _compute_shuffled_hit1(per_q_rows, groups_by_vid, enc_key=ek, query_mode=qm, subset=sub)
                for sub in SUBSET_NAMES
            }

    storage_summary = {
        "base": {
            "med_compact_mib_per_hr": _median_vals([s["base"]["compact_mib_per_hr"] for s in storage_rows]),
            "med_full_with_pkt_mib_per_hr": _median_vals([s["base"]["full_with_pkt_mib_per_hr"] for s in storage_rows]),
            "med_encode_ms": _median_vals(base_enc_times),
        },
        "strong": {
            "med_compact_mib_per_hr": _median_vals([s["strong"]["compact_mib_per_hr"] for s in storage_rows]),
            "med_full_with_pkt_mib_per_hr": _median_vals([s["strong"]["full_with_pkt_mib_per_hr"] for s in storage_rows]),
            "med_encode_ms": _median_vals(strong_enc_times),
        },
    }

    eval_subset = "strict_short_no_ts" if rank_depth["strong"]["strict_short_no_ts"]["win_rank_frame5s"]["n"] > 0 else "All"
    b_g = probes_summary["base"]["question_only"]["single_frame"][eval_subset]
    s_g = probes_summary["strong"]["question_only"]["single_frame"][eval_subset]
    b_shuf = shuffled_controls["base"]["question_only"][eval_subset]
    s_shuf = shuffled_controls["strong"]["question_only"][eval_subset]
    s_mib = storage_summary["strong"]["med_compact_mib_per_hr"]
    s_minus_b = (s_g["hit1"] - b_g["hit1"]) if (s_g["hit1"] is not None and b_g["hit1"] is not None) else None
    s_minus_shuf = (s_g["hit1"] - s_shuf) if (s_g["hit1"] is not None and s_shuf is not None) else None

    pass_hit1 = bool(s_g["hit1"] is not None and s_g["hit1"] >= 0.30)
    pass_hit3 = bool(s_g["hit3"] is not None and s_g["hit3"] >= 0.45)
    pass_dbase = bool(s_minus_b is not None and s_minus_b >= 0.05)
    pass_dshuf = bool(s_minus_shuf is not None and s_minus_shuf >= 0.12)
    pass_stor = bool(s_mib is not None and s_mib <= 4.0)
    upgrade_gates = {
        "eval_subset": eval_subset,
        "n": s_g["n"],
        "base_hit1": b_g["hit1"],
        "base_hit3": b_g["hit3"],
        "strong_hit1": s_g["hit1"],
        "strong_hit3": s_g["hit3"],
        "base_shuf_hit1": b_shuf,
        "strong_shuf_hit1": s_shuf,
        "strong_minus_base_hit1": s_minus_b,
        "strong_minus_shuf_hit1": s_minus_shuf,
        "strong_compact_mib_per_hr": s_mib,
        "pass_hit1_30": pass_hit1,
        "pass_hit3_45": pass_hit3,
        "pass_delta_base_5pp": pass_dbase,
        "pass_delta_shuf_12pp": pass_dshuf,
        "pass_storage_4mib": pass_stor,
        "all_pass": bool(pass_hit1 and pass_hit3 and pass_dbase and pass_dshuf and pass_stor),
    }

    visual_twin_summary: dict[str, dict[str, dict[str, Any]]] = {}
    for ek in ENCODER_KEYS:
        visual_twin_summary[ek] = {}
        for sub in SUBSET_NAMES:
            sub_rows = [r for r in per_q_rows if _subset_match(r, sub) and r["ref_start_sec"] is not None]
            pcts = [
                r["visual_twin"][ek]["ref_vs_top1_vis_sim_pct"]
                for r in sub_rows
                if r["visual_twin"][ek]["ref_vs_top1_vis_sim_pct"] is not None
            ]
            visual_twin_summary[ek][sub] = {
                "n": len(sub_rows),
                "med_ref_vs_top1_vis_sim": _median_vals([r["visual_twin"][ek]["ref_vs_top1_vis_sim"] for r in sub_rows]),
                "med_ref_max_distant_twin_sim": _median_vals([r["visual_twin"][ek]["ref_max_distant_twin_sim"] for r in sub_rows]),
                "med_ref_vs_top1_vis_sim_pct": _median_vals(pcts),
                "frac_pct_ge_95": (sum(1 for p in pcts if p >= 95.0) / float(len(pcts))) if pcts else None,
            }

    rec_table: list[dict[str, Any]] = []
    for r in per_q_rows:
        if not r["is_recoverable_failure"]:
            continue
        bq = r["probes"]["base"]["question_only"]["single_frame"]
        sq = r["probes"]["strong"]["question_only"]["single_frame"]
        vt_b = r["visual_twin"]["base"]
        lt = r["lexical_tags"]
        rec_table.append(
            {
                "example_id": r["example_id"],
                "video_id": r["video_id"],
                "ref_start_sec": r["ref_start_sec"],
                "ref_end_sec": r["ref_end_sec"],
                "base_win_rank": bq["win_rank_frame5s"],
                "base_top1_dist_sec": bq["top1_dist_sec"],
                "base_frame_rank": bq["frame_rank_5s"],
                "strong_win_rank": sq["win_rank_frame5s"],
                "strong_top1_dist_sec": sq["top1_dist_sec"],
                "strong_frame_rank": sq["frame_rank_5s"],
                "base_ref_vs_top1_sim": vt_b["ref_vs_top1_vis_sim"],
                "base_ref_vs_top1_pct": vt_b["ref_vs_top1_vis_sim_pct"],
                "tag_BA": lt["has_before_after"],
                "tag_ORD": lt["has_ordinal"],
                "tag_ID": lt["has_identifier"],
            }
        )

    # ------------------------------------------------------------------
    # Step C: Contact sheets
    # ------------------------------------------------------------------
    saved_sheets: list[str] = []
    if args.make_contact_sheets:
        selected = [r for r in per_q_rows if r["is_recoverable_failure"]]
        if not selected:
            cand_pool = [
                r
                for r in per_q_rows
                if _subset_match(r, "strict_short_no_ts")
                and r["ref_start_sec"] is not None
                and not r["probes"]["base"]["question_only"]["single_frame"]["hit1_frame5s"]
            ]
            if not cand_pool:
                cand_pool = [
                    r
                    for r in per_q_rows
                    if r["ref_start_sec"] is not None
                    and not r["probes"]["base"]["question_only"]["single_frame"]["hit1_frame5s"]
                ]
            cand_pool.sort(
                key=lambda r: -(r["probes"]["base"]["question_only"]["single_frame"]["top1_dist_sec"] or 0.0)
            )
            selected = cand_pool[:10]
        if selected:
            saved_sheets = _render_contact_sheets(
                selected, items_by_id, out_dir, window_sec=float(args.window_sec)
            )

    wall_s = time.perf_counter() - t_wall
    meta = {
        "manifest": str(args.manifest),
        "phase5b2_records": str(args.phase5b2_records),
        "base_model_id": getattr(base_enc, "model_id", str(args.base_model_id)),
        "strong_model_id": getattr(strong_enc, "model_id", str(args.strong_model_id)),
        "n_items": len(items),
        "n_videos": len(groups),
        "n_recoverable_37": n_rec_37,
        "n_existing_hit_30": n_hit_30,
        "n_contact_sheets": len(saved_sheets),
        "sample_fps": float(args.sample_fps),
        "decode_max_side": int(args.decode_max_side),
        "window_sec": float(args.window_sec),
        "min_sep_sec": float(args.min_sep_sec),
        "distant_min_gap_sec": float(args.distant_min_gap_sec),
        "distant_topk": int(args.distant_topk),
        "distant_temp": float(args.distant_temp),
        "seed": int(args.seed),
        "dry_run_stub": bool(args.dry_run_stub),
        "wall_s": float(wall_s),
    }
    summary = {
        "meta": meta,
        "sanity_checks": sanity_checks,
        "storage": storage_summary,
        "upgrade_gates": upgrade_gates,
        "shuffled_controls": shuffled_controls,
        "rank_depth": rank_depth,
        "probes": probes_summary,
        "visual_twin_summary": visual_twin_summary,
        "recoverable_table": rec_table,
        "contact_sheets": saved_sheets,
    }

    (out_dir / "phase6_diag_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = format_phase6_markdown(summary, meta)
    (out_dir / "phase6_diag_summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
