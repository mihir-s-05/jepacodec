#!/usr/bin/env python
"""Phase 6.1A: Local $0 Occurrence-Graph & Controlled Reranking Probe (CPU-only).

Runs over saved Phase 6.0 dual-encoder embeddings ({video_id}.pt and queries.pt) to compute:
1. Corrected equal-window (20s) visual-twin percentiles & exact within-video shuffled-depth
   expectations across three tolerance criteria (frame_5s, strict_overlap, exact_frame_inside
   split into point_refs vs interval_refs) for single-encoder and z-score fused rankings.
2. Soft occurrence graph R(t) storage accounting (KiB/hr) and temporal context divergence
   D_ctx(t, j) over offsets {-30, -15, -5, +5, +15, +30}s.
3. Conservative gated rerankers over Top-20 candidates (ctx_dir, ordinal, ctx_distinct,
   combined) paired with mandatory mechanism-breaking REVERSED / SHUFFLED controls, evaluated
   on both SO400M_q and Fusion_qc_mixed pools with leave-one-video-out (LOVO) stability.
4. Hard pairwise & 5-way diagnostic export (phase61b_pairs.json) for Phase 6.1B.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import re
import statistics
import sys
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

_SCRIPTS = Path(__file__).resolve().parent


def _load_script(name: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


p6 = _load_script("eval_phase6_failure_decomp")
p2f = p6.p2f
expand_window = p6.expand_window
window_uniform_timestamps = p6.window_uniform_timestamps
_get_ref_window = p6._get_ref_window
_ref_proximity = p6._ref_proximity
_interval_overlaps = p6._interval_overlaps
_interval_distance = p6._interval_distance
_is_strict_short = p6._is_strict_short
_clamp_sec = p6._clamp_sec
_mean_vals = p6._mean_vals
_median_vals = p6._median_vals
_fmt = p6._fmt
_load_phase5b2_tags = p6._load_phase5b2_tags
_lexical_tags = p6._lexical_tags
_BEFORE_RE = p6._BEFORE_RE
_AFTER_RE = p6._AFTER_RE
_make_query_probe_matrix = p6._make_query_probe_matrix
_full_nms_windows = p6._full_nms_windows
_window_sim_score_fast = p6._window_sim_score_fast
parse_explicit_timestamps = p6.parse_explicit_timestamps
REF_HIT_TOL_SEC = float(p6.REF_HIT_TOL_SEC)

RANKING_NAMES: tuple[str, ...] = (
    "B16_q",
    "SO400M_q",
    "B16_qc",
    "SO400M_qc",
    "Fusion_q",
    "Fusion_qc_mixed",
    "Fusion_qc_both",
)
TOP_KS: tuple[int, ...] = (1, 3, 5, 10, 20)
TOL_CRITERIA: tuple[str, ...] = (
    "frame_5s",
    "strict_overlap",
    "exact_frame_inside",
)
POOL_NAMES: tuple[str, ...] = ("SO400M_q", "Fusion_qc_mixed")
RERANKER_NAMES: tuple[str, ...] = (
    "baseline",
    "ctx_dir_rerank",
    "ctx_dir_REVERSED",
    "ctx_dir_SHUFFLED",
    "ordinal_rerank",
    "ordinal_REVERSED",
    "ordinal_SHUFFLED",
    "ctx_distinct_rerank",
    "ctx_distinct_SHUFFLED",
    "combined_gated_rerank",
    "combined_SHUFFLED_REVERSED",
)

CTX_OFFSETS_SEC: tuple[float, ...] = (-30.0, -15.0, -5.0, 5.0, 15.0, 30.0)
CTX_WEIGHTS: tuple[float, ...] = (0.1, 0.2, 0.2, 0.2, 0.2, 0.1)

_FIRST_RE = re.compile(r"\b(first|beginning|initial)\b", re.IGNORECASE)
_LAST_RE = re.compile(r"\b(last|final)\b", re.IGNORECASE)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _z_norm_tensor(x: Tensor) -> Tensor:
    if x.numel() <= 1:
        return torch.zeros_like(x, dtype=torch.float32)
    xf = x.float()
    std = float(xf.std(unbiased=False).item())
    if std < 1e-8:
        return torch.zeros_like(xf)
    return (xf - xf.mean()) / std


def _nearest_index(ts_sorted: Sequence[float], target: float) -> int:
    n = len(ts_sorted)
    if n == 0:
        return -1
    pos = bisect_left(ts_sorted, target)
    if pos <= 0:
        return 0
    if pos >= n:
        return n - 1
    if abs(ts_sorted[pos] - target) < abs(ts_sorted[pos - 1] - target):
        return pos
    return pos - 1


def _window_hit(
    lo: float,
    hi: float,
    ref_win: tuple[float, float],
    criterion: str,
    *,
    n_frames: int = 8,
) -> bool:
    if criterion == "strict_overlap":
        return _interval_overlaps(lo, hi, ref_win, tol_sec=0.0)
    pts = window_uniform_timestamps(lo, hi, n_frames)
    if criterion == "frame_5s":
        fh, _ = _ref_proximity(pts, ref_win, tol_sec=REF_HIT_TOL_SEC)
        return bool(fh)
    if criterion == "exact_frame_inside":
        rs, re_ = ref_win
        return any(rs <= t <= re_ for t in pts)
    raise ValueError(f"Unknown tolerance criterion: {criterion!r}")


def _is_point_ref(ref_win: tuple[float, float]) -> bool:
    return (ref_win[1] - ref_win[0]) <= 1e-3


def _clamped_window(center: float, window_sec: float, duration_sec: float) -> tuple[float, float]:
    dur = float(duration_sec)
    w = min(dur, max(0.0, float(window_sec))) if dur > 0.0 else float(window_sec)
    half_w = 0.5 * w
    lo = _clamp_sec(center - half_w, dur)
    hi = _clamp_sec(lo + w, dur)
    if dur > 0.0 and hi - lo < w:
        lo = _clamp_sec(hi - w, dur)
    return float(lo), float(hi)


def _window_indices(ts_sorted: Sequence[float], lo: float, hi: float) -> list[int]:
    i_lo = bisect_left(ts_sorted, lo - 1e-6)
    i_hi = bisect_right(ts_sorted, hi + 1e-6)
    if i_lo < i_hi:
        return list(range(i_lo, i_hi))
    if ts_sorted:
        return [_nearest_index(ts_sorted, 0.5 * (lo + hi))]
    return []


def _mean_in_range(ts_sorted: Sequence[float], vals: Sequence[float], lo: float, hi: float) -> float | None:
    if not ts_sorted:
        return None
    i_lo = bisect_left(ts_sorted, lo - 1e-6)
    i_hi = bisect_right(ts_sorted, hi + 1e-6)
    if i_lo >= i_hi:
        return None
    return float(sum(vals[i_lo:i_hi]) / float(i_hi - i_lo))


def _surrounding_ctx_score(
    ts_sorted: Sequence[float],
    sims_list: Sequence[float],
    lo: float,
    hi: float,
    span_sec: float = 30.0,
) -> float:
    parts: list[float] = []
    if ts_sorted:
        a0 = bisect_left(ts_sorted, lo - span_sec - 1e-6)
        a1 = bisect_left(ts_sorted, lo - 1e-6)
        b0 = bisect_right(ts_sorted, hi + 1e-6)
        b1 = bisect_right(ts_sorted, hi + span_sec + 1e-6)
        if a0 < a1:
            parts.extend(sims_list[a0:a1])
        if b0 < b1:
            parts.extend(sims_list[b0:b1])
    if not parts:
        return float(_window_sim_score_fast(ts_sorted, sims_list, lo, hi)[0])
    return float(sum(parts) / float(len(parts)))


def _before_after_dir(question: str) -> int:
    q = str(question or "")
    hb = bool(_BEFORE_RE.search(q))
    ha = bool(_AFTER_RE.search(q))
    if hb and not ha:
        return -1
    if ha and not hb:
        return 1
    return 0


def _ordinal_dir(question: str) -> int:
    q = str(question or "")
    hf = bool(_FIRST_RE.search(q))
    hl = bool(_LAST_RE.search(q))
    if hf and not hl:
        return -1  # first / beginning -> earlier
    if hl and not hf:
        return 1  # last / final -> later
    return 0


def _load_audit_cats(path_str: str) -> dict[str, str]:
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"--audit-cat-json not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    return {}


# --------------------------------------------------------------------------------------
# Soft Occurrence Graph & Storage Accounting
# --------------------------------------------------------------------------------------


def _build_occurrence_graph(
    embs_fp16: Tensor,
    timestamps_sec: Sequence[float],
    duration_sec: float,
    *,
    distant_min_gap_sec: float,
    graph_topk: int,
    storage_stats_enc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Top-k distant visual-twin graph R(t) with mutual bits & D_ctx(t, j)."""
    ts_raw = [float(t) for t in timestamps_sec]
    n = int(embs_fp16.shape[0])
    if n == 0:
        return {
            "ts": [],
            "z": torch.empty((0, 0), dtype=torch.float32),
            "sim_matrix": torch.empty((0, 0), dtype=torch.float32),
            "neighbors": [],
            "neighbor_sims": [],
            "mutual_bits": [],
            "d_ctx": [],
            "stats": {
                "n_nodes": 0,
                "n_edges": 0,
                "graph_topk": int(graph_topk),
                "bytes_packed": 0,
                "bytes_aligned": 0,
                "graph_packed_kib_per_hr": 0.0,
                "graph_aligned_kib_per_hr": 0.0,
                "mutual_frac": None,
                "med_top1_twin_sim": None,
                "med_d_ctx": None,
                "compact_mib_per_hr": storage_stats_enc.get("compact_mib_per_hr") if storage_stats_enc else None,
                "full_with_pkt_mib_per_hr": storage_stats_enc.get("full_with_pkt_mib_per_hr") if storage_stats_enc else None,
            },
        }

    order = sorted(range(n), key=ts_raw.__getitem__)
    if order == list(range(n)):
        ts = ts_raw
        z = F.normalize(embs_fp16.float().cpu(), dim=-1, eps=1e-6)
    else:
        ts = [ts_raw[i] for i in order]
        z = F.normalize(embs_fp16.index_select(0, torch.tensor(order, dtype=torch.long)).float().cpu(), dim=-1, eps=1e-6)

    ts_t = torch.tensor(ts, dtype=torch.float32)
    sim_mat = z @ z.T
    dt_mat = (ts_t.unsqueeze(1) - ts_t.unsqueeze(0)).abs()
    distant_mask = dt_mat > float(distant_min_gap_sec)

    k_eff = min(max(1, int(graph_topk)), n)
    masked_sims = sim_mat.masked_fill(~distant_mask, -1e9)
    top_vals, top_idxs = torch.topk(masked_sims, k=k_eff, dim=-1)

    neighbors: list[list[int]] = []
    neighbor_sims: list[list[float]] = []
    neighbor_sets: list[set[int]] = []
    for i in range(n):
        row_n: list[int] = []
        row_s: list[float] = []
        for r_k in range(k_eff):
            v = float(top_vals[i, r_k].item())
            if v <= -1e8:
                continue
            j = int(top_idxs[i, r_k].item())
            row_n.append(j)
            row_s.append(v)
        neighbors.append(row_n)
        neighbor_sims.append(row_s)
        neighbor_sets.append(set(row_n))

    mutual_bits: list[list[bool]] = []
    d_ctx_rows: list[list[float]] = []
    all_d_ctx: list[float] = []
    top1_sims: list[float] = []
    n_edges = 0
    n_mutual = 0
    dur = float(duration_sec)

    for i in range(n):
        t_i = ts[i]
        row_m: list[bool] = []
        row_d: list[float] = []
        if neighbor_sims[i]:
            top1_sims.append(neighbor_sims[i][0])
        for j in neighbors[i]:
            n_edges += 1
            is_mut = i in neighbor_sets[j]
            if is_mut:
                n_mutual += 1
            row_m.append(is_mut)
            t_j = ts[j]
            w_sum = 0.0
            d_sum = 0.0
            for off, wt in zip(CTX_OFFSETS_SEC, CTX_WEIGHTS):
                ti_o = t_i + off
                tj_o = t_j + off
                if (0.0 <= ti_o <= dur) and (0.0 <= tj_o <= dur):
                    ii = _nearest_index(ts, ti_o)
                    jj = _nearest_index(ts, tj_o)
                    if ii >= 0 and jj >= 0:
                        c_ij = float(sim_mat[ii, jj].item())
                        d_sum += wt * (1.0 - c_ij)
                        w_sum += wt
            d_val = (d_sum / w_sum) if w_sum > 0.0 else 0.0
            row_d.append(float(d_val))
            all_d_ctx.append(float(d_val))
        mutual_bits.append(row_m)
        d_ctx_rows.append(row_d)

    # Storage: per edge int32 idx (4B) + float16 cos (2B) + 1 mutual bit (packed: 1 byte per <=8 edges)
    # Packed: 6 B/edge + ceil(graph_topk / 8) B/node
    # Byte-aligned: 7 B/edge (int32 + float16 + uint8)
    bit_bytes_per_node = int(math.ceil(max(1, int(graph_topk)) / 8.0))
    bytes_packed = int(n_edges * (4 + 2) + n * bit_bytes_per_node)
    bytes_aligned = int(n_edges * (4 + 2 + 1))
    hours = max(dur / 3600.0, 1e-6)

    stats = {
        "n_nodes": n,
        "n_edges": n_edges,
        "graph_topk": int(graph_topk),
        "bytes_packed": bytes_packed,
        "bytes_aligned": bytes_aligned,
        "graph_packed_kib_per_hr": float((bytes_packed / 1024.0) / hours),
        "graph_aligned_kib_per_hr": float((bytes_aligned / 1024.0) / hours),
        "mutual_frac": (float(n_mutual) / float(n_edges)) if n_edges > 0 else None,
        "med_top1_twin_sim": _median_vals(top1_sims),
        "med_d_ctx": _median_vals(all_d_ctx),
        "compact_mib_per_hr": storage_stats_enc.get("compact_mib_per_hr") if storage_stats_enc else None,
        "full_with_pkt_mib_per_hr": storage_stats_enc.get("full_with_pkt_mib_per_hr") if storage_stats_enc else None,
    }
    return {
        "ts": ts,
        "z": z,
        "sim_matrix": sim_mat,
        "neighbors": neighbors,
        "neighbor_sims": neighbor_sims,
        "mutual_bits": mutual_bits,
        "d_ctx": d_ctx_rows,
        "stats": stats,
    }


# --------------------------------------------------------------------------------------
# Equal-width 20s-window visual-twin percentile
# --------------------------------------------------------------------------------------


def _equal_window_twin_pct(
    graph: dict[str, Any],
    top1_win: dict[str, float] | None,
    ref_win: tuple[float, float] | None,
    duration_sec: float,
    *,
    window_sec: float,
    distant_min_gap_sec: float,
    peer_top1_wins: Sequence[dict[str, float] | None],
) -> dict[str, float | None]:
    ts = graph["ts"]
    sim_mat = graph["sim_matrix"]
    n = len(ts)
    if n == 0 or ref_win is None or top1_win is None:
        return {
            "ref_vs_top1_win_sim": None,
            "pct_vs_all_distant_20s": None,
            "pct_vs_peer_distant_top1": None,
            "max_all_distant_20s_sim": None,
            "n_distant_20s": 0,
            "n_peer_distant_top1": 0,
        }

    r_lo, r_hi = expand_window(ref_win[0], ref_win[1], window_sec, duration_sec)
    ref_center = 0.5 * (ref_win[0] + ref_win[1])
    ref_idxs = _window_indices(ts, r_lo, r_hi)
    # Collapse over ref_idxs ONCE -> O(1) lookup per candidate frame!
    ref_to_all = [float(v) for v in sim_mat[ref_idxs].max(dim=0).values.tolist()]

    def _win_max_sim(w_lo: float, w_hi: float) -> float:
        i_lo = bisect_left(ts, w_lo - 1e-6)
        i_hi = bisect_right(ts, w_hi + 1e-6)
        if i_lo < i_hi:
            return max(ref_to_all[i_lo:i_hi])
        return ref_to_all[_nearest_index(ts, 0.5 * (w_lo + w_hi))]

    ref_vs_top1 = _win_max_sim(top1_win["start_sec"], top1_win["end_sec"])

    # (a) ALL equal-width 20s distant windows centered at indexed frames
    all_dist_sims: list[float] = []
    for t_c in ts:
        w_lo, w_hi = _clamped_window(t_c, window_sec, duration_sec)
        w_center = 0.5 * (w_lo + w_hi)
        if abs(w_center - ref_center) <= float(distant_min_gap_sec):
            continue
        all_dist_sims.append(_win_max_sim(w_lo, w_hi))

    pct_all = (
        float(sum(1 for v in all_dist_sims if v <= ref_vs_top1 + 1e-7) / float(len(all_dist_sims)) * 100.0)
        if all_dist_sims
        else None
    )
    max_all = max(all_dist_sims) if all_dist_sims else None

    # (b) Other questions' distant Top-1 winners on the same video
    peer_dist_sims: list[float] = []
    for pw in peer_top1_wins:
        if pw is None:
            continue
        p_center = 0.5 * (pw["start_sec"] + pw["end_sec"])
        if abs(p_center - ref_center) <= float(distant_min_gap_sec):
            continue
        peer_dist_sims.append(_win_max_sim(pw["start_sec"], pw["end_sec"]))

    pct_peer = (
        float(sum(1 for v in peer_dist_sims if v <= ref_vs_top1 + 1e-7) / float(len(peer_dist_sims)) * 100.0)
        if peer_dist_sims
        else None
    )
    return {
        "ref_vs_top1_win_sim": ref_vs_top1,
        "pct_vs_all_distant_20s": pct_all,
        "pct_vs_peer_distant_top1": pct_peer,
        "max_all_distant_20s_sim": max_all,
        "n_distant_20s": len(all_dist_sims),
        "n_peer_distant_top1": len(peer_dist_sims),
    }


# --------------------------------------------------------------------------------------
# Conservative Gated Rerankers + Controls
# --------------------------------------------------------------------------------------


def _nms_dedup(cands: Sequence[dict[str, Any]], min_sep_sec: float, top_k: int) -> list[dict[str, Any]]:
    ordered = sorted(cands, key=lambda c: (-float(c["rerank_score"]), float(c["center_sec"])))
    kept: list[dict[str, Any]] = []
    sep = max(0.0, float(min_sep_sec))
    for c in ordered:
        if all(abs(float(c["center_sec"]) - float(k["center_sec"])) >= sep for k in kept):
            kept.append(c)
            if len(kept) >= top_k:
                break
    return kept


def _compute_pool_z(top20: Sequence[dict[str, Any]]) -> tuple[float, float, list[float], float]:
    scores = [float(c["score"]) for c in top20]
    if not scores:
        return 0.0, 1.0, [], float("inf")
    mu = float(sum(scores) / float(len(scores)))
    if len(scores) > 1:
        var = sum((s - mu) ** 2 for s in scores) / float(len(scores))
        sd = max(math.sqrt(var), 1e-6)
        margin_std = (scores[0] - scores[1]) / sd
    else:
        sd = 1.0
        margin_std = float("inf")
    zs = [(s - mu) / sd for s in scores]
    return mu, sd, zs, float(margin_std)


def _apply_ctx_dir_proposals(
    top20: Sequence[dict[str, Any]],
    s_sem_zs: Sequence[float],
    *,
    dir_sign: int,
    shuffled: bool,
    eid: str,
    seed: int,
    ts_sorted: Sequence[float],
    qc_sims_list: Sequence[float],
    duration_sec: float,
    window_sec: float,
) -> list[dict[str, Any]]:
    if dir_sign == 0 or not top20:
        return []
    # Standardize qc window scores on the Top-20 pool so S_sem(w_a) and S_ctx_choice(w_tgt) share z-scale
    qc_pool_vals = [
        float(_window_sim_score_fast(ts_sorted, qc_sims_list, c["start_sec"], c["end_sec"])[0])
        for c in top20
    ]
    qc_mu = float(sum(qc_pool_vals) / float(len(qc_pool_vals)))
    qc_var = sum((v - qc_mu) ** 2 for v in qc_pool_vals) / float(len(qc_pool_vals)) if len(qc_pool_vals) > 1 else 0.0
    qc_sd = max(math.sqrt(qc_var), 1e-6)

    dur = float(duration_sec)
    w_eff = min(dur, float(window_sec)) if dur > 0.0 else float(window_sec)
    half_w = 0.5 * w_eff
    proposals: list[dict[str, Any]] = []

    for ai, w_a in enumerate(top20[:10]):
        if shuffled:
            rng = random.Random(f"{seed}|ctx_dir_shuf|{eid}|{ai}")
            lo_c = half_w
            hi_c = max(half_w, dur - half_w)
            cand_c = rng.uniform(lo_c, hi_c) if hi_c > lo_c else 0.5 * dur
            for _ in range(8):
                if abs(cand_c - float(w_a["center_sec"])) > 20.0 or hi_c - lo_c <= 25.0:
                    break
                cand_c = rng.uniform(lo_c, hi_c)
            tgt_lo, tgt_hi = _clamped_window(cand_c, window_sec, dur)
        elif dir_sign < 0:  # before: [w_a.lo - 25, w_a.lo - 5]
            raw_hi = float(w_a["start_sec"]) - 5.0
            if raw_hi <= 1.0:
                continue
            tgt_lo = _clamp_sec(float(w_a["start_sec"]) - 25.0, dur)
            tgt_hi = _clamp_sec(raw_hi, dur)
            if tgt_hi - tgt_lo < 2.0:
                continue
        else:  # after: [w_a.hi + 5, w_a.hi + 25]
            raw_lo = float(w_a["end_sec"]) + 5.0
            if raw_lo >= dur - 1.0:
                continue
            tgt_lo = _clamp_sec(raw_lo, dur)
            tgt_hi = _clamp_sec(float(w_a["end_sec"]) + 25.0, dur)
            if tgt_hi - tgt_lo < 2.0:
                continue

        qc_raw = float(_window_sim_score_fast(ts_sorted, qc_sims_list, tgt_lo, tgt_hi)[0])
        qc_z = (qc_raw - qc_mu) / qc_sd
        sc_prop = 0.5 * float(s_sem_zs[ai]) + 0.5 * float(qc_z)
        proposals.append(
            {
                "start_sec": float(tgt_lo),
                "end_sec": float(tgt_hi),
                "center_sec": float(0.5 * (tgt_lo + tgt_hi)),
                "score": float(w_a["score"]),
                "rerank_score": float(sc_prop),
                "source": "ctx_dir_proposal",
            }
        )
    return proposals


def _ordinal_bonuses(
    top20: Sequence[dict[str, Any]],
    s_sem_zs: Sequence[float],
    *,
    ord_dir: int,
    shuffled: bool,
    eid: str,
    seed: int,
    duration_sec: float,
) -> list[float]:
    n = len(top20)
    if ord_dir == 0 or n == 0:
        return [0.0] * n
    top_z = s_sem_zs[0]
    dur = max(float(duration_sec), 1e-6)
    centers = [float(c["center_sec"]) for c in top20]
    if shuffled:
        rng = random.Random(f"{seed}|ordinal_shuf|{eid}")
        centers = list(centers)
        rng.shuffle(centers)
    bonuses: list[float] = []
    for i in range(n):
        if s_sem_zs[i] < top_z - 0.75:
            bonuses.append(0.0)
            continue
        pos = max(0.0, min(1.0, centers[i] / dur))
        if ord_dir < 0:  # first / beginning
            bonuses.append(0.35 * (1.0 - pos))
        else:  # last / final
            bonuses.append(0.35 * pos)
    return bonuses


def _ctx_distinct_bonuses(
    top20: Sequence[dict[str, Any]],
    margin_std: float,
    *,
    graph: dict[str, Any],
    ts_sorted: Sequence[float],
    base_sims_list: Sequence[float],
    shuffled: bool,
    eid: str,
    seed: int,
) -> list[float]:
    n = len(top20)
    if n == 0 or not ts_sorted or margin_std >= 0.5:
        return [0.0] * n
    n_nodes = len(ts_sorted)
    neighbors = graph["neighbors"]
    neighbor_sims = graph["neighbor_sims"]

    raw_deltas: list[float | None] = []
    max_twins: list[float] = []
    for wi, w in enumerate(top20):
        idx_w = _nearest_index(ts_sorted, float(w["center_sec"]))
        if idx_w < 0 or not neighbors[idx_w]:
            raw_deltas.append(None)
            max_twins.append(-1.0)
            continue
        max_twins.append(float(neighbor_sims[idx_w][0]))
        s_ctx_w = _surrounding_ctx_score(ts_sorted, base_sims_list, w["start_sec"], w["end_sec"], span_sec=30.0)
        if shuffled:
            rng = random.Random(f"{seed}|ctx_dist_shuf|{eid}|{wi}")
            j_list = [rng.randrange(n_nodes) for _ in neighbors[idx_w]]
        else:
            j_list = neighbors[idx_w]
        twin_ctxs: list[float] = []
        for j in j_list:
            tj = ts_sorted[j]
            twin_ctxs.append(
                _surrounding_ctx_score(ts_sorted, base_sims_list, tj - 10.0, tj + 10.0, span_sec=30.0)
            )
        twin_mean = float(sum(twin_ctxs) / float(len(twin_ctxs))) if twin_ctxs else s_ctx_w
        raw_deltas.append(float(s_ctx_w - twin_mean))

    valid_d = [d for d in raw_deltas if d is not None]
    if not valid_d:
        return [0.0] * n
    d_mu = float(sum(valid_d) / float(len(valid_d)))
    d_var = sum((d - d_mu) ** 2 for d in valid_d) / float(len(valid_d)) if len(valid_d) > 1 else 0.0
    d_sd = max(math.sqrt(d_var), 1e-6)

    bonuses: list[float] = []
    for i in range(n):
        d_i = raw_deltas[i]
        if d_i is None or max_twins[i] < 0.80:
            bonuses.append(0.0)
        else:
            bonuses.append(0.25 * ((d_i - d_mu) / d_sd))
    return bonuses


def _run_rerankers_for_query(
    top20: Sequence[dict[str, float]],
    *,
    question: str,
    eid: str,
    seed: int,
    graph_strong: dict[str, Any],
    ts_sorted: Sequence[float],
    base_sims_list: Sequence[float],
    qc_sims_list: Sequence[float],
    duration_sec: float,
    window_sec: float,
    min_sep_sec: float,
    top_k_pool: int,
) -> dict[str, list[dict[str, Any]]]:
    _, _, s_sem_zs, margin_std = _compute_pool_z(top20)
    ba_dir = _before_after_dir(question)
    ord_dir = _ordinal_dir(question)

    def _base_entries(extra_bonuses: Sequence[float] | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, c in enumerate(top20):
            b = float(extra_bonuses[i]) if extra_bonuses is not None else 0.0
            out.append(
                {
                    "start_sec": float(c["start_sec"]),
                    "end_sec": float(c["end_sec"]),
                    "center_sec": float(c["center_sec"]),
                    "score": float(c["score"]),
                    "rerank_score": float(s_sem_zs[i] + b),
                    "source": "base",
                }
            )
        return out

    results: dict[str, list[dict[str, Any]]] = {}
    results["baseline"] = _base_entries()

    # ctx_dir family
    props_ctx = _apply_ctx_dir_proposals(
        top20, s_sem_zs, dir_sign=ba_dir, shuffled=False, eid=eid, seed=seed,
        ts_sorted=ts_sorted, qc_sims_list=qc_sims_list, duration_sec=duration_sec, window_sec=window_sec,
    )
    props_ctx_rev = _apply_ctx_dir_proposals(
        top20, s_sem_zs, dir_sign=-ba_dir, shuffled=False, eid=eid, seed=seed,
        ts_sorted=ts_sorted, qc_sims_list=qc_sims_list, duration_sec=duration_sec, window_sec=window_sec,
    )
    props_ctx_shuf = _apply_ctx_dir_proposals(
        top20, s_sem_zs, dir_sign=ba_dir, shuffled=True, eid=eid, seed=seed,
        ts_sorted=ts_sorted, qc_sims_list=qc_sims_list, duration_sec=duration_sec, window_sec=window_sec,
    )
    results["ctx_dir_rerank"] = _nms_dedup(_base_entries() + props_ctx, min_sep_sec, top_k_pool) if props_ctx else _base_entries()
    results["ctx_dir_REVERSED"] = _nms_dedup(_base_entries() + props_ctx_rev, min_sep_sec, top_k_pool) if props_ctx_rev else _base_entries()
    results["ctx_dir_SHUFFLED"] = _nms_dedup(_base_entries() + props_ctx_shuf, min_sep_sec, top_k_pool) if props_ctx_shuf else _base_entries()

    # ordinal family
    b_ord = _ordinal_bonuses(top20, s_sem_zs, ord_dir=ord_dir, shuffled=False, eid=eid, seed=seed, duration_sec=duration_sec)
    b_ord_rev = _ordinal_bonuses(top20, s_sem_zs, ord_dir=-ord_dir, shuffled=False, eid=eid, seed=seed, duration_sec=duration_sec)
    b_ord_shuf = _ordinal_bonuses(top20, s_sem_zs, ord_dir=ord_dir, shuffled=True, eid=eid, seed=seed, duration_sec=duration_sec)
    results["ordinal_rerank"] = sorted(_base_entries(b_ord), key=lambda c: (-c["rerank_score"], c["center_sec"]))
    results["ordinal_REVERSED"] = sorted(_base_entries(b_ord_rev), key=lambda c: (-c["rerank_score"], c["center_sec"]))
    results["ordinal_SHUFFLED"] = sorted(_base_entries(b_ord_shuf), key=lambda c: (-c["rerank_score"], c["center_sec"]))

    # ctx_distinct family
    b_cd = _ctx_distinct_bonuses(
        top20, margin_std, graph=graph_strong, ts_sorted=ts_sorted,
        base_sims_list=base_sims_list, shuffled=False, eid=eid, seed=seed,
    )
    b_cd_shuf = _ctx_distinct_bonuses(
        top20, margin_std, graph=graph_strong, ts_sorted=ts_sorted,
        base_sims_list=base_sims_list, shuffled=True, eid=eid, seed=seed,
    )
    results["ctx_distinct_rerank"] = sorted(_base_entries(b_cd), key=lambda c: (-c["rerank_score"], c["center_sec"]))
    results["ctx_distinct_SHUFFLED"] = sorted(_base_entries(b_cd_shuf), key=lambda c: (-c["rerank_score"], c["center_sec"]))

    # combined family
    b_comb = [b_ord[i] + b_cd[i] for i in range(len(top20))]
    b_comb_ctrl = [b_ord_rev[i] + b_cd_shuf[i] for i in range(len(top20))]
    results["combined_gated_rerank"] = _nms_dedup(_base_entries(b_comb) + props_ctx, min_sep_sec, top_k_pool)
    results["combined_SHUFFLED_REVERSED"] = _nms_dedup(_base_entries(b_comb_ctrl) + props_ctx_rev, min_sep_sec, top_k_pool)
    return results


# --------------------------------------------------------------------------------------
# Metrics & Reporting
# --------------------------------------------------------------------------------------


def _eval_depth_and_shuffled(
    records: Sequence[dict[str, Any]],
    groups_by_vid: dict[str, list[dict[str, Any]]],
    *,
    ranking_name: str,
    criterion: str,
    subset_filter: str,
) -> dict[str, Any]:
    sub = [
        r for r in records
        if r["ref_win"] is not None
        and (
            subset_filter == "All"
            or (subset_filter == "strict_short_no_ts" and r["is_strict_short_no_ts"])
            or (subset_filter == "recoverable_37" and r["is_recoverable_37"])
            or (subset_filter == "point_refs" and r["is_strict_short_no_ts"] and _is_point_ref(r["ref_win"]))
            or (subset_filter == "interval_refs" and r["is_strict_short_no_ts"] and not _is_point_ref(r["ref_win"]))
        )
    ]
    n = len(sub)
    out: dict[str, Any] = {"n": n, "top_k": {}}
    if n == 0:
        for k in TOP_KS:
            out["top_k"][str(k)] = {
                "hits": 0,
                "hit_rate": None,
                "shuf_rate": None,
                "excess_rate": None,
                "excess_hits": None,
                "n_with_peers": 0,
            }
        return out

    for k in TOP_KS:
        hits = 0
        shuf_vals: list[float] = []
        for r in sub:
            ref_win = r["ref_win"]
            cands = r["rankings"][ranking_name][:k]
            if any(_window_hit(c["start_sec"], c["end_sec"], ref_win, criterion) for c in cands):
                hits += 1
            peers = [p for p in groups_by_vid[r["video_id"]] if p["example_id"] != r["example_id"]]
            if peers:
                p_hits = [
                    1.0
                    if any(_window_hit(c["start_sec"], c["end_sec"], ref_win, criterion) for c in p["rankings"][ranking_name][:k])
                    else 0.0
                    for p in peers
                ]
                shuf_vals.append(statistics.fmean(p_hits))
        hit_rate = float(hits) / float(n)
        shuf_rate = statistics.fmean(shuf_vals) if shuf_vals else None
        excess_rate = (hit_rate - shuf_rate) if shuf_rate is not None else None
        excess_hits = (excess_rate * float(n)) if excess_rate is not None else None
        out["top_k"][str(k)] = {
            "hits": hits,
            "hit_rate": hit_rate,
            "shuf_rate": shuf_rate,
            "excess_rate": excess_rate,
            "excess_hits": excess_hits,
            "n_with_peers": len(shuf_vals),
        }
    return out


def _eval_reranker_table(
    records: Sequence[dict[str, Any]],
    *,
    pool_name: str,
) -> dict[str, dict[str, Any]]:
    sub123 = [r for r in records if r["is_strict_short_no_ts"] and r["ref_win"] is not None]
    sub_rec = [r for r in records if r["is_recoverable_37"] and r["ref_win"] is not None]
    n123 = len(sub123)

    base_hit1_map = {
        r["example_id"]: bool(
            r["reranked"][pool_name]["baseline"]
            and _window_hit(
                r["reranked"][pool_name]["baseline"][0]["start_sec"],
                r["reranked"][pool_name]["baseline"][0]["end_sec"],
                r["ref_win"],
                "frame_5s",
            )
        )
        for r in sub123
    }
    base_hits_total = sum(1 for v in base_hit1_map.values() if v)
    vids_all = sorted({r["video_id"] for r in sub123})

    out: dict[str, dict[str, Any]] = {}
    for rn in RERANKER_NAMES:
        h1 = h3 = h5 = 0
        gained = lost = retained = 0
        by_vid_delta: dict[str, int] = {v: 0 for v in vids_all}
        for r in sub123:
            cands = r["reranked"][pool_name][rn]
            rw = r["ref_win"]
            is_h1 = bool(cands and _window_hit(cands[0]["start_sec"], cands[0]["end_sec"], rw, "frame_5s"))
            is_h3 = any(_window_hit(c["start_sec"], c["end_sec"], rw, "frame_5s") for c in cands[:3])
            is_h5 = any(_window_hit(c["start_sec"], c["end_sec"], rw, "frame_5s") for c in cands[:5])
            if is_h1:
                h1 += 1
            if is_h3:
                h3 += 1
            if is_h5:
                h5 += 1
            b_h1 = base_hit1_map[r["example_id"]]
            if is_h1 and not b_h1:
                gained += 1
                by_vid_delta[r["video_id"]] += 1
            elif b_h1 and not is_h1:
                lost += 1
                by_vid_delta[r["video_id"]] -= 1
            elif b_h1 and is_h1:
                retained += 1

        rec_of_37 = sum(
            1
            for r in sub_rec
            if r["reranked"][pool_name][rn]
            and _window_hit(
                r["reranked"][pool_name][rn][0]["start_sec"],
                r["reranked"][pool_name][rn][0]["end_sec"],
                r["ref_win"],
                "frame_5s",
            )
        )
        net = gained - lost
        vids_imp = sum(1 for d in by_vid_delta.values() if d > 0)
        vids_wor = sum(1 for d in by_vid_delta.values() if d < 0)

        lovo_nets = [net - by_vid_delta[v] for v in vids_all] if vids_all else []
        out[rn] = {
            "n_123": n123,
            "n_rec37": len(sub_rec),
            "hit1_count": h1,
            "hit1": (float(h1) / float(n123)) if n123 else None,
            "hit3": (float(h3) / float(n123)) if n123 else None,
            "hit5": (float(h5) / float(n123)) if n123 else None,
            "gained_vs_base": gained,
            "lost_vs_base": lost,
            "net_vs_base": net,
            "retention_frac": (float(retained) / float(base_hits_total)) if base_hits_total > 0 else 1.0,
            "recovered_of_37": rec_of_37,
            "n_videos_improved": vids_imp,
            "n_videos_worsened": vids_wor,
            "lovo_min_net": min(lovo_nets) if lovo_nets else 0,
            "lovo_max_net": max(lovo_nets) if lovo_nets else 0,
            "lovo_n_positive_folds": sum(1 for x in lovo_nets if x > 0),
            "lovo_total_folds": len(lovo_nets),
            "per_video_delta": {v: by_vid_delta[v] for v in vids_all if by_vid_delta[v] != 0},
        }
    return out


def _go_nogo_check(pool_table: dict[str, dict[str, Any]]) -> dict[str, Any]:
    real_vs_ctrls = [
        ("ctx_dir_rerank", ("ctx_dir_REVERSED", "ctx_dir_SHUFFLED")),
        ("ordinal_rerank", ("ordinal_REVERSED", "ordinal_SHUFFLED")),
        ("ctx_distinct_rerank", ("ctx_distinct_SHUFFLED",)),
        ("combined_gated_rerank", ("combined_SHUFFLED_REVERSED",)),
    ]
    checks: dict[str, Any] = {}
    any_pass = False
    for rname, ctrls in real_vs_ctrls:
        rm = pool_table[rname]
        ctrl_nets = {c: int(pool_table[c]["net_vs_base"]) for c in ctrls}
        max_ctrl = max(ctrl_nets.values()) if ctrl_nets else 0
        net = int(rm["net_vs_base"])
        pass_gain = net >= 5
        pass_lovo = int(rm["lovo_min_net"]) >= 1 and int(rm["n_videos_improved"]) >= 2
        pass_ctrl = (net > max_ctrl) and (max_ctrl <= max(0, net - 3))
        ok = bool(pass_gain and pass_lovo and pass_ctrl)
        if ok:
            any_pass = True
        checks[rname] = {
            "net_vs_base": net,
            "lovo_min_net": int(rm["lovo_min_net"]),
            "n_videos_improved": int(rm["n_videos_improved"]),
            "control_nets": ctrl_nets,
            "pass_gain_ge_5": pass_gain,
            "pass_multi_video_lovo": pass_lovo,
            "pass_beats_controls": pass_ctrl,
            "go": ok,
        }
    return {"any_go": any_pass, "by_reranker": checks}


def _format_markdown(summary: dict[str, Any]) -> str:
    meta = summary["meta"]
    lines = [
        "# Phase 6.1A: Local $0 Occurrence-Graph & Controlled Reranking Probe",
        "",
        f"- Manifest: `{meta['manifest']}` ({meta['n_items']} items, {meta['n_videos']} videos)",
        f"- Embeddings: `{meta['embeddings_dir']}`",
        f"- `strict_short_no_ts`: `{meta['n_strict_short_no_ts']}` | `recoverable_37`: `{meta['n_recoverable_37']}` | `existing_hit_30`: `{meta['n_existing_hit_30']}`",
        f"- Window: `{meta['window_sec']}s`, `min_sep={meta['min_sep_sec']}s`, `distant_gap={meta['distant_min_gap_sec']}s`, `graph_topk={meta['graph_topk']}`, `top_k_pool={meta['top_k_pool']}`",
        f"- Exported pairs for 6.1B: `{meta['n_pairs_exported']}` | Wall time: `{meta['wall_s']:.2f}s`",
        "",
        "## 1. Corrected Depth & Within-Video Shuffled Expectation (`strict_short_no_ts`, `frame_5s`)",
        "",
        "| Ranking | N | H@1 (shuf / Δ) | H@3 (shuf / Δ) | H@5 (shuf / Δ) | H@10 (shuf / Δ) | H@20 (shuf / Δ) |",
        "|---|---:|---|---|---|---|---|",
    ]
    for rn in RANKING_NAMES:
        d = summary["depth_audit"]["strict_short_no_ts"]["frame_5s"][rn]
        cells = []
        for k in TOP_KS:
            tk = d["top_k"][str(k)]
            cells.append(f"{_fmt(tk['hit_rate'])} ({_fmt(tk['shuf_rate'])} / {_fmt(tk['excess_rate'], '+.3f')})")
        lines.append(f"| {rn} | {d['n']} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Tolerance Comparison at Top-1 / Top-5 (`strict_short_no_ts`, including `exact_frame_inside` point vs interval)",
        "",
        "| Ranking | `frame_5s` H@1 / H@5 | `strict_overlap` H@1 / H@5 | `exact_inside` (ALL) H@1 | `exact_inside` (point) H@1 | `exact_inside` (interval) H@1 |",
        "|---|---|---|---|---|---|",
    ]
    for rn in RANKING_NAMES:
        f5 = summary["depth_audit"]["strict_short_no_ts"]["frame_5s"][rn]["top_k"]
        so = summary["depth_audit"]["strict_short_no_ts"]["strict_overlap"][rn]["top_k"]
        ex_a = summary["depth_audit"]["strict_short_no_ts"]["exact_frame_inside"][rn]["top_k"]
        ex_p = summary["depth_audit"]["point_refs"]["exact_frame_inside"][rn]["top_k"]
        ex_i = summary["depth_audit"]["interval_refs"]["exact_frame_inside"][rn]["top_k"]
        lines.append(
            f"| {rn} | {_fmt(f5['1']['hit_rate'])} / {_fmt(f5['5']['hit_rate'])} | "
            f"{_fmt(so['1']['hit_rate'])} / {_fmt(so['5']['hit_rate'])} | "
            f"{_fmt(ex_a['1']['hit_rate'])} (n={summary['depth_audit']['strict_short_no_ts']['exact_frame_inside'][rn]['n']}) | "
            f"{_fmt(ex_p['1']['hit_rate'])} (n={summary['depth_audit']['point_refs']['exact_frame_inside'][rn]['n']}) | "
            f"{_fmt(ex_i['1']['hit_rate'])} (n={summary['depth_audit']['interval_refs']['exact_frame_inside'][rn]['n']}) |"
        )

    lines += [
        "",
        "### Equal-Width 20s-Window Visual-Twin Percentile",
        "",
        "| Encoder | Subset | N | med ref_vs_top1_sim | med pct vs ALL dist 20s | frac >= 95% | med pct vs peer dist Top-1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ek in ("base", "strong"):
        for sub in ("strict_short_no_ts", "recoverable_37"):
            vt = summary["equal_window_twin_pct"][ek][sub]
            lines.append(
                f"| {ek} | {sub} | {vt['n']} | {_fmt(vt['med_ref_vs_top1_win_sim'])} | "
                f"{_fmt(vt['med_pct_vs_all_distant_20s'], '.1f')}% | {_fmt(vt['frac_all_pct_ge_95'])} | "
                f"{_fmt(vt['med_pct_vs_peer_distant_top1'], '.1f')}% |"
            )

    lines += [
        "",
        "## 2. Soft Occurrence Graph Storage Accounting (Median per Video)",
        "",
        "| Encoder | Compact (MiB/hr) | Full+pkt (MiB/hr) | Graph packed (KiB/hr) | Graph aligned (KiB/hr) | Mutual frac | med Top-1 twin cos | med D_ctx |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ek in ("base", "strong"):
        gs = summary["graph_storage"][ek]
        lines.append(
            f"| {ek} | {_fmt(gs['med_compact_mib_per_hr'], '.2f')} | {_fmt(gs['med_full_with_pkt_mib_per_hr'], '.2f')} | "
            f"{_fmt(gs['med_graph_packed_kib_per_hr'], '.2f')} | {_fmt(gs['med_graph_aligned_kib_per_hr'], '.2f')} | "
            f"{_fmt(gs['med_mutual_frac'])} | {_fmt(gs['med_top1_twin_sim'])} | {_fmt(gs['med_d_ctx'])} |"
        )

    for pool in POOL_NAMES:
        pt = summary["rerankers"][pool]
        gn = summary["go_nogo"][pool]
        lines += [
            "",
            f"## 3. Controlled Rerankers — Pool: `{pool}` (`ANY_GO={gn['any_go']}`)",
            "",
            "| Reranker | H@1 (n) | H@3 | H@5 | gained | lost | net | ret% | rec/37 | vids +/- | LOVO min..max (+folds) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for rn in RERANKER_NAMES:
            m = pt[rn]
            lines.append(
                f"| {rn} | {_fmt(m['hit1'])} ({m['hit1_count']}) | {_fmt(m['hit3'])} | {_fmt(m['hit5'])} | "
                f"{m['gained_vs_base']} | {m['lost_vs_base']} | {m['net_vs_base']:+d} | "
                f"{_fmt(m['retention_frac'], '.2f')} | {m['recovered_of_37']} | "
                f"+{m['n_videos_improved']}/-{m['n_videos_worsened']} | "
                f"{m['lovo_min_net']:+d}..{m['lovo_max_net']:+d} ({m['lovo_n_positive_folds']}/{m['lovo_total_folds']}) |"
            )
        lines += ["", f"### Astra §8A GO/NO-GO (`{pool}`)", ""]
        for rname, gc in gn["by_reranker"].items():
            lines.append(
                f"- `{rname}`: GO=`{gc['go']}` | net=`{gc['net_vs_base']:+d}` | "
                f"LOVO_min=`{gc['lovo_min_net']:+d}` | vids_imp=`{gc['n_videos_improved']}` | controls=`{gc['control_nets']}`"
            )

    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# CLI & main
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--embeddings-dir", type=str, required=True)
    ap.add_argument("--phase5b2-records", type=str, default="")
    ap.add_argument("--audit-cat-json", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--window-sec", type=float, default=20.0)
    ap.add_argument("--min-sep-sec", type=float, default=20.0)
    ap.add_argument("--distant-min-gap-sec", type=float, default=60.0)
    ap.add_argument("--graph-topk", type=int, default=4)
    ap.add_argument("--top-k-pool", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_dir = Path(args.embeddings_dir)

    queries_path = emb_dir / "queries.pt"
    if not queries_path.exists():
        raise FileNotFoundError(f"Missing queries.pt in {emb_dir}")
    q_payload = torch.load(queries_path, weights_only=False)

    items = p2f.load_manifest_items(args.manifest, force_direct=False)
    items = [it for it in items if not it.direct]
    p5b2_by_key = _load_phase5b2_tags(str(args.phase5b2_records))
    audit_cats = _load_audit_cats(str(args.audit_cat_json))
    groups = p2f.group_by_video(items)

    records: list[dict[str, Any]] = []
    graph_stats_rows: dict[str, list[dict[str, Any]]] = {"base": [], "strong": []}
    graphs_by_vid: dict[str, dict[str, dict[str, Any]]] = {}

    for grp in groups:
        vid = str(grp[0].video_id)
        vid_pt = emb_dir / f"{vid}.pt"
        if not vid_pt.exists():
            raise FileNotFoundError(f"Missing video embeddings file: {vid_pt}")
        vp_data = torch.load(vid_pt, weights_only=False)
        dur = float(vp_data["duration_sec"])
        ts_raw = [float(t) for t in vp_data["timestamps_sec"]]
        st_stats = vp_data.get("storage_stats") or {}

        g_base = _build_occurrence_graph(
            vp_data["base_embs"], ts_raw, dur,
            distant_min_gap_sec=float(args.distant_min_gap_sec),
            graph_topk=int(args.graph_topk),
            storage_stats_enc=st_stats.get("base"),
        )
        g_strong = _build_occurrence_graph(
            vp_data["strong_embs"], ts_raw, dur,
            distant_min_gap_sec=float(args.distant_min_gap_sec),
            graph_topk=int(args.graph_topk),
            storage_stats_enc=st_stats.get("strong"),
        )
        graphs_by_vid[vid] = {"base": g_base, "strong": g_strong}
        graph_stats_rows["base"].append(g_base["stats"])
        graph_stats_rows["strong"].append(g_strong["stats"])

        ts_sorted = g_strong["ts"]
        z_b = g_base["z"]
        z_s = g_strong["z"]

        for it in grp:
            eid = str(it.example_id)
            if eid not in q_payload["base_q_embs"] or eid not in q_payload["strong_q_embs"]:
                continue
            ref_win = _get_ref_window(it)
            has_exp_ts = bool(parse_explicit_timestamps(it.question, dur))
            strict_short = _is_strict_short(ref_win)
            is_strict_short_no_ts = bool((not has_exp_ts) and (strict_short is True))

            is_rec37 = False
            is_hit30 = False
            if p5b2_by_key:
                r_idx8 = p5b2_by_key.get((eid, "Index8"))
                r_ora20 = p5b2_by_key.get((eid, "Oracle_fixed20s"))
                if r_idx8 is not None:
                    ss_tag = r_idx8.get("strict_short_ref")
                    if ss_tag is None:
                        ss_tag = strict_short
                    ht_tag = r_idx8.get("has_explicit_ts")
                    if ht_tag is None:
                        ht_tag = has_exp_ts
                    if ss_tag is True and ht_tag is False:
                        if r_idx8.get("ref_hit_actual") is True:
                            is_hit30 = True
                        if (
                            r_idx8.get("ref_hit_actual") is False
                            and int(r_idx8.get("correct", 1)) == 0
                            and r_ora20 is not None
                            and int(r_ora20.get("correct", 0)) == 1
                        ):
                            is_rec37 = True

            # Build frame-level similarity curves
            pm_bq = _make_query_probe_matrix(q_payload["base_q_embs"][eid], None)
            pm_sq = _make_query_probe_matrix(q_payload["strong_q_embs"][eid], None)
            pm_bqc = _make_query_probe_matrix(q_payload["base_q_embs"][eid], q_payload["base_choice_embs"].get(eid))
            pm_sqc = _make_query_probe_matrix(q_payload["strong_q_embs"][eid], q_payload["strong_choice_embs"].get(eid))

            s_bq = (z_b @ pm_bq.T).mean(dim=-1)
            s_sq = (z_s @ pm_sq.T).mean(dim=-1)
            s_bqc = (z_b @ pm_bqc.T).mean(dim=-1)
            s_sqc = (z_s @ pm_sqc.T).mean(dim=-1)

            zbq = _z_norm_tensor(s_bq)
            zsq = _z_norm_tensor(s_sq)
            zbqc = _z_norm_tensor(s_bqc)
            zsqc = _z_norm_tensor(s_sqc)

            curves: dict[str, Tensor] = {
                "B16_q": s_bq,
                "SO400M_q": s_sq,
                "B16_qc": s_bqc,
                "SO400M_qc": s_sqc,
                "Fusion_q": zbq + zsq,
                "Fusion_qc_mixed": zbq + zsqc,
                "Fusion_qc_both": zbqc + zsqc,
            }

            rankings = {
                rn: _full_nms_windows(
                    ts_sorted, curves[rn], dur,
                    window_sec=float(args.window_sec),
                    min_sep_sec=float(args.min_sep_sec),
                )
                for rn in RANKING_NAMES
            }

            sqc_list = [float(v) for v in s_sqc.tolist()]
            reranked: dict[str, dict[str, list[dict[str, Any]]]] = {}
            for pool in POOL_NAMES:
                base_list = [float(v) for v in curves[pool].tolist()]
                reranked[pool] = _run_rerankers_for_query(
                    rankings[pool][: int(args.top_k_pool)],
                    question=it.question,
                    eid=eid,
                    seed=int(args.seed),
                    graph_strong=g_strong,
                    ts_sorted=ts_sorted,
                    base_sims_list=base_list,
                    qc_sims_list=sqc_list,
                    duration_sec=dur,
                    window_sec=float(args.window_sec),
                    min_sep_sec=float(args.min_sep_sec),
                    top_k_pool=int(args.top_k_pool),
                )

            meta_it = getattr(it, "metadata", None) or {}
            records.append(
                {
                    "example_id": eid,
                    "video_id": vid,
                    "video_path": str(it.video_path),
                    "dataset": str(it.dataset),
                    "category": str(meta_it.get("category") or meta_it.get("topic_category") or "-"),
                    "task": str(it.task),
                    "question": str(it.question),
                    "choices": [str(c) for c in (it.choices or [])],
                    "answer_idx": int(it.answer_idx),
                    "duration_sec": dur,
                    "ref_win": ref_win,
                    "has_explicit_ts": has_exp_ts,
                    "strict_short_ref": strict_short,
                    "is_strict_short_no_ts": is_strict_short_no_ts,
                    "is_recoverable_37": is_rec37,
                    "is_existing_hit_30": is_hit30,
                    "lexical_tags": _lexical_tags(it.question),
                    "audit_cat": audit_cats.get(eid),
                    "rankings": rankings,
                    "reranked": reranked,
                }
            )

    groups_by_vid: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups_by_vid.setdefault(r["video_id"], []).append(r)

    # 1. Depth & shuffled expectation audit
    depth_audit: dict[str, dict[str, dict[str, Any]]] = {}
    for sub_name in ("strict_short_no_ts", "recoverable_37", "point_refs", "interval_refs", "All"):
        depth_audit[sub_name] = {}
        for crit in TOL_CRITERIA:
            depth_audit[sub_name][crit] = {
                rn: _eval_depth_and_shuffled(
                    records, groups_by_vid, ranking_name=rn, criterion=crit, subset_filter=sub_name
                )
                for rn in RANKING_NAMES
            }

    # Equal-width 20s-window visual-twin percentiles
    eq_twin_summary: dict[str, dict[str, dict[str, Any]]] = {"base": {}, "strong": {}}
    enc_to_rank = {"base": "B16_q", "strong": "SO400M_q"}
    for ek, rk in enc_to_rank.items():
        for sub_name in ("strict_short_no_ts", "recoverable_37"):
            sub = [
                r for r in records
                if r["ref_win"] is not None
                and ((sub_name == "strict_short_no_ts" and r["is_strict_short_no_ts"]) or (sub_name == "recoverable_37" and r["is_recoverable_37"]))
            ]
            res_list = []
            for r in sub:
                peers = [
                    p["rankings"][rk][0] if p["rankings"][rk] else None
                    for p in groups_by_vid[r["video_id"]]
                    if p["example_id"] != r["example_id"]
                ]
                res_list.append(
                    _equal_window_twin_pct(
                        graphs_by_vid[r["video_id"]][ek],
                        r["rankings"][rk][0] if r["rankings"][rk] else None,
                        r["ref_win"],
                        r["duration_sec"],
                        window_sec=float(args.window_sec),
                        distant_min_gap_sec=float(args.distant_min_gap_sec),
                        peer_top1_wins=peers,
                    )
                )
            pct_all = [x["pct_vs_all_distant_20s"] for x in res_list if x["pct_vs_all_distant_20s"] is not None]
            pct_peer = [x["pct_vs_peer_distant_top1"] for x in res_list if x["pct_vs_peer_distant_top1"] is not None]
            eq_twin_summary[ek][sub_name] = {
                "n": len(sub),
                "med_ref_vs_top1_win_sim": _median_vals([x["ref_vs_top1_win_sim"] for x in res_list]),
                "med_pct_vs_all_distant_20s": _median_vals(pct_all),
                "frac_all_pct_ge_95": (sum(1 for p in pct_all if p >= 95.0) / float(len(pct_all))) if pct_all else None,
                "med_pct_vs_peer_distant_top1": _median_vals(pct_peer),
            }

    # 2. Soft occurrence graph storage summary
    graph_storage: dict[str, dict[str, Any]] = {}
    for ek in ("base", "strong"):
        rows = graph_stats_rows[ek]
        graph_storage[ek] = {
            "n_videos": len(rows),
            "med_compact_mib_per_hr": _median_vals([x["compact_mib_per_hr"] for x in rows]),
            "med_full_with_pkt_mib_per_hr": _median_vals([x["full_with_pkt_mib_per_hr"] for x in rows]),
            "med_graph_packed_kib_per_hr": _median_vals([x["graph_packed_kib_per_hr"] for x in rows]),
            "med_graph_aligned_kib_per_hr": _median_vals([x["graph_aligned_kib_per_hr"] for x in rows]),
            "med_mutual_frac": _median_vals([x["mutual_frac"] for x in rows]),
            "med_top1_twin_sim": _median_vals([x["med_top1_twin_sim"] for x in rows]),
            "med_d_ctx": _median_vals([x["med_d_ctx"] for x in rows]),
        }

    # 3. Rerankers & GO/NO-GO
    rerankers_summary = {pool: _eval_reranker_table(records, pool_name=pool) for pool in POOL_NAMES}
    go_nogo = {pool: _go_nogo_check(rerankers_summary[pool]) for pool in POOL_NAMES}

    # 4. Export hard pairwise & 5-way diagnostic set for Phase 6.1B
    pairs_out: list[dict[str, Any]] = []
    for r in records:
        if not (r["is_strict_short_no_ts"] and r["ref_win"] is not None):
            continue
        rs, re_ = r["ref_win"]
        w_ref_lo, w_ref_hi = expand_window(rs, re_, float(args.window_sec), r["duration_sec"])
        w_ref_tuple = (float(w_ref_lo), float(w_ref_hi))

        so_nms = r["rankings"]["SO400M_q"]
        b16_nms = r["rankings"]["B16_q"]
        distractors: list[dict[str, float]] = []
        for c in so_nms:
            dist = _interval_distance(c["start_sec"], c["end_sec"], w_ref_tuple)
            if dist is not None and dist > 20.0:
                distractors.append(
                    {
                        "start_sec": float(c["start_sec"]),
                        "end_sec": float(c["end_sec"]),
                        "center_sec": float(c["center_sec"]),
                        "score": float(c["score"]),
                        "dist_from_ref_sec": float(dist),
                    }
                )
                if len(distractors) >= 4:
                    break

        def _win_rank(nms: Sequence[dict[str, float]]) -> int | None:
            for ri, c in enumerate(nms, start=1):
                if _window_hit(c["start_sec"], c["end_sec"], r["ref_win"], "frame_5s"):
                    return ri
            return None

        so_rank = _win_rank(so_nms)
        b16_rank = _win_rank(b16_nms)
        pairs_out.append(
            {
                "example_id": r["example_id"],
                "video_id": r["video_id"],
                "video_path": r["video_path"],
                "duration_sec": r["duration_sec"],
                "category": r["category"],
                "task": r["task"],
                "question": r["question"],
                "choices": r["choices"],
                "answer_idx": r["answer_idx"],
                "ref_start_sec": float(rs),
                "ref_end_sec": float(re_),
                "ref_win": [float(w_ref_lo), float(w_ref_hi)],
                "hard_distractor": distractors[0] if distractors else None,
                "distractors": distractors,
                "n_distractors": len(distractors),
                "is_recoverable_37": bool(r["is_recoverable_37"]),
                "is_existing_hit_30": bool(r["is_existing_hit_30"]),
                "so400m_hit1": bool(so_rank == 1),
                "b16_hit1": bool(b16_rank == 1),
                "so400m_win_rank": so_rank,
                "b16_win_rank": b16_rank,
                "lexical_tags": r["lexical_tags"],
                "audit_cat": r["audit_cat"],
            }
        )

    pairs_path = out_dir / "phase61b_pairs.json"
    pairs_path.write_text(json.dumps(pairs_out, indent=2, ensure_ascii=False), encoding="utf-8")

    wall_s = time.perf_counter() - t0
    meta = {
        "manifest": str(args.manifest),
        "embeddings_dir": str(args.embeddings_dir),
        "phase5b2_records": str(args.phase5b2_records),
        "n_items": len(records),
        "n_videos": len(groups_by_vid),
        "n_strict_short_no_ts": sum(1 for r in records if r["is_strict_short_no_ts"]),
        "n_recoverable_37": sum(1 for r in records if r["is_recoverable_37"]),
        "n_existing_hit_30": sum(1 for r in records if r["is_existing_hit_30"]),
        "n_pairs_exported": len(pairs_out),
        "window_sec": float(args.window_sec),
        "min_sep_sec": float(args.min_sep_sec),
        "distant_min_gap_sec": float(args.distant_min_gap_sec),
        "graph_topk": int(args.graph_topk),
        "top_k_pool": int(args.top_k_pool),
        "seed": int(args.seed),
        "wall_s": float(wall_s),
    }
    summary = {
        "meta": meta,
        "depth_audit": depth_audit,
        "equal_window_twin_pct": eq_twin_summary,
        "graph_storage": graph_storage,
        "rerankers": rerankers_summary,
        "go_nogo": go_nogo,
        "pairs_json": str(pairs_path),
    }
    (out_dir / "phase61a_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = _format_markdown(summary)
    (out_dir / "phase61a_summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
