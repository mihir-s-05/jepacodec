#!/usr/bin/env python
"""Phase 6.1B: Pairwise Reference-vs-Distractor & 5-Way Visual-Detail Probe (~$1.50 GPU, zero Qwen).

Compares 13 visual/temporal/OCR representations head-to-head on IDENTICAL decoded native-res
frames (4 uniform frames per 20s window: W_ref + up to 4 non-overlapping hard distractors):
  1. global_b16              (whole-frame SigLIP-B/16)
  2. global_so400m           (whole-frame SigLIP 2 SO400M/14-384)
  3. crops_2x2_so400m        (4 overlapping 55%x55% quadrants via SO400M get_image_features)
  4. global_plus_crops_2x2   (0.5 global + 0.5 crops_2x2)
  5. crops_3x3_so400m        (9 overlapping 40%x40% tiles via SO400M get_image_features)
  6. global_plus_crops_3x3   (0.5 global + 0.5 crops_3x3)
  7. patch_map_so400m        (text-aligned per-patch descriptors via MAP head V/out_proj + MLP)
  8. global_plus_patch_map   (0.5 global + 0.5 patch_map)
  9. temporal_ctx_so400m     (0.7 global + 0.3 directional/symmetric context)
 10. temporal_ctx_reversed   (control: flips before<->after, random distant ctx otherwise)
 11. ocr_only                (RapidOCR token/numeric match score)
 12. global_plus_ocr         (global_so400m + 0.15 * ocr_only)
 13. crops_plus_ocr          (global_plus_crops_3x3 + 0.15 * ocr_only)

FAIL-CLOSED RULE: When ``--dry-run-stub`` is False, missing video files raise
``FileNotFoundError`` immediately before loading any models.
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
from bisect import bisect_left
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
    preprocess_siglip_texts,
)
from jepacodec.sensors.targeted_decode import (  # noqa: E402
    build_gop_index,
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


p6 = _load_script("eval_phase6_failure_decomp")
p2f = p6.p2f
window_uniform_timestamps = p6.window_uniform_timestamps
_clamp_sec = p6._clamp_sec
_fmt = p6._fmt
_BEFORE_RE = p6._BEFORE_RE
_AFTER_RE = p6._AFTER_RE
_make_query_probe_matrix = p6._make_query_probe_matrix

QUERY_MODES: tuple[str, ...] = ("question_only", "question_plus_choices")
REPRESENTATIONS: tuple[str, ...] = (
    "global_b16",
    "global_so400m",
    "crops_2x2_so400m",
    "global_plus_crops_2x2",
    "crops_3x3_so400m",
    "global_plus_crops_3x3",
    "patch_map_so400m",
    "global_plus_patch_map",
    "temporal_ctx_so400m",
    "temporal_ctx_reversed",
    "ocr_only",
    "global_plus_ocr",
    "crops_plus_ocr",
)
SUBSETS: tuple[str, ...] = (
    "All_123",
    "recoverable_37",
    "SO400M_misses",
    "SO400M_hits",
    "has_ocr_cue",
    "no_ocr_cue",
    "has_before_after",
    "no_before_after",
)

_OCR_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "which", "who",
        "where", "when", "how", "why", "are", "was", "were", "has", "have", "had",
        "does", "did", "can", "will", "would", "could", "should", "into", "about",
        "over", "under", "between", "after", "before", "during", "while", "been",
        "being", "their", "there", "they", "them", "these", "those", "then", "than",
        "video", "clip", "frame", "scene", "shown", "shows", "show", "appears", "appear",
        "happens", "happened", "happen", "following", "according", "mentioned", "not",
        "all", "any", "one", "two", "more", "most", "much", "many", "some", "such",
        "very", "just", "only", "also", "like", "make", "makes", "made", "take", "took",
        "his", "her", "its", "our", "your",
    }
)
_NUM_ID_RE = re.compile(r"\b\d{2,}\b")
_ALNUM_TOK_RE = re.compile(r"[a-z0-9]+")


# --------------------------------------------------------------------------------------
# Helpers: cropping, patch tokens, OCR, context
# --------------------------------------------------------------------------------------


def _extract_grid_crops(frames_tchw: Tensor, grid: int) -> Tensor:
    """Split [N, 3, H, W] into overlapping grid crops: 2x2 (55%x55%) or 3x3 (40%x40%)."""
    n, c, h, w = frames_tchw.shape
    if n == 0:
        return torch.empty((0, c, h, w), dtype=frames_tchw.dtype)
    if grid == 2:
        frac = 0.55
        starts = (0.0, 0.45)
    elif grid == 3:
        frac = 0.40
        starts = (0.0, 0.30, 0.60)
    else:
        raise ValueError(f"Unsupported crop grid: {grid}")

    ch = max(1, int(round(h * frac)))
    cw = max(1, int(round(w * frac)))
    crops: list[Tensor] = []
    for i in range(n):
        fr = frames_tchw[i]
        for sy in starts:
            y0 = min(max(0, int(round(sy * h))), max(0, h - ch))
            y1 = min(h, y0 + ch)
            for sx in starts:
                x0 = min(max(0, int(round(sx * w))), max(0, w - cw))
                x1 = min(w, x0 + cw)
                crops.append(fr[:, y0:y1, x0:x1])
    return torch.stack(crops, dim=0)


def _window_pool_score(frame_scores: Sequence[float]) -> float:
    if not frame_scores:
        return 0.0
    return 0.5 * float(max(frame_scores)) + 0.5 * float(sum(frame_scores) / float(len(frame_scores)))


def _score_tensor_vs_probe(embs_nd: Tensor, probe_mat: Tensor) -> Tensor:
    return (embs_nd.float() @ probe_mat.float().T).mean(dim=-1)


def _nearest_index(ts_sorted: Sequence[float], target: float) -> int:
    n = len(ts_sorted)
    if n == 0:
        return -1
    pos = bisect_left(ts_sorted, target)
    if pos <= 0:
        return 0
    if pos >= n:
        return n - 1
    return pos if abs(ts_sorted[pos] - target) < abs(ts_sorted[pos - 1] - target) else (pos - 1)


def _before_after_dir(question: str) -> int:
    q = str(question or "")
    hb = bool(_BEFORE_RE.search(q))
    ha = bool(_AFTER_RE.search(q))
    if hb and not ha:
        return -1
    if ha and not hb:
        return 1
    return 0


def encode_patch_tokens_aligned(
    encoder: Any,
    frames_tchw: Tensor,
    *,
    batch_size: int = 16,
    is_stub: bool = False,
) -> tuple[Tensor, dict[str, Any]]:
    """Extract text-aligned per-patch descriptors [N, P, D] (FP16 on CPU) + alignment meta.

    For SigLIP / SigLIP 2 models, routes each patch token in ``vision_model.last_hidden_state``
    through ``head.attention``'s value + output projections followed by ``x_p + head.mlp(head.layernorm(x_p))``.
    Degrades gracefully without crashing if the vision head architecture differs.
    """
    n = int(frames_tchw.shape[0])
    if n == 0:
        return torch.empty((0, 1, 1), dtype=torch.float16), {"patch_alignment_cos": None, "n_patches": 0, "fallback_used": False}

    if is_stub or not hasattr(encoder, "model"):
        # Deterministic 4x4 patch grid via stub encoder
        ch = max(1, frames_tchw.shape[2] // 4)
        cw = max(1, frames_tchw.shape[3] // 4)
        tiles: list[Tensor] = []
        for i in range(n):
            for gy in range(4):
                y0 = gy * ch
                y1 = frames_tchw.shape[2] if gy == 3 else (gy + 1) * ch
                for gx in range(4):
                    x0 = gx * cw
                    x1 = frames_tchw.shape[3] if gx == 3 else (gx + 1) * cw
                    tile = frames_tchw[i, :, y0:y1, x0:x1]
                    if tile.shape[1] != ch or tile.shape[2] != cw:
                        tile = F.interpolate(tile.unsqueeze(0), size=(ch, cw), mode="bilinear", align_corners=False).squeeze(0)
                    tiles.append(tile)
        tile_batch = torch.stack(tiles, dim=0)
        tile_embs = encoder.encode_images(tile_batch, batch_size=max(16, int(batch_size))).float()
        glob_embs = encoder.encode_images(frames_tchw, batch_size=max(16, int(batch_size))).float()
        patches = tile_embs.reshape(n, 16, -1)
        mean_p = F.normalize(patches.mean(dim=1), dim=-1, eps=1e-6)
        align_cos = float((mean_p * glob_embs).sum(dim=-1).mean().item())
        return patches.to(torch.float16).cpu(), {
            "patch_alignment_cos": align_cos,
            "mean_pool_alignment_cos": align_cos,
            "n_patches": 16,
            "fallback_used": False,
        }

    # Real SigLIP / SigLIP 2 path
    from PIL import Image  # noqa: PLC0415

    outs: list[Tensor] = []
    align_cos_list: list[float] = []
    mean_align_list: list[float] = []
    bs = max(1, int(batch_size))
    model = encoder.model
    processor = encoder.processor
    device = encoder.device
    dtype = encoder.dtype

    try:
        with torch.no_grad():
            for s in range(0, n, bs):
                chunk = frames_tchw[s : s + bs].detach().float().clamp(0.0, 1.0).cpu()
                arr_u8 = chunk.mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
                pil_imgs = [Image.fromarray(arr_u8[i]) for i in range(arr_u8.shape[0])]
                inputs = processor(images=pil_imgs, return_tensors="pt")
                inputs = {
                    k: v.to(device, dtype=dtype if v.is_floating_point() else v.dtype)
                    for k, v in inputs.items()
                }
                v_model = model.vision_model
                v_out = v_model(pixel_values=inputs["pixel_values"])
                hidden = v_out.last_hidden_state  # [B, P, D]
                head = getattr(v_model, "head", None)
                if head is None or not hasattr(head, "attention"):
                    raise AttributeError("vision_model.head.attention not found")

                attn = head.attention
                d_hid = int(hidden.shape[-1])
                if hasattr(attn, "v_proj") and hasattr(attn, "out_proj"):
                    v_proj = attn.out_proj(attn.v_proj(hidden))
                elif hasattr(attn, "in_proj_weight") and hasattr(attn, "out_proj"):
                    w_v = attn.in_proj_weight[2 * d_hid : 3 * d_hid]
                    b_v = attn.in_proj_bias[2 * d_hid : 3 * d_hid] if attn.in_proj_bias is not None else None
                    v_raw = F.linear(hidden, w_v, b_v)
                    v_proj = attn.out_proj(v_raw)
                else:
                    raise AttributeError(f"Unsupported attention module: {type(attn)!r}")

                ln = getattr(head, "layernorm", None) or getattr(head, "layer_norm", None) or getattr(head, "norm", None)
                if ln is not None and hasattr(head, "mlp"):
                    x_p = v_proj + head.mlp(ln(v_proj))
                else:
                    x_p = v_proj
                x_p_norm = F.normalize(x_p.float(), dim=-1, eps=1e-6)

                # Alignment check on the first batch
                if s == 0:
                    glob_raw = model.get_image_features(**inputs)
                    if not isinstance(glob_raw, Tensor):
                        glob_raw = getattr(glob_raw, "pooler_output", glob_raw[0])
                    glob_norm = F.normalize(glob_raw.float(), dim=-1, eps=1e-6)
                    mean_p = F.normalize(x_p_norm.mean(dim=1), dim=-1, eps=1e-6)
                    mean_align_list.append(float((mean_p * glob_norm).sum(dim=-1).mean().item()))
                    attn_w_align = mean_align_list[-1]
                    if hasattr(head, "probe"):
                        try:
                            probe = head.probe.repeat(hidden.shape[0], 1, 1)
                            _, attn_weights = attn(probe, hidden, hidden, need_weights=True, average_attn_weights=True)
                            if attn_weights is not None:
                                w_avg = torch.bmm(attn_weights.float(), x_p_norm).squeeze(1)
                                w_avg = F.normalize(w_avg, dim=-1, eps=1e-6)
                                attn_w_align = float((w_avg * glob_norm).sum(dim=-1).mean().item())
                        except Exception:
                            pass
                    align_cos_list.append(attn_w_align)

                outs.append(x_p_norm.to(torch.float16).cpu())
        patches_all = torch.cat(outs, dim=0)
        return patches_all, {
            "patch_alignment_cos": align_cos_list[0] if align_cos_list else None,
            "mean_pool_alignment_cos": mean_align_list[0] if mean_align_list else None,
            "n_patches": int(patches_all.shape[1]),
            "fallback_used": False,
        }
    except Exception as exc:
        print(f"[warn] patch_map extraction fell back to global embeddings: {exc}", flush=True)
        g_emb = encoder.encode_images(frames_tchw, batch_size=max(1, int(batch_size))).to(torch.float16).cpu()
        return g_emb.unsqueeze(1), {
            "patch_alignment_cos": None,
            "mean_pool_alignment_cos": None,
            "n_patches": 1,
            "fallback_used": True,
            "fallback_reason": str(exc),
        }


# --------------------------------------------------------------------------------------
# OCR helper
# --------------------------------------------------------------------------------------


def ocr_match_score(
    ocr_texts: Sequence[str],
    query_text: str,
    choices: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Score normalized OCR text strings against query (and optional choices).

    Returns a dict with ``score`` in ``[0, 1]``, ``num_bonus``, ``tok_recall``,
    ``tok_jaccard``, ``matched_nums``, and ``matched_tokens``.
    """
    joined = " ".join(str(t) for t in ocr_texts if str(t).strip()).lower()
    if not joined:
        return {
            "score": 0.0,
            "num_bonus": 0.0,
            "tok_recall": 0.0,
            "tok_jaccard": 0.0,
            "matched_nums": [],
            "matched_tokens": [],
        }

    ocr_toks = set(_ALNUM_TOK_RE.findall(joined))
    ocr_compact = re.sub(r"[^a-z0-9]+", "", joined)
    target_text = str(query_text or "")
    if choices:
        target_text = target_text + " " + " ".join(str(c) for c in choices)
    target_low = target_text.lower()

    # Exact 2+ digit numeric / ID match
    q_nums = set(_NUM_ID_RE.findall(target_low))
    matched_nums = sorted(num for num in q_nums if (num in ocr_toks or num in ocr_compact))
    num_bonus = 1.0 if matched_nums else 0.0

    # Informative word tokens (len >= 3, excluding stopwords)
    raw_q_toks = _ALNUM_TOK_RE.findall(target_low)
    q_toks = {t for t in raw_q_toks if len(t) >= 3 and t not in _OCR_STOPWORDS}
    matched_toks: list[str] = []
    for tok in sorted(q_toks):
        if tok in ocr_toks or (len(tok) >= 5 and tok in ocr_compact):
            matched_toks.append(tok)

    tok_recall = (float(len(matched_toks)) / float(len(q_toks))) if q_toks else 0.0
    union_sz = len(q_toks | ocr_toks)
    tok_jaccard = (float(len(matched_toks)) / float(union_sz)) if union_sz > 0 else 0.0
    score = min(1.0, num_bonus + 0.5 * tok_recall + 0.5 * tok_jaccard)
    return {
        "score": float(score),
        "num_bonus": float(num_bonus),
        "tok_recall": float(tok_recall),
        "tok_jaccard": float(tok_jaccard),
        "matched_nums": matched_nums,
        "matched_tokens": matched_toks,
    }


def _init_ocr(enable_ocr: bool, dry_run_stub: bool) -> Any:
    if not enable_ocr or dry_run_stub:
        return None
    try:
        from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

        return RapidOCR()
    except Exception as exc:
        print(f"[warn] RapidOCR unavailable ({exc}); disabling OCR.", flush=True)
        return None


def _run_ocr_on_frames(ocr_engine: Any, frames_tchw: Tensor, *, min_conf: float = 0.5) -> list[list[str]]:
    n = int(frames_tchw.shape[0])
    if ocr_engine is None or n == 0:
        return [[] for _ in range(n)]
    out: list[list[str]] = []
    for i in range(n):
        arr_u8 = (
            frames_tchw[i]
            .detach()
            .float()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        # RapidOCR (OpenCV/PP-OCR) expects BGR numpy array
        arr_bgr = arr_u8[:, :, ::-1].copy()
        try:
            res, _ = ocr_engine(arr_bgr)
        except Exception:
            res = None
        strs: list[str] = []
        if res:
            for item in res:
                if len(item) >= 3:
                    txt = str(item[1] or "").strip()
                    try:
                        conf = float(item[2])
                    except (TypeError, ValueError):
                        conf = 0.0
                    if txt and conf >= min_conf:
                        strs.append(txt)
        out.append(strs)
    return out


# --------------------------------------------------------------------------------------
# Temporal context scoring
# --------------------------------------------------------------------------------------


def _ctx_window_ranges(
    lo: float,
    hi: float,
    dur: float,
    *,
    dir_sign: int,
    reversed_ctrl: bool,
    eid: str,
    win_tag: str,
    seed: int,
) -> list[tuple[float, float]]:
    if reversed_ctrl:
        if dir_sign != 0:
            eff_dir = -dir_sign
        else:
            w_center = 0.5 * (lo + hi)
            rng = random.Random(f"{seed}|tctx_rev|{eid}|{win_tag}")
            cand_c = rng.uniform(0.0, max(1.0, dur))
            for _ in range(10):
                if abs(cand_c - w_center) > 60.0 or dur <= 80.0:
                    break
                cand_c = rng.uniform(0.0, max(1.0, dur))
            r_lo = _clamp_sec(cand_c - 30.0, dur)
            r_hi = _clamp_sec(cand_c + 30.0, dur)
            return [(r_lo, r_hi)]
    else:
        eff_dir = dir_sign

    if eff_dir < 0:  # before
        return [(_clamp_sec(lo - 40.0, dur), _clamp_sec(lo - 5.0, dur))]
    if eff_dir > 0:  # after
        return [(_clamp_sec(hi + 5.0, dur), _clamp_sec(hi + 40.0, dur))]
    return [
        (_clamp_sec(lo - 30.0, dur), _clamp_sec(lo, dur)),
        (_clamp_sec(hi, dur), _clamp_sec(hi + 30.0, dur)),
    ]


def _score_context_from_embs(
    ts_sorted: Sequence[float],
    z_strong: Tensor,
    probe_mat: Tensor,
    ranges: Sequence[tuple[float, float]],
) -> float:
    if not ts_sorted or z_strong.shape[0] == 0:
        return 0.0
    idxs: list[int] = []
    for r_lo, r_hi in ranges:
        if r_hi < r_lo + 1e-3:
            continue
        idxs.extend(i for i, t in enumerate(ts_sorted) if r_lo - 1e-6 <= t <= r_hi + 1e-6)
    if not idxs:
        mid = 0.5 * (ranges[0][0] + ranges[0][1])
        idxs = [_nearest_index(ts_sorted, mid)]
    idxs = sorted(set(idxs))
    sub = z_strong.index_select(0, torch.tensor(idxs, dtype=torch.long))
    sims = _score_tensor_vs_probe(sub, probe_mat)
    return float(sims.mean().item())


# --------------------------------------------------------------------------------------
# Metrics & Markdown report
# --------------------------------------------------------------------------------------


def _subset_filter(rows: Sequence[dict[str, Any]], subset: str) -> list[dict[str, Any]]:
    if subset == "All_123":
        return list(rows)
    if subset == "recoverable_37":
        return [r for r in rows if r["is_recoverable_37"]]
    if subset == "SO400M_misses":
        return [r for r in rows if not r["so400m_hit1"]]
    if subset == "SO400M_hits":
        return [r for r in rows if r["so400m_hit1"]]
    if subset == "has_ocr_cue":
        return [r for r in rows if r["has_ocr_cue"]]
    if subset == "no_ocr_cue":
        return [r for r in rows if not r["has_ocr_cue"]]
    if subset == "has_before_after":
        return [r for r in rows if r["has_before_after"]]
    if subset == "no_before_after":
        return [r for r in rows if not r["has_before_after"]]
    raise ValueError(f"Unknown subset: {subset!r}")


def _pair_win(s_ref: float, s_hard: float) -> float:
    if s_ref > s_hard + 1e-12:
        return 1.0
    if abs(s_ref - s_hard) <= 1e-12:
        return 0.5
    return 0.0


def _way5_win(s_ref: float, s_dists: Sequence[float]) -> float:
    if not s_dists:
        return 0.0
    return 1.0 if s_ref > max(s_dists) + 1e-12 else 0.0


def _aggregate_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sub_name in SUBSETS:
        sub = _subset_filter(rows, sub_name)
        valid = [r for r in sub if r["has_hard_distractor"]]
        out[sub_name] = {}
        for qm in QUERY_MODES:
            out[sub_name][qm] = {}
            g_wins = {
                r["example_id"]: _pair_win(
                    r["scores"][qm]["global_so400m"]["ref"],
                    r["scores"][qm]["global_so400m"]["dists"][0],
                )
                for r in valid
            }
            g_pair_acc = statistics.fmean(g_wins.values()) if g_wins else None
            vids = sorted({r["video_id"] for r in valid})
            g_by_vid: dict[str, float] = {}
            for v in vids:
                vw = [g_wins[r["example_id"]] for r in valid if r["video_id"] == v]
                g_by_vid[v] = statistics.fmean(vw)

            for rep in REPRESENTATIONS:
                if not valid:
                    out[sub_name][qm][rep] = {
                        "n": 0,
                        "pair_acc": None,
                        "way5_top1": None,
                        "mean_margin": None,
                        "pair_delta_vs_global": None,
                        "n_videos_improved": 0,
                        "n_videos_worsened": 0,
                        "n_corrected": 0,
                        "n_broken": 0,
                    }
                    continue
                r_wins: dict[str, float] = {}
                w5_vals: list[float] = []
                margins: list[float] = []
                n_corr = 0
                n_brok = 0
                for r in valid:
                    sc = r["scores"][qm][rep]
                    sr = float(sc["ref"])
                    sd = [float(x) for x in sc["dists"]]
                    pw = _pair_win(sr, sd[0])
                    r_wins[r["example_id"]] = pw
                    w5_vals.append(_way5_win(sr, sd))
                    margins.append(sr - sd[0])
                    gw = g_wins[r["example_id"]]
                    if pw == 1.0 and gw < 1.0:
                        n_corr += 1
                    elif pw < 1.0 and gw == 1.0:
                        n_brok += 1
                pair_acc = statistics.fmean(r_wins.values())
                v_imp = 0
                v_wor = 0
                for v in vids:
                    rm_v = statistics.fmean([r_wins[r["example_id"]] for r in valid if r["video_id"] == v])
                    if rm_v > g_by_vid[v] + 1e-12:
                        v_imp += 1
                    elif rm_v < g_by_vid[v] - 1e-12:
                        v_wor += 1
                out[sub_name][qm][rep] = {
                    "n": len(valid),
                    "pair_acc": float(pair_acc),
                    "way5_top1": float(statistics.fmean(w5_vals)),
                    "mean_margin": float(statistics.fmean(margins)),
                    "pair_delta_vs_global": float(pair_acc - g_pair_acc) if g_pair_acc is not None else 0.0,
                    "n_videos_improved": v_imp,
                    "n_videos_worsened": v_wor,
                    "n_corrected": n_corr,
                    "n_broken": n_brok,
                }
    return out


def _format_markdown(summary: dict[str, Any]) -> str:
    meta = summary["meta"]
    lines = [
        "# Phase 6.1B: Pairwise Reference-vs-Distractor & 5-Way Visual-Detail Probe",
        "",
        f"- Manifest: `{meta['manifest']}` | Pairs: `{meta['pairs_json']}` ({meta['n_items']} items, {meta['n_videos']} videos)",
        f"- Encoders: base=`{meta['base_model_id']}`, strong=`{meta['strong_model_id']}`",
        f"- Decode: `frames_per_window={meta['frames_per_window']}`, `decode_max_side={meta['decode_max_side']}`",
        f"- Patch alignment check: `patch_alignment_cos={_fmt(meta['patch_alignment_cos'])}`, `n_patches={meta['n_patches']}`, `fallback_used={meta['patch_fallback_used']}`",
        f"- OCR: enabled=`{meta['ocr_enabled']}`, `ocr_has_text_frac={_fmt(meta['ocr_has_text_frac'])}`, `ocr_found_gt_cue_count={meta['ocr_found_gt_cue_count']}`",
        f"- Context source: `{meta['ctx_source']}` | Wall time: `{meta['wall_s']:.2f}s`",
        "",
    ]
    for sub in ("All_123", "recoverable_37", "SO400M_misses", "SO400M_hits", "has_ocr_cue", "no_ocr_cue", "has_before_after"):
        n_q = summary["metrics"][sub]["question_only"]["global_so400m"]["n"]
        if n_q == 0 and sub not in ("All_123", "recoverable_37"):
            continue
        lines += [
            f"## Subset: `{sub}` (N={n_q}, `question_only`)",
            "",
            "| Representation | pair_acc | Δ vs global | 5-way Top-1 | mean margin | vids +/- | corr / brok |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        for rep in REPRESENTATIONS:
            m = summary["metrics"][sub]["question_only"][rep]
            lines.append(
                f"| {rep} | {_fmt(m['pair_acc'])} | {_fmt(m['pair_delta_vs_global'], '+.3f')} | "
                f"{_fmt(m['way5_top1'])} | {_fmt(m['mean_margin'], '+.4f')} | "
                f"+{m['n_videos_improved']}/-{m['n_videos_worsened']} | {m['n_corrected']} / {m['n_broken']} |"
            )
        lines.append("")

    lines += [
        "## `question_plus_choices` Headline (`All_123` vs `recoverable_37`)",
        "",
        "| Representation | All pair_acc (Δ) | All 5-way | rec37 pair_acc (Δ) | rec37 5-way | rec37 corr/brok |",
        "|---|---|---|---|---|---|",
    ]
    for rep in REPRESENTATIONS:
        ma = summary["metrics"]["All_123"]["question_plus_choices"][rep]
        mr = summary["metrics"]["recoverable_37"]["question_plus_choices"][rep]
        lines.append(
            f"| {rep} | {_fmt(ma['pair_acc'])} ({_fmt(ma['pair_delta_vs_global'], '+.3f')}) | {_fmt(ma['way5_top1'])} | "
            f"{_fmt(mr['pair_acc'])} ({_fmt(mr['pair_delta_vs_global'], '+.3f')}) | {_fmt(mr['way5_top1'])} | "
            f"{mr['n_corrected']} / {mr['n_broken']} |"
        )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# CLI & main
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--pairs-json", type=str, required=True)
    ap.add_argument("--embeddings-dir", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--base-model-id", type=str, default="google/siglip-base-patch16-224")
    ap.add_argument("--strong-model-id", type=str, default="google/siglip2-so400m-patch14-384")
    ap.add_argument("--frames-per-window", type=int, default=4)
    ap.add_argument("--decode-max-side", type=int, default=1280)
    ap.add_argument("--enable-ocr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--dry-run-stub", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def _validate_videos(
    manifest_items: Sequence[Any],
    manifest_by_id: dict[str, Any],
    pairs: Sequence[dict[str, Any]],
    dry_run_stub: bool,
) -> None:
    if dry_run_stub:
        return
    missing: list[str] = []
    seen: set[str] = set()
    for it in manifest_items:
        vp = str(getattr(it, "video_path", "") or "")
        if vp in seen:
            continue
        seen.add(vp)
        if not vp or not Path(vp).exists():
            missing.append(vp or f"<empty for {it.example_id}>")
    for p in pairs:
        eid = str(p.get("example_id") or "")
        it = manifest_by_id.get(eid)
        vp = str((it.video_path if it is not None else "") or p.get("video_path") or "")
        if vp in seen:
            continue
        seen.add(vp)
        if not vp or not Path(vp).exists():
            missing.append(vp or f"<empty for {eid}>")
    if missing:
        sample = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"Fail-closed: {len(missing)} missing video file(s) with --dry-run-stub=False: {sample}"
        )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()
    device = torch.device("cpu" if args.dry_run_stub else args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_items = p2f.load_manifest_items(args.manifest, force_direct=False)
    manifest_by_id = {str(it.example_id): it for it in manifest_items}
    pairs: list[dict[str, Any]] = json.loads(Path(args.pairs_json).read_text(encoding="utf-8"))
    if args.max_items and args.max_items > 0:
        pairs = pairs[: int(args.max_items)]
    if not pairs:
        raise SystemExit(f"No pairs loaded from {args.pairs_json}")

    # Fail-closed video check BEFORE loading any models!
    _validate_videos(manifest_items, manifest_by_id, pairs, bool(args.dry_run_stub))

    # Build encoders
    if args.dry_run_stub:
        base_enc: Any = StubPeripheralEncoder(dim=64, seed=int(args.seed), model_id=f"stub-base-d64-s{int(args.seed)}")
        strong_enc: Any = StubPeripheralEncoder(dim=96, seed=int(args.seed) + 101, model_id=f"stub-strong-d96-s{int(args.seed) + 101}")
    else:  # pragma: no cover
        base_enc = SigLIPPeripheralEncoder(model_id=str(args.base_model_id), device=device)
        strong_enc = SigLIPPeripheralEncoder(model_id=str(args.strong_model_id), device=device)

    ocr_engine = _init_ocr(bool(args.enable_ocr), bool(args.dry_run_stub))
    emb_dir = Path(args.embeddings_dir) if args.embeddings_dir else None
    use_saved_ctx = bool(emb_dir is not None and emb_dir.is_dir())
    ctx_source = "saved_embeddings" if use_saved_ctx else "decoded_on_the_fly"

    # Encode all unique questions & choices once per encoder
    q_texts = [str(p["question"]) for p in pairs]
    flat_choices: list[str] = []
    choice_slices: list[tuple[int, int]] = []
    for p in pairs:
        s_i = len(flat_choices)
        flat_choices.extend(str(c) for c in (p.get("choices") or []))
        choice_slices.append((s_i, len(flat_choices)))

    b_qt = base_enc.encode_text(q_texts, batch_size=int(args.batch_size)).float().cpu()
    b_ct = base_enc.encode_text(flat_choices, batch_size=int(args.batch_size)).float().cpu() if flat_choices else torch.empty((0, b_qt.shape[1]))
    s_qt = strong_enc.encode_text(q_texts, batch_size=int(args.batch_size)).float().cpu()
    s_ct = strong_enc.encode_text(flat_choices, batch_size=int(args.batch_size)).float().cpu() if flat_choices else torch.empty((0, s_qt.shape[1]))

    pair_idx_by_eid = {str(p["example_id"]): i for i, p in enumerate(pairs)}
    by_vid: dict[str, list[dict[str, Any]]] = {}
    for p in pairs:
        by_vid.setdefault(str(p["video_id"]), []).append(p)

    n_fpw = max(1, int(args.frames_per_window))
    patch_meta_first: dict[str, Any] = {"patch_alignment_cos": None, "n_patches": 0, "fallback_used": False}
    got_patch_meta = False

    per_q_rows: list[dict[str, Any]] = []
    total_windows = 0
    windows_with_ocr = 0
    ocr_found_gt_cue = 0

    for vi, (vid, v_pairs) in enumerate(by_vid.items()):
        it0 = manifest_by_id.get(str(v_pairs[0]["example_id"]))
        vp = str((it0.video_path if it0 is not None else "") or v_pairs[0].get("video_path") or "")
        gop = build_gop_index(vp)
        dur = float(gop.duration_sec or v_pairs[0].get("duration_sec") or 0.0)

        # Load saved 0.2fps strong embeddings for context if available
        ts_ctx_saved: list[float] = []
        z_ctx_saved: Tensor | None = None
        if use_saved_ctx and emb_dir is not None and (emb_dir / f"{vid}.pt").exists():
            vp_data = torch.load(emb_dir / f"{vid}.pt", weights_only=False)
            ts_raw = [float(t) for t in vp_data["timestamps_sec"]]
            order = sorted(range(len(ts_raw)), key=ts_raw.__getitem__)
            ts_ctx_saved = [ts_raw[i] for i in order]
            z_ctx_saved = F.normalize(
                vp_data["strong_embs"].index_select(0, torch.tensor(order, dtype=torch.long)).float().cpu(),
                dim=-1,
                eps=1e-6,
            )

        # Collect all window timestamps for this video in one decode pass
        all_ts: list[float] = []
        win_slices: list[tuple[int, int, str, int, tuple[float, float]]] = []  # (s, e, eid, w_idx, (lo, hi))
        ctx_ts: list[float] = []
        ctx_slices: list[tuple[int, int, str, int, bool]] = []  # (s, e, eid, w_idx, is_rev)

        for p in v_pairs:
            eid = str(p["example_id"])
            ref_lo, ref_hi = float(p["ref_win"][0]), float(p["ref_win"][1])
            windows_p: list[tuple[float, float]] = [(ref_lo, ref_hi)]
            for d in p.get("distractors") or []:
                windows_p.append((float(d["start_sec"]), float(d["end_sec"])))
            dir_s = _before_after_dir(p["question"])

            for wi, (wlo, whi) in enumerate(windows_p):
                s_i = len(all_ts)
                all_ts.extend(window_uniform_timestamps(wlo, whi, n_fpw))
                win_slices.append((s_i, len(all_ts), eid, wi, (wlo, whi)))
                if z_ctx_saved is None:
                    for is_rev in (False, True):
                        ranges = _ctx_window_ranges(
                            wlo, whi, dur, dir_sign=dir_s, reversed_ctrl=is_rev,
                            eid=eid, win_tag=f"w{wi}", seed=int(args.seed),
                        )
                        cs_i = len(ctx_ts)
                        for r_lo, r_hi in ranges:
                            if r_hi >= r_lo + 1.0:
                                ctx_ts.extend(window_uniform_timestamps(r_lo, r_hi, 2))
                        if len(ctx_ts) == cs_i:
                            ctx_ts.append(_clamp_sec(0.5 * (wlo + whi), dur))
                        ctx_slices.append((cs_i, len(ctx_ts), eid, wi, is_rev))

        frames_hr, _ = decode_timestamps_with_stats(
            vp, all_ts, max_side=int(args.decode_max_side), gop_index=gop
        )

        # Encode global B/16, global SO400M, 2x2 crops, 3x3 crops, patch_map
        g_b16_all = base_enc.encode_images(frames_hr, batch_size=int(args.batch_size)).float().cpu()
        g_so_all = strong_enc.encode_images(frames_hr, batch_size=int(args.batch_size)).float().cpu()

        crops_2_all = _extract_grid_crops(frames_hr, 2)
        c2_embs = strong_enc.encode_images(crops_2_all, batch_size=int(args.batch_size)).float().cpu()
        c2_embs = c2_embs.reshape(frames_hr.shape[0], 4, -1)
        del crops_2_all

        crops_3_all = _extract_grid_crops(frames_hr, 3)
        c3_embs = strong_enc.encode_images(crops_3_all, batch_size=int(args.batch_size)).float().cpu()
        c3_embs = c3_embs.reshape(frames_hr.shape[0], 9, -1)
        del crops_3_all

        p_embs_fp16, p_meta = encode_patch_tokens_aligned(
            strong_enc, frames_hr, batch_size=max(8, int(args.batch_size) // 4), is_stub=bool(args.dry_run_stub)
        )
        if not got_patch_meta:
            patch_meta_first = p_meta
            got_patch_meta = True
        p_embs = p_embs_fp16.float()  # [N_fr, P, D]

        ocr_per_frame = _run_ocr_on_frames(ocr_engine, frames_hr, min_conf=0.5)

        # Optional on-the-fly context decode
        ctx_embs_otf: Tensor | None = None
        ctx_map: dict[tuple[str, int, bool], tuple[int, int]] = {}
        if z_ctx_saved is None and ctx_ts:
            ctx_frames, _ = decode_timestamps_with_stats(vp, ctx_ts, max_side=384, gop_index=gop)
            ctx_embs_otf = strong_enc.encode_images(ctx_frames, batch_size=int(args.batch_size)).float().cpu()
            for cs_i, ce_i, eid, wi, is_rev in ctx_slices:
                ctx_map[(eid, wi, is_rev)] = (cs_i, ce_i)

        # Group slices by example_id
        slices_by_eid: dict[str, list[tuple[int, int, int, tuple[float, float]]]] = {}
        for s_i, e_i, eid, wi, wh in win_slices:
            slices_by_eid.setdefault(eid, []).append((s_i, e_i, wi, wh))

        for p in v_pairs:
            eid = str(p["example_id"])
            pi = pair_idx_by_eid[eid]
            cs_q, ce_q = choice_slices[pi]
            pm_b = {
                "question_only": _make_query_probe_matrix(b_qt[pi], None),
                "question_plus_choices": _make_query_probe_matrix(b_qt[pi], b_ct[cs_q:ce_q] if ce_q > cs_q else None),
            }
            pm_s = {
                "question_only": _make_query_probe_matrix(s_qt[pi], None),
                "question_plus_choices": _make_query_probe_matrix(s_qt[pi], s_ct[cs_q:ce_q] if ce_q > cs_q else None),
            }
            dir_s = _before_after_dir(p["question"])
            q_txt = str(p["question"])
            ch_list = [str(c) for c in (p.get("choices") or [])]

            w_entries = sorted(slices_by_eid[eid], key=lambda x: x[2])
            scores_out: dict[str, dict[str, dict[str, Any]]] = {
                qm: {rep: {"ref": 0.0, "dists": []} for rep in REPRESENTATIONS} for qm in QUERY_MODES
            }
            ocr_texts_by_win: list[list[str]] = []
            ocr_ref_matched_any = False
            ocr_any_win_matched = False

            for s_i, e_i, wi, (wlo, whi) in w_entries:
                win_ocr = [txt for fi in range(s_i, e_i) for txt in ocr_per_frame[fi]]
                ocr_texts_by_win.append(win_ocr)
                total_windows += 1
                if win_ocr:
                    windows_with_ocr += 1

                for qm in QUERY_MODES:
                    mb = pm_b[qm]
                    ms = pm_s[qm]

                    sc_b16 = _window_pool_score(_score_tensor_vs_probe(g_b16_all[s_i:e_i], mb).tolist())
                    sc_so = _window_pool_score(_score_tensor_vs_probe(g_so_all[s_i:e_i], ms).tolist())

                    # Crops 2x2: max over 4 crops per frame, then 0.5*max + 0.5*mean over frames
                    c2_fr_sc = []
                    for fi in range(s_i, e_i):
                        c2_fr_sc.append(float(_score_tensor_vs_probe(c2_embs[fi], ms).max().item()))
                    sc_c2 = _window_pool_score(c2_fr_sc)
                    sc_gc2 = 0.5 * sc_so + 0.5 * sc_c2

                    # Crops 3x3
                    c3_fr_sc = []
                    for fi in range(s_i, e_i):
                        c3_fr_sc.append(float(_score_tensor_vs_probe(c3_embs[fi], ms).max().item()))
                    sc_c3 = _window_pool_score(c3_fr_sc)
                    sc_gc3 = 0.5 * sc_so + 0.5 * sc_c3

                    # Patch map: mean of top-5 patch cosines per frame
                    pm_fr_sc = []
                    for fi in range(s_i, e_i):
                        ps = _score_tensor_vs_probe(p_embs[fi], ms)
                        tk = min(5, int(ps.numel()))
                        pm_fr_sc.append(float(torch.topk(ps, k=tk).values.mean().item()))
                    sc_pm = _window_pool_score(pm_fr_sc)
                    sc_gpm = 0.5 * sc_so + 0.5 * sc_pm

                    # Temporal context (real + reversed control)
                    if z_ctx_saved is not None:
                        r_real = _ctx_window_ranges(wlo, whi, dur, dir_sign=dir_s, reversed_ctrl=False, eid=eid, win_tag=f"w{wi}", seed=int(args.seed))
                        r_rev = _ctx_window_ranges(wlo, whi, dur, dir_sign=dir_s, reversed_ctrl=True, eid=eid, win_tag=f"w{wi}", seed=int(args.seed))
                        ctx_real = _score_context_from_embs(ts_ctx_saved, z_ctx_saved, ms, r_real)
                        ctx_rev = _score_context_from_embs(ts_ctx_saved, z_ctx_saved, ms, r_rev)
                    elif ctx_embs_otf is not None:
                        rs0, re0 = ctx_map[(eid, wi, False)]
                        rs1, re1 = ctx_map[(eid, wi, True)]
                        ctx_real = float(_score_tensor_vs_probe(ctx_embs_otf[rs0:re0], ms).mean().item())
                        ctx_rev = float(_score_tensor_vs_probe(ctx_embs_otf[rs1:re1], ms).mean().item())
                    else:
                        ctx_real = sc_so
                        ctx_rev = sc_so
                    sc_tctx = 0.7 * sc_so + 0.3 * ctx_real
                    sc_tctx_rev = 0.7 * sc_so + 0.3 * ctx_rev

                    # OCR
                    ocr_res = ocr_match_score(win_ocr, q_txt, ch_list if qm == "question_plus_choices" else None)
                    sc_ocr = float(ocr_res["score"])
                    if sc_ocr > 0.0:
                        ocr_any_win_matched = True
                        if wi == 0:
                            ocr_ref_matched_any = True
                    sc_gocr = sc_so + 0.15 * sc_ocr
                    sc_cocr = sc_gc3 + 0.15 * sc_ocr

                    vals = {
                        "global_b16": sc_b16,
                        "global_so400m": sc_so,
                        "crops_2x2_so400m": sc_c2,
                        "global_plus_crops_2x2": sc_gc2,
                        "crops_3x3_so400m": sc_c3,
                        "global_plus_crops_3x3": sc_gc3,
                        "patch_map_so400m": sc_pm,
                        "global_plus_patch_map": sc_gpm,
                        "temporal_ctx_so400m": sc_tctx,
                        "temporal_ctx_reversed": sc_tctx_rev,
                        "ocr_only": sc_ocr,
                        "global_plus_ocr": sc_gocr,
                        "crops_plus_ocr": sc_cocr,
                    }
                    for rep, val in vals.items():
                        if wi == 0:
                            scores_out[qm][rep]["ref"] = float(val)
                        else:
                            scores_out[qm][rep]["dists"].append(float(val))

            if ocr_ref_matched_any:
                ocr_found_gt_cue += 1

            has_hard = len(w_entries) >= 2
            per_q_rows.append(
                {
                    "example_id": eid,
                    "video_id": vid,
                    "audit_cat": p.get("audit_cat"),
                    "is_recoverable_37": bool(p.get("is_recoverable_37", False)),
                    "is_existing_hit_30": bool(p.get("is_existing_hit_30", False)),
                    "so400m_hit1": bool(p.get("so400m_hit1", False)),
                    "b16_hit1": bool(p.get("b16_hit1", False)),
                    "has_before_after": bool((p.get("lexical_tags") or {}).get("has_before_after", dir_s != 0)),
                    "has_identifier": bool((p.get("lexical_tags") or {}).get("has_identifier", False)),
                    "has_ocr_cue": ocr_any_win_matched,
                    "ocr_matched_ref": ocr_ref_matched_any,
                    "has_hard_distractor": has_hard,
                    "n_distractors": max(0, len(w_entries) - 1),
                    "ocr_ref_texts": ocr_texts_by_win[0][:25] if ocr_texts_by_win else [],
                    "ocr_hard_dist_texts": ocr_texts_by_win[1][:25] if len(ocr_texts_by_win) >= 2 else [],
                    "scores": scores_out,
                }
            )
        del frames_hr
        print(f"[6.1B {vi + 1}/{len(by_vid)} videos] vid={vid} pairs={len(v_pairs)} total={len(per_q_rows)}", flush=True)

    # Write per-question JSONL
    pq_path = out_dir / "phase61b_per_question.jsonl"
    with pq_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in per_q_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = _aggregate_metrics(per_q_rows)
    wall_s = time.perf_counter() - t0
    meta = {
        "manifest": str(args.manifest),
        "pairs_json": str(args.pairs_json),
        "embeddings_dir": str(args.embeddings_dir),
        "base_model_id": getattr(base_enc, "model_id", str(args.base_model_id)),
        "strong_model_id": getattr(strong_enc, "model_id", str(args.strong_model_id)),
        "n_items": len(per_q_rows),
        "n_videos": len(by_vid),
        "frames_per_window": n_fpw,
        "decode_max_side": int(args.decode_max_side),
        "patch_alignment_cos": patch_meta_first.get("patch_alignment_cos"),
        "mean_pool_alignment_cos": patch_meta_first.get("mean_pool_alignment_cos"),
        "n_patches": int(patch_meta_first.get("n_patches", 0)),
        "patch_fallback_used": bool(patch_meta_first.get("fallback_used", False)),
        "ocr_enabled": bool(ocr_engine is not None),
        "ocr_has_text_frac": (float(windows_with_ocr) / float(total_windows)) if total_windows > 0 else 0.0,
        "ocr_found_gt_cue_count": ocr_found_gt_cue,
        "ctx_source": ctx_source,
        "dry_run_stub": bool(args.dry_run_stub),
        "seed": int(args.seed),
        "wall_s": float(wall_s),
    }
    summary = {
        "meta": meta,
        "patch_sanity": patch_meta_first,
        "metrics": metrics,
    }
    (out_dir / "phase61b_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = _format_markdown(summary)
    (out_dir / "phase61b_summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
