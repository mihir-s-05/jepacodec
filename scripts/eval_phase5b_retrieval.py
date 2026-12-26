#!/usr/bin/env python
"""Phase 5B: 8-Action Counterfactual Confound Audit, Reusable 0.2-fps Peripheral Index & GOP
Random-Access Index, and One-Pass Targeted Frozen Qwen3-VL Acquisition.

Stages (``--stages 5b0,5b1,5b2``):
  * ``5b0``  Exact N x 8 counterfactual matrix over matched 4-global + 4-burst actions,
             plus ``U8`` and ``P8`` (raster-expanded ``tpr=4``) attention hooks & collapse audit.
  * ``5b1``  Benchmark 3 ingestion modes (``fixed_5s``, ``rap_snapped``, ``sequential``) at
             ``--sample-fps`` (default 0.2), select primary mode, and evaluate zero-Qwen
             retrieval (``question_only`` & ``question_plus_choices``) with exact controls.
  * ``5b2``  Evaluate 13 one-pass frozen Qwen3-VL arms (``P8``, ``Index8``, ``Index8_8s``,
             ``Index4+4``, ``Index4+2+2``, ``Index8_cost``, ``Index4+4_cost``, ``Index8_choices``,
             ``Index_shuffled``, ``Index_random``, ``Timestamp_seek``, ``Oracle_fixed8s``,
             ``Oracle_fixed20s``) with Gate B & Gate D amortized multi-query analysis.

FAIL-CLOSED RULE: When ``--dry-run-stub`` is False, missing video files raise ``FileNotFoundError``
immediately — never fall back to synthetic noise.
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
from pathlib import Path
from typing import Any, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

from jepacodec.benchmarks.real_video import (  # noqa: E402
    paired_video_bootstrap_ci,
    resize_frames_rectangular,
)
from jepacodec.oracle.taylor import sort_visual_tokens_raster  # noqa: E402
from jepacodec.routing.long_video import extract_contrastive_visual_attention  # noqa: E402
from jepacodec.sensors.peripheral_index import (  # noqa: E402
    CandidateInterval,
    SigLIPPeripheralEncoder,
    StubPeripheralEncoder,
    VideoPeripheralIndex,
    build_video_peripheral_index,
    parse_explicit_timestamps,
    retrieve_candidate_intervals,
)
from jepacodec.sensors.targeted_decode import (  # noqa: E402
    DecodeStats,
    GOPIndex,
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


p5a = _load_script("eval_phase5a_headroom")
p2f = p5a.p2f
stable_seed = p5a.stable_seed
timed = p5a.timed
uniform_timestamps = p5a.uniform_timestamps
expand_window = p5a.expand_window
window_uniform_timestamps = p5a.window_uniform_timestamps
burst_around_center = p5a.burst_around_center
build_packed_uniform_plan = p5a.build_packed_uniform_plan
_choice_stats = p5a._choice_stats
_get_ref_window = p5a._get_ref_window
_ref_proximity = p5a._ref_proximity
_sort_frame_bundle = p5a._sort_frame_bundle
_empty_stats = p5a._empty_stats
_merge_stats = p5a._merge_stats
_encode_sparse_u8 = p5a._encode_sparse_u8
_pool_token_attn_to_frames = p5a._pool_token_attn_to_frames
_run_u8_attention_hook = p5a._run_u8_attention_hook
CrossModalAttentionCollector = p5a.CrossModalAttentionCollector
SCORING_PROTOCOL = p5a.SCORING_PROTOCOL
REF_HIT_TOL_SEC = p5a.REF_HIT_TOL_SEC
PACKED_TARGET_REGIONS = p5a.PACKED_TARGET_REGIONS

INGESTION_MODES: tuple[str, ...] = ("fixed_5s", "rap_snapped", "sequential")
PHASE5B2_ARMS: tuple[str, ...] = (
    "P8",
    "Index8",
    "Index8_8s",
    "Index4+4",
    "Index4+2+2",
    "Index8_cost",
    "Index4+4_cost",
    "Index8_choices",
    "Index_shuffled",
    "Index_random",
    "Timestamp_seek",
    "Oracle_fixed8s",
    "Oracle_fixed20s",
)
ORACLE_5B2_ARMS: tuple[str, ...] = ("Oracle_fixed8s", "Oracle_fixed20s")
U8_ANCHOR_IDXS: tuple[int, ...] = (0, 2, 5, 7)
SUBSET_NAMES: tuple[str, ...] = ("All", "no_explicit_ts", "strict_short_no_ts", "explicit_ts")
AMORT_QS: tuple[int, ...] = (1, 2, 4, 8, 16)


# --------------------------------------------------------------------------------------
# Fail-closed validation & helpers
# --------------------------------------------------------------------------------------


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


def _decode_video_frames(
    video_path: str,
    timestamps_sec: Sequence[float],
    *,
    max_side: int,
    gop_index: GOPIndex | None = None,
    seek_penalty_frames: float = 12.0,
    dry_run_stub: bool = False,
) -> tuple[Tensor, DecodeStats]:
    if not video_path or not Path(video_path).exists():
        if not dry_run_stub:
            raise FileNotFoundError(f"Fail-closed: missing video file {video_path!r}")
        raise FileNotFoundError(f"Video file not found even in stub mode: {video_path!r}")
    return decode_timestamps_with_stats(
        video_path,
        timestamps_sec,
        max_side=max_side,
        gop_index=gop_index,
        seek_penalty_frames=seek_penalty_frames,
    )


def _interval_overlaps(lo: float, hi: float, ref_win: tuple[float, float] | None, tol_sec: float = 0.0) -> bool | None:
    if ref_win is None:
        return None
    rs, re_ = ref_win
    return bool(lo <= re_ + tol_sec and hi >= rs - tol_sec)


def _interval_distance(lo: float, hi: float, ref_win: tuple[float, float] | None) -> float | None:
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


def _subset_match(subset: str, has_explicit_ts: bool, strict_short_ref: bool | None) -> bool:
    if subset == "All":
        return True
    if subset == "no_explicit_ts":
        return not has_explicit_ts
    if subset == "strict_short_no_ts":
        return (not has_explicit_ts) and (strict_short_ref is True)
    if subset == "explicit_ts":
        return bool(has_explicit_ts)
    return False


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


def _stats_dict(st: DecodeStats) -> dict[str, Any]:
    return {
        "decode_ms": float(st.decode_ms),
        "n_seeks": int(st.n_seeks),
        "n_decoded_packets": int(st.n_decoded_packets),
        "n_decoded_frames": int(st.n_decoded_frames),
        "bytes_read": int(st.bytes_read),
        "video_packet_payload_bytes": int(st.video_packet_payload_bytes),
        "actual_timestamps_sec": [float(t) for t in st.actual_timestamps_sec],
        "max_ts_error_sec": float(st.max_ts_error_sec),
        "n_distinct_actual_frames": int(st.n_distinct_actual_frames),
        "n_fallback_frames": int(st.n_fallback_frames),
    }


def _merge_stats_full(a: DecodeStats, b: DecodeStats) -> DecodeStats:
    merged_bytes = int(a.video_packet_payload_bytes + b.video_packet_payload_bytes)
    merged_ts = list(a.actual_timestamps_sec) + list(b.actual_timestamps_sec)
    return DecodeStats(
        decode_ms=float(a.decode_ms + b.decode_ms),
        n_requested_frames=int(a.n_requested_frames + b.n_requested_frames),
        n_unique_decoded_frames=int(a.n_unique_decoded_frames + b.n_unique_decoded_frames),
        n_seeks=int(a.n_seeks + b.n_seeks),
        n_decoded_packets=int(a.n_decoded_packets + b.n_decoded_packets),
        n_decoded_frames=int(a.n_decoded_frames + b.n_decoded_frames),
        bytes_read=merged_bytes,
        actual_timestamps_sec=merged_ts,
        video_duration_sec=float(max(a.video_duration_sec, b.video_duration_sec)),
        orig_h=int(a.orig_h or b.orig_h),
        orig_w=int(a.orig_w or b.orig_w),
        video_packet_payload_bytes=merged_bytes,
        n_distinct_actual_frames=int(len({round(t, 4) for t in merged_ts})),
        max_ts_error_sec=float(max(a.max_ts_error_sec, b.max_ts_error_sec)),
        n_fallback_frames=int(a.n_fallback_frames + b.n_fallback_frames),
    )


def _run_p8_attention_hook(
    backend: Any,
    item: Any,
    tokens: Tensor,
    ds: list[Tensor] | None,
    coords: Tensor,
    n_frames: int,
    sink_beta: float,
    device: torch.device,
) -> tuple[list[float], list[float], float]:
    """Capture ``P8`` cross-modal attention, expanding ``tpr=4`` in raster order back to frames."""
    perm, pos_coords = sort_visual_tokens_raster(coords.detach().cpu(), tokens_per_region=4)
    n_vis = int(pos_coords.shape[0])

    if getattr(backend, "name", "") == "stub":
        def _stub_p8_hook() -> tuple[list[float], list[float]]:
            flat_reg = tokens.reshape(-1, tokens.shape[-1]).float().cpu()
            flat_raster = flat_reg[perm] if perm.numel() == flat_reg.shape[0] else flat_reg
            g = torch.Generator(device="cpu").manual_seed(stable_seed("phase5b-p8-attn", item.question))
            q_vec = F.normalize(torch.randn(flat_raster.shape[-1], generator=g, dtype=torch.float32), dim=-1)
            logits = (F.normalize(flat_raster, dim=-1) @ q_vec) * 4.0
            a_q = F.softmax(logits, dim=-1).view(1, 1, 1, -1)
            a_b = torch.full_like(a_q, 1.0 / max(1, flat_raster.shape[0]))
            rel_c, _ = extract_contrastive_visual_attention(a_q, a_b, sink_beta=float(sink_beta))
            rel_r, _ = extract_contrastive_visual_attention(a_q, a_b, sink_beta=0.0)
            return (
                _pool_token_attn_to_frames(rel_c, pos_coords, n_frames),
                _pool_token_attn_to_frames(rel_r, pos_coords, n_frames),
            )

        (attn_c, attn_r), hook_ms = timed(device, _stub_p8_hook)
        return attn_c, attn_r, float(hook_ms)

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

    def _real_p8_hook() -> tuple[list[float], list[float]]:
        collector = CrossModalAttentionCollector(
            backend._lm_layers, backend._attn_layer_indices, seq_len, vis_pos.cpu(), query_pos, vis_end
        )
        with collector:
            backend.score_mcq(item, tokens, ds, coords, tpr=4, fixed_grid_thw=None)
        rel_c, _ = collector.aggregate(sink_beta=float(sink_beta))
        rel_r, _ = collector.aggregate(sink_beta=0.0)
        return (
            _pool_token_attn_to_frames(rel_c, pos_coords, n_frames),
            _pool_token_attn_to_frames(rel_r, pos_coords, n_frames),
        )

    (attn_c, attn_r), hook_ms = timed(device, _real_p8_hook)
    return attn_c, attn_r, float(hook_ms)


def _encode_rect_128(
    backend: Any,
    frames: Tensor,
    patch_size: int,
    device: torch.device,
) -> tuple[Tensor, list[Tensor] | None, Tensor, float]:
    rect = resize_frames_rectangular(frames, target_tokens_per_frame=128, patch_size=patch_size, merge_size=2)
    (tok, ds, coords, _hw), v_ms = timed(device, lambda r=rect: backend.encode_rect(r, native_video=False))
    return tok, ds, coords, float(v_ms)


def _build_p8_bundle(
    video_path: str,
    gop_index: GOPIndex,
    backend: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    from jepacodec.benchmarks.real_video import LetterboxMeta, letterbox_frames_with_meta  # noqa: PLC0415

    dur = float(gop_index.duration_sec)
    p8_ts, p8_mask, p8_uniq, p8_rpf, _meta = build_packed_uniform_plan(
        gop_index.height, gop_index.width, args.native_size, args.grid, 0.5, dur, PACKED_TARGET_REGIONS
    )
    p8_raw, p8_st = _decode_video_frames(
        video_path,
        p8_ts,
        max_side=max(768, int(args.native_size)),
        gop_index=gop_index,
        seek_penalty_frames=float(args.seek_penalty_frames),
        dry_run_stub=bool(args.dry_run_stub),
    )
    p8_512, _ = letterbox_frames_with_meta(p8_raw, args.native_size)
    (tok, ds, coords), v_ms = timed(
        device, lambda f=p8_512, m=p8_mask: _encode_sparse_u8(backend, f, m, args.grid, device)
    )
    return {
        "tokens": tok,
        "deepstack": ds,
        "coords": coords,
        "tpr": 4,
        "n_visual_tokens": int(tok.shape[0] * 4),
        "stats": p8_st,
        "vision_ms": float(v_ms),
        "requested_timestamps_sec": [float(t) for t in p8_ts],
        "unique_frames": int(p8_uniq),
        "regions_per_frame": int(p8_rpf),
    }


def _build_periph_encoder(args: argparse.Namespace, device: torch.device) -> Any:
    if args.dry_run_stub:
        return StubPeripheralEncoder(dim=int(args.stub_dim), seed=int(args.seed))
    return SigLIPPeripheralEncoder(model_id=str(args.siglip_model_id), device=device)  # pragma: no cover


# --------------------------------------------------------------------------------------
# Batch 5B.0: 8-Action Counterfactual Confound Audit + P8 Attention Hook
# --------------------------------------------------------------------------------------


def _read_5b0_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    by_id: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        by_id[str(r["example_id"])] = r
    return list(by_id.values())


def run_stage_5b0(
    groups: Sequence[Sequence[Any]],
    backend: Any,
    gop_cache: dict[str, GOPIndex],
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rec_path = out_dir / "phase5b0_records.jsonl"
    existing = _read_5b0_records(rec_path) if args.resume else []
    done = {str(r["example_id"]) for r in existing}
    if not args.resume and rec_path.exists():
        rec_path.unlink()

    records = list(existing)
    n_new = 0
    max_side_dec = max(768, int(args.native_size))

    with rec_path.open("a", encoding="utf-8", newline="\n") as fh:
        for gi, grp in enumerate(groups):
            pending = [it for it in grp if str(it.example_id) not in done]
            if not pending:
                continue

            v0 = grp[0]
            vid = str(v0.video_id)
            vp = str(v0.video_path)
            gop = gop_cache.get(vid) or build_gop_index(vp)
            gop_cache[vid] = gop
            dur = float(gop.duration_sec)

            # Shared U8 bundle
            u8_ts = uniform_timestamps(dur, 8)
            u8_fr, u8_st = _decode_video_frames(
                vp, u8_ts, max_side=max_side_dec, gop_index=gop,
                seek_penalty_frames=float(args.seek_penalty_frames), dry_run_stub=bool(args.dry_run_stub),
            )
            u8_tok, u8_ds, u8_coords, u8_v_ms = _encode_rect_128(backend, u8_fr, args.patch_size, device)

            # Shared P8 bundle
            p8 = _build_p8_bundle(vp, gop, backend, args, device)
            p8_ts = p8["requested_timestamps_sec"]

            # Precompute all 8 matched action bundles: 4 identical global anchors (0,2,5,7) + 4 burst around u8_ts[k]
            anc_ts = [u8_ts[i] for i in U8_ANCHOR_IDXS]
            anc_fr = u8_fr[list(U8_ANCHOR_IDXS)]
            delta = dur / 8.0
            action_bundles: list[dict[str, Any]] = []
            for k in range(8):
                b_ts = burst_around_center(u8_ts[k], delta, dur)
                b_fr, b_st = _decode_video_frames(
                    vp, b_ts, max_side=max_side_dec, gop_index=gop,
                    seek_penalty_frames=float(args.seek_penalty_frames), dry_run_stub=bool(args.dry_run_stub),
                )
                comb_ts, comb_fr = _sort_frame_bundle(anc_ts, anc_fr, b_ts, b_fr)
                tot_st = _merge_stats_full(u8_st, b_st)
                tok_k, ds_k, coords_k, v_ms_k = _encode_rect_128(backend, comb_fr, args.patch_size, device)
                action_bundles.append(
                    {
                        "k": k,
                        "tokens": tok_k,
                        "deepstack": ds_k,
                        "coords": coords_k,
                        "n_visual_tokens": int(tok_k.shape[0]),
                        "vision_ms": v_ms_k,
                        "requested_timestamps_sec": comb_ts,
                        "burst_timestamps_sec": b_ts,
                        "burst_actual_ts": list(b_st.actual_timestamps_sec),
                        "stats": tot_st,
                        "burst_decode_ms": float(b_st.decode_ms),
                    }
                )

            for it in pending:
                ref_win = _get_ref_window(it)
                has_explicit_ts = bool(parse_explicit_timestamps(it.question, dur))
                meta = getattr(it, "metadata", None) or {}
                ans_idx = int(it.answer_idx)

                # U8 clean + attention hook
                u8_out, u8_llm_ms = timed(
                    device, lambda: backend.score_mcq(it, u8_tok, u8_ds, u8_coords, 1, None)
                )
                u8_attn_c, u8_attn_r, u8_hook_total_ms = _run_u8_attention_hook(
                    backend, it, u8_tok, u8_ds, u8_coords, 8, float(args.sink_beta), device
                )
                u8_pred = int(max(range(len(u8_out["logprobs"])), key=lambda i: u8_out["logprobs"][i]))
                u8_peak_k = int(max(range(len(u8_attn_c)), key=lambda i: u8_attn_c[i]))
                u8_raw_peak_k = int(max(range(len(u8_attn_r)), key=lambda i: u8_attn_r[i]))

                # P8 clean + raster-expanded tpr=4 attention hook
                p8_out, p8_llm_ms = timed(
                    device,
                    lambda: backend.score_mcq(it, p8["tokens"], p8["deepstack"], p8["coords"], 4, None),
                )
                p8_attn_c, p8_attn_r, p8_hook_total_ms = _run_p8_attention_hook(
                    backend, it, p8["tokens"], p8["deepstack"], p8["coords"], len(p8_ts), float(args.sink_beta), device
                )
                p8_pred = int(max(range(len(p8_out["logprobs"])), key=lambda i: p8_out["logprobs"][i]))
                p8_peak_f = int(max(range(len(p8_attn_c)), key=lambda i: p8_attn_c[i]))
                p8_peak_ts = float(p8_ts[p8_peak_f])
                p8_peak_bin = int(min(range(8), key=lambda k: abs(u8_ts[k] - p8_peak_ts)))

                # Score all 8 matched actions
                act_correct: list[int] = []
                act_logprobs: list[list[float]] = []
                act_margins: list[float] = []
                act_entropies: list[float] = []
                act_ref_hit: list[bool | None] = []
                act_llm_ms: list[float] = []
                for ab in action_bundles:
                    out_k, llm_ms_k = timed(
                        device,
                        lambda b=ab: backend.score_mcq(it, b["tokens"], b["deepstack"], b["coords"], 1, None),
                    )
                    lp_k = [float(v) for v in out_k["logprobs"]]
                    pred_k = int(max(range(len(lp_k)), key=lambda i: lp_k[i]))
                    m_k, e_k, _ = _choice_stats(lp_k)
                    hit_k, _ = _ref_proximity(ab["burst_actual_ts"], ref_win, tol_sec=REF_HIT_TOL_SEC)
                    act_correct.append(int(pred_k == ans_idx))
                    act_logprobs.append(lp_k)
                    act_margins.append(float(m_k))
                    act_entropies.append(float(e_k))
                    act_ref_hit.append(hit_k)
                    act_llm_ms.append(float(llm_ms_k))

                rec = {
                    "example_id": str(it.example_id),
                    "video_id": vid,
                    "dataset": str(it.dataset),
                    "category": str(meta.get("category") or meta.get("topic_category") or "-"),
                    "task": str(it.task),
                    "answer_idx": ans_idx,
                    "duration_sec": dur,
                    "ref_start_sec": float(ref_win[0]) if ref_win is not None else None,
                    "ref_end_sec": float(ref_win[1]) if ref_win is not None else None,
                    "strict_short_ref": _is_strict_short(ref_win),
                    "has_explicit_ts": has_explicit_ts,
                    "u8_correct": int(u8_pred == ans_idx),
                    "u8_logprobs": [float(v) for v in u8_out["logprobs"]],
                    "u8_llm_ms": float(u8_llm_ms),
                    "u8_vision_ms": float(u8_v_ms),
                    "u8_attn_hook_ms": float(max(0.0, u8_hook_total_ms - u8_llm_ms)),
                    "u8_attn_contrastive": u8_attn_c,
                    "u8_attn_raw": u8_attn_r,
                    "u8_peak_k": u8_peak_k,
                    "u8_raw_peak_k": u8_raw_peak_k,
                    "p8_correct": int(p8_pred == ans_idx),
                    "p8_logprobs": [float(v) for v in p8_out["logprobs"]],
                    "p8_llm_ms": float(p8_llm_ms),
                    "p8_vision_ms": float(p8["vision_ms"]),
                    "p8_attn_hook_ms": float(max(0.0, p8_hook_total_ms - p8_llm_ms)),
                    "p8_timestamps_sec": p8_ts,
                    "p8_attn_contrastive": p8_attn_c,
                    "p8_attn_raw": p8_attn_r,
                    "p8_peak_f": p8_peak_f,
                    "p8_peak_ts": p8_peak_ts,
                    "p8_peak_bin": p8_peak_bin,
                    "action_correct": act_correct,
                    "action_logprobs": act_logprobs,
                    "action_margins": act_margins,
                    "action_entropies": act_entropies,
                    "action_ref_hit_actual": act_ref_hit,
                    "action_burst_decode_ms": [float(ab["burst_decode_ms"]) for ab in action_bundles],
                    "action_vision_ms": [float(ab["vision_ms"]) for ab in action_bundles],
                    "action_llm_ms": act_llm_ms,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records.append(rec)
                done.add(rec["example_id"])
                n_new += 1

            fh.flush()
            del action_bundles, u8_fr, u8_tok, u8_ds, u8_coords, p8
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if (gi + 1) % 5 == 0 or (gi + 1) == len(groups):
                print(f"[5B.0 {gi + 1}/{len(groups)} videos] records={len(records)} (+{n_new})", flush=True)

    summary = summarize_5b0(records)
    return records, summary


def _collapse_diagnostics(records: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    by_vid: dict[str, list[int]] = {}
    hist = [0] * 8
    for r in records:
        k = int(r[key])
        if 0 <= k < 8:
            hist[k] += 1
        by_vid.setdefault(str(r["video_id"]), []).append(k)
    n_uniq_list: list[float] = []
    modal_frac_list: list[float] = []
    for ks in by_vid.values():
        counts: dict[int, int] = {}
        for k in ks:
            counts[k] = counts.get(k, 0) + 1
        n_uniq_list.append(float(len(counts)))
        modal_frac_list.append(float(max(counts.values()) / len(ks)))
    return {
        "n_videos": len(by_vid),
        "n_unique_anchors_per_video": _mean_vals(n_uniq_list),
        "modal_anchor_frac": _mean_vals(modal_frac_list),
        "histogram_8": hist,
    }


def summarize_5b0(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0, "metrics": {}, "collapse": {}, "verdict": {"PASS_5B0": None}}

    by_vid: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_vid.setdefault(str(r["video_id"]), []).append(r)

    u8_vals = [float(r["u8_correct"]) for r in records]
    p8_vals = [float(r["p8_correct"]) for r in records]
    s44_vals = [float(r["action_correct"][int(r["u8_peak_k"])]) for r in records]
    s44_raw_vals = [float(r["action_correct"][int(r["u8_raw_peak_k"])]) for r in records]
    p8_attn_vals = [float(r["action_correct"][int(r["p8_peak_bin"])]) for r in records]
    fixed0_vals = [float(r["action_correct"][0]) for r in records]
    rand8_vals = [sum(float(x) for x in r["action_correct"]) / 8.0 for r in records]
    oracle8_vals = [max(float(x) for x in r["action_correct"]) for r in records]

    # Exact within-video shuffled control: mean over all OTHER questions on the same video
    shuf_vals: list[float] = []
    for r in records:
        peers = [p for p in by_vid[str(r["video_id"])] if str(p["example_id"]) != str(r["example_id"])]
        if peers:
            shuf_vals.append(
                sum(float(r["action_correct"][int(p["u8_peak_k"])]) for p in peers) / float(len(peers))
            )

    metrics = {
        "U8": _mean_vals(u8_vals),
        "P8": _mean_vals(p8_vals),
        "S4+4_matched": _mean_vals(s44_vals),
        "S4+4_raw_matched": _mean_vals(s44_raw_vals),
        "P8_attn_matched": _mean_vals(p8_attn_vals),
        "Fixed_bin0": _mean_vals(fixed0_vals),
        "Exact_random_8": _mean_vals(rand8_vals),
        "Within_video_shuffled": _mean_vals(shuf_vals),
        "Oracle_8action": _mean_vals(oracle8_vals),
        "n_within_video_shuffled": len(shuf_vals),
    }

    s44_acc = metrics["S4+4_matched"]
    fix0_acc = metrics["Fixed_bin0"]
    shuf_acc = metrics["Within_video_shuffled"]
    vs_fix0 = (s44_acc - fix0_acc) if (s44_acc is not None and fix0_acc is not None) else None
    vs_shuf = (s44_acc - shuf_acc) if (s44_acc is not None and shuf_acc is not None) else None
    pass_fix0 = (vs_fix0 >= 0.02) if vs_fix0 is not None else False
    pass_shuf = (vs_shuf >= 0.02) if vs_shuf is not None else None
    overall_pass = bool(pass_fix0 and (pass_shuf is True)) if pass_shuf is not None else bool(pass_fix0)

    collapse = {
        "u8_contrastive": _collapse_diagnostics(records, "u8_peak_k"),
        "u8_raw": _collapse_diagnostics(records, "u8_raw_peak_k"),
        "p8_attn": _collapse_diagnostics(records, "p8_peak_bin"),
    }
    return {
        "n": len(records),
        "metrics": metrics,
        "collapse": collapse,
        "verdict": {
            "PASS_5B0": overall_pass,
            "s44_minus_fixed_bin0": vs_fix0,
            "s44_minus_within_video_shuffled": vs_shuf,
            "beats_fixed_bin0_by_2pp": bool(pass_fix0),
            "beats_shuffled_by_2pp": pass_shuf,
        },
    }


# --------------------------------------------------------------------------------------
# Batch 5B.1: Ingestion Benchmark + Zero-Qwen Retrieval Evaluation
# --------------------------------------------------------------------------------------


def _geom_coverage(index: VideoPeripheralIndex, items: Sequence[Any], tol_sec: float = REF_HIT_TOL_SEC) -> list[bool]:
    out: list[bool] = []
    for it in items:
        ref_win = _get_ref_window(it)
        if ref_win is None:
            continue
        hit, _ = _ref_proximity(index.timestamps_sec, ref_win, tol_sec=tol_sec)
        if hit is not None:
            out.append(bool(hit))
    return out


def _evaluate_retrieval_for_mode(
    groups: Sequence[Sequence[Any]],
    primary_indexes: dict[str, VideoPeripheralIndex],
    q_embs: dict[str, Tensor],
    choice_embs_by_id: dict[str, Tensor],
    *,
    query_mode: str,
    window_sec: float = 20.0,
    top_k: int = 5,
    n_frames: int = 8,
    seek_penalty_frames: float = 12.0,
    seed: int = 42,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    # Cache retrieved intervals per (video_id, query_example_id) for exact within-video shuffled control
    cand_cache: dict[tuple[str, str], list[CandidateInterval]] = {}

    for grp in groups:
        vid = str(grp[0].video_id)
        idx = primary_indexes[vid]
        for it in grp:
            eid = str(it.example_id)
            q_e = q_embs[eid]
            c_e = choice_embs_by_id[eid] if query_mode == "question_plus_choices" else None
            cands, _diag = retrieve_candidate_intervals(
                idx,
                q_e,
                choice_embs=c_e,
                window_sec=window_sec,
                top_k=top_k,
                cost_lambda=0.0,
                n_frames_per_interval=n_frames,
                seek_penalty_frames=seek_penalty_frames,
            )
            cand_cache[(vid, eid)] = cands

    for grp in groups:
        vid = str(grp[0].video_id)
        idx = primary_indexes[vid]
        dur = float(idx.duration_sec)
        for it in grp:
            eid = str(it.example_id)
            ref_win = _get_ref_window(it)
            if ref_win is None:
                continue
            has_ts = bool(parse_explicit_timestamps(it.question, dur))
            strict_s = _is_strict_short(ref_win)
            cands = cand_cache[(vid, eid)]

            def _hits_for(cand_list: Sequence[CandidateInterval]) -> tuple[list[bool], list[bool], float]:
                ov: list[bool] = []
                fr: list[bool] = []
                for c in cand_list:
                    ov.append(bool(_interval_overlaps(c.start_sec, c.end_sec, ref_win, tol_sec=0.0)))
                    pts = window_uniform_timestamps(c.start_sec, c.end_sec, n_frames)
                    fh, _ = _ref_proximity(pts, ref_win, tol_sec=REF_HIT_TOL_SEC)
                    fr.append(bool(fh))
                d0 = _interval_distance(cand_list[0].start_sec, cand_list[0].end_sec, ref_win) if cand_list else dur
                return ov, fr, float(d0 if d0 is not None else dur)

            ov, fr, d1 = _hits_for(cands)
            hit1_ov = bool(ov[0]) if ov else False
            hit3_ov = any(ov[:3])
            hit5_ov = any(ov[:5])
            hit1_fr = bool(fr[0]) if fr else False
            hit3_fr = any(fr[:3])
            hit5_fr = any(fr[:5])

            # Exact within-video shuffled control (exclude self)
            peers = [p for p in grp if str(p.example_id) != eid]
            shuf_ov: float | None = None
            shuf_fr: float | None = None
            if peers:
                po_vals: list[float] = []
                pf_vals: list[float] = []
                for p in peers:
                    pc = cand_cache[(vid, str(p.example_id))]
                    if pc:
                        po_vals.append(1.0 if _interval_overlaps(pc[0].start_sec, pc[0].end_sec, ref_win, 0.0) else 0.0)
                        pts_p = window_uniform_timestamps(pc[0].start_sec, pc[0].end_sec, n_frames)
                        fh_p, _ = _ref_proximity(pts_p, ref_win, tol_sec=REF_HIT_TOL_SEC)
                        pf_vals.append(1.0 if fh_p else 0.0)
                shuf_ov = _mean_vals(po_vals)
                shuf_fr = _mean_vals(pf_vals)

            # Deterministic 50-draw uniform random 20s window control
            w_eff = min(dur, window_sec) if dur > 0 else window_sec
            max_s = max(0.0, dur - w_eff)
            rng = random.Random(stable_seed("phase5b1-rand", vid, eid, seed))
            r_ov_vals: list[float] = []
            r_fr_vals: list[float] = []
            for _ in range(50):
                lo_r = rng.uniform(0.0, max_s) if max_s > 0 else 0.0
                hi_r = min(dur, lo_r + w_eff)
                r_ov_vals.append(1.0 if _interval_overlaps(lo_r, hi_r, ref_win, 0.0) else 0.0)
                pts_r = window_uniform_timestamps(lo_r, hi_r, n_frames)
                fh_r, _ = _ref_proximity(pts_r, ref_win, tol_sec=REF_HIT_TOL_SEC)
                r_fr_vals.append(1.0 if fh_r else 0.0)

            # Fixed-first control [0, min(20, dur)]
            f_hi = min(dur, w_eff) if dur > 0 else w_eff
            ff_ov = bool(_interval_overlaps(0.0, f_hi, ref_win, 0.0))
            ff_pts = window_uniform_timestamps(0.0, f_hi, n_frames)
            ff_fr, _ = _ref_proximity(ff_pts, ref_win, tol_sec=REF_HIT_TOL_SEC)

            rows.append(
                {
                    "has_explicit_ts": has_ts,
                    "strict_short_ref": strict_s,
                    "hit1_interval": float(hit1_ov),
                    "hit3_interval": float(hit3_ov),
                    "hit5_interval": float(hit5_ov),
                    "hit1_frame_5s": float(hit1_fr),
                    "hit3_frame_5s": float(hit3_fr),
                    "hit5_frame_5s": float(hit5_fr),
                    "min_dist_sec": float(d1),
                    "shuf_hit1_interval": shuf_ov,
                    "shuf_hit1_frame_5s": shuf_fr,
                    "rand_hit1_interval": _mean_vals(r_ov_vals),
                    "rand_hit1_frame_5s": _mean_vals(r_fr_vals),
                    "fixed_first_hit1_interval": float(ff_ov),
                    "fixed_first_hit1_frame_5s": float(bool(ff_fr)),
                }
            )

    by_subset: dict[str, dict[str, Any]] = {}
    for sub_name in SUBSET_NAMES:
        sub = [r for r in rows if _subset_match(sub_name, r["has_explicit_ts"], r["strict_short_ref"])]
        if not sub:
            by_subset[sub_name] = {"n": 0}
            continue
        by_subset[sub_name] = {
            "n": len(sub),
            "hit1_interval": _mean_vals([r["hit1_interval"] for r in sub]),
            "hit3_interval": _mean_vals([r["hit3_interval"] for r in sub]),
            "hit5_interval": _mean_vals([r["hit5_interval"] for r in sub]),
            "hit1_frame_5s": _mean_vals([r["hit1_frame_5s"] for r in sub]),
            "hit3_frame_5s": _mean_vals([r["hit3_frame_5s"] for r in sub]),
            "hit5_frame_5s": _mean_vals([r["hit5_frame_5s"] for r in sub]),
            "med_min_dist_sec": _median_vals([r["min_dist_sec"] for r in sub]),
            "shuf_hit1_interval": _mean_vals([r["shuf_hit1_interval"] for r in sub]),
            "shuf_hit1_frame_5s": _mean_vals([r["shuf_hit1_frame_5s"] for r in sub]),
            "rand_hit1_interval": _mean_vals([r["rand_hit1_interval"] for r in sub]),
            "rand_hit1_frame_5s": _mean_vals([r["rand_hit1_frame_5s"] for r in sub]),
            "fixed_first_hit1_interval": _mean_vals([r["fixed_first_hit1_interval"] for r in sub]),
            "fixed_first_hit1_frame_5s": _mean_vals([r["fixed_first_hit1_frame_5s"] for r in sub]),
        }
    return by_subset


def run_stage_5b1(
    groups: Sequence[Sequence[Any]],
    encoder: Any,
    gop_cache: dict[str, GOPIndex],
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, VideoPeripheralIndex], str]:
    per_mode_videos: dict[str, list[dict[str, Any]]] = {m: [] for m in INGESTION_MODES}
    per_mode_cov_hits: dict[str, list[bool]] = {m: [] for m in INGESTION_MODES}
    built_indexes: dict[str, dict[str, VideoPeripheralIndex]] = {m: {} for m in INGESTION_MODES}

    for gi, grp in enumerate(groups):
        v0 = grp[0]
        vid = str(v0.video_id)
        vp = str(v0.video_path)
        gop = gop_cache.get(vid) or build_gop_index(vp)
        gop_cache[vid] = gop

        for mode in INGESTION_MODES:
            idx = build_video_peripheral_index(
                vid,
                vp,
                encoder,
                ingestion_mode=mode,
                sample_fps=float(args.sample_fps),
                max_side=384,
                max_snap_disp_sec=float(args.max_snap_disp_sec),
                gop_index=gop,
                seek_penalty_frames=float(args.seek_penalty_frames),
            )
            built_indexes[mode][vid] = idx
            cov = _geom_coverage(idx, grp, tol_sec=REF_HIT_TOL_SEC)
            per_mode_cov_hits[mode].extend(cov)
            per_mode_videos[mode].append(
                {
                    "video_id": vid,
                    "duration_sec": idx.duration_sec,
                    "total_build_ms": idx.total_build_ms,
                    "decode_ms": idx.decode_stats.decode_ms,
                    "encode_ms": idx.encode_ms,
                    "gop_parse_ms": gop.parse_ms,
                    "n_decoded_frames": idx.decode_stats.n_decoded_frames,
                    "n_seeks": idx.decode_stats.n_seeks,
                    "video_packet_payload_bytes": idx.decode_stats.video_packet_payload_bytes,
                    "n_indexed_frames": len(idx.timestamps_sec),
                    "storage_bytes": idx.storage_bytes,
                    "storage_mib_per_hr": idx.storage_mib_per_hr,
                    "geom_cov_5s": _mean_vals([1.0 if h else 0.0 for h in cov]),
                    **idx.gap_stats,
                }
            )
        if (gi + 1) % 5 == 0 or (gi + 1) == len(groups):
            print(f"[5B.1 ingest {gi + 1}/{len(groups)} videos]", flush=True)

    mode_summaries: dict[str, dict[str, Any]] = {}
    for mode in INGESTION_MODES:
        vs = per_mode_videos[mode]
        cov_all = per_mode_cov_hits[mode]
        mode_summaries[mode] = {
            "n_videos": len(vs),
            "med_build_ms": _median_vals([v["total_build_ms"] for v in vs]),
            "med_decode_ms": _median_vals([v["decode_ms"] for v in vs]),
            "med_encode_ms": _median_vals([v["encode_ms"] for v in vs]),
            "med_gop_parse_ms": _median_vals([v["gop_parse_ms"] for v in vs]),
            "med_n_decoded_frames": _median_vals([v["n_decoded_frames"] for v in vs]),
            "med_n_seeks": _median_vals([v["n_seeks"] for v in vs]),
            "med_storage_mib_per_hr": _median_vals([v["storage_mib_per_hr"] for v in vs]),
            "mean_storage_mib_per_hr": _mean_vals([v["storage_mib_per_hr"] for v in vs]),
            "med_gap_sec": _median_vals([v["median_gap_sec"] for v in vs]),
            "p95_gap_sec": _median_vals([v["p95_gap_sec"] for v in vs]),
            "max_gap_sec": max((float(v["max_gap_sec"]) for v in vs), default=0.0),
            "mean_snapped_frac": _mean_vals([v["snapped_frac"] for v in vs]),
            "mean_abs_disp_sec": _mean_vals([v["mean_abs_disp_sec"] for v in vs]),
            "geom_cov_5s": (sum(1 for h in cov_all if h) / len(cov_all)) if cov_all else None,
            "n_ref_items": len(cov_all),
        }

    # Select primary index mode
    if args.index_mode != "auto":
        primary_mode = str(args.index_mode)
    else:
        eligible = [
            m for m in INGESTION_MODES
            if (mode_summaries[m]["geom_cov_5s"] is None or mode_summaries[m]["geom_cov_5s"] >= 0.95)
        ]
        pool = eligible if eligible else list(INGESTION_MODES)
        if eligible:
            primary_mode = min(pool, key=lambda m: float(mode_summaries[m]["med_build_ms"] or 1e18))
        else:
            primary_mode = max(
                pool,
                key=lambda m: (
                    float(mode_summaries[m]["geom_cov_5s"] or -1.0),
                    -float(mode_summaries[m]["med_build_ms"] or 1e18),
                ),
            )

    ingestion_report = {
        "sample_fps": float(args.sample_fps),
        "max_snap_disp_sec": float(args.max_snap_disp_sec),
        "primary_mode": primary_mode,
        "modes": mode_summaries,
        "per_video": per_mode_videos,
    }
    (out_dir / "phase5b1_ingestion.json").write_text(
        json.dumps(ingestion_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Encode all queries (question_only & question_plus_choices) once
    primary_indexes = built_indexes[primary_mode]
    all_items = [it for grp in groups for it in grp]
    q_texts = [str(it.question) for it in all_items]
    q_mat = encoder.encode_text(q_texts)
    q_embs = {str(it.example_id): q_mat[i] for i, it in enumerate(all_items)}

    choice_embs_by_id: dict[str, Tensor] = {}
    flat_choices: list[str] = []
    slices: list[tuple[str, int, int]] = []
    for it in all_items:
        cs = [str(c) for c in (it.choices or [])]
        slices.append((str(it.example_id), len(flat_choices), len(flat_choices) + len(cs)))
        flat_choices.extend(cs)
    if flat_choices:
        c_mat = encoder.encode_text(flat_choices)
        for eid, s, e in slices:
            choice_embs_by_id[eid] = c_mat[s:e]
    else:
        for eid, _, _ in slices:
            choice_embs_by_id[eid] = torch.empty((0, q_mat.shape[-1]), dtype=torch.float16)

    q_only_res = _evaluate_retrieval_for_mode(
        groups, primary_indexes, q_embs, choice_embs_by_id,
        query_mode="question_only", window_sec=20.0, top_k=5, n_frames=8,
        seek_penalty_frames=float(args.seek_penalty_frames), seed=int(args.seed),
    )
    q_choices_res = _evaluate_retrieval_for_mode(
        groups, primary_indexes, q_embs, choice_embs_by_id,
        query_mode="question_plus_choices", window_sec=20.0, top_k=5, n_frames=8,
        seek_penalty_frames=float(args.seek_penalty_frames), seed=int(args.seed),
    )

    # Explicit 5B.1 GO criteria verdict
    pm_sum = mode_summaries[primary_mode]
    geom_cov = pm_sum["geom_cov_5s"]
    storage_mib = pm_sum["med_storage_mib_per_hr"]
    ss_sub = q_only_res.get("strict_short_no_ts", {})
    all_sub = q_only_res.get("All", {})
    ref_sub = ss_sub if ss_sub.get("n", 0) > 0 else all_sub

    h1_fr = ref_sub.get("hit1_frame_5s")
    h3_fr = ref_sub.get("hit3_frame_5s")
    shuf_h1 = ref_sub.get("shuf_hit1_frame_5s")
    vs_shuf = (h1_fr - shuf_h1) if (h1_fr is not None and shuf_h1 is not None) else None

    criteria = {
        "geom_cov_ge_95pct": (geom_cov >= 0.95) if geom_cov is not None else None,
        "strict_short_no_ts_hit1_frame_ge_20pct": (h1_fr >= 0.20) if h1_fr is not None else None,
        "strict_short_no_ts_hit3_ge_40pct": (h3_fr >= 0.40) if h3_fr is not None else None,
        "top1_vs_shuffled_ge_8pp": (vs_shuf >= 0.08) if vs_shuf is not None else None,
        "storage_le_4mib_per_hr": (storage_mib <= 4.0) if storage_mib is not None else None,
    }
    go_vals = [v for v in criteria.values() if v is not None]
    verdict = {
        "GO_5B1": bool(go_vals and all(go_vals)),
        "primary_mode": primary_mode,
        "eval_subset_used": "strict_short_no_ts" if ss_sub.get("n", 0) > 0 else "All",
        "geom_cov_5s": geom_cov,
        "hit1_frame_5s": h1_fr,
        "hit3_frame_5s": h3_fr,
        "top1_vs_shuffled": vs_shuf,
        "med_storage_mib_per_hr": storage_mib,
        "criteria": criteria,
    }

    retrieval_report = {
        "primary_mode": primary_mode,
        "question_only": q_only_res,
        "question_plus_choices": q_choices_res,
        "verdict": verdict,
    }
    (out_dir / "phase5b1_retrieval.json").write_text(
        json.dumps(retrieval_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return ingestion_report, retrieval_report, primary_indexes, primary_mode


# --------------------------------------------------------------------------------------
# Batch 5B.2: 13 One-Pass Frozen Qwen3-VL Arms + Gate B / Gate D
# --------------------------------------------------------------------------------------


def _p8_sim_features(
    index: VideoPeripheralIndex,
    query_emb: Tensor,
    p8_ts: Sequence[float],
    interval_center_sec: float,
    top1_sim: float,
) -> tuple[float, float]:
    """Return ``(sim_vs_p8_anchors, dist_to_nearest_p8_anchor_sec)``."""
    if not p8_ts:
        return 0.0, 0.0
    dist_p8 = min(abs(float(interval_center_sec) - float(t)) for t in p8_ts)
    if index.embeddings.numel() == 0 or not index.timestamps_sec:
        return 0.0, float(dist_p8)
    embs_f = F.normalize(index.embeddings.float().cpu(), dim=-1, eps=1e-6)
    q_f = F.normalize(query_emb.float().cpu().reshape(-1), dim=-1, eps=1e-6)
    sims = embs_f @ q_f
    p8_idxs = [min(range(len(index.timestamps_sec)), key=lambda i: abs(index.timestamps_sec[i] - t)) for t in p8_ts]
    max_p8_sim = max(float(sims[i].item()) for i in p8_idxs)
    return float(top1_sim - max_p8_sim), float(dist_p8)


def _make_5b2_record(
    item: Any,
    video_id: str,
    dur: float,
    arm: str,
    logprobs: Sequence[float],
    *,
    final_visual_tokens: int,
    stats: DecodeStats,
    requested_timestamps_sec: Sequence[float],
    vision_ms: float,
    llm_ms: float,
    query_encode_ms: float,
    retrieve_ms: float,
    index_build_ms: float,
    anchor_decode_ms: float,
    ref_win_metrics: tuple[float, float] | None,
    has_explicit_ts: bool,
    retrieval_feats: dict[str, float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = getattr(item, "metadata", None) or {}
    lp = [float(v) for v in logprobs]
    pred_idx = int(max(range(len(lp)), key=lambda i: lp[i])) if lp else -1
    ans_idx = int(item.answer_idx)
    margin, entropy, top1_prob = _choice_stats(lp)

    ref_hit_actual, ref_min_dist_actual = _ref_proximity(
        stats.actual_timestamps_sec, ref_win_metrics, tol_sec=REF_HIT_TOL_SEC
    )
    ref_hit_req, _ = _ref_proximity(requested_timestamps_sec, ref_win_metrics, tol_sec=REF_HIT_TOL_SEC)
    rs = float(ref_win_metrics[0]) if ref_win_metrics is not None else None
    re_ = float(ref_win_metrics[1]) if ref_win_metrics is not None else None
    r_dur = (re_ - rs) if (rs is not None and re_ is not None) else None
    r_frac = (r_dur / max(dur, 1e-6)) if r_dur is not None else None
    short_ref = bool((r_dur <= 60.0) or (r_frac <= 0.05)) if (r_dur is not None and r_frac is not None) else None
    strict_short = bool(r_dur <= 60.0) if r_dur is not None else None

    rf = retrieval_feats or {}
    rec: dict[str, Any] = {
        "example_id": str(item.example_id),
        "video_id": video_id,
        "dataset": str(item.dataset),
        "category": str(meta.get("category") or meta.get("topic_category") or "-"),
        "task": str(it_task := str(item.task)),
        "arm": arm,
        "answer_idx": ans_idx,
        "pred_idx": pred_idx,
        "correct": int(pred_idx == ans_idx),
        "cand_logprobs": lp,
        "margin": float(margin),
        "entropy": float(entropy),
        "top1_prob": float(top1_prob),
        "final_visual_tokens": int(final_visual_tokens),
        **_stats_dict(stats),
        "requested_timestamps_sec": [float(t) for t in requested_timestamps_sec],
        "vision_ms": float(vision_ms),
        "llm_ms": float(llm_ms),
        "query_encode_ms": float(query_encode_ms),
        "retrieve_ms": float(retrieve_ms),
        "index_build_ms": float(index_build_ms),
        "anchor_decode_ms": float(anchor_decode_ms),
        "ref_start_sec": rs,
        "ref_end_sec": re_,
        "ref_duration_sec": r_dur,
        "duration_sec": float(dur),
        "ref_frac": r_frac,
        "short_ref": short_ref,
        "strict_short_ref": strict_short,
        "has_explicit_ts": bool(has_explicit_ts),
        "ref_hit_actual": ref_hit_actual,
        "ref_hit_requested": ref_hit_req,
        "ref_min_dist_actual_sec": ref_min_dist_actual,
        "top1_sim": rf.get("top1_sim"),
        "sim_margin_1_2": rf.get("sim_margin_1_2"),
        "sim_zscore_top1": rf.get("sim_zscore_top1"),
        "sim_vs_p8_anchors": rf.get("sim_vs_p8_anchors"),
        "dist_to_nearest_p8_anchor_sec": rf.get("dist_to_nearest_p8_anchor_sec"),
        "gop_est_decoded_frames": rf.get("gop_est_decoded_frames"),
        "n_high_sim_intervals": rf.get("n_high_sim_intervals"),
    }
    del it_task
    if extra:
        rec.update(extra)
    return rec


def run_stage_5b2(
    groups: Sequence[Sequence[Any]],
    backend: Any,
    encoder: Any,
    gop_cache: dict[str, GOPIndex],
    primary_indexes: dict[str, VideoPeripheralIndex],
    primary_mode: str,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rec_path = out_dir / "phase5b2_records.jsonl"
    existing = p2f.read_records(rec_path) if args.resume else []
    done = {(str(r["example_id"]), str(r["arm"])) for r in existing}
    if not args.resume and rec_path.exists():
        rec_path.unlink()

    records = list(existing)
    n_new = 0
    max_side_dec = max(768, int(args.native_size))
    idx_mode = primary_mode if primary_mode in INGESTION_MODES else "rap_snapped"

    with rec_path.open("a", encoding="utf-8", newline="\n") as fh:
        for gi, grp in enumerate(groups):
            pending_items: list[tuple[Any, list[str]]] = []
            need_arms: set[str] = set()
            for it in grp:
                has_ref = _get_ref_window(it) is not None
                it_arms = [
                    a for a in PHASE5B2_ARMS
                    if (str(it.example_id), a) not in done
                    and (a not in ORACLE_5B2_ARMS or has_ref)
                    and (a != "Index_shuffled" or len(grp) >= 2)
                ]
                if it_arms:
                    pending_items.append((it, it_arms))
                    need_arms.update(it_arms)
            if not pending_items:
                continue

            v0 = grp[0]
            vid = str(v0.video_id)
            vp = str(v0.video_path)
            gop = gop_cache.get(vid) or build_gop_index(vp)
            gop_cache[vid] = gop
            dur = float(gop.duration_sec)

            # Reuse primary index from 5B.1 if available, otherwise build now
            if vid in primary_indexes:
                v_idx = primary_indexes[vid]
            else:
                v_idx = build_video_peripheral_index(
                    vid, vp, encoder, ingestion_mode=idx_mode,
                    sample_fps=float(args.sample_fps), max_side=384,
                    max_snap_disp_sec=float(args.max_snap_disp_sec),
                    gop_index=gop, seek_penalty_frames=float(args.seek_penalty_frames),
                )
                primary_indexes[vid] = v_idx

            # Shared P8 bundle (also used for P8 anchor proximity features)
            p8 = _build_p8_bundle(vp, gop, backend, args, device)
            p8_ts = p8["requested_timestamps_sec"]

            # Shared 4 global anchors (cached per video for fair Gate D amortization!)
            u4_ts = uniform_timestamps(dur, 4)
            u4_fr, u4_st = _decode_video_frames(
                vp, u4_ts, max_side=max_side_dec, gop_index=gop,
                seek_penalty_frames=float(args.seek_penalty_frames), dry_run_stub=bool(args.dry_run_stub),
            )

            # Pre-encode all questions on this video (for Index_shuffled mismatching)
            grp_q_embs: dict[str, Tensor] = {}
            grp_q_enc_ms: dict[str, float] = {}
            for it in grp:
                t0_q = time.perf_counter()
                qe = encoder.encode_text([str(it.question)])[0]
                grp_q_enc_ms[str(it.example_id)] = (time.perf_counter() - t0_q) * 1000.0
                grp_q_embs[str(it.example_id)] = qe

            def _eval_rect_arm(
                it: Any,
                arm: str,
                ts_req: Sequence[float],
                *,
                use_gop_dp: bool,
                q_enc_ms: float,
                ret_ms: float,
                has_ts: bool,
                ref_win: tuple[float, float] | None,
                r_feats: dict[str, float] | None,
                combine_u4: bool = False,
                uses_index: bool = True,
                extra: dict[str, Any] | None = None,
            ) -> dict[str, Any]:
                gop_arg = gop if use_gop_dp else None
                loc_fr, loc_st = _decode_video_frames(
                    vp, ts_req, max_side=max_side_dec, gop_index=gop_arg,
                    seek_penalty_frames=float(args.seek_penalty_frames), dry_run_stub=bool(args.dry_run_stub),
                )
                loc_hit_act, loc_min_dist_act = _ref_proximity(
                    loc_st.actual_timestamps_sec, ref_win, tol_sec=REF_HIT_TOL_SEC
                )
                if combine_u4:
                    comb_ts, comb_fr = _sort_frame_bundle(u4_ts, u4_fr, ts_req, loc_fr)
                    tot_st = _merge_stats_full(u4_st, loc_st)
                    # Keep actual timestamps sorted alongside comb_ts for clean accuracy checks
                    anc_dec_ms = float(u4_st.decode_ms)
                else:
                    comb_ts, comb_fr = [float(t) for t in ts_req], loc_fr
                    tot_st = loc_st
                    anc_dec_ms = 0.0
                tok, ds, coords, v_ms = _encode_rect_128(backend, comb_fr, args.patch_size, device)
                out, llm_ms = timed(device, lambda: backend.score_mcq(it, tok, ds, coords, 1, None))
                merged_extra: dict[str, Any] = {
                    "local_decode_ms": float(loc_st.decode_ms),
                    "local_ref_hit_actual": loc_hit_act,
                    "local_ref_min_dist_actual_sec": loc_min_dist_act,
                }
                if extra:
                    merged_extra.update(extra)
                return _make_5b2_record(
                    it, vid, dur, arm, out["logprobs"],
                    final_visual_tokens=int(tok.shape[0]),
                    stats=tot_st,
                    requested_timestamps_sec=comb_ts,
                    vision_ms=v_ms,
                    llm_ms=llm_ms,
                    query_encode_ms=q_enc_ms,
                    retrieve_ms=ret_ms,
                    index_build_ms=float(v_idx.total_build_ms) if uses_index else 0.0,
                    anchor_decode_ms=anc_dec_ms,
                    ref_win_metrics=ref_win,
                    has_explicit_ts=has_ts,
                    retrieval_feats=r_feats,
                    extra=merged_extra,
                )

            for it, it_arms in pending_items:
                eid = str(it.example_id)
                want = set(it_arms)
                ref_win = _get_ref_window(it)  # Post-hoc metrics + Oracle arms ONLY!
                parsed_ts = parse_explicit_timestamps(it.question, dur)
                has_explicit_ts = bool(parsed_ts)
                qe = grp_q_embs[eid]
                q_ms = grp_q_enc_ms[eid]

                def _ret_feats(cands: Sequence[CandidateInterval], diag: dict[str, float], q_vec: Tensor) -> dict[str, float]:
                    c0 = cands[0] if cands else None
                    c_sec = c0.center_sec if c0 is not None else 0.5 * dur
                    t1_sim = float(diag["top1_sim"])
                    sv_p8, d_p8 = _p8_sim_features(v_idx, q_vec, p8_ts, c_sec, t1_sim)
                    return {
                        "top1_sim": t1_sim,
                        "sim_margin_1_2": float(diag["sim_margin_1_2"]),
                        "sim_zscore_top1": float(diag["sim_zscore_top1"]),
                        "sim_vs_p8_anchors": sv_p8,
                        "dist_to_nearest_p8_anchor_sec": d_p8,
                        "gop_est_decoded_frames": float(c0.est_decoded_frames) if c0 is not None else 0.0,
                        "n_high_sim_intervals": float(diag["n_high_sim_intervals"]),
                    }

                new_recs: list[dict[str, Any]] = []

                # 1. P8
                if "P8" in want:
                    out_p8, llm_ms_p8 = timed(
                        device,
                        lambda: backend.score_mcq(it, p8["tokens"], p8["deepstack"], p8["coords"], 4, None),
                    )
                    new_recs.append(
                        _make_5b2_record(
                            it, vid, dur, "P8", out_p8["logprobs"],
                            final_visual_tokens=p8["n_visual_tokens"],
                            stats=p8["stats"],
                            requested_timestamps_sec=p8_ts,
                            vision_ms=p8["vision_ms"],
                            llm_ms=llm_ms_p8,
                            query_encode_ms=0.0,
                            retrieve_ms=0.0,
                            index_build_ms=0.0,
                            anchor_decode_ms=float(p8["stats"].decode_ms),
                            ref_win_metrics=ref_win,
                            has_explicit_ts=has_explicit_ts,
                        )
                    )

                # Retrieve base question-only 20s interval once when needed by Index8/Index4+4/Timestamp_seek
                need_q20 = bool(want & {"Index8", "Index4+4", "Timestamp_seek"})
                c20: list[CandidateInterval] = []
                d20: dict[str, float] = {}
                r20_ms = 0.0
                f20: dict[str, float] | None = None
                idx8_rec: dict[str, Any] | None = None
                if need_q20:
                    t0_r = time.perf_counter()
                    c20, d20 = retrieve_candidate_intervals(
                        v_idx, qe, window_sec=20.0, top_k=5, cost_lambda=0.0,
                        n_frames_per_interval=8, seek_penalty_frames=float(args.seek_penalty_frames),
                    )
                    r20_ms = (time.perf_counter() - t0_r) * 1000.0
                    f20 = _ret_feats(c20, d20, qe)

                # 2. Index8 (top-1 20s, 8 frames, question-only)
                if "Index8" in want or ("Timestamp_seek" in want and not has_explicit_ts):
                    ts8 = window_uniform_timestamps(c20[0].start_sec, c20[0].end_sec, 8) if c20 else uniform_timestamps(dur, 8)
                    idx8_rec = _eval_rect_arm(
                        it, "Index8", ts8, use_gop_dp=False, q_enc_ms=q_ms, ret_ms=r20_ms,
                        has_ts=has_explicit_ts, ref_win=ref_win, r_feats=f20,
                    )
                    if "Index8" in want:
                        new_recs.append(idx8_rec)

                # 3. Index8_8s (top-1 8s, 8 frames)
                if "Index8_8s" in want:
                    t0_r = time.perf_counter()
                    c8, d8 = retrieve_candidate_intervals(
                        v_idx, qe, window_sec=8.0, top_k=5, cost_lambda=0.0,
                        n_frames_per_interval=8, seek_penalty_frames=float(args.seek_penalty_frames),
                    )
                    r8_ms = (time.perf_counter() - t0_r) * 1000.0
                    ts8s = window_uniform_timestamps(c8[0].start_sec, c8[0].end_sec, 8) if c8 else uniform_timestamps(dur, 8)
                    new_recs.append(
                        _eval_rect_arm(
                            it, "Index8_8s", ts8s, use_gop_dp=False, q_enc_ms=q_ms, ret_ms=r8_ms,
                            has_ts=has_explicit_ts, ref_win=ref_win, r_feats=_ret_feats(c8, d8, qe),
                        )
                    )

                # 4. Index4+4 (4 global anchors + 4 local frames from top-1 20s)
                if "Index4+4" in want:
                    loc4 = window_uniform_timestamps(c20[0].start_sec, c20[0].end_sec, 4) if c20 else uniform_timestamps(dur, 4)
                    new_recs.append(
                        _eval_rect_arm(
                            it, "Index4+4", loc4, use_gop_dp=False, q_enc_ms=q_ms, ret_ms=r20_ms,
                            has_ts=has_explicit_ts, ref_win=ref_win, r_feats=f20, combine_u4=True,
                        )
                    )

                # 5. Index4+2+2 (4 global anchors + 2 frames each from top-2 NMS-distinct 12s intervals)
                if "Index4+2+2" in want:
                    t0_r = time.perf_counter()
                    c12, d12 = retrieve_candidate_intervals(
                        v_idx, qe, window_sec=12.0, top_k=2, cost_lambda=0.0,
                        n_frames_per_interval=2, seek_penalty_frames=float(args.seek_penalty_frames),
                    )
                    r12_ms = (time.perf_counter() - t0_r) * 1000.0
                    loc_ts: list[float] = []
                    for ci in c12[:2]:
                        loc_ts.extend(window_uniform_timestamps(ci.start_sec, ci.end_sec, 2))
                    if len(loc_ts) < 4:
                        loc_ts.extend(uniform_timestamps(dur, 4 - len(loc_ts)))
                    new_recs.append(
                        _eval_rect_arm(
                            it, "Index4+2+2", loc_ts[:4], use_gop_dp=False, q_enc_ms=q_ms, ret_ms=r12_ms,
                            has_ts=has_explicit_ts, ref_win=ref_win, r_feats=_ret_feats(c12, d12, qe), combine_u4=True,
                        )
                    )

                # 6 & 7. Cost-aware GOP DP arms (exact frame count for each arm's GOP cost model)
                if "Index8_cost" in want:
                    t0_r = time.perf_counter()
                    cc8, dc8 = retrieve_candidate_intervals(
                        v_idx, qe, window_sec=20.0, top_k=5, cost_lambda=float(args.cost_lambda),
                        n_frames_per_interval=8, seek_penalty_frames=float(args.seek_penalty_frames),
                    )
                    rc8_ms = (time.perf_counter() - t0_r) * 1000.0
                    fc8 = _ret_feats(cc8, dc8, qe)
                    ts_c8 = window_uniform_timestamps(cc8[0].start_sec, cc8[0].end_sec, 8) if cc8 else uniform_timestamps(dur, 8)
                    new_recs.append(
                        _eval_rect_arm(
                            it, "Index8_cost", ts_c8, use_gop_dp=True, q_enc_ms=q_ms, ret_ms=rc8_ms,
                            has_ts=has_explicit_ts, ref_win=ref_win, r_feats=fc8,
                            extra={"rap_aligned_shift_sec": float(cc8[0].rap_aligned_shift_sec) if cc8 else 0.0},
                        )
                    )
                if "Index4+4_cost" in want:
                    t0_r = time.perf_counter()
                    cc4, dc4 = retrieve_candidate_intervals(
                        v_idx, qe, window_sec=20.0, top_k=5, cost_lambda=float(args.cost_lambda),
                        n_frames_per_interval=4, seek_penalty_frames=float(args.seek_penalty_frames),
                    )
                    rc4_ms = (time.perf_counter() - t0_r) * 1000.0
                    fc4 = _ret_feats(cc4, dc4, qe)
                    ts_c4 = window_uniform_timestamps(cc4[0].start_sec, cc4[0].end_sec, 4) if cc4 else uniform_timestamps(dur, 4)
                    new_recs.append(
                        _eval_rect_arm(
                            it, "Index4+4_cost", ts_c4, use_gop_dp=True, q_enc_ms=q_ms, ret_ms=rc4_ms,
                            has_ts=has_explicit_ts, ref_win=ref_win, r_feats=fc4, combine_u4=True,
                            extra={"rap_aligned_shift_sec": float(cc4[0].rap_aligned_shift_sec) if cc4 else 0.0},
                        )
                    )

                # 8. Index8_choices (symmetric question_plus_choices)
                if "Index8_choices" in want:
                    t0_qc = time.perf_counter()
                    ce = encoder.encode_text([str(c) for c in (it.choices or [])])
                    qc_ms = q_ms + (time.perf_counter() - t0_qc) * 1000.0
                    t0_r = time.perf_counter()
                    cqc, dqc = retrieve_candidate_intervals(
                        v_idx, qe, choice_embs=ce, window_sec=20.0, top_k=5, cost_lambda=0.0,
                        n_frames_per_interval=8, seek_penalty_frames=float(args.seek_penalty_frames),
                    )
                    rqc_ms = (time.perf_counter() - t0_r) * 1000.0
                    ts_qc = window_uniform_timestamps(cqc[0].start_sec, cqc[0].end_sec, 8) if cqc else uniform_timestamps(dur, 8)
                    new_recs.append(
                        _eval_rect_arm(
                            it, "Index8_choices", ts_qc, use_gop_dp=False, q_enc_ms=qc_ms, ret_ms=rqc_ms,
                            has_ts=has_explicit_ts, ref_win=ref_win, r_feats=_ret_feats(cqc, dqc, qe),
                        )
                    )

                # 9. Index_shuffled (deterministic within-video mismatched question; zero self-overlap)
                if "Index_shuffled" in want:
                    peers = [p for p in grp if str(p.example_id) != eid]
                    if peers:
                        rng_s = random.Random(stable_seed("phase5b2-shuf", vid, eid, int(args.seed)))
                        peer = peers[rng_s.randrange(len(peers))]
                        pe = grp_q_embs[str(peer.example_id)]
                        t0_r = time.perf_counter()
                        cs, ds_s = retrieve_candidate_intervals(
                            v_idx, pe, window_sec=20.0, top_k=5, cost_lambda=0.0,
                            n_frames_per_interval=8, seek_penalty_frames=float(args.seek_penalty_frames),
                        )
                        rs_ms = (time.perf_counter() - t0_r) * 1000.0
                        ts_sh = window_uniform_timestamps(cs[0].start_sec, cs[0].end_sec, 8) if cs else uniform_timestamps(dur, 8)
                        new_recs.append(
                            _eval_rect_arm(
                                it, "Index_shuffled", ts_sh, use_gop_dp=False, q_enc_ms=q_ms, ret_ms=rs_ms,
                                has_ts=has_explicit_ts, ref_win=ref_win, r_feats=_ret_feats(cs, ds_s, pe),
                                extra={"shuffled_from_example_id": str(peer.example_id)},
                            )
                        )

                # 10. Index_random (matched 8-frame random 20s interval; zero GT access)
                if "Index_random" in want:
                    w_eff = min(dur, 20.0) if dur > 0 else 20.0
                    max_s = max(0.0, dur - w_eff)
                    rng_r = random.Random(stable_seed("phase5b2-rand", vid, eid, int(args.seed)))
                    lo_r = rng_r.uniform(0.0, max_s) if max_s > 0 else 0.0
                    hi_r = min(dur, lo_r + w_eff)
                    ts_rand = window_uniform_timestamps(lo_r, hi_r, 8)
                    new_recs.append(
                        _eval_rect_arm(
                            it, "Index_random", ts_rand, use_gop_dp=False, q_enc_ms=0.0, ret_ms=0.0,
                            has_ts=has_explicit_ts, ref_win=ref_win, r_feats=None, uses_index=False,
                        )
                    )

                # 11. Timestamp_seek (explicit timestamp from question text ONLY; else identical to Index8)
                if "Timestamp_seek" in want:
                    if has_explicit_ts:
                        p_lo, p_hi = parsed_ts[0]
                        t_lo, t_hi = expand_window(p_lo, p_hi, 8.0, dur)
                        ts_ex = window_uniform_timestamps(t_lo, t_hi, 8)
                        new_recs.append(
                            _eval_rect_arm(
                                it, "Timestamp_seek", ts_ex, use_gop_dp=False, q_enc_ms=0.0, ret_ms=0.0,
                                has_ts=True, ref_win=ref_win, r_feats=None,
                                extra={"parsed_ts_window": [float(p_lo), float(p_hi)]},
                            )
                        )
                    else:
                        assert idx8_rec is not None
                        clone = dict(idx8_rec)
                        clone["arm"] = "Timestamp_seek"
                        new_recs.append(clone)

                # 12 & 13. Fixed-width Oracles (ONLY arms allowed to read ref_win!)
                if ref_win is not None:
                    ref_center = 0.5 * (ref_win[0] + ref_win[1])
                    if "Oracle_fixed8s" in want:
                        o_lo, o_hi = expand_window(ref_center - 4.0, ref_center + 4.0, 8.0, dur)
                        ts_o8 = window_uniform_timestamps(o_lo, o_hi, 8)
                        new_recs.append(
                            _eval_rect_arm(
                                it, "Oracle_fixed8s", ts_o8, use_gop_dp=False, q_enc_ms=0.0, ret_ms=0.0,
                                has_ts=has_explicit_ts, ref_win=ref_win, r_feats=None, uses_index=False,
                            )
                        )
                    if "Oracle_fixed20s" in want:
                        o_lo, o_hi = expand_window(ref_center - 10.0, ref_center + 10.0, 20.0, dur)
                        ts_o20 = window_uniform_timestamps(o_lo, o_hi, 8)
                        new_recs.append(
                            _eval_rect_arm(
                                it, "Oracle_fixed20s", ts_o20, use_gop_dp=False, q_enc_ms=0.0, ret_ms=0.0,
                                has_ts=has_explicit_ts, ref_win=ref_win, r_feats=None, uses_index=False,
                            )
                        )

                for r in new_recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    records.append(r)
                    done.add((str(r["example_id"]), str(r["arm"])))
                    n_new += 1

            fh.flush()
            del p8, u4_fr
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if (gi + 1) % 5 == 0 or (gi + 1) == len(groups):
                print(f"[5B.2 {gi + 1}/{len(groups)} videos] records={len(records)} (+{n_new})", flush=True)

    summary = summarize_5b2(records, n_boot=int(args.bootstrap_draws), seed=0)
    return records, summary


def _paired_5b2(
    rs_a: Sequence[dict[str, Any]],
    rs_b: Sequence[dict[str, Any]],
    n_boot: int,
    seed: int,
    subset: str,
) -> dict[str, Any] | None:
    fa = [r for r in rs_a if _subset_match(subset, bool(r.get("has_explicit_ts")), r.get("strict_short_ref"))]
    fb = [r for r in rs_b if _subset_match(subset, bool(r.get("has_explicit_ts")), r.get("strict_short_ref"))]
    if not fa or not fb:
        return None
    a_by = {str(r["example_id"]): r for r in fa}
    b_by = {str(r["example_id"]): r for r in fb}
    common = sorted(set(a_by) & set(b_by))
    if not common:
        return None
    try:
        ci = paired_video_bootstrap_ci(fa, fb, n_boot=int(n_boot), seed=int(seed))
    except ValueError:
        return None
    rec_err = sum(1 for eid in common if (not bool(b_by[eid]["correct"])) and bool(a_by[eid]["correct"]))
    reg_err = sum(1 for eid in common if bool(b_by[eid]["correct"]) and (not bool(a_by[eid]["correct"])))
    return {
        "subset": subset,
        **ci,
        "recoverable_errors": int(rec_err),
        "regressions": int(reg_err),
    }


def _gate_d_amortized(by_arm: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Fair amortized per-query latency at Q=1,2,4,8,16 with caching on both P8 and Index*."""
    p8_rs = by_arm.get("P8", [])
    p8_one_time = (_median_vals([r["decode_ms"] for r in p8_rs]) or 0.0) + (
        _median_vals([r["vision_ms"] for r in p8_rs]) or 0.0
    )
    p8_per_q = _median_vals([r["llm_ms"] for r in p8_rs]) or 0.0

    rows: list[dict[str, Any]] = []
    for arm in PHASE5B2_ARMS:
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        if arm == "P8":
            one_time = p8_one_time
            per_q = p8_per_q
        else:
            idx_build = _median_vals([r["index_build_ms"] for r in rs]) or 0.0
            anc_dec = _median_vals([r["anchor_decode_ms"] for r in rs]) or 0.0
            loc_dec = _median_vals(
                [float(r.get("local_decode_ms", max(0.0, r["decode_ms"] - r["anchor_decode_ms"]))) for r in rs]
            ) or 0.0
            one_time = idx_build + anc_dec
            per_q = (
                (_median_vals([r["query_encode_ms"] for r in rs]) or 0.0)
                + (_median_vals([r["retrieve_ms"] for r in rs]) or 0.0)
                + loc_dec
                + (_median_vals([r["vision_ms"] for r in rs]) or 0.0)
                + (_median_vals([r["llm_ms"] for r in rs]) or 0.0)
            )
        amort = {f"Q{q}": float(one_time / float(q) + per_q) for q in AMORT_QS}
        # Break-even Q vs P8: one_time/Q + per_q <= p8_one_time/Q + p8_per_q
        breakeven_q: float | None = None
        if arm != "P8":
            d_one = one_time - p8_one_time
            d_pq = p8_per_q - per_q
            if d_one <= 0.0 and d_pq >= 0.0:
                breakeven_q = 1.0
            elif d_one > 0.0 and d_pq > 0.0:
                breakeven_q = float(d_one / d_pq)
            else:
                breakeven_q = None
        rows.append(
            {
                "arm": arm,
                "one_time_ms": float(one_time),
                "per_query_ms": float(per_q),
                **amort,
                "breakeven_q_vs_p8": breakeven_q,
            }
        )
    return rows


def summarize_5b2(records: Sequence[dict[str, Any]], *, n_boot: int = 10000, seed: int = 0) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in PHASE5B2_ARMS}
    for r in records:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    arm_rows: list[dict[str, Any]] = []
    for arm in PHASE5B2_ARMS:
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        row: dict[str, Any] = {
            "arm": arm,
            "n": len(rs),
            "acc_All": _mean_vals([r["correct"] for r in rs]),
            "final_tok": _mean_vals([r["final_visual_tokens"] for r in rs]),
            "med_decode_ms": _median_vals([r["decode_ms"] for r in rs]),
            "med_n_seeks": _median_vals([r["n_seeks"] for r in rs]),
            "med_n_dec_frames": _median_vals([r["n_decoded_frames"] for r in rs]),
            "med_payload_mb": ((_median_vals([r["video_packet_payload_bytes"] for r in rs]) or 0.0) / 1e6),
            "med_vision_ms": _median_vals([r["vision_ms"] for r in rs]),
            "med_llm_ms": _median_vals([r["llm_ms"] for r in rs]),
            "med_query_encode_ms": _median_vals([r["query_encode_ms"] for r in rs]),
            "med_retrieve_ms": _median_vals([r["retrieve_ms"] for r in rs]),
            "med_max_ts_error_sec": _median_vals([r["max_ts_error_sec"] for r in rs]),
            "ref_hit_actual": _mean_vals([1.0 if r["ref_hit_actual"] else 0.0 for r in rs if r.get("ref_hit_actual") is not None]),
            "ref_hit_requested": _mean_vals([1.0 if r["ref_hit_requested"] else 0.0 for r in rs if r.get("ref_hit_requested") is not None]),
        }
        for sub_name in SUBSET_NAMES:
            sub = [r for r in rs if _subset_match(sub_name, bool(r.get("has_explicit_ts")), r.get("strict_short_ref"))]
            row[f"acc_{sub_name}"] = _mean_vals([r["correct"] for r in sub])
            row[f"n_{sub_name}"] = len(sub)
        arm_rows.append(row)

    gate_b_pairs = [
        ("Index8", "P8"),
        ("Index4+4", "P8"),
        ("Index4+2+2", "P8"),
        ("Index8", "Index_shuffled"),
        ("Index8", "Index_random"),
        ("Index8_cost", "Index8"),
        ("Index4+4_cost", "Index4+4"),
        ("Index8_choices", "Index8"),
        ("Index8_8s", "Index8"),
        ("Timestamp_seek", "Index8"),
        ("Oracle_fixed8s", "P8"),
        ("Oracle_fixed20s", "P8"),
    ]
    gate_b_checks: list[dict[str, Any]] = []
    for a, b in gate_b_pairs:
        for sub_name in SUBSET_NAMES:
            comp = _paired_5b2(by_arm.get(a, []), by_arm.get(b, []), n_boot=n_boot, seed=seed, subset=sub_name)
            if comp is not None:
                gate_b_checks.append({"a": a, "b": b, **comp})

    gate_d = _gate_d_amortized(by_arm)
    return {
        "arms": arm_rows,
        "gate_b_checks": gate_b_checks,
        "gate_d_amortized": gate_d,
    }


# --------------------------------------------------------------------------------------
# Markdown report formatting
# --------------------------------------------------------------------------------------


def format_phase5b_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    lines = [
        f"# Phase 5B Report ({meta['backend']})",
        "",
        f"- manifest: `{meta['manifest']}`",
        f"- stages: `{meta['stages']}` | items: {meta['n_items']} | videos: {meta['n_videos']} | wall_s: {meta['wall_s']:.1f}",
        "",
    ]

    s5b0 = summary.get("stage_5b0")
    if s5b0 and s5b0.get("n", 0) > 0:
        m0 = s5b0["metrics"]
        v0 = s5b0["verdict"]
        lines += [
            "## Batch 5B.0: 8-Action Counterfactual Audit",
            "",
            f"- **PASS_5B0**: `{v0.get('PASS_5B0')}` | S4+4_matched - Fixed_bin0 = {_fmt(v0.get('s44_minus_fixed_bin0'), '+.3f')} | "
            f"S4+4_matched - Within_video_shuffled = {_fmt(v0.get('s44_minus_within_video_shuffled'), '+.3f')}",
            "",
            "| Arm / Control | Acc |",
            "|---|---:|",
        ]
        for k in ("U8", "P8", "S4+4_matched", "S4+4_raw_matched", "P8_attn_matched", "Fixed_bin0", "Exact_random_8", "Within_video_shuffled", "Oracle_8action"):
            lines.append(f"| {k} | {_fmt(m0.get(k))} |")
        lines += ["", "| Selector | Unique Anchors/Vid | Modal Anchor Frac | Hist (0..7) |", "|---|---:|---:|---|"]
        for sel, cd in s5b0["collapse"].items():
            lines.append(f"| {sel} | {_fmt(cd['n_unique_anchors_per_video'], '.2f')} | {_fmt(cd['modal_anchor_frac'], '.3f')} | `{cd['histogram_8']}` |")
        lines.append("")

    s5b1_ing = summary.get("stage_5b1_ingestion")
    if s5b1_ing:
        lines += [
            "## Batch 5B.1: Ingestion Benchmark",
            "",
            f"- primary_mode: `{s5b1_ing['primary_mode']}` | sample_fps: `{s5b1_ing['sample_fps']}`",
            "",
            "| Mode | med build_ms | med decode_ms | med encode_ms | med dec_frames | med seeks | MiB/hr | med gap_s | p95 gap_s | geom_cov_5s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mode, ms in s5b1_ing["modes"].items():
            lines.append(
                f"| {mode} | {_fmt(ms['med_build_ms'], '.1f')} | {_fmt(ms['med_decode_ms'], '.1f')} | "
                f"{_fmt(ms['med_encode_ms'], '.1f')} | {_fmt(ms['med_n_decoded_frames'], '.1f')} | "
                f"{_fmt(ms['med_n_seeks'], '.1f')} | {_fmt(ms['med_storage_mib_per_hr'], '.2f')} | "
                f"{_fmt(ms['med_gap_sec'], '.2f')} | {_fmt(ms['p95_gap_sec'], '.2f')} | {_fmt(ms['geom_cov_5s'])} |"
            )
        lines.append("")

    s5b1_ret = summary.get("stage_5b1_retrieval")
    if s5b1_ret:
        vr = s5b1_ret["verdict"]
        lines += [
            "## Batch 5B.1: Zero-Qwen Retrieval",
            "",
            f"- **GO_5B1**: `{vr.get('GO_5B1')}` | mode=`{vr['primary_mode']}` | subset=`{vr['eval_subset_used']}` | "
            f"cov={_fmt(vr['geom_cov_5s'])} | hit1_frame_5s={_fmt(vr['hit1_frame_5s'])} | "
            f"hit3_frame_5s={_fmt(vr['hit3_frame_5s'])} | vs_shuf={_fmt(vr['top1_vs_shuffled'], '+.3f')}",
            "",
            "| Query Mode | Subset | N | Hit@1 (ov) | Hit@1 (fr±5s) | Hit@3 (fr±5s) | Hit@5 (fr±5s) | Shuf@1 | Rand@1 | First@1 | med dist_s |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for qm in ("question_only", "question_plus_choices"):
            for sub in SUBSET_NAMES:
                sr = s5b1_ret[qm].get(sub, {})
                if sr.get("n", 0) == 0:
                    continue
                lines.append(
                    f"| {qm} | {sub} | {sr['n']} | {_fmt(sr['hit1_interval'])} | {_fmt(sr['hit1_frame_5s'])} | "
                    f"{_fmt(sr['hit3_frame_5s'])} | {_fmt(sr['hit5_frame_5s'])} | "
                    f"{_fmt(sr['shuf_hit1_frame_5s'])} | {_fmt(sr['rand_hit1_frame_5s'])} | "
                    f"{_fmt(sr['fixed_first_hit1_frame_5s'])} | {_fmt(sr['med_min_dist_sec'], '.1f')} |"
                )
        lines.append("")

    s5b2 = summary.get("stage_5b2")
    if s5b2 and s5b2.get("arms"):
        lines += [
            "## Batch 5B.2: One-Pass Frozen Qwen3-VL Arms",
            "",
            "| Arm | N | All | no_ts | short_no_ts | exp_ts | tok | med dec_ms | seeks | dec_fr | payload_MB | vis_ms | llm_ms | hit_act | hit_req |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in s5b2["arms"]:
            lines.append(
                f"| {r['arm']} | {r['n']} | {_fmt(r['acc_All'])} | {_fmt(r['acc_no_explicit_ts'])} | "
                f"{_fmt(r['acc_strict_short_no_ts'])} | {_fmt(r['acc_explicit_ts'])} | "
                f"{_fmt(r['final_tok'], '.0f')} | {_fmt(r['med_decode_ms'], '.1f')} | "
                f"{_fmt(r['med_n_seeks'], '.1f')} | {_fmt(r['med_n_dec_frames'], '.1f')} | "
                f"{_fmt(r['med_payload_mb'], '.2f')} | {_fmt(r['med_vision_ms'], '.1f')} | "
                f"{_fmt(r['med_llm_ms'], '.1f')} | {_fmt(r['ref_hit_actual'])} | {_fmt(r['ref_hit_requested'])} |"
            )
        if s5b2["gate_b_checks"]:
            lines += [
                "",
                "## Gate B: Paired Video-Clustered Comparisons",
                "",
                "| A | B | Subset | Acc A | Acc B | Diff | CI95 | P(<=0) | Rec | Reg | V | Q |",
                "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
            ]
            for c in s5b2["gate_b_checks"]:
                lines.append(
                    f"| {c['a']} | {c['b']} | {c['subset']} | {c['acc_a']:.3f} | {c['acc_b']:.3f} | {c['diff']:+.3f} | "
                    f"[{c['ci95_lo']:+.3f}, {c['ci95_hi']:+.3f}] | {c['p_le_0']:.3f} | "
                    f"{c['recoverable_errors']} | {c['regressions']} | {c['n_videos']} | {c['n_questions']} |"
                )
        if s5b2["gate_d_amortized"]:
            lines += [
                "",
                "## Gate D: Amortized Multi-Query Cost (ms/query)",
                "",
                "| Arm | one_time_ms | per_q_ms | Q=1 | Q=2 | Q=4 | Q=8 | Q=16 | break-even Q vs P8 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in s5b2["gate_d_amortized"]:
                lines.append(
                    f"| {r['arm']} | {_fmt(r['one_time_ms'], '.1f')} | {_fmt(r['per_query_ms'], '.1f')} | "
                    f"{_fmt(r['Q1'], '.1f')} | {_fmt(r['Q2'], '.1f')} | {_fmt(r['Q4'], '.1f')} | "
                    f"{_fmt(r['Q8'], '.1f')} | {_fmt(r['Q16'], '.1f')} | {_fmt(r['breakeven_q_vs_p8'], '.2f')} |"
                )
        lines.append("")

    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--stages", type=str, default="5b0,5b1,5b2")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--siglip-model-id", type=str, default="google/siglip-base-patch16-224")
    ap.add_argument("--sample-fps", type=float, default=0.2)
    ap.add_argument("--index-mode", choices=("auto", "rap_snapped", "sequential", "fixed_5s"), default="auto")
    ap.add_argument("--max-snap-disp-sec", type=float, default=2.0)
    ap.add_argument("--cost-lambda", type=float, default=0.08)
    ap.add_argument("--seek-penalty-frames", type=float, default=12.0)
    ap.add_argument("--sink-beta", type=float, default=0.5)
    ap.add_argument("--max-items", type=int, default=0, help="0 = all items")
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--native-size", type=int, default=512)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--attn-layers", type=str, default="")
    ap.add_argument("--periph-chunk", type=int, default=32)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dry-run-stub", action="store_true")
    ap.add_argument("--stub-dim", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device("cpu" if args.dry_run_stub else args.device)
    stages = [s.strip().lower() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in ("5b0", "5b1", "5b2")]
    if bad:
        raise SystemExit(f"unknown stage(s) {bad}; valid: ['5b0', '5b1', '5b2']")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = p2f.load_manifest_items(args.manifest, force_direct=False)
    items = [it for it in items if not it.direct]
    if args.max_items and args.max_items > 0:
        items = items[: int(args.max_items)]
    if not items:
        raise SystemExit(f"no MCQ evaluation items found in {args.manifest}")

    # FAIL-CLOSED CHECK before loading models or running any stage!
    _validate_manifest_videos(items, bool(args.dry_run_stub))
    groups = p2f.group_by_video(items)

    need_qwen = bool(set(stages) & {"5b0", "5b2"})
    need_siglip = bool(set(stages) & {"5b1", "5b2"})

    backend = (
        (p5a.StubLongVideoBackend(args, device) if args.dry_run_stub else p5a.QwenLongVideoBackend(args, device))
        if need_qwen
        else None
    )
    encoder = _build_periph_encoder(args, device) if need_siglip else None

    gop_cache: dict[str, GOPIndex] = {}
    primary_indexes: dict[str, VideoPeripheralIndex] = {}
    primary_mode = str(args.index_mode) if args.index_mode != "auto" else "rap_snapped"

    t0 = time.perf_counter()
    summary: dict[str, Any] = {}

    if "5b0" in stages:
        assert backend is not None
        _recs_5b0, sum_5b0 = run_stage_5b0(groups, backend, gop_cache, args, device, out_dir)
        summary["stage_5b0"] = sum_5b0

    if "5b1" in stages:
        assert encoder is not None
        ing_path = out_dir / "phase5b1_ingestion.json"
        ret_path = out_dir / "phase5b1_retrieval.json"
        if args.resume and ing_path.exists() and ret_path.exists():
            ing_rep = json.loads(ing_path.read_text(encoding="utf-8"))
            ret_rep = json.loads(ret_path.read_text(encoding="utf-8"))
            primary_mode = str(ing_rep["primary_mode"])
        else:
            ing_rep, ret_rep, primary_indexes, primary_mode = run_stage_5b1(groups, encoder, gop_cache, args, out_dir)
        summary["stage_5b1_ingestion"] = ing_rep
        summary["stage_5b1_retrieval"] = ret_rep
    elif (out_dir / "phase5b1_ingestion.json").exists():
        ing_rep = json.loads((out_dir / "phase5b1_ingestion.json").read_text(encoding="utf-8"))
        summary["stage_5b1_ingestion"] = ing_rep
        if args.index_mode == "auto":
            primary_mode = str(ing_rep.get("primary_mode", primary_mode))

    if "5b2" in stages:
        assert backend is not None and encoder is not None
        _recs_5b2, sum_5b2 = run_stage_5b2(
            groups, backend, encoder, gop_cache, primary_indexes, primary_mode, args, device, out_dir
        )
        summary["stage_5b2"] = sum_5b2

    wall_s = time.perf_counter() - t0
    meta = {
        "manifest": str(args.manifest),
        "backend": backend.name if backend is not None else "retrieval_only",
        "stages": stages,
        "n_items": len(items),
        "n_videos": len(groups),
        "bootstrap_draws": int(args.bootstrap_draws),
        "seed": int(args.seed),
        "primary_mode": primary_mode,
        "wall_s": float(wall_s),
        "args": vars(args),
    }
    (out_dir / "phase5b_summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = format_phase5b_markdown(summary, meta)
    (out_dir / "phase5b_summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
