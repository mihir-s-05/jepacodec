"""Physical seek-and-decode profiling for targeted video timestamp acquisition.

Uses PyAV (``av``) with explicit packet demuxing (``container.demux(stream)`` + ``packet.decode()``)
so every physical seek, demuxed packet, compressed byte read, and decoded video frame (including
intervening GOP reference frames walked from the nearest preceding keyframe) is counted accurately.
"""

from __future__ import annotations

from bisect import bisect_right
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import Tensor

__all__ = [
    "DecodeStats",
    "GOPIndex",
    "build_gop_index",
    "decode_sequential_sampled_with_stats",
    "decode_timestamps_with_stats",
    "estimate_access_cost",
    "plan_optimal_decode_runs",
    "probe_video_meta",
    "snap_timestamps_to_raps",
]


@dataclass
class DecodeStats:
    """Physical decode cost metrics for a single targeted timestamp fetch."""

    decode_ms: float
    n_requested_frames: int
    n_unique_decoded_frames: int
    n_seeks: int
    n_decoded_packets: int
    n_decoded_frames: int
    bytes_read: int
    actual_timestamps_sec: list[float]
    video_duration_sec: float
    orig_h: int
    orig_w: int
    video_packet_payload_bytes: int = 0
    n_distinct_actual_frames: int = 0
    max_ts_error_sec: float = 0.0
    n_fallback_frames: int = 0

    def __post_init__(self) -> None:
        if self.video_packet_payload_bytes == 0 and self.bytes_read != 0:
            self.video_packet_payload_bytes = int(self.bytes_read)
        elif self.bytes_read == 0 and self.video_packet_payload_bytes != 0:
            self.bytes_read = int(self.video_packet_payload_bytes)


@dataclass
class GOPIndex:
    """Demux-only random-access-point (GOP/keyframe) index for a video file."""

    video_path: str
    duration_sec: float
    start_sec: float
    time_base: float
    fps: float
    codec: str
    width: int
    height: int
    file_bytes: int
    n_packets: int
    rap_times_sec: list[float]
    rap_packet_indices: list[int]
    rap_byte_offsets: list[int]
    pkt_times_sec: list[float]
    pkt_cum_bytes: list[int]
    median_gop_sec: float
    p95_gop_sec: float
    parse_ms: float


def _stream_duration_sec(container: Any, stream: Any, av_mod: Any) -> float:
    tb = float(stream.time_base) if stream.time_base is not None else 0.0
    if stream.duration is not None and tb > 0.0:
        dur = float(stream.duration * tb)
        if dur > 0.0 and math.isfinite(dur):
            return dur
    if container.duration is not None:
        dur = float(container.duration / av_mod.time_base)
        if dur > 0.0 and math.isfinite(dur):
            return dur
    # Fallback estimate from frame count and frame rate
    fps = float(stream.average_rate or stream.guessed_rate or 0.0)
    n_frames = int(stream.frames or 0)
    if fps > 0.0 and n_frames > 0:
        return float(n_frames / fps)
    return 0.0


def _frame_to_rgb_ndarray(fr: Any, max_side: int) -> Any:
    """Convert a PyAV VideoFrame to RGB24 numpy array, optionally downscaling after decode."""
    w, h = int(fr.width), int(fr.height)
    if max_side > 0 and max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        dw = max(2, round(w * scale / 2.0) * 2)
        dh = max(2, round(h * scale / 2.0) * 2)
        max_even = max(2, (max_side // 2) * 2)
        dw = min(dw, max_even)
        dh = min(dh, max_even)
        return fr.reformat(width=dw, height=dh, format="rgb24").to_ndarray()
    return fr.to_ndarray(format="rgb24")


def _frame_abs_time(fr: Any, tb: float, fallback: float) -> float:
    if fr.time is not None:
        return float(fr.time)
    if fr.pts is not None and tb > 0.0:
        return float(fr.pts * tb)
    return float(fallback)


def probe_video_meta(video_path: str | Path) -> dict[str, Any]:
    """Fast container-header probe returning duration, dimensions, fps, codec, and file size."""
    import av  # noqa: PLC0415

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    file_bytes = int(path.stat().st_size)

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream found in {path}")
        stream = container.streams.video[0]
        codec_ctx = getattr(stream, "codec_context", None)
        width = int(getattr(stream, "width", 0) or (codec_ctx.width if codec_ctx is not None else 0))
        height = int(getattr(stream, "height", 0) or (codec_ctx.height if codec_ctx is not None else 0))
        fps = float(stream.average_rate or stream.guessed_rate or 0.0)
        duration_sec = _stream_duration_sec(container, stream, av)
        codec = str(getattr(codec_ctx, "name", None) or getattr(stream, "name", "") or "unknown")

    return {
        "duration_sec": float(duration_sec),
        "width": width,
        "height": height,
        "fps": float(fps),
        "codec": codec,
        "file_bytes": file_bytes,
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if q == 0.5:
        mid = n // 2
        return float(sorted_vals[mid] if (n % 2 == 1) else 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid]))
    idx = min(n - 1, max(0, int(math.ceil(q * n)) - 1))
    return float(sorted_vals[idx])


def build_gop_index(video_path: str | Path) -> GOPIndex:
    """Demux packet headers ONLY (zero pixel decoding) to build a :class:`GOPIndex`."""
    import av  # noqa: PLC0415

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    file_bytes = int(path.stat().st_size)

    t0 = time.perf_counter()
    pkts: list[tuple[float, int, bool]] = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream found in {path}")
        stream = container.streams.video[0]
        codec_ctx = getattr(stream, "codec_context", None)
        width = int(getattr(stream, "width", 0) or (codec_ctx.width if codec_ctx is not None else 0))
        height = int(getattr(stream, "height", 0) or (codec_ctx.height if codec_ctx is not None else 0))
        fps = float(stream.average_rate or stream.guessed_rate or 0.0)
        tb = float(stream.time_base) if stream.time_base is not None else 0.0
        start_pts = int(stream.start_time) if stream.start_time is not None else 0
        start_sec = float(start_pts * tb) if tb > 0.0 else 0.0
        duration_sec = _stream_duration_sec(container, stream, av)
        codec = str(getattr(codec_ctx, "name", None) or getattr(stream, "name", "") or "unknown")

        pkt_idx_fallback = 0
        for pkt in container.demux(stream):
            pkt_size = int(pkt.size or 0)
            if (pkt.dts is None and pkt.pts is None) or pkt_size <= 0:
                continue
            raw_ts = pkt.pts if pkt.pts is not None else pkt.dts
            if raw_ts is not None and tb > 0.0:
                pkt_t = max(0.0, float(raw_ts) * tb - start_sec)
            elif fps > 0.0:
                pkt_t = float(pkt_idx_fallback) / fps
            else:
                pkt_t = 0.0
            pkts.append((pkt_t, pkt_size, bool(pkt.is_keyframe)))
            pkt_idx_fallback += 1

    # Sort by presentation time so bisect_right works cleanly even with B-frame reordering.
    pkts.sort(key=lambda item: item[0])

    pkt_times_sec: list[float] = []
    pkt_cum_bytes: list[int] = []
    rap_times_sec: list[float] = []
    rap_packet_indices: list[int] = []
    rap_byte_offsets: list[int] = []
    cum_bytes = 0
    for idx, (pkt_t, pkt_size, is_kf) in enumerate(pkts):
        if is_kf:
            rap_times_sec.append(float(pkt_t))
            rap_packet_indices.append(int(idx))
            rap_byte_offsets.append(int(cum_bytes))
        cum_bytes += pkt_size
        pkt_times_sec.append(float(pkt_t))
        pkt_cum_bytes.append(int(cum_bytes))

    if duration_sec <= 0.0 and pkt_times_sec:
        duration_sec = float(pkt_times_sec[-1])

    if not rap_times_sec:
        rap_times_sec = [0.0]
        rap_packet_indices = [0]
        rap_byte_offsets = [0]

    gop_gaps: list[float] = []
    for i in range(len(rap_times_sec) - 1):
        gop_gaps.append(max(0.0, rap_times_sec[i + 1] - rap_times_sec[i]))
    if duration_sec > rap_times_sec[-1]:
        gop_gaps.append(max(0.0, duration_sec - rap_times_sec[-1]))
    gop_gaps.sort()
    median_gop_sec = _percentile(gop_gaps, 0.5)
    p95_gop_sec = _percentile(gop_gaps, 0.95)
    parse_ms = (time.perf_counter() - t0) * 1000.0

    return GOPIndex(
        video_path=str(path),
        duration_sec=float(duration_sec),
        start_sec=float(start_sec),
        time_base=float(tb),
        fps=float(fps),
        codec=codec,
        width=width,
        height=height,
        file_bytes=file_bytes,
        n_packets=len(pkts),
        rap_times_sec=rap_times_sec,
        rap_packet_indices=rap_packet_indices,
        rap_byte_offsets=rap_byte_offsets,
        pkt_times_sec=pkt_times_sec,
        pkt_cum_bytes=pkt_cum_bytes,
        median_gop_sec=float(median_gop_sec),
        p95_gop_sec=float(p95_gop_sec),
        parse_ms=float(parse_ms),
    )


def _clamp_sorted_unique(timestamps_sec: Sequence[float], duration_sec: float) -> list[float]:
    clamped: list[float] = []
    dur = max(0.0, float(duration_sec))
    for raw_t in timestamps_sec:
        t_val = float(raw_t)
        if not math.isfinite(t_val):
            t_val = 0.0
        if dur > 0.0:
            t_val = min(dur, max(0.0, t_val))
        else:
            t_val = max(0.0, t_val)
        clamped.append(t_val)
    return sorted(set(clamped))


def _solve_decode_runs_dp(
    gop: GOPIndex,
    timestamps_sec: Sequence[float],
    *,
    seek_penalty_frames: float = 12.0,
) -> dict[str, Any]:
    ts = _clamp_sorted_unique(timestamps_sec, gop.duration_sec)
    if not ts:
        return {
            "n_seeks": 0,
            "n_prefix_frames": 0,
            "est_decoded_frames": 0,
            "est_payload_bytes": 0,
            "est_cost_units": 0.0,
            "runs": [],
        }

    n_pkts = gop.n_packets
    raps = gop.rap_times_sec or [0.0]
    rap_pkts = gop.rap_packet_indices or [0]
    rap_bytes = gop.rap_byte_offsets or [0]
    pkt_ts = gop.pkt_times_sec
    pkt_cb = gop.pkt_cum_bytes
    pen = max(0.0, float(seek_penalty_frames))

    # Per-target packet position, preceding RAP, and prefix distance (in packets/frames).
    p_end: list[int] = []  # 1-indexed exclusive packet end covering target t_i
    prefix: list[int] = []
    start_rap_byte: list[int] = []
    end_bytes: list[int] = []
    for t_i in ts:
        if n_pkts > 0:
            pi = min(n_pkts, max(1, bisect_right(pkt_ts, t_i + 1e-6)))
            ri = min(len(raps) - 1, max(0, bisect_right(raps, t_i + 1e-6) - 1))
            pref_i = max(1, pi - rap_pkts[ri])
            rb_i = rap_bytes[ri]
            eb_i = pkt_cb[pi - 1]
        else:
            pi = 1
            pref_i = 1
            rb_i = 0
            eb_i = 0
        p_end.append(pi)
        prefix.append(pref_i)
        start_rap_byte.append(rb_i)
        end_bytes.append(eb_i)

    m = len(ts)
    # dp[i]: minimum cost (frame equivalents) to cover ts[0..i]
    # starts_new_run[i]: True if optimal plan issues a fresh seek before ts[i]
    dp = [0.0] * m
    starts_new_run = [False] * m
    dp[0] = pen + float(prefix[0])
    starts_new_run[0] = True
    for i in range(1, m):
        cont_frames = float(max(0, p_end[i] - p_end[i - 1]))
        cont_cost = dp[i - 1] + cont_frames
        seek_cost = dp[i - 1] + pen + float(prefix[i])
        if seek_cost < cont_cost:
            dp[i] = seek_cost
            starts_new_run[i] = True
        else:
            dp[i] = cont_cost
            starts_new_run[i] = False

    runs: list[list[float]] = []
    run_idx_ranges: list[tuple[int, int]] = []
    cur_start = 0
    for i in range(1, m):
        if starts_new_run[i]:
            runs.append(ts[cur_start:i])
            run_idx_ranges.append((cur_start, i - 1))
            cur_start = i
    runs.append(ts[cur_start:m])
    run_idx_ranges.append((cur_start, m - 1))

    n_seeks = len(runs)
    n_prefix_frames = 0
    est_decoded_frames = 0
    est_payload_bytes = 0
    for s_i, e_i in run_idx_ranges:
        n_prefix_frames += prefix[s_i]
        run_frames = prefix[s_i] + max(0, p_end[e_i] - p_end[s_i])
        est_decoded_frames += run_frames
        est_payload_bytes += max(0, end_bytes[e_i] - start_rap_byte[s_i])

    return {
        "n_seeks": int(n_seeks),
        "n_prefix_frames": int(n_prefix_frames),
        "est_decoded_frames": int(est_decoded_frames),
        "est_payload_bytes": int(est_payload_bytes),
        "est_cost_units": float(dp[-1]),
        "runs": runs,
    }


def estimate_access_cost(
    gop: GOPIndex,
    timestamps_sec: Sequence[float],
    *,
    seek_penalty_frames: float = 12.0,
) -> dict[str, Any]:
    """Estimate physical seek/decode cost for ``timestamps_sec`` using the GOP DP planner."""
    return _solve_decode_runs_dp(gop, timestamps_sec, seek_penalty_frames=seek_penalty_frames)


def plan_optimal_decode_runs(
    gop: GOPIndex,
    timestamps_sec: Sequence[float],
    *,
    seek_penalty_frames: float = 12.0,
) -> list[list[float]]:
    """Partition sorted unique target timestamps into optimal seek-then-walk-forward decode runs."""
    return _solve_decode_runs_dp(gop, timestamps_sec, seek_penalty_frames=seek_penalty_frames)["runs"]


def snap_timestamps_to_raps(
    gop: GOPIndex,
    target_timestamps_sec: Sequence[float],
    *,
    max_disp_sec: float = 2.0,
) -> tuple[list[float], dict[str, float]]:
    """Snap each target timestamp to the nearest RAP iff ``|rap - t| <= max_disp_sec``."""
    raps = gop.rap_times_sec
    dur = max(0.0, float(gop.duration_sec))
    max_d = max(0.0, float(max_disp_sec))
    snapped: list[float] = []
    disps: list[float] = []
    n_snapped = 0

    for raw_t in target_timestamps_sec:
        t_val = float(raw_t)
        if not math.isfinite(t_val):
            t_val = 0.0
        if dur > 0.0:
            t_val = min(dur, max(0.0, t_val))
        else:
            t_val = max(0.0, t_val)

        if not raps:
            snapped.append(t_val)
            disps.append(0.0)
            continue

        hi_idx = bisect_right(raps, t_val)
        lo_idx = hi_idx - 1
        candidates: list[tuple[float, float]] = []
        if lo_idx >= 0:
            candidates.append((abs(t_val - raps[lo_idx]), raps[lo_idx]))
        if hi_idx < len(raps):
            candidates.append((abs(raps[hi_idx] - t_val), raps[hi_idx]))
        # Prefer preceding RAP on ties: sort by (distance, rap_time)
        candidates.sort(key=lambda item: (item[0], item[1]))
        best_dist, best_rap = candidates[0]
        if best_dist <= max_d:
            snapped.append(float(best_rap))
            disps.append(float(best_dist))
            n_snapped += 1
        else:
            snapped.append(t_val)
            disps.append(0.0)

    n = len(target_timestamps_sec)
    sorted_s = sorted(snapped)
    gaps = sorted(max(0.0, sorted_s[i + 1] - sorted_s[i]) for i in range(len(sorted_s) - 1))
    stats = {
        "snapped_frac": float(n_snapped / n) if n > 0 else 0.0,
        "median_gap_sec": _percentile(gaps, 0.5),
        "p95_gap_sec": _percentile(gaps, 0.95),
        "max_gap_sec": float(gaps[-1]) if gaps else 0.0,
        "mean_abs_disp_sec": float(sum(disps) / n) if n > 0 else 0.0,
    }
    return snapped, stats


def decode_sequential_sampled_with_stats(
    video_path: str | Path,
    *,
    sample_fps: float = 0.2,
    max_side: int = 384,
) -> tuple[Tensor, DecodeStats]:
    """Single sequential decode pass (ZERO seeks) retaining 1 RGB frame at each ``k / sample_fps``."""
    import av  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    fps = float(sample_fps)
    if fps <= 0.0:
        raise ValueError(f"sample_fps must be > 0, got {sample_fps}")
    step = 1.0 / fps

    t0 = time.perf_counter()
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream found in {path}")
        stream = container.streams.video[0]
        codec_ctx = getattr(stream, "codec_context", None)
        if codec_ctx is not None:
            codec_ctx.thread_type = "AUTO"
            codec_ctx.thread_count = 0

        orig_w = int(getattr(stream, "width", 0) or (codec_ctx.width if codec_ctx is not None else 0))
        orig_h = int(getattr(stream, "height", 0) or (codec_ctx.height if codec_ctx is not None else 0))
        tb = float(stream.time_base) if stream.time_base is not None else 0.0
        start_pts = int(stream.start_time) if stream.start_time is not None else 0
        start_sec = float(start_pts * tb) if tb > 0.0 else 0.0
        duration_sec = _stream_duration_sec(container, stream, av)

        targets: list[float] | None
        if duration_sec > 0.0:
            targets = []
            k = 0
            while True:
                t = k * step
                if t >= duration_sec - 1e-6:
                    break
                targets.append(float(t))
                k += 1
            if not targets:
                targets = [0.0]
        else:
            targets = None

        n_decoded_packets = 0
        n_decoded_frames = 0
        bytes_read = 0
        kept_arrays: list[Any] = []
        kept_ts: list[float] = []
        kept_req_ts: list[float] = []
        kept_ids: list[Any] = []
        n_fallback = 0
        tol = 1e-3

        t_idx = 0
        next_open_target = 0.0
        last_fr: Any = None
        last_fr_t_rel = 0.0
        last_fr_id: Any = None
        fr_counter = 0

        for pkt in container.demux(stream):
            pkt_size = int(pkt.size or 0)
            if pkt.dts is None and pkt.pts is None and pkt_size == 0:
                decoded = pkt.decode()
            else:
                n_decoded_packets += 1
                bytes_read += max(0, pkt_size)
                decoded = pkt.decode()

            for fr in decoded:
                fr_counter += 1
                n_decoded_frames += 1
                fr_ts_abs = _frame_abs_time(fr, tb, start_sec + last_fr_t_rel)
                fr_t_rel = max(0.0, fr_ts_abs - start_sec)
                fr_id = (fr.pts, round(fr_t_rel, 6)) if fr.pts is not None else ("seq", fr_counter)
                last_fr = fr
                last_fr_t_rel = fr_t_rel
                last_fr_id = fr_id
                if orig_h <= 0 or orig_w <= 0:
                    orig_h, orig_w = int(fr.height), int(fr.width)

                if targets is not None:
                    while t_idx < len(targets) and fr_t_rel >= targets[t_idx] - tol:
                        kept_arrays.append(_frame_to_rgb_ndarray(fr, max_side))
                        kept_ts.append(float(fr_t_rel))
                        kept_req_ts.append(float(targets[t_idx]))
                        kept_ids.append(fr_id)
                        t_idx += 1
                else:
                    if fr_t_rel >= next_open_target - tol:
                        kept_arrays.append(_frame_to_rgb_ndarray(fr, max_side))
                        kept_ts.append(float(fr_t_rel))
                        kept_req_ts.append(float(next_open_target))
                        kept_ids.append(fr_id)
                        while next_open_target <= fr_t_rel + tol:
                            next_open_target += step

        # EOF fallback if any trailing target was strictly past the last decoded frame PTS
        if targets is not None and last_fr is not None and t_idx < len(targets):
            last_arr = _frame_to_rgb_ndarray(last_fr, max_side)
            while t_idx < len(targets):
                kept_arrays.append(last_arr)
                kept_ts.append(float(last_fr_t_rel))
                kept_req_ts.append(float(targets[t_idx]))
                kept_ids.append(last_fr_id)
                n_fallback += 1
                t_idx += 1

    if not kept_arrays:
        decode_ms = (time.perf_counter() - t0) * 1000.0
        stats = DecodeStats(
            decode_ms=float(decode_ms),
            n_requested_frames=len(targets) if targets is not None else 0,
            n_unique_decoded_frames=0,
            n_seeks=0,
            n_decoded_packets=int(n_decoded_packets),
            n_decoded_frames=int(n_decoded_frames),
            bytes_read=int(bytes_read),
            actual_timestamps_sec=[],
            video_duration_sec=float(duration_sec),
            orig_h=int(orig_h),
            orig_w=int(orig_w),
            video_packet_payload_bytes=int(bytes_read),
            n_distinct_actual_frames=0,
            max_ts_error_sec=0.0,
            n_fallback_frames=0,
        )
        return torch.empty((0, 3, orig_h, orig_w), dtype=torch.float32), stats

    arr = torch.from_numpy(np.stack(kept_arrays, axis=0)).permute(0, 3, 1, 2).contiguous()
    if arr.shape[1] == 1:
        arr = arr.expand(-1, 3, -1, -1).contiguous()
    frames_t = arr[:, :3].float().div_(255.0).clamp_(0.0, 1.0)
    max_ts_err = max((abs(a - r) for a, r in zip(kept_ts, kept_req_ts)), default=0.0)
    n_distinct = len(set(kept_ids))
    decode_ms = (time.perf_counter() - t0) * 1000.0

    stats = DecodeStats(
        decode_ms=float(decode_ms),
        n_requested_frames=len(kept_req_ts),
        n_unique_decoded_frames=n_distinct,
        n_seeks=0,
        n_decoded_packets=int(n_decoded_packets),
        n_decoded_frames=int(n_decoded_frames),
        bytes_read=int(bytes_read),
        actual_timestamps_sec=kept_ts,
        video_duration_sec=float(duration_sec),
        orig_h=int(orig_h),
        orig_w=int(orig_w),
        video_packet_payload_bytes=int(bytes_read),
        n_distinct_actual_frames=int(n_distinct),
        max_ts_error_sec=float(max_ts_err),
        n_fallback_frames=int(n_fallback),
    )
    return frames_t, stats


def decode_timestamps_with_stats(
    video_path: str | Path,
    timestamps_sec: Sequence[float],
    *,
    seek_gap_sec: float = 2.5,
    max_side: int = 0,
    gop_index: GOPIndex | None = None,
    seek_penalty_frames: float = 12.0,
) -> tuple[Tensor, DecodeStats]:
    """Seek and decode ONLY the requested timestamps, measuring exact physical decode work.

    Args:
        video_path: Local path to the video file.
        timestamps_sec: Requested timestamps (seconds). Out-of-range values are clamped to
            ``[0, duration_sec]``. Duplicate timestamps are decoded once. Returned frames and
            ``stats.actual_timestamps_sec`` preserve the exact input order.
        seek_gap_sec: When ``gop_index`` is ``None``, continue decoding forward instead of
            issuing a new seek when consecutive sorted targets are within this gap.
        max_side: Optional post-decode max side length for RGB conversion (0 = native resolution).
        gop_index: Optional pre-built :class:`GOPIndex`. When provided, uses
            :func:`plan_optimal_decode_runs` instead of ``seek_gap_sec``.
        seek_penalty_frames: Seek overhead weight (in frame equivalents) for GOP DP planner.

    Returns:
        ``(frames [N, 3, H, W] float32 in [0, 1], DecodeStats)``.
    """
    import av  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(str(path))

    n_req = len(timestamps_sec)
    t0 = time.perf_counter()

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream found in {path}")
        stream = container.streams.video[0]
        codec_ctx = getattr(stream, "codec_context", None)
        # Use SLICE (or default) threading rather than FRAME threading so packet.decode()
        # yields keyframes immediately without multi-frame pipeline lookahead inflating counts.
        if codec_ctx is not None:
            codec_ctx.thread_type = "SLICE"

        orig_w = int(getattr(stream, "width", 0) or (codec_ctx.width if codec_ctx is not None else 0))
        orig_h = int(getattr(stream, "height", 0) or (codec_ctx.height if codec_ctx is not None else 0))
        tb = float(stream.time_base) if stream.time_base is not None else 0.0
        start_pts = int(stream.start_time) if stream.start_time is not None else 0
        start_sec = float(start_pts * tb) if tb > 0.0 else 0.0
        duration_sec = _stream_duration_sec(container, stream, av)

        if n_req == 0:
            decode_ms = (time.perf_counter() - t0) * 1000.0
            stats = DecodeStats(
                decode_ms=float(decode_ms),
                n_requested_frames=0,
                n_unique_decoded_frames=0,
                n_seeks=0,
                n_decoded_packets=0,
                n_decoded_frames=0,
                bytes_read=0,
                actual_timestamps_sec=[],
                video_duration_sec=float(duration_sec),
                orig_h=orig_h,
                orig_w=orig_w,
                video_packet_payload_bytes=0,
                n_distinct_actual_frames=0,
                max_ts_error_sec=0.0,
                n_fallback_frames=0,
            )
            return torch.empty((0, 3, orig_h, orig_w), dtype=torch.float32), stats

        # Clamp requested timestamps to [0, duration_sec] when duration is known.
        clamped: list[float] = []
        for raw_t in timestamps_sec:
            t_val = float(raw_t)
            if not math.isfinite(t_val):
                t_val = 0.0
            if duration_sec > 0.0:
                t_val = min(duration_sec, max(0.0, t_val))
            else:
                t_val = max(0.0, t_val)
            clamped.append(t_val)

        # Deduplicate and sort chronologically while preserving original-index mapping.
        uniq_times = sorted(set(clamped))
        time_to_uidx = {t: i for i, t in enumerate(uniq_times)}
        orig_to_uidx = [time_to_uidx[t] for t in clamped]

        planned_run_starts: set[int] | None = None
        if gop_index is not None:
            runs = plan_optimal_decode_runs(gop_index, uniq_times, seek_penalty_frames=seek_penalty_frames)
            planned_run_starts = set()
            cursor = 0
            for run in runs:
                if run:
                    planned_run_starts.add(cursor)
                    cursor += len(run)

        n_seeks = 0
        n_decoded_packets = 0
        n_decoded_frames = 0
        bytes_read = 0
        n_fallback_frames = 0
        fr_counter = 0

        # Active decoder iterator state across forward walks
        demux_iter: Any = None
        frame_buf: list[Any] = []
        cur_fr: Any = None
        cur_ts_abs = -1e18
        cur_fr_id: Any = None
        eof_hit = False

        uniq_frames: list[Any] = []
        uniq_actual_ts: list[float] = []
        uniq_fr_ids: list[Any] = []

        def _seek_to(t_rel: float) -> None:
            nonlocal demux_iter, frame_buf, cur_fr, cur_ts_abs, cur_fr_id, eof_hit, n_seeks
            if tb > 0.0:
                seek_pts = int(round(t_rel / tb)) + start_pts
                container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
            else:
                seek_pts = int(round(t_rel * av.time_base))
                container.seek(seek_pts, backward=True, any_frame=False)
            n_seeks += 1
            demux_iter = container.demux(stream)
            frame_buf = []
            cur_fr = None
            cur_ts_abs = -1e18
            cur_fr_id = None
            eof_hit = False

        def _next_frame() -> Any | None:
            nonlocal n_decoded_packets, n_decoded_frames, bytes_read, eof_hit, fr_counter
            while True:
                if frame_buf:
                    fr = frame_buf.pop(0)
                    n_decoded_frames += 1
                    fr_counter += 1
                    return fr
                if eof_hit or demux_iter is None:
                    return None
                try:
                    pkt = next(demux_iter)
                except StopIteration:
                    eof_hit = True
                    return None
                pkt_size = int(pkt.size or 0)
                if pkt.dts is None and pkt.pts is None and pkt_size == 0:
                    # Flush packet at EOF: drain any remaining B-frame-buffered frames.
                    decoded = pkt.decode()
                    eof_hit = True
                else:
                    n_decoded_packets += 1
                    bytes_read += max(0, pkt_size)
                    decoded = pkt.decode()
                if decoded:
                    frame_buf.extend(decoded)

        tol = 1e-3
        for u_idx, t_u in enumerate(uniq_times):
            target_abs = start_sec + t_u

            # Reuse current decoded frame if it already meets/passes this target timestamp.
            reuse_gap = float("inf") if planned_run_starts is not None else float(seek_gap_sec)
            if cur_fr is not None and cur_ts_abs >= target_abs - tol and (target_abs >= cur_ts_abs - reuse_gap):
                uniq_frames.append(_frame_to_rgb_ndarray(cur_fr, max_side))
                uniq_actual_ts.append(max(0.0, cur_ts_abs - start_sec))
                uniq_fr_ids.append(cur_fr_id)
                continue

            # If we already hit EOF on an earlier target >= all remaining timestamps, reuse last frame.
            if eof_hit and cur_fr is not None and target_abs >= cur_ts_abs - tol:
                uniq_frames.append(_frame_to_rgb_ndarray(cur_fr, max_side))
                uniq_actual_ts.append(max(0.0, cur_ts_abs - start_sec))
                uniq_fr_ids.append(cur_fr_id)
                n_fallback_frames += 1
                continue

            # Issue a new backward keyframe seek when needed (first target, backward move, or planned/large gap).
            if planned_run_starts is not None:
                need_seek = (
                    demux_iter is None
                    or cur_ts_abs > target_abs + tol
                    or cur_fr is None
                    or (u_idx in planned_run_starts)
                )
            else:
                need_seek = (
                    demux_iter is None
                    or cur_ts_abs > target_abs + tol
                    or cur_fr is None
                    or (target_abs - cur_ts_abs) > float(seek_gap_sec)
                )
            prev_fallback_fr = cur_fr
            prev_fallback_ts = cur_ts_abs
            prev_fallback_id = cur_fr_id
            if need_seek:
                _seek_to(t_u)

            chosen_fr = None
            chosen_ts_abs = target_abs
            chosen_id: Any = None
            while True:
                fr = _next_frame()
                if fr is None:
                    break
                fr_ts_abs = _frame_abs_time(fr, tb, target_abs)
                t_rel_fr = max(0.0, fr_ts_abs - start_sec)
                fr_id = (fr.pts, round(t_rel_fr, 6)) if fr.pts is not None else ("dec", fr_counter)
                cur_fr = fr
                cur_ts_abs = fr_ts_abs
                cur_fr_id = fr_id
                chosen_fr = fr
                chosen_ts_abs = fr_ts_abs
                chosen_id = fr_id
                if fr_ts_abs >= target_abs - tol:
                    break

            if chosen_fr is None:
                if prev_fallback_fr is not None:
                    chosen_fr = prev_fallback_fr
                    chosen_ts_abs = prev_fallback_ts
                    chosen_id = prev_fallback_id
                    n_fallback_frames += 1
                elif uniq_frames:
                    # Reuse the last decoded frame if EOF was hit right past the end.
                    uniq_frames.append(uniq_frames[-1])
                    uniq_actual_ts.append(uniq_actual_ts[-1])
                    uniq_fr_ids.append(uniq_fr_ids[-1])
                    n_fallback_frames += 1
                    continue
                else:
                    # Last-resort seek to stream start for containers with quirky indices.
                    _seek_to(0.0)
                    fr = _next_frame()
                    if fr is None:
                        raise RuntimeError(f"failed to decode any frame from {path} at t={t_u:.3f}s")
                    cur_fr = fr
                    cur_ts_abs = _frame_abs_time(fr, tb, start_sec)
                    t_rel_fr = max(0.0, cur_ts_abs - start_sec)
                    cur_fr_id = (fr.pts, round(t_rel_fr, 6)) if fr.pts is not None else ("dec", fr_counter)
                    chosen_fr = fr
                    chosen_ts_abs = cur_ts_abs
                    chosen_id = cur_fr_id
                    n_fallback_frames += 1

            if orig_h <= 0 or orig_w <= 0:
                orig_h, orig_w = int(chosen_fr.height), int(chosen_fr.width)
            uniq_frames.append(_frame_to_rgb_ndarray(chosen_fr, max_side))
            uniq_actual_ts.append(max(0.0, chosen_ts_abs - start_sec))
            uniq_fr_ids.append(chosen_id)

    # Map unique decoded frames back to exact requested order.
    ordered_arrays = [uniq_frames[u] for u in orig_to_uidx]
    ordered_ts = [float(uniq_actual_ts[u]) for u in orig_to_uidx]
    ordered_ids = [uniq_fr_ids[u] for u in orig_to_uidx]

    arr = torch.from_numpy(np.stack(ordered_arrays, axis=0)).permute(0, 3, 1, 2).contiguous()
    if arr.shape[1] == 1:
        arr = arr.expand(-1, 3, -1, -1).contiguous()
    frames_t = arr[:, :3].float().div_(255.0).clamp_(0.0, 1.0)

    max_ts_error_sec = max((abs(a - r) for a, r in zip(ordered_ts, clamped)), default=0.0)
    n_distinct_actual_frames = len(set(ordered_ids))
    decode_ms = (time.perf_counter() - t0) * 1000.0
    stats = DecodeStats(
        decode_ms=float(decode_ms),
        n_requested_frames=n_req,
        n_unique_decoded_frames=len(uniq_frames),
        n_seeks=int(n_seeks),
        n_decoded_packets=int(n_decoded_packets),
        n_decoded_frames=int(n_decoded_frames),
        bytes_read=int(bytes_read),
        actual_timestamps_sec=ordered_ts,
        video_duration_sec=float(duration_sec),
        orig_h=int(orig_h),
        orig_w=int(orig_w),
        video_packet_payload_bytes=int(bytes_read),
        n_distinct_actual_frames=int(n_distinct_actual_frames),
        max_ts_error_sec=float(max_ts_error_sec),
        n_fallback_frames=int(n_fallback_frames),
    )
    return frames_t, stats
