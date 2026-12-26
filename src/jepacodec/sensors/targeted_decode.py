"""Physical seek-and-decode profiling for targeted video timestamp acquisition.

Uses PyAV (``av``) with explicit packet demuxing (``container.demux(stream)`` + ``packet.decode()``)
so every physical seek, demuxed packet, compressed byte read, and decoded video frame (including
intervening GOP reference frames walked from the nearest preceding keyframe) is counted accurately.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import Tensor

__all__ = [
    "DecodeStats",
    "probe_video_meta",
    "decode_timestamps_with_stats",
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


def decode_timestamps_with_stats(
    video_path: str | Path,
    timestamps_sec: Sequence[float],
    *,
    seek_gap_sec: float = 2.5,
    max_side: int = 0,
) -> tuple[Tensor, DecodeStats]:
    """Seek and decode ONLY the requested timestamps, measuring exact physical decode work.

    Args:
        video_path: Local path to the video file.
        timestamps_sec: Requested timestamps (seconds). Out-of-range values are clamped to
            ``[0, duration_sec]``. Duplicate timestamps are decoded once. Returned frames and
            ``stats.actual_timestamps_sec`` preserve the exact input order.
        seek_gap_sec: When consecutive sorted targets are within this gap (and ahead of the
            current decoded frame), continue decoding forward instead of issuing a new seek.
        max_side: Optional post-decode max side length for RGB conversion (0 = native resolution).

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

        n_seeks = 0
        n_decoded_packets = 0
        n_decoded_frames = 0
        bytes_read = 0

        # Active decoder iterator state across forward walks
        demux_iter: Any = None
        frame_buf: list[Any] = []
        cur_fr: Any = None
        cur_ts_abs = -1e18
        eof_hit = False

        uniq_frames: list[Any] = []
        uniq_actual_ts: list[float] = []

        def _seek_to(t_rel: float) -> None:
            nonlocal demux_iter, frame_buf, cur_fr, cur_ts_abs, eof_hit, n_seeks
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
            eof_hit = False

        def _next_frame() -> Any | None:
            nonlocal n_decoded_packets, n_decoded_frames, bytes_read, eof_hit
            while True:
                if frame_buf:
                    fr = frame_buf.pop(0)
                    n_decoded_frames += 1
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
        for t_u in uniq_times:
            target_abs = start_sec + t_u

            # Reuse current decoded frame if it already meets/passes this target timestamp.
            if cur_fr is not None and cur_ts_abs >= target_abs - tol and (target_abs >= cur_ts_abs - seek_gap_sec):
                uniq_frames.append(_frame_to_rgb_ndarray(cur_fr, max_side))
                uniq_actual_ts.append(max(0.0, cur_ts_abs - start_sec))
                continue

            # If we already hit EOF on an earlier target >= all remaining timestamps, reuse last frame.
            if eof_hit and cur_fr is not None and target_abs >= cur_ts_abs - tol:
                uniq_frames.append(_frame_to_rgb_ndarray(cur_fr, max_side))
                uniq_actual_ts.append(max(0.0, cur_ts_abs - start_sec))
                continue

            # Issue a new backward keyframe seek when needed (first target, backward move, or large gap).
            need_seek = (
                demux_iter is None
                or cur_ts_abs > target_abs + tol
                or (cur_fr is None)
                or (target_abs - cur_ts_abs) > float(seek_gap_sec)
            )
            if need_seek:
                prev_fallback_fr = cur_fr
                prev_fallback_ts = cur_ts_abs
                _seek_to(t_u)
            else:
                prev_fallback_fr = cur_fr
                prev_fallback_ts = cur_ts_abs

            chosen_fr = None
            chosen_ts_abs = target_abs
            while True:
                fr = _next_frame()
                if fr is None:
                    break
                fr_ts_abs = _frame_abs_time(fr, tb, target_abs)
                cur_fr = fr
                cur_ts_abs = fr_ts_abs
                chosen_fr = fr
                chosen_ts_abs = fr_ts_abs
                if fr_ts_abs >= target_abs - tol:
                    break

            if chosen_fr is None:
                if prev_fallback_fr is not None:
                    chosen_fr = prev_fallback_fr
                    chosen_ts_abs = prev_fallback_ts
                elif uniq_frames:
                    # Reuse the last decoded frame if EOF was hit right past the end.
                    uniq_frames.append(uniq_frames[-1])
                    uniq_actual_ts.append(uniq_actual_ts[-1])
                    continue
                else:
                    # Last-resort seek to stream start for containers with quirky indices.
                    _seek_to(0.0)
                    fr = _next_frame()
                    if fr is None:
                        raise RuntimeError(f"failed to decode any frame from {path} at t={t_u:.3f}s")
                    cur_fr = fr
                    cur_ts_abs = _frame_abs_time(fr, tb, start_sec)
                    chosen_fr = fr
                    chosen_ts_abs = cur_ts_abs

            if orig_h <= 0 or orig_w <= 0:
                orig_h, orig_w = int(chosen_fr.height), int(chosen_fr.width)
            uniq_frames.append(_frame_to_rgb_ndarray(chosen_fr, max_side))
            uniq_actual_ts.append(max(0.0, chosen_ts_abs - start_sec))

    # Map unique decoded frames back to exact requested order.
    ordered_arrays = [uniq_frames[u] for u in orig_to_uidx]
    ordered_ts = [float(uniq_actual_ts[u]) for u in orig_to_uidx]

    arr = torch.from_numpy(np.stack(ordered_arrays, axis=0)).permute(0, 3, 1, 2).contiguous()
    if arr.shape[1] == 1:
        arr = arr.expand(-1, 3, -1, -1).contiguous()
    frames_t = arr[:, :3].float().div_(255.0).clamp_(0.0, 1.0)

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
    )
    return frames_t, stats
