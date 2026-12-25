"""Zero-decode compressed-domain bitstream analyzer for video keyframe/motion routing.

Uses PyAV packet demuxing ONLY (``container.demux(stream)`` — never calls ``packet.decode()``)
to extract P/B residual bitrate spikes and I-frame/keyframe anchors in milliseconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

__all__ = [
    "BitstreamProfile",
    "parse_bitstream_profile",
    "select_bitstream_timestamps",
]


@dataclass
class BitstreamProfile:
    """Compressed-domain packet entropy profile over ``B`` uniform temporal bins."""

    duration_sec: float
    num_packets: int
    num_keyframes: int
    bin_times: list[float]  # length B, center timestamps in [0, duration_sec]
    delta_bitrate: Tensor  # [B] float32: non-keyframe P/B compressed bytes per bin
    keyframe_energy: Tensor  # [B] float32: keyframe I/IDR compressed bytes per bin
    composite_score: Tensor  # [B] float32: 0.90 * eff_score + 0.10 * is_kf in [0, 1] (eff = delta + 0.5 * kf)
    parse_ms: float


def _robust_unit_scale(x: Tensor, *, hi_q: float = 0.99) -> Tensor:
    """Scale a 1D float tensor into ``[0, 1]`` using p05-p99 (preserves sparse spikes)."""
    xf = x.float()
    if xf.numel() == 0:
        return xf
    xmin = float(xf.min().item())
    xmax = float(xf.max().item())
    if xmax - xmin <= 1e-12:
        return torch.zeros_like(xf)
    q_lo = float(torch.quantile(xf, 0.05).item())
    q_hi = float(torch.quantile(xf, hi_q).item())
    if q_hi - q_lo <= 1e-12:
        q_lo, q_hi = xmin, xmax
    return ((xf - q_lo) / max(q_hi - q_lo, 1e-12)).clamp(0.0, 1.0)


def parse_bitstream_profile(video_path: str | Path, num_bins: int = 128) -> BitstreamProfile:
    """Demux video packets ONLY (zero pixel decoding) and build a :class:`BitstreamProfile`."""
    import av

    B = int(num_bins)
    if B <= 0:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")

    t0 = time.perf_counter()
    path = str(video_path)
    packets: list[tuple[float, int, bool]] = []
    duration_sec = 0.0
    num_keyframes = 0

    with av.open(path) as container:
        if not container.streams.video:
            parse_ms = (time.perf_counter() - t0) * 1000.0
            zeros = torch.zeros(B, dtype=torch.float32)
            return BitstreamProfile(
                duration_sec=0.0,
                num_packets=0,
                num_keyframes=0,
                bin_times=[0.0] * B,
                delta_bitrate=zeros.clone(),
                keyframe_energy=zeros.clone(),
                composite_score=zeros.clone(),
                parse_ms=parse_ms,
            )
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base is not None else 0.0
        start_sec = float(stream.start_time * tb) if (stream.start_time is not None and tb > 0.0) else 0.0
        if stream.duration is not None and tb > 0.0:
            duration_sec = float(stream.duration * tb)
        elif container.duration is not None:
            duration_sec = float(container.duration / av.time_base)

        for pkt in container.demux(stream):
            if (pkt.dts is None and pkt.pts is None) or pkt.size <= 0:
                continue
            raw_ts = pkt.pts if pkt.pts is not None else pkt.dts
            pkt_t = max(0.0, float(raw_ts) * tb - start_sec) if (raw_ts is not None and tb > 0.0) else 0.0
            is_kf = bool(pkt.is_keyframe)
            if is_kf:
                num_keyframes += 1
            packets.append((pkt_t, int(pkt.size), is_kf))

    if duration_sec <= 0.0 and packets:
        duration_sec = max((p[0] for p in packets), default=0.0)

    delta_bytes = torch.zeros(B, dtype=torch.float32)
    kf_bytes = torch.zeros(B, dtype=torch.float32)
    kf_count = torch.zeros(B, dtype=torch.long)

    if packets and duration_sec > 0.0:
        for pkt_t, size, is_kf in packets:
            b = min(B - 1, max(0, int(pkt_t / duration_sec * B)))
            if is_kf:
                kf_bytes[b] += float(size)
                kf_count[b] += 1
            else:
                delta_bytes[b] += float(size)
    elif packets:
        n_pkts = len(packets)
        for i, (_pkt_t, size, is_kf) in enumerate(packets):
            b = min(B - 1, max(0, int(i / max(1, n_pkts) * B)))
            if is_kf:
                kf_bytes[b] += float(size)
                kf_count[b] += 1
            else:
                delta_bytes[b] += float(size)

    bin_times = [(b + 0.5) * duration_sec / B for b in range(B)] if duration_sec > 0.0 else [0.0] * B
    eff_bytes = delta_bytes + 0.5 * kf_bytes
    eff_score = _robust_unit_scale(eff_bytes)
    kf_anchor = (kf_bytes > 0).float() * 0.10
    composite_score = (0.90 * eff_score + kf_anchor).clamp(0.0, 1.0).float()
    parse_ms = (time.perf_counter() - t0) * 1000.0

    del kf_count
    return BitstreamProfile(
        duration_sec=float(duration_sec),
        num_packets=len(packets),
        num_keyframes=num_keyframes,
        bin_times=bin_times,
        delta_bitrate=delta_bytes,
        keyframe_energy=kf_bytes,
        composite_score=composite_score,
        parse_ms=parse_ms,
    )


def select_bitstream_timestamps(
    video_path: str | Path,
    num_frames: int,
    *,
    num_bins: int = 256,
    uniform_frac: float = 0.35,
    min_gap_bins: int = 2,
) -> tuple[list[float], BitstreamProfile]:
    """Select ``num_frames`` sorted target timestamps combining uniform coverage + entropy peaks."""
    n = int(num_frames)
    B_req = max(int(num_bins), 2 * max(1, n))
    profile = parse_bitstream_profile(video_path, num_bins=B_req)

    if n <= 0:
        return [], profile

    if profile.duration_sec <= 0.0 or profile.num_packets == 0:
        dur = max(0.0, profile.duration_sec)
        fallback = [(i + 0.5) * dur / n for i in range(n)]
        return fallback, profile

    B = len(profile.bin_times)
    if n >= B:
        # Repeat/subsample safely when requested frames >= available bins (normally prevented by B_req >= 2n).
        bins = [min(B - 1, int((i + 0.5) * B / n)) for i in range(n)]
        return [profile.bin_times[b] for b in sorted(bins)], profile

    n_uni = min(n, max(1, round(float(uniform_frac) * n)))
    chosen: list[int] = []
    chosen_set: set[int] = set()
    for i in range(n_uni):
        b = min(B - 1, max(0, int((i + 0.5) * B / n_uni)))
        if b not in chosen_set:
            chosen.append(b)
            chosen_set.add(b)

    order = torch.argsort(profile.composite_score, descending=True, stable=True).tolist()
    if len(chosen) < n:
        gaps: list[int] = []
        for g_val in (max(0, int(min_gap_bins)), 1, 0):
            if g_val not in gaps:
                gaps.append(g_val)
        for gap in gaps:
            for b in order:
                if len(chosen) >= n:
                    break
                if b in chosen_set:
                    continue
                if gap == 0 or all(abs(b - c) >= gap for c in chosen):
                    chosen.append(b)
                    chosen_set.add(b)
            if len(chosen) >= n:
                break

    chosen.sort()
    target_times = [profile.bin_times[b] for b in chosen]
    return target_times, profile
