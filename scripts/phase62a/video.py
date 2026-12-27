"""Stage only the allowlisted development MP4s and decode shared, aspect-preserving previews."""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path

from .protocol import grouped, preview_times

LV_REV = "a2ee023e44e4bc39c5f66442d63fee365370b4de"
TARGET_TOKENS = 80
PATCH_STRIDE = 32  # Qwen3-VL 16px patch and 2x2 spatial merger


def stage(plan, directory: Path):
    from huggingface_hub import hf_hub_download
    from stage_lvbench import (
        LVBENCH_CHUNK_TEMPLATE,
        LVBENCH_VIDEO_REPO_ID,
        extract_lvbench_zip,
    )

    wanted = set(grouped(plan["questions"]))
    for chunk in (8, 13):
        path = Path(
            hf_hub_download(
                LVBENCH_VIDEO_REPO_ID,
                LVBENCH_CHUNK_TEMPLATE.format(chunk=chunk),
                repo_type="dataset",
                revision=LV_REV,
                local_dir=directory / "chunks",
            )
        )
        info = extract_lvbench_zip(path, directory, wanted_keys=wanted)
        print(f"chunk {chunk}: {info}", flush=True)
        path.unlink()
    check_files(plan, directory)


def check_files(plan, directory: Path):
    for q in plan["questions"].values():
        path = directory / (q["video_id"] + ".mp4")
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != q["file_bytes"]:
            raise ValueError(f"Unexpected byte count for {path}")


def audio_probe(path):
    """Inspect tracks independently. Discard samples immediately after a coarse activity check."""
    import av
    import numpy as np

    tracks = []
    with av.open(str(path)) as container:
        for stream in container.streams.audio:
            duration = float(stream.duration * stream.time_base) if stream.duration is not None else None
            peak, seconds = 0.0, 0.0
            # A positive observation establishes activity. Silence in the sample proves nothing about the rest.
            with av.open(str(path)) as sample:
                for frame in sample.decode(sample.streams[stream.index]):
                    pcm = frame.to_ndarray()
                    if pcm.dtype.kind in "iu":
                        scale = 2 ** (8 * pcm.dtype.itemsize - 1)
                        pcm = (pcm.astype(float) - (scale if pcm.dtype.kind == "u" else 0)) / scale
                    peak = max(peak, float(np.abs(pcm).max()))
                    seconds += frame.samples / frame.sample_rate
                    if seconds >= 30 or peak > 1e-3:
                        break
            tracks.append(
                {
                    "codec": stream.codec_context.name,
                    "duration_sec": duration,
                    "sampled_sec": seconds,
                    "peak": peak,
                    "activity_detected": peak > 1e-3,
                }
            )
    return tracks


def preview_size(width, height):
    aspect = width / height
    return tuple(
        PATCH_STRIDE * max(1, round(math.sqrt(TARGET_TOKENS * ratio))) for ratio in (aspect, 1 / aspect)
    )


def decode_video(plan, ids, directory):
    from PIL import Image, ImageOps

    from jepacodec.sensors.targeted_decode import decode_timestamps_with_stats

    start = time.perf_counter()
    qs = plan["questions"]
    path = directory / (qs[ids[0]]["video_id"] + ".mp4")
    times = sorted({t for eid in ids for t in preview_times(qs[eid]["centers"])})
    rgb, stats = decode_timestamps_with_stats(path, times, max_side=640)
    if stats.max_ts_error_sec > 1 or stats.n_fallback_frames or len(times) != len(rgb):
        raise ValueError(f"Unreliable preview frames in {path}: {stats.max_ts_error_sec}s")
    size = preview_size(stats.orig_w, stats.orig_h)
    arrays = rgb.mul_(255).round_().byte().permute(0, 2, 3, 1).numpy()
    images = [
        ImageOps.pad(Image.fromarray(a), size, method=Image.Resampling.LANCZOS, color="black") for a in arrays
    ]
    meta = {
        "stats": asdict(stats),
        "times": times,
        "size": size,
        "audio": audio_probe(path),
        "total_sec": time.perf_counter() - start,
    }
    return images, {t: i for i, t in enumerate(times)}, meta
