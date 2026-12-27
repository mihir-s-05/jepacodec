"""Paired evidence sufficiency experiment on the frozen Phase 6.2A candidate windows."""

from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from . import protocol as p
from . import video
from .prompts import trials

# The eight-frame view strictly contains the original pair. Both extremes match the
# original localization rule's first and last bin midpoints.
OFFSETS = {2: (-5, 5), 8: (-8.75, -5, -3, -1, 1, 3, 5, 8.75)}
VIEWS = {"2_low": (2, 1), "8_low": (8, 1), "2_high": (2, 2), "8_high": (8, 2)}
ARMS = (p.FIVE, p.TEN, p.SWAP)
OUT = p.RESULTS / "phase62e_prime_rtx6000/out"


def evidence_trials(plan, ids):
    return [t for t in trials(plan, ids) if t.arm in ARMS]


def requested_times(plan, ids):
    return sorted({c + dt for eid in ids for c in plan["questions"][eid]["centers"] for dt in OFFSETS[8]})


def decode_views(path, times, *, include_high=True):
    """Render both resolutions from each selected source frame, without staging full-resolution tensors."""
    import av
    from PIL import Image, ImageOps

    from jepacodec.sensors.targeted_decode import _frame_to_rgb_ndarray

    if not times or times != sorted(set(times)) or times[0] < 0:
        raise ValueError("Expected sorted unique nonnegative timestamps")
    started = time.perf_counter()
    scales = ((1, 640), (2, 1024)) if include_high else ((1, 640),)
    images = {scale: [] for scale, _ in scales}
    info = {"times": times, "actual": [], "seeks": 0, "frames_decoded": 0, "packet_bytes": 0}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "SLICE"
        stream.codec_context.thread_count = 4
        base = float(stream.time_base)
        origin = int(stream.start_time or 0)
        width, height = stream.width, stream.height
        w, h = video.preview_size(width, height)
        info.update(source_size=[width, height], low_size=[w, h])

        def decoded():
            for packet in container.demux(stream):
                info["packet_bytes"] += max(packet.size, 0)
                for frame in packet.decode():
                    info["frames_decoded"] += 1
                    if frame.pts is not None:
                        yield frame, (frame.pts - origin) * base

        iterator, current = None, None
        for target in times:
            if current is None or target - current[1] > 2.5:
                container.seek(origin + round(target / base), stream=stream, backward=True, any_frame=False)
                info["seeks"] += 1
                iterator, current = decoded(), None
            while current is None or current[1] < target - 0.001:
                current = next(iterator, None)
                if current is None:
                    raise ValueError(f"Cannot reach {target} seconds in {path.name}")
            frame, actual = current
            if abs(actual - target) > 0.15:
                raise ValueError(f"Frame timestamp mismatch {target} vs {actual}")
            info["actual"].append(actual)
            for scale, max_side in scales:
                rgb = Image.fromarray(_frame_to_rgb_ndarray(frame, max_side))
                image = ImageOps.pad(
                    rgb, (w * scale, h * scale), method=Image.Resampling.LANCZOS, color="black"
                )
                images[scale].append(image)
    info["decode_resize_s"] = time.perf_counter() - started
    return images, info


def batch_limit(arm, n_frames, scale):
    # Match the archived baseline batch sizes. Single long prompts avoid large padded SDPA masks.
    factor = (n_frames // 2) * scale**2
    return max(1, (6 if arm == p.TEN else 12) // factor)


def score_view(verifier, plan, groups, frames, images, view, parity, output):
    n_frames, scale = VIEWS[view]
    frames = replace(frames, offsets=OFFSETS[n_frames])
    qs = plan["questions"]
    if parity is not None:
        for arm in (p.FIVE, p.TEN):
            example = groups[arm, 0][:1]
            result = verifier.parity(example, qs, frames, images)
            if result["argmax_agree"] != len(example):
                raise ValueError(f"Native parity changed a selection at {view}")
            parity.append({"view": view, **result})
            print("Parity", parity[-1], flush=True)
    n = 0
    for (arm, _), group in groups.items():
        batch = batch_limit(arm, n_frames, scale)
        for start in range(0, len(group), batch):
            for row in verifier.score(group[start : start + batch], qs, frames):
                output.write(p.canonical({"view": view, **row}) + "\n")
                n += 1
    output.flush()
    return n


def run(plan, directory, output, *, only=None):
    """Evaluate one video at a time. A completed video is an independent restart point."""
    video.check_files(plan, directory)
    import torch
    import transformers

    from .qwen import MODEL, REVISION, Verifier

    grouped = p.grouped(plan["questions"])
    if only is not None:
        if not only or set(only) - grouped.keys() or len(set(only)) != len(only):
            raise ValueError("Bad video subset")
        grouped = {v: grouped[v] for v in only}
    items = list(grouped.items())
    torch.set_num_threads(2)
    torch.manual_seed(p.SEEDS[0])
    output.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    meta = {
        "model": MODEL,
        "revision": REVISION,
        "sha256": p.digest(plan),
        "offsets": OFFSETS,
        "views": VIEWS,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "candidate_prefix": True,
        "parity": [],
        "videos": {},
    }

    def decode(item):
        vid, ids = item
        return decode_views(directory / (vid + ".mp4"), requested_times(plan, ids))

    with (
        (output / "scores.jsonl").open("x", encoding="utf-8", newline="\n") as stream,
        ThreadPoolExecutor(max_workers=1) as worker,
    ):
        pending = worker.submit(decode, items[0])
        verifier = Verifier.load(candidate_prefix=True)
        meta.update(gpu=torch.cuda.get_device_name(), model_load_s=verifier.clock() - started)
        print(f"Loaded {MODEL} on {meta['gpu']} in {meta['model_load_s']:.1f}s", flush=True)
        for i, (vid, ids) in enumerate(items):
            images, info = pending.result()
            pending = worker.submit(decode, items[i + 1]) if i + 1 < len(items) else None
            groups = defaultdict(list)
            for trial in evidence_trials(plan, ids):
                groups[trial.arm, trial.perm].append(trial)
            lookup = {t: j for j, t in enumerate(info["times"])}
            info.update(vision_s={}, rows={})
            print(f"[{i + 1}/{len(items)}] {vid} · {len(ids)} questions · {len(lookup)} frames", flush=True)
            for scale in (1, 2):
                before = verifier.clock()
                pictures = images.pop(scale)
                frames = verifier.encode(pictures, lookup, batch_size=32 // scale**2)
                info["vision_s"][scale] = verifier.clock() - before
                w, h = info["low_size"]
                if frames.visual.shape[1] != (w // 32) * (h // 32) * scale**2:
                    raise ValueError("Unexpected visual grid size")
                for view, (_, factor) in VIEWS.items():
                    if factor != scale:
                        continue
                    count = score_view(
                        verifier,
                        plan,
                        groups,
                        frames,
                        pictures,
                        view,
                        meta["parity"] if i == 0 else None,
                        stream,
                    )
                    info["rows"][view] = count
                    print(f"  {view} · {count} trials · total {verifier.clock() - started:.1f}s", flush=True)
                del frames, pictures
            meta["videos"][vid] = info
            meta.update(
                token_ids=verifier.token_ids,
                peak_bytes=torch.cuda.max_memory_allocated(),
                elapsed_s=verifier.clock() - started,
            )
            # Commit metadata only after flushing all four views of the same video.
            tmp = output / "run.tmp"
            p.write_json(tmp, meta)
            tmp.replace(output / "run.json")
            print(f"Completed {i + 1}/{len(items)} at {meta['elapsed_s']:.1f}s", flush=True)
