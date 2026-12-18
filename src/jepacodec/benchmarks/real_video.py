"""Real-video multiple-choice QA loaders: MME-VideoOCR and MVBench.

Everything here is deterministic and offline: manifest builders read the official
annotation files that :mod:`scripts.stage_real_datasets` downloaded, and the frame decoder
only touches local files.

Preregistered splits
--------------------
* **MME-VideoOCR** (``DogNeverSleep/MME-VideoOCR_Dataset``, ``dataset.json``): only
  ``eval_method == "multiple_choice"`` items with options are used.

  - ``eval``: :data:`MME_EVAL_TASKS` (temporal / spatial / text-centric OCR tasks).
  - ``dev``:  :data:`MME_DEV_TASKS`, minus every question whose video also occurs in
    ``eval`` (strict video-ID disjointness; ``eval`` is never altered).

* **MVBench** (``OpenGVLab/MVBench``, ``json/<task>.json``): :data:`MVBENCH_EVAL_TASKS`
  (200 Q each) -> ``eval``. Optional ``dev_tasks`` follow the same disjointness rule.

Example / video identifiers are namespaced by dataset (``"mme_videoocr:<video_index>"``,
``"mvbench:<archive>/<relative path>"``) so they never collide across datasets.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

DATASETS: tuple[str, ...] = ("mme_videoocr", "mvbench", "synthetic")  # synthetic: offline dry runs
SPLITS: tuple[str, ...] = ("dev", "eval")

MME_REPO_ID = "DogNeverSleep/MME-VideoOCR_Dataset"
MME_ANNOTATION_FILE = "dataset.json"
MME_VIDEO_ARCHIVE = "Video.zip"
MME_EVAL_TASKS: tuple[str, ...] = (
    "change_detection",
    "tracking",
    "temporal_grounding",
    "spatial_grounding",
    "text_centric_qa",
)
MME_DEV_TASKS: tuple[str, ...] = ("color_recognition", "counting", "chart_parsing", "document_parsing")

MVBENCH_REPO_ID = "OpenGVLab/MVBench"
MVBENCH_EVAL_TASKS: tuple[str, ...] = ("action_antonym", "fine_grained_action", "scene_transition")
# task -> (annotation json, video archive in ``video/``, extraction prefix used by the official
# MVBench evaluation code, i.e. ``<video_root>/<prefix>/<annotation "video" field>``).
MVBENCH_TASK_SOURCES: dict[str, tuple[str, str, str]] = {
    "action_antonym": ("action_antonym.json", "ssv2_video.zip", "ssv2_video"),
    "fine_grained_action": ("fine_grained_action.json", "Moments_in_Time_Raw.zip", "Moments_in_Time_Raw/videos"),
    "scene_transition": ("scene_transition.json", "scene_qa.zip", "scene_qa/video"),
}

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".webm", ".mkv", ".avi", ".mov", ".m4v")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# --------------------------------------------------------------------------------------
# Example container + JSONL manifests
# --------------------------------------------------------------------------------------


@dataclass
class VideoQAExample:
    """One multiple-choice video question."""

    example_id: str
    dataset: str  # "mme_videoocr" | "mvbench" | "synthetic"
    task: str
    video_id: str
    video_path: str
    question: str
    choices: list[str]
    answer_idx: int
    answer_letter: str
    split: str  # "dev" | "eval"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dataset not in DATASETS:
            raise ValueError(f"dataset={self.dataset!r} not in {DATASETS}")
        if self.split not in SPLITS:
            raise ValueError(f"split={self.split!r} not in {SPLITS}")
        if len(self.choices) < 2:
            raise ValueError(f"{self.example_id}: need >= 2 choices, got {len(self.choices)}")
        if not 0 <= int(self.answer_idx) < len(self.choices):
            raise ValueError(f"{self.example_id}: answer_idx {self.answer_idx} out of range")
        self.answer_idx = int(self.answer_idx)
        if self.answer_letter != LETTERS[self.answer_idx]:
            raise ValueError(f"{self.example_id}: answer_letter {self.answer_letter!r} != index {self.answer_idx}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "VideoQAExample":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def save_manifest(examples: Iterable[VideoQAExample], path: str | Path) -> Path:
    """Write examples as JSONL (one example per line, stable key order)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    return path


def load_manifest(path: str | Path) -> list[VideoQAExample]:
    """Read a JSONL manifest written by :func:`save_manifest`."""
    out: list[VideoQAExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(VideoQAExample.from_dict(json.loads(line)))
    return out


def _video_ids(examples: Iterable[VideoQAExample]) -> set[str]:
    return {e.video_id for e in examples}


def _enforce_disjoint(dev: list[VideoQAExample], eval_: list[VideoQAExample]) -> tuple[list[VideoQAExample], int]:
    """Drop dev questions whose video appears in eval (eval is preregistered, never touched)."""
    banned = _video_ids(eval_)
    kept = [e for e in dev if e.video_id not in banned]
    assert not (_video_ids(kept) & banned)
    return kept, len(dev) - len(kept)


def check_split_disjoint(splits: Mapping[str, Sequence[VideoQAExample]]) -> None:
    """Raise if any video ID appears in more than one split."""
    seen: dict[str, str] = {}
    for name, exs in splits.items():
        for vid in _video_ids(exs):
            if vid in seen and seen[vid] != name:
                raise ValueError(f"video {vid!r} appears in both {seen[vid]!r} and {name!r}")
            seen[vid] = name


# --------------------------------------------------------------------------------------
# MME-VideoOCR
# --------------------------------------------------------------------------------------


def _find_video(root: Path, stem: str) -> Path:
    """``<root>/<stem>.<ext>`` for the first existing extension (default ``.mp4``)."""
    for ext in VIDEO_EXTENSIONS:
        p = root / f"{stem}{ext}"
        if p.exists():
            return p
    return root / f"{stem}.mp4"


def _letter_to_idx(answer: str, n: int) -> int | None:
    a = str(answer).strip().upper().rstrip(".)").lstrip("(")
    if len(a) == 1 and a in LETTERS[:n]:
        return LETTERS.index(a)
    return None


def _read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def build_mme_videoocr_manifest(
    annotation_json: str | Path | list[dict[str, Any]],
    video_root: str | Path,
    eval_tasks: Sequence[str] = MME_EVAL_TASKS,
    dev_tasks: Sequence[str] = MME_DEV_TASKS,
) -> dict[str, list[VideoQAExample]]:
    """Deterministic, video-disjoint ``{"dev": [...], "eval": [...]}`` from ``dataset.json``.

    ``video_root`` is the directory holding ``<video_index>.<ext>`` files (the extracted
    ``Video.zip``). Videos need not exist yet: the staging script builds the manifest first
    to learn which files to extract.
    """
    records = annotation_json if isinstance(annotation_json, list) else _read_json(annotation_json)
    if isinstance(records, dict):  # tolerate {"data": [...]} wrappers
        records = records.get("data") or records.get("annotations") or list(records.values())
    root = Path(video_root)
    overlap = set(eval_tasks) & set(dev_tasks)
    if overlap:
        raise ValueError(f"tasks in both dev and eval: {sorted(overlap)}")
    task_rank = {t: i for i, t in enumerate(list(eval_tasks) + list(dev_tasks))}

    buckets: dict[str, list[VideoQAExample]] = {"dev": [], "eval": []}
    skipped = 0
    for rec in records:
        task = str(rec.get("task", ""))
        split = "eval" if task in eval_tasks else "dev" if task in dev_tasks else None
        if split is None:
            continue
        options = [str(o) for o in (rec.get("option") or rec.get("options") or [])]
        method = rec.get("eval_method", "multiple_choice")
        idx = _letter_to_idx(rec.get("answer", ""), len(options)) if len(options) >= 2 else None
        if method != "multiple_choice" or idx is None:
            skipped += 1
            continue
        vidx = str(rec.get("video_index", rec.get("video", ""))).strip()
        stem = Path(vidx).stem if Path(vidx).suffix.lower() in VIDEO_EXTENSIONS else vidx
        qid = rec.get("index", f"{stem}_{len(buckets[split])}")
        vpath = _find_video(root, stem)
        buckets[split].append(
            VideoQAExample(
                example_id=f"mme_videoocr:{qid}",
                dataset="mme_videoocr",
                task=task,
                video_id=f"mme_videoocr:{stem}",
                video_path=str(vpath),
                question=str(rec["question"]),
                choices=options,
                answer_idx=idx,
                answer_letter=LETTERS[idx],
                split=split,
                metadata={
                    "index": qid,
                    "video_index": vidx,
                    "video_stem": stem,
                    "task_type": rec.get("task_type"),
                    "duration": rec.get("duration"),
                    "meta": rec.get("meta"),
                },
            )
        )

    def key(e: VideoQAExample) -> tuple[int, Any, str]:
        idx = e.metadata["index"]
        return (task_rank[e.task], (0, int(idx)) if str(idx).isdigit() else (1, str(idx)), e.example_id)

    for split in buckets:
        buckets[split].sort(key=key)
    buckets["dev"], dropped = _enforce_disjoint(buckets["dev"], buckets["eval"])
    check_split_disjoint(buckets)
    stats = {"dev_dropped_for_video_overlap": dropped, "skipped_non_mcq": skipped}
    for ex in buckets["dev"] + buckets["eval"]:
        ex.metadata["manifest_stats"] = stats
    return buckets


# --------------------------------------------------------------------------------------
# MVBench
# --------------------------------------------------------------------------------------


def build_mvbench_manifest(
    json_dir: str | Path,
    video_root: str | Path,
    eval_tasks: Sequence[str] = MVBENCH_EVAL_TASKS,
    dev_tasks: Sequence[str] = (),
) -> dict[str, list[VideoQAExample]]:
    """Deterministic, video-disjoint ``{"dev": [...], "eval": [...]}`` from MVBench task JSONs.

    ``json_dir`` holds ``<task>.json`` (the repo's ``json/`` folder). Videos live at
    ``<video_root>/<prefix>/<video>`` with the per-task prefix of :data:`MVBENCH_TASK_SOURCES`.
    """
    jdir, root = Path(json_dir), Path(video_root)
    overlap = set(eval_tasks) & set(dev_tasks)
    if overlap:
        raise ValueError(f"tasks in both dev and eval: {sorted(overlap)}")
    buckets: dict[str, list[VideoQAExample]] = {"dev": [], "eval": []}
    skipped = 0
    for split, tasks in (("eval", eval_tasks), ("dev", dev_tasks)):
        for task in tasks:
            if task not in MVBENCH_TASK_SOURCES:
                raise ValueError(f"unknown MVBench task {task!r}; known: {tuple(MVBENCH_TASK_SOURCES)}")
            json_name, archive, prefix = MVBENCH_TASK_SOURCES[task]
            records = _read_json(jdir / json_name)
            for i, rec in enumerate(records):
                cands = [str(c) for c in rec.get("candidates", [])]
                ans = str(rec.get("answer", ""))
                if len(cands) < 2 or ans not in cands:
                    skipped += 1
                    continue
                idx = cands.index(ans)
                rel = str(rec["video"]).replace("\\", "/").lstrip("/")
                buckets[split].append(
                    VideoQAExample(
                        example_id=f"mvbench:{task}:{i:04d}",
                        dataset="mvbench",
                        task=task,
                        video_id=f"mvbench:{prefix}/{rel}",
                        video_path=str(root / prefix / rel),
                        question=str(rec["question"]),
                        choices=cands,
                        answer_idx=idx,
                        answer_letter=LETTERS[idx],
                        split=split,
                        metadata={
                            "index": i,
                            "archive": archive,
                            "archive_prefix": prefix,
                            "video_rel": rel,
                            **{k: rec[k] for k in ("start", "end", "bound") if k in rec},
                        },
                    )
                )
    buckets["dev"], dropped = _enforce_disjoint(buckets["dev"], buckets["eval"])
    check_split_disjoint(buckets)
    stats = {"dev_dropped_for_video_overlap": dropped, "skipped_invalid": skipped}
    for ex in buckets["dev"] + buckets["eval"]:
        ex.metadata["manifest_stats"] = stats
    return buckets


# --------------------------------------------------------------------------------------
# Frame decoding
# --------------------------------------------------------------------------------------


def uniform_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Centres of ``num_frames`` equal temporal segments (TSN-style), clamped to the video."""
    if total_frames <= 0:
        raise ValueError("video has no frames")
    return [min(total_frames - 1, int((i + 0.5) * total_frames / num_frames)) for i in range(num_frames)]


@dataclass(frozen=True)
class LetterboxMeta:
    """Where the real image sits inside a ``target_size`` x ``target_size`` letterbox canvas.

    Valid pixels are rows ``[y0, y1)`` and columns ``[x0, x1)``; everything else is padding.
    """

    orig_h: int
    orig_w: int
    target_size: int
    y0: int
    y1: int
    x0: int
    x1: int

    @classmethod
    def from_shape(cls, orig_h: int, orig_w: int, target_size: int) -> "LetterboxMeta":
        """Geometry :func:`letterbox_frames` uses for an ``orig_h`` x ``orig_w`` input."""
        if orig_h < 1 or orig_w < 1 or target_size < 1:
            raise ValueError(f"invalid shape {orig_h}x{orig_w} -> {target_size}")
        s = target_size / max(orig_h, orig_w)
        nh, nw = max(1, round(orig_h * s)), max(1, round(orig_w * s))
        y0, x0 = (target_size - nh) // 2, (target_size - nw) // 2
        return cls(int(orig_h), int(orig_w), int(target_size), y0, y0 + nh, x0, x0 + nw)

    @property
    def valid_fraction(self) -> float:
        """Fraction of canvas pixels that are real image (not padding)."""
        return (self.y1 - self.y0) * (self.x1 - self.x0) / float(self.target_size**2)

    def valid_cell_fraction(self, grid_h: int, grid_w: int) -> Tensor:
        """``[grid_h * grid_w]`` float64: fraction of each grid cell's pixels inside the image."""
        S = float(self.target_size)

        def overlap(n: int, lo: int, hi: int) -> Tensor:
            edges = torch.arange(n + 1, dtype=torch.float64) * (S / n)
            a, b = edges[:-1], edges[1:]
            return (torch.minimum(b, torch.tensor(float(hi))) - torch.maximum(a, torch.tensor(float(lo)))).clamp_min(
                0.0
            ) / (b - a)

        fy, fx = overlap(grid_h, self.y0, self.y1), overlap(grid_w, self.x0, self.x1)
        return (fy.view(-1, 1) * fx.view(1, -1)).flatten()

    def valid_region_mask(self, grid_h: int, grid_w: int, min_valid_frac: float = 0.5) -> Tensor:
        """``[grid_h * grid_w]`` bool, True where >= ``min_valid_frac`` of the cell is real image.

        Never empty: if no cell reaches the threshold, the cells of maximal overlap are True.
        """
        frac = self.valid_cell_fraction(grid_h, grid_w)
        mask = frac >= float(min_valid_frac) - 1e-12
        if not bool(mask.any()):
            mask = frac >= frac.max() - 1e-12
        return mask


def valid_region_mask_from_shape(
    orig_h: int, orig_w: int, target_size: int, grid_h: int, grid_w: int, min_valid_frac: float = 0.5
) -> Tensor:
    """:meth:`LetterboxMeta.valid_region_mask` for an ``orig_h`` x ``orig_w`` video."""
    return LetterboxMeta.from_shape(orig_h, orig_w, target_size).valid_region_mask(grid_h, grid_w, min_valid_frac)


def letterbox_frames_with_meta(frames: Tensor, target_size: int, fill: float = 0.0) -> tuple[Tensor, LetterboxMeta]:
    """:func:`letterbox_frames` plus the :class:`LetterboxMeta` of the valid area."""
    if frames.dim() != 4:
        raise ValueError(f"frames must be [T, C, H, W], got {tuple(frames.shape)}")
    T, C, H, W = frames.shape
    meta = LetterboxMeta.from_shape(H, W, target_size)
    nh, nw = meta.y1 - meta.y0, meta.x1 - meta.x0
    s = target_size / max(H, W)
    x = frames.float()
    if (nh, nw) != (H, W):
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=s < 1.0)
    out = x.new_full((T, C, target_size, target_size), fill)
    out[:, :, meta.y0 : meta.y1, meta.x0 : meta.x1] = x
    return out.clamp_(0.0, 1.0), meta


def letterbox_frames(frames: Tensor, target_size: int, fill: float = 0.0) -> Tensor:
    """Resize ``[T, 3, H, W]`` so the long side is ``target_size`` and pad to a square.

    The aspect ratio is preserved (text is not stretched); the image is centred on a
    ``fill``-valued canvas. See :func:`letterbox_frames_with_meta` for the valid area.
    """
    return letterbox_frames_with_meta(frames, target_size, fill)[0]


def compute_rectangular_size(
    orig_h: int, orig_w: int, target_tokens_per_frame: int, patch_size: int = 16, merge_size: int = 2
) -> tuple[int, int]:
    """Padding-free ``(new_h, new_w)`` for a merged-token budget per frame.

    Both sides are multiples of ``unit = patch_size * merge_size`` (32 for Qwen3-VL), so the
    frame yields ``(new_h // unit) * (new_w // unit)`` merged tokens, never more than
    ``target_tokens_per_frame`` (a target < 1 gives one ``unit x unit`` token). Among the
    feasible ``(gh, gw)`` grids the one minimising
    ``|log(gw / gh) - log(orig_w / orig_h)| + (target - gh * gw) / target`` (aspect error plus
    fractional token shortfall) wins; ties prefer more tokens, then the smaller ``gh``.
    E.g. 1080x1920 @ 64 tokens -> 6 x 10 grid = 192 x 320 px (60 tokens, aspect 1.67).
    """
    if orig_h < 1 or orig_w < 1:
        raise ValueError(f"invalid shape {orig_h}x{orig_w}")
    unit = int(patch_size) * int(merge_size)
    if unit < 1:
        raise ValueError("patch_size * merge_size must be >= 1")
    target = int(target_tokens_per_frame)
    if target < 1:
        return unit, unit
    log_a = math.log(orig_w / orig_h)
    best: tuple[float, int, int] | None = None
    best_hw = (1, 1)
    for gh in range(1, target + 1):
        for gw in range(1, target // gh + 1):
            n = gh * gw
            cost = abs(math.log(gw / gh) - log_a) + (target - n) / target
            key = (round(cost, 12), -n, gh)
            if best is None or key < best:
                best, best_hw = key, (gh, gw)
    return best_hw[0] * unit, best_hw[1] * unit


def resize_frames_rectangular(
    frames: Tensor, target_tokens_per_frame: int = 64, patch_size: int = 16, merge_size: int = 2
) -> Tensor:
    """Resize ``[T, C, H, W]`` (no padding) to :func:`compute_rectangular_size`'s shape.

    16 frames x 64 tokens = 1,024 merged tokens with zero letterbox padding. The aspect
    ratio is matched as closely as the 32-px granularity allows (slight anisotropic scaling).
    """
    if frames.dim() != 4:
        raise ValueError(f"frames must be [T, C, H, W], got {tuple(frames.shape)}")
    H, W = int(frames.shape[-2]), int(frames.shape[-1])
    nh, nw = compute_rectangular_size(H, W, target_tokens_per_frame, patch_size, merge_size)
    x = frames.float()
    if (nh, nw) != (H, W):
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=(nh < H or nw < W))
    return x.clamp_(0.0, 1.0)


def _decode_torchvision(path: str, num_frames: int) -> tuple[Tensor, list[float]]:
    from torchvision.io import read_video  # noqa: PLC0415

    vid, _, info = read_video(path, pts_unit="sec", output_format="TCHW")
    if vid.shape[0] == 0:
        raise RuntimeError("torchvision decoded 0 frames")
    fps = float(info.get("video_fps") or 0.0) or 1.0
    idx = uniform_frame_indices(int(vid.shape[0]), num_frames)
    return vid[idx].float() / 255.0, [i / fps for i in idx]


def _decode_pyav(path: str, num_frames: int) -> tuple[Tensor, list[float]]:
    import av  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    with av.open(path) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or 0.0) or 25.0
        total = int(stream.frames or 0)
        if total <= 0 and stream.duration is not None and stream.time_base is not None:
            total = int(round(float(stream.duration * stream.time_base) * rate))
        if total <= 0 and container.duration:
            total = int(round(container.duration / 1e6 * rate))
        if total > 0:  # stream only the sampled frames (long 1080p videos would not fit in RAM)
            wanted = uniform_frame_indices(total, num_frames)
            need = set(wanted)
            got: dict[int, Any] = {}
            last = None
            for i, fr in enumerate(container.decode(stream)):
                last = (fr, i)
                if i in need:
                    got[i] = (fr.to_ndarray(format="rgb24"), float(fr.time) if fr.time is not None else i / rate)
                if i >= wanted[-1]:
                    break
            if not got and last is None:
                raise RuntimeError("PyAV decoded 0 frames")
            # Header frame counts can overshoot: reuse the last decoded frame for missing tails.
            if last is not None and len(got) < len(need):
                tail = (last[0].to_ndarray(format="rgb24"), float(last[0].time or last[1] / rate))
                for i in need - set(got):
                    got[i] = tail
            picked = [got[i] for i in wanted]
        else:
            frames = [(fr.to_ndarray(format="rgb24"), float(fr.time or 0.0)) for fr in container.decode(stream)]
            if not frames:
                raise RuntimeError("PyAV decoded 0 frames")
            picked = [frames[i] for i in uniform_frame_indices(len(frames), num_frames)]
    arr = torch.from_numpy(np.stack([p[0] for p in picked])).permute(0, 3, 1, 2)
    return arr.float() / 255.0, [p[1] for p in picked]


def _decode_cv2(path: str, num_frames: int) -> tuple[Tensor, list[float]]:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("cv2 could not open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError("cv2 decoded 0 frames")
    idx = uniform_frame_indices(len(frames), num_frames)
    arr = torch.from_numpy(np.stack([frames[i] for i in idx])).permute(0, 3, 1, 2)
    return arr.float() / 255.0, [i / fps for i in idx]


def _decode_ffmpeg(path: str, num_frames: int) -> tuple[Tensor, list[float]]:
    ffprobe, ffmpeg = shutil.which("ffprobe"), shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise RuntimeError("ffmpeg/ffprobe not on PATH")
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:format=duration", "-of", "json", path],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    w, h = int(info["streams"][0]["width"]), int(info["streams"][0]["height"])
    duration = float(info.get("format", {}).get("duration") or 0.0)
    if duration <= 0:
        raise RuntimeError("ffprobe reported no duration")
    times = [(i + 0.5) * duration / num_frames for i in range(num_frames)]
    out = []
    for t in times:
        raw = subprocess.run(
            [ffmpeg, "-v", "error", "-ss", f"{t:.4f}", "-i", path, "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True,
        ).stdout
        if len(raw) < w * h * 3:
            raise RuntimeError(f"ffmpeg returned a short frame at t={t:.3f}s")
        fr = torch.frombuffer(bytearray(raw[: w * h * 3]), dtype=torch.uint8).view(h, w, 3)
        out.append(fr.permute(2, 0, 1))
    return torch.stack(out).float() / 255.0, times


DECODE_BACKENDS: dict[str, Any] = {
    "pyav": _decode_pyav,
    "torchvision": _decode_torchvision,
    "cv2": _decode_cv2,
    "ffmpeg": _decode_ffmpeg,
}


def _decode_raw(video_path: str | Path, num_frames: int, backends: Sequence[str]) -> tuple[Tensor, list[float]]:
    """Native-resolution ``[T, 3, H, W]`` float frames in [0, 1] + timestamps (first backend that works)."""
    path = str(video_path)
    if not Path(path).exists():
        raise FileNotFoundError(path)
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    errors: list[str] = []
    for name in backends:
        try:
            frames, times = DECODE_BACKENDS[name](path, num_frames)
        except Exception as e:  # noqa: BLE001 - try the next backend
            errors.append(f"{name}: {type(e).__name__}: {e}")
            continue
        if frames.shape[1] == 1:
            frames = frames.expand(-1, 3, -1, -1)
        return frames[:, :3], [float(t) for t in times]
    raise RuntimeError(f"could not decode {path}; tried: " + " | ".join(errors))


def decode_video_frames(
    video_path: str | Path,
    num_frames: int = 16,
    target_size: int = 512,
    backends: Sequence[str] = ("pyav", "ffmpeg", "torchvision", "cv2"),
) -> tuple[Tensor, list[float]]:
    """Decode ``num_frames`` uniformly spaced frames, letterboxed to ``target_size`` squared.

    Tries each backend in ``backends`` order until one succeeds (PyAV and ffmpeg only keep
    the sampled frames in memory; torchvision / cv2 read the whole clip and come last).

    Returns:
        ``(frames [T, 3, target_size, target_size] float32 in [0, 1], timestamps_sec)``.
    """
    frames, times = _decode_raw(video_path, num_frames, backends)
    return letterbox_frames(frames, target_size), times


def decode_video_frames_with_meta(
    video_path: str | Path,
    num_frames: int = 16,
    target_size: int = 512,
    backends: Sequence[str] = ("pyav", "ffmpeg", "torchvision", "cv2"),
) -> tuple[Tensor, list[float], LetterboxMeta]:
    """:func:`decode_video_frames` plus the :class:`LetterboxMeta` of the valid (non-padding) area."""
    frames, times = _decode_raw(video_path, num_frames, backends)
    boxed, meta = letterbox_frames_with_meta(frames, target_size)
    return boxed, times, meta


def decode_video_frames_rectangular(
    video_path: str | Path,
    num_frames: int = 16,
    target_tokens_per_frame: int = 64,
    patch_size: int = 16,
    merge_size: int = 2,
    backends: Sequence[str] = ("pyav", "ffmpeg", "torchvision", "cv2"),
) -> tuple[Tensor, list[float]]:
    """Decode ``num_frames`` frames resized padding-free by :func:`resize_frames_rectangular`.

    Returns:
        ``(frames [T, 3, new_h, new_w] float32 in [0, 1], timestamps_sec)`` with ``new_h`` and
        ``new_w`` multiples of ``patch_size * merge_size``.
    """
    frames, times = _decode_raw(video_path, num_frames, backends)
    return resize_frames_rectangular(frames, target_tokens_per_frame, patch_size, merge_size), times


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def paired_video_bootstrap_ci(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap of ``acc_a - acc_b``, resampling **videos** (clusters), not questions.

    Questions on the same video are correlated, so the resampling unit is the ``video_id``:
    each replicate draws ``n_videos`` videos with replacement and recomputes both accuracies
    over every paired question of those videos.

    Args:
        records_a, records_b: per-question dicts with ``example_id``, ``video_id`` and
            ``correct`` (bool / 0-1). Pairing is by ``example_id`` (intersection).

    Returns:
        ``acc_a``, ``acc_b``, ``diff``, ``ci95_lo``, ``ci95_hi`` (``alpha``-level percentile
        interval of the difference), ``p_le_0`` (fraction of replicates with ``diff <= 0``),
        ``n_videos``, ``n_questions``.
    """
    a_by = {str(r["example_id"]): r for r in records_a}
    b_by = {str(r["example_id"]): r for r in records_b}
    common = sorted(set(a_by) & set(b_by))
    if not common:
        raise ValueError("no paired example_ids between the two record sets")
    vids: dict[str, list[str]] = {}
    for eid in common:
        va, vb = str(a_by[eid]["video_id"]), str(b_by[eid]["video_id"])
        if va != vb:
            raise ValueError(f"{eid}: video_id mismatch {va!r} vs {vb!r}")
        vids.setdefault(va, []).append(eid)
    order = sorted(vids)
    ca = torch.tensor([sum(float(bool(a_by[e]["correct"])) for e in vids[v]) for v in order], dtype=torch.float64)
    cb = torch.tensor([sum(float(bool(b_by[e]["correct"])) for e in vids[v]) for v in order], dtype=torch.float64)
    n = torch.tensor([float(len(vids[v])) for v in order], dtype=torch.float64)
    V, Q = len(order), int(n.sum())
    acc_a, acc_b = float(ca.sum() / n.sum()), float(cb.sum() / n.sum())

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randint(0, V, (int(n_boot), V), generator=g)
    tot = n[idx].sum(1)
    diffs = (ca[idx].sum(1) - cb[idx].sum(1)) / tot
    lo, hi = torch.quantile(diffs, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)).tolist()
    return {
        "acc_a": acc_a,
        "acc_b": acc_b,
        "diff": acc_a - acc_b,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_le_0": float((diffs <= 0).double().mean()),
        "n_videos": V,
        "n_questions": Q,
        "n_boot": int(n_boot),
    }


def accuracy_by(records: Sequence[Mapping[str, Any]], key: str = "task") -> dict[str, float]:
    """Mean ``correct`` grouped by ``key`` (records lacking ``key`` go to ``"-"``)."""
    tot: dict[str, list[float]] = {}
    for r in records:
        tot.setdefault(str(r.get(key, "-")), []).append(float(bool(r["correct"])))
    return {k: sum(v) / len(v) for k, v in sorted(tot.items())}


__all__ = [
    "DATASETS",
    "SPLITS",
    "MME_REPO_ID",
    "MME_ANNOTATION_FILE",
    "MME_VIDEO_ARCHIVE",
    "MME_EVAL_TASKS",
    "MME_DEV_TASKS",
    "MVBENCH_REPO_ID",
    "MVBENCH_EVAL_TASKS",
    "MVBENCH_TASK_SOURCES",
    "VIDEO_EXTENSIONS",
    "VideoQAExample",
    "save_manifest",
    "load_manifest",
    "check_split_disjoint",
    "build_mme_videoocr_manifest",
    "build_mvbench_manifest",
    "uniform_frame_indices",
    "letterbox_frames",
    "decode_video_frames",
    "LetterboxMeta",
    "letterbox_frames_with_meta",
    "valid_region_mask_from_shape",
    "decode_video_frames_with_meta",
    "compute_rectangular_size",
    "resize_frames_rectangular",
    "decode_video_frames_rectangular",
    "paired_video_bootstrap_ci",
    "accuracy_by",
]
