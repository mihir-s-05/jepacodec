#!/usr/bin/env python
"""Phase 2 / Phase B: sharded BF16 feature cache for training the predictive foveated codec.

1. **Video-disjoint stratified split.**  Videos of ``--prior-manifests`` are de-duplicated by
   canonical ``video_id`` (a trailing video extension is ignored), every video of
   ``--exclude-manifests`` (the preregistered holdouts) is removed (0 overlap is asserted), and the
   rest is stratified by ``(dataset, task)`` into ``train`` (``--num-train``), ``val``
   (``--num-val``) and ``reserve`` (``split_manifest.json``).
2. **Temporal sampling mixture.**  Train clips draw a sampling mode per video
   (``--sampling-mix``: uniform whole video / contiguous 4-8 FPS sub-window / contiguous
   source-FPS window); val clips use deterministic uniform whole-video sampling (the downstream
   benchmark protocol).  The mode and the real ``timestamps_sec`` are recorded.
3. **Real sparse inputs.**  The sparse streams are never sliced from the dense teacher: a genuine
   ``SparseFovealViT`` forward runs on each clip's routed regions.  Train policies (per video_id
   hash): 25% ``regular_lattice_valid``, 25% ``sobel_outlier_r025``, 25% ``sobel_b``, 25%
   ``budgeted_init_sobel`` (frame 0 gets ``min(valid_cap, K // 2)`` valid regions, the remaining
   budget goes to frames ``1 .. T-1`` via ``mask_sobel_b``).  Val: ``budgeted_init_sobel``
   (+ optional ``--val-second-policy``).
4. **Per-clip schema** (BF16 unless noted; ``R = grid_h * grid_w``, ``H_m = 2 * grid_h``):

   ==================  ==============================  =========================================
   ``teacher_streams``  ``[T, S, H_m, W_m, D_vis]``     dense Qwen3-VL final + 3 DeepStack levels
   ``sparse_streams``   ``[K_total, S, 4, D_vis]``      sparse forward, ``obs_mask.nonzero()`` order
   ``obs_mask``         ``[T, R]`` bool                 ``obs_mask.sum() == K_total``
   ``periph``           ``[T, H_m, W_m, D_p]``          DINOv2-S/14 @ 224 (384-d) patch grid
   ``sobel_energy``     ``[T, R]`` FP32                 motion-compensated Sobel energy
   ``shifts_px``        ``[T, 2]`` FP32                 global ``(dx, dy)`` frame ``t-1 -> t``
   ``valid_mask``       ``[R]`` bool                    letterbox-valid regions
   ``timestamps_sec``   ``[T]`` FP32
   ==================  ==============================  =========================================

   plus ``video_id, split, dataset, task, sampling_mode, policy_name, native_size, grid_h, grid_w``
   (and ``alt_policies`` for the optional second val policy).
5. ``stream_scales.pt``: per-stream robust RMS (median per-token RMS) over **train clips only**;
   ``cache_manifest.json``: shards, bytes, split counts and the zero-leakage audit.

Shards (``--shard-size`` clips, ~3.2 GiB at 32 real clips) are written atomically; ``--resume``
skips completed shards.  ``--dry-run-stub`` builds a tiny CPU cache (8 train + 4 val synthetic
clips, ``T = 8``, ``size = 128``, ``D_vis = D_p = 32``, ``S = 4``) in seconds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

from jepacodec.benchmarks.real_video import (  # noqa: E402
    VIDEO_EXTENSIONS,
    decode_video_frames_with_meta,
    letterbox_frames_with_meta,
    uniform_frame_indices,
)
from jepacodec.config import GridConfig, PeripheralConfig  # noqa: E402
from jepacodec.foveal.sparse_vit import SparseFovealViT  # noqa: E402
from jepacodec.peripheral.encoder import PeripheralEncoder  # noqa: E402
from jepacodec.routing.mask_policies import (  # noqa: E402
    mask_regular_lattice,
    mask_sobel_b,
    mask_sobel_outlier,
)
from jepacodec.sensors.sobel import MotionCompensatedSobelSensor, compute_static_sobel_magnitude  # noqa: E402

CACHE_VERSION = "p2_feature_cache_v1"
TRAIN_POLICIES: tuple[str, ...] = ("regular_lattice_valid", "sobel_outlier_r025", "sobel_b", "budgeted_init_sobel")
VAL_POLICY = "budgeted_init_sobel"
SAMPLING_MODES: tuple[str, ...] = ("uniform", "subwindow_4_8fps", "fast_source_fps")
DEFAULT_PRIOR = "/home/ubuntu/data/manifest_dev.jsonl,/home/ubuntu/data/manifest_eval.jsonl"
DEFAULT_EXCLUDE = ("/home/ubuntu/data/manifest_holdout_mme_mcq.jsonl,/home/ubuntu/data/manifest_holdout_mme_direct.jsonl,"
                   "/home/ubuntu/data/manifest_holdout_mvbench_dyn.jsonl")
NUM_STREAMS = 4


# --------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------


def stable_seed(*parts: Any) -> int:
    """Process-independent 31-bit hash (SHA-256: uniform even for sequential ids)."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF


def _unit(*parts: Any) -> float:
    """Deterministic uniform ``[0, 1)`` from a hash."""
    return stable_seed(*parts) / float(0x8000_0000)


def _gen(*parts: Any) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(stable_seed(*parts))


def canonical_video_id(video_id: Any) -> str:
    """Video ID without a trailing video-file extension (``x:abc.mp4 -> x:abc``)."""
    vid = str(video_id).strip()
    low = vid.lower()
    for ext in VIDEO_EXTENSIONS:
        if low.endswith(ext.lower()) and len(vid) > len(ext):
            return vid[: -len(ext)]
    return vid


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return path


def _split_paths(spec: str | None) -> list[str]:
    return [p.strip() for p in (spec or "").split(",") if p.strip()]


def load_rows(paths: Sequence[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for p in paths:
        if not Path(p).exists():
            counts[str(p)] = -1
            continue
        r = read_jsonl(p)
        rows.extend(r)
        counts[str(p)] = len(r)
    return rows, counts


def regions_to_grid(x: Tensor, gh: int, gw: int) -> Tensor:
    """Region-major ``[..., R, 4, D]`` -> merged-token raster ``[..., 2*gh, 2*gw, D]``."""
    lead = x.shape[:-3]
    D = x.shape[-1]
    n = len(lead)
    y = x.reshape(*lead, gh, gw, 2, 2, D).permute(*range(n), n, n + 2, n + 1, n + 3, n + 4)
    return y.reshape(*lead, 2 * gh, 2 * gw, D)


# --------------------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------------------


@dataclass
class VideoEntry:
    video_id: str  # canonical
    video_path: str
    dataset: str
    task: str
    n_questions: int = 0
    tasks: list[str] = field(default_factory=list)

    @property
    def stratum(self) -> str:
        return f"{self.dataset}/{self.task}"

    def to_dict(self) -> dict[str, Any]:
        return {"video_id": self.video_id, "video_path": self.video_path, "dataset": self.dataset, "task": self.task,
                "n_questions": self.n_questions, "tasks": self.tasks}


def _largest_remainder(sizes: dict[str, int], n: int) -> dict[str, int]:
    total = sum(sizes.values())
    n = min(int(n), total)
    if total == 0 or n <= 0:
        return {k: 0 for k in sizes}
    raw = {k: n * s / total for k, s in sizes.items()}
    alloc = {k: min(sizes[k], int(math.floor(v))) for k, v in raw.items()}
    rest = n - sum(alloc.values())
    order = sorted(sizes, key=lambda k: (-(raw[k] - math.floor(raw[k])), k))
    while rest > 0:
        moved = False
        for k in order:
            if rest > 0 and alloc[k] < sizes[k]:
                alloc[k] += 1
                rest -= 1
                moved = True
        if not moved:
            break
    return alloc


def dedupe_videos(rows: Sequence[dict[str, Any]]) -> dict[str, VideoEntry]:
    """Canonical video_id -> entry (stratum = most frequent ``(dataset, task)``, ties -> smallest)."""
    acc: dict[str, dict[str, Any]] = {}
    for r in rows:
        if "video_id" not in r:
            continue
        vid = canonical_video_id(r["video_id"])
        a = acc.setdefault(vid, {"paths": [], "strata": {}})
        if r.get("video_path"):
            a["paths"].append(str(r["video_path"]))
        key = (str(r.get("dataset", "-")), str(r.get("task", "-")))
        a["strata"][key] = a["strata"].get(key, 0) + 1
    out: dict[str, VideoEntry] = {}
    for vid, a in acc.items():
        (ds, task), _ = sorted(a["strata"].items(), key=lambda kv: (-kv[1], kv[0]))[0]
        out[vid] = VideoEntry(vid, a["paths"][0] if a["paths"] else "", ds, task, sum(a["strata"].values()),
                              sorted({t for _, t in a["strata"]}))
    return out


def build_video_split(
    prior_rows: Sequence[dict[str, Any]],
    exclude_rows: Sequence[dict[str, Any]],
    num_train: int,
    num_val: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Video-disjoint, holdout-free, ``(dataset, task)``-stratified ``train / val / reserve`` split.

    Val is allocated first (largest-remainder proportional to the strata sizes), then train from
    what is left; every remaining video is ``reserve``.  Within a stratum videos are ordered by a
    seeded hash, so the split is deterministic and stable under manifest re-ordering.
    """
    excluded = {canonical_video_id(r["video_id"]) for r in exclude_rows if "video_id" in r}
    videos = dedupe_videos(prior_rows)
    dropped = sorted(v for v in videos if v in excluded)
    pool = {v: e for v, e in videos.items() if v not in excluded}
    strata: dict[str, list[VideoEntry]] = {}
    for e in pool.values():
        strata.setdefault(e.stratum, []).append(e)
    for k in strata:
        strata[k].sort(key=lambda e: (stable_seed(seed, "split", e.video_id), e.video_id))
    sizes = {k: len(v) for k, v in strata.items()}
    val_alloc = _largest_remainder(sizes, num_val)
    train_alloc = _largest_remainder({k: sizes[k] - val_alloc[k] for k in sizes}, num_train)
    split: dict[str, list[VideoEntry]] = {"train": [], "val": [], "reserve": []}
    for k in sorted(strata):
        vs, tr = val_alloc[k], train_alloc[k]
        split["val"].extend(strata[k][:vs])
        split["train"].extend(strata[k][vs:vs + tr])
        split["reserve"].extend(strata[k][vs + tr:])
    ids = {s: {e.video_id for e in v} for s, v in split.items()}
    audit = {
        "n_prior_rows": len(prior_rows),
        "n_prior_videos": len(videos),
        "n_excluded_videos": len(excluded),
        "excluded_found_in_priors": dropped,
        "train_val_overlap": len(ids["train"] & ids["val"]),
        "train_excluded_overlap": len(ids["train"] & excluded),
        "val_excluded_overlap": len(ids["val"] & excluded),
        "reserve_excluded_overlap": len(ids["reserve"] & excluded),
        "train_reserve_overlap": len(ids["train"] & ids["reserve"]),
        "val_reserve_overlap": len(ids["val"] & ids["reserve"]),
    }
    leaks = {k: v for k, v in audit.items() if k.endswith("_overlap") and v}
    assert not leaks, f"video leakage in split: {leaks}"
    if len(split["train"]) < num_train or len(split["val"]) < num_val:
        audit["shortfall"] = {"train": num_train - len(split["train"]), "val": num_val - len(split["val"])}
    return {
        "seed": seed,
        "train": [e.to_dict() for e in split["train"]],
        "val": [e.to_dict() for e in split["val"]],
        "reserve": [e.to_dict() for e in split["reserve"]],
        "excluded_video_ids": sorted(excluded),
        "strata": {k: {"pool": sizes[k], "val": val_alloc[k], "train": train_alloc[k],
                       "reserve": sizes[k] - val_alloc[k] - train_alloc[k]} for k in sorted(sizes)},
        "audit": audit,
    }


# --------------------------------------------------------------------------------------
# Temporal sampling + masks
# --------------------------------------------------------------------------------------


def parse_mix(spec: str) -> tuple[float, float, float]:
    vals = [float(x) for x in spec.split(",")]
    if len(vals) != 3 or any(v < 0 for v in vals) or sum(vals) <= 0:
        raise ValueError(f"--sampling-mix must be 3 non-negative weights, got {spec!r}")
    s = sum(vals)
    return tuple(v / s for v in vals)  # type: ignore[return-value]


def assign_sampling_mode(video_id: str, split: str, mix: Sequence[float], seed: int) -> str:
    if split != "train":
        return "uniform"
    u = _unit(seed, "sampling-mode", video_id)
    c = 0.0
    for mode, w in zip(SAMPLING_MODES, mix):
        c += w
        if u < c:
            return mode
    return SAMPLING_MODES[-1]


def assign_train_policy(video_id: str, seed: int) -> str:
    return TRAIN_POLICIES[stable_seed(seed, "policy", video_id) % len(TRAIN_POLICIES)]


def sample_frame_indices(mode: str, total: int, src_fps: float, T: int, video_id: str, seed: int
                         ) -> tuple[list[int], str, float]:
    """``(indices [T], effective mode, effective sampling fps)`` for one clip.

    ``uniform``: TSN-centre whole-video sampling (benchmark protocol); ``subwindow_4_8fps``: a
    contiguous window at a hashed target rate in ``[4, 8]`` FPS; ``fast_source_fps``: ``T``
    consecutive source frames.  Too-short videos fall back to ``uniform``.
    """
    total = max(1, int(total))
    src_fps = float(src_fps) if src_fps and src_fps > 0 else 25.0
    if mode == "uniform":
        idx = uniform_frame_indices(total, T)
        dur = total / src_fps
        return idx, "uniform", T / dur if dur > 0 else src_fps
    if mode == "subwindow_4_8fps":
        target = 4.0 + 4.0 * _unit(seed, "target-fps", video_id)
        stride = max(1, int(round(src_fps / target)))
    elif mode == "fast_source_fps":
        stride = 1
    else:
        raise ValueError(f"unknown sampling mode {mode!r}")
    while stride > 1 and (T - 1) * stride + 1 > total:
        stride -= 1
    span = (T - 1) * stride + 1
    if span > total:
        return uniform_frame_indices(total, T), "uniform_short_video", T / max(total / src_fps, 1e-6)
    start = int(_unit(seed, "window-start", video_id) * (total - span + 1))
    return [start + i * stride for i in range(T)], mode, src_fps / stride


def build_mask(policy: str, energy: Tensor, static_energy: Tensor, k: int, grid: int, valid: Tensor | None,
               phase: int) -> Tensor:
    """``[T, R]`` bool mask with exactly ``k`` regions."""
    T, R = energy.shape
    if policy == "sobel_b":
        m = mask_sobel_b(energy, k, valid_mask=valid)
    elif policy == "sobel_outlier_r025":
        m = mask_sobel_outlier(energy, k, reserve=0.25, phase=phase, grid_h=grid, grid_w=grid, valid_mask=valid)
    elif policy == "regular_lattice_valid":
        m = mask_regular_lattice(T, grid, grid, k, phase=phase, valid_mask=valid)
    elif policy == "budgeted_init_sobel":
        vflat = valid.bool().reshape(-1) if valid is not None else torch.ones(R, dtype=torch.bool)
        valid_cap = int(vflat.sum())
        n_init = min(valid_cap, k // 2, R)
        rest = k - n_init
        if T == 1 or rest > (T - 1) * R:
            n_init, rest = min(R, k), k - min(R, k)
        m0 = torch.zeros(R, dtype=torch.bool)
        s0 = static_energy.reshape(-1).double().clone()
        s0[~vflat] = -math.inf  # valid cells first (ties: earliest region)
        order = torch.sort(-s0, stable=True).indices[:n_init]
        m0[order] = True
        m = torch.zeros(T, R, dtype=torch.bool)
        m[0] = m0
        if rest > 0:
            m[1:] = mask_sobel_b(energy[1:], rest, valid_mask=valid).bool().cpu()
    else:
        raise ValueError(f"unknown policy {policy!r}")
    m = m.bool().cpu()
    if int(m.sum()) != k:
        raise RuntimeError(f"policy {policy} produced {int(m.sum())} regions, expected {k}")
    return m


# --------------------------------------------------------------------------------------
# Frame sources
# --------------------------------------------------------------------------------------


def _stub_source_video(video_id: str, n_frames: int, size: int) -> tuple[Tensor, float, bool]:
    """Procedural source video ``[n, 3, size, size]`` at 16 FPS: panning texture + moving blocks
    (+ a 2:1 letterbox for ~1/3 of the videos)."""
    g = _gen("p2-stub-source", video_id)
    pad = n_frames + 8
    low = torch.rand(3, 6, 6, generator=g)
    tex = F.interpolate(low[None], size=(size + pad, size + pad), mode="bilinear", align_corners=False)[0]
    tex = 0.25 + 0.5 * tex + 0.1 * torch.rand(3, size + pad, size + pad, generator=g)
    vx, vy = int(torch.randint(0, 2, (1,), generator=g)), int(torch.randint(0, 2, (1,), generator=g))
    frames = torch.empty(n_frames, 3, size, size)
    blocks = [(int(torch.randint(0, size - 24, (1,), generator=g)), int(torch.randint(0, size - 24, (1,), generator=g)),
               torch.rand(3, generator=g)) for _ in range(3)]
    for t in range(n_frames):
        frames[t] = tex[:, t * vy: t * vy + size, t * vx: t * vx + size]
        for b, (y, x, c) in enumerate(blocks):
            yy = (y + 2 * t * (b + 1)) % (size - 16)
            frames[t, :, yy:yy + 16, x:x + 16] = c.view(3, 1, 1)
    letterbox = stable_seed("letterbox", video_id) % 3 == 0
    return frames.clamp(0, 1), 16.0, letterbox


def _probe_pyav(path: str) -> tuple[int, float]:
    import av  # noqa: PLC0415

    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate or 0.0) or 25.0
        total = int(s.frames or 0)
        if total <= 0 and s.duration is not None and s.time_base is not None:
            total = int(round(float(s.duration * s.time_base) * fps))
        if total <= 0 and c.duration:
            total = int(round(c.duration / 1e6 * fps))
        if total <= 0:
            # Sequential decode fallback for clips (e.g. webm / ssv2) lacking header frame counts.
            total = sum(1 for _ in c.decode(s))
    if total <= 0:
        raise RuntimeError("unknown frame count")
    return total, fps


def _decode_pyav(path: str, indices: Sequence[int], fps: float) -> tuple[Tensor, list[float]]:
    import av  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    need = sorted(set(int(i) for i in indices))
    got: dict[int, tuple[Any, float]] = {}
    with av.open(path) as c:
        s = c.streams.video[0]
        for i, fr in enumerate(c.decode(s)):
            if i in got or i not in need:
                if i > need[-1]:
                    break
                continue
            got[i] = (fr.to_ndarray(format="rgb24"), float(fr.time) if fr.time is not None else i / fps)
            if i >= need[-1]:
                break
    if not got:
        raise RuntimeError("decoded no frames")
    last = max(got)
    picked = [got.get(int(i), got[last]) for i in indices]  # short streams: repeat the last decoded frame
    arr = torch.from_numpy(np.stack([p[0] for p in picked])).permute(0, 3, 1, 2)
    return arr.float() / 255.0, [p[1] for p in picked]


@dataclass
class ClipFrames:
    frames: Tensor  # [T, 3, S, S] float in [0, 1]
    valid: Tensor  # [R] bool
    timestamps: list[float]
    frame_indices: list[int]
    sampling_mode: str
    sampling_fps: float
    src_fps: float
    src_frames: int


def load_clip(entry: dict[str, Any], split: str, args: argparse.Namespace, mix: Sequence[float]) -> ClipFrames:
    T, S, g = args.num_frames, args.native_size, args.grid
    vid = entry["video_id"]
    mode = assign_sampling_mode(vid, split, mix, args.seed)
    if args.dry_run_stub or entry.get("synthetic"):
        src, fps, letterbox = _stub_source_video(vid, args.stub_source_frames, S)
        idx, eff, sfps = sample_frame_indices(mode, src.shape[0], fps, T, vid, args.seed)
        raw = src[idx]
        if letterbox:
            raw = raw[:, :, S // 4: S - S // 4, :]
        frames, meta = letterbox_frames_with_meta(raw, S)
        return ClipFrames(frames, meta.valid_region_mask(g, g).bool(), [i / fps for i in idx], idx, eff, sfps, fps,
                          int(src.shape[0]))
    path = entry["video_path"]
    try:
        total, fps = _probe_pyav(path)
        idx, eff, sfps = sample_frame_indices(mode, total, fps, T, vid, args.seed)
        raw, times = _decode_pyav(path, idx, fps)
        frames, meta = letterbox_frames_with_meta(raw, S)
        return ClipFrames(frames, meta.valid_region_mask(g, g).bool(), times, idx, eff, sfps, fps, total)
    except ImportError:  # pragma: no cover - PyAV missing: uniform decode through the benchmark loader
        frames, times, meta = decode_video_frames_with_meta(path, num_frames=T, target_size=S)
        return ClipFrames(frames.float(), meta.valid_region_mask(g, g).bool(), [float(t) for t in times],
                          list(range(T)), "uniform_fallback", float("nan"), float("nan"), -1)


# --------------------------------------------------------------------------------------
# Encoders
# --------------------------------------------------------------------------------------


def _window_mean(patch_tokens: Tensor, ph: int, pw: int) -> Tensor:
    B, K, _, D = patch_tokens.shape
    return patch_tokens.reshape(B, K, ph // 2, 2, pw // 2, 2, D).mean(dim=(3, 5)).reshape(B, K, -1, D)


class Encoders:
    """Foveal (stub or Qwen3-VL) 4-stream encoder + peripheral (stub or DINOv2-S/14) encoder."""

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        self.device = device
        self.stub = bool(args.dry_run_stub)
        g = args.grid
        geo = SimpleNamespace(native_size=args.native_size, patch_size=args.patch_size, grid_h=g, grid_w=g)
        if self.stub:
            cfg = SimpleNamespace(backbone="stub", model_id=None, embed_dim=args.stub_dim, depth=args.stub_depth,
                                  num_heads=args.stub_heads, use_per_frame_varlen=True)
            torch.manual_seed(args.seed)
            self.vit = SparseFovealViT(cfg, geo, attn_impl="padded").to(device).eval()
            D = args.stub_dim
            self.ds_proj = [(torch.randn(D, D, generator=_gen("p2-pseudo-deepstack", args.seed, i)) / math.sqrt(D))
                            .to(device) for i in range(3)]
            pcfg = PeripheralConfig(backbone="stub", embed_dim=args.stub_dim)
            pgrid = GridConfig(native_size=args.native_size, patch_size=args.patch_size, grid_h=g, grid_w=g)
        else:  # pragma: no cover - needs HF weights
            cfg = SimpleNamespace(backbone="qwen3_vl_4b", model_id=args.model_id or "Qwen/Qwen3-VL-4B-Instruct",
                                  embed_dim=1024, depth=24, num_heads=16, use_per_frame_varlen=True)
            self.vit = SparseFovealViT(cfg, geo).to(device).eval()
            self.ds_proj = []
            pcfg = PeripheralConfig(backbone="dinov2_vits14", embed_dim=384)
            pgrid = GridConfig(native_size=args.native_size, peripheral_size=224, patch_size=args.patch_size,
                               grid_h=g, grid_w=g)
        self.periph = PeripheralEncoder(pcfg, pgrid).to(device).eval()
        if not self.stub:  # pragma: no cover
            self.periph.load_backbone()
            self.periph.to(device)
        self.grid = g

    def _streams(self, out: Any) -> list[Tensor]:
        if self.stub:
            win = _window_mean(out.patch_tokens, self.vit.ph, self.vit.pw)
            return [out.region_tokens[0], *[torch.tanh(win @ w)[0] for w in self.ds_proj]]
        ds = list(out.deepstack_tokens or [])  # pragma: no cover
        if len(ds) != NUM_STREAMS - 1:  # pragma: no cover
            raise RuntimeError(f"expected {NUM_STREAMS - 1} DeepStack levels, got {len(ds)}")
        return [out.region_tokens[0], *[d[0] for d in ds]]  # pragma: no cover

    @torch.no_grad()
    def teacher(self, frames: Tensor) -> Tensor:
        """``[T, S, H_m, W_m, D_vis]`` dense teacher streams."""
        T, R = frames.shape[0], self.vit.num_regions
        st = self._streams(self.vit.forward_dense(frames[None]))
        grids = [regions_to_grid(x.reshape(T, R, 4, -1), self.grid, self.grid) for x in st]
        return torch.stack(grids, dim=1)

    @torch.no_grad()
    def sparse(self, frames: Tensor, mask: Tensor) -> Tensor:
        """``[K, S, 4, D_vis]`` genuine sparse forward over ``mask.nonzero()`` (t-major)."""
        t_idx, r_idx = mask.nonzero(as_tuple=True)
        out = self.vit(frames[None], t_idx[None].to(self.device), r_idx[None].to(self.device), sorted_by_time=True)
        return torch.stack(self._streams(out), dim=1)

    @torch.no_grad()
    def peripheral(self, frames: Tensor) -> Tensor:
        """``[T, H_m, W_m, D_p]`` (2x2 sub-patches per macro-region in raster order)."""
        sub = self.periph(frames[None]).subpatch_latents[0]  # [T, R, 4, D_p]
        return regions_to_grid(sub, self.grid, self.grid)


# --------------------------------------------------------------------------------------
# Cache building
# --------------------------------------------------------------------------------------


def encode_clip(entry: dict[str, Any], split: str, args: argparse.Namespace, enc: Encoders,
                sensor: MotionCompensatedSobelSensor, mix: Sequence[float], k: int) -> dict[str, Any]:
    clip = load_clip(entry, split, args, mix)
    dev = enc.device
    frames = clip.frames.to(dev)
    with torch.no_grad():
        sensor.reset()
        so = sensor(frames[None])
        sensor.reset()
        static = compute_static_sobel_magnitude(frames[None], grid_h=args.grid, grid_w=args.grid)[0]
    energy = so.energy[0].float().cpu()
    shifts = so.shifts[0].float().cpu()
    R = args.grid * args.grid
    vid = entry["video_id"]
    phase = stable_seed(args.seed, vid, "phase") % R
    policy = assign_train_policy(vid, args.seed) if split == "train" else VAL_POLICY
    mask = build_mask(policy, energy, static[0].float().cpu(), k, args.grid, clip.valid, phase)
    sample: dict[str, Any] = {
        "video_id": vid, "split": split, "dataset": entry.get("dataset", "-"), "task": entry.get("task", "-"),
        "sampling_mode": clip.sampling_mode, "policy_name": policy, "native_size": args.native_size,
        "grid_h": args.grid, "grid_w": args.grid,
        "teacher_streams": enc.teacher(frames).to("cpu", torch.bfloat16).contiguous(),
        "sparse_streams": enc.sparse(frames, mask).to("cpu", torch.bfloat16).contiguous(),
        "obs_mask": mask.clone(),
        "periph": enc.peripheral(frames).to("cpu", torch.bfloat16).contiguous(),
        "sobel_energy": energy.contiguous(),
        "shifts_px": shifts.contiguous(),
        "valid_mask": clip.valid.bool().clone(),
        "timestamps_sec": torch.tensor(clip.timestamps, dtype=torch.float32),
        "frame_indices": torch.tensor(clip.frame_indices, dtype=torch.long),
        "sampling_fps": float(clip.sampling_fps),
        "source_fps": float(clip.src_fps),
        "source_frames": int(clip.src_frames),
        "mask_phase": int(phase),
        "k_total": int(k),
    }
    if split == "val" and args.val_second_policy:
        alt = build_mask(args.val_second_policy, energy, static[0].float().cpu(), k, args.grid, clip.valid, phase)
        sample["alt_policies"] = {args.val_second_policy: {
            "obs_mask": alt, "sparse_streams": enc.sparse(frames, alt).to("cpu", torch.bfloat16).contiguous()}}
    return sample


def token_rms(teacher: Tensor) -> Tensor:
    """``[T, S, H, W, D]`` -> ``[S, T*H*W]`` per-token RMS (float32)."""
    x = teacher.float()
    S = x.shape[1]
    return x.pow(2).mean(-1).sqrt().permute(1, 0, 2, 3).reshape(S, -1)


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


def plan_shards(split: dict[str, Any], shard_size: int) -> list[dict[str, Any]]:
    shards = []
    for name in ("train", "val"):
        vids = split[name]
        for i in range(0, len(vids), shard_size):
            shards.append({"split": name, "index": i // shard_size, "name": f"{name}_shard_{i // shard_size:04d}",
                           "videos": vids[i:i + shard_size]})
    return shards


def _video_ids_digest(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


def compute_stream_scales(out_dir: Path, shards: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Median per-token RMS per stream over the TRAIN shards' RMS sidecars only."""
    vals: list[Tensor] = []
    ids: list[str] = []
    for sh in shards:
        if sh["split"] != "train":
            continue
        side = out_dir / f"{sh['name']}.rms.pt"
        if not side.exists():
            continue
        d = torch.load(side, map_location="cpu", weights_only=False)
        vals.append(d["rms"])
        ids.extend(d["video_ids"])
    if not vals:
        raise RuntimeError("no train shards to compute stream scales from")
    rms = torch.cat(vals, dim=1)  # [S, N]
    q = torch.quantile(rms[:, :: max(1, rms.shape[1] // 1_000_000)].float(),
                       torch.tensor([0.05, 0.5, 0.95]), dim=1)  # [3, S]
    return {
        "scales": q[1].clone(), "stat": "median_token_rms", "split": "train", "n_tokens": int(rms.shape[1]),
        "mean_rms": rms.mean(1), "p05_rms": q[0].clone(), "p95_rms": q[2].clone(),
        "train_video_ids": sorted(set(ids)), "train_video_ids_digest": _video_ids_digest(sorted(set(ids))),
    }


def write_dry_run_manifests(root: Path) -> tuple[list[str], list[str]]:
    """Synthetic prior / holdout manifests for ``--dry-run-stub`` (2 holdout videos leak into the
    priors and must be excluded; 1 holdout video is holdout-only)."""
    root.mkdir(parents=True, exist_ok=True)
    strata = [("mme_videoocr", "text_recognition"), ("mme_videoocr", "change_detection"),
              ("mvbench", "action_sequence"), ("mvbench", "moving_direction")]
    dev, ev = [], []
    for i in range(16):
        ds, task = strata[i % 4]
        vid = f"{ds}:synthvid_{i:02d}" + (".mp4" if i % 5 == 0 else "")  # extension variants canonicalise
        row = {"example_id": f"{ds}:q{i:03d}", "dataset": ds, "task": task, "video_id": vid, "video_path": "",
               "question": "What is shown?", "choices": ["a", "b"], "answer_idx": 0, "answer_letter": "A",
               "split": "dev" if i % 2 == 0 else "eval", "synthetic": True}
        (dev if i % 2 == 0 else ev).append(row)
        if i % 3 == 0:  # a second question on the same video (dedup)
            (dev if i % 2 == 0 else ev).append({**row, "example_id": row["example_id"] + "b"})
    hold = [
        {"example_id": "hold:0", "dataset": "mvbench", "task": "action_sequence",
         "video_id": "mvbench:synthvid_10", "question": "q", "choices": ["a", "b"], "answer_idx": 0},
        {"example_id": "hold:1", "dataset": "mvbench", "task": "moving_direction",
         "video_id": "mvbench:synthvid_07.mp4", "question": "q", "choices": ["a", "b"], "answer_idx": 0},
        {"example_id": "hold:2", "dataset": "mvbench", "task": "action_sequence",
         "video_id": "mvbench:holdout_only_99", "question": "q", "choices": ["a", "b"], "answer_idx": 0},
    ]
    p_dev = write_jsonl(dev, root / "manifest_dev.jsonl")
    p_eval = write_jsonl(ev, root / "manifest_eval.jsonl")
    p_hold = write_jsonl(hold, root / "manifest_holdout_synthetic.jsonl")
    return [str(p_dev), str(p_eval)], [str(p_hold)]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prior-manifests", default=DEFAULT_PRIOR)
    p.add_argument("--exclude-manifests", default=DEFAULT_EXCLUDE)
    p.add_argument("--num-train", type=int, default=None, help="default 512 (8 stub)")
    p.add_argument("--num-val", type=int, default=None, help="default 96 (4 stub)")
    p.add_argument("--sampling-mix", default="0.50,0.35,0.15",
                   help="uniform, 4-8 FPS sub-window, source-FPS window weights (train only)")
    p.add_argument("--val-second-policy", default=None, choices=(None, *TRAIN_POLICIES))
    p.add_argument("--num-frames", type=int, default=None, help="T (default 16 / 8 stub)")
    p.add_argument("--keep", type=float, default=0.25)
    p.add_argument("--native-size", type=int, default=None, help="default 512 / 128 stub")
    p.add_argument("--patch-size", type=int, default=None, help="default 16 / 4 stub")
    p.add_argument("--grid", type=int, default=8)
    p.add_argument("--shard-size", type=int, default=None, help="clips per shard (default 32 / 4 stub)")
    p.add_argument("--resume", action="store_true", help="skip completed shards")
    p.add_argument("--min-free-gb", type=float, default=None, help="default 10.0 (0 stub)")
    p.add_argument("--out-dir", default="/home/ubuntu/data/p2_feature_cache")
    p.add_argument("--device", default=None)
    p.add_argument("--model-id", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run-stub", action="store_true")
    p.add_argument("--stub-dim", type=int, default=32)
    p.add_argument("--stub-depth", type=int, default=1)
    p.add_argument("--stub-heads", type=int, default=2)
    p.add_argument("--stub-source-frames", type=int, default=48)
    args = p.parse_args(argv)
    stub = args.dry_run_stub
    defaults = {"num_train": (512, 8), "num_val": (96, 4), "num_frames": (16, 8), "native_size": (512, 128),
                "patch_size": (16, 4), "shard_size": (32, 4), "min_free_gb": (10.0, 0.0)}
    for k, (real, st) in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, st if stub else real)
    if args.device is None:
        args.device = "cpu" if stub else ("cuda" if torch.cuda.is_available() else "cpu")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run_stub:
        priors, excludes = write_dry_run_manifests(out_dir / "dry_run_inputs")
    else:  # pragma: no cover - real data
        priors, excludes = _split_paths(args.prior_manifests), _split_paths(args.exclude_manifests)
    prior_rows, prior_counts = load_rows(priors)
    exclude_rows, exclude_counts = load_rows(excludes)
    if not prior_rows:
        raise SystemExit(f"no prior manifest rows found in {priors}")
    if args.dry_run_stub:
        for r in prior_rows:
            r["synthetic"] = True
    split = build_video_split(prior_rows, exclude_rows, args.num_train, args.num_val, args.seed)
    split["prior_manifests"], split["exclude_manifests"] = prior_counts, exclude_counts
    if args.dry_run_stub:
        for s in ("train", "val", "reserve"):
            for e in split[s]:
                e["synthetic"] = True
    _atomic_json(split, out_dir / "split_manifest.json")

    mix = parse_mix(args.sampling_mix)
    T, g = args.num_frames, args.grid
    R = g * g
    k = int(round(args.keep * T * R))
    device = torch.device(args.device)
    shards = plan_shards(split, args.shard_size)
    enc: Encoders | None = None
    sensor = MotionCompensatedSobelSensor(grid_h=g, grid_w=g).to(device)
    shard_info: list[dict[str, Any]] = []
    skipped = written = 0
    failures: list[dict[str, str]] = []
    geometry: dict[str, Any] | None = None
    for sh in shards:
        pt, meta_p = out_dir / f"{sh['name']}.pt", out_dir / f"{sh['name']}.meta.json"
        planned = [v["video_id"] for v in sh["videos"]]
        if args.resume and pt.exists() and meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("planned_video_ids") == planned and meta.get("cache_version") == CACHE_VERSION:
                shard_info.append(meta)
                geometry = geometry or meta.get("geometry")
                skipped += 1
                continue
        if args.min_free_gb > 0 and free_gb(out_dir) < args.min_free_gb:
            raise SystemExit(f"only {free_gb(out_dir):.1f} GiB free in {out_dir} (< --min-free-gb {args.min_free_gb})")
        if enc is None:
            enc = Encoders(args, device)
        samples, rms, ok_ids = [], [], []
        for entry in sh["videos"]:
            try:
                s = encode_clip(entry, sh["split"], args, enc, sensor, mix, k)
            except Exception as e:  # noqa: BLE001 - an undecodable video is logged, not fatal
                failures.append({"video_id": entry["video_id"], "split": sh["split"], "error": f"{type(e).__name__}: {e}"})
                continue
            samples.append(s)
            ok_ids.append(entry["video_id"])
            if sh["split"] == "train":
                rms.append(token_rms(s["teacher_streams"]))
        _atomic_save({"cache_version": CACHE_VERSION, "split": sh["split"], "samples": samples}, pt)
        if sh["split"] == "train" and rms:
            _atomic_save({"rms": torch.cat(rms, dim=1), "video_ids": ok_ids}, out_dir / f"{sh['name']}.rms.pt")
        s0 = samples[0] if samples else None
        geometry = geometry or ({
            "T": T, "S": int(s0["teacher_streams"].shape[1]), "H_m": int(s0["teacher_streams"].shape[2]),
            "W_m": int(s0["teacher_streams"].shape[3]), "D_vis": int(s0["teacher_streams"].shape[4]),
            "D_p": int(s0["periph"].shape[-1]), "R": R, "K_total": k, "native_size": args.native_size,
            "patch_size": args.patch_size, "grid_h": g, "grid_w": g,
        } if s0 is not None else None)
        meta = {"cache_version": CACHE_VERSION, "name": sh["name"], "split": sh["split"], "path": pt.name,
                "planned_video_ids": planned, "video_ids": ok_ids, "n_clips": len(samples), "bytes": pt.stat().st_size,
                "policies": {s["video_id"]: s["policy_name"] for s in samples},
                "sampling_modes": {s["video_id"]: s["sampling_mode"] for s in samples}, "geometry": geometry}
        _atomic_json(meta, meta_p)
        shard_info.append(meta)
        written += 1

    scales = compute_stream_scales(out_dir, shards)
    _atomic_save(scales, out_dir / "stream_scales.pt")
    cached = {s: sorted(v for m in shard_info if m["split"] == s for v in m["video_ids"]) for s in ("train", "val")}
    excluded = set(split["excluded_video_ids"])
    leak = {
        **split["audit"],
        "cached_train_val_overlap": len(set(cached["train"]) & set(cached["val"])),
        "cached_train_excluded_overlap": len(set(cached["train"]) & excluded),
        "cached_val_excluded_overlap": len(set(cached["val"]) & excluded),
        "stream_scales_video_ids_subset_of_train": set(scales["train_video_ids"]) <= set(cached["train"]),
        "stream_scales_val_overlap": len(set(scales["train_video_ids"]) & set(cached["val"])),
    }
    assert not (leak["cached_train_val_overlap"] or leak["cached_train_excluded_overlap"]
                or leak["cached_val_excluded_overlap"] or leak["stream_scales_val_overlap"]), leak
    total_bytes = sum(int(m["bytes"]) for m in shard_info)
    manifest = {
        "cache_version": CACHE_VERSION,
        "config": {k_: v for k_, v in vars(args).items()},
        "geometry": geometry,
        "schema": {
            "teacher_streams": "[T, S, H_m, W_m, D_vis] bfloat16", "sparse_streams": "[K_total, S, 4, D_vis] bfloat16",
            "obs_mask": "[T, R] bool", "periph": "[T, H_m, W_m, D_p] bfloat16", "sobel_energy": "[T, R] float32",
            "shifts_px": "[T, 2] float32", "valid_mask": "[R] bool", "timestamps_sec": "[T] float32",
            "stream_order": ["final", "deepstack_0", "deepstack_1", "deepstack_2"],
            "sparse_order": "obs_mask.nonzero() (t-major, then region)",
        },
        "splits": {s: {"planned": len(split[s]), "cached": len(cached[s])} for s in ("train", "val")}
                  | {"reserve": {"planned": len(split["reserve"]), "cached": 0}},
        "shards": [{"name": m["name"], "split": m["split"], "path": m["path"], "n_clips": m["n_clips"],
                    "bytes": m["bytes"]} for m in shard_info],
        "total_bytes": total_bytes,
        "total_gib": total_bytes / 2**30,
        "stream_scales": {"path": "stream_scales.pt", "scales": scales["scales"].tolist(),
                          "n_tokens": scales["n_tokens"], "train_video_ids_digest": scales["train_video_ids_digest"]},
        "split_manifest": "split_manifest.json",
        "leakage_audit": leak,
        "failures": failures,
        "run": {"written_shards": written, "skipped_shards": skipped, "seconds": time.perf_counter() - t0},
    }
    _atomic_json(manifest, out_dir / "cache_manifest.json")
    print(f"[p2_cache] train={len(cached['train'])} val={len(cached['val'])} shards written={written} "
          f"skipped={skipped} total={total_bytes / 2**20:.1f} MiB -> {out_dir} ({manifest['run']['seconds']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
