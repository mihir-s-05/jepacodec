#!/usr/bin/env python
"""Phase 2 / Phase A: zero-training oracle intervention + PCA residual-spectrum diagnostic.

Answers, before any codec training, on frozen Qwen3-VL-4B (4 merged visual streams: stream 0 =
final merged tokens, streams 1-3 = the three DeepStack levels):

* Which visual streams matter (final vs DeepStack level 0 / 1 / 2)?
* How much downstream headroom is in **observed sparse repair (1A)** - replacing the sparse
  encodings of the routed regions by their dense-context encodings - versus **unobserved
  missing-region reconstruction (1B)** - filling the unrouted regions of the full canvas?
* How much do model-free temporal reuse baselines (last-observation copy, motion-aligned copy,
  4 dense keyframes) already recover?
* How low-rank is the residual ``F_dense - F_sparse`` (variance explained at ranks
  ``{32, 64, 96, 128, 192, 256, 512}`` per stream), validating the codec bottleneck ranks?

All arms share the SAME routing mask per video (``--policy``; ``T = 16``, ``K = 256`` regions =
1,024 tokens for the 1A corners, the full ``T * R * 4 = 4,096`` canvas for the 1B corners):

1A (1,024 tokens)                         1B (4,096 tokens)
* ``raw_sparse``                          * ``missing_only_oracle_4096`` (sparse obs + dense unobs)
* ``final_only_oracle``                   * ``dense_full_4096`` (teacher)
* ``deepstack_only_oracle``               * ``last_obs_copy_4096``
* ``ds_level_{0,1,2}_oracle``             * ``motion_aligned_copy_4096`` (sensor shifts)
* ``full_gather_oracle``                  * ``keyframe_4_prop_4096`` (dense t in {0, 4, 8, 12})
* ``deepstack_zeroed``

``--native-video-mode`` adds ``nv_raw_sparse`` / ``nv_full_gather_oracle`` / ``nv_dense_full`` on
Qwen3-VL native temporal groups (``temporal_patch_size = 2``) at a matched token budget.

Outputs (``--out-dir``): ``phase_a_records.jsonl`` (one row per question x arm),
``phase_a_summary.json`` and ``phase_a_summary.md``.

``--dry-run-stub`` runs the full pipeline offline on CPU in seconds (tiny real sparse ViT +
3 deterministic pseudo-DeepStack streams + hashed MCQ scorer, procedural clips).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

from jepacodec.benchmarks.real_video import (  # noqa: E402
    decode_video_frames_with_meta,
    letterbox_frames_with_meta,
    uniform_frame_indices,
)
from jepacodec.foveal.sparse_vit import SparseFovealViT  # noqa: E402
from jepacodec.routing.mask_policies import (  # noqa: E402
    aggregate_temporal_pairs,
    mask_regular_lattice,
    mask_sobel_b,
    mask_sobel_outlier,
    pack_mask_hex,
)
from jepacodec.sensors.sobel import MotionCompensatedSobelSensor  # noqa: E402

ARMS_1A: tuple[str, ...] = (
    "raw_sparse", "final_only_oracle", "deepstack_only_oracle", "ds_level_0_oracle", "ds_level_1_oracle",
    "ds_level_2_oracle", "full_gather_oracle", "deepstack_zeroed",
)
ARMS_1B: tuple[str, ...] = (
    "missing_only_oracle_4096", "dense_full_4096", "last_obs_copy_4096", "motion_aligned_copy_4096",
    "keyframe_4_prop_4096",
)
ARMS_NV: tuple[str, ...] = ("nv_raw_sparse", "nv_full_gather_oracle", "nv_dense_full")
ALL_ARMS: tuple[str, ...] = ARMS_1A + ARMS_1B
POLICIES: tuple[str, ...] = ("sobel_b", "sobel_outlier_r025", "regular_lattice_valid")
PCA_RANKS: tuple[int, ...] = (32, 64, 96, 128, 192, 256, 512)
RESIDUAL_KINDS: tuple[str, ...] = ("sparse_repair_residual", "missing_copy_residual", "dense_features")
STREAM_NAMES: tuple[str, ...] = ("final", "deepstack_0", "deepstack_1", "deepstack_2")
REFERENCE_ARM = "raw_sparse"
TEACHER_ARM = "dense_full_4096"
NUM_KEYFRAMES = 4


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------


def stable_seed(*parts: Any) -> int:
    """Process-independent 31-bit hash (SHA-256)."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF


def _gen(*parts: Any) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(stable_seed(*parts))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Tensor):
        return _jsonable(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _call_supported(fn: Callable[..., Any], **kwargs: Any) -> Any:
    """Call ``fn`` with the subset of ``kwargs`` its signature accepts."""
    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    return fn(**{k: v for k, v in kwargs.items() if k in params})


def regions_to_grid(x: Tensor, gh: int, gw: int) -> Tensor:
    """Region-major ``[..., R, 4, D]`` -> merged-token raster ``[..., 2*gh, 2*gw, D]``."""
    lead = x.shape[:-3]
    D = x.shape[-1]
    y = x.reshape(*lead, gh, gw, 2, 2, D)
    n = len(lead)
    y = y.permute(*range(n), n, n + 2, n + 1, n + 3, n + 4)
    return y.reshape(*lead, 2 * gh, 2 * gw, D)


def grid_to_regions(x: Tensor, gh: int, gw: int) -> Tensor:
    """Merged-token raster ``[..., 2*gh, 2*gw, D]`` -> region-major ``[..., R, 4, D]``."""
    lead = x.shape[:-3]
    D = x.shape[-1]
    y = x.reshape(*lead, gh, 2, gw, 2, D)
    n = len(lead)
    y = y.permute(*range(n), n, n + 2, n + 1, n + 3, n + 4)
    return y.reshape(*lead, gh * gw, 4, D)


def _translate(x: Tensor, dy: int, dx: int) -> Tensor:
    """``[..., H, W, D]``: content at ``(y, x)`` moves to ``(y + dy, x + dx)`` (zero fill)."""
    if dy == 0 and dx == 0:
        return x
    H, W = x.shape[-3], x.shape[-2]
    out = torch.zeros_like(x)
    if abs(dy) >= H or abs(dx) >= W:
        return out
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[..., yd, xd, :] = x[..., ys, xs, :]
    return out


def memory_copy_grid(values: Tensor, obs_tok: Tensor, shifts_tokens: Tensor | None = None) -> Tensor:
    """Model-free memory propagation over a merged-token grid.

    Args:
        values: ``[T, S, H, W, D]`` (only observed slots are read).
        obs_tok: ``[T, H, W]`` bool observed tokens.
        shifts_tokens: optional ``[T, 2]`` ``(dx, dy)`` global content motion ``t-1 -> t`` in
            tokens (integer moves with a residual accumulator); ``None`` = identity copy.

    Returns ``[T, S, H, W, D]``: observed = ``values``; unobserved = (shifted) last observation,
    zero before the first observation (or where the shifted memory left the frame).
    """
    T, S, H, W, D = values.shape
    mem = torch.zeros(S, H, W, D, dtype=values.dtype, device=values.device)
    have = torch.zeros(H, W, 1, dtype=torch.bool, device=values.device)
    out = torch.empty_like(values)
    acc = [0.0, 0.0]
    for t in range(T):
        if shifts_tokens is not None and t > 0:
            acc[0] += float(shifts_tokens[t, 0])
            acc[1] += float(shifts_tokens[t, 1])
            mx, my = int(round(acc[0])), int(round(acc[1]))
            acc[0] -= mx
            acc[1] -= my
            mem, have = _translate(mem, my, mx), _translate(have, my, mx)
        o = obs_tok[t].to(values.device).view(1, H, W, 1)
        mem = torch.where(o, values[t], mem)
        have = have | o[0]
        out[t] = torch.where(o, values[t], torch.where(have.unsqueeze(0), mem, torch.zeros_like(mem)))
    return out


def keyframe_indices(T: int, n: int = NUM_KEYFRAMES) -> list[int]:
    """``n`` evenly spaced keyframes (``T = 16 -> [0, 4, 8, 12]``)."""
    return sorted({min(T - 1, int(round(i * T / n))) for i in range(n)})


def build_policy_mask(policy: str, energy: Tensor, k: int, grid: int, valid: Tensor | None, phase: int) -> Tensor:
    """``[T, R]`` bool mask with exactly ``k`` regions for one of :data:`POLICIES`."""
    T, R = energy.shape
    if policy == "sobel_b":
        m = mask_sobel_b(energy, k, valid_mask=valid)
    elif policy == "sobel_outlier_r025":
        m = mask_sobel_outlier(energy, k, reserve=0.25, phase=phase, grid_h=grid, grid_w=grid, valid_mask=valid)
    elif policy == "regular_lattice_valid":
        m = mask_regular_lattice(T, grid, grid, k, phase=phase, valid_mask=valid)
    else:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    m = m.bool().cpu()
    if int(m.sum()) != k:
        raise RuntimeError(f"policy {policy} returned {int(m.sum())} regions, expected {k}")
    return m


# --------------------------------------------------------------------------------------
# Examples
# --------------------------------------------------------------------------------------


@dataclass
class Example:
    example_id: str
    video_id: str
    dataset: str
    task: str
    question: str
    choices: list[str]
    answer_idx: int
    video_path: str = ""
    synth: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def load_manifest_examples(path: str | Path) -> list[Example]:
    """MCQ rows (``>= 2`` choices and a valid ``answer_idx``) of a JSONL manifest."""
    out: list[Example] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            choices = list(d.get("choices") or [])
            ans = d.get("answer_idx")
            if len(choices) < 2 or ans is None or not 0 <= int(ans) < len(choices):
                continue
            out.append(Example(str(d["example_id"]), str(d["video_id"]), str(d.get("dataset", "-")),
                               str(d.get("task", "-")), str(d["question"]), [str(c) for c in choices], int(ans),
                               str(d.get("video_path", "")), metadata=dict(d.get("metadata") or {})))
    return out


def interleave_by_task(exs: Sequence[Example]) -> list[Example]:
    by: dict[str, list[Example]] = {}
    for e in exs:
        by.setdefault(f"{e.dataset}/{e.task}", []).append(e)
    queues = [by[k] for k in sorted(by)]
    out: list[Example] = []
    i = 0
    while any(i < len(q) for q in queues):
        out.extend(q[i] for q in queues if i < len(q))
        i += 1
    return out


def group_by_video(exs: Sequence[Example]) -> list[list[Example]]:
    groups: dict[str, list[Example]] = {}
    for e in exs:
        groups.setdefault(e.video_id, []).append(e)
    return list(groups.values())


def synthetic_examples(n: int, seed: int) -> list[Example]:
    """Offline stand-ins: 2 MCQs per procedural clip (odd clips letterboxed 2:1)."""
    out: list[Example] = []
    for c in range(max(1, math.ceil(n / 2))):
        kind = "cuts" if c % 2 == 0 else "micro"
        vid = f"synthetic:p2a_{kind}_{c:02d}"
        spec = {"kind": kind, "seed": seed + c, "letterbox": c % 2 == 1}
        qa = ([("How many distinct rooms appear in the video?", ["1", "2", "3", "4"], 1),
               ("Does the camera cut back to a room it already showed?", ["yes", "no"], 0)] if kind == "cuts" else
              [("How many brief indicator flashes happen?", ["3", "4", "5", "6"], (seed + c) % 4),
               ("Is any indicator lit on the first frame?", ["yes", "no"], 1)])
        for j, (q, ch, a) in enumerate(qa):
            if len(out) >= n:
                break
            out.append(Example(f"{vid}:{j}", vid, "synthetic", f"synthetic_{kind}", q, ch, a, synth=spec))
    return out


def load_examples(args: argparse.Namespace) -> list[Example]:
    if args.dry_run_stub or not args.manifest:
        return synthetic_examples(args.max_examples, args.seed)
    exs = interleave_by_task(load_manifest_examples(args.manifest))[: args.max_examples]
    return [e for g in group_by_video(exs) for e in g]


def load_frames(ex: Example, args: argparse.Namespace) -> tuple[Tensor, Tensor, list[float]]:
    """``(frames [T, 3, S, S] float in [0, 1], valid [R] bool, timestamps)``."""
    T, S, g = args.num_frames, args.native_size, args.grid
    if ex.synth is not None:
        from jepacodec.benchmarks import generate_micro_events_clip, generate_recurring_cuts_clip  # noqa: PLC0415

        n_gen = max(16, T)
        spec = ex.synth
        if spec["kind"] == "cuts":
            clip = generate_recurring_cuts_clip(spec["seed"], num_frames=n_gen, image_size=S, cut_phase_offset=1)
        else:
            clip = generate_micro_events_clip(spec["seed"], num_frames=n_gen, image_size=S)
        frames = clip.frames[uniform_frame_indices(n_gen, T)].float()
        times = [i / 2.0 for i in range(T)]
        if spec.get("letterbox"):
            frames, meta = letterbox_frames_with_meta(frames[:, :, S // 4: S - S // 4, :], S)
            return frames, meta.valid_region_mask(g, g).bool(), times
        return frames, torch.ones(g * g, dtype=torch.bool), times
    frames, times, meta = decode_video_frames_with_meta(ex.video_path, num_frames=T, target_size=S)
    return frames.float(), meta.valid_region_mask(g, g).bool(), [float(t) for t in times]


# --------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------


@dataclass
class Streams:
    """Final merged tokens + 3 DeepStack levels, each ``[..., 4, D]``."""

    final: Tensor
    deepstack: list[Tensor]

    def stacked(self) -> Tensor:
        return torch.stack([self.final, *self.deepstack], dim=0)

    @staticmethod
    def from_stacked(x: Tensor) -> "Streams":
        return Streams(x[0], [x[i] for i in range(1, x.shape[0])])


def _window_mean(patch_tokens: Tensor, ph: int, pw: int) -> Tensor:
    """``[B, K, ph*pw, D]`` row-major patches -> ``[B, K, (ph/2)*(pw/2), D]`` 2x2-window means."""
    B, K, _, D = patch_tokens.shape
    x = patch_tokens.reshape(B, K, ph // 2, 2, pw // 2, 2, D).mean(dim=(3, 5))
    return x.reshape(B, K, (ph // 2) * (pw // 2), D)


class StubBackend:
    """Tiny real sparse ViT + 3 deterministic pseudo-DeepStack streams + hashed MCQ scorer (CPU)."""

    name = "stub"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        self.device = device
        self.grid = args.grid
        cfg = SimpleNamespace(backbone="stub", model_id=None, embed_dim=args.stub_dim, depth=args.stub_depth,
                              num_heads=args.stub_heads, use_per_frame_varlen=True)
        geo = SimpleNamespace(native_size=args.native_size, patch_size=args.patch_size, grid_h=args.grid,
                              grid_w=args.grid)
        torch.manual_seed(args.seed)
        self.vit = SparseFovealViT(cfg, geo, attn_impl="padded").to(device).eval()
        self.vit_video = SparseFovealViT(cfg, geo, attn_impl="padded", native_video_mode=True).to(device).eval()
        self.vit_video.load_state_dict(self.vit.state_dict(), strict=False)
        D = args.stub_dim
        self.ds_proj = [(torch.randn(D, D, generator=_gen("p2-pseudo-deepstack", args.seed, i)) / math.sqrt(D)).to(device)
                        for i in range(3)]
        self.dim = 64
        self.score_proj = [torch.randn(D, self.dim, generator=_gen("p2-stub-scorer", args.seed, s)) / math.sqrt(D)
                           for s in range(4)]
        self.score_w = (1.0, 0.6, 0.45, 0.3)

    def _streams(self, out: Any, vit: SparseFovealViT) -> Streams:
        win = _window_mean(out.patch_tokens, vit.ph, vit.pw)  # [1, K, 4, D]
        ds = [torch.tanh(win @ w) for w in self.ds_proj]
        return Streams(out.region_tokens[0], [d[0] for d in ds])

    @torch.no_grad()
    def encode_dense(self, frames: Tensor, video: bool = False) -> Streams:
        vit = self.vit_video if video else self.vit
        S, R = vit.num_time_slots(frames.shape[0]), vit.num_regions
        st = self._streams(vit.forward_dense(frames[None].to(self.device)), vit)
        return Streams(st.final.reshape(S, R, 4, -1), [d.reshape(S, R, 4, -1) for d in st.deepstack])

    @torch.no_grad()
    def encode_sparse(self, frames: Tensor, t_idx: Tensor, r_idx: Tensor, video: bool = False) -> Streams:
        vit = self.vit_video if video else self.vit
        out = vit(frames[None].to(self.device), t_idx[None].to(self.device), r_idx[None].to(self.device),
                  sorted_by_time=True)
        return self._streams(out, vit)

    def _text(self, text: str) -> Tensor:
        return torch.randn(self.dim, generator=_gen("p2-stub-text", text))

    @torch.no_grad()
    def score(self, ex: Example, vis: Streams, coords: Tensor, grid_thw: tuple[int, int, int]) -> list[float]:
        del coords, grid_thw
        ctx = 0.5 * self._text(ex.question)
        for s, toks in enumerate([vis.final, *vis.deepstack]):
            v = toks.float().reshape(-1, toks.shape[-1]).mean(0).cpu() @ self.score_proj[s]
            ctx = ctx + self.score_w[s] * v / (v.norm() + 1e-6) * math.sqrt(self.dim)
        scores = torch.stack([ctx @ self._text(c) / math.sqrt(self.dim) for c in ex.choices])
        return [float(x) for x in torch.log_softmax(scores.double(), 0)]


class Qwen3VLBackend:  # pragma: no cover - needs HF weights + a GPU
    """Qwen3-VL-4B: ONE set of weights shared by the sparse ViT(s) and the LLM scorer."""

    name = "qwen3vl"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.foveal import sparse_vit as sv  # noqa: PLC0415
        from jepacodec.oracle.taylor import Qwen3VLTaylorOracle  # noqa: PLC0415

        self.device = device
        self.grid = args.grid
        model_id = args.model_id or Qwen3VLTaylorOracle.DEFAULT_MODEL_ID
        self.oracle = Qwen3VLTaylorOracle(model_id=model_id, device=device).load()
        inner = getattr(self.oracle.model, "model", self.oracle.model)
        visual = getattr(inner, "visual", None) or getattr(self.oracle.model, "visual")
        cfg = SimpleNamespace(backbone="qwen3_vl_4b", model_id=model_id, embed_dim=1024, depth=24, num_heads=16,
                              use_per_frame_varlen=True)
        geo = SimpleNamespace(native_size=args.native_size, patch_size=args.patch_size, grid_h=args.grid,
                              grid_w=args.grid)

        def make(video: bool) -> SparseFovealViT:
            vit = SparseFovealViT(cfg, geo, native_video_mode=video).to(device).eval()
            vit._hf = sv._Qwen3VLBackbone(model_id, vit, visual=visual)
            return vit

        self.vit = make(False)
        self.vit_video = make(True)

    @staticmethod
    def _streams(out: Any) -> Streams:
        ds = list(out.deepstack_tokens or [])
        if len(ds) != 3:
            raise RuntimeError(f"expected 3 DeepStack levels, got {len(ds)}")
        return Streams(out.region_tokens[0], [d[0] for d in ds])

    @torch.no_grad()
    def encode_dense(self, frames: Tensor, video: bool = False) -> Streams:
        vit = self.vit_video if video else self.vit
        S, R = vit.num_time_slots(frames.shape[0]), vit.num_regions
        st = self._streams(vit.forward_dense(frames[None].to(self.device)))
        return Streams(st.final.reshape(S, R, 4, -1), [d.reshape(S, R, 4, -1) for d in st.deepstack])

    @torch.no_grad()
    def encode_sparse(self, frames: Tensor, t_idx: Tensor, r_idx: Tensor, video: bool = False) -> Streams:
        vit = self.vit_video if video else self.vit
        out = vit(frames[None].to(self.device), t_idx[None].to(self.device), r_idx[None].to(self.device),
                  sorted_by_time=True)
        return self._streams(out)

    @torch.no_grad()
    def score(self, ex: Example, vis: Streams, coords: Tensor, grid_thw: tuple[int, int, int]) -> list[float]:
        D = vis.final.shape[-1]
        out = _call_supported(
            self.oracle.score_mcq_choices, question=ex.question, choices=list(ex.choices),
            visual_tokens=vis.final.reshape(-1, D), deepstack_tokens=[d.reshape(-1, D) for d in vis.deepstack],
            coords_tyx=coords.to(self.device), tokens_per_region=4, fixed_grid_thw=tuple(grid_thw),
        )
        return [float(x) for x in out["logprobs"]]


def build_backend(args: argparse.Namespace, device: torch.device) -> Any:
    if args.dry_run_stub or args.backend == "stub":
        return StubBackend(args, device)
    return Qwen3VLBackend(args, device)  # pragma: no cover


# --------------------------------------------------------------------------------------
# PCA residual spectrum
# --------------------------------------------------------------------------------------


class CovAccumulator:
    """Streaming covariance (float64 sums; per-batch Gram in float32 on the input device)."""

    def __init__(self) -> None:
        self.n = 0
        self.s: Tensor | None = None
        self.ss: Tensor | None = None

    def add(self, x: Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        if x.shape[0] == 0:
            return
        if self.s is None:
            self.s = torch.zeros(x.shape[-1], dtype=torch.float64, device=x.device)
            self.ss = torch.zeros(x.shape[-1], x.shape[-1], dtype=torch.float64, device=x.device)
        self.n += int(x.shape[0])
        self.s += x.sum(0).double()
        self.ss += (x.T @ x).double()

    def spectrum(self, ranks: Sequence[int] = PCA_RANKS) -> dict[str, Any]:
        if self.s is None or self.n < 2:
            return {"n_tokens": self.n, "dim": None, "variance_explained": {}, "total_variance": None}
        D = self.s.numel()
        mean = (self.s / self.n).cpu()
        cov = (self.ss.cpu() - self.n * torch.outer(mean, mean)) / (self.n - 1)
        eig = torch.linalg.eigvalsh(0.5 * (cov + cov.T)).clamp_min(0.0).flip(0)
        total = float(eig.sum())
        cum = torch.cumsum(eig, 0) / max(total, 1e-30)

        def rank_at(q: float) -> int:
            return int(torch.searchsorted(cum, torch.tensor(q, dtype=cum.dtype)).item()) + 1

        return {
            "n_tokens": self.n,
            "dim": D,
            "total_variance": total,
            "mean_sq_norm": float((mean * mean).sum()),
            "variance_explained": {str(r): float(cum[min(r, D) - 1]) for r in ranks},
            "rank_capped": {str(r): r >= D for r in ranks},
            "rank_for_90": min(D, rank_at(0.90)),
            "rank_for_95": min(D, rank_at(0.95)),
            "rank_for_99": min(D, rank_at(0.99)),
            "participation_ratio": float(total ** 2 / max(float((eig ** 2).sum()), 1e-30)),
        }


# --------------------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------------------


def _coords(t_idx: Tensor, r_idx: Tensor, grid: int) -> Tensor:
    return torch.stack([t_idx, torch.div(r_idx, grid, rounding_mode="floor"), r_idx % grid], -1).long()


def _cos(a: Tensor, b: Tensor) -> float:
    if a.numel() == 0:
        return float("nan")
    return float(F.cosine_similarity(a.float().reshape(-1, a.shape[-1]), b.float().reshape(-1, b.shape[-1]),
                                     dim=-1, eps=1e-8).mean())


@dataclass
class ArmInput:
    group: str
    vis: Streams
    coords: Tensor
    grid_thw: tuple[int, int, int]
    feat: dict[str, Any] = field(default_factory=dict)


def build_arms(dense: Streams, sparse: Streams, mask: Tensor, shifts_px: Tensor, grid: int, token_px: float
               ) -> tuple[dict[str, ArmInput], dict[str, Tensor]]:
    """All 1A / 1B arm inputs of one video + the residual matrices for the PCA accumulators."""
    T, R = mask.shape
    Hm = Wm = 2 * grid
    dev = dense.final.device
    t_idx, r_idx = mask.nonzero(as_tuple=True)
    ti, ri = t_idx.to(dev), r_idx.to(dev)
    dense_st = dense.stacked()  # [S, T, R, 4, D]
    sparse_st = sparse.stacked().to(dense_st.dtype)  # [S, K, 4, D]
    gather_st = dense_st[:, ti, ri]  # [S, K, 4, D]
    zero_ds = [torch.zeros_like(d) for d in sparse.deepstack]
    coords_obs = _coords(t_idx, r_idx, grid)
    tt, rr = torch.meshgrid(torch.arange(T), torch.arange(R), indexing="ij")
    coords_full = _coords(tt.reshape(-1), rr.reshape(-1), grid)
    gthw = (T, Hm, Wm)
    g = Streams.from_stacked(gather_st)
    s = sparse

    def a1(vis: Streams) -> ArmInput:
        st = vis.stacked()
        feat = {"feat_cos": [_cos(st[i], gather_st[i]) for i in range(st.shape[0])]}
        return ArmInput("1A", vis, coords_obs, gthw, feat)

    arms: dict[str, ArmInput] = {
        "raw_sparse": a1(Streams(s.final, list(s.deepstack))),
        "final_only_oracle": a1(Streams(g.final, list(s.deepstack))),
        "deepstack_only_oracle": a1(Streams(s.final, list(g.deepstack))),
        **{f"ds_level_{lvl}_oracle": a1(Streams(s.final, [g.deepstack[i] if i == lvl else s.deepstack[i]
                                                         for i in range(3)])) for lvl in range(3)},
        "full_gather_oracle": a1(Streams(g.final, list(g.deepstack))),
        "deepstack_zeroed": a1(Streams(s.final, zero_ds)),
    }

    # ---- 1B: full T x R x 4 canvas
    obs_flat = torch.zeros(T, R, dtype=torch.bool, device=dev)
    obs_flat[ti, ri] = True
    sparse_canvas = torch.zeros_like(dense_st)
    sparse_canvas[:, ti, ri] = sparse_st
    missing_only = dense_st.clone()
    missing_only[:, ti, ri] = sparse_st
    obs_tok = obs_flat.view(T, grid, grid).repeat_interleave(2, 1).repeat_interleave(2, 2)  # [T, Hm, Wm]
    grid_vals = regions_to_grid(sparse_canvas, grid, grid).permute(1, 0, 2, 3, 4)  # [T, S, Hm, Wm, D]
    last = memory_copy_grid(grid_vals, obs_tok)
    shifts_tok = shifts_px.float().cpu() / float(token_px)
    moco = memory_copy_grid(grid_vals, obs_tok, shifts_tok)
    last_c = grid_to_regions(last.permute(1, 0, 2, 3, 4), grid, grid)  # [S, T, R, 4, D]
    moco_c = grid_to_regions(moco.permute(1, 0, 2, 3, 4), grid, grid)
    kf = keyframe_indices(T)
    src = torch.tensor([max(k for k in kf if k <= t) for t in range(T)], device=dev)
    key_c = dense_st[:, src]
    unobs = ~obs_flat

    def a2(st: Tensor) -> ArmInput:
        feat = {"feat_cos": [_cos(st[i], dense_st[i]) for i in range(st.shape[0])],
                "feat_cos_unobs": [_cos(st[i][unobs], dense_st[i][unobs]) for i in range(st.shape[0])]}
        S_ = st.shape[0]
        return ArmInput("1B", Streams.from_stacked(st.reshape(S_, T * R, 4, -1)), coords_full, gthw, feat)

    arms.update({
        "missing_only_oracle_4096": a2(missing_only),
        "dense_full_4096": a2(dense_st),
        "last_obs_copy_4096": a2(last_c),
        "motion_aligned_copy_4096": a2(moco_c),
        "keyframe_4_prop_4096": a2(key_c),
    })
    arms["keyframe_4_prop_4096"].feat["keyframes"] = kf

    # ---- residuals for the PCA spectrum (per stream, [N, D])
    has_prev = (last_c.abs().amax(dim=(0, 3, 4)) > 0) & unobs  # [T, R] unobserved with a prior observation
    resid = {
        "sparse_repair_residual": (gather_st.float() - sparse_st.float()),  # [S, K, 4, D]
        "missing_copy_residual": (dense_st[:, has_prev].float() - last_c[:, has_prev].float()),
        "dense_features": gather_st.float(),
    }
    return arms, resid


def build_nv_arms(backend: Any, frames: Tensor, energy: Tensor, valid: Tensor, k_tokens_regions: int, grid: int,
                  policy: str, phase: int) -> tuple[dict[str, ArmInput], Tensor]:
    """Native video mode (temporal groups of 2 frames) at a matched region budget."""
    g_energy = aggregate_temporal_pairs(energy, "max")
    G, R = g_energy.shape
    k = min(k_tokens_regions, G * R)
    mask = build_policy_mask(policy, g_energy, k, grid, valid, phase)
    dense = backend.encode_dense(frames, video=True)
    t_idx, r_idx = mask.nonzero(as_tuple=True)
    sparse = backend.encode_sparse(frames, t_idx, r_idx, video=True)
    dev = dense.final.device
    gather = Streams.from_stacked(dense.stacked()[:, t_idx.to(dev), r_idx.to(dev)])
    coords_obs = _coords(t_idx, r_idx, grid)
    tt, rr = torch.meshgrid(torch.arange(G), torch.arange(R), indexing="ij")
    coords_full = _coords(tt.reshape(-1), rr.reshape(-1), grid)
    gthw = (G, 2 * grid, 2 * grid)
    D = dense.final.shape[-1]
    full = Streams(dense.final.reshape(G * R, 4, D), [d.reshape(G * R, 4, D) for d in dense.deepstack])
    gst = gather.stacked()
    sst = sparse.stacked().to(gst.dtype)
    return {
        "nv_raw_sparse": ArmInput("nv", sparse, coords_obs, gthw,
                                  {"feat_cos": [_cos(sst[i], gst[i]) for i in range(sst.shape[0])]}),
        "nv_full_gather_oracle": ArmInput("nv", gather, coords_obs, gthw, {"feat_cos": [1.0] * gst.shape[0]}),
        "nv_dense_full": ArmInput("nv", full, coords_full, gthw, {"feat_cos": [1.0] * gst.shape[0]}),
    }, mask


# --------------------------------------------------------------------------------------
# Metrics + statistics
# --------------------------------------------------------------------------------------


def mcq_metrics(logprobs: Sequence[float], answer_idx: int) -> dict[str, Any]:
    lp = torch.tensor(list(logprobs), dtype=torch.float64)
    pred = int(lp.argmax())
    others = torch.cat([lp[:answer_idx], lp[answer_idx + 1:]])
    margin = float(lp[answer_idx] - others.max()) if others.numel() else float("inf")
    nll = float(-torch.log_softmax(lp, 0)[answer_idx])
    return {"pred_idx": pred, "correct": int(pred == answer_idx), "margin": margin, "cand_nll": nll,
            "logprobs": [float(x) for x in lp]}


def clustered_paired_bootstrap(rec_a: Sequence[dict[str, Any]], rec_b: Sequence[dict[str, Any]], metric: str,
                               n_boot: int, seed: int, alpha: float = 0.05) -> dict[str, Any] | None:
    """Paired (by ``example_id``), video-clustered percentile bootstrap of ``mean(a - b)``."""
    a = {r["example_id"]: r for r in rec_a if r.get(metric) is not None}
    b = {r["example_id"]: r for r in rec_b if r.get(metric) is not None}
    common = sorted(set(a) & set(b))
    if not common:
        return None
    by_vid: dict[str, list[float]] = {}
    for e in common:
        by_vid.setdefault(str(a[e]["video_id"]), []).append(float(a[e][metric]) - float(b[e][metric]))
    order = sorted(by_vid)
    s = torch.tensor([sum(by_vid[v]) for v in order], dtype=torch.float64)
    n = torch.tensor([float(len(by_vid[v])) for v in order], dtype=torch.float64)
    diff = float(s.sum() / n.sum())
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randint(0, len(order), (max(1, int(n_boot)), len(order)), generator=gen)
    boot = s[idx].sum(1) / n[idx].sum(1)
    lo, hi = torch.quantile(boot, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)).tolist()
    return {"metric": metric, "mean_a": statistics.fmean(float(a[e][metric]) for e in common),
            "mean_b": statistics.fmean(float(b[e][metric]) for e in common), "diff": diff, "ci95_lo": float(lo),
            "ci95_hi": float(hi), "p_le_0": float((boot <= 0).double().mean()), "n_videos": len(order),
            "n_questions": len(common), "n_boot": int(n_boot)}


def arm_rows(records: Sequence[dict[str, Any]], arms: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for arm in arms:
        rs = [r for r in records if r["arm"] == arm]
        if not rs:
            continue

        def mean(key: str) -> float | None:
            vals = [float(r[key]) for r in rs if r.get(key) is not None and math.isfinite(float(r[key]))]
            return statistics.fmean(vals) if vals else None

        fc = [r["feat_cos"] for r in rs if r.get("feat_cos")]
        rows.append({
            "arm": arm, "group": rs[0]["group"], "n": len(rs), "acc": mean("correct"), "margin": mean("margin"),
            "cand_nll": mean("cand_nll"), "agree_dense": mean("agree_dense"), "tokens": mean("n_visual_tokens"),
            "feat_cos": [statistics.fmean(v[i] for v in fc if v[i] is not None and math.isfinite(v[i]))
                         for i in range(len(fc[0]))] if fc else None,
        })
    return rows


def headroom(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by = {r["arm"]: r for r in rows}
    out: dict[str, Any] = {}
    for m in ("acc", "margin", "cand_nll"):
        def d(a: str, b: str = REFERENCE_ARM) -> float | None:
            if a in by and b in by and by[a][m] is not None and by[b][m] is not None:
                return float(by[a][m]) - float(by[b][m])
            return None

        h1b = d("missing_only_oracle_4096")
        rec = {}
        for arm in ("last_obs_copy_4096", "motion_aligned_copy_4096", "keyframe_4_prop_4096"):
            v = d(arm)
            rec[arm] = (v / h1b) if (v is not None and h1b not in (None, 0.0)) else None
        out[m] = {
            "1A_sparse_repair_headroom": d("full_gather_oracle"),
            "1B_missing_region_headroom": h1b,
            "dense_teacher_gap": d("dense_full_4096"),
            "final_stream_gain": d("final_only_oracle"),
            "deepstack_gain": d("deepstack_only_oracle"),
            "ds_level_gain": [d(f"ds_level_{i}_oracle") for i in range(3)],
            "deepstack_zeroed_delta": d("deepstack_zeroed"),
            "copy_recovery_fraction_of_1B": rec,
        }
    return out


# --------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------


def _fmt(v: Any, spec: str = ".3f") -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return format(v, spec) if math.isfinite(v) else "-"
    if isinstance(v, (list, tuple)):
        return "/".join(_fmt(x, ".2f") for x in v)
    return str(v)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    cfg = summary["config"]
    L = [f"# Phase 2 / Phase A oracle diagnostic ({cfg['backend']}, policy `{cfg['policy']}`)", "",
         f"- examples: {summary['n_examples']} questions / {summary['n_videos']} videos; T={cfg['num_frames']}, "
         f"K={cfg['k_regions']} regions ({cfg['k_regions'] * 4} tokens), full canvas {cfg['canvas_tokens']} tokens",
         f"- wall time: {summary['timing']['total_s']:.1f} s", "", "## Arms", "",
         "| Arm | Group | N | Acc | Margin | Cand NLL | Agree dense | Tokens | Feat cos (final/ds0/ds1/ds2) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in summary["arms"]:
        L.append(f"| {r['arm']} | {r['group']} | {r['n']} | {_fmt(r['acc'])} | {_fmt(r['margin'])} | "
                 f"{_fmt(r['cand_nll'])} | {_fmt(r['agree_dense'])} | {_fmt(r['tokens'], '.0f')} | {_fmt(r['feat_cos'])} |")
    L += ["", "## Headroom (accuracy deltas vs `raw_sparse`)", ""]
    h = summary["headroom"]["acc"]
    for k, v in h.items():
        L.append(f"- {k}: {_fmt(v) if not isinstance(v, dict) else ', '.join(f'{a}={_fmt(b)}' for a, b in v.items())}")
    L += ["", "## Paired video-clustered bootstrap", "", "| A | B | Metric | Mean A | Mean B | Diff | CI95 | P(<=0) |",
          "|---|---|---|---|---|---|---|---|"]
    for c in summary["comparisons"]:
        L.append(f"| {c['a']} | {c['b']} | {c['metric']} | {_fmt(c['mean_a'])} | {_fmt(c['mean_b'])} | "
                 f"{_fmt(c['diff'])} | [{_fmt(c['ci95_lo'])}, {_fmt(c['ci95_hi'])}] | {_fmt(c['p_le_0'], '.2f')} |")
    L += ["", "## PCA residual spectrum (fraction of variance explained at rank r)", ""]
    ranks = [str(r) for r in PCA_RANKS]
    L.append("| Residual | Stream | N | D | " + " | ".join(f"r={r}" for r in ranks) + " | r90 | r95 | r99 | PR |")
    L.append("|---|---|---|---|" + "---|" * (len(ranks) + 4))
    for kind, per_stream in summary["pca"].items():
        for sname, sp in per_stream.items():
            ve = sp.get("variance_explained", {})
            capped = sp.get("rank_capped", {})
            L.append(f"| {kind} | {sname} | {sp['n_tokens']} | {_fmt(sp.get('dim'))} | "
                     + " | ".join(_fmt(ve.get(r)) + ("*" if capped.get(r) else "") for r in ranks)
                     + f" | {_fmt(sp.get('rank_for_90'))} | {_fmt(sp.get('rank_for_95'))} | {_fmt(sp.get('rank_for_99'))}"
                     f" | {_fmt(sp.get('participation_ratio'), '.1f')} |")
    L += ["", "`*` = rank >= feature dim D (trivially 1.0). r90/r95/r99 = smallest rank reaching 90/95/99% "
          "of the variance; PR = participation ratio (effective rank)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=None, help="JSONL MCQ manifest (default: procedural stand-ins)")
    p.add_argument("--max-examples", type=int, default=None, help="questions (default 96 real / 4 stub)")
    p.add_argument("--policy", default="sobel_b", choices=POLICIES)
    p.add_argument("--native-video-mode", action="store_true", help="also run native temporal-group arms")
    p.add_argument("--device", default=None)
    p.add_argument("--dry-run-stub", action="store_true", help="offline CPU stub run (seconds)")
    p.add_argument("--backend", default="qwen3vl", choices=("qwen3vl", "stub"))
    p.add_argument("--model-id", default=None)
    p.add_argument("--out-dir", default="results/p2_phase_a_oracle")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-frames", type=int, default=None, help="T (default 16 real / 8 stub)")
    p.add_argument("--keep", type=float, default=0.25, help="routed fraction of the T x R regions")
    p.add_argument("--native-size", type=int, default=None, help="default 512 real / 128 stub")
    p.add_argument("--patch-size", type=int, default=None, help="default 16 real / 4 stub")
    p.add_argument("--grid", type=int, default=8)
    p.add_argument("--stub-dim", type=int, default=32)
    p.add_argument("--stub-depth", type=int, default=1)
    p.add_argument("--stub-heads", type=int, default=2)
    args = p.parse_args(argv)
    stub = args.dry_run_stub or args.backend == "stub"
    if args.max_examples is None:
        args.max_examples = 4 if stub else 96
    if args.num_frames is None:
        args.num_frames = 8 if stub else 16
    if args.native_size is None:
        args.native_size = 128 if stub else 512
    if args.patch_size is None:
        args.patch_size = 4 if stub else 16
    if args.device is None:
        args.device = "cpu" if stub else ("cuda" if torch.cuda.is_available() else "cpu")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = build_backend(args, device)
    examples = load_examples(args)
    groups = group_by_video(examples)
    T, g = args.num_frames, args.grid
    R = g * g
    K = int(round(args.keep * T * R))
    token_px = args.native_size / (2 * g)
    sensor = MotionCompensatedSobelSensor(grid_h=g, grid_w=g).to(device)
    acc = {kind: [CovAccumulator() for _ in STREAM_NAMES] for kind in RESIDUAL_KINDS}
    records: list[dict[str, Any]] = []
    per_video_s: list[float] = []
    arm_names = list(ALL_ARMS) + (list(ARMS_NV) if args.native_video_mode else [])

    for exs in groups:
        tv = time.perf_counter()
        ex0 = exs[0]
        frames, valid, _times = load_frames(ex0, args)
        frames = frames.to(device)
        with torch.no_grad():
            sensor.reset()
            so = sensor(frames[None])
            sensor.reset()
        energy, shifts = so.energy[0].float().cpu(), so.shifts[0].float().cpu()
        phase = stable_seed(args.seed, ex0.video_id, "phase") % R
        mask = build_policy_mask(args.policy, energy, K, g, valid, phase)
        t_idx, r_idx = mask.nonzero(as_tuple=True)
        dense = backend.encode_dense(frames)
        sparse = backend.encode_sparse(frames, t_idx, r_idx)
        arms, resid = build_arms(dense, sparse, mask, shifts, g, token_px)
        for kind, x in resid.items():
            for s in range(x.shape[0]):
                acc[kind][s].add(x[s])
        nv_mask_hex = None
        if args.native_video_mode:
            nv_arms, nv_mask = build_nv_arms(backend, frames, energy, valid, K, g, args.policy, phase)
            arms.update(nv_arms)
            nv_mask_hex = pack_mask_hex(nv_mask)
        mask_hex = pack_mask_hex(mask)
        for ex in exs:
            per_arm: dict[str, dict[str, Any]] = {}
            for name in arm_names:
                a = arms[name]
                lp = backend.score(ex, a.vis, a.coords, a.grid_thw)
                m = mcq_metrics(lp, ex.answer_idx)
                per_arm[name] = {
                    "example_id": ex.example_id, "video_id": ex.video_id, "dataset": ex.dataset, "task": ex.task,
                    "arm": name, "group": a.group, "policy": args.policy, "answer_idx": ex.answer_idx,
                    "n_visual_tokens": int(a.vis.final.reshape(-1, a.vis.final.shape[-1]).shape[0]),
                    "n_regions": int(a.coords.shape[0]), **m, **{k: v for k, v in a.feat.items()},
                    "mask_hex": nv_mask_hex if a.group == "nv" else mask_hex,
                }
            teacher = per_arm[TEACHER_ARM]["pred_idx"]
            nv_teacher = per_arm["nv_dense_full"]["pred_idx"] if "nv_dense_full" in per_arm else None
            for name, r in per_arm.items():
                ref = nv_teacher if r["group"] == "nv" else teacher
                r["agree_dense"] = int(r["pred_idx"] == ref)
                records.append(r)
        _sync(device)
        per_video_s.append(time.perf_counter() - tv)

    with (out_dir / "phase_a_records.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(_jsonable(r), sort_keys=True) + "\n")

    rows = arm_rows(records, arm_names)
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_arm.setdefault(r["arm"], []).append(r)
    comparisons = []
    for base in (REFERENCE_ARM, TEACHER_ARM):
        for arm in ALL_ARMS:
            if arm == base:
                continue
            for metric in ("correct", "margin", "cand_nll"):
                c = clustered_paired_bootstrap(by_arm.get(arm, []), by_arm.get(base, []), metric, args.n_boot,
                                               args.seed)
                if c is not None:
                    comparisons.append({"a": arm, "b": base, **c})
    pca = {kind: {STREAM_NAMES[s]: acc[kind][s].spectrum(PCA_RANKS) for s in range(len(STREAM_NAMES))}
           for kind in RESIDUAL_KINDS}
    summary = {
        "config": {
            "backend": backend.name, "policy": args.policy, "num_frames": T, "grid": g, "native_size": args.native_size,
            "patch_size": args.patch_size, "keep": args.keep, "k_regions": K, "canvas_tokens": T * R * 4,
            "native_video_mode": bool(args.native_video_mode), "n_boot": args.n_boot, "seed": args.seed,
            "manifest": args.manifest, "keyframes": keyframe_indices(T), "token_px": token_px,
            "pca_ranks": list(PCA_RANKS), "streams": list(STREAM_NAMES),
        },
        "n_examples": len(examples),
        "n_videos": len(groups),
        "arms": rows,
        "headroom": headroom(rows),
        "comparisons": comparisons,
        "pca": pca,
        "timing": {"total_s": time.perf_counter() - t_start,
                   "per_video_s_mean": statistics.fmean(per_video_s) if per_video_s else None},
    }
    (out_dir / "phase_a_summary.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    write_markdown(out_dir / "phase_a_summary.md", summary)
    print(f"[phase_a] {len(examples)} questions / {len(groups)} videos x {len(arm_names)} arms -> {out_dir} "
          f"({summary['timing']['total_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
