#!/usr/bin/env python
"""P0 / P1 real-video evaluation harness: Dense-Gather vs Sparse-Encode decomposition.

Stages
------
``--stage p0``
    1. **Full-keep parity**: the sparse-encode path with every region kept vs the native
       dense path. Gate: mean token cosine ``> 0.999`` and 100% top-answer agreement.
    2. **Dense retention**: :func:`evaluate_sparse_retention` at keep ratios
       ``1.0, 0.998, 0.5, 0.25, 0.21`` (sparse vs dense features of the kept regions).

``--stage p1``
    The 6-way decomposition at a matched 25% budget (``K = 128`` of ``8 x 64`` regions per
    chunk = 512 LLM tokens per chunk on the 512 px Qwen3-VL geometry):

    1. ``text_only``                 no visual tokens.
    2. ``dense_full``                every region of every frame (4x the budget; ceiling).
    3. ``temporal_stride``           ``A-strided-hi-res``: 2 full 512 px frames per chunk.
    4. ``spatial_downsample``        all 8 frames at 256 px (same 512 tokens per chunk).
    5. ``dense_gather_<router>``     dense encoding, then gather the router's ``K`` regions
                                     -> isolates *selection quality*.
    6. ``sparse_encode_<router>``    genuinely sparse encoding of the *same* masks
                                     -> isolates *sparse-encoding loss*.

    Routers: ``uniform`` (per-frame balanced random), ``sobel_b`` (arm B, global Sobel top-K),
    ``sobel_outlier_cov`` (per-frame robust Sobel outliers + 25% coverage reserve),
    ``dinov2_sobel`` / ``vjepa_sobel`` (peripheral feature surprise + Sobel, 25% reserve).

Every (example, arm) is written to ``records.jsonl`` with the realised per-frame region
counts and the *exact* per-frame block-diagonal attention FLOPs
(:func:`compute_actual_sparse_attn_flops`, ``sum_t (n_t P)^2``), then summarised with
video-clustered paired bootstrap CIs (:func:`paired_video_bootstrap_ci`).

``--dry-run-stub`` runs the whole harness offline on CPU with a tiny stub ViT, a hashed
stub MCQ scorer and synthetic clips (or ``--manifest`` videos), in about a second.

Examples::

    python scripts/run_p0_p1_real_eval.py --stage p1 --dry-run-stub --out-dir results/p1_stub
    python scripts/run_p0_p1_real_eval.py --stage p1 --manifest /home/ubuntu/data/manifest_dev.jsonl \\
        --max-examples 48 --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

from jepacodec.benchmarks import generate_micro_events_clip, generate_recurring_cuts_clip  # noqa: E402
from jepacodec.benchmarks.real_video import (  # noqa: E402
    LETTERS,
    VideoQAExample,
    accuracy_by,
    decode_video_frames,
    load_manifest,
    paired_video_bootstrap_ci,
)
from jepacodec.profiling import PRESETS, compute_actual_sparse_attn_flops  # noqa: E402
from jepacodec.sensors.sobel import MotionCompensatedSobelSensor  # noqa: E402

P1_ROUTERS: tuple[str, ...] = ("uniform", "sobel_b", "sobel_outlier_cov", "dinov2_sobel", "vjepa_sobel")
BASE_ARMS: tuple[str, ...] = ("text_only", "dense_full", "temporal_stride", "spatial_downsample")
P1_ARMS: tuple[str, ...] = (
    BASE_ARMS + tuple(f"dense_gather_{r}" for r in P1_ROUTERS) + tuple(f"sparse_encode_{r}" for r in P1_ROUTERS)
)
RETENTION_KEEPS: tuple[float, ...] = (1.0, 0.998, 0.5, 0.25, 0.21)
PARITY_COS_GATE = 0.999
BASELINE_ARM = "temporal_stride"


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------


def _stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def _gen(*parts: Any) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(_stable_seed(*parts))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _coprime_step(n: int) -> int:
    step = max(1, int(round(n * 0.381966)))  # golden-ratio stride spreads points evenly
    while math.gcd(step, n) != 1:
        step += 1
    return step


def _zscore(x: Tensor) -> Tensor:
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-6)


def _call_with_supported_kwargs(fn: Callable[..., Any], **kwargs: Any) -> Any:  # pragma: no cover - real backend
    import inspect  # noqa: PLC0415

    params = inspect.signature(fn).parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    return fn(**{k: v for k, v in kwargs.items() if k in params})


# --------------------------------------------------------------------------------------
# Examples
# --------------------------------------------------------------------------------------


@dataclass
class LoadedExample:
    ex: VideoQAExample
    frames: Tensor  # [T, 3, S, S] in [0, 1]
    decode_ms: float = 0.0


def interleave_by_task(examples: Sequence[VideoQAExample]) -> list[VideoQAExample]:
    """Round-robin over tasks (stable within a task) so ``--max-examples`` covers every task."""
    by_task: dict[str, list[VideoQAExample]] = {}
    for e in examples:
        by_task.setdefault(f"{e.dataset}/{e.task}", []).append(e)
    queues = [by_task[k] for k in sorted(by_task)]
    out: list[VideoQAExample] = []
    i = 0
    while any(i < len(q) for q in queues):
        out.extend(q[i] for q in queues if i < len(q))
        i += 1
    return out


def synthetic_examples(n: int, num_frames: int, size: int, seed: int) -> list[LoadedExample]:
    """Offline stand-ins: recurring-cut and micro-event clips with 2 MCQs per video."""
    out: list[LoadedExample] = []
    n_clips = max(1, math.ceil(n / 2))
    for c in range(n_clips):
        if c % 2 == 0:
            clip = generate_recurring_cuts_clip(seed + c, num_frames=num_frames, image_size=size,
                                                cut_phase_offset=1 + c % 3, name=f"syn_cuts_{c:02d}")
            rooms = len(set(clip.metadata["room_schedule"]))
            qa = [("How many distinct rooms appear in the video?", [str(k) for k in range(1, 5)], min(3, rooms - 1)),
                  ("Does the camera cut back to a room it already showed?", ["yes", "no"],
                   0 if bool(clip.familiar_cut_mask.any()) else 1)]
        else:
            clip = generate_micro_events_clip(seed + c, num_frames=num_frames, image_size=size, name=f"syn_micro_{c:02d}")
            ev = len(clip.metadata["events"])
            qa = [("How many brief indicator flashes happen?", [str(k) for k in range(3, 8)], min(4, max(0, ev - 3))),
                  ("Is any indicator lit on the first frame?", ["yes", "no"], 1)]
        for j, (q, choices, ans) in enumerate(qa):
            if len(out) >= n:
                break
            ex = VideoQAExample(
                example_id=f"synthetic:{clip.name}:{j}", dataset="synthetic", task=f"synthetic_{clip.slice_id}",
                video_id=f"synthetic:{clip.name}", video_path="", question=q, choices=choices,
                answer_idx=ans, answer_letter=LETTERS[ans], split="dev", metadata={"synthetic": True},
            )
            out.append(LoadedExample(ex, clip.frames))
    return out


def load_examples(args: argparse.Namespace, size: int) -> list[LoadedExample]:
    if not args.manifest:
        return synthetic_examples(args.max_examples, args.num_frames, size, args.seed)
    exs = load_manifest(args.manifest)
    if args.split:
        exs = [e for e in exs if e.split == args.split]
    if args.tasks:
        keep = set(args.tasks.split(","))
        exs = [e for e in exs if e.task in keep]
    exs = interleave_by_task(exs)[: args.max_examples]
    first_seen = {v: i for i, v in reversed(list(enumerate(e.video_id for e in exs)))}
    exs = sorted(exs, key=lambda e: first_seen[e.video_id])  # stable: questions of a video adjacent
    out: list[LoadedExample] = []
    cur: tuple[str, Tensor, float] | None = None
    for e in exs:
        if cur is None or cur[0] != e.video_path:  # decode each video once, keep one in memory
            t0 = time.perf_counter()
            frames, _ = decode_video_frames(e.video_path, num_frames=args.num_frames, target_size=size)
            frames = (frames * 255.0).round().to(torch.uint8)  # 4x smaller while queued
            cur = (e.video_path, frames, (time.perf_counter() - t0) * 1000.0)
        out.append(LoadedExample(e, cur[1], cur[2]))
    return out


# --------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------


class StubMCQScorer:
    """Deterministic stand-in for the LLM: hashed text embeddings + projected visual mean."""

    def __init__(self, vis_dim: int, dim: int = 64, seed: int = 0) -> None:
        self.dim = dim
        self.proj = torch.randn(vis_dim, dim, generator=_gen("stub-scorer", seed)) / math.sqrt(vis_dim)

    def _text(self, text: str) -> Tensor:
        return torch.randn(self.dim, generator=_gen("stub-text", text))

    def score(self, question: str, choices: Sequence[str], visual_tokens: Tensor | None) -> Tensor:
        ctx = 0.5 * self._text(question)
        if visual_tokens is not None and visual_tokens.numel() > 0:
            v = visual_tokens.float().reshape(-1, visual_tokens.shape[-1]).mean(0).cpu() @ self.proj
            ctx = ctx + v / (v.norm() + 1e-6) * math.sqrt(self.dim)
        return torch.stack([ctx @ self._text(c) / math.sqrt(self.dim) for c in choices])


@dataclass
class VisualBundle:
    """Merged visual tokens + optional per-layer DeepStack features."""

    tokens: Tensor  # [..., tpr, D]
    deepstack: list[Tensor] | None = None  # each matching tokens shape


class StubBackend:
    """Tiny real sparse ViT (:class:`SparseFovealViT` stub) + hashed MCQ scorer, CPU friendly."""

    name = "stub"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.foveal.sparse_vit import SparseFovealViT  # noqa: PLC0415

        self.device = device
        self.native_size, self.patch_size, self.grid = args.native_size, args.patch_size, args.grid
        cfg = SimpleNamespace(backbone="stub", model_id=None, embed_dim=args.stub_dim, depth=args.stub_depth,
                              num_heads=args.stub_heads, use_per_frame_varlen=True)
        hi = SimpleNamespace(native_size=self.native_size, patch_size=self.patch_size, grid_h=self.grid, grid_w=self.grid)
        lo = SimpleNamespace(native_size=self.native_size // 2, patch_size=self.patch_size,
                             grid_h=self.grid // 2, grid_w=self.grid // 2)
        torch.manual_seed(args.seed)
        self.vit = SparseFovealViT(cfg, hi, attn_impl="padded").to(device).eval()
        self.vit_low = SparseFovealViT(cfg, lo, attn_impl="padded").to(device).eval()
        self.vit_low.load_state_dict(self.vit.state_dict(), strict=False)  # same weights, half resolution
        self.vit_ref = SparseFovealViT(cfg, hi, attn_impl="mask").to(device).eval()  # independent attention impl
        self.vit_ref.load_state_dict(self.vit.state_dict(), strict=False)
        self.scorer = StubMCQScorer(args.stub_dim, seed=args.seed)
        self.patches_per_region = self.vit.patches_per_region
        self.tokens_per_region = self.vit.tokens_per_region

    @staticmethod
    def _unpack_dense(out: Any, T: int, R: int) -> VisualBundle:
        tpr = out.region_tokens.shape[2]
        tok = out.region_tokens[0].view(T, R, tpr, -1)
        ds = [d[0].view(T, R, tpr, -1) for d in out.deepstack_tokens] if out.deepstack_tokens else None
        return VisualBundle(tok, ds)

    @torch.no_grad()
    def encode_dense_bundle(self, frames: Tensor) -> VisualBundle:
        """``[T, 3, S, S]`` -> ``VisualBundle([T, R, tpr, D], deepstack)``."""
        out = self.vit.forward_dense(frames[None].to(self.device))
        return self._unpack_dense(out, frames.shape[0], self.vit.num_regions)

    @torch.no_grad()
    def encode_dense(self, frames: Tensor) -> Tensor:
        """``[T, 3, S, S]`` -> ``[T, R, tpr, D]``."""
        return self.encode_dense_bundle(frames).tokens

    @torch.no_grad()
    def encode_sparse_bundle(self, frames: Tensor, t_idx: Tensor, r_idx: Tensor) -> VisualBundle:
        """Sparse forward of the selected cells of one chunk -> ``VisualBundle([K, tpr, D], deepstack)``."""
        out = self.vit(frames[None].to(self.device), t_idx[None].to(self.device), r_idx[None].to(self.device))
        ds = [d[0] for d in out.deepstack_tokens] if out.deepstack_tokens else None
        return VisualBundle(out.region_tokens[0], ds)

    @torch.no_grad()
    def encode_sparse(self, frames: Tensor, t_idx: Tensor, r_idx: Tensor) -> Tensor:
        """Sparse forward of the selected cells of one chunk -> ``[K, tpr, D]``."""
        return self.encode_sparse_bundle(frames, t_idx, r_idx).tokens

    @torch.no_grad()
    def encode_lowres_bundle(self, frames: Tensor) -> VisualBundle:
        """Every frame at half resolution -> ``VisualBundle([T, R/4, tpr, D], deepstack)``."""
        S = self.native_size // 2
        low = F.interpolate(frames.to(self.device).float(), size=(S, S), mode="bilinear",
                            align_corners=False, antialias=True)
        out = self.vit_low.forward_dense(low[None])
        return self._unpack_dense(out, frames.shape[0], self.vit_low.num_regions)

    @torch.no_grad()
    def encode_lowres(self, frames: Tensor) -> Tensor:
        """Every frame at half resolution -> ``[T, R/4, tpr, D]``."""
        return self.encode_lowres_bundle(frames).tokens

    @torch.no_grad()
    def encode_native_reference_bundle(self, frames: Tensor) -> VisualBundle:
        """Native dense path (different attention implementation) -> ``VisualBundle([T, R, tpr, D], deepstack)``."""
        out = self.vit_ref.forward_dense(frames[None].to(self.device))
        return self._unpack_dense(out, frames.shape[0], self.vit_ref.num_regions)

    @torch.no_grad()
    def encode_native_reference(self, frames: Tensor) -> Tensor:
        """Native dense path (different attention implementation) -> ``[T, R, tpr, D]``."""
        return self.encode_native_reference_bundle(frames).tokens

    def score(
        self,
        ex: VideoQAExample,
        visual_tokens: Tensor | None,
        coords_tyx: Tensor | None = None,
        deepstack_tokens: Sequence[Tensor] | None = None,
    ) -> Tensor:
        del coords_tyx, deepstack_tokens
        return self.scorer.score(ex.question, ex.choices, visual_tokens)

    def retention_vit(self) -> nn.Module:
        return self.vit


class Qwen3VLBackend(StubBackend):  # pragma: no cover - needs HF weights + a GPU
    """Qwen3-VL-4B sparse vision tower + LLM choice scoring via :class:`Qwen3VLTaylorOracle`.

    Loads the 4B model **once** inside ``Qwen3VLTaylorOracle`` and shares its ``visual``
    submodule across both ``self.vit`` (native 512px) and ``self.vit_low`` (256px), passing
    merged tokens, DeepStack features and 3D M-RoPE ``coords_tyx`` to ``score_mcq_choices``.
    """

    name = "qwen3vl"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.foveal.sparse_vit import SparseFovealViT, _Qwen3VLBackbone  # noqa: PLC0415
        from jepacodec.oracle.taylor import Qwen3VLTaylorOracle  # noqa: PLC0415

        self.device = device
        self.native_size, self.patch_size, self.grid = args.native_size, args.patch_size, args.grid
        model_id = args.model_id or Qwen3VLTaylorOracle.DEFAULT_MODEL_ID
        self.oracle = Qwen3VLTaylorOracle(model_id=model_id, device=device).load()
        visual = getattr(getattr(self.oracle.model, "model", self.oracle.model), "visual", None)
        if visual is None:
            visual = getattr(self.oracle.model, "visual")

        cfg = SimpleNamespace(backbone="qwen3_vl_4b", model_id=model_id, embed_dim=1024, depth=24,
                              num_heads=16, use_per_frame_varlen=True)
        hi = SimpleNamespace(native_size=self.native_size, patch_size=self.patch_size, grid_h=self.grid, grid_w=self.grid)
        lo = SimpleNamespace(native_size=self.native_size // 2, patch_size=self.patch_size,
                             grid_h=self.grid // 2, grid_w=self.grid // 2)
        self.vit = SparseFovealViT(cfg, hi).to(device).eval()
        self.vit._hf = _Qwen3VLBackbone(model_id, self.vit, visual=visual)
        self.vit_low = SparseFovealViT(cfg, lo).to(device).eval()
        self.vit_low._hf = _Qwen3VLBackbone(model_id, self.vit_low, visual=visual)
        self.patches_per_region = self.vit.patches_per_region
        self.tokens_per_region = self.vit.tokens_per_region
        self._retention_backbone = args.retention_backbone

    @torch.no_grad()
    def encode_native_reference_bundle(self, frames: Tensor) -> VisualBundle:
        out = self.vit.forward_native_dense(frames[None].to(self.device))
        return self._unpack_dense(out, frames.shape[0], self.vit.num_regions)

    def score(
        self,
        ex: VideoQAExample,
        visual_tokens: Tensor | None,
        coords_tyx: Tensor | None = None,
        deepstack_tokens: Sequence[Tensor] | None = None,
    ) -> Tensor:
        fn = getattr(self.oracle, "score_mcq_choices")
        out = _call_with_supported_kwargs(
            fn,
            question=ex.question,
            choices=list(ex.choices),
            visual_tokens=visual_tokens,
            deepstack_tokens=deepstack_tokens,
            coords_tyx=coords_tyx,
            tokens_per_region=self.tokens_per_region,
        )
        if isinstance(out, dict):
            out = out.get("scores", out.get("logprobs"))
        return torch.as_tensor(out, dtype=torch.float32).flatten().cpu()

    def retention_vit(self) -> nn.Module:
        if self._retention_backbone == "qwen3_vl_4b":
            return self.vit
        from jepacodec.foveal.sparse_vit import SparseFovealViT  # noqa: PLC0415

        patch = 14 if self._retention_backbone == "onevision_large" else self.patch_size
        size = 448 if self._retention_backbone == "onevision_large" else self.native_size
        cfg = SimpleNamespace(backbone=self._retention_backbone, model_id=None, use_per_frame_varlen=True)
        grid = SimpleNamespace(native_size=size, patch_size=patch, grid_h=self.grid, grid_w=self.grid)
        return SparseFovealViT(cfg, grid).to(self.device).eval()


def build_backend(args: argparse.Namespace, device: torch.device) -> StubBackend:
    if args.dry_run_stub or args.backend == "stub":
        return StubBackend(args, device)
    return Qwen3VLBackend(args, device)  # pragma: no cover


# --------------------------------------------------------------------------------------
# Peripheral features (router signals)
# --------------------------------------------------------------------------------------


class StubPeripheralFeatures:
    """Frozen random projection of 4x4-pooled RGB per region (deterministic per backbone name)."""

    def __init__(self, name: str, grid: int, dim: int = 64) -> None:
        self.grid = grid
        self.proj = torch.randn(48, dim, generator=_gen("stub-periph", name)) / math.sqrt(48)

    @torch.no_grad()
    def __call__(self, frames: Tensor) -> Tensor:
        """``[T, 3, S, S]`` -> ``[T, R, D]``."""
        T = frames.shape[0]
        g = self.grid
        x = F.adaptive_avg_pool2d(frames.float().cpu(), (4 * g, 4 * g))  # [T, 3, 4g, 4g]
        x = x.view(T, 3, g, 4, g, 4).permute(0, 2, 4, 1, 3, 5).reshape(T, g * g, 48)
        return F.layer_norm(x @ self.proj, (self.proj.shape[1],))


class HFPeripheralFeatures:  # pragma: no cover - needs HF weights
    def __init__(self, backbone: str, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.config import GridConfig, PeripheralConfig  # noqa: PLC0415
        from jepacodec.peripheral.encoder import PeripheralEncoder  # noqa: PLC0415

        periph_size = 192 if backbone == "vjepa21_vitb16" else 224
        grid = GridConfig(native_size=args.native_size, peripheral_size=periph_size,
                          grid_h=args.grid, grid_w=args.grid, chunk_frames=args.chunk_frames)
        self.enc = PeripheralEncoder(PeripheralConfig(backbone=backbone), grid).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, frames: Tensor) -> Tensor:
        return self.enc(frames[None].to(self.device)).region_latents[0].float().cpu()


def feature_surprise(z: Tensor) -> Tensor:
    """``[T, R, D]`` -> ``[T, R]``: ``1 - cos(z_t, z_{t-1})`` (frame 0 = 0, matching JEPA persistence)."""
    e = torch.zeros(z.shape[:2])
    if z.shape[0] > 1:
        e[1:] = 1.0 - F.cosine_similarity(z[1:], z[:-1], dim=-1)
    return e


# --------------------------------------------------------------------------------------
# Routers (per-chunk Top-K selection policies)
# --------------------------------------------------------------------------------------


def coverage_cells(T: int, R: int, n: int, phase: int) -> list[tuple[int, int]]:
    """``n`` spatially + temporally spread cells (round-robin frames, coprime region stride)."""
    step = _coprime_step(R)
    cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    i = 0
    while len(cells) < min(n, T * R):
        c = (i % T, (phase + i * step) % R)
        if c not in seen:
            seen.add(c)
            cells.append(c)
        i += 1
    return cells


def topk_with_reserve(scores: Tensor, k: int, reserve: float, phase: int) -> Tensor:
    """``[T, R]`` scores -> ``[T, R]`` bool mask of exactly ``k`` cells.

    ``round(reserve * k)`` cells come from :func:`coverage_cells`; the rest are the highest
    remaining scores (stable: ties go to the earliest ``t * R + r``).
    """
    T, R = scores.shape
    mask = torch.zeros(T, R, dtype=torch.bool)
    for t, r in coverage_cells(T, R, int(round(reserve * k)), phase):
        mask[t, r] = True
    flat = scores.flatten().float().clone()
    flat[mask.flatten()] = -float("inf")
    need = k - int(mask.sum())
    if need > 0:
        order = torch.argsort(-flat, stable=True)[:need]
        mask.view(-1)[order] = True
    return mask


def route_chunk(router: str, sig: dict[str, Tensor], k: int, gen_key: tuple[Any, ...], reserve: float = 0.25) -> Tensor:
    """Selection mask ``[Tc, R]`` with exactly ``k`` cells for one chunk."""
    sobel = sig["sobel"]
    T, R = sobel.shape
    phase = _stable_seed(*gen_key) % R
    if router == "uniform":
        g = _gen("uniform", *gen_key)
        mask = torch.zeros(T, R, dtype=torch.bool)
        for t in range(T):
            n_t = k // T + (1 if t < k % T else 0)
            mask[t, torch.randperm(R, generator=g)[:n_t]] = True
        return mask
    if router == "sobel_b":
        return topk_with_reserve(_zscore(sobel), k, 0.0, phase)
    if router == "sobel_outlier_cov":
        med = sobel.median(dim=1, keepdim=True).values
        mad = (sobel - med).abs().median(dim=1, keepdim=True).values
        return topk_with_reserve(F.relu((sobel - med) / (1.4826 * mad + 1e-6)), k, reserve, phase)
    if router in ("dinov2_sobel", "vjepa_sobel"):
        from jepacodec.config import RouterConfig  # noqa: PLC0415
        from jepacodec.routing import TriSignalRouter  # noqa: PLC0415

        feat = sig["dinov2" if router == "dinov2_sobel" else "vjepa"]
        side = int(round(math.sqrt(R)))
        gh = side if side * side == R else 1
        gw = R // gh
        tr = TriSignalRouter(
            RouterConfig(arm="D", coverage_reserve=reserve),
            grid_h=gh, grid_w=gw, default_k=k,
        )
        tr.reset(1, feat.device)
        return tr(feat[None], sobel[None], None, k=k).selected_mask[0]
    raise ValueError(f"unknown router {router!r}; expected one of {P1_ROUTERS}")


# --------------------------------------------------------------------------------------
# P1 evaluation
# --------------------------------------------------------------------------------------


@dataclass
class Geometry:
    T: int
    chunk: int
    R: int
    k: int  # regions per chunk
    stride_frames: int  # full frames per chunk for temporal_stride
    P_target: int  # patches per region of the reported (target) foveal ViT
    D_target: int
    depth_target: int


def make_geometry(args: argparse.Namespace) -> Geometry:
    R = args.grid * args.grid
    if args.num_frames % args.chunk_frames:
        raise ValueError("--num-frames must be a multiple of --chunk-frames")
    k = int(round(args.keep * args.chunk_frames * R))
    stride = args.keep * args.chunk_frames
    if abs(stride - round(stride)) > 1e-9 or args.grid % 2:
        raise ValueError("--keep * --chunk-frames must be an integer (temporal_stride parity) and grid even")
    if abs(args.keep - 0.25) > 1e-9:
        print(f"[warn] spatial_downsample is token-matched only at keep=0.25 (got {args.keep})")
    spec = PRESETS[args.flops_preset].foveal
    P = (spec.image_size // args.grid // spec.patch_size) ** 2
    return Geometry(args.num_frames, args.chunk_frames, R, k, int(round(stride)), P, spec.embed_dim, spec.depth)


def _flop_fields(counts: Sequence[int], geo: Geometry) -> dict[str, Any]:
    out: dict[str, Any] = {"counts_per_frame": [int(c) for c in counts]}
    acc = {"actual_gflops": 0.0, "balanced_gflops": 0.0, "crossframe_gflops": 0.0}
    for c0 in range(0, len(counts), geo.chunk):  # attention never crosses chunks
        f = compute_actual_sparse_attn_flops(list(counts[c0 : c0 + geo.chunk]), geo.P_target, geo.D_target, geo.depth_target)
        for key in acc:
            acc[key] += f[key]
    out["actual_attn_gflops"] = acc["actual_gflops"]
    out["balanced_attn_gflops"] = acc["balanced_gflops"]
    out["crossframe_attn_gflops"] = acc["crossframe_gflops"]
    out["imbalance_factor"] = acc["actual_gflops"] / acc["balanced_gflops"] if acc["balanced_gflops"] > 0 else 1.0
    return out


def _peak_mb(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _coords(mask: Tensor, grid: int) -> Tensor:
    t, r = mask.nonzero(as_tuple=True)
    return torch.stack([t, r // grid, r % grid], -1)


def compute_router_signals(frames: Tensor, args: argparse.Namespace, feats: dict[str, Callable[[Tensor], Tensor]]) -> dict[str, Tensor]:
    sensor = MotionCompensatedSobelSensor(grid_h=args.grid, grid_w=args.grid)
    with torch.no_grad():
        sobel = sensor(frames[None].float().cpu()).energy[0]
    sig = {"sobel": sobel}
    for name, fn in feats.items():
        sig[name] = feature_surprise(fn(frames))
    return sig


def _flat_bundle(bundle: VisualBundle) -> tuple[Tensor, list[Tensor] | None]:
    tok = bundle.tokens.reshape(-1, bundle.tokens.shape[-1])
    ds = [d.reshape(-1, d.shape[-1]) for d in bundle.deepstack] if bundle.deepstack else None
    return tok, ds


def _gather_bundle(bundle: VisualBundle, mask: Tensor) -> VisualBundle:
    m = mask.to(bundle.tokens.device)
    tok = bundle.tokens[m]
    ds = [d[m] for d in bundle.deepstack] if bundle.deepstack else None
    return VisualBundle(tok, ds)


def _cat_bundles(bundles: Sequence[VisualBundle]) -> VisualBundle:
    tok = torch.cat([b.tokens for b in bundles], dim=0)
    ds: list[Tensor] | None = None
    if bundles and bundles[0].deepstack is not None:
        n_layers = len(bundles[0].deepstack)
        ds = [torch.cat([b.deepstack[i] for b in bundles], dim=0) for i in range(n_layers)]  # type: ignore[index]
    return VisualBundle(tok, ds)


@dataclass
class _VideoVisionCache:
    """Single-video O(1)-RAM cache so multi-question videos do not re-encode vision."""

    video_id: str
    dense: tuple[VisualBundle, float] | None = None
    temporal: tuple[VisualBundle, Tensor, float] | None = None
    lowres: tuple[VisualBundle, Tensor, float] | None = None
    sig: tuple[dict[str, Tensor], float] | None = None
    masks: dict[str, list[Tensor]] = field(default_factory=dict)
    sparse: dict[str, tuple[VisualBundle, float]] = field(default_factory=dict)


def evaluate_example(le: LoadedExample, backend: StubBackend, geo: Geometry, args: argparse.Namespace,
                     feats: dict[str, Callable[[Tensor], Tensor]], arms: Sequence[str],
                     cache: _VideoVisionCache | None = None) -> list[dict[str, Any]]:
    ex, dev = le.ex, backend.device
    frames = le.frames.float() / 255.0 if le.frames.dtype == torch.uint8 else le.frames
    T, R, C = geo.T, geo.R, geo.chunk
    records: list[dict[str, Any]] = []
    if cache is None or cache.video_id != ex.video_id:
        cache = _VideoVisionCache(ex.video_id)

    def emit(arm: str, scores: Tensor, counts: Sequence[int], n_tokens: int, ms: float, extra: dict[str, Any] | None = None) -> None:
        scores = scores.float().cpu()
        pred = int(scores.argmax())
        others = torch.cat([scores[: ex.answer_idx], scores[ex.answer_idx + 1 :]])
        rec = {
            "example_id": ex.example_id, "video_id": ex.video_id, "dataset": ex.dataset, "task": ex.task,
            "split": ex.split, "arm": arm, "pred_idx": pred, "answer_idx": ex.answer_idx,
            "correct": bool(pred == ex.answer_idx), "margin": float(scores[ex.answer_idx] - others.max()),
            "selected_regions": int(sum(counts)), "selected_tokens": int(n_tokens),
            **_flop_fields(counts, geo), "wall_clock_ms": float(ms), "peak_vram_mb": _peak_mb(dev),
        }
        rec.update(extra or {})
        records.append(rec)

    def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
        _reset_peak(dev)
        _sync(dev)
        t0 = time.perf_counter()
        out = fn()
        _sync(dev)
        return out, (time.perf_counter() - t0) * 1000.0

    def score_bundle(bundle: VisualBundle, coords: Tensor | None) -> Tensor:
        tok, ds = _flat_bundle(bundle)
        return backend.score(ex, tok, coords, deepstack_tokens=ds)

    want = set(arms)
    if "text_only" in want:
        s, ms = timed(lambda: backend.score(ex, None))
        emit("text_only", s, [0] * T, 0, ms)

    need_dense = "dense_full" in want or any(a.startswith("dense_gather_") for a in want)
    if need_dense:
        if cache.dense is None:
            cache.dense = timed(lambda: backend.encode_dense_bundle(frames))
        dense, dense_ms = cache.dense
    else:
        dense, dense_ms = None, 0.0
    if "dense_full" in want and dense is not None:
        full = torch.ones(T, R, dtype=torch.bool)
        s, ms = timed(lambda: score_bundle(dense, _coords(full, args.grid)))
        emit("dense_full", s, [R] * T, dense.tokens[..., 0].numel(), dense_ms + ms)

    if "temporal_stride" in want:
        if cache.temporal is None:
            mask = torch.zeros(T, R, dtype=torch.bool)
            for c0 in range(0, T, C):
                for j in range(geo.stride_frames):
                    mask[c0 + (j * C) // geo.stride_frames] = True
            idx = mask.any(1).nonzero().flatten()
            tb, t_ms = timed(lambda: backend.encode_dense_bundle(frames[idx]))
            cache.temporal = (tb, mask, t_ms)
        tb, t_mask, t_ms = cache.temporal
        s, ms = timed(lambda: score_bundle(tb, _coords(t_mask, args.grid)))
        counts = t_mask.sum(1).tolist()
        emit("temporal_stride", s, counts, sum(counts) * backend.tokens_per_region, t_ms + ms)

    if "spatial_downsample" in want:
        if cache.lowres is None:
            lb, l_ms = timed(lambda: backend.encode_lowres_bundle(frames))
            low_full = torch.ones(T, R // 4, dtype=torch.bool)
            cache.lowres = (lb, _coords(low_full, args.grid // 2), l_ms)
        lb, low_coords, l_ms = cache.lowres
        s, ms = timed(lambda: score_bundle(lb, low_coords))
        # Half resolution: R/4 regions of P patches per frame -> attention as R/4 regions/frame.
        emit("spatial_downsample", s, [R // 4] * T, lb.tokens[..., 0].numel(), l_ms + ms)

    routers = [r for r in P1_ROUTERS if f"dense_gather_{r}" in want or f"sparse_encode_{r}" in want]
    if not routers:
        return records
    if cache.sig is None:
        cache.sig = timed(lambda: compute_router_signals(frames, args, feats))
    sig, sig_ms = cache.sig
    for router in routers:
        if router not in cache.masks:
            cache.masks[router] = [
                route_chunk(router, {k: v[c0 : c0 + C] for k, v in sig.items()}, geo.k, (args.seed, ex.video_id, router, c0))
                for c0 in range(0, T, C)
            ]
        masks = cache.masks[router]
        mask = torch.cat(masks, 0)
        coords = _coords(mask, args.grid)
        counts = mask.sum(1).tolist()
        extra = {"router": router, "router_ms": sig_ms}
        if f"dense_gather_{router}" in want and dense is not None:
            gathered = _gather_bundle(dense, mask)
            s, ms = timed(lambda: score_bundle(gathered, coords))
            emit(f"dense_gather_{router}", s, counts, int(mask.sum()) * backend.tokens_per_region,
                 dense_ms + sig_ms + ms, extra)
        if f"sparse_encode_{router}" in want:
            if router not in cache.sparse:
                def _enc_sparse() -> VisualBundle:
                    bundles = []
                    for ci, c0 in enumerate(range(0, T, C)):
                        t, r = masks[ci].nonzero(as_tuple=True)
                        bundles.append(backend.encode_sparse_bundle(frames[c0 : c0 + C], t, r))
                    return _cat_bundles(bundles)

                cache.sparse[router] = timed(_enc_sparse)
            sb, sp_ms = cache.sparse[router]
            s, ms = timed(lambda: score_bundle(sb, coords))
            emit(f"sparse_encode_{router}", s, counts, int(mask.sum()) * backend.tokens_per_region,
                 sig_ms + sp_ms + ms, extra)
    return records


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------


def summarize_p1(records: Sequence[dict[str, Any]], arms: Sequence[str], n_boot: int, seed: int) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_arm.setdefault(r["arm"], []).append(r)
    rows = []
    for arm in arms:
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        rows.append({
            "arm": arm,
            "n": len(rs),
            "acc": statistics.fmean(float(r["correct"]) for r in rs),
            "mean_margin": statistics.fmean(r["margin"] for r in rs),
            "tokens": statistics.fmean(r["selected_tokens"] for r in rs),
            "attn_gflops": statistics.fmean(r["actual_attn_gflops"] for r in rs),
            "imbalance": statistics.fmean(r["imbalance_factor"] for r in rs),
            "ms": statistics.fmean(r["wall_clock_ms"] for r in rs),
            "acc_by_task": accuracy_by(rs, "task"),
        })
    comparisons = []

    def compare(a: str, b: str, label: str) -> None:
        if a in by_arm and b in by_arm and a != b:
            ci = paired_video_bootstrap_ci(by_arm[a], by_arm[b], n_boot=n_boot, seed=seed)
            comparisons.append({"a": a, "b": b, "question": label, **ci})

    for arm in arms:
        if arm != BASELINE_ARM and arm != "text_only":
            compare(arm, BASELINE_ARM, "vs matched temporal stride")
    for r in P1_ROUTERS:
        compare(f"sparse_encode_{r}", f"dense_gather_{r}", "sparse-encoding loss")
        if r != "uniform":
            compare(f"dense_gather_{r}", "dense_gather_uniform", "selection quality")
    return {"rows": rows, "comparisons": comparisons}


def format_p1_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "### P1: Dense-Gather vs Sparse-Encode",
        "",
        "| Arm | N | Acc | Margin | LLM tok | Actual attn GFLOPs | Imbalance | ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["rows"]:
        lines.append(f"| {r['arm']} | {r['n']} | {r['acc']:.3f} | {r['mean_margin']:+.3f} | {r['tokens']:.0f} | "
                     f"{r['attn_gflops']:.2f} | {r['imbalance']:.2f} | {r['ms']:.1f} |")
    lines += [
        "",
        "### Paired bootstrap (resampled by video_id)",
        "",
        "| A | B | Question | Acc A | Acc B | Diff | 95% CI | Videos | Q |",
        "|---|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for c in summary["comparisons"]:
        lines.append(f"| {c['a']} | {c['b']} | {c['question']} | {c['acc_a']:.3f} | {c['acc_b']:.3f} | "
                     f"{c['diff']:+.3f} | [{c['ci95_lo']:+.3f}, {c['ci95_hi']:+.3f}] | {c['n_videos']} | {c['n_questions']} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------


def run_p0(args: argparse.Namespace, backend: StubBackend, examples: Sequence[LoadedExample], out_dir: Path) -> dict[str, Any]:
    R = args.grid * args.grid
    cos_vals, ds_cos_vals, agree, parity_rows = [], [], 0, []
    skipped = None
    for le in examples:
        frames = le.frames.float() / 255.0 if le.frames.dtype == torch.uint8 else le.frames
        try:
            ref = backend.encode_native_reference_bundle(frames)
        except NotImplementedError as e:  # pragma: no cover - real backend without a native path
            skipped = str(e)
            break
        C = args.chunk_frames
        full = torch.arange(C * R)  # every region of a chunk, chunk-local (t, r)
        cand = _cat_bundles([
            backend.encode_sparse_bundle(frames[c0 : c0 + C], full // R, full % R)
            for c0 in range(0, frames.shape[0], C)
        ])
        ref_flat, ref_ds = _flat_bundle(ref)
        cand_flat, cand_ds = _flat_bundle(cand)
        cos = F.cosine_similarity(ref_flat.float(), cand_flat.float(), dim=-1)
        full_coords = _coords(torch.ones(frames.shape[0], R, dtype=torch.bool), args.grid)
        top_ref = int(backend.score(le.ex, ref_flat, full_coords, deepstack_tokens=ref_ds).argmax())
        top_cand = int(backend.score(le.ex, cand_flat, full_coords, deepstack_tokens=cand_ds).argmax())
        agree += int(top_ref == top_cand)
        cos_vals.append(float(cos.mean()))
        row: dict[str, Any] = {
            "example_id": le.ex.example_id, "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
            "top_ref": top_ref, "top_sparse": top_cand,
        }
        if ref_ds and cand_ds:
            dsc = float(torch.stack([F.cosine_similarity(a.float(), b.float(), dim=-1).mean()
                                     for a, b in zip(ref_ds, cand_ds)]).mean())
            ds_cos_vals.append(dsc)
            row["deepstack_cos"] = dsc
        parity_rows.append(row)
    n = len(parity_rows)
    parity = {
        "n": n,
        "cos_mean": statistics.fmean(cos_vals) if cos_vals else float("nan"),
        "cos_min": min((r["cos_min"] for r in parity_rows), default=float("nan")),
        "deepstack_cos_mean": statistics.fmean(ds_cos_vals) if ds_cos_vals else None,
        "top_answer_agreement": agree / n if n else float("nan"),
        "skipped": skipped,
    }
    parity["passed"] = bool(n and parity["cos_mean"] > PARITY_COS_GATE and agree == n)

    from jepacodec.foveal.sparse_vit import evaluate_sparse_retention  # noqa: PLC0415

    vit = backend.retention_vit()
    ret_acc: dict[float, list[dict[str, float]]] = {k: [] for k in RETENTION_KEEPS}
    for le in examples[: args.retention_clips]:
        frames = le.frames[: args.chunk_frames][None].to(backend.device)
        frames = frames.float() / 255.0 if frames.dtype == torch.uint8 else frames
        res = evaluate_sparse_retention(vit, frames, keep_ratios=RETENTION_KEEPS, seed=args.seed)
        for k in RETENTION_KEEPS:
            ret_acc[k].append(res[float(k)])
    retention = {str(k): {m: statistics.fmean(d[m] for d in v) for m in ("region_cos", "region_cos_min", "patch_cos", "k")}
                 for k, v in ret_acc.items() if v}

    report = {"stage": "p0", "backend": backend.name, "parity": parity, "parity_rows": parity_rows, "retention": retention}
    (out_dir / "p0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("### P0 full-keep parity (sparse-encode @ keep=1.0 vs native dense)")
    print(f"examples={n}  cos_mean={parity['cos_mean']:.6f}  cos_min={parity['cos_min']:.6f}  "
          f"top-answer agreement={parity['top_answer_agreement']:.3f}")
    print(f"PARITY: {'PASS' if parity['passed'] else 'FAIL'} (gate cos > {PARITY_COS_GATE}, 100% agreement)"
          + (f" [skipped: {skipped}]" if skipped else ""))
    print("")
    print("### P0 dense retention (sparse vs dense features of kept regions)")
    print("| keep | K | region cos | region cos min | patch cos |")
    print("|---:|---:|---:|---:|---:|")
    for k, v in retention.items():
        print(f"| {k} | {v['k']:.0f} | {v['region_cos']:.4f} | {v['region_cos_min']:.4f} | {v['patch_cos']:.4f} |")
    return report


def run_p1(args: argparse.Namespace, backend: StubBackend, examples: Sequence[LoadedExample], out_dir: Path) -> dict[str, Any]:
    geo = make_geometry(args)
    arms = [a.strip() for a in args.arms.split(",")] if args.arms else list(P1_ARMS)
    bad = sorted(set(arms) - set(P1_ARMS))
    if bad:
        raise ValueError(f"unknown arms {bad}; expected a subset of {P1_ARMS}")
    feats: dict[str, Callable[[Tensor], Tensor]] = {}
    for name, hf in (("dinov2", "dinov2_vits14"), ("vjepa", "vjepa21_vitb16")):
        if any(a.endswith(f"_{name}_sobel") for a in arms):
            feats[name] = (StubPeripheralFeatures(hf, args.grid) if backend.name == "stub"
                           else HFPeripheralFeatures(hf, args, backend.device))
    path = out_dir / "records.jsonl"
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    vid_cache: _VideoVisionCache | None = None
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for i, le in enumerate(examples):
            if vid_cache is None or vid_cache.video_id != le.ex.video_id:
                vid_cache = _VideoVisionCache(le.ex.video_id)
            recs = evaluate_example(le, backend, geo, args, feats, arms, cache=vid_cache)
            for r in recs:
                f.write(json.dumps(r, sort_keys=True) + "\n")
            records.extend(recs)
            if args.verbose:
                print(f"  [{i + 1}/{len(examples)}] {le.ex.example_id}: "
                      + " ".join(f"{r['arm']}={'Y' if r['correct'] else 'n'}" for r in recs))
    summary = summarize_p1(records, arms, args.n_boot, args.seed)
    summary.update({"stage": "p1", "backend": backend.name, "n_examples": len(examples),
                    "geometry": geo.__dict__, "elapsed_s": time.perf_counter() - t0,
                    "manifest": args.manifest or "synthetic", "flops_preset": args.flops_preset})
    (out_dir / "p1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(format_p1_markdown(summary))
    print("")
    print(f"Budget: K={geo.k} regions/chunk of {geo.chunk}x{geo.R} (keep={args.keep:g}); attention FLOPs are exact "
          f"per-frame sum_t (n_t*P)^2 on the {args.flops_preset} foveal ViT (P={geo.P_target}, D={geo.D_target}, "
          f"depth={geo.depth_target}).")
    print(f"wrote {path} ({len(records)} records) and {out_dir / 'p1_summary.json'}")
    return summary


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("p0", "p1", "all"), default="p1")
    ap.add_argument("--manifest", default=None, help="JSONL manifest; omit for synthetic clips")
    ap.add_argument("--split", default=None, choices=("dev", "eval"))
    ap.add_argument("--tasks", default=None, help="comma-separated task filter")
    ap.add_argument("--max-examples", type=int, default=None, help="default 48 (4 with --dry-run-stub)")
    ap.add_argument("--arms", default=None, help=f"comma-separated subset of {','.join(P1_ARMS)}")
    ap.add_argument("--dry-run-stub", action="store_true", help="offline CPU stub backend with tiny geometry")
    ap.add_argument("--backend", choices=("stub", "qwen3vl"), default="qwen3vl")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--retention-backbone", default="onevision_large")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-frames", type=int, default=None, help="default 16 (8 with --dry-run-stub)")
    ap.add_argument("--chunk-frames", type=int, default=8)
    ap.add_argument("--native-size", type=int, default=None, help="default 512 (128 with --dry-run-stub)")
    ap.add_argument("--patch-size", type=int, default=None, help="default 16 (8 with --dry-run-stub)")
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--flops-preset", default="qwen3vl_dinov2_25pct", choices=sorted(PRESETS))
    ap.add_argument("--stub-dim", type=int, default=32)
    ap.add_argument("--stub-depth", type=int, default=2)
    ap.add_argument("--stub-heads", type=int, default=2)
    ap.add_argument("--retention-clips", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/p0_p1")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    stub = args.dry_run_stub
    if stub:
        args.backend = "stub"
    for name, real, dry in (("max_examples", 48, 4), ("num_frames", 16, 8), ("native_size", 512, 128), ("patch_size", 16, 8)):
        if getattr(args, name) is None:
            setattr(args, name, dry if stub else real)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    backend = build_backend(args, device)
    examples = load_examples(args, args.native_size)
    print(f"backend={backend.name} device={device} examples={len(examples)} source={args.manifest or 'synthetic'} "
          f"frames={args.num_frames}@{args.native_size}px")
    ok = True
    if args.stage in ("p0", "all"):
        ok &= run_p0(args, backend, examples, out_dir)["parity"]["passed"]
        print("")
    if args.stage in ("p1", "all"):
        run_p1(args, backend, examples, out_dir)
    print(f"done in {time.perf_counter() - t0:.2f}s")
    print(f"VERDICT: {'OK' if ok else 'P0 PARITY FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
