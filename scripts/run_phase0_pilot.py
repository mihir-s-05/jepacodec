#!/usr/bin/env python
"""Phase 0 pilot: FLOP/token parity table + 4-slice synthetic diagnostic + Go/No-Go gates.

Steps
-----
1. Print the analytical Phase 0 FLOP & LLM-token parity table for ``--preset`` and check
   the ``< 20%`` peripheral-overhead gate.
2. Generate the 4-slice synthetic diagnostic suite.
3. Run the 6 comparison arms (``A-strided-hi-res``, ``A-strided-hi-fps``, ``B``, ``D``,
   ``E-lite``, ``E``) chunk by chunk under the same budget of ``K`` regions per chunk.
4. Print per-arm metrics per slice and wall-clock ms per 2 s chunk.
5. Print the automated Phase 0 Gate 1 / 2 / 3 verdicts.

All arms run through :class:`jepacodec.pipeline.Phase0Pipeline` (Sobel sensor -> peripheral
encoder -> JEPA predictor -> memory -> tri-signal router -> sparse foveal ViT); each arm only
computes the signals it uses, so the wall-clock column reflects real per-arm cost. On CUDA
the peripheral encoder and the foveal ViT run under bf16 autocast.

Example (CPU, ~seconds)::

    python scripts/run_phase0_pilot.py --image-size 128 --num-clips 3 --skip-foveal-vit
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch import Tensor  # noqa: E402

from jepacodec.benchmarks import SLICE_IDS, DiagnosticClip, generate_diagnostic_suite  # noqa: E402
from jepacodec.config import (  # noqa: E402
    FOVEAL_BACKBONES,
    PERIPHERAL_BACKBONES,
    FovealConfig,
    GridConfig,
    MemoryConfig,
    PeripheralConfig,
    Phase0Config,
    RouterConfig,
)
from jepacodec.foveal.sparse_vit import FovealOutput  # noqa: E402
from jepacodec.pipeline import Phase0Pipeline  # noqa: E402
from jepacodec.profiling import PRESETS, compute_phase0_budget_table, format_budget_markdown  # noqa: E402
from jepacodec.routing.router import RoutingOutput  # noqa: E402

PILOT_ARMS: tuple[str, ...] = ("A-strided-hi-res", "A-strided-hi-fps", "B", "D", "E-lite", "E")
ALLOWED_ARMS: tuple[str, ...] = PILOT_ARMS + ("E-scene",)
STRIDED_ARMS = ("A-strided-hi-res", "A-strided-hi-fps")


# --------------------------------------------------------------------------------------
# Device helpers
# --------------------------------------------------------------------------------------


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def _float_outputs(out: Any) -> Any:
    """Cast tensor fields of a dataclass output (or a tensor) back to fp32 after autocast."""
    if isinstance(out, Tensor):
        return out.float() if out.is_floating_point() else out
    if dataclasses.is_dataclass(out) and not isinstance(out, type):
        upd = {f.name: getattr(out, f.name).float() for f in dataclasses.fields(out)
               if isinstance(getattr(out, f.name), Tensor) and getattr(out, f.name).is_floating_point()}
        return dataclasses.replace(out, **upd)
    return out


# --------------------------------------------------------------------------------------
# Pipeline instrumentation
# --------------------------------------------------------------------------------------


class NullFovea(nn.Module):
    """Replaces the foveal ViT for ``--skip-foveal-vit`` (router-only profiling)."""

    def __init__(self, grid_w: int) -> None:
        super().__init__()
        self.grid_w = grid_w

    def forward(self, frames: Tensor, topk_t: Tensor, topk_r: Tensor) -> FovealOutput:
        B, K = topk_t.shape
        empty = frames.new_zeros(B, K, 0, 0)
        coords = torch.stack([topk_t, torch.div(topk_r, self.grid_w, rounding_mode="floor"), topk_r % self.grid_w], -1)
        return FovealOutput(region_tokens=empty, patch_tokens=empty, coords_tyx=coords)


class StageTimer:
    """Wraps the pipeline's stage modules (instance attributes) to time each stage per chunk.

    On CUDA the peripheral encoder and the foveal ViT additionally run under bf16 autocast;
    their outputs are cast back to fp32 so the downstream fp32 modules are unaffected.
    """

    STAGES: tuple[tuple[str, str, str, bool], ...] = (
        ("sobel", "sobel", "forward", False),
        ("peripheral", "encoder", "forward", True),
        ("peripheral", "predictor", "forward", False),
        ("memory", "memory", "step_chunk", False),
        ("router", "router", "forward", False),
        ("foveal", "fovea", "forward", True),
    )

    def __init__(self, pipe: nn.Module, device: torch.device) -> None:
        self.device = device
        self.ms: dict[str, float] = {}
        for stage, attr, meth, amp in self.STAGES:
            mod = getattr(pipe, attr, None)
            if mod is None:
                continue
            fn = getattr(mod, meth, None) or getattr(mod, "forward", None)
            if fn is None:
                continue
            setattr(mod, meth, self._wrap(stage, fn, amp))

    def _wrap(self, stage: str, fn: Callable[..., Any], amp: bool) -> Callable[..., Any]:
        def timed(*args: Any, **kwargs: Any) -> Any:
            _sync(self.device)
            t0 = time.perf_counter()
            if amp:
                with _autocast(self.device):
                    out = fn(*args, **kwargs)
                out = _float_outputs(out)
            else:
                out = fn(*args, **kwargs)
            _sync(self.device)
            self.ms[stage] = self.ms.get(stage, 0.0) + (time.perf_counter() - t0) * 1000.0
            return out

        return timed

    def pop(self) -> dict[str, float]:
        out, self.ms = self.ms, {}
        return out


@dataclass
class ChunkResult:
    routing: RoutingOutput
    ms: float
    stage_ms: dict[str, float] = field(default_factory=dict)


class PilotRunner:
    """One instrumented :class:`Phase0Pipeline` per arm."""

    def __init__(self, cfg: Phase0Config, device: torch.device, attn_impl: str, skip_foveal_vit: bool, seed: int):
        torch.manual_seed(seed)  # identical module initialisation for every arm
        self.pipe = Phase0Pipeline(cfg, attn_impl=attn_impl).to(device).eval()
        if skip_foveal_vit:
            self.pipe.fovea = NullFovea(cfg.grid.grid_w)
        self.device = device
        self.timer = StageTimer(self.pipe, device)
        mem = getattr(self.pipe, "memory", None)
        self.memory_source = type(mem).__name__ if mem is not None else "-"

    def reset(self) -> None:
        self.pipe.reset(1, self.device)

    @torch.inference_mode()
    def step_chunk(self, frames: Tensor, k: int | None = None) -> ChunkResult:
        self.timer.pop()
        _sync(self.device)
        t0 = time.perf_counter()
        out = self.pipe.process_chunk(frames, k=k)
        _sync(self.device)
        return ChunkResult(routing=out.routing, ms=(time.perf_counter() - t0) * 1000.0, stage_ms=self.timer.pop())


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


@dataclass
class SliceCounts:
    gt_hit: int = 0
    gt_total: int = 0
    selected: int = 0
    distractor_hit: int = 0
    familiar_wasted: int = 0
    familiar_cells: int = 0
    reloc_hit: int = 0
    reloc_total: int = 0

    def recall(self) -> float:
        return self.gt_hit / self.gt_total if self.gt_total else float("nan")

    def fp_rate(self) -> float:
        return self.distractor_hit / self.selected if self.selected else float("nan")

    def wasted_rate(self) -> float:
        return self.familiar_wasted / self.familiar_cells if self.familiar_cells else float("nan")

    def reloc_recall(self) -> float:
        return self.reloc_hit / self.reloc_total if self.reloc_total else float("nan")


@dataclass
class ArmResult:
    arm: str
    slices: dict[str, SliceCounts]
    chunk_ms: list[float]
    stage_ms: dict[str, list[float]]
    memory_source: str = "-"

    @property
    def median_ms(self) -> float:
        return statistics.median(self.chunk_ms) if self.chunk_ms else float("nan")


def score_clip(clip: DiagnosticClip, selected: Tensor, counts: SliceCounts) -> None:
    sel = selected.bool().cpu()
    gt = clip.gt_mask.bool().cpu()
    counts.gt_hit += int((sel & gt).sum())
    counts.gt_total += int(gt.sum())
    counts.selected += int(sel.sum())
    if clip.distractor_mask is not None:
        counts.distractor_hit += int((sel & clip.distractor_mask.bool().cpu()).sum())
    fam = clip.familiar_cut_mask.bool().cpu()
    if fam.any():
        counts.familiar_wasted += int((sel[fam] & ~gt[fam]).sum())
        counts.familiar_cells += int(fam.sum()) * sel.shape[1]
    reloc = clip.metadata.get("relocation_mask")
    if isinstance(reloc, Tensor):
        reloc = reloc.bool().cpu()
        counts.reloc_hit += int((sel & reloc).sum())
        counts.reloc_total += int(reloc.sum())


def run_clip(pipe: "PilotRunner", clip: DiagnosticClip, chunk_frames: int, k: int, device: torch.device) -> tuple[Tensor, list[ChunkResult]]:
    pipe.reset()
    frames = clip.frames.to(device).unsqueeze(0)
    T = frames.shape[1]
    masks, results = [], []
    for s in range(0, T, chunk_frames):
        chunk = frames[:, s : s + chunk_frames]
        k_c = max(1, round(k * chunk.shape[1] / chunk_frames))
        res = pipe.step_chunk(chunk, k=k_c)
        masks.append(res.routing.selected_mask[0].cpu())
        results.append(res)
    return torch.cat(masks, dim=0), results


def build_grid(args: argparse.Namespace) -> GridConfig:
    common = dict(chunk_frames=args.chunk_frames, fps=args.fps, foveal_regions_per_chunk=args.k)
    if args.peripheral == "stub" and args.foveal == "stub":
        # Work at the clip resolution: 2x2 patches per macro-region (peripheral and fovea).
        p = args.image_size // 16
        return GridConfig(native_size=args.image_size, peripheral_size=args.image_size, patch_size=p, **common)
    periph_size = getattr(args, "peripheral_size", None)
    if periph_size is None:
        if args.peripheral == "vjepa21_vitb16":
            periph_size = 192
        elif args.peripheral == "dinov2_vits14":
            periph_size = 224
        else:
            periph_size = 256
    if args.foveal == "onevision_large":
        return GridConfig(native_size=448, peripheral_size=periph_size, patch_size=14, **common)
    return GridConfig(peripheral_size=periph_size, **common)  # Qwen3-VL / patch16 HF backbones: 512 px native


def build_cfg(args: argparse.Namespace, arm: str) -> Phase0Config:
    foveal = (
        FovealConfig(backbone="stub", embed_dim=args.foveal_dim, depth=args.foveal_depth,
                     num_heads=args.foveal_heads, use_per_frame_varlen=not args.cross_frame)
        if args.foveal == "stub"
        else FovealConfig(backbone=args.foveal, use_per_frame_varlen=not args.cross_frame)
    )
    return Phase0Config(
        grid=build_grid(args),
        router=RouterConfig(arm=arm, coverage_reserve=getattr(args, "coverage_reserve", 0.0)),
        peripheral=PeripheralConfig(backbone=args.peripheral),
        memory=MemoryConfig(kind="titans"),
        foveal=foveal,
    )


def run_arm(args: argparse.Namespace, arm: str, clips: list[DiagnosticClip], device: torch.device) -> ArmResult:
    runner = PilotRunner(build_cfg(args, arm), device, args.attn_impl, args.skip_foveal_vit, args.seed)
    if args.warmup:
        run_clip(runner, clips[0], args.chunk_frames, args.k, device)
    res = ArmResult(arm=arm, slices={s: SliceCounts() for s in SLICE_IDS}, chunk_ms=[], stage_ms={},
                    memory_source=runner.memory_source)
    for clip in clips:
        sel, chunk_results = run_clip(runner, clip, args.chunk_frames, args.k, device)
        score_clip(clip, sel, res.slices[clip.slice_id])
        for cr in chunk_results:
            res.chunk_ms.append(cr.ms)
            for name, v in cr.stage_ms.items():
                res.stage_ms.setdefault(name, []).append(v)
    return res


# --------------------------------------------------------------------------------------
# Reporting + gates
# --------------------------------------------------------------------------------------


def _pct(x: float) -> str:
    return "  n/a" if math.isnan(x) else f"{100 * x:5.1f}%"


def format_results(results: dict[str, ArmResult], chunk_seconds: float) -> str:
    hdr = (
        "| Arm | S1 micro Recall@K | S2 foliage Recall@K | S2 foliage FP | S3 cuts Recall@K | "
        "S3 wasted familiar-cut | S4 relocated Recall@K | ms / chunk | x real-time |"
    )
    lines = [hdr, "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, r in results.items():
        s = r.slices
        ms = r.median_ms
        rt = chunk_seconds * 1000.0 / ms if ms > 0 else float("nan")
        lines.append(
            f"| {arm} | {_pct(s['micro_events'].recall())} | {_pct(s['handheld_foliage'].recall())} | "
            f"{_pct(s['handheld_foliage'].fp_rate())} | {_pct(s['recurring_cuts'].recall())} | "
            f"{_pct(s['recurring_cuts'].wasted_rate())} | {_pct(s['relocated_object'].reloc_recall())} | "
            f"{ms:8.1f} | {rt:6.1f} |"
        )
    return "\n".join(lines)


def format_stage_times(results: dict[str, ArmResult]) -> str:
    stages = ("sobel", "peripheral", "memory", "router", "foveal")
    lines = ["| Arm | " + " | ".join(f"{s} ms" for s in stages) + " | memory module |",
             "|---|" + "---:|" * len(stages) + "---|"]
    for arm, r in results.items():
        cells = [f"{statistics.median(r.stage_ms[s]):.1f}" if s in r.stage_ms else "-" for s in stages]
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {r.memory_source} |")
    return "\n".join(lines)


@dataclass
class GateResult:
    name: str
    passed: bool
    checks: list[tuple[str, bool]]


def evaluate_gates(report: Any, results: dict[str, ArmResult], margin: float = 0.10) -> list[GateResult]:
    def s(arm: str, sid: str) -> SliceCounts:
        return results[arm].slices[sid]

    g1 = [
        (f"peripheral overhead {report.peripheral_pct_of_strided_vision:.1f}% < {report.overhead_gate_threshold:.0%} "
         "of A-strided vision", bool(report.overhead_gate_passed)),
        (f"per-frame varlen attention = {report.varlen_attn_ratio:.3f}x cross-frame (< 0.25x)",
         report.varlen_attn_ratio < 0.25),
    ]
    gates = [GateResult("Gate 1 - compute budget", all(ok for _, ok in g1), g1)]

    g2: list[tuple[str, bool]] = []
    if all(a in results for a in ("E",) + STRIDED_ARMS):
        for sid in ("micro_events", "handheld_foliage"):
            best_a = max(s(a, sid).recall() for a in STRIDED_ARMS)
            e = s("E", sid).recall()
            g2.append((f"{sid}: E recall {_pct(e).strip()} >= best strided {_pct(best_a).strip()} + {margin:.0%}",
                       e >= best_a + margin))
        fp_e = s("E", "handheld_foliage").fp_rate()
        fp_a = s("A-strided-hi-fps", "handheld_foliage").fp_rate()
        g2.append((f"foliage FP: E {_pct(fp_e).strip()} <= A-strided-hi-fps {_pct(fp_a).strip()}", fp_e <= fp_a))
    gates.append(GateResult("Gate 2 - salient-event routing", bool(g2) and all(ok for _, ok in g2), g2))

    g3: list[tuple[str, bool]] = []
    if all(a in results for a in ("D", "E-lite", "E")):
        w_d = s("D", "recurring_cuts").wasted_rate()
        for arm in ("E-lite", "E"):
            w = s(arm, "recurring_cuts").wasted_rate()
            g3.append((f"familiar-cut waste: {arm} {_pct(w).strip()} <= 0.75 x D {_pct(w_d).strip()}",
                       w <= 0.75 * w_d))
        r_e = s("E", "relocated_object").reloc_recall()
        r_el = s("E-lite", "relocated_object").reloc_recall()
        g3.append((f"relocation: E {_pct(r_e).strip()} >= E-lite {_pct(r_el).strip()} + 5%", r_e >= r_el + 0.05))
    gates.append(GateResult("Gate 3 - long-term memory", bool(g3) and all(ok for _, ok in g3), g3))
    return gates


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--num-clips", type=int, default=3, help="clips per slice")
    ap.add_argument("--num-frames", type=int, default=32)
    ap.add_argument("--chunk-frames", type=int, default=8)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--k", type=int, default=108, help="matched foveal budget (regions per chunk)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cpu", "cuda"))
    ap.add_argument("--peripheral", default="stub", choices=PERIPHERAL_BACKBONES)
    ap.add_argument("--foveal", default="stub", choices=FOVEAL_BACKBONES)
    ap.add_argument("--preset", default="onevision_dinov3", choices=tuple(PRESETS))
    ap.add_argument("--video-seconds", type=float, default=60.0)
    ap.add_argument("--skip-foveal-vit", action="store_true", help="router-only profiling (no foveal ViT forward)")
    ap.add_argument("--cross-frame", action="store_true", help="joint cross-frame foveal attention instead of varlen")
    ap.add_argument("--attn-impl", default="padded", choices=("mask", "padded", "flash_varlen"))
    ap.add_argument("--foveal-dim", type=int, default=192)
    ap.add_argument("--foveal-depth", type=int, default=4)
    ap.add_argument("--foveal-heads", type=int, default=3)
    ap.add_argument("--arms", default=",".join(PILOT_ARMS), help="comma-separated subset of arms")
    ap.add_argument("--peripheral-size", type=int, default=None, help="override peripheral input resolution")
    ap.add_argument("--coverage-reserve", type=float, default=0.0, help="router coverage reserve in [0, 1)")
    ap.add_argument("--no-warmup", dest="warmup", action="store_false")
    ap.add_argument("--strict", action="store_true", help="exit with status 1 on a NO-GO verdict")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[pilot] CUDA requested but unavailable; falling back to CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ALLOWED_ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; choose from {ALLOWED_ARMS}")
    chunk_seconds = args.chunk_frames / args.fps

    # 1. analytical budget
    report = compute_phase0_budget_table(
        args.preset, use_per_frame_varlen=not args.cross_frame, video_seconds=args.video_seconds,
        k=args.k, fps=args.fps, chunk_frames=args.chunk_frames,
    )
    print("=" * 100)
    print("PHASE 0 PILOT - analytical FLOP & LLM visual-token parity")
    print("=" * 100)
    print(format_budget_markdown(report))
    print()

    # 2. diagnostic suite
    t0 = time.perf_counter()
    clips = generate_diagnostic_suite(
        seed=args.seed, num_clips_per_slice=args.num_clips, num_frames=args.num_frames,
        image_size=args.image_size, chunk_frames=args.chunk_frames, fps=args.fps,
    )
    print(f"Generated {len(clips)} clips ({args.num_clips}/slice x {len(SLICE_IDS)} slices, "
          f"{args.num_frames} frames @ {args.image_size}px) in {time.perf_counter() - t0:.2f}s")
    amp = "bf16 autocast" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    print(f"Device: {device} ({amp}) | peripheral={args.peripheral} foveal={args.foveal}"
          f"{' (skipped)' if args.skip_foveal_vit else ''} | K={args.k}/chunk of {args.chunk_frames} frames "
          f"({chunk_seconds:g}s) | layout={'cross-frame' if args.cross_frame else 'per-frame varlen'}")
    print()

    # 3. arms
    results: dict[str, ArmResult] = {}
    for arm in arms:
        t_arm = time.perf_counter()
        results[arm] = run_arm(args, arm, clips, device)
        print(f"  arm {arm:<17s} done in {time.perf_counter() - t_arm:6.2f}s "
              f"(median {results[arm].median_ms:7.1f} ms/chunk)")
    print()

    # 4. metrics
    print("Per-arm diagnostics (matched K; Recall@K over GT cells, FP = share of budget on distractor cells,")
    print("wasted = share of regions foveated on familiar-cut frames outside GT):")
    print()
    print(format_results(results, chunk_seconds))
    print()
    print("Median stage wall-clock per chunk:")
    print()
    print(format_stage_times(results))
    print()

    # 5. gates
    gates = evaluate_gates(report, results)
    print("=" * 100)
    print("PHASE 0 GO / NO-GO")
    print("=" * 100)
    for g in gates:
        print(f"{g.name}: {'PASS' if g.passed else 'FAIL'}")
        if not g.checks:
            print("    (not evaluated: required arms were not run)")
        for msg, ok in g.checks:
            print(f"    [{'x' if ok else ' '}] {msg}")
    go = all(g.passed for g in gates)
    print()
    print(f"VERDICT: {'GO' if go else 'NO-GO'}")
    return 1 if (args.strict and not go) else 0


if __name__ == "__main__":
    raise SystemExit(main())
