#!/usr/bin/env python
"""Phase 2 / Phase F: frozen-Qwen downstream evaluation of trained codec checkpoints.

Feeds the visual streams (stream 0 = final merged tokens, streams 1-3 = DeepStack levels) of
every arm to ONE frozen Qwen3-VL-4B-Instruct (vision tower shared with the sparse ViT) and scores
MCQ items (``answer_colon_space`` log-likelihood protocol, Sprint E1) or open-ended direct-OCR
items (KV-cached greedy decoding + containment / boundary / Unicode-exact / char-edit metrics,
Sprint E2).  The periphery is a frozen DINOv2-S/14 (384-d, ``out_proj = Identity``) so codec
inputs match the training cache exactly.

Arms (``T = 16``, ``K = 256`` routed regions = 1,024 tokens, full canvas ``T * R * 4 = 4,096``):

* ``dense_full_4096``        dense teacher ceiling
* ``rect_dense_t4``          4 padding-free rectangular frames at ``1,024 / 4`` tokens each
* ``keyframe_4_prop_4096``   4 evenly spaced dense keyframes propagated forward
* ``raw_sparse_1024``        raw ``SparseFovealViT`` streams on the ``--policy`` mask
* ``<ckpt>_1a_sparse_1024``  Stage 1A: only the observed, context-repaired codec tokens
* ``<ckpt>_1b_full_4096``    Stage 1B: the full reconstructed codec canvas
* ``--stream-ablation``: ``<ckpt>_1a_final_only`` / ``<ckpt>_1a_ds_only`` (repaired final stream
  or DeepStack streams only, the rest raw sparse) for one checkpoint.

Latency is isolated per arm (``periph_ms``, ``sensor_ms``, ``sparse_vit_ms``, ``codec_ms``,
``llm_ms``; ``frontend_ms = periph + sensor + sparse_vit + codec`` for codec arms): codec arms
never pay for the dense teacher, which is only computed for the dense / keyframe arms and for
feature-fidelity diagnostics.  Outputs (``--out-dir``): ``downstream_records.jsonl`` (one row per
item x arm, ``--resume`` skips existing ``(example_id, arm)`` pairs and drops a torn tail line),
``downstream_summary.json`` and ``downstream_summary.md`` (video-clustered paired bootstrap
comparisons + Gate B / C / D summary).

``--dry-run-stub`` runs offline on CPU: the stub sparse ViT / pseudo-DeepStack / stub periphery of
``build_p2_feature_cache.py`` (same seeds, so stub-trained checkpoints are in distribution), a
hashed stub LLM and procedural clips (synthetic memory-bench signs for ``--direct-recognition``).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import re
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
from torch import Tensor  # noqa: E402

from jepacodec.benchmarks.real_video import (  # noqa: E402
    decode_video_frames_rectangular,
    decode_video_frames_with_meta,
    letterbox_frames_with_meta,
    resize_frames_rectangular,
    uniform_frame_indices,
)
from jepacodec.codec import (  # noqa: E402
    CodecConfig,
    build_codec,
    gather_grid_to_sparse,
    grid_to_regions,
    region_mask_to_token_grid,
    regions_to_grid,
    scatter_sparse_to_grid,
)
from jepacodec.routing.mask_policies import pack_mask_hex  # noqa: E402
from jepacodec.sensors.sobel import MotionCompensatedSobelSensor, compute_static_sobel_magnitude  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parent


def _load_script(name: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


train_mod = _load_script("train_p2_codec")
cache_mod = _load_script("build_p2_feature_cache")
oracle_mod = _load_script("run_p2_phase_a_oracle")
p15 = _load_script("run_p15_suite")  # Sprint E1 / E2 scorers, direct metrics, resume helper

POLICIES: tuple[str, ...] = ("budgeted_init_sobel", "sobel_b", "sobel_outlier_r025", "regular_lattice_valid")
BASE_ARMS: tuple[str, ...] = ("dense_full_4096", "rect_dense_t4", "keyframe_4_prop_4096", "raw_sparse_1024")
RAW_ARM, RECT_ARM, KEY_ARM, DENSE_ARM = "raw_sparse_1024", "rect_dense_t4", "keyframe_4_prop_4096", "dense_full_4096"
SCORING_PROTOCOL = "answer_colon_space"
MCQ_METRICS: tuple[str, ...] = ("correct", "margin", "cand_nll")
DIRECT_METRICS: tuple[str, ...] = ("boundary_correct", "correct", "unicode_exact", "char_edit_sim")
STUB_CHECKPOINTS: tuple[str, ...] = ("p", "m", "r_raw", "r_innov")
RECT_FRAMES = 4
GATE_D_CODEC_MS = 10.0
STAGE_KEYS: tuple[str, ...] = ("decode_ms", "periph_ms", "sensor_ms", "sparse_vit_ms", "codec_ms", "dense_vit_ms",
                               "keyframe_vit_ms", "rect_vit_ms", "llm_ms", "frontend_ms")


def arm_1a(name: str) -> str:
    return f"{name}_1a_sparse_1024"


def arm_1b(name: str) -> str:
    return f"{name}_1b_full_4096"


# --------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------


def stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF


def _gen(*parts: Any) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(stable_seed(*parts))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, fn: Callable[[], Any]) -> tuple[Any, float]:
    _sync(device)
    t0 = time.perf_counter()
    out = fn()
    _sync(device)
    return out, (time.perf_counter() - t0) * 1000.0


def _autocast(device: torch.device) -> Any:
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()


def _cos(a: Tensor, b: Tensor) -> float | None:
    if a.numel() == 0:
        return None
    return float(torch.nn.functional.cosine_similarity(a.float().reshape(-1, a.shape[-1]),
                                                       b.float().reshape(-1, b.shape[-1]), dim=-1, eps=1e-8).mean())


def _jsonable(x: Any) -> Any:
    return train_mod._jsonable(x)


# --------------------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------------------


@dataclass
class EvalItem:
    example_id: str
    video_id: str
    dataset: str
    task: str
    question: str
    choices: list[str] = field(default_factory=list)
    answer_idx: int = -1
    answer_text: str = ""
    direct: bool = False
    video_path: str = ""
    synth: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_direct(self) -> bool:  # run_p15_suite.is_direct compatibility
        return self.direct

    @property
    def answers(self) -> list[str]:
        return [self.answer_text] + [str(a) for a in self.metadata.get("answer_alternatives", [])]


def load_manifest_items(path: str | Path, force_direct: bool = False) -> list[EvalItem]:
    """JSONL rows -> items (direct when forced, ``eval_method == "containment_match"`` or < 2 choices)."""
    out: list[EvalItem] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            meta = dict(d.get("metadata") or {})
            method = d.get("eval_method") or meta.get("eval_method")
            choices = [str(c) for c in (d.get("choices") or [])]
            direct = bool(force_direct or method == "containment_match" or len(choices) < 2)
            ans = d.get("answer_idx")
            if not direct and (ans is None or not 0 <= int(ans) < len(choices)):
                continue
            out.append(EvalItem(
                example_id=str(d["example_id"]), video_id=str(d["video_id"]), dataset=str(d.get("dataset", "-")),
                task=str(d.get("task", "-")), question=str(d["question"]), choices=choices,
                answer_idx=-1 if direct else int(ans), answer_text=str(d.get("answer_text", d.get("answer", ""))),
                direct=direct, video_path=str(d.get("video_path", "")), metadata=meta,
            ))
    return out


def interleave_by_task(items: Sequence[EvalItem]) -> list[EvalItem]:
    by: dict[str, list[EvalItem]] = {}
    for it in items:
        by.setdefault(f"{it.dataset}/{it.task}", []).append(it)
    queues = [by[k] for k in sorted(by)]
    out: list[EvalItem] = []
    i = 0
    while any(i < len(q) for q in queues):
        out.extend(q[i] for q in queues if i < len(q))
        i += 1
    return out


def group_by_video(items: Sequence[EvalItem]) -> list[list[EvalItem]]:
    groups: dict[str, list[EvalItem]] = {}
    for it in items:
        groups.setdefault(it.video_id, []).append(it)
    return list(groups.values())


def synthetic_mcq_items(n: int, seed: int) -> list[EvalItem]:
    """Phase-A style procedural MCQs: 2 questions per clip (odd clips letterboxed 2:1)."""
    out: list[EvalItem] = []
    for c in range(max(1, math.ceil(n / 2))):
        kind = "cuts" if c % 2 == 0 else "micro"
        vid = f"synthetic:p2f_{kind}_{c:02d}"
        spec = {"kind": kind, "seed": seed + c, "letterbox": c % 2 == 1}
        qa = ([("How many distinct rooms appear in the video?", ["1", "2", "3", "4"], 1),
               ("Does the camera cut back to a room it already showed?", ["yes", "no"], 0)] if kind == "cuts" else
              [("How many brief indicator flashes happen?", ["3", "4", "5", "6"], (seed + c) % 4),
               ("Is any indicator lit on the first frame?", ["yes", "no"], 1)])
        for j, (q, ch, a) in enumerate(qa):
            if len(out) >= n:
                break
            out.append(EvalItem(f"{vid}:{j}", vid, "synthetic", f"synthetic_{kind}", q, list(ch), a, ch[a], False,
                                synth=spec))
    return out


DIRECT_SCENARIOS: tuple[str, ...] = ("persistent_text", "moving_sign", "single_char_change", "pan_with_fixed_subtitle")


def _synth_memory_clip(spec: dict[str, Any], T: int, size: int, grid: int) -> Any:
    from jepacodec.codec import synth_memory_bench as smb  # noqa: PLC0415

    return smb.generate_synth_memory_clip(spec["scenario"], spec["idx"], seed=spec["seed"], T=max(8, T), size=size,
                                          grid_h=grid, grid_w=grid)


def synthetic_direct_items(n: int, seed: int, T: int, size: int, grid: int) -> list[EvalItem]:
    """Direct-OCR stand-ins: synthetic memory-bench sign clips; the gold answer is the code shown
    at the last frame (a distractor code is named in the question too)."""
    from jepacodec.codec import synth_memory_bench as smb  # noqa: PLC0415

    out: list[EvalItem] = []
    for i in range(max(1, n)):
        sc = DIRECT_SCENARIOS[i % len(DIRECT_SCENARIOS)]
        spec = {"kind": "synth_memory", "scenario": sc, "idx": i // len(DIRECT_SCENARIOS), "seed": seed}
        clip = _synth_memory_clip(spec, T, size, grid)
        after = clip.metadata.get("text_after")
        gold = str(after[0] if isinstance(after, (list, tuple)) else after)
        g = _gen("p2f-direct-distractor", seed, i)
        distractor = "".join(smb.ALPHABET[int(torch.randint(len(smb.ALPHABET), (1,), generator=g))] for _ in gold)
        pair = [gold, distractor] if stable_seed("order", seed, i) % 2 == 0 else [distractor, gold]
        vid = f"synthetic:p2f_ocr_{sc}_{i:02d}"
        out.append(EvalItem(f"{vid}:0", vid, "synthetic", f"ocr_{sc}",
                            f"Which code is written on the sign, {pair[0]} or {pair[1]}?", [], -1, gold, True, synth=spec))
    return out


def load_items(args: argparse.Namespace) -> list[EvalItem]:
    if not args.manifest:
        if args.direct_recognition:
            return synthetic_direct_items(args.max_examples, args.seed, args.num_frames, args.native_size, args.grid)
        return synthetic_mcq_items(args.max_examples, args.seed)
    items = interleave_by_task(load_manifest_items(args.manifest, force_direct=bool(args.direct_recognition)))
    return [it for g in group_by_video(items[: args.max_examples]) for it in g]


# --------------------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------------------


def _content_rows(frames: Tensor, valid: Tensor, grid: int) -> Tensor:
    """Crop the letterbox padding (rows of invalid regions) off square synthetic frames."""
    S = frames.shape[-1]
    rows = valid.reshape(grid, grid).any(1).nonzero().flatten()
    if rows.numel() == 0:
        return frames
    rp = S // grid
    return frames[:, :, int(rows[0]) * rp:(int(rows[-1]) + 1) * rp, :]


def load_video(item: EvalItem, args: argparse.Namespace) -> tuple[Tensor, Tensor, list[float], Tensor | None]:
    """``(frames [T, 3, S, S] float, valid [R] bool, timestamps, content frames or None)``."""
    T, S, g = args.num_frames, args.native_size, args.grid
    spec = item.synth
    if spec is not None and spec["kind"] == "synth_memory":
        clip = _synth_memory_clip(spec, T, S, g)
        idx = uniform_frame_indices(clip.T, T) if clip.T != T else list(range(T))
        frames, valid = clip.frames[idx].float(), clip.valid_mask.bool()
        times = [float(clip.timestamps_sec[i]) for i in idx]
        return frames, valid, times, _content_rows(frames, valid, g)
    if spec is not None:
        from jepacodec.benchmarks import generate_micro_events_clip, generate_recurring_cuts_clip  # noqa: PLC0415

        n_gen = max(16, T)
        gen_size = S if (S % 8 == 0 and S // 8 >= 16) else 128  # the generators need >= 16 px cells on 8 x 8
        if spec["kind"] == "cuts":
            clip = generate_recurring_cuts_clip(spec["seed"], num_frames=n_gen, image_size=gen_size, cut_phase_offset=1)
        else:
            clip = generate_micro_events_clip(spec["seed"], num_frames=n_gen, image_size=gen_size)
        frames = clip.frames[uniform_frame_indices(n_gen, T)].float()
        if gen_size != S:
            frames = torch.nn.functional.interpolate(frames, size=(S, S), mode="bilinear", align_corners=False,
                                                     antialias=True).clamp(0, 1)
        times = [i / 2.0 for i in range(T)]
        if spec.get("letterbox"):
            content = frames[:, :, S // 4: S - S // 4, :]
            frames, meta = letterbox_frames_with_meta(content, S)
            return frames, meta.valid_region_mask(g, g).bool(), times, content
        return frames, torch.ones(g * g, dtype=torch.bool), times, frames
    frames, times, meta = decode_video_frames_with_meta(item.video_path, num_frames=T, target_size=S)
    return frames.float(), meta.valid_region_mask(g, g).bool(), [float(t) for t in times], None


def load_rect_frames(item: EvalItem, content: Tensor | None, args: argparse.Namespace, tpf: int) -> Tensor:
    """``rect_dense_t4``: ``RECT_FRAMES`` uniformly sampled padding-free frames at ``tpf`` tokens each."""
    if content is not None:
        idx = uniform_frame_indices(content.shape[0], RECT_FRAMES)
        return resize_frames_rectangular(content[idx].float(), target_tokens_per_frame=tpf,
                                         patch_size=args.patch_size, merge_size=2).float()
    rect, _ = decode_video_frames_rectangular(item.video_path, num_frames=RECT_FRAMES,  # pragma: no cover
                                              target_tokens_per_frame=tpf, patch_size=args.patch_size, merge_size=2)
    return rect.float()  # pragma: no cover


# --------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------


class StubLLM:
    """Deterministic stand-in for the LLM: hashed text embeddings + all 4 projected visual streams."""

    def __init__(self, vis_dim: int, seed: int, dim: int = 64) -> None:
        self.dim = dim
        self.proj = [torch.randn(vis_dim, dim, generator=_gen("p2f-stub-llm", seed, s)) / math.sqrt(vis_dim)
                     for s in range(4)]
        self.w = (1.0, 0.6, 0.45, 0.3)

    def _text(self, text: str) -> Tensor:
        return torch.randn(self.dim, generator=_gen("p2f-stub-text", text))

    def context(self, question: str, streams: Tensor) -> Tensor:
        ctx = 0.5 * self._text(question)
        for s in range(min(4, streams.shape[0])):
            v = streams[s].float().reshape(-1, streams.shape[-1]).mean(0).cpu() @ self.proj[s]
            ctx = ctx + self.w[s] * v / (v.norm() + 1e-6) * math.sqrt(self.dim)
        return ctx

    def score(self, question: str, choices: Sequence[str], streams: Tensor) -> list[float]:
        ctx = self.context(question, streams)
        s = torch.stack([ctx @ self._text(c) / math.sqrt(self.dim) for c in choices])
        return [float(x) for x in torch.log_softmax(s.double(), 0)]

    def generate(self, question: str, streams: Tensor) -> str:
        words = re.findall(r"[A-Za-z0-9]+", question) or ["none"]
        return words[int(self.context(question, streams).abs().argmax()) % len(words)]


class StubFeatureBackend:
    """The ``build_p2_feature_cache.py --dry-run-stub`` encoders (same seeds) + :class:`StubLLM`."""

    name = "stub"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        ns = SimpleNamespace(dry_run_stub=True, grid=args.grid, native_size=args.native_size, patch_size=args.patch_size,
                             stub_dim=args.stub_dim, stub_depth=args.stub_depth, stub_heads=args.stub_heads,
                             seed=args.seed, model_id=None)
        self.device = device
        self.grid = args.grid
        self.enc = cache_mod.Encoders(ns, device)
        self.llm = StubLLM(args.stub_dim, args.seed)
        self.vis_dim = self.periph_dim = int(args.stub_dim)

    @torch.no_grad()
    def dense(self, frames: Tensor) -> Tensor:
        """``[T, S, H_m, W_m, D]``."""
        return self.enc.teacher(frames)

    @torch.no_grad()
    def sparse(self, frames: Tensor, mask: Tensor) -> Tensor:
        """``[K, S, 4, D]`` in ``mask.nonzero()`` order."""
        return self.enc.sparse(frames, mask)

    @torch.no_grad()
    def periph(self, frames: Tensor) -> Tensor:
        """``[T, H_m, W_m, D_p]``."""
        return self.enc.peripheral(frames)

    @torch.no_grad()
    def rect(self, rect: Tensor) -> tuple[Tensor, Tensor]:
        """``([S, N, 1, D], coords [N, 3])`` (pseudo-DeepStack from each merged token's 2x2 patches)."""
        out = self.enc.vit.forward_rectangular_dense(rect[None].to(self.device))
        final = out.region_tokens[0]  # [N, 1, D]
        pm = out.patch_tokens[0].float().mean(1)  # [N, D]
        ds = [torch.tanh(pm @ w)[:, None].to(final.dtype) for w in self.enc.ds_proj]
        return torch.stack([final, *ds], dim=0), out.coords_tyx[0]

    def score(self, item: EvalItem, streams: Tensor, coords: Tensor, tpr: int,
              fixed_grid_thw: tuple[int, int, int] | None) -> dict[str, Any]:
        del coords, tpr, fixed_grid_thw
        return {"logprobs": self.llm.score(item.question, item.choices, streams), "scoring_protocol": SCORING_PROTOCOL}

    def generate(self, item: EvalItem, streams: Tensor, coords: Tensor, tpr: int, max_new_tokens: int,
                 fixed_grid_thw: tuple[int, int, int] | None = None) -> dict[str, Any]:
        del coords, tpr, fixed_grid_thw
        text = self.llm.generate(item.question, streams)
        n = len(text.split())
        return {"text": text, "num_generated_tokens": n, "hit_max_tokens": n >= max_new_tokens}


class QwenFeatureBackend:  # pragma: no cover - needs HF weights + a GPU
    """ONE Qwen3-VL-4B (vision tower shared by the sparse / dense / rect ViTs and the LLM, via
    ``run_p15_suite.Qwen3VLBackend``) + ONE frozen DINOv2-S/14 periphery (384-d, ``out_proj``
    Identity)."""

    name = "qwen3vl"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.config import GridConfig, PeripheralConfig  # noqa: PLC0415
        from jepacodec.peripheral.encoder import PeripheralEncoder  # noqa: PLC0415

        self.device = device
        self.grid = args.grid
        ns = SimpleNamespace(grid=args.grid, native_size=args.native_size, patch_size=args.patch_size,
                             model_id=args.model_id)
        self.b = p15.Qwen3VLBackend(ns, device)
        pcfg = PeripheralConfig(backbone="dinov2_vits14", embed_dim=384)
        pgrid = GridConfig(native_size=args.native_size, peripheral_size=224, patch_size=args.patch_size,
                           grid_h=args.grid, grid_w=args.grid)
        self.pe = PeripheralEncoder(pcfg, pgrid).to(device).eval()
        self.pe.load_backbone()
        self.pe.to(device)
        self.periph_dim = 384
        cfg = getattr(self.b.oracle.model, "config", None)
        tcfg = getattr(cfg, "text_config", cfg)
        self.vis_dim = int(getattr(tcfg, "hidden_size", 2560))  # merged visual tokens live in the LLM width

    @staticmethod
    def _stack(bundle: Any, dim: int) -> Tensor:
        if not bundle.deepstack or len(bundle.deepstack) != 3:
            raise RuntimeError("expected 3 DeepStack levels from Qwen3-VL")
        return torch.stack([bundle.tokens, *bundle.deepstack], dim=dim)

    @torch.no_grad()
    def dense(self, frames: Tensor) -> Tensor:
        x = self._stack(self.b.encode_dense(frames), 1)  # [T, S, R, 4, D]
        return regions_to_grid(x, self.grid, self.grid)

    @torch.no_grad()
    def sparse(self, frames: Tensor, mask: Tensor) -> Tensor:
        t_idx, r_idx = mask.nonzero(as_tuple=True)
        return self._stack(self.b.encode_sparse(frames, t_idx, r_idx), 1)  # [K, S, 4, D]

    @torch.no_grad()
    def periph(self, frames: Tensor) -> Tensor:
        return regions_to_grid(self.pe(frames[None]).subpatch_latents[0], self.grid, self.grid)

    @torch.no_grad()
    def rect(self, rect: Tensor) -> tuple[Tensor, Tensor]:
        bundle, coords = self.b.encode_rect(rect.to(self.device))
        return self._stack(bundle, 0), coords

    @staticmethod
    def _flat(streams: Tensor) -> tuple[Tensor, list[Tensor]]:
        D = streams.shape[-1]
        return streams[0].reshape(-1, D), [streams[s].reshape(-1, D) for s in range(1, streams.shape[0])]

    def score(self, item: EvalItem, streams: Tensor, coords: Tensor, tpr: int,
              fixed_grid_thw: tuple[int, int, int] | None) -> dict[str, Any]:
        tok, ds = self._flat(streams)
        ex = SimpleNamespace(question=item.question, choices=list(item.choices))
        kw = {"fixed_grid_thw": fixed_grid_thw} if fixed_grid_thw is not None else {}
        out = self.b.score_detailed(ex, tok, coords.to(self.device), ds, tokens_per_region=tpr,
                                    scoring_protocol=SCORING_PROTOCOL, **kw)
        logits = out.pop("logits")
        return {"logprobs": [float(v) for v in logits], **{k: v for k, v in out.items() if k != "logits"}}

    def generate(self, item: EvalItem, streams: Tensor, coords: Tensor, tpr: int, max_new_tokens: int,
                 fixed_grid_thw: tuple[int, int, int] | None = None) -> dict[str, Any]:
        tok, ds = self._flat(streams)
        ex = SimpleNamespace(question=item.question)
        return self.b.generate_text_detailed(ex, tok, coords.to(self.device), ds, tpr, max_new_tokens,
                                             fixed_grid_thw=fixed_grid_thw)


def build_backend(args: argparse.Namespace, device: torch.device) -> Any:
    if args.dry_run_stub:
        return StubFeatureBackend(args, device)
    return QwenFeatureBackend(args, device)  # pragma: no cover


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------


def parse_checkpoints(spec: str | None) -> list[tuple[str, str]]:
    out = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"--checkpoints entries must be name=path.pt, got {part!r}")
        n, p = part.split("=", 1)
        out.append((n.strip(), p.strip()))
    return out


def stub_codecs(args: argparse.Namespace, device: torch.device) -> dict[str, tuple[nn.Module, dict[str, Any]]]:
    """Fresh (untrained) stub codecs matching the stub encoder geometry."""
    out = {}
    for name in STUB_CHECKPOINTS:
        kind, mode = train_mod.MODEL_SPECS[name]
        torch.manual_seed(stable_seed("p2f-fresh-codec", args.seed, name))
        cfg = CodecConfig(vis_dim=args.stub_dim, periph_dim=args.stub_dim, num_streams=4, grid_h=args.grid,
                          grid_w=args.grid, native_size=args.native_size, hidden_dim=32, obs_proj_dim=8, num_heads=4,
                          num_spatial_layers=1, cache_mode=mode)
        model = build_codec(kind, cfg).to(device).eval()
        out[name] = (model, {"model_name": name, "kind": kind, "cache_mode": mode, "source": "fresh_stub", "step": 0})
    return out


def load_codecs(args: argparse.Namespace, device: torch.device) -> dict[str, tuple[nn.Module, dict[str, Any]]]:
    pairs = parse_checkpoints(args.checkpoints)
    if not pairs:
        if args.dry_run_stub:
            return stub_codecs(args, device)
        raise SystemExit("--checkpoints is required (name=path.pt,...) unless --dry-run-stub is set")
    out = {}
    for name, path in pairs:
        model, ck = train_mod.load_checkpoint(path, device)
        meta = {k: ck.get(k) for k in ("model_name", "kind", "cache_mode", "step")}
        meta.update({"source": str(path), "val_unobs_nmse": (ck.get("val_metrics") or {}).get("select/missing_err")})
        out[name] = (model, meta)
    return out


def check_codec_geometry(codecs: dict[str, tuple[nn.Module, dict[str, Any]]], args: argparse.Namespace,
                         vis_dim: int, periph_dim: int) -> None:
    for name, (model, _) in codecs.items():
        c = model.cfg
        bad = {k: (got, want) for k, got, want in (("vis_dim", c.vis_dim, vis_dim), ("periph_dim", c.periph_dim, periph_dim),
                                                     ("grid_h", c.grid_h, args.grid), ("grid_w", c.grid_w, args.grid),
                                                     ("num_streams", c.num_streams, 4)) if got != want}
        if bad:
            raise SystemExit(f"checkpoint {name!r} does not match the encoder geometry: {bad}")


# --------------------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------------------


@dataclass
class ArmInput:
    stage: str  # "baseline" | "1A" | "1B"
    streams: Tensor  # [S, N, tpr, D]
    coords: Tensor  # [N, 3]
    tpr: int
    stages: dict[str, float]
    checkpoint: str | None = None
    fixed_grid_thw: tuple[int, int, int] | None = None
    info: dict[str, Any] = field(default_factory=dict)


def resolve_arms(args: argparse.Namespace, ckpt_names: Sequence[str]) -> tuple[list[str], str | None]:
    abl = None
    default = list(BASE_ARMS)
    for n in ckpt_names:
        default += [arm_1a(n), arm_1b(n)]
    if args.stream_ablation and ckpt_names:
        abl = args.ablation_checkpoint or next((n for n in ("r_innov", "r_raw") if n in ckpt_names), ckpt_names[-1])
        if abl not in ckpt_names:
            raise SystemExit(f"--ablation-checkpoint {abl!r} not among {list(ckpt_names)}")
        default += [f"{abl}_1a_final_only", f"{abl}_1a_ds_only"]
    if not args.arms:
        return default, abl
    want = [a.strip() for a in args.arms.split(",") if a.strip()]
    valid = set(default) | {f"{n}_1a_final_only" for n in ckpt_names} | {f"{n}_1a_ds_only" for n in ckpt_names}
    bad = [a for a in want if a not in valid]
    if bad:
        raise SystemExit(f"unknown arm(s) {bad}; valid: {sorted(valid)}")
    return want, abl


def _ckpt_of_arm(arm: str, ckpt_names: Sequence[str]) -> str | None:
    for n in sorted(ckpt_names, key=len, reverse=True):
        if arm.startswith(n + "_1a_") or arm.startswith(n + "_1b_"):
            return n
    return None


def _coords(mask: Tensor, grid: int) -> Tensor:
    t_idx, r_idx = mask.nonzero(as_tuple=True)
    return oracle_mod._coords(t_idx, r_idx, grid)


def canvas_streams(grid_streams: Tensor, grid: int) -> Tensor:
    """``[T, S, H_m, W_m, D]`` -> ``[S, T * R, 4, D]`` (region-major ``(t, r)`` order)."""
    x = grid_to_regions(grid_streams, grid, grid)  # [T, S, R, 4, D]
    T, S, R = x.shape[:3]
    return x.permute(1, 0, 2, 3, 4).reshape(S, T * R, 4, x.shape[-1])


def build_video_arms(items: Sequence[EvalItem], arms: Sequence[str], ckpts: dict[str, tuple[nn.Module, dict[str, Any]]],
                     abl: str | None, backend: Any, args: argparse.Namespace, device: torch.device,
                     sensor: MotionCompensatedSobelSensor) -> tuple[dict[str, ArmInput], dict[str, Any]]:
    """Every requested arm's LLM input for one video, with isolated stage timings."""
    T, g = args.num_frames, args.grid
    R = g * g
    K = int(round(args.keep * T * R))
    item = items[0]
    (frames, valid, times, content), decode_ms = timed(torch.device("cpu"), lambda: load_video(item, args))
    fr = frames.to(device)
    want = set(arms)
    ck_needed = sorted({c for a in arms if (c := _ckpt_of_arm(a, list(ckpts))) is not None})
    need_sparse = RAW_ARM in want or bool(ck_needed)
    need_dense = DENSE_ARM in want
    vinfo: dict[str, Any] = {"decode_ms": decode_ms, "policy": args.policy}

    def sense() -> tuple[Tensor, Tensor, Tensor]:
        sensor.reset()
        so = sensor(fr[None])
        sensor.reset()
        static = compute_static_sobel_magnitude(fr[None], grid_h=g, grid_w=g)[0]
        return so.energy[0].float().cpu(), so.shifts[0].float().cpu(), static[0].float().cpu()

    out: dict[str, ArmInput] = {}
    mask = None
    sparse = None
    stage_shared: dict[str, float] = {}
    if need_sparse:
        with torch.no_grad():
            (energy, shifts, static0), stage_shared["sensor_ms"] = timed(device, sense)
        phase = stable_seed(args.seed, item.video_id, "phase") % R
        mask = cache_mod.build_mask(args.policy, energy, static0, K, g, valid, phase)
        sparse, stage_shared["sparse_vit_ms"] = timed(device, lambda: backend.sparse(fr, mask))
        vinfo["mask_hex"] = pack_mask_hex(mask)
        vinfo["k_regions"] = int(mask.sum())
    dense = None
    if need_dense:
        dense, dense_ms = timed(device, lambda: backend.dense(fr))
    coords_full = _coords(torch.ones(T, R, dtype=torch.bool), g).to(device)
    full_thw = (T, 2 * g, 2 * g)
    fixed = full_thw if args.fixed_mrope_extent else None

    def fe(st: dict[str, float]) -> dict[str, float]:
        st = {"decode_ms": decode_ms, **st}
        st["frontend_ms"] = sum(st.get(k, 0.0) for k in ("periph_ms", "sensor_ms", "sparse_vit_ms", "codec_ms",
                                                          "dense_vit_ms", "keyframe_vit_ms", "rect_vit_ms"))
        return st

    if dense is not None:
        out[DENSE_ARM] = ArmInput("baseline", canvas_streams(dense, g), coords_full, 4, fe({"dense_vit_ms": dense_ms}),
                                  fixed_grid_thw=fixed)
    if KEY_ARM in want:
        kf = oracle_mod.keyframe_indices(T)
        kd, kms = timed(device, lambda: backend.dense(fr[kf]))
        src = torch.tensor([max(i for i, k in enumerate(kf) if k <= t) for t in range(T)], device=kd.device)
        out[KEY_ARM] = ArmInput("baseline", canvas_streams(kd[src], g), coords_full, 4, fe({"keyframe_vit_ms": kms}),
                                fixed_grid_thw=fixed, info={"keyframes": kf})
    if RECT_ARM in want:
        tpf = max(1, (K * 4) // RECT_FRAMES)
        rect, rdec = timed(torch.device("cpu"), lambda: load_rect_frames(item, content, args, tpf))
        (rs, rc), rms = timed(device, lambda: backend.rect(rect.to(device)))
        st = fe({"rect_vit_ms": rms})
        st["decode_ms"] = rdec
        out[RECT_ARM] = ArmInput("baseline", rs, rc.to(device).long(), 1, st,
                                 info={"rect_num_frames": RECT_FRAMES, "rect_tokens_per_frame_target": tpf,
                                       "rect_hw": [int(rect.shape[-2]), int(rect.shape[-1])]})
    if mask is not None and sparse is not None:
        coords_obs = _coords(mask, g).to(device)
        raw_streams = sparse.permute(1, 0, 2, 3)  # [S, K, 4, D]
        if RAW_ARM in want:
            out[RAW_ARM] = ArmInput("baseline", raw_streams, coords_obs, 4,
                                    fe({"sensor_ms": stage_shared["sensor_ms"], "sparse_vit_ms": stage_shared["sparse_vit_ms"]}),
                                    fixed_grid_thw=fixed)
        if ck_needed:
            periph, periph_ms = timed(device, lambda: backend.periph(fr))
            obs_g = region_mask_to_token_grid(mask.to(device), g, g)
            ts = torch.tensor(times, dtype=torch.float32)
            dt = torch.zeros(T)
            dt[1:] = (ts[1:] - ts[:-1]).clamp_min(0.0)
            for name in ck_needed:
                model = ckpts[name][0]

                def fwd(model: nn.Module = model) -> Tensor:
                    sp_grid = scatter_sparse_to_grid(sparse, mask.to(sparse.device), g, g)
                    with torch.no_grad(), _autocast(device):
                        o = model(periph[None], sp_grid[None], obs_g[None], shifts_px=shifts[None].to(device),
                                  sobel_grid=region_mask_to_token_grid(energy.to(device), g, g)[None],
                                  dt_sec=dt[None].to(device),
                                  valid_grid=region_mask_to_token_grid(valid.to(device), g, g)[None])
                    return o.reconstructed[0].to(sparse.dtype)

                rec, codec_ms = timed(device, fwd)
                st = fe({"periph_ms": periph_ms, "sensor_ms": stage_shared["sensor_ms"],
                         "sparse_vit_ms": stage_shared["sparse_vit_ms"], "codec_ms": codec_ms})
                rep = gather_grid_to_sparse(rec, mask.to(rec.device), g, g).permute(1, 0, 2, 3)  # [S, K, 4, D]
                feat: dict[str, Any] = {}
                if dense is not None:
                    dg = gather_grid_to_sparse(dense, mask.to(dense.device), g, g).permute(1, 0, 2, 3)
                    feat["feat_cos_1a"] = [_cos(rep[s], dg[s]) for s in range(rep.shape[0])]
                    feat["feat_cos_raw"] = [_cos(raw_streams[s], dg[s]) for s in range(rep.shape[0])]
                    valid_g = region_mask_to_token_grid(valid.to(device), g, g)[None].expand_as(obs_g)
                    unobs_valid = (~obs_g) & valid_g
                    unobs_all = ~obs_g
                    feat["feat_cos_1b"] = [_cos(rec[:, s][valid_g], dense[:, s][valid_g]) for s in range(rec.shape[1])]
                    feat["feat_cos_1b_unobs"] = [_cos(rec[:, s][unobs_valid], dense[:, s][unobs_valid]) for s in range(rec.shape[1])]
                    feat["feat_cos_1b_unobs_incl_pad"] = [_cos(rec[:, s][unobs_all], dense[:, s][unobs_all]) for s in range(rec.shape[1])]
                if arm_1a(name) in want:
                    out[arm_1a(name)] = ArmInput("1A", rep, coords_obs, 4, st, name, fixed, dict(feat))
                if arm_1b(name) in want:
                    out[arm_1b(name)] = ArmInput("1B", canvas_streams(rec, g), coords_full, 4, st, name, fixed, dict(feat))
                if name == abl:
                    if f"{name}_1a_final_only" in want:
                        out[f"{name}_1a_final_only"] = ArmInput("1A", torch.cat([rep[:1], raw_streams[1:]], 0), coords_obs,
                                                                4, st, name, fixed, {"ablation": "final_only"})
                    if f"{name}_1a_ds_only" in want:
                        out[f"{name}_1a_ds_only"] = ArmInput("1A", torch.cat([raw_streams[:1], rep[1:]], 0), coords_obs,
                                                             4, st, name, fixed, {"ablation": "ds_only"})
    return out, vinfo


# --------------------------------------------------------------------------------------
# Scoring + records
# --------------------------------------------------------------------------------------


def score_arm(item: EvalItem, arm: str, a: ArmInput, backend: Any, args: argparse.Namespace, device: torch.device,
              vinfo: dict[str, Any]) -> dict[str, Any]:
    S, N, tpr, _ = a.streams.shape
    rec: dict[str, Any] = {
        "example_id": item.example_id, "video_id": item.video_id, "dataset": item.dataset, "task": item.task,
        "arm": arm, "stage": a.stage, "checkpoint": a.checkpoint, "policy": args.policy if a.tpr == 4 else None,
        "n_visual_tokens": int(N * tpr), "n_regions": int(N), "tokens_per_region": int(tpr), "num_streams": int(S),
        "num_frames": args.num_frames, "backend": backend.name,
    }
    if a.stage != "baseline" or arm == RAW_ARM:
        rec["mask_hex"] = vinfo.get("mask_hex")
        rec["k_regions"] = vinfo.get("k_regions")
    if item.direct:
        g, ms = timed(device, lambda: backend.generate(item, a.streams, a.coords, tpr, args.max_new_tokens,
                                                       a.fixed_grid_thw))
        text = str(g.get("text", ""))
        dm = p15.direct_metrics(item.answers, text)
        rec.update({"eval_method": "containment_match", "pred_text": text, "answer_text": item.answer_text,
                    "correct": int(dm["correct"]), "boundary_correct": int(dm["boundary_correct"]),
                    "unicode_exact": int(dm["unicode_exact"]), "char_edit_sim": float(dm["char_edit_sim"]),
                    "is_empty_pred": bool(dm["is_empty_pred"]),
                    "num_generated_tokens": int(g.get("num_generated_tokens", 0)),
                    "hit_max_tokens": bool(g.get("hit_max_tokens", False))})
        if a.fixed_grid_thw is not None:
            rec["fixed_grid_thw"] = list(a.fixed_grid_thw)
    else:
        sc, ms = timed(device, lambda: backend.score(item, a.streams, a.coords, tpr, a.fixed_grid_thw))
        m = oracle_mod.mcq_metrics(sc["logprobs"], item.answer_idx)
        rec.update({"eval_method": "mcq_loglik", "answer_idx": item.answer_idx, "pred_idx": m["pred_idx"],
                    "correct": int(m["correct"]), "margin": m["margin"], "cand_nll": m["cand_nll"],
                    "logprobs": m["logprobs"], "scoring_protocol": sc.get("scoring_protocol", SCORING_PROTOCOL)})
        for k in ("candidate_prob_mass", "is_tie"):
            if k in sc:
                rec[k] = sc[k]
        if a.fixed_grid_thw is not None:
            rec["fixed_grid_thw"] = list(a.fixed_grid_thw)
    st = {k: float(a.stages.get(k, 0.0)) for k in STAGE_KEYS}
    st["llm_ms"] = ms
    rec.update(st)
    rec["wall_clock_ms"] = st["frontend_ms"] + ms
    rec.update(_jsonable(a.info))
    return rec


def read_records(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
    seen = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                r = json.loads(s)
            except json.JSONDecodeError:
                continue
            key = (str(r["example_id"]), str(r["arm"]))
            if key not in seen:
                seen.add(key)
                out.append(r)
    return out


# --------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------


def _mean(rs: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rs if r.get(key) is not None and math.isfinite(float(r[key]))]
    return statistics.fmean(vals) if vals else None


def _median(rs: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rs if r.get(key) is not None]
    return statistics.median(vals) if vals else None


def _p95(rs: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = sorted(float(r[key]) for r in rs if r.get(key) is not None)
    if not vals:
        return None
    return vals[min(len(vals) - 1, int(math.ceil(0.95 * len(vals))) - 1)]


def arm_rows(records: Sequence[dict[str, Any]], arms: Sequence[str], direct: bool) -> list[dict[str, Any]]:
    rows = []
    dense_pred = {r["example_id"]: r.get("pred_idx") for r in records if r["arm"] == DENSE_ARM}
    for arm in arms:
        rs = [r for r in records if r["arm"] == arm]
        if not rs:
            continue
        row: dict[str, Any] = {"arm": arm, "stage": rs[0].get("stage"), "checkpoint": rs[0].get("checkpoint"),
                               "n": len(rs), "tokens": _mean(rs, "n_visual_tokens")}
        for m in (DIRECT_METRICS if direct else MCQ_METRICS):
            row[m] = _mean(rs, m)
        if not direct and dense_pred:
            agree = [int(r.get("pred_idx") == dense_pred[r["example_id"]]) for r in rs if r["example_id"] in dense_pred]
            row["agree_dense"] = statistics.fmean(agree) if agree else None
        for k in ("periph_ms", "sensor_ms", "sparse_vit_ms", "codec_ms", "frontend_ms", "llm_ms"):
            row[f"{k}_median"] = _median(rs, k)
        row["codec_ms_p95"] = _p95(rs, "codec_ms")
        row["frontend_ms_p95"] = _p95(rs, "frontend_ms")
        for fk in ("feat_cos_1a", "feat_cos_raw", "feat_cos_1b", "feat_cos_1b_unobs"):
            vals = [r[fk] for r in rs if r.get(fk)]
            if vals:
                row[fk] = [statistics.fmean(v[i] for v in vals if v[i] is not None) for i in range(len(vals[0]))]
        rows.append(row)
    return rows


def comparison_pairs(ckpt_names: Sequence[str], abl: str | None) -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    for n in ckpt_names:
        pairs += [(arm_1a(n), RAW_ARM, "1A vs raw sparse"), (arm_1a(n), RECT_ARM, "1A vs rect dense t4")]
        pairs += [(arm_1b(n), RAW_ARM, "1B vs raw sparse"), (arm_1b(n), RECT_ARM, "1B vs rect dense t4"),
                  (arm_1b(n), KEY_ARM, "1B vs keyframe propagation")]
        if n != "m" and "m" in ckpt_names:
            pairs.append((arm_1b(n), arm_1b("m"), "1B recurrent vs memoryless M"))
        pairs.append((arm_1b(n), DENSE_ARM, "1B vs dense teacher"))
    if abl:
        pairs += [(f"{abl}_1a_final_only", RAW_ARM, "ablation: final stream only"),
                  (f"{abl}_1a_ds_only", RAW_ARM, "ablation: DeepStack only")]
    return pairs


def compute_comparisons(records: Sequence[dict[str, Any]], pairs: Sequence[tuple[str, str, str]], direct: bool,
                        n_boot: int, seed: int) -> list[dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by.setdefault(r["arm"], []).append(r)
    out = []
    for a, b, label in pairs:
        if a not in by or b not in by:
            continue
        for metric in (DIRECT_METRICS if direct else MCQ_METRICS):
            c = oracle_mod.clustered_paired_bootstrap(by[a], by[b], metric, n_boot, seed)
            if c is not None:
                out.append({"a": a, "b": b, "label": label, **c})
    return out


def classify(c: dict[str, Any] | None, lower_better: bool = False) -> str:
    if c is None:
        return "N/A"
    d, lo, hi = c["diff"], c["ci95_lo"], c["ci95_hi"]
    if lower_better:
        d, lo = -d, -hi
    if lo > 0:
        return "PASS"
    return "TREND" if d > 0 else "FAIL"


def gates(comps: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]], ckpt_names: Sequence[str], direct: bool,
          device: torch.device) -> dict[str, Any]:
    prim = "boundary_correct" if direct else "correct"
    idx = {(c["a"], c["b"], c["metric"]): c for c in comps}
    rows_by = {r["arm"]: r for r in rows}
    out: dict[str, Any] = {"primary_metric": prim, "gate_b": {}, "gate_c": {}, "gate_d": {}}
    for n in ckpt_names:
        b_raw = classify(idx.get((arm_1a(n), RAW_ARM, prim)))
        b_rect = classify(idx.get((arm_1a(n), RECT_ARM, prim)))
        out["gate_b"][n] = {"vs_raw_sparse": b_raw, "vs_rect_dense_t4": b_rect, "verdict": b_raw}
        c_rect = classify(idx.get((arm_1b(n), RECT_ARM, prim)))
        c_key = classify(idx.get((arm_1b(n), KEY_ARM, prim)))
        c_raw = classify(idx.get((arm_1b(n), RAW_ARM, prim)))
        c_m = classify(idx.get((arm_1b(n), arm_1b("m"), prim))) if n != "m" else "N/A"
        if "N/A" in (c_rect, c_key):
            vc = "INCOMPLETE"
        elif c_rect == "PASS" and c_key == "PASS":
            vc = "PASS"
        elif c_rect in ("PASS", "TREND") and c_key in ("PASS", "TREND"):
            vc = "TREND"
        else:
            vc = "FAIL"
        out["gate_c"][n] = {"vs_rect_dense_t4": c_rect, "vs_keyframe_4_prop_4096": c_key, "vs_raw_sparse": c_raw,
                            "vs_memoryless_m": c_m, "verdict": vc}
        r1a = rows_by.get(arm_1a(n)) or rows_by.get(arm_1b(n)) or {}
        med = r1a.get("codec_ms_median")
        out["gate_d"][n] = {"codec_ms_median": med, "codec_ms_p95": r1a.get("codec_ms_p95"),
                            "frontend_ms_median": r1a.get("frontend_ms_median"),
                            "verdict": ("N/A (cpu)" if device.type != "cuda" or med is None
                                        else ("PASS" if med <= GATE_D_CODEC_MS else "FAIL"))}
    return out


def _fmt(v: Any, spec: str = ".3f") -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return format(v, spec) if math.isfinite(v) else "-"
    if isinstance(v, (list, tuple)):
        return "/".join(_fmt(x, ".2f") for x in v)
    return str(v)


def write_markdown(path: Path, s: dict[str, Any]) -> None:
    cfg = s["config"]
    direct = s["direct_recognition"]
    L = [f"# Phase 2 / Phase F downstream evaluation ({s['backend']}, policy `{cfg['policy']}`, "
         f"{'direct OCR' if direct else 'MCQ'})", "",
         f"- items: {s['n_items']} / videos: {s['n_videos']}; T={cfg['num_frames']}, K={s['k_regions']} regions "
         f"({4 * s['k_regions']} tokens), canvas {s['canvas_tokens']} tokens",
         "- checkpoints: " + ", ".join(f"`{n}` ({m.get('source')})" for n, m in s["checkpoints"].items()),
         f"- wall time: {s['timing']['total_s']:.1f} s; records: {s['n_records']}", "", "## Arms", ""]
    mets = DIRECT_METRICS if direct else MCQ_METRICS
    head = ["Arm", "Stage", "N", "Tokens", *mets] + ([] if direct else ["Agree dense"]) + \
        ["periph ms", "sensor ms", "sparse ViT ms", "codec ms", "frontend ms", "LLM ms", "feat cos 1A", "feat cos 1B unobs"]
    L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in s["arms"]:
        vals = [r["arm"], r["stage"], r["n"], _fmt(r["tokens"], ".0f"), *[_fmt(r.get(m)) for m in mets]]
        if not direct:
            vals.append(_fmt(r.get("agree_dense")))
        vals += [_fmt(r.get(f"{k}_median"), ".2f") for k in ("periph_ms", "sensor_ms", "sparse_vit_ms", "codec_ms",
                                                              "frontend_ms", "llm_ms")]
        vals += [_fmt(r.get("feat_cos_1a")), _fmt(r.get("feat_cos_1b_unobs"))]
        L.append("| " + " | ".join(str(v) for v in vals) + " |")
    L += ["", "## Paired video-clustered bootstrap (A - B)", "",
          "| A | B | Comparison | Metric | Mean A | Mean B | Diff | CI95 | P(<=0) | Videos | Q |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in s["comparisons"]:
        L.append(f"| {c['a']} | {c['b']} | {c['label']} | {c['metric']} | {_fmt(c['mean_a'])} | {_fmt(c['mean_b'])} | "
                 f"{_fmt(c['diff'])} | [{_fmt(c['ci95_lo'])}, {_fmt(c['ci95_hi'])}] | {_fmt(c['p_le_0'], '.3f')} | "
                 f"{c['n_videos']} | {c['n_questions']} |")
    g = s["gates"]
    L += ["", f"## Gates (primary metric `{g['primary_metric']}`; PASS = CI95 lower bound > 0, TREND = diff > 0)", "",
          "| Checkpoint | Gate B: 1A vs raw sparse | 1A vs rect t4 | Gate C: 1B vs rect t4 | 1B vs keyframe | "
          "1B vs raw | 1B vs M | Gate C verdict | Gate D codec ms (median / p95) | Frontend ms | Gate D |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in s["checkpoints"]:
        b, c, d = g["gate_b"].get(n, {}), g["gate_c"].get(n, {}), g["gate_d"].get(n, {})
        L.append(f"| {n} | {b.get('vs_raw_sparse')} | {b.get('vs_rect_dense_t4')} | {c.get('vs_rect_dense_t4')} | "
                 f"{c.get('vs_keyframe_4_prop_4096')} | {c.get('vs_raw_sparse')} | {c.get('vs_memoryless_m')} | "
                 f"{c.get('verdict')} | {_fmt(d.get('codec_ms_median'), '.2f')} / {_fmt(d.get('codec_ms_p95'), '.2f')} | "
                 f"{_fmt(d.get('frontend_ms_median'), '.2f')} | {d.get('verdict')} |")
    L += ["", f"Gate D target: median codec_ms <= {GATE_D_CODEC_MS:g} ms per {cfg['num_frames']}-frame clip on CUDA. "
          "`frontend_ms` of codec arms = periph + sensor + sparse ViT + codec (no dense teacher)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=None, help="JSONL MCQ or direct-OCR manifest (default: synthetic in stub mode)")
    p.add_argument("--direct-recognition", action="store_true",
                   help="force direct OCR (auto per row when eval_method == containment_match)")
    p.add_argument("--checkpoints", default=None, help="comma-separated name=path.pt (optional in --dry-run-stub)")
    p.add_argument("--policy", default="budgeted_init_sobel", choices=POLICIES)
    p.add_argument("--arms", default=None, help="comma-separated subset of the arms (default: all)")
    p.add_argument("--stream-ablation", action="store_true", help="add <ckpt>_1a_final_only / <ckpt>_1a_ds_only")
    p.add_argument("--ablation-checkpoint", default=None, help="default r_innov > r_raw > last checkpoint")
    p.add_argument("--max-examples", type=int, default=None, help="default 200 real / 4 stub")
    p.add_argument("--num-frames", type=int, default=None, help="default 16 real / 8 stub")
    p.add_argument("--keep", type=float, default=0.25)
    p.add_argument("--n-boot", type=int, default=None, help="default 20000 real / 200 stub")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--dry-run-stub", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out-dir", default="results/p2_downstream_eval")
    p.add_argument("--model-id", default=None)
    p.add_argument("--native-size", type=int, default=None, help="default 512 real / 128 stub (or the checkpoints')")
    p.add_argument("--patch-size", type=int, default=None, help="default 16 real / 4 stub")
    p.add_argument("--grid", type=int, default=None, help="default 8 (or the checkpoints')")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--no-fixed-mrope-extent", dest="fixed_mrope_extent", action="store_false",
                   help="do not pin the M-RoPE extent of square-canvas arms to (T, H_m, W_m)")
    p.add_argument("--stub-dim", type=int, default=None, help="default 32 (or the checkpoints' vis_dim)")
    p.add_argument("--stub-depth", type=int, default=1)
    p.add_argument("--stub-heads", type=int, default=2)
    p.add_argument("--num-threads", type=int, default=None, help="CPU intra-op threads (stub default 1)")
    args = p.parse_args(argv)
    stub = args.dry_run_stub
    for k, (real, st) in {"max_examples": (200, 4), "num_frames": (16, 8), "n_boot": (20000, 200),
                          "patch_size": (16, 4)}.items():
        if getattr(args, k) is None:
            setattr(args, k, st if stub else real)
    pairs = parse_checkpoints(args.checkpoints)
    ck_cfg = None
    if pairs:  # geometry follows the checkpoints unless given explicitly
        ck_cfg = torch.load(pairs[0][1], map_location="cpu", weights_only=False)["config"]
    if args.grid is None:
        args.grid = int(ck_cfg["grid_h"]) if ck_cfg else 8
    if args.native_size is None:
        args.native_size = int(ck_cfg["native_size"]) if ck_cfg else (128 if stub else 512)
    if args.stub_dim is None:
        args.stub_dim = int(ck_cfg["vis_dim"]) if (ck_cfg and stub) else 32
    if args.device is None:
        args.device = "cpu" if stub else ("cuda" if torch.cuda.is_available() else "cpu")
    if args.num_threads is None and stub:
        args.num_threads = 1
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    prev = torch.get_num_threads()
    if args.num_threads:
        torch.set_num_threads(int(args.num_threads))
    try:
        return _main(args)
    finally:
        torch.set_num_threads(prev)


def _main(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "downstream_records.jsonl"
    torch.manual_seed(args.seed)

    backend = build_backend(args, device)
    ckpts = load_codecs(args, device)
    ckpt_names = list(ckpts)
    check_codec_geometry(ckpts, args, backend.vis_dim, backend.periph_dim)
    items = load_items(args)
    if not items:
        raise SystemExit("no evaluation items")
    direct = all(it.direct for it in items)
    if any(it.direct for it in items) and not direct:
        print("[p2_downstream] mixed MCQ / direct manifest: summary metrics follow the MCQ items", flush=True)
    arms, abl = resolve_arms(args, ckpt_names)
    groups = group_by_video(items)
    sensor = MotionCompensatedSobelSensor(grid_h=args.grid, grid_w=args.grid).to(device)
    T, g = args.num_frames, args.grid
    R = g * g
    K = int(round(args.keep * T * R))

    existing = p15._prepare_resume(rec_path, args.resume) or {}
    n_new = n_reused = 0
    with rec_path.open("a" if args.resume else "w", encoding="utf-8", newline="\n") as f:
        for grp in groups:
            todo = {(it.example_id, a) for it in grp for a in arms if (it.example_id, a) not in existing}
            n_reused += len(grp) * len(arms) - len(todo)
            if not todo:
                continue
            todo_arms = [a for a in arms if any((it.example_id, a) in todo for it in grp)]
            built, vinfo = build_video_arms(grp, todo_arms, ckpts, abl, backend, args, device, sensor)
            for it in grp:
                for a in todo_arms:
                    if (it.example_id, a) not in todo:
                        continue
                    r = score_arm(it, a, built[a], backend, args, device, vinfo)
                    f.write(json.dumps(_jsonable(r), sort_keys=True) + "\n")
                    f.flush()
                    n_new += 1

    records = [r for r in read_records(rec_path) if r["arm"] in arms]
    records = [r for r in records if bool(r.get("eval_method") == "containment_match") == direct] or records
    rows = arm_rows(records, arms, direct)
    comps = compute_comparisons(records, comparison_pairs(ckpt_names, abl), direct, args.n_boot, args.seed)
    summary = {
        "config": {k: v for k, v in vars(args).items()},
        "backend": backend.name,
        "direct_recognition": direct,
        "scoring_protocol": None if direct else SCORING_PROTOCOL,
        "n_items": len(items),
        "n_videos": len(groups),
        "n_records": len(records),
        "n_new_records": n_new,
        "n_reused_records": n_reused,
        "k_regions": K,
        "canvas_tokens": T * R * 4,
        "arms_requested": arms,
        "ablation_checkpoint": abl,
        "checkpoints": {n: m for n, (_, m) in ckpts.items()},
        "arms": rows,
        "comparisons": comps,
        "gates": gates(comps, rows, ckpt_names, direct, device),
        "timing": {"total_s": time.perf_counter() - t_start},
    }
    (out_dir / "downstream_summary.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    write_markdown(out_dir / "downstream_summary.md", summary)
    print(f"[p2_downstream] {len(items)} items / {len(groups)} videos x {len(arms)} arms: {n_new} new, {n_reused} reused "
          f"-> {out_dir} ({summary['timing']['total_s']:.1f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
