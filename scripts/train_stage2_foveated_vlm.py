#!/usr/bin/env python
"""Stage 2: Dual-Stream Codec-Foveated LoRA VLM + ``<1 ms`` Distilled Zoom Router.

Supports both offline CPU smoke testing (``--dry-run-stub``) and real ``Qwen3-VL-4B`` GPU
training/holdout evaluation:

1. Phase 1: Cache per-item peripheral scout tokens, coarse scene keys, bitstream priors,
   query token embeddings, and frozen Pass-1 contrastive ``<|vision_end|>`` teacher attention.
2. Phase 2: Evaluate step-0 frozen base + zero-init bridge + untrained ``ZoomRouterHead`` on
   the video-disjoint holdout set (``scout_llm_ms == 0.0`` at inference).
3. Phase 3: Jointly train LoRA adapters (``q_proj, k_proj, v_proj, o_proj``), zero-init stream
   adapters, and the distilled ``ZoomRouterHead`` with hindsight masking and straight-through
   foveal gating; save tiny ``best_stage2.pt`` (LoRA + bridge only).
4. Phase 4: Reload ``best_stage2.pt`` cleanly and evaluate the trained model on holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch
import torch.nn.functional as F
from torch import (
    Tensor,
    nn,
)

from jepacodec.benchmarks.real_video import (
    letterbox_frames_with_meta,
    resize_frames_rectangular,
    uniform_frame_indices,
)
from jepacodec.oracle.taylor import (
    DEFAULT_SCORING_PROTOCOL,
    scoring_prefix_and_candidates,
)
from jepacodec.routing.long_video import (
    _normalize_valid_mask,
    upsample_scout_attention_to_regions,
)
from jepacodec.sensors.bitstream import parse_bitstream_profile
from jepacodec.stage2 import (
    DualStreamConfig,
    DualStreamFoveatedBridge,
    adaptive_token_split,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
    zoom_distillation_loss,
)

_SCRIPTS = Path(__file__).resolve().parent


def _load_script(name: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


lv = _load_script("eval_long_video_foveation")
p2f = _load_script("eval_p2_downstream")


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFF_FFFF


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, fn: Any) -> tuple[Any, float]:
    _sync(device)
    t0 = time.perf_counter()
    out = fn()
    _sync(device)
    return out, (time.perf_counter() - t0) * 1000.0


def _resample_bitstream_prior(score: Tensor, num_slots: int) -> Tensor:
    S = int(num_slots)
    if S <= 0:
        return torch.zeros(0, dtype=torch.float32)
    sf = score.detach().float().reshape(1, 1, -1)
    if sf.shape[-1] == 0:
        return torch.zeros(S, dtype=torch.float32)
    if sf.shape[-1] == S:
        return sf.reshape(S).clamp(0.0, 1.0)
    return F.interpolate(sf, size=S, mode="linear", align_corners=False).reshape(S).clamp(0.0, 1.0)


def zoom_recall_at_k(student_logits: Tensor, teacher_scores: Tensor, k: int = 8) -> float:
    s_flat = student_logits.detach().float().reshape(-1)
    t_flat = teacher_scores.detach().float().reshape(-1)
    n = int(s_flat.numel())
    if n == 0:
        return 0.0
    ke = min(int(k), n)
    s_top = set(torch.topk(s_flat, k=ke).indices.tolist())
    t_top = set(torch.topk(t_flat, k=ke).indices.tolist())
    return float(len(s_top & t_top)) / float(ke)


class StubStage2Scorer(nn.Module):
    """Differentiable CPU stub visual-language scorer with ``q/k/v/o`` linear layers for LoRA."""

    def __init__(self, dim: int, num_choices_max: int = 8, seed: int = 0) -> None:
        super().__init__()
        self.dim = int(dim)
        g = torch.Generator(device="cpu").manual_seed(stable_seed("stage2-stub-scorer", seed))
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.o_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.norm = nn.LayerNorm(self.dim)
        scale = 1.0 / math.sqrt(max(1, self.dim))
        with torch.no_grad():
            for lin in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * scale)
        self.register_buffer("choice_proj", torch.randn(num_choices_max, self.dim, generator=g) * scale)

    def forward_logits(self, vis_tokens: Tensor, query_embeds: Tensor, num_choices: int) -> Tensor:
        q = self.q_proj(query_embeds.mean(dim=0, keepdim=True).to(self.norm.weight.dtype))
        vt = vis_tokens.to(self.norm.weight.dtype)
        if vt.shape[0] == 0:
            ctx = torch.zeros_like(q)
        else:
            k = self.k_proj(vt)
            v = self.v_proj(vt)
            attn = F.softmax((q @ k.T) / math.sqrt(max(1, self.dim)), dim=-1)
            ctx = attn @ v
        h = self.norm(self.o_proj(ctx) + q)
        n_c = max(2, int(num_choices))
        if n_c <= int(self.choice_proj.shape[0]):
            w = self.choice_proj[:n_c].to(device=h.device, dtype=h.dtype)
        else:
            pad = h.new_zeros((n_c - int(self.choice_proj.shape[0]), self.dim))
            w = torch.cat([self.choice_proj.to(device=h.device, dtype=h.dtype), pad], dim=0)
        return (h @ w.T).squeeze(0).float()


class _VideoFrameLRU:
    """Bounded LRU cache for per-video ``uint8`` frames (re-decoded transparently on eviction)."""

    def __init__(self, max_videos: int = 256) -> None:
        self.max_videos = int(max_videos)
        self._data: OrderedDict[str, Tensor] = OrderedDict()
        self.evictions: int = 0
        self.hits: int = 0
        self.misses: int = 0

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, key: str) -> Tensor:
        val = self._data[key]
        self._data.move_to_end(key)
        self.hits += 1
        return val

    def __setitem__(self, key: str, value: Tensor) -> None:
        if key in self._data:
            self._data[key] = value
            self._data.move_to_end(key)
            return
        self._data[key] = value
        self.misses += 1
        if self.max_videos > 0:
            while len(self._data) > self.max_videos:
                self._data.popitem(last=False)
                self.evictions += 1

    def get(self, key: str, default: Tensor | None = None) -> Tensor | None:
        if key not in self._data:
            return default
        return self[key]

    def pop(self, key: str, default: Any = None) -> Any:
        return self._data.pop(key, default)

    def clear(self) -> None:
        self._data.clear()


def _make_lazy_ref(entry: dict[str, Any], cache_path: Path, item: Any) -> dict[str, Any]:
    return {
        "_lazy": True,
        "cache_path": cache_path,
        "item": item,
        "scout_grid_shw": tuple(int(v) for v in entry["scout_grid_shw"]),
        "num_frames": int(entry["num_frames"]),
        "scout_vit_ms": float(entry["scout_vit_ms"]),
        "query_enc_ms": float(entry.get("query_enc_ms", 0.0)),
        "duration_sec": float(entry.get("duration_sec", 0.0)),
    }


def _materialize_entry(entry: dict[str, Any]) -> dict[str, Any]:
    if entry.get("_lazy"):
        loaded = torch.load(entry["cache_path"], map_location="cpu", weights_only=False)
        loaded.pop("frames_512", None)
        return loaded
    return entry


def _cache_key(item: Any, args: argparse.Namespace) -> str:
    qmode = str(getattr(args, "query_embed_mode", "contextual"))
    payload = (
        f"{item.example_id}|{item.video_id}|{args.num_frames}|{args.scout_tpf}|"
        f"{args.grid}|{args.native_size}|{args.patch_size}|{args.model_id}|"
        f"{int(args.dry_run_stub)}|{qmode}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _encode_sparse_active(
    backend: Any,
    frames_u8: Tensor,
    mask_cpu: Tensor,
    grid: int,
    device: torch.device,
) -> tuple[Tensor, list[Tensor] | None, Tensor]:
    """Slice only active frames into ``encode_sparse`` while keeping full-video coords."""
    t_idx, r_idx = mask_cpu.nonzero(as_tuple=True)
    active_t, inv_t = torch.unique(t_idx, sorted=True, return_inverse=True)
    sub_frames = frames_u8[active_t].to(device, non_blocking=True).float().div_(255.0)
    sub_mask = torch.zeros((int(active_t.numel()), int(grid) * int(grid)), dtype=torch.bool)
    sub_mask[inv_t, r_idx] = True
    tok, ds, _ = backend.encode_sparse(sub_frames, sub_mask)
    return tok, ds, lv._coords(mask_cpu, int(grid)).to(device)


def _get_or_build_video_periph(
    item: Any,
    backend: Any,
    args: argparse.Namespace,
    device: torch.device,
    video_frames_u8: _VideoFrameLRU | dict[str, Tensor],
    video_periph_cache: dict[str, dict[str, Any]],
    *,
    predecoded: tuple[Tensor, list[float]] | None = None,
) -> dict[str, Any]:
    vid = str(item.video_id)
    if vid in video_periph_cache:
        v_hit = video_periph_cache.pop(vid)
        video_periph_cache[vid] = v_hit
        return v_hit

    g, S_px = int(args.grid), int(args.native_size)
    raw, _times = predecoded if predecoded is not None else lv.load_raw_video(item, args)
    meta_dur = (getattr(item, "metadata", None) or {}).get("duration")
    duration_sec = float(_times[-1]) if _times else float(meta_dur or 0.0)
    frames_512, meta = letterbox_frames_with_meta(raw, S_px)
    if vid not in video_frames_u8:
        video_frames_u8[vid] = (frames_512.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()
    valid_mask = meta.valid_region_mask(g, g).bool().cpu()
    scout_rect = resize_frames_rectangular(
        raw, target_tokens_per_frame=int(args.scout_tpf), patch_size=int(args.patch_size), merge_size=2
    )

    (p_tok, p_ds, p_coords, (S_c, Hc, Wc)), sv_ms = timed(
        device, lambda: backend.encode_rect(scout_rect, native_video=True)
    )
    p_tok_cpu = p_tok.detach().cpu()
    p_coords_cpu = p_coords.detach().cpu().long()
    p_ds_cpu = [d.detach().cpu() for d in p_ds] if p_ds is not None else None
    coarse_scene_keys = F.normalize(
        p_tok_cpu.float().reshape(S_c, Hc * Wc, -1).mean(dim=1), dim=-1, eps=1e-6
    )

    # Bitstream prior [S_c] in [0, 1]
    if item.synth is None and item.video_path and Path(item.video_path).is_file():
        try:
            prof = parse_bitstream_profile(item.video_path, num_bins=max(64, 2 * S_c))
            bs_prior = _resample_bitstream_prior(prof.composite_score, S_c)
        except Exception:  # noqa: BLE001
            bs_prior = torch.zeros(S_c, dtype=torch.float32)
    else:
        gg = torch.Generator(device="cpu").manual_seed(stable_seed("stage2-bs-prior", item.video_id, args.seed))
        bs_prior = torch.rand(S_c, generator=gg, dtype=torch.float32)

    v_entry: dict[str, Any] = {
        "periph_tokens": p_tok_cpu,
        "periph_coords": p_coords_cpu,
        "periph_deepstack": p_ds_cpu,
        "scout_grid_shw": (int(S_c), int(Hc), int(Wc)),
        "coarse_scene_keys": coarse_scene_keys,
        "valid_mask": valid_mask,
        "bitstream_prior": bs_prior,
        "scout_rect": scout_rect,
        "scout_vit_ms": float(sv_ms),
        "duration_sec": duration_sec,
    }
    video_periph_cache[vid] = v_entry
    while len(video_periph_cache) > 2:
        video_periph_cache.pop(next(iter(video_periph_cache)))
    return v_entry


def _ensure_video_frames_u8(
    item: Any,
    args: argparse.Namespace,
    video_frames_u8: _VideoFrameLRU | dict[str, Tensor],
) -> None:
    vid = str(item.video_id)
    if vid in video_frames_u8:
        _ = video_frames_u8[vid]
        return
    S_px = int(args.native_size)
    raw, _times = lv.load_raw_video(item, args)
    frames_512, _meta = letterbox_frames_with_meta(raw, S_px)
    video_frames_u8[vid] = (frames_512.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()


def _load_or_build_item_cache(
    item: Any,
    backend: Any,
    args: argparse.Namespace,
    device: torch.device,
    cache_dir: Path | None,
    video_frames_u8: _VideoFrameLRU | dict[str, Tensor],
    video_periph_cache: dict[str, dict[str, Any]],
    *,
    lazy: bool = False,
    predecoded: tuple[Tensor, list[float]] | None = None,
) -> dict[str, Any]:
    vid = str(item.video_id)
    cache_path = (cache_dir / f"{_cache_key(item, args)}.pt") if cache_dir is not None else None
    if cache_path is not None and cache_path.is_file():
        entry = torch.load(cache_path, map_location="cpu", weights_only=False)
        if "frames_512" in entry:
            legacy_frames = entry.pop("frames_512")
            if vid not in video_frames_u8:
                video_frames_u8[vid] = (legacy_frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()
        elif not lazy:
            _ensure_video_frames_u8(item, args, video_frames_u8)
        if lazy:
            return _make_lazy_ref(entry, cache_path, item)
        return entry

    T = int(args.num_frames)
    v_entry = _get_or_build_video_periph(
        item, backend, args, device, video_frames_u8, video_periph_cache, predecoded=predecoded
    )
    p_tok_cpu = v_entry["periph_tokens"]

    # Teacher contrastive attention [S_c, Hc, Wc] (Pass-1 LLM run ONCE during caching)
    sr = backend.run_scout(item, v_entry["scout_rect"], sink_beta=0.5, need_direct_gen=False)
    teacher_attn_shw = sr.scores_shw.detach().float().cpu()

    # Query embeddings [L_q, D] including MCQ candidate choices
    qmode = str(getattr(args, "query_embed_mode", "contextual"))
    q_text = (
        item.question
        if (item.direct or not item.choices)
        else item.question + "\n" + "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(item.choices))
    )
    D = int(p_tok_cpu.shape[-1])
    if args.dry_run_stub:
        qg = torch.Generator(device="cpu").manual_seed(
            stable_seed("stage2-q-emb", qmode, item.example_id, q_text)
        )
        L_q = max(4, min(16, len(q_text.split()) + 2))
        query_embeds = torch.randn(L_q, D, generator=qg, dtype=torch.float32)
        query_enc_ms = 0.0
    else:  # pragma: no cover - GPU + HF weights
        o = backend.b.oracle
        tok = o.processor.tokenizer
        q_ids = torch.tensor(
            [tok(q_text, add_special_tokens=False, truncation=True, max_length=256).input_ids],
            device=device,
        )
        if q_ids.shape[1] == 0:
            q_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
        if qmode == "contextual":
            def _encode_query_ctx() -> Tensor:
                with torch.no_grad(), torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    q_vmask = torch.zeros_like(q_ids, dtype=torch.bool)
                    q_pos = o.position_ids(q_ids, q_vmask)
                    q_emb_in = o.model.get_input_embeddings()(q_ids)
                    return o._hidden_states(
                        q_emb_in, torch.ones_like(q_ids), q_pos, q_vmask, None
                    )[0].detach().cpu()

            query_embeds, query_enc_ms = timed(device, _encode_query_ctx)
        else:
            with torch.no_grad():
                query_embeds = o.model.get_input_embeddings()(q_ids)[0].detach().cpu()
            query_enc_ms = 0.0

    entry: dict[str, Any] = {
        "item": item,
        "periph_tokens": v_entry["periph_tokens"],
        "periph_coords": v_entry["periph_coords"],
        "periph_deepstack": v_entry["periph_deepstack"],
        "scout_grid_shw": v_entry["scout_grid_shw"],
        "coarse_scene_keys": v_entry["coarse_scene_keys"],
        "valid_mask": v_entry["valid_mask"],
        "bitstream_prior": v_entry["bitstream_prior"],
        "query_embeds": query_embeds,
        "teacher_attn_shw": teacher_attn_shw,
        "scout_vit_ms": float(v_entry["scout_vit_ms"]),
        "query_enc_ms": float(query_enc_ms),
        "duration_sec": float(v_entry.get("duration_sec", 0.0)),
        "num_frames": T,
    }
    if cache_path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(entry, cache_path)
        if lazy:
            return _make_lazy_ref(entry, cache_path, item)
    return entry


def _make_stub_splits(args: argparse.Namespace) -> tuple[list[Any], list[Any]]:
    train_items = p2f.synthetic_mcq_items(args.max_train_examples, args.seed)
    eval_items = p2f.synthetic_mcq_items(args.max_eval_examples, args.seed + 10_000)
    # Guarantee video-disjoint IDs
    train_items = [
        replace(it, example_id=f"train:{it.example_id}", video_id=f"train:{it.video_id}")
        for it in train_items
    ]
    eval_items = [
        replace(it, example_id=f"eval:{it.example_id}", video_id=f"eval:{it.video_id}")
        for it in eval_items
    ]
    return train_items, eval_items


def _load_manifest_subset(path: str, max_examples: int) -> list[Any]:
    items = p2f.load_manifest_items(path)
    items = p2f.interleave_by_task(items)
    if max_examples > 0:
        items = items[:max_examples]
    return [it for grp in p2f.group_by_video(items) for it in grp]


def _load_multi_train_manifests(
    manifest_arg: str,
    max_per_manifest: int,
    max_total: int,
) -> list[Any]:
    paths = [p.strip() for p in manifest_arg.split(",") if p.strip()]
    if not paths:
        raise ValueError("--train-manifest contained no valid paths")
    parts = [_load_manifest_subset(p, max_per_manifest) for p in paths]
    if len(parts) == 1:
        items = parts[0]
        return items[:max_total] if max_total > 0 else items
    combined: list[Any] = []
    max_len = max((len(p) for p in parts), default=0)
    for i in range(max_len):
        for p in parts:
            if i < len(p):
                combined.append(p[i])
    if max_total > 0:
        combined = combined[:max_total]
    return [it for grp in p2f.group_by_video(combined) for it in grp]


def _parse_extra_eval_manifests(raw: str | None) -> list[tuple[str, str]]:
    if not raw:
        return []
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(
                f"--extra-eval-manifests entries must be 'name=path.jsonl', got {chunk!r}"
            )
        name, path = chunk.split("=", 1)
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(
                f"--extra-eval-manifests entries must have non-empty name and path, got {chunk!r}"
            )
        if name in seen:
            raise ValueError(f"Duplicate extra eval manifest name: {name!r}")
        seen.add(name)
        entries.append((name, path))
    return entries


def _video_grouped_shuffled_indices(entries: Sequence[dict[str, Any]], seed: int) -> list[int]:
    rng = random.Random(seed)
    by_vid: dict[str, list[int]] = {}
    for idx, entry in enumerate(entries):
        vid = str(entry["item"].video_id)
        by_vid.setdefault(vid, []).append(idx)
    vids = list(by_vid.keys())
    rng.shuffle(vids)
    out: list[int] = []
    for vid in vids:
        grp = by_vid[vid]
        rng.shuffle(grp)
        out.extend(grp)
    return out


def _extract_router_items(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ref in entries:
        e = _materialize_entry(ref)
        out.append(
            {
                "periph_tokens": e["periph_tokens"].detach().cpu(),
                "query_embeds": e["query_embeds"].detach().cpu(),
                "bitstream_prior": e["bitstream_prior"].detach().cpu().float(),
                "teacher_attn_shw": e["teacher_attn_shw"].detach().cpu().float(),
                "scout_grid_shw": tuple(int(v) for v in e["scout_grid_shw"]),
            }
        )
    return out


def _batch_router_tensors(
    items: Sequence[dict[str, Any]],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    S_c, Hc, Wc = items[0]["scout_grid_shw"]
    P = Hc * Wc
    B = len(items)
    p_b = torch.stack([it["periph_tokens"].reshape(S_c, P, -1) for it in items], dim=0).to(device)
    max_lq = max(1, max(int(it["query_embeds"].shape[0]) for it in items))
    D = int(p_b.shape[-1])
    q_dtype = items[0]["query_embeds"].dtype
    q_b = torch.zeros((B, max_lq, D), dtype=q_dtype)
    q_mask = torch.zeros((B, max_lq), dtype=torch.bool)
    for i, it in enumerate(items):
        qe = it["query_embeds"]
        lq = int(qe.shape[0])
        if lq > 0:
            q_b[i, :lq] = qe
            q_mask[i, :lq] = True
    q_b = q_b.to(device)
    q_mask = q_mask.to(device)
    bs_b = torch.stack([it["bitstream_prior"] for it in items], dim=0).to(device)
    t_b = torch.stack([it["teacher_attn_shw"] for it in items], dim=0).to(device)
    return p_b, q_b, q_mask, bs_b, t_b


def _group_router_batches(
    router_items: Sequence[dict[str, Any]],
    batch_size: int,
    *,
    rng: random.Random | None = None,
) -> list[list[int]]:
    bs = max(1, int(batch_size))
    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    for idx, it in enumerate(router_items):
        S_c, Hc, Wc = it["scout_grid_shw"]
        D = int(it["periph_tokens"].shape[-1])
        buckets.setdefault((S_c, Hc, Wc, D), []).append(idx)
    batches: list[list[int]] = []
    for key in sorted(buckets.keys()):
        idxs = list(buckets[key])
        if rng is not None:
            rng.shuffle(idxs)
        for s in range(0, len(idxs), bs):
            batches.append(idxs[s : s + bs])
    if rng is not None:
        rng.shuffle(batches)
    return batches


def _eval_router_only(
    router_items: Sequence[dict[str, Any]],
    router: nn.Module,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    if not router_items:
        return {"zoom_router_recall@8": 0.0, "zoom_loss": 0.0}
    router.eval()
    recalls: list[float] = []
    losses: list[float] = []
    batches = _group_router_batches(router_items, batch_size, rng=None)
    with torch.no_grad():
        for b_idxs in batches:
            batch = [router_items[i] for i in b_idxs]
            S_c, Hc, Wc = batch[0]["scout_grid_shw"]
            p_b, q_b, q_mask, bs_b, t_b = _batch_router_tensors(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = router(p_b, q_b, query_mask=q_mask, bitstream_prior=bs_b)
                loss = zoom_distillation_loss(logits.reshape(len(batch), S_c, Hc, Wc), t_b)
            losses.append(float(loss.detach().item()) * len(batch))
            logits_shw = logits.detach().float().reshape(len(batch), S_c, Hc, Wc)
            for j in range(len(batch)):
                recalls.append(zoom_recall_at_k(logits_shw[j], t_b[j], k=8))
    return {
        "zoom_router_recall@8": float(statistics.fmean(recalls)) if recalls else 0.0,
        "zoom_loss": float(sum(losses) / max(1, len(router_items))),
    }


def _warmup_zoom_router(
    bridge: DualStreamFoveatedBridge,
    train_router_data: Sequence[dict[str, Any]],
    eval_router_data: Sequence[dict[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    epochs = int(args.router_warmup_epochs)
    lr = float(args.router_warmup_lr)
    batch_size = max(1, int(args.router_warmup_batch_size))
    router = bridge.zoom_router
    params = [p for p in router.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    sample_batches = _group_router_batches(train_router_data, batch_size, rng=None)
    total_steps = max(1, len(sample_batches) * max(1, epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    best_score = (-1.0, -1e18)
    best_epoch = 0
    best_eval: dict[str, float] = {"zoom_router_recall@8": 0.0, "zoom_loss": 0.0}
    best_state: dict[str, Tensor] | None = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        router.train()
        rng = random.Random(int(args.seed) + 50_000 + epoch)
        batches = _group_router_batches(train_router_data, batch_size, rng=rng)
        ep_losses: list[float] = []
        for b_idxs in batches:
            batch = [train_router_data[i] for i in b_idxs]
            S_c, Hc, Wc = batch[0]["scout_grid_shw"]
            p_b, q_b, q_mask, bs_b, t_b = _batch_router_tensors(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = router(p_b, q_b, query_mask=q_mask, bitstream_prior=bs_b)
                loss = zoom_distillation_loss(logits.reshape(len(batch), S_c, Hc, Wc), t_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            ep_losses.append(float(loss.detach().item()))

        ev = _eval_router_only(eval_router_data, router, batch_size, device)
        train_loss = float(statistics.fmean(ep_losses)) if ep_losses else 0.0
        if eval_router_data:
            score = (ev["zoom_router_recall@8"], -ev["zoom_loss"])
            if score >= best_score or best_state is None:
                best_score = score
                best_epoch = epoch
                best_eval = ev
                best_state = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
        else:
            best_epoch = epoch
            best_eval = {"zoom_router_recall@8": 0.0, "zoom_loss": train_loss}
            best_state = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}

        if epochs <= 30 or epoch == 1 or epoch == epochs or epoch % 5 == 0:
            print(
                f"[router-warmup {epoch}/{epochs}] train_loss={train_loss:.4f} "
                f"eval_loss={ev['zoom_loss']:.4f} eval_r8={ev['zoom_router_recall@8']:.3f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        router.load_state_dict(best_state, strict=True)
    return {
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "best_eval_recall_at_8": float(best_eval["zoom_router_recall@8"]),
        "best_eval_zoom_loss": float(best_eval["zoom_loss"]),
        "elapsed_s": float(time.perf_counter() - t0),
    }


def _build_uniform_dense_mask(
    valid_mask: Tensor,
    total_regions: int,
    T: int,
    grid_h: int,
    grid_w: int,
) -> tuple[Tensor, dict[str, Any]]:
    """Deterministic uniform keyframe mask for iso-token ``uniform_dense_ctrl``."""
    R = int(grid_h) * int(grid_w)
    valid_2d = _normalize_valid_mask(valid_mask, int(T), R, valid_mask.device)
    target = min(int(total_regions), int(valid_2d.sum().item()))
    mask = torch.zeros((int(T), R), dtype=torch.bool, device=valid_2d.device)
    if target <= 0:
        return mask, {
            "mode": "uniform_dense_ctrl",
            "hindsight_masked": False,
            "k_bu": 0,
            "k_td": 0,
            "uniform_kf_frames": [],
            "unique_frames": 0,
        }

    v_per_frame = max(1, int(valid_2d.sum(dim=1).max().item()))
    n_kf = max(1, min(int(T), target // v_per_frame))
    kf_frames = list(dict.fromkeys(uniform_frame_indices(int(T), n_kf)))

    for t in kf_frames:
        rem = target - int(mask.sum().item())
        if rem <= 0:
            break
        avail = valid_2d[t] & ~mask[t]
        n_avail = int(avail.sum().item())
        if n_avail <= rem:
            mask[t] |= avail
        else:
            idx = avail.nonzero(as_tuple=False).flatten()[:rem]
            mask[t, idx] = True

    rem = target - int(mask.sum().item())
    if rem > 0:
        kf_set = set(kf_frames)
        cand_frames = [t for t in range(int(T)) if t not in kf_set]
        ordered_cands: list[int] = []
        if cand_frames:
            n_need = max(1, math.ceil(rem / v_per_frame))
            pick_pos = uniform_frame_indices(len(cand_frames), min(len(cand_frames), n_need))
            seen_p: set[int] = set()
            for p in pick_pos:
                if p not in seen_p:
                    seen_p.add(p)
                    ordered_cands.append(cand_frames[p])
            for i, t in enumerate(cand_frames):
                if i not in seen_p:
                    ordered_cands.append(t)
        for t in ordered_cands:
            rem = target - int(mask.sum().item())
            if rem <= 0:
                break
            avail = valid_2d[t] & ~mask[t]
            n_avail = int(avail.sum().item())
            if n_avail == 0:
                continue
            if n_avail <= rem:
                mask[t] |= avail
            else:
                idx = avail.nonzero(as_tuple=False).flatten()
                pick = torch.linspace(0, n_avail - 1, rem, device=idx.device).round().long()
                mask[t, idx[pick]] = True

    n_sel = int(mask.sum().item())
    return mask, {
        "mode": "uniform_dense_ctrl",
        "hindsight_masked": False,
        "k_bu": n_sel,
        "k_td": 0,
        "uniform_kf_frames": kf_frames,
        "unique_frames": int(mask.any(dim=1).sum().item()),
    }


def _forward_example(
    entry: dict[str, Any],
    video_frames_u8: _VideoFrameLRU | dict[str, Tensor],
    bridge: DualStreamFoveatedBridge,
    backend: Any,
    lora_root: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    *,
    training: bool,
) -> dict[str, Any]:
    item = entry["item"]
    S_c, Hc, Wc = entry["scout_grid_shw"]
    T = int(entry["num_frames"])
    g = int(args.grid)
    P = Hc * Wc

    p_tok = entry["periph_tokens"].to(device)
    p_coords = entry["periph_coords"].to(device)
    p_ds = [d.to(device) for d in entry["periph_deepstack"]] if entry["periph_deepstack"] is not None else None
    p_4d = p_tok.reshape(1, S_c, P, -1)

    q_emb = entry["query_embeds"].to(device)
    q_emb_3d = q_emb.unsqueeze(0)
    q_mask = torch.ones((1, q_emb.shape[0]), dtype=torch.bool, device=device)
    bs_prior = entry["bitstream_prior"].to(device).unsqueeze(0)
    teacher_shw = entry["teacher_attn_shw"].to(device)
    coarse_keys = entry["coarse_scene_keys"].to(device)
    valid_mask = entry["valid_mask"].to(device)

    is_uniform_ctrl = str(args.foveal_mode) == "uniform_dense_ctrl"
    total_tok = int(args.n_ctx_budget) + 4 * int(args.n_fov_regions)

    if is_uniform_ctrl:
        total_regions = max(1, total_tok // 4)
        n_ctx_override: int | None = 0
        scout_vit_ms = 0.0
        query_enc_ms = 0.0
        router_ms = 0.0
        zoom_loss = torch.zeros((), device=device, dtype=torch.float32)
        r8 = 0.0
        foveal_gates: Tensor | None = None
        mask, mask_info = _build_uniform_dense_mask(valid_mask, total_regions, T, g, g)
    else:
        scout_vit_ms = float(entry["scout_vit_ms"])
        query_enc_ms = float(entry.get("query_enc_ms", 0.0))
        if bool(getattr(args, "adaptive_ctx_budget", False)):
            duration_sec = entry.get("duration_sec")
            if duration_sec is None or float(duration_sec) <= 0.0:
                meta_d = (getattr(item, "metadata", None) or {}).get("duration")
                duration_sec = float(meta_d) if meta_d is not None else None
            n_ctx_override, n_fov_regions = adaptive_token_split(
                duration_sec,
                total_tokens=total_tok,
                long_ctx=int(args.n_ctx_budget),
            )
        else:
            n_ctx_override = None
            n_fov_regions = int(args.n_fov_regions)

        (student_logits, router_ms) = timed(
            device,
            lambda: bridge.zoom_router(p_4d, q_emb_3d, query_mask=q_mask, bitstream_prior=bs_prior)[0],
        )  # [S_c, P]
        student_shw = student_logits.reshape(S_c, Hc, Wc)
        zoom_loss = zoom_distillation_loss(student_shw.unsqueeze(0), teacher_shw.unsqueeze(0))

        mask, mask_info = bridge.select_foveal_mask(
            student_shw,
            coarse_keys,
            valid_mask,
            n_fov_regions,
            T,
            bu_frac=bridge.cfg.bu_codec_frac,
            grid_h=g,
            grid_w=g,
            hindsight_mask_prob=bridge.cfg.hindsight_mask_prob,
            training=training,
            mode=args.foveal_mode,
            content_only=True,
        )

        # Differentiable straight-through gates mapped from student_shw onto selected mask regions
        t_stride = 2 if (S_c < T and 2 * S_c >= T) else 1
        reg_logits = upsample_scout_attention_to_regions(
            student_shw, T, grid_h=g, grid_w=g, valid_mask=valid_mask, temporal_stride=t_stride,
            content_only=True,
        )
        reg_probs = F.softmax(reg_logits.reshape(-1), dim=0).view(T, g * g)
        t_idx, r_idx = mask.nonzero(as_tuple=True)
        foveal_gates = reg_probs[t_idx, r_idx]
        r8 = zoom_recall_at_k(student_shw, teacher_shw, k=8)

    mask_cpu = mask.cpu()
    vid = str(item.video_id)
    if vid not in video_frames_u8:
        _ensure_video_frames_u8(item, args, video_frames_u8)
    frames_u8 = video_frames_u8[vid]
    (fov_tok, fov_ds, fov_coords), sparse_vit_ms = timed(
        device, lambda: _encode_sparse_active(backend, frames_u8, mask_cpu, g, device)
    )

    ds_tok = bridge.assemble_dual_stream(
        p_tok,
        p_coords,
        p_ds,
        fov_tok,
        fov_coords,
        fov_ds,
        foveal_gates=foveal_gates,
        periph_grid_shw=(S_c, Hc, Wc),
        target_grid_thw=(T, 2 * g, 2 * g),
        n_ctx_override=n_ctx_override,
    )

    def _run_llm() -> tuple[Tensor, int]:
        if args.dry_run_stub:
            n_c = max(2, len(item.choices)) if not item.direct else 4
            logits_c = lora_root.forward_logits(ds_tok.tokens, q_emb, num_choices=n_c)
            tgt = int(item.answer_idx) if (not item.direct and 0 <= int(item.answer_idx) < n_c) else 0
            target = torch.tensor(tgt, device=device, dtype=torch.long)
            loss = F.cross_entropy(logits_c.unsqueeze(0), target.unsqueeze(0))
            pred = int(logits_c.argmax().item())
            return loss, int(pred == tgt)

        # Real Qwen3-VL differentiable loss
        o = backend.b.oracle
        n_vis = int(ds_tok.tokens.shape[0])
        if item.direct:
            inputs = o.build_inputs(item.question, item.answer_text, n_vis)
            labels = inputs["labels"]
            tgt_pos = (labels[0, 1:] != -100).nonzero().flatten()
            tgt_ids = labels[0, 1:][tgt_pos]
            pos_ids = o.position_ids(
                inputs["input_ids"], inputs["visual_mask"],
                coords_tyx=ds_tok.coords_tyx.to(device), tokens_per_region=1,
            )
            emb = o._embed(inputs["input_ids"], inputs["visual_mask"], ds_tok.tokens)
            hidden = o._hidden_states(emb, inputs["attention_mask"], pos_ids, inputs["visual_mask"], ds_tok.deepstack)
            logits = o._logits_at(hidden, tgt_pos)[0]
            loss = F.cross_entropy(logits, tgt_ids, reduction="mean")
            correct = int(torch.equal(logits.argmax(dim=-1), tgt_ids))
            return loss, correct

        letters, text = o._mcq_text(item.question, item.choices)
        prefix_str, candidates = scoring_prefix_and_candidates(letters, DEFAULT_SCORING_PROTOCOL)
        prompt = o._user_prompt(text, n_vis) + prefix_str
        prefix_ids, vmask = o._tokenize_prompt(prompt, n_vis)
        cand_ids = o._candidate_ids(prompt, candidates, DEFAULT_SCORING_PROTOCOL, verify_tokenization=False)
        L0 = int(prefix_ids.shape[1])
        pos_ids = o.position_ids(
            prefix_ids, vmask, coords_tyx=ds_tok.coords_tyx.to(device), tokens_per_region=1
        )
        emb = o._embed(prefix_ids, vmask, ds_tok.tokens)
        hidden = o._hidden_states(emb, torch.ones_like(prefix_ids), pos_ids, vmask, ds_tok.deepstack)
        logits = o._logits_at(hidden, torch.tensor([L0 - 1], device=device))[0, 0]
        if all(len(t) == 1 for t in cand_ids):
            c_tok_ids = torch.tensor([t[0] for t in cand_ids], device=device, dtype=torch.long)
            cand_logits = logits.index_select(0, c_tok_ids)
            tgt = int(item.answer_idx)
            loss = F.cross_entropy(cand_logits.unsqueeze(0), torch.tensor([tgt], device=device, dtype=torch.long))
            correct = int(int(cand_logits.argmax().item()) == tgt)
            return loss, correct
        gold_tok = cand_ids[int(item.answer_idx)][0]
        loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([gold_tok], device=device, dtype=torch.long))
        pred_scores = [float(logits[t[0]].item()) for t in cand_ids]
        correct = int(max(range(len(pred_scores)), key=lambda i: pred_scores[i]) == int(item.answer_idx))
        return loss, correct

    (task_loss, correct), llm_ms = timed(device, _run_llm)

    return {
        "task_loss": task_loss,
        "zoom_loss": zoom_loss,
        "correct": correct,
        "zoom_recall_at_8": r8,
        "scout_vit_ms": float(scout_vit_ms),
        "query_enc_ms": float(query_enc_ms),
        "router_ms": float(router_ms),
        "sparse_vit_ms": float(sparse_vit_ms),
        "llm_ms": float(llm_ms),
        "scout_llm_ms": 0.0,
        "wall_clock_ms": float(scout_vit_ms) + float(query_enc_ms) + float(router_ms) + float(sparse_vit_ms) + float(llm_ms),
        "total_tokens": int(ds_tok.tokens.shape[0]),
        "n_periph": int(ds_tok.n_periph),
        "n_foveal": int(ds_tok.n_foveal),
        "mask_info": mask_info,
    }


def _evaluate_split(
    entries: Sequence[dict[str, Any]],
    video_frames_u8: _VideoFrameLRU | dict[str, Tensor],
    bridge: DualStreamFoveatedBridge,
    backend: Any,
    lora_root: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    *,
    records_out: Path | None = None,
) -> dict[str, Any]:
    bridge.eval()
    lora_root.eval()
    rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    by_dg: dict[str, list[float]] = {}
    by_ds: dict[str, list[float]] = {}
    with torch.no_grad():
        for ref in entries:
            entry = _materialize_entry(ref)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = _forward_example(
                    entry, video_frames_u8, bridge, backend, lora_root, args, device, training=False
                )
            rows.append(out)
            it = entry["item"]
            ds_name = str(getattr(it, "dataset", "") or "")
            if ds_name:
                by_ds.setdefault(ds_name, []).append(float(out["correct"]))
            dg = (it.metadata or {}).get("duration_group") if getattr(it, "metadata", None) else None
            if dg is not None:
                by_dg.setdefault(str(dg), []).append(float(out["correct"]))
            if records_out is not None:
                records.append(
                    {
                        "example_id": str(it.example_id),
                        "video_id": str(it.video_id),
                        "dataset": ds_name,
                        "task": str(it.task),
                        "duration_group": dg,
                        "correct": int(out["correct"]),
                        "zoom_recall_at_8": float(out["zoom_recall_at_8"]),
                        "scout_vit_ms": float(out["scout_vit_ms"]),
                        "query_enc_ms": float(out["query_enc_ms"]),
                        "router_ms": float(out["router_ms"]),
                        "sparse_vit_ms": float(out["sparse_vit_ms"]),
                        "llm_ms": float(out["llm_ms"]),
                        "scout_llm_ms": float(out["scout_llm_ms"]),
                        "wall_clock_ms": float(out["wall_clock_ms"]),
                        "total_tokens": int(out["total_tokens"]),
                        "n_periph": int(out["n_periph"]),
                        "n_foveal": int(out["n_foveal"]),
                    }
                )

    if records_out is not None:
        records_out.parent.mkdir(parents=True, exist_ok=True)
        with records_out.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def med(key: str) -> float:
        vals = [float(r[key]) for r in rows]
        return float(statistics.median(vals)) if vals else 0.0

    def mean(key: str) -> float:
        vals = [float(r[key]) for r in rows]
        return float(statistics.fmean(vals)) if vals else 0.0

    res: dict[str, Any] = {
        "n_eval": len(rows),
        "accuracy": mean("correct"),
        "zoom_router_recall@8": mean("zoom_recall_at_8"),
        "task_loss": float(statistics.fmean(float(r["task_loss"].item()) for r in rows)) if rows else 0.0,
        "zoom_loss": float(statistics.fmean(float(r["zoom_loss"].item()) for r in rows)) if rows else 0.0,
        "scout_vit_ms": med("scout_vit_ms"),
        "query_enc_ms": med("query_enc_ms"),
        "router_ms": med("router_ms"),
        "sparse_vit_ms": med("sparse_vit_ms"),
        "llm_ms": med("llm_ms"),
        "scout_llm_ms": 0.0,
        "wall_clock_ms": med("wall_clock_ms"),
        "mean_total_tokens": mean("total_tokens"),
    }
    if by_dg:
        res["per_duration_group"] = {k: float(statistics.fmean(v)) for k, v in sorted(by_dg.items())}
    if by_ds:
        res["per_dataset"] = {k: float(statistics.fmean(v)) for k, v in sorted(by_ds.items())}
    return res


def _build_backend_and_lora_root(args: argparse.Namespace, device: torch.device) -> tuple[Any, nn.Module, int]:
    if args.dry_run_stub:
        ns = SimpleNamespace(
            grid=int(args.grid),
            native_size=int(args.native_size),
            patch_size=int(args.patch_size),
            stub_dim=int(args.stub_dim),
            seed=int(args.seed),
            model_id=str(args.model_id),
        )
        backend = lv.StubLongVideoBackend(ns, device)
        lora_root: nn.Module = StubStage2Scorer(dim=int(args.stub_dim), seed=int(args.seed)).to(device)
        return backend, lora_root, int(args.stub_dim)

    ns = SimpleNamespace(
        grid=int(args.grid),
        native_size=int(args.native_size),
        patch_size=int(args.patch_size),
        model_id=str(args.model_id),
        periph_chunk=32,
        attn_layers=None,
    )
    backend = lv.QwenLongVideoBackend(ns, device)  # pragma: no cover
    lm = backend.b.oracle.model.model.language_model  # pragma: no cover
    hidden_dim = int(backend.b.oracle.hidden_size)  # pragma: no cover
    return backend, lm, hidden_dim  # pragma: no cover


def _format_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"| {label} | {m['n_eval']} | {m['accuracy']:.3f} | {m['zoom_router_recall@8']:.3f} | "
        f"{m['mean_total_tokens']:.1f} | {m['scout_vit_ms']:.2f} | {m.get('query_enc_ms', 0.0):.2f} | "
        f"{m['router_ms']:.2f} | {m['scout_llm_ms']:.1f} | {m['sparse_vit_ms']:.2f} | "
        f"{m['llm_ms']:.2f} | {m['wall_clock_ms']:.2f} |"
    )


def _format_summary_md(summary: dict[str, Any]) -> str:
    cfg = summary["config"]
    lines = [
        "# Stage 2 Dual-Stream Codec-Foveated LoRA VLM Summary",
        "",
        f"- dry_run_stub: `{cfg['dry_run_stub']}`",
        f"- foveal_mode: `{cfg['foveal_mode']}`",
        f"- query_embed_mode: `{cfg.get('query_embed_mode', 'input')}`",
        f"- adaptive_ctx_budget: `{cfg.get('adaptive_ctx_budget', False)}`",
        f"- router_phase3_lr_scale: `{cfg.get('router_phase3_lr_scale', 'n/a')}`",
        f"- checkpoint_bytes: `{summary['checkpoint_bytes']}`",
    ]
    if summary.get("eval_only"):
        lines.append("- eval_only: `True`")
    if "router_warmup" in summary and summary["router_warmup"] is not None:
        rw = summary["router_warmup"]
        lines.append(
            f"- router_warmup: epochs=`{rw['epochs']}` best_epoch=`{rw['best_epoch']}` "
            f"best_eval_r8=`{rw['best_eval_recall_at_8']:.3f}`"
        )
    lines += [
        "",
        "| Model | N | Acc | Zoom R@8 | Tokens | scout_vit ms | q_enc ms | router ms | scout_llm ms | sparse_vit ms | llm ms | wall ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if summary.get("dual_stream_step0") is not None:
        lines.append(_format_row("dual_stream_step0", summary["dual_stream_step0"]))
    if summary.get("dual_stream_router_warmed") is not None:
        lines.append(_format_row("dual_stream_router_warmed", summary["dual_stream_router_warmed"]))
    if summary.get("dual_stream_trained") is not None:
        lines.append(_format_row("dual_stream_trained", summary["dual_stream_trained"]))
    for name, m in sorted((summary.get("extra_eval_step0") or {}).items()):
        lines.append(_format_row(f"extra:{name} (step0)", m))
    for name, m in sorted((summary.get("extra_eval_router_warmed") or {}).items()):
        lines.append(_format_row(f"extra:{name} (router_warmed)", m))
    for name, m in sorted((summary.get("extra_eval_trained") or {}).items()):
        lines.append(_format_row(f"extra:{name} (trained)", m))
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-manifest", type=str, default=None)
    ap.add_argument("--max-per-train-manifest", type=int, default=0)
    ap.add_argument("--eval-manifest", type=str, default=None)
    ap.add_argument("--extra-eval-manifests", type=str, default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--cache-dir", type=str, default=None)
    ap.add_argument("--max-ram-videos", type=int, default=256)
    ap.add_argument("--lazy-item-cache", action="store_true")
    ap.add_argument("--no-lazy-item-cache", action="store_true")
    ap.add_argument("--decode-workers", type=int, default=4)
    ap.add_argument("--router-warmup-epochs", type=int, default=15)
    ap.add_argument("--router-warmup-lr", type=float, default=2e-3)
    ap.add_argument("--router-warmup-batch-size", type=int, default=32)
    ap.add_argument("--router-phase3-lr-scale", type=float, default=None)
    ap.add_argument("--query-embed-mode", type=str, choices=("contextual", "input"), default="contextual")
    ap.add_argument("--adaptive-ctx-budget", action="store_true")
    ap.add_argument("--select-on-combined-eval", action="store_true")
    ap.add_argument("--num-frames", type=int, default=64)
    ap.add_argument("--scout-tpf", type=int, default=12)
    ap.add_argument("--n-ctx-budget", type=int, default=256)
    ap.add_argument("--n-fov-regions", type=int, default=192)
    ap.add_argument(
        "--foveal-mode",
        type=str,
        choices=("sparse_foveal", "unified_kf", "uniform_dense_ctrl"),
        default="sparse_foveal",
    )
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--lr-bridge", type=float, default=1e-3)
    ap.add_argument("--lambda-zoom", type=float, default=1.0)
    ap.add_argument("--hindsight-mask-prob", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-train-examples", type=int, default=200)
    ap.add_argument("--max-eval-examples", type=int, default=100)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--native-size", type=int, default=512)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--stub-dim", type=int, default=64)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dry-run-stub", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.eval_only:
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required when --eval-only is set")
        ckpt_in = Path(args.checkpoint)
        if not ckpt_in.is_file():
            raise SystemExit(f"--checkpoint not found: {ckpt_in}")
        if not args.dry_run_stub and not args.eval_manifest and not args.extra_eval_manifests:
            raise SystemExit("--eval-manifest or --extra-eval-manifests is required with --eval-only")
    elif not args.dry_run_stub and not args.train_manifest:
        raise SystemExit("--train-manifest is required unless --dry-run-stub is set")

    torch.manual_seed(int(args.seed))
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.dry_run_stub and args.device is None:
        device = torch.device("cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    extra_eval_specs = _parse_extra_eval_manifests(args.extra_eval_manifests)
    extra_eval_items_map: dict[str, list[Any]] = {
        name: _load_manifest_subset(path, int(args.max_eval_examples)) for name, path in extra_eval_specs
    }

    if args.eval_only:
        train_items: list[Any] = []
        if args.eval_manifest:
            eval_items = _load_manifest_subset(args.eval_manifest, int(args.max_eval_examples))
        elif args.extra_eval_manifests:
            eval_items = []
        else:
            _, eval_items = _make_stub_splits(args)
    elif args.dry_run_stub and not args.train_manifest:
        train_items, eval_items = _make_stub_splits(args)
    else:
        train_items = _load_multi_train_manifests(
            args.train_manifest, int(args.max_per_train_manifest), int(args.max_train_examples)
        )
        if args.eval_manifest:
            eval_items = _load_manifest_subset(args.eval_manifest, int(args.max_eval_examples))
        elif args.dry_run_stub:
            _, eval_items = _make_stub_splits(args)
        else:
            eval_items = train_items[: min(len(train_items), int(args.max_eval_examples))]

    all_eval_vids = {it.video_id for it in eval_items}
    for grp_items in extra_eval_items_map.values():
        all_eval_vids.update(it.video_id for it in grp_items)

    if train_items and all_eval_vids and (args.train_manifest or args.extra_eval_manifests):
        overlap = {it.video_id for it in train_items} & all_eval_vids
        if overlap:
            before = len(train_items)
            train_items = [it for it in train_items if it.video_id not in all_eval_vids]
            print(
                f"[stage2] WARNING: dropped {before - len(train_items)} train item(s) across "
                f"{len(overlap)} overlapping video_id(s) to enforce strict video-disjoint holdout.",
                flush=True,
            )
            if not train_items:
                raise ValueError(
                    "No training items remain after dropping video_ids overlapping with eval manifest(s)."
                )

    total_items = len(train_items) + len(eval_items) + sum(len(v) for v in extra_eval_items_map.values())
    if args.no_lazy_item_cache:
        lazy_mode = False
    elif args.lazy_item_cache:
        if cache_dir is None:
            print(
                "[stage2] WARNING: --lazy-item-cache ignored because --cache-dir is not set.",
                flush=True,
            )
            lazy_mode = False
        else:
            lazy_mode = True
    else:
        lazy_mode = cache_dir is not None and total_items > 400
    if lazy_mode:
        print(f"[stage2] lazy_item_cache=True (total_items={total_items}, cache_dir={cache_dir})", flush=True)

    backend, lora_root, hidden_dim = _build_backend_and_lora_root(args, device)

    # Phase 1: Feature & teacher contrastive attention caching (bounded per-video uint8 LRU)
    video_frames_u8 = _VideoFrameLRU(max_videos=int(args.max_ram_videos))
    video_periph_cache: dict[str, dict[str, Any]] = {}
    prefetch_window = 8
    decode_workers = max(1, int(args.decode_workers))

    def _cache_split(split: str, items: Sequence[Any]) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        n = len(items)
        if n == 0:
            return []
        out: list[dict[str, Any]] = []
        use_prefetch = decode_workers > 1 and not args.dry_run_stub

        if not use_prefetch:
            for i, it in enumerate(items, 1):
                out.append(
                    _load_or_build_item_cache(
                        it, backend, args, device, cache_dir, video_frames_u8, video_periph_cache, lazy=lazy_mode
                    )
                )
                if i % 25 == 0 or i == n:
                    print(f"[cache {split}] {i}/{n} items ({time.perf_counter() - t0:.1f}s)", flush=True)
            return out

        # Collect unique upcoming uncached videos in first-seen order
        uncached_vids: list[tuple[str, Any]] = []
        seen_pf: set[str] = set()
        for it in items:
            vid = str(it.video_id)
            if vid in seen_pf or vid in video_periph_cache:
                continue
            cp = (cache_dir / f"{_cache_key(it, args)}.pt") if cache_dir is not None else None
            if cp is not None and cp.is_file():
                continue
            seen_pf.add(vid)
            uncached_vids.append((vid, it))

        next_pf = 0
        inflight: dict[str, Future[tuple[Tensor, list[float]]]] = {}

        with ThreadPoolExecutor(max_workers=decode_workers) as pool:
            def _refill() -> None:
                nonlocal next_pf
                while next_pf < len(uncached_vids) and len(inflight) < prefetch_window:
                    pvid, pitem = uncached_vids[next_pf]
                    next_pf += 1
                    if pvid not in video_periph_cache and pvid not in inflight:
                        inflight[pvid] = pool.submit(lv.load_raw_video, pitem, args)

            _refill()
            for i, it in enumerate(items, 1):
                vid = str(it.video_id)
                predecoded: tuple[Tensor, list[float]] | None = None
                cp = (cache_dir / f"{_cache_key(it, args)}.pt") if cache_dir is not None else None
                need_build = (cp is None or not cp.is_file()) and vid not in video_periph_cache
                if need_build and vid in inflight:
                    predecoded = inflight.pop(vid).result()
                    _refill()
                out.append(
                    _load_or_build_item_cache(
                        it,
                        backend,
                        args,
                        device,
                        cache_dir,
                        video_frames_u8,
                        video_periph_cache,
                        lazy=lazy_mode,
                        predecoded=predecoded,
                    )
                )
                if i % 25 == 0 or i == n:
                    print(f"[cache {split}] {i}/{n} items ({time.perf_counter() - t0:.1f}s)", flush=True)
        return out

    train_cache = _cache_split("train", train_items) if not args.eval_only else []
    eval_cache = _cache_split("eval", eval_items)
    extra_eval_caches: dict[str, list[dict[str, Any]]] = {
        name: _cache_split(f"extra:{name}", items) for name, items in extra_eval_items_map.items()
    }
    video_periph_cache.clear()

    if args.eval_only:
        ckpt_in = Path(args.checkpoint)
        saved = torch.load(ckpt_in, map_location="cpu", weights_only=False)
        ckpt_mode = saved["config"].get("foveal_mode")
        if ckpt_mode:
            args.foveal_mode = str(ckpt_mode)
        if "adaptive_ctx_budget" in saved["config"]:
            args.adaptive_ctx_budget = bool(saved["config"]["adaptive_ctx_budget"])
        ds_cfg = DualStreamConfig(**saved["config"]["dual_stream"])
        bridge = DualStreamFoveatedBridge(ds_cfg).to(device)
        inject_lora(
            lora_root,
            target_names=("q_proj", "k_proj", "v_proj", "o_proj"),
            r=int(saved["config"]["lora_r"]),
            alpha=float(saved["config"]["lora_alpha"]),
            dropout=float(saved["config"]["lora_dropout"]),
        )
        load_lora_state_dict(lora_root, saved["lora_state_dict"])
        bridge.load_state_dict(saved["bridge_state_dict"], strict=True)
        trained_metrics = (
            _evaluate_split(
                eval_cache,
                video_frames_u8,
                bridge,
                backend,
                lora_root,
                args,
                device,
                records_out=out_dir / "eval_records_trained.jsonl",
            )
            if eval_cache
            else None
        )
        extra_eval_trained = {
            name: _evaluate_split(
                ecache,
                video_frames_u8,
                bridge,
                backend,
                lora_root,
                args,
                device,
                records_out=out_dir / f"eval_records_{name}_trained.jsonl",
            )
            for name, ecache in extra_eval_caches.items()
        }
        ckpt_bytes = int(ckpt_in.stat().st_size)
        summary: dict[str, Any] = {
            "eval_only": True,
            "checkpoint_path": str(ckpt_in),
            "dual_stream_trained": trained_metrics,
            "extra_eval_trained": extra_eval_trained,
            "config": saved["config"],
            "best_metric": saved.get("best_metric"),
            "checkpoint_bytes": ckpt_bytes,
            "scout_llm_ms": 0.0,
            "optimizer_steps": 0,
            "n_train": 0,
            "n_eval": len(eval_cache),
        }
        (out_dir / "stage2_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        md = _format_summary_md(summary)
        (out_dir / "stage2_summary.md").write_text(md, encoding="utf-8")
        print(md, flush=True)
        return

    router_dim = min(256, max(16, hidden_dim)) if args.dry_run_stub else 256
    router_heads = 4 if router_dim % 4 == 0 else 1
    ds_cfg = DualStreamConfig(
        hidden_dim=hidden_dim,
        router_dim=router_dim,
        router_heads=router_heads,
        router_layers=2,
        n_ctx_budget=int(args.n_ctx_budget),
        n_fov_regions=int(args.n_fov_regions),
        bu_codec_frac=0.35,
        hindsight_mask_prob=float(args.hindsight_mask_prob),
    )
    bridge = DualStreamFoveatedBridge(ds_cfg).to(device)

    # Phase 2: Step-0 frozen baseline evaluation on holdout (+ extra eval sets)
    step0_metrics = _evaluate_split(
        eval_cache,
        video_frames_u8,
        bridge,
        backend,
        lora_root,
        args,
        device,
        records_out=out_dir / "eval_records_step0.jsonl",
    )
    extra_eval_step0 = {
        name: _evaluate_split(
            ecache,
            video_frames_u8,
            bridge,
            backend,
            lora_root,
            args,
            device,
            records_out=out_dir / f"eval_records_{name}_step0.jsonl",
        )
        for name, ecache in extra_eval_caches.items()
    }

    # Phase 2.5: Fast ZoomRouterHead warm-up pre-training (before LoRA)
    is_uniform_ctrl = str(args.foveal_mode) == "uniform_dense_ctrl"
    router_warmup_stats: dict[str, Any] | None = None
    router_warmed_metrics: dict[str, Any] | None = None
    extra_eval_router_warmed: dict[str, dict[str, Any]] = {}
    if int(args.router_warmup_epochs) > 0 and train_cache and not is_uniform_ctrl:
        print(
            f"[stage2] Phase 2.5: ZoomRouterHead warm-up ({int(args.router_warmup_epochs)} epochs, "
            f"lr={float(args.router_warmup_lr)}, bs={int(args.router_warmup_batch_size)})",
            flush=True,
        )
        train_router_data = _extract_router_items(train_cache)
        eval_router_data = _extract_router_items(eval_cache)
        router_warmup_stats = _warmup_zoom_router(
            bridge, train_router_data, eval_router_data, args, device
        )
        del train_router_data, eval_router_data
        router_warmed_metrics = _evaluate_split(
            eval_cache,
            video_frames_u8,
            bridge,
            backend,
            lora_root,
            args,
            device,
            records_out=out_dir / "eval_records_router_warmed.jsonl",
        )
        extra_eval_router_warmed = {
            name: _evaluate_split(
                ecache,
                video_frames_u8,
                bridge,
                backend,
                lora_root,
                args,
                device,
                records_out=out_dir / f"eval_records_{name}_router_warmed.jsonl",
            )
            for name, ecache in extra_eval_caches.items()
        }
        print(
            f"[router-warmup done] best_epoch={router_warmup_stats['best_epoch']} "
            f"eval_acc={router_warmed_metrics['accuracy']:.3f} "
            f"eval_r8={router_warmed_metrics['zoom_router_recall@8']:.3f}",
            flush=True,
        )

    # Phase 3: Joint LoRA + Bridge + Distilled ZoomRouter training
    if is_uniform_ctrl:
        eff_router_lr_scale = 0.0
    elif args.router_phase3_lr_scale is None:
        eff_router_lr_scale = 0.0 if int(args.router_warmup_epochs) > 0 else 1.0
    else:
        eff_router_lr_scale = float(args.router_phase3_lr_scale)

    if is_uniform_ctrl:
        for p in bridge.periph_adapter.parameters():
            p.requires_grad_(False)
    if eff_router_lr_scale <= 0.0:
        for p in bridge.zoom_router.parameters():
            p.requires_grad_(False)

    replaced_modules = inject_lora(
        lora_root,
        target_names=("q_proj", "k_proj", "v_proj", "o_proj"),
        r=int(args.lora_r),
        alpha=float(args.lora_alpha),
        dropout=float(args.lora_dropout),
    )
    lora_params = [p for p in lora_root.parameters() if p.requires_grad]
    adapter_params = [
        p
        for m in (bridge.periph_adapter, bridge.foveal_adapter)
        for p in m.parameters()
        if p.requires_grad
    ]
    router_params = (
        [p for p in bridge.zoom_router.parameters() if p.requires_grad]
        if eff_router_lr_scale > 0.0
        else []
    )
    trainable_params = lora_params + adapter_params + router_params

    gc_enabled = False
    prev_model_use_cache: bool | None = None
    prev_lm_use_cache: bool | None = None
    hf_model: Any = None
    if not args.dry_run_stub and device.type == "cuda":  # pragma: no cover - GPU + HF weights
        hf_model = backend.b.oracle.model
        if getattr(hf_model, "config", None) is not None and hasattr(hf_model.config, "use_cache"):
            prev_model_use_cache = bool(hf_model.config.use_cache)
            hf_model.config.use_cache = False
        if getattr(lora_root, "config", None) is not None and hasattr(lora_root.config, "use_cache"):
            prev_lm_use_cache = bool(lora_root.config.use_cache)
            lora_root.config.use_cache = False
        if hasattr(lora_root, "gradient_checkpointing_enable"):
            try:
                lora_root.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                lora_root.gradient_checkpointing_enable()
            gc_enabled = True
        elif hasattr(hf_model, "gradient_checkpointing_enable"):
            try:
                hf_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                hf_model.gradient_checkpointing_enable()
            gc_enabled = True
        if gc_enabled and hasattr(hf_model, "enable_input_require_grads"):
            hf_model.enable_input_require_grads()

    param_groups: list[dict[str, Any]] = [
        {"params": lora_params, "lr": float(args.lr_lora), "weight_decay": 0.01},
        {"params": adapter_params, "lr": float(args.lr_bridge), "weight_decay": 0.01},
    ]
    if router_params:
        param_groups.append(
            {
                "params": router_params,
                "lr": float(args.lr_bridge) * eff_router_lr_scale,
                "weight_decay": 0.01,
            }
        )
    optimizer = torch.optim.AdamW(param_groups)
    grad_accum = max(1, int(args.grad_accum))
    steps_per_epoch = max(1, math.ceil(len(train_cache) / grad_accum))
    total_planned_steps = max(1, steps_per_epoch * max(1, int(args.epochs)))
    if int(args.max_steps) > 0:
        total_planned_steps = min(total_planned_steps, int(args.max_steps))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_planned_steps)

    log_path = out_dir / "train_log.jsonl"
    ckpt_path = out_dir / "best_stage2.pt"
    best_score = (-1.0, -1.0)
    opt_step = 0
    stop_early = False

    def _save_ckpt(
        epoch: int,
        metrics: dict[str, Any],
        *,
        sel_acc: float | None = None,
        extra_val_accs: dict[str, float] | None = None,
    ) -> None:
        best_metric: dict[str, Any] = {
            "epoch": int(epoch),
            "val_acc": float(metrics["accuracy"]),
            "val_zoom_recall_at_8": float(metrics["zoom_router_recall@8"]),
        }
        if sel_acc is not None:
            best_metric["val_sel_acc"] = float(sel_acc)
        if extra_val_accs:
            best_metric["extra_val_acc"] = {k: float(v) for k, v in extra_val_accs.items()}
        ckpt = {
            "lora_state_dict": lora_state_dict(lora_root),
            "bridge_state_dict": {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()},
            "config": {
                "dual_stream": asdict(ds_cfg),
                "lora_r": int(args.lora_r),
                "lora_alpha": float(args.lora_alpha),
                "lora_dropout": float(args.lora_dropout),
                "foveal_mode": str(args.foveal_mode),
                "query_embed_mode": str(args.query_embed_mode),
                "adaptive_ctx_budget": bool(args.adaptive_ctx_budget),
                "router_phase3_lr_scale": float(eff_router_lr_scale),
                "num_frames": int(args.num_frames),
                "scout_tpf": int(args.scout_tpf),
                "grid": int(args.grid),
                "native_size": int(args.native_size),
                "patch_size": int(args.patch_size),
                "model_id": str(args.model_id),
                "dry_run_stub": bool(args.dry_run_stub),
                "stub_dim": int(args.stub_dim),
                "replaced_modules": replaced_modules,
            },
            "best_metric": best_metric,
        }
        torch.save(ckpt, ckpt_path)

    try:
        with log_path.open("w", encoding="utf-8", newline="\n") as log_fh:
            for epoch in range(1, int(args.epochs) + 1):
                if stop_early:
                    break
                bridge.train()
                if is_uniform_ctrl:
                    bridge.periph_adapter.eval()
                if eff_router_lr_scale <= 0.0:
                    bridge.zoom_router.eval()
                lora_root.train()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

                train_indices = _video_grouped_shuffled_indices(train_cache, int(args.seed) + epoch)
                epoch_losses: list[float] = []

                for step_idx, cache_idx in enumerate(train_indices):
                    entry = _materialize_entry(train_cache[cache_idx])
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out = _forward_example(
                            entry, video_frames_u8, bridge, backend, lora_root, args, device, training=True
                        )
                        if eff_router_lr_scale <= 0.0:
                            loss = out["task_loss"]
                        else:
                            loss = out["task_loss"] + float(args.lambda_zoom) * out["zoom_loss"]
                    epoch_losses.append(float(loss.detach().item()))
                    (loss / grad_accum).backward()
                    accum_count += 1

                    is_last = step_idx == len(train_indices) - 1
                    if accum_count >= grad_accum or is_last:
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        opt_step += 1
                        accum_count = 0

                        log_row = {
                            "epoch": epoch,
                            "step": opt_step,
                            "loss": float(loss.detach().item()),
                            "task_loss": float(out["task_loss"].detach().item()),
                            "zoom_loss": float(out["zoom_loss"].detach().item()),
                            "zoom_recall_at_8": float(out["zoom_recall_at_8"]),
                            "correct": int(out["correct"]),
                            "lr_lora": float(optimizer.param_groups[0]["lr"]),
                            "lr_bridge": float(optimizer.param_groups[1]["lr"]),
                            "lr_router": float(optimizer.param_groups[2]["lr"]) if router_params else 0.0,
                        }
                        log_fh.write(json.dumps(log_row) + "\n")
                        log_fh.flush()
                        if opt_step % 25 == 0:
                            print(
                                f"[step {opt_step}] epoch={epoch}/{int(args.epochs)} loss={log_row['loss']:.4f} "
                                f"r8={log_row['zoom_recall_at_8']:.3f}",
                                flush=True,
                            )

                        if int(args.max_steps) > 0 and opt_step >= int(args.max_steps):
                            stop_early = True
                            break

                val_metrics = _evaluate_split(
                    eval_cache, video_frames_u8, bridge, backend, lora_root, args, device
                )
                sel_acc = float(val_metrics["accuracy"])
                extra_val_accs: dict[str, float] = {}
                extra_val_log = ""
                if bool(args.select_on_combined_eval) and extra_eval_caches:
                    for ename, ecache in extra_eval_caches.items():
                        em = _evaluate_split(
                            ecache, video_frames_u8, bridge, backend, lora_root, args, device
                        )
                        extra_val_accs[ename] = float(em["accuracy"])
                    sel_acc = float(statistics.fmean([sel_acc, *extra_val_accs.values()]))
                    extra_val_log = (
                        " "
                        + " ".join(f"{k}={v:.3f}" for k, v in sorted(extra_val_accs.items()))
                        + f" sel_acc={sel_acc:.3f}"
                    )
                mean_train_loss = float(statistics.fmean(epoch_losses)) if epoch_losses else 0.0
                print(
                    f"[epoch {epoch}/{int(args.epochs)}] step={opt_step} val_acc={val_metrics['accuracy']:.3f}"
                    f"{extra_val_log} val_r8={val_metrics['zoom_router_recall@8']:.3f} "
                    f"train_loss={mean_train_loss:.4f}",
                    flush=True,
                )
                score = (sel_acc, float(val_metrics["zoom_router_recall@8"]))
                if score >= best_score or not ckpt_path.exists():
                    best_score = score
                    _save_ckpt(epoch, val_metrics, sel_acc=sel_acc, extra_val_accs=extra_val_accs)
    finally:
        if gc_enabled:  # pragma: no cover - GPU + HF weights
            if hasattr(lora_root, "gradient_checkpointing_disable"):
                lora_root.gradient_checkpointing_disable()
            elif hf_model is not None and hasattr(hf_model, "gradient_checkpointing_disable"):
                hf_model.gradient_checkpointing_disable()
        if prev_model_use_cache is not None and hf_model is not None:  # pragma: no cover
            hf_model.config.use_cache = prev_model_use_cache
        if prev_lm_use_cache is not None:  # pragma: no cover
            lora_root.config.use_cache = prev_lm_use_cache

    if not ckpt_path.exists():
        _save_ckpt(0, step0_metrics)

    # Phase 4: Reload best_stage2.pt cleanly & run holdout eval (+ extra eval sets)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_lora_state_dict(lora_root, saved["lora_state_dict"])
    bridge.load_state_dict(saved["bridge_state_dict"], strict=True)
    trained_metrics = _evaluate_split(
        eval_cache,
        video_frames_u8,
        bridge,
        backend,
        lora_root,
        args,
        device,
        records_out=out_dir / "eval_records_trained.jsonl",
    )
    extra_eval_trained = {
        name: _evaluate_split(
            ecache,
            video_frames_u8,
            bridge,
            backend,
            lora_root,
            args,
            device,
            records_out=out_dir / f"eval_records_{name}_trained.jsonl",
        )
        for name, ecache in extra_eval_caches.items()
    }

    ckpt_bytes = int(ckpt_path.stat().st_size)
    summary: dict[str, Any] = {
        "dual_stream_step0": step0_metrics,
        "dual_stream_trained": trained_metrics,
        "extra_eval_step0": extra_eval_step0,
        "extra_eval_trained": extra_eval_trained,
        "config": saved["config"],
        "best_metric": saved["best_metric"],
        "checkpoint_bytes": ckpt_bytes,
        "scout_llm_ms": 0.0,
        "optimizer_steps": opt_step,
        "n_train": len(train_cache),
        "n_eval": len(eval_cache),
    }
    if router_warmed_metrics is not None:
        summary["dual_stream_router_warmed"] = router_warmed_metrics
        summary["extra_eval_router_warmed"] = extra_eval_router_warmed
    if router_warmup_stats is not None:
        summary["router_warmup"] = router_warmup_stats
    (out_dir / "stage2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = _format_summary_md(summary)
    (out_dir / "stage2_summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
