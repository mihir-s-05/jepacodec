#!/usr/bin/env python
"""Phase 2 / Phases C-E: train + audit the predictive foveated codec models.

Trains the five Phase 2 codec models on the sharded BF16 feature cache written by
``scripts/build_p2_feature_cache.py`` and audits every finished model:

==========  ========================================  ===========================================
name        model                                      training
==========  ========================================  ===========================================
``p``       :class:`PeripheralPriorCodec`              ``min(400, --steps)`` steps
``c``       :class:`LastObsCopyCodec`                  none: the trained ``P`` prior (frozen copy)
``w``       :class:`MotionAlignedCopyCodec`            none: the trained ``P`` prior (frozen copy)
``m``       :class:`MemorylessSpatialCodec`            ``--steps`` (``match_blocks`` auto-matched to R)
``r_raw``   :class:`PredictiveFoveatedCodec` (raw)      ``--steps`` with the R curriculum
``r_innov`` :class:`PredictiveFoveatedCodec` (innov.)   ``--steps`` with the R curriculum
==========  ========================================  ===========================================

``C`` and ``W`` share the EXACT trained ``P`` prior (apples-to-apples unaligned vs motion-aligned
copy); ``M`` and ``R`` are warm-started from ``P``'s adapter / norm / stream heads
(``--no-init-from-p`` disables it).

Training: BF16 autocast forward on CUDA, FP32 :class:`CodecLoss` + AdamW (decay on matrices only),
linear warmup + cosine decay, grad-norm clip.  ``R`` curriculum: first 15% of the steps a
peripheral-prior + observation-repair warmup (``zero_history`` + ``tbptt_steps=1``), next 25% a
short closed-loop rollout (``--tbptt-steps``), final 60% the full rollout (``2 x --tbptt-steps``)
with synthetic scene cuts spliced into ``--cut-inject-prob`` (10%) of the clips.
``best.pt`` = lowest val ``overall_valid_unobserved`` NMSE (tie-break ``0.6 missing + 0.4
observed``); ``last.pt`` = final weights.

Audit (``train_summary.json`` / ``train_summary.md``):

1. Stratified val metrics (:data:`EVAL_CATEGORIES`; NMSE / rel-L2 / cosine, all streams + final
   stream + mean DeepStack).
2. Gate A anti-collapse memory interventions on ``r_raw`` / ``r_innov`` (``normal``,
   ``zero_history``, ``disable_hidden``, ``disable_cache``, ``disable_alignment``,
   ``swap_history``, ``shuffle_history``, ``oracle_prev_streams``) + the GO / NO-GO verdict vs
   ``M`` and ``W``.
3. Synthetic memory benchmark (:mod:`jepacodec.codec.synth_memory_bench`; stand-in pixel features
   in stub mode, real encoders with ``--run-synth-bench``).
4. Gate D: warmed-up codec latency per 16-frame clip (median / p95), per-video state memory and
   parameter counts.

``--dry-run-stub`` runs everything on CPU in seconds (tiny dims, 12 steps); without ``--cache-dir``
it trains on an in-memory synthetic cache with the exact cache schema.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import asdict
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

from jepacodec.codec import (  # noqa: E402
    EVAL_CATEGORIES,
    CodecConfig,
    CodecLoss,
    LastObsCopyCodec,
    MemorylessSpatialCodec,
    MotionAlignedCopyCodec,
    PeripheralPriorCodec,
    PredictiveFoveatedCodec,
    budgeted_init_mask,
    build_codec,
    count_parameters,
    gather_grid_to_sparse,
    region_mask_to_token_grid,
    scatter_sparse_to_grid,
    stratified_eval_metrics,
)

CKPT_VERSION = "p2_codec_ckpt_v1"
MODEL_NAMES: tuple[str, ...] = ("p", "c", "w", "m", "r_raw", "r_innov")
MODEL_SPECS: dict[str, tuple[str, str]] = {  # name -> (kind, cache_mode)
    "p": ("p", "raw"), "c": ("c", "raw"), "w": ("w", "raw"), "m": ("m", "raw"),
    "r_raw": ("r", "raw"), "r_innov": ("r", "innovation"),
}
NEEDS_P = ("c", "w", "m", "r_raw", "r_innov")
R_MODELS = ("r_raw", "r_innov")
MEMORYLESS_KINDS = ("p", "m")
INTERVENTIONS: tuple[str, ...] = (
    "normal", "zero_history", "disable_hidden", "disable_cache", "disable_alignment", "swap_history",
    "shuffle_history", "oracle_prev_streams",
)
GATE_A_TARGETS: dict[str, tuple[str, float]] = {
    # check -> (direction, threshold) on relative changes
    "prev_obs_unchanged_reduction_vs_m": (">=", 0.15),
    "prev_obs_unchanged_reduction_vs_w": (">=", 0.10),
    "overall_valid_unobserved_reduction_vs_m": (">=", 0.08),
    "prev_obs_moved_or_changed_degradation_vs_m": ("<=", 0.05),
    "zero_history_increase_prev_obs_unchanged": (">=", 0.08),
}
GATE_D_LATENCY_MS = 10.0
GATE_D_STATE_MIB = 10.0
METRIC_KEYS: tuple[str, ...] = ("nmse", "rel_l2", "cos", "nmse_final", "cos_final", "nmse_ds", "cos_ds")
SELECT_CAT = "overall_valid_unobserved"
FRAME_KEYS: tuple[str, ...] = ("teacher", "sparse", "obs", "periph", "sobel", "shifts", "dt")
CLIP_KEYS: tuple[str, ...] = ("teacher_streams", "sparse_streams", "obs_mask", "periph", "sobel_energy", "shifts_px",
                              "valid_mask", "timestamps_sec")


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Tensor):
        return _jsonable(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _name_seed(seed: int, name: str) -> int:
    return (int(seed) * 1_000_003 + sum((i + 1) * ord(c) for i, c in enumerate(name))) & 0x7FFF_FFFF


def _autocast(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rel(new: float | None, base: float | None) -> float | None:
    """Relative change ``(new - base) / base`` (``None`` if undefined)."""
    if new is None or base is None or not math.isfinite(new) or not math.isfinite(base) or base == 0:
        return None
    return (new - base) / base


def parse_models(spec: str) -> list[str]:
    names = list(MODEL_NAMES) if spec.strip().lower() == "all" else [s.strip().lower() for s in spec.split(",") if s.strip()]
    bad = [n for n in names if n not in MODEL_SPECS]
    if bad:
        raise SystemExit(f"unknown model(s) {bad}; expected a subset of {list(MODEL_NAMES)} or 'all'")
    return [n for n in MODEL_NAMES if n in names]  # canonical order: p first


def parse_stream_weights(spec: str | None, S: int) -> list[float] | None:
    if not spec:
        return None
    w = [float(x) for x in spec.split(",")]
    if len(w) != S or any(v < 0 for v in w) or sum(w) <= 0:
        raise SystemExit(f"--stream-weights needs {S} non-negative weights, got {spec!r}")
    return w


# --------------------------------------------------------------------------------------
# Cache loading (+ the in-memory synthetic stub cache)
# --------------------------------------------------------------------------------------


def _load_pt(path: Path, mmap: bool) -> Any:
    if mmap:
        try:
            return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except (RuntimeError, TypeError, ValueError):  # legacy (non-zip) files cannot be mmapped
            pass
    return torch.load(path, map_location="cpu", weights_only=False)


def _geometry_from_sample(s: dict[str, Any]) -> dict[str, Any]:
    T, S, Hm, Wm, D = (int(v) for v in s["teacher_streams"].shape)
    return {"T": T, "S": S, "H_m": Hm, "W_m": Wm, "D_vis": D, "D_p": int(s["periph"].shape[-1]),
            "R": int(s["obs_mask"].shape[-1]), "K_total": int(s["obs_mask"].sum()),
            "native_size": int(s.get("native_size", 512)), "grid_h": int(s.get("grid_h", Hm // 2)),
            "grid_w": int(s.get("grid_w", Wm // 2))}


def load_cache(cache_dir: str | Path, *, mmap: bool = True) -> dict[str, Any]:
    """``{"train": [samples], "val": [samples], "scales": [S], "geometry", "source"}`` from a
    ``build_p2_feature_cache.py`` output directory (shards are memory-mapped when possible)."""
    root = Path(cache_dir)
    man_p = root / "cache_manifest.json"
    if not man_p.exists():
        raise SystemExit(f"{man_p} not found (run scripts/build_p2_feature_cache.py first)")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    sc = _load_pt(root / "stream_scales.pt", mmap=False)
    scales = (sc["scales"] if isinstance(sc, dict) else sc).float().clone()
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for sh in man.get("shards", []):
        if sh["split"] in splits:
            splits[sh["split"]].extend(_load_pt(root / sh["path"], mmap)["samples"])
    if not splits["train"] or not splits["val"]:
        raise SystemExit(f"cache {root} has {len(splits['train'])} train / {len(splits['val'])} val clips")
    geo = dict(man.get("geometry") or {})
    geo.update({k: v for k, v in _geometry_from_sample(splits["train"][0]).items() if k not in geo})
    return {"train": splits["train"], "val": splits["val"], "scales": scales, "geometry": geo, "source": str(root)}


def make_stub_cache(seed: int = 0, n_train: int = 8, n_val: int = 4, T: int = 8, grid: int = 6, D: int = 32,
                    Dp: int = 32, S: int = 4, native_size: int = 96, keep: float = 0.25) -> dict[str, Any]:
    """In-memory synthetic cache with the exact ``build_p2_feature_cache`` per-clip schema.

    Each clip pans a smooth random feature field by 0/1 token per frame (some clips static, every
    4th clip cuts to a new field at ``T // 2``, every 3rd is letterboxed); stream 0 is the field,
    streams ``s >= 1`` ``tanh`` projections; the periphery is a noisy projection; the sparse
    streams are the teacher plus a deterministic context-loss perturbation on a
    ``budgeted_init`` mask.  The default ``6 x 6`` region grid (96 px) is the smallest the
    synthetic memory benchmark supports and keeps ``--dry-run-stub`` fast on CPU."""
    gh = gw = grid
    H, W, R = 2 * grid, 2 * grid, grid * grid
    tok_px = native_size / float(2 * grid)
    k = int(round(keep * T * R))
    g0 = torch.Generator().manual_seed(int(seed) + 7)
    proj_ds = [torch.randn(D, D, generator=g0) / math.sqrt(D) for _ in range(S - 1)]
    proj_p = torch.randn(D, Dp, generator=g0) / math.sqrt(D)
    pad_vec = torch.randn(D, generator=g0) * 0.1

    def field(g: torch.Generator, h: int, w: int) -> Tensor:
        low = torch.randn(1, D, 5, 5, generator=g)
        f = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        return f + 0.3 * torch.randn(h, w, D, generator=g)

    samples: list[dict[str, Any]] = []
    for i in range(n_train + n_val):
        split = "train" if i < n_train else "val"
        g = torch.Generator().manual_seed(int(seed) * 10_007 + i + 1)
        vx, vy = int(torch.randint(0, 2, (1,), generator=g)), int(torch.randint(0, 2, (1,), generator=g))
        f1, f2 = field(g, H + T + 1, W + T + 1), field(g, H + T + 1, W + T + 1)
        cut = T // 2 if i % 4 == 3 else None
        base = torch.stack([(f2 if (cut is not None and t >= cut) else f1)[t * vy:t * vy + H, t * vx:t * vx + W]
                            for t in range(T)])  # [T, H, W, D]
        valid = torch.ones(gh, gw, dtype=torch.bool)
        if i % 3 == 2:
            valid[0], valid[-1] = False, False
        valid = valid.flatten()
        vt = region_mask_to_token_grid(valid, gh, gw)  # [H, W]
        base = torch.where(vt[None, :, :, None], base, pad_vec.expand_as(base))
        teacher = torch.stack([base] + [torch.tanh(base @ w) for w in proj_ds], dim=1)  # [T, S, H, W, D]
        periph = base @ proj_p + 0.05 * torch.randn(T, H, W, Dp, generator=g)
        ch = torch.zeros(T, H, W)
        ch[1:] = (periph[1:] - periph[:-1]).abs().mean(-1)
        energy = ch.reshape(T, gh, 2, gw, 2).mean(dim=(2, 4)).reshape(T, R)
        shifts = torch.zeros(T, 2)
        shifts[1:, 0], shifts[1:, 1] = -vx * tok_px, -vy * tok_px
        if cut is not None:
            shifts[cut] = 0.0
        obs = budgeted_init_mask(energy, k, grid_h=gh, grid_w=gw, valid_mask=valid)
        noisy = teacher + 0.15 * torch.randn(teacher.shape, generator=g)
        sparse = gather_grid_to_sparse(noisy, obs, gh, gw)  # [K, S, 4, D]
        samples.append({
            "video_id": f"stub:p2train_{i:02d}", "split": split, "dataset": "stub", "task": "stub",
            "sampling_mode": "uniform", "policy_name": "budgeted_init_sobel", "native_size": native_size,
            "grid_h": gh, "grid_w": gw,
            "teacher_streams": teacher.to(torch.bfloat16).contiguous(),
            "sparse_streams": sparse.to(torch.bfloat16).contiguous(),
            "obs_mask": obs.bool(), "periph": periph.to(torch.bfloat16).contiguous(),
            "sobel_energy": energy.float(), "shifts_px": shifts, "valid_mask": valid,
            "timestamps_sec": torch.arange(T, dtype=torch.float32) * 0.5, "k_total": k,
        })
    train = [s for s in samples if s["split"] == "train"]
    val = [s for s in samples if s["split"] == "val"]
    rms = torch.cat([s["teacher_streams"].float().pow(2).mean(-1).sqrt().permute(1, 0, 2, 3).reshape(S, -1)
                     for s in train], dim=1)
    scales = rms.median(dim=1).values.clamp_min(1e-6)
    geo = {"T": T, "S": S, "H_m": H, "W_m": W, "D_vis": D, "D_p": Dp, "R": R, "K_total": k,
           "native_size": native_size, "grid_h": gh, "grid_w": gw}
    return {"train": train, "val": val, "scales": scales, "geometry": geo, "source": "in_memory_stub"}


def pack_clips(samples: Sequence[dict[str, Any]], device: torch.device | None = None) -> list[dict[str, Any]]:
    """Keep only the training tensors of each clip (optionally resident on ``device``)."""
    out = []
    for s in samples:
        c: dict[str, Any] = {k: s[k] for k in CLIP_KEYS}
        if device is not None:
            c = {k: v.to(device, non_blocking=True) for k, v in c.items()}
        c["video_id"] = str(s.get("video_id", "?"))
        out.append(c)
    return out


def clip_to_grid(c: dict[str, Any], gh: int, gw: int, device: torch.device) -> dict[str, Tensor]:
    """One packed clip -> dense token-grid tensors on ``device``."""
    obs = c["obs_mask"].to(device).bool()
    sparse = scatter_sparse_to_grid(c["sparse_streams"].to(device, non_blocking=True), obs, gh, gw)
    ts = c["timestamps_sec"].to(device).float()
    dt = torch.zeros_like(ts)
    if ts.numel() > 1:
        dt[1:] = (ts[1:] - ts[:-1]).clamp_min(0.0)
    return {
        "teacher": c["teacher_streams"].to(device, non_blocking=True),
        "sparse": sparse,
        "obs": region_mask_to_token_grid(obs, gh, gw),
        "periph": c["periph"].to(device, non_blocking=True),
        "sobel": region_mask_to_token_grid(c["sobel_energy"].to(device).float(), gh, gw),
        "shifts": c["shifts_px"].to(device).float(),
        "dt": dt,
        "valid": region_mask_to_token_grid(c["valid_mask"].to(device).bool(), gh, gw),
    }


def splice_clips(a: dict[str, Tensor], b: dict[str, Tensor], cut: int) -> dict[str, Tensor]:
    """Synthetic scene cut: frames ``[0, cut)`` of ``a`` then ``[cut, T)`` of ``b``."""
    out = {k: torch.cat([a[k][:cut], b[k][cut:]], dim=0) for k in FRAME_KEYS}
    out["shifts"][cut] = 0.0
    out["valid"] = a["valid"] & b["valid"]
    return out


def collate(items: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {k: torch.stack([it[k] for it in items], dim=0) for k in items[0]}


def val_batches(n: int, bs: int) -> list[list[int]]:
    """Index chunks of size ``bs`` (a trailing singleton merges into the previous chunk so the
    ``swap_history`` intervention always has a partner)."""
    bs = max(1, int(bs))
    chunks = [list(range(i, min(n, i + bs))) for i in range(0, n, bs)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2].extend(chunks.pop())
    return chunks


# --------------------------------------------------------------------------------------
# Models + checkpoints
# --------------------------------------------------------------------------------------


def make_config(geo: dict[str, Any], args: argparse.Namespace, cache_mode: str = "raw", **over: Any) -> CodecConfig:
    kw: dict[str, Any] = dict(
        vis_dim=int(geo["D_vis"]), periph_dim=int(geo["D_p"]), num_streams=int(geo["S"]), grid_h=int(geo["grid_h"]),
        grid_w=int(geo["grid_w"]), native_size=int(geo.get("native_size", 512)), cache_mode=cache_mode,
    )
    if args.dry_run_stub:
        kw.update(hidden_dim=32, obs_proj_dim=8, num_heads=4, num_spatial_layers=1)
    if getattr(args, "hidden_dim", None):
        kw["hidden_dim"] = int(args.hidden_dim)
    kw.update(over)
    return CodecConfig(**kw)


def auto_match_blocks(cfg: CodecConfig) -> tuple[int, dict[str, int]]:
    """``M.match_blocks`` whose parameter count is closest to ``R`` (raw)."""
    with torch.device("meta"):
        n_r = count_parameters(PredictiveFoveatedCodec(cfg))
        m0 = count_parameters(MemorylessSpatialCodec(CodecConfig(**{**asdict(cfg), "match_blocks": 0})))
        m1 = count_parameters(MemorylessSpatialCodec(CodecConfig(**{**asdict(cfg), "match_blocks": 1})))
    per = max(1, m1 - m0)
    best = min(range(0, 33), key=lambda b: abs(m0 + b * per - n_r))
    return best, {"r_params": n_r, "m_params_at_0": m0, "params_per_block": per, "m_params": m0 + best * per}


def init_from_prior(model: nn.Module, p: PeripheralPriorCodec) -> list[str]:
    """Copy ``P``'s adapter / norm / stream heads into ``M`` or ``R`` (warm start)."""
    pairs: list[tuple[str, str]] = []
    if isinstance(model, PredictiveFoveatedCodec):
        pairs = [("periph_adapter", "adapter"), ("prior_norm", "norm"), ("prior_heads", "heads")]
    elif isinstance(model, MemorylessSpatialCodec):
        pairs = [("adapter", "adapter"), ("prior_norm", "norm"), ("out_heads", "heads")]
    done = []
    for dst, src in pairs:
        d, s = getattr(model, dst), getattr(p, src)
        sd = s.state_dict()
        if all(sd[k].shape == v.shape for k, v in d.state_dict().items() if k in sd):
            d.load_state_dict(sd, strict=True)
            done.append(dst)
    return done


def build_named_model(name: str, geo: dict[str, Any], args: argparse.Namespace,
                      p_model: PeripheralPriorCodec | None) -> tuple[nn.Module, CodecConfig, dict[str, Any]]:
    kind, mode = MODEL_SPECS[name]
    info: dict[str, Any] = {}
    torch.manual_seed(_name_seed(args.seed, name))
    if kind == "m":
        cfg = make_config(geo, args, mode)
        mb = args.m_match_blocks
        if mb is None or mb < 0:
            mb, info["param_match"] = auto_match_blocks(cfg)
        cfg = make_config(geo, args, mode, match_blocks=int(mb))
    else:
        cfg = make_config(geo, args, mode)
    if kind in ("c", "w"):
        prior = copy.deepcopy(p_model) if p_model is not None else PeripheralPriorCodec(cfg)
        cls = LastObsCopyCodec if kind == "c" else MotionAlignedCopyCodec
        model = cls(cfg, prior=prior, freeze_prior=True)
        info["prior_from_p"] = p_model is not None
    else:
        model = build_codec(kind, cfg)
        if kind in ("m", "r") and p_model is not None and args.init_from_p:
            info["init_from_p"] = init_from_prior(model, p_model)
    return model, cfg, info


def save_checkpoint(path: Path, model: nn.Module, name: str, cfg: CodecConfig, scales: Tensor,
                    val_metrics: dict[str, Any] | None, step: int, extra: dict[str, Any] | None = None) -> None:
    kind, _ = MODEL_SPECS.get(name, (getattr(model, "kind", "?"), cfg.cache_mode))
    _atomic_torch_save({
        "format": CKPT_VERSION, "model_name": name, "kind": kind, "cache_mode": cfg.cache_mode,
        "config": asdict(cfg), "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "stream_scales": scales.detach().cpu().float().clone(), "val_metrics": val_metrics, "step": int(step),
        "param_count": count_parameters(model), **(extra or {}),
    }, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """``(model in eval mode on device, checkpoint dict)`` for a ``best.pt`` / ``last.pt``."""
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = CodecConfig(**ck["config"])
    model = build_codec(ck["kind"], cfg)
    model.load_state_dict(ck["model_state"], strict=True)
    return model.to(device).eval(), ck


# --------------------------------------------------------------------------------------
# Forward / metrics
# --------------------------------------------------------------------------------------


def run_model(model: nn.Module, batch: dict[str, Tensor], device: torch.device, *, tbptt: int | None = None,
              interventions: dict[str, Any] | None = None) -> Any:
    with _autocast(device):
        return model(batch["periph"], batch["sparse"], batch["obs"], shifts_px=batch["shifts"],
                     sobel_grid=batch["sobel"], dt_sec=batch["dt"], valid_grid=batch["valid"], tbptt_steps=tbptt,
                     interventions=interventions)


def batch_metrics(rec: Tensor, batch: dict[str, Tensor], scales: Tensor) -> dict[str, dict[str, float]]:
    """Per category ``{"n", "nmse", "rel_l2", "cos", "nmse_final", "cos_final", "nmse_ds", "cos_ds"}``."""
    tgt, obs, valid, periph = batch["teacher"], batch["obs"], batch["valid"], batch["periph"]
    sc = scales.to(rec.device).float()
    S = rec.shape[2]
    full = stratified_eval_metrics(rec, tgt, obs, valid, periph, sc)
    fin = stratified_eval_metrics(rec[:, :, :1], tgt[:, :, :1], obs, valid, periph, sc[:1])
    ds = stratified_eval_metrics(rec[:, :, 1:], tgt[:, :, 1:], obs, valid, periph, sc[1:]) if S > 1 else None
    out: dict[str, dict[str, float]] = {}
    for cat in EVAL_CATEGORIES:
        row = {"n": full[f"{cat}/n"], "nmse": full[f"{cat}/nmse"], "rel_l2": full[f"{cat}/rel_l2"],
               "cos": full[f"{cat}/cos"], "nmse_final": fin[f"{cat}/nmse"], "cos_final": fin[f"{cat}/cos"]}
        row["nmse_ds"] = ds[f"{cat}/nmse"] if ds is not None else float("nan")
        row["cos_ds"] = ds[f"{cat}/cos"] if ds is not None else float("nan")
        out[cat] = row
    return out


class MetricAccumulator:
    """Token-count weighted means of :func:`batch_metrics` over batches."""

    def __init__(self) -> None:
        self.n: dict[str, float] = {}
        self.s: dict[tuple[str, str], float] = {}

    def add(self, m: dict[str, dict[str, float]]) -> None:
        for cat, row in m.items():
            n = float(row["n"])
            self.n[cat] = self.n.get(cat, 0.0) + n
            if n <= 0:
                continue
            for k in METRIC_KEYS:
                v = float(row[k])
                if math.isfinite(v):
                    self.s[(cat, k)] = self.s.get((cat, k), 0.0) + v * n

    def result(self) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for cat in EVAL_CATEGORIES:
            n = self.n.get(cat, 0.0)
            out[f"{cat}/n"] = n
            for k in METRIC_KEYS:
                out[f"{cat}/{k}"] = (self.s[(cat, k)] / n) if (n > 0 and (cat, k) in self.s) else None
        miss, obs = out.get(f"{SELECT_CAT}/nmse"), out.get("currently_observed/nmse")
        out["select/missing_err"] = miss
        out["select/observed_err"] = obs
        out["select/composite"] = (0.6 * miss + 0.4 * obs) if (miss is not None and obs is not None) else miss
        return out


def selection_key(m: dict[str, Any]) -> tuple[float, float]:
    def f(v: Any) -> float:
        return float(v) if v is not None and math.isfinite(float(v)) else float("inf")

    return f(m.get("select/missing_err")), f(m.get("select/composite"))


def is_better(new: dict[str, Any], best: dict[str, Any] | None, tol: float = 1e-9) -> bool:
    if best is None:
        return True
    a, b = selection_key(new), selection_key(best)
    if a[0] < b[0] - tol * max(1.0, abs(b[0])):
        return True
    return abs(a[0] - b[0]) <= tol * max(1.0, abs(b[0])) and a[1] < b[1]


@torch.no_grad()
def evaluate_model(model: nn.Module, clips: Sequence[dict[str, Any]], scales: Tensor, geo: dict[str, Any],
                   device: torch.device, bs: int, intervention: str = "normal") -> dict[str, Any]:
    model.eval()
    acc = MetricAccumulator()
    gh, gw = int(geo["grid_h"]), int(geo["grid_w"])
    for idx in val_batches(len(clips), bs):
        batch = collate([clip_to_grid(clips[i], gh, gw, device) for i in idx])
        if intervention == "normal":
            iv = None
        elif intervention == "oracle_prev_streams":
            iv = {"oracle_prev_streams": batch["teacher"]}
        else:
            iv = {intervention: True}
        out = run_model(model, batch, device, interventions=iv)
        acc.add(batch_metrics(out.reconstructed, batch, scales))
    return acc.result()


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def curriculum_phase(step: int, total: int, args: argparse.Namespace) -> tuple[str, int | None, dict[str, Any] | None, float]:
    """``(phase, tbptt_steps, interventions, cut_inject_prob)`` of the R curriculum."""
    frac = step / max(1, total)
    if frac < 0.15:
        return "warmup_prior_obs", 1, {"zero_history": True}, 0.0
    if frac < 0.40:
        return "short_rollout", int(args.tbptt_steps), None, 0.0
    return "full_rollout", 2 * int(args.tbptt_steps), None, float(args.cut_inject_prob)


def lr_lambda_factory(warmup: int, total: int) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return f


def train_one(name: str, model: nn.Module, cfg: CodecConfig, data: dict[str, Any], args: argparse.Namespace,
              device: torch.device, steps: int, out_dir: Path) -> dict[str, Any]:
    """Train (if it has trainable parameters and ``steps > 0``), select ``best.pt``, write ``last.pt``."""
    geo, scales = data["geometry"], data["scales"]
    gh, gw, T = int(geo["grid_h"]), int(geo["grid_w"]), int(geo["T"])
    train, val = data["train_clips"], data["val_clips"]
    model.to(device)
    mdir = out_dir / name
    mdir.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    curriculum = name in R_MODELS
    history: list[dict[str, Any]] = []
    val_hist: list[dict[str, Any]] = []
    best_m: dict[str, Any] | None = None
    best_step = 0
    t0 = time.perf_counter()
    n_cuts = n_skipped = 0
    steps_run = 0
    vbs = max(2, int(args.val_batch_size))

    def validate(step: int) -> None:
        nonlocal best_m, best_step
        vm = evaluate_model(model, val, scales, geo, device, vbs)
        val_hist.append({"step": step, **{k: vm[k] for k in ("select/missing_err", "select/observed_err",
                                                               "select/composite")}})
        if is_better(vm, best_m):
            best_m, best_step = vm, step
            save_checkpoint(mdir / "best.pt", model, name, cfg, scales, vm, step)

    if not params or steps <= 0:
        validate(0)
    else:
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(min(args.warmup_steps, steps), steps))
        loss_fn = CodecLoss(scales, stream_weights=parse_stream_weights(args.stream_weights, int(geo["S"]))).to(device)
        gen = torch.Generator().manual_seed(_name_seed(args.seed, name + "/batches"))
        rng = random.Random(_name_seed(args.seed, name + "/cuts"))
        bs = int(args.batch_size)
        for step in range(steps):
            if curriculum:
                phase, tbptt, iv, cut_p = curriculum_phase(step, steps, args)
            else:
                phase, tbptt, iv, cut_p = "main", None, None, 0.0
            idx = torch.randint(len(train), (bs,), generator=gen).tolist()
            items = [clip_to_grid(train[i], gh, gw, device) for i in idx]
            if cut_p > 0 and T > 1 and len(train) > 1:
                for j in range(len(items)):
                    if rng.random() < cut_p:
                        partner = rng.choice([i for i in range(len(train)) if i != idx[j]])
                        items[j] = splice_clips(items[j], clip_to_grid(train[partner], gh, gw, device),
                                                rng.randint(1, T - 1))
                        n_cuts += 1
            batch = collate(items)
            model.train()
            out = run_model(model, batch, device, tbptt=tbptt, interventions=iv)
            loss, lm = loss_fn(out, batch["teacher"], batch["obs"], valid_grid=batch["valid"], periph=batch["periph"],
                               sobel_grid=batch["sobel"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
            ok = math.isfinite(float(loss)) and math.isfinite(gnorm)
            if ok:
                opt.step()
            else:
                n_skipped += 1
            sched.step()
            steps_run = step + 1
            history.append({"step": steps_run, "phase": phase, "tbptt": tbptt, "loss": float(loss.detach()),
                            "grad_norm": gnorm, "lr": float(opt.param_groups[0]["lr"]),
                            "missing": lm.get("loss/missing"), "observed": lm.get("loss/observed")})
            timeout = args.max_minutes is not None and (time.perf_counter() - t0) > 60.0 * args.max_minutes
            if steps_run % max(1, args.val_every) == 0 or steps_run == steps or timeout:
                validate(steps_run)
            if args.log_every and steps_run % args.log_every == 0:
                print(f"  [{name}] step {steps_run}/{steps} {phase} loss={float(loss):.4f} "
                      f"val_best={selection_key(best_m or {})[0]:.4f}", flush=True)
            if timeout:
                print(f"  [{name}] --max-minutes reached at step {steps_run}", flush=True)
                break
    save_checkpoint(mdir / "last.pt", model, name, cfg, scales, val_hist[-1] if val_hist else None, steps_run,
                    {"history": history[-50:]})
    best_model, ck = load_checkpoint(mdir / "best.pt", device)
    losses = [h["loss"] for h in history]
    return {
        "name": name, "kind": MODEL_SPECS[name][0], "cache_mode": cfg.cache_mode, "best_step": best_step,
        "steps_run": steps_run, "steps_planned": steps, "curriculum": curriculum, "train_seconds": time.perf_counter() - t0,
        "param_count": count_parameters(model), "trainable_params": sum(p.numel() for p in params),
        "first_loss": losses[0] if losses else None, "last_loss": losses[-1] if losses else None,
        "loss_finite": all(math.isfinite(v) for v in losses), "n_nonfinite_skipped": n_skipped,
        "n_injected_cuts": n_cuts, "history": history, "val_history": val_hist, "val_metrics": ck["val_metrics"],
        "best_ckpt": str(mdir / "best.pt"), "last_ckpt": str(mdir / "last.pt"), "model": best_model,
        "config": asdict(cfg),
    }


# --------------------------------------------------------------------------------------
# Gate A / synth bench / Gate D
# --------------------------------------------------------------------------------------


def _g(m: dict[str, Any] | None, key: str) -> float | None:
    if not m:
        return None
    v = m.get(key)
    return float(v) if v is not None and math.isfinite(float(v)) else None


def gate_a_interventions(model: nn.Module, data: dict[str, Any], device: torch.device, bs: int) -> dict[str, Any]:
    out = {}
    for iv in INTERVENTIONS:
        out[iv] = evaluate_model(model, data["val_clips"], data["scales"], data["geometry"], device, max(2, bs), iv)
    return out


def gate_a_verdict(r_name: str, ivs: dict[str, Any], m_metrics: dict[str, Any] | None,
                   w_metrics: dict[str, Any] | None) -> dict[str, Any]:
    r = ivs["normal"]
    key_u, key_o, key_mc = "prev_obs_unchanged/nmse", "overall_valid_unobserved/nmse", "prev_obs_moved_or_changed/nmse"

    def red(base: dict[str, Any] | None, key: str) -> float | None:
        v = _rel(_g(r, key), _g(base, key))
        return None if v is None else -v

    values = {
        "prev_obs_unchanged_reduction_vs_m": red(m_metrics, key_u),
        "prev_obs_unchanged_reduction_vs_w": red(w_metrics, key_u),
        "overall_valid_unobserved_reduction_vs_m": red(m_metrics, key_o),
        "prev_obs_moved_or_changed_degradation_vs_m": _rel(_g(r, key_mc), _g(m_metrics, key_mc)),
        "zero_history_increase_prev_obs_unchanged": _rel(_g(ivs["zero_history"], key_u), _g(r, key_u)),
    }
    checks = {}
    for k, (op, thr) in GATE_A_TARGETS.items():
        v = values[k]
        ok = None if v is None else (v >= thr if op == ">=" else v <= thr)
        checks[k] = {"value": v, "target": f"{op} {thr:+.0%}", "pass": ok}
    oks = [c["pass"] for c in checks.values()]
    verdict = "INCOMPLETE" if any(o is None for o in oks) else ("GO" if all(oks) else "NO-GO")
    return {"model": r_name, "checks": checks, "verdict": verdict}


def gate_b_proxy(name: str, metrics: dict[str, Any], c_metrics: dict[str, Any] | None,
                 w_metrics: dict[str, Any] | None) -> dict[str, Any]:
    """Feature-level proxies of the downstream gates: observed-slot repair vs the raw sparse copy
    (``C`` reproduces ``Y_t`` on observed slots) and full-canvas error vs ``W``."""
    obs = _rel(_g(metrics, "currently_observed/nmse"), _g(c_metrics, "currently_observed/nmse"))
    can = _rel(_g(metrics, "overall_valid/nmse"), _g(w_metrics, "overall_valid/nmse"))
    checks = {
        "stage1a_observed_repair_reduction_vs_raw_sparse": {"value": None if obs is None else -obs, "target": "> 0",
                                                            "pass": None if obs is None else obs < 0},
        "stage1b_canvas_reduction_vs_w": {"value": None if can is None else -can, "target": "> 0",
                                          "pass": None if can is None else can < 0},
    }
    oks = [c["pass"] for c in checks.values()]
    verdict = "INCOMPLETE" if any(o is None for o in oks) else ("GO" if all(oks) else "NO-GO")
    return {"model": name, "checks": checks, "verdict": verdict}


def _clip_inputs(clip: Any, teacher: Tensor, periph: Tensor, sparse_grid: Tensor | None, device: torch.device,
                 sobel_grid: Tensor | None = None, shifts_px: Tensor | None = None) -> dict[str, Tensor]:
    gh, gw = clip.grid_hw
    obs = region_mask_to_token_grid(clip.obs_mask.bool(), gh, gw)
    ts = clip.timestamps_sec.float()
    dt = torch.zeros_like(ts)
    dt[1:] = (ts[1:] - ts[:-1]).clamp_min(0.0)
    if sparse_grid is None:
        sparse_grid = teacher * obs[:, None, :, :, None].to(teacher.dtype)
    T, _, H, W, _ = teacher.shape
    if sobel_grid is None:
        from jepacodec.sensors.sobel import MotionCompensatedSobelSensor  # noqa: PLC0415

        sensor = MotionCompensatedSobelSensor(grid_h=gh, grid_w=gw)
        so = sensor(clip.frames[None].float())
        sobel_grid = region_mask_to_token_grid(so.energy[0].float(), gh, gw)
        if shifts_px is None:
            shifts_px = so.shifts[0].float()
    if shifts_px is None:
        shifts_px = torch.tensor(clip.metadata["gt_shift_px"], dtype=torch.float32)
    return {k: v.unsqueeze(0).to(device) for k, v in {
        "teacher": teacher, "sparse": sparse_grid, "obs": obs, "periph": periph,
        "sobel": sobel_grid, "shifts": shifts_px,
        "dt": dt, "valid": region_mask_to_token_grid(clip.valid_mask.bool(), gh, gw),
    }.items()}


@torch.no_grad()
def run_synth_bench(models: dict[str, nn.Module], geo: dict[str, Any], args: argparse.Namespace,
                    device: torch.device) -> dict[str, Any]:
    from jepacodec.codec import synth_memory_bench as smb  # noqa: PLC0415

    T = max(8, int(geo["T"]))
    cps = 1 if args.dry_run_stub else 2
    clips = smb.generate_synth_memory_suite(seed=args.seed, T=T, size=int(geo.get("native_size", 128)),
                                            grid_h=int(geo["grid_h"]), grid_w=int(geo["grid_w"]), clips_per_scenario=cps)
    feats = "standin_pixel_features"
    enc = None
    if not args.dry_run_stub:  # pragma: no cover - needs HF weights
        try:
            cache_mod = _load_script("build_p2_feature_cache")
            ns = SimpleNamespace(dry_run_stub=False, grid=int(geo["grid_h"]), native_size=int(geo["native_size"]),
                                 patch_size=args.patch_size, model_id=args.model_id, seed=args.seed)
            enc = cache_mod.Encoders(ns, device)
            feats = "real_encoders"
        except Exception as e:  # noqa: BLE001
            feats = f"standin_pixel_features (real encoders unavailable: {type(e).__name__})"
    S, D, Dp = int(geo["S"]), int(geo["D_vis"]), int(geo["D_p"])
    per_model: dict[str, list[dict[str, Any]]] = {n: [] for n in models}
    per_model["baseline_last_obs_copy"], per_model["baseline_global_shift_copy"] = [], []
    for clip in clips:
        sparse = None
        if enc is not None:  # pragma: no cover
            fr = clip.frames.to(device)
            teacher, periph = enc.teacher(fr).float().cpu(), enc.peripheral(fr).float().cpu()
            sparse = scatter_sparse_to_grid(enc.sparse(fr, clip.obs_mask).float().cpu(), clip.obs_mask, *clip.grid_hw)
        else:
            teacher = smb.pixel_token_features(clip, dim=D, num_streams=S, seed=args.seed)
            periph = smb.pixel_token_features(clip, dim=Dp, num_streams=1, seed=args.seed + 17)[:, 0]
        batch = _clip_inputs(clip, teacher, periph, sparse, device)
        for name, model in models.items():
            model.eval()
            rec = run_model(model, batch, device).reconstructed[0].float().cpu()
            per_model[name].append(smb.evaluate_synth_memory_reconstruction(rec, teacher, clip))
        per_model["baseline_last_obs_copy"].append(
            smb.evaluate_synth_memory_reconstruction(smb.last_observation_copy(teacher, clip), teacher, clip))
        per_model["baseline_global_shift_copy"].append(
            smb.evaluate_synth_memory_reconstruction(smb.global_shift_copy(teacher, clip), teacher, clip))
    summary = {n: smb.summarize_synth_memory_results(rs) for n, rs in per_model.items()}
    return {"features": feats, "n_clips": len(clips), "T": T, "scenarios": list(smb.SCENARIOS), "summary": summary}


def _state_bytes(state: Any, as_bf16: bool) -> int:
    total = 0
    for v in vars(state).values():
        if isinstance(v, Tensor):
            es = 2 if (as_bf16 and v.is_floating_point()) else v.element_size()
            total += v.numel() * es
    return total


@torch.no_grad()
def benchmark_latency(model: nn.Module, cfg: CodecConfig, name: str, device: torch.device, *, T: int = 16,
                      iters: int = 20, warmup: int = 3, seed: int = 0) -> dict[str, Any]:
    """Warmed-up codec forward latency for one ``T``-frame clip + per-video state memory."""
    g = torch.Generator().manual_seed(seed)
    H, W, R = cfg.tok_h, cfg.tok_w, cfg.grid_h * cfg.grid_w
    obs_r = torch.rand(T, R, generator=g) < 0.25
    obs_r[0] = True
    obs = region_mask_to_token_grid(obs_r, cfg.grid_h, cfg.grid_w)[None].to(device)
    periph = torch.randn(1, T, H, W, cfg.periph_dim, generator=g).to(device)
    sparse = (torch.randn(1, T, cfg.num_streams, H, W, cfg.vis_dim, generator=g).to(device)
              * obs[:, :, None, :, :, None].float())
    batch = {"periph": periph, "sparse": sparse, "obs": obs, "shifts": torch.zeros(1, T, 2, device=device),
             "sobel": torch.zeros(1, T, H, W, device=device),
             "dt": torch.cat([torch.zeros(1, 1), torch.full((1, T - 1), 0.5)], 1).to(device),
             "valid": torch.ones(1, H, W, dtype=torch.bool, device=device)}
    model.eval().to(device)
    out = None
    for _ in range(max(0, warmup)):
        out = run_model(model, batch, device)
    _sync(device)
    times = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        out = run_model(model, batch, device)
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    st = sorted(times)
    p95 = st[min(len(st) - 1, int(math.ceil(0.95 * len(st))) - 1)]
    kind = MODEL_SPECS.get(name, (getattr(model, "kind", "?"), ""))[0]
    stateful = kind not in MEMORYLESS_KINDS
    b32 = _state_bytes(out.state, False) if stateful else 0
    b16 = _state_bytes(out.state, True) if stateful else 0
    return {"model": name, "device": device.type, "T": T, "iters": len(times), "warmup": warmup,
            "codec_ms_median": statistics.median(times), "codec_ms_p95": p95, "codec_ms_mean": statistics.fmean(times),
            "stateful": stateful, "state_mem_mb_fp32": b32 / 2**20, "state_mem_mb": b16 / 2**20,
            "param_count": count_parameters(model),
            "latency_pass": (statistics.median(times) <= GATE_D_LATENCY_MS) if device.type == "cuda" else None,
            "state_pass": (b16 / 2**20) <= GATE_D_STATE_MIB}


# --------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------


def _fmt(v: Any, spec: str = ".4f") -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if isinstance(v, float):
        return format(v, spec) if math.isfinite(v) else "-"
    return str(v)


def _pct(v: Any) -> str:
    return "-" if v is None else f"{100.0 * float(v):+.1f}%"


def write_markdown(path: Path, s: dict[str, Any]) -> None:
    L = ["# Phase 2 codec training summary", "",
         f"- cache: `{s['cache']['source']}` ({s['cache']['n_train']} train / {s['cache']['n_val']} val clips); "
         f"geometry {s['cache']['geometry']}",
         f"- device: {s['config']['device']}; stub: {s['config']['dry_run_stub']}; wall time {s['timing']['total_s']:.1f} s",
         "", "## Model comparison (val, best checkpoint)", "",
         "| Model | Kind | Mode | Params | Steps | Best step | Loss first->last | Unobs NMSE | Unobs cos | "
         "Prev-unchanged NMSE | Prev-moved/changed NMSE | Never-obs NMSE | Post-cut NMSE | Observed NMSE | "
         "Overall NMSE | Final/DS NMSE (unobs) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["models"].values():
        m = r["val_metrics"] or {}
        L.append(
            f"| {r['name']} | {r['kind']} | {r['cache_mode']} | {r['param_count']:,} | {r['steps_run']} | {r['best_step']} | "
            f"{_fmt(r['first_loss'], '.3f')}->{_fmt(r['last_loss'], '.3f')} | {_fmt(m.get('overall_valid_unobserved/nmse'))} | "
            f"{_fmt(m.get('overall_valid_unobserved/cos'))} | {_fmt(m.get('prev_obs_unchanged/nmse'))} | "
            f"{_fmt(m.get('prev_obs_moved_or_changed/nmse'))} | {_fmt(m.get('never_observed/nmse'))} | "
            f"{_fmt(m.get('post_cut/nmse'))} | {_fmt(m.get('currently_observed/nmse'))} | {_fmt(m.get('overall_valid/nmse'))} | "
            f"{_fmt(m.get('overall_valid_unobserved/nmse_final'))} / {_fmt(m.get('overall_valid_unobserved/nmse_ds'))} |")
    L += ["", "NMSE = mean ((pred - teacher) / stream RMS scale)^2 (lower is better); cos = cosine similarity.", ""]
    if s.get("gate_a"):
        L += ["## Gate A: anti-collapse memory interventions (val)", ""]
        for rn, ga in s["gate_a"].items():
            normal = ga["interventions"]["normal"]
            L += [f"### `{rn}`", "", "| Intervention | Unobs NMSE | d% | Prev-unchanged NMSE | d% | Prev-moved/changed NMSE | "
                  "d% | Post-cut NMSE | Observed NMSE |", "|---|---|---|---|---|---|---|---|---|"]
            for iv, m in ga["interventions"].items():
                def d(k: str) -> str:
                    return _pct(_rel(_g(m, k), _g(normal, k)))
                L.append(f"| {iv} | {_fmt(m.get('overall_valid_unobserved/nmse'))} | {d('overall_valid_unobserved/nmse')} | "
                         f"{_fmt(m.get('prev_obs_unchanged/nmse'))} | {d('prev_obs_unchanged/nmse')} | "
                         f"{_fmt(m.get('prev_obs_moved_or_changed/nmse'))} | {d('prev_obs_moved_or_changed/nmse')} | "
                         f"{_fmt(m.get('post_cut/nmse'))} | {_fmt(m.get('currently_observed/nmse'))} |")
            v = ga["verdict"]
            L += ["", f"**Gate A verdict ({rn}): {v['verdict']}**", "", "| Check | Value | Target | Result |",
                  "|---|---|---|---|"]
            for k, c in v["checks"].items():
                L.append(f"| {k} | {_pct(c['value'])} | {c['target']} | {_fmt(c['pass']) if c['pass'] is not None else 'N/A'} |")
            L.append("")
    if s.get("gate_b_proxy"):
        L += ["## Gate B (feature-level proxy of the downstream Stage 1A / 1B gates)", "",
              "| Model | Observed-slot repair vs raw sparse | Canvas NMSE vs W | Verdict |", "|---|---|---|---|"]
        for rn, gb in s["gate_b_proxy"].items():
            c = gb["checks"]
            L.append(f"| {rn} | {_pct(c['stage1a_observed_repair_reduction_vs_raw_sparse']['value'])} | "
                     f"{_pct(c['stage1b_canvas_reduction_vs_w']['value'])} | {gb['verdict']} |")
        L.append("")
    sb = s.get("synth_bench")
    if sb:
        L += [f"## Synthetic memory benchmark ({sb['features']}, {sb['n_clips']} clips, T={sb['T']})", "",
              "| Model | Prev-unchanged cos | Prev-moved cos | Prev-changed cos | Post-cut cos | Never-obs cos | "
              "Gap-8 cos | Stale persistence |", "|---|---|---|---|---|---|---|---|"]
        for n, sm in sb["summary"].items():
            o = sm["overall"]
            L.append(f"| {n} | {_fmt(o['prev_unchanged']['cos'])} | {_fmt(o['prev_moved']['cos'])} | "
                     f"{_fmt(o['prev_changed']['cos'])} | {_fmt(o['post_cut']['cos'])} | {_fmt(o['never_obs']['cos'])} | "
                     f"{_fmt(o['persistent_gap_8']['cos'])} | {_fmt(o['stale_persistence'])} |")
        L.append("")
    if s.get("gate_d"):
        L += ["## Gate D: codec latency + per-video state memory", "",
              f"Targets: median codec_ms <= {GATE_D_LATENCY_MS:g} ms per 16-frame clip (CUDA only), "
              f"state <= {GATE_D_STATE_MIB:g} MiB per active video (BF16 storage).", "",
              "| Model | Device | Median ms | p95 ms | State MiB (bf16) | State MiB (fp32) | Params | Latency | State |",
              "|---|---|---|---|---|---|---|---|---|"]
        for n, gd in s["gate_d"]["models"].items():
            L.append(f"| {n} | {gd['device']} | {_fmt(gd['codec_ms_median'], '.2f')} | {_fmt(gd['codec_ms_p95'], '.2f')} | "
                     f"{_fmt(gd['state_mem_mb'], '.3f')} | {_fmt(gd['state_mem_mb_fp32'], '.3f')} | {gd['param_count']:,} | "
                     f"{'N/A (cpu)' if gd['latency_pass'] is None else _fmt(gd['latency_pass'])} | {_fmt(gd['state_pass'])} |")
        L += ["", f"**Gate D verdict: {s['gate_d']['verdict']}**", ""]
    L += ["## GO / NO-GO", ""]
    for k, v in s["verdicts"].items():
        L.append(f"- {k}: **{v}**")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def _load_script(name: str) -> Any:
    import importlib.util  # noqa: PLC0415

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", default=None, help="build_p2_feature_cache.py output (optional with --dry-run-stub)")
    p.add_argument("--models", default="p,c,w,m,r_raw,r_innov", help="subset of p,c,w,m,r_raw,r_innov or 'all'")
    p.add_argument("--out-dir", default="results/p2_codec_train")
    p.add_argument("--device", default=None)
    p.add_argument("--dry-run-stub", action="store_true", help="CPU-friendly tiny dims, 12 steps")
    p.add_argument("--preload-gpu", action="store_true", help="keep every BF16 clip resident on --device")
    p.add_argument("--no-mmap", action="store_true", help="read shards fully instead of memory-mapping them")
    p.add_argument("--steps", type=int, default=None, help="M / R optimizer steps (default 1400, stub 12)")
    p.add_argument("--p-steps", type=int, default=None, help="P steps (default min(400, --steps))")
    p.add_argument("--batch-size", type=int, default=None, help="default 8, stub 2")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=None, help="default 80, stub 2")
    p.add_argument("--tbptt-steps", type=int, default=4, help="short-rollout TBPTT (full rollout uses 2x)")
    p.add_argument("--cut-inject-prob", type=float, default=0.10)
    p.add_argument("--val-every", type=int, default=None, help="default 100, stub 6")
    p.add_argument("--max-minutes", type=float, default=None, help="per-model wall-clock cap")
    p.add_argument("--stream-weights", default="0.50,0.1667,0.1667,0.1667")
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--m-match-blocks", type=int, default=-1, help="-1 = auto parameter-match M to R")
    p.add_argument("--no-init-from-p", dest="init_from_p", action="store_false")
    p.add_argument("--run-synth-bench", action="store_true", help="synthetic memory benchmark on real runs")
    p.add_argument("--skip-gate-a", action="store_true")
    p.add_argument("--skip-gate-d", action="store_true")
    p.add_argument("--latency-iters", type=int, default=None, help="default 20 (stub 3)")
    p.add_argument("--latency-warmup", type=int, default=None, help="default 3 (stub 1)")
    p.add_argument("--val-batch-size", type=int, default=None, help="default max(2, --batch-size), stub 4")
    p.add_argument("--num-threads", type=int, default=None, help="CPU intra-op threads (stub default 1)")
    p.add_argument("--latency-frames", type=int, default=16)
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--model-id", default=None, help="Qwen3-VL id for --run-synth-bench real encoders")
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    stub = args.dry_run_stub
    for k, (real, st) in {"steps": (1400, 12), "batch_size": (8, 2), "warmup_steps": (80, 2), "val_every": (100, 6),
                          "latency_iters": (20, 3), "latency_warmup": (3, 1)}.items():
        if getattr(args, k) is None:
            setattr(args, k, st if stub else real)
    if args.val_batch_size is None:
        args.val_batch_size = 4 if stub else max(2, args.batch_size)
    if args.num_threads is None and stub:
        args.num_threads = 1
    if args.p_steps is None:
        args.p_steps = min(400, args.steps)
    if args.device is None:
        args.device = "cpu" if stub else ("cuda" if torch.cuda.is_available() else "cpu")
    if stub:
        args.patch_size = 4
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    prev_threads = torch.get_num_threads()
    if args.num_threads:
        torch.set_num_threads(int(args.num_threads))  # tiny stub ops are dominated by threading overhead
    try:
        return _main(args)
    finally:
        torch.set_num_threads(prev_threads)


def _main(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.cache_dir:
        data = load_cache(args.cache_dir, mmap=not args.no_mmap)
    elif args.dry_run_stub:
        data = make_stub_cache(seed=args.seed)
    else:
        raise SystemExit("--cache-dir is required unless --dry-run-stub is set")
    geo = data["geometry"]
    preload = "none (memory-mapped shards, per-batch transfer)"
    if args.preload_gpu and device.type == "cuda":  # pragma: no cover - needs a GPU
        try:
            data["train_clips"], data["val_clips"] = pack_clips(data["train"], device), pack_clips(data["val"], device)
            preload = f"resident on {device}"
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            data["train_clips"] = [{k: (v.pin_memory() if isinstance(v, Tensor) else v) for k, v in c.items()}
                                   for c in pack_clips(data["train"])]
            data["val_clips"] = [{k: (v.pin_memory() if isinstance(v, Tensor) else v) for k, v in c.items()}
                                 for c in pack_clips(data["val"])]
            preload = "pinned host RAM (GPU preload did not fit)"
    else:
        data["train_clips"], data["val_clips"] = pack_clips(data["train"]), pack_clips(data["val"])
    data["preload"] = preload
    requested = parse_models(args.models)
    print(f"[p2_train] cache={data['source']} train={len(data['train_clips'])} val={len(data['val_clips'])} "
          f"geometry={geo} models={requested} device={device}", flush=True)

    results: dict[str, dict[str, Any]] = {}
    p_model: PeripheralPriorCodec | None = None
    notes: list[str] = []
    if any(n in NEEDS_P for n in requested) and "p" not in requested:
        prev = out_dir / "p" / "best.pt"
        if prev.exists():
            p_model = load_checkpoint(prev, device)[0]  # type: ignore[assignment]
            notes.append(f"P prior loaded from {prev}")
        else:
            requested = ["p"] + requested
            notes.append("P trained implicitly (required by C / W / M / R)")
    for name in requested:
        model, cfg, info = build_named_model(name, geo, args, p_model)
        steps = args.p_steps if name == "p" else (0 if name in ("c", "w") else args.steps)
        print(f"[p2_train] {name}: {count_parameters(model):,} params, {steps} steps {info}", flush=True)
        res = train_one(name, model, cfg, data, args, device, steps, out_dir)
        res["build_info"] = info
        results[name] = res
        if name == "p":
            p_model = res["model"]

    def metrics_of(n: str) -> dict[str, Any] | None:
        if n in results:
            return results[n]["val_metrics"]
        prev = out_dir / n / "best.pt"
        if prev.exists():
            return torch.load(prev, map_location="cpu", weights_only=False).get("val_metrics")
        return None

    gate_a: dict[str, Any] = {}
    gate_b: dict[str, Any] = {}
    if not args.skip_gate_a:
        for rn in (n for n in R_MODELS if n in results):
            ivs = gate_a_interventions(results[rn]["model"], data, device, args.val_batch_size)
            gate_a[rn] = {"interventions": ivs, "verdict": gate_a_verdict(rn, ivs, metrics_of("m"), metrics_of("w"))}
    for rn in (n for n in R_MODELS if n in results):
        gate_b[rn] = gate_b_proxy(rn, results[rn]["val_metrics"], metrics_of("c"), metrics_of("w"))

    synth = None
    if args.dry_run_stub or args.run_synth_bench:
        synth = run_synth_bench({n: r["model"] for n, r in results.items()}, geo, args, device)

    gate_d = None
    if not args.skip_gate_d:
        gd = {n: benchmark_latency(r["model"], CodecConfig(**r["config"]), n, device, T=args.latency_frames,
                                   iters=args.latency_iters, warmup=args.latency_warmup, seed=args.seed)
              for n, r in results.items()}
        rs = [gd[n] for n in R_MODELS if n in gd]
        if not rs:
            vd = "INCOMPLETE"
        elif not all(g["state_pass"] for g in rs):
            vd = "NO-GO"
        elif device.type != "cuda":
            vd = "STATE-OK (latency N/A on cpu)"
        else:
            vd = "GO" if all(g["latency_pass"] for g in rs) else "NO-GO"
        gate_d = {"models": gd, "verdict": vd, "targets": {"codec_ms": GATE_D_LATENCY_MS, "state_mib": GATE_D_STATE_MIB}}

    verdicts: dict[str, str] = {}
    for rn, ga in gate_a.items():
        verdicts[f"Gate A ({rn})"] = ga["verdict"]["verdict"]
    for rn, gb in gate_b.items():
        verdicts[f"Gate B proxy ({rn})"] = gb["verdict"]
    if gate_d is not None:
        verdicts["Gate D"] = gate_d["verdict"]

    summary = {
        "config": {k: v for k, v in vars(args).items()},
        "cache": {"source": data["source"], "n_train": len(data["train_clips"]), "n_val": len(data["val_clips"]),
                  "preload": data["preload"],
                  "geometry": geo, "stream_scales": data["scales"].tolist()},
        "notes": notes,
        "models": {n: {k: v for k, v in r.items() if k != "model"} for n, r in results.items()},
        "gate_a": gate_a,
        "gate_b_proxy": gate_b,
        "synth_bench": synth,
        "gate_d": gate_d,
        "verdicts": verdicts,
        "timing": {"total_s": time.perf_counter() - t_start},
    }
    (out_dir / "train_summary.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    write_markdown(out_dir / "train_summary.md", summary)
    print(f"[p2_train] {len(results)} models -> {out_dir} ({summary['timing']['total_s']:.1f} s) verdicts={verdicts}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
