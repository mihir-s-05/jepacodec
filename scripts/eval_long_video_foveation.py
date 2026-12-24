#!/usr/bin/env python
"""Phase 3: Long-horizon (T=64-128) peripheral-memory foveated routing & retroactive zoom.

Evaluates zero-training, 100%-genuine-token long-video foveation on frozen Qwen3-VL-4B under a
strict ``K = 256`` macro-region (``1,024`` visual token) budget—eliminating dense feature-canvas
reconstruction completely.

Arms (default ``T = 64``, ``K = 256`` regions = 1,024 genuine high-res Qwen3-VL tokens):

* ``rect_dense_t4``         4 uniform intact rectangular frames (~1,008 tok, strong E2 baseline)
* ``rect_dense_t16_lo``     16 uniform lower-res rectangular frames (~1,024 tok, 64 tok/frame)
* ``dense_t16``             16 uniform full 512px frames (4,096 tok, 4x LLM budget ceiling ref)
* ``sparse_sobel_b_t64``    stateless motion-compensated Sobel-B across all T frames (1,024 tok)
* ``coarse_scout_t64``      Pass 1 padding-free rectangular native-video scout (S=T/2 x <=16 tok, ~480-512 tok)
* ``hybrid_mem_delta_t64``  Arm 1 (query-agnostic): DINOv2 + valid-masked SceneMemory intact novelty
                            keyframes (50%) + memory-gated Sobel/vs-KF foveal deltas (50%) (1,024 tok)
* ``scout_zoom_bu50_t64``       Arm 2 (dual-channel): 50% BU archival floor + 50% Pass-1 contrastive
                                cross-modal attention retroactive ``zoom(t, r)`` (1,024 tok)
* ``scout_zoom_sobel_bu50_t64`` Arm 2 (DINOv2-free dual-channel): 50% ``mask_sobel_b`` BU floor +
                                50% Pass-1 contrastive cross-modal attention ``zoom(t, r)`` (1,024 tok)
* ``scout_zoom_td100_t64``      Arm 2 ablation: 100% Pass-1 attention retroactive ``zoom(t, r)`` (1,024 tok)
* ``scout_kf_t64``          Arm 2 ablation: whole-frame zoom ``zoom(t)`` ranked by Pass-1 attention (1,024 tok)
* ``scout_kf_bu50_t64``     Arm 2 (DINOv2-free unified): 50% intact Pass-1 scout keyframes + 50% ``mask_sobel_b`` foveal deltas (1,024 tok)

Every video is decoded ONCE at ``T`` frames; Pass 1 (``coarse_scout_t64``) extracts exact post-RoPE,
post-GQA contrastive cross-modal attention (subtracting the causally question-blind ``<|vision_end|>``
sink profile) from 4 middle/upper decoder layers in a single prefill pass with zero extra models.

``--dry-run-stub`` runs fully offline on CPU using deterministic stub encoders and a stub scorer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
    _decode_raw,
    letterbox_frames_with_meta,
    paired_video_bootstrap_ci,
    resize_frames_rectangular,
    uniform_frame_indices,
)
from jepacodec.routing.long_video import (  # noqa: E402
    build_hybrid_mem_delta_mask,
    build_retroactive_zoom_mask,
    build_scout_keyframe_mask,
    build_scout_kf_delta_mask,
    extract_contrastive_visual_attention,
    upsample_scout_attention_to_regions,
)
from jepacodec.routing.mask_policies import mask_sobel_b, pack_mask_hex  # noqa: E402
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


p15 = _load_script("run_p15_suite")
p2f = _load_script("eval_p2_downstream")
oracle_mod = _load_script("run_p2_phase_a_oracle")

SCORING_PROTOCOL = "answer_colon_space"
DEFAULT_ARMS: tuple[str, ...] = (
    "rect_dense_t4",
    "rect_dense_t16_lo",
    "dense_t16",
    "sparse_sobel_b_t64",
    "coarse_scout_t64",
    "hybrid_mem_delta_t64",
    "scout_zoom_bu50_t64",
    "scout_zoom_sobel_bu50_t64",
    "scout_zoom_td100_t64",
    "scout_kf_t64",
    "scout_kf_bu50_t64",
)
SCOUT_ARMS: tuple[str, ...] = (
    "coarse_scout_t64",
    "scout_zoom_bu50_t64",
    "scout_zoom_sobel_bu50_t64",
    "scout_zoom_td100_t64",
    "scout_kf_t64",
    "scout_kf_bu50_t64",
)
PERIPH_ARMS: tuple[str, ...] = ("hybrid_mem_delta_t64", "scout_zoom_bu50_t64")
STAGE_KEYS: tuple[str, ...] = (
    "decode_ms",
    "periph_ms",
    "sensor_ms",
    "scout_vit_ms",
    "scout_llm_ms",
    "route_ms",
    "sparse_vit_ms",
    "dense_vit_ms",
    "rect_vit_ms",
    "llm_ms",
    "frontend_ms",
)
MCQ_METRICS: tuple[str, ...] = ("correct", "margin", "cand_nll")
DIRECT_METRICS: tuple[str, ...] = ("boundary_correct", "correct", "unicode_exact", "char_edit_sim")


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFF_FFFF


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, fn: Callable[[], Any]) -> tuple[Any, float]:
    _sync(device)
    t0 = time.perf_counter()
    out = fn()
    _sync(device)
    return out, (time.perf_counter() - t0) * 1000.0


def _coords(mask: Tensor, grid: int) -> Tensor:
    t_idx, r_idx = mask.nonzero(as_tuple=True)
    return oracle_mod._coords(t_idx, r_idx, grid)


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    if cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return x * cos.to(x.dtype) + _rotate_half(x) * sin.to(x.dtype)


# --------------------------------------------------------------------------------------
# Exact SDPA-compatible attention hook for Qwen3-VL decoder layers
# --------------------------------------------------------------------------------------


class CrossModalAttentionCollector:
    """Attach lightweight pre-hooks on selected decoder layers to record exact post-RoPE,
    post-GQA attention probabilities from ``query_positions`` (and ``blind_pos``) to
    ``vis_positions`` on the prefill step ONLY (zero eager-attention overhead)."""

    def __init__(
        self,
        layers: Sequence[Any],
        layer_indices: Sequence[int],
        expected_len: int,
        vis_positions: Tensor,
        query_positions: Tensor,
        blind_pos: int | None,
    ) -> None:
        self.layers = layers
        self.layer_indices = list(layer_indices)
        self.expected_len = int(expected_len)
        self.vis_positions = vis_positions.long()
        self.query_positions = query_positions.long()
        self.blind_pos = int(blind_pos) if blind_pos is not None else None
        self.handles: list[Any] = []
        self.query_attns: list[Tensor] = []  # each [H, Q, N_vis]
        self.blind_attns: list[Tensor] = []  # each [H, 1, N_vis]
        self._captured: set[int] = set()

    def _make_hook(self, layer_idx: int) -> Callable[..., None]:
        def _hook(attn_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            pe = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            if hs is None or hs.dim() != 3 or int(hs.shape[1]) < self.expected_len or layer_idx in self._captured:
                return  # skip 1-token autoregressive decode steps or repeated multi-token passes
            self._captured.add(layer_idx)
            dev = hs.device
            B, L, _ = hs.shape
            if B != 1:
                return
            head_dim = int(getattr(attn_mod, "head_dim", hs.shape[-1] // max(1, int(getattr(attn_mod, "num_heads", 1)))))
            scaling = float(getattr(attn_mod, "scaling", head_dim ** -0.5))

            with torch.no_grad():
                q_raw = attn_mod.q_proj(hs).view(B, L, -1, head_dim)
                k_raw = attn_mod.k_proj(hs).view(B, L, -1, head_dim)
                q_norm = getattr(attn_mod, "q_norm", None)
                k_norm = getattr(attn_mod, "k_norm", None)
                if q_norm is not None:
                    q_raw = q_norm(q_raw)
                if k_norm is not None:
                    k_raw = k_norm(k_raw)
                q = q_raw.transpose(1, 2)  # [1, Hq, L, d]
                k = k_raw.transpose(1, 2)  # [1, Hkv, L, d]
                if pe is not None:
                    cos, sin = pe
                    q = _apply_rope(q, cos, sin)
                    k = _apply_rope(k, cos, sin)
                hq, hkv = int(q.shape[1]), int(k.shape[1])
                if hkv < hq and hq % hkv == 0:
                    k = k.repeat_interleave(hq // hkv, dim=1)

                q_pos = self.query_positions.to(dev)
                sel = torch.cat([torch.tensor([self.blind_pos], device=dev, dtype=torch.long), q_pos]) if self.blind_pos is not None else q_pos
                q_sel = q[0, :, sel, :].float()  # [Hq, M, d]
                k_all = k[0].float()  # [Hq, L, d]
                logits = torch.matmul(q_sel, k_all.transpose(-1, -2)) * scaling  # [Hq, M, L]
                key_idx = torch.arange(L, device=dev)[None, :]  # [1, L]
                causal_disallow = key_idx > sel[:, None]  # [M, L]
                logits = logits.masked_fill(causal_disallow.unsqueeze(0), -float("inf"))
                probs = F.softmax(logits, dim=-1)  # [Hq, M, L]
                vpos = self.vis_positions.to(dev)
                vis_probs = probs.index_select(-1, vpos)  # [Hq, M, N_vis]
                if self.blind_pos is not None:
                    self.blind_attns.append(vis_probs[:, :1, :].detach().cpu())
                    self.query_attns.append(vis_probs[:, 1:, :].detach().cpu())
                else:
                    self.query_attns.append(vis_probs.detach().cpu())

        return _hook

    def __enter__(self) -> "CrossModalAttentionCollector":
        for idx in self.layer_indices:
            attn_mod = getattr(self.layers[idx], "self_attn", None)
            if attn_mod is not None:
                self.handles.append(attn_mod.register_forward_pre_hook(self._make_hook(idx), with_kwargs=True))
        return self

    def __exit__(self, *_exc: Any) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def aggregate(self, sink_beta: float = 0.5, valid_vis_mask: Tensor | None = None) -> tuple[Tensor, dict[str, float]]:
        if not self.query_attns:
            n = int(self.vis_positions.numel())
            return torch.ones(n, dtype=torch.float32) / max(1, n), {"attn_entropy_norm": 1.0, "attn_peak_ratio": 1.0, "attn_layers_captured": 0}
        q_stack = torch.stack(self.query_attns, dim=0)  # [L_cap, H, Q, N_vis]
        b_stack = torch.stack(self.blind_attns, dim=0) if self.blind_attns else None
        # Weight question tokens (50%) + final answer-predicting token (50%) when >= 2 query tokens exist.
        if q_stack.shape[-2] >= 2:
            q_body = q_stack[:, :, :-1, :].mean(dim=-2, keepdim=True)
            q_last = q_stack[:, :, -1:, :]
            q_comb = 0.5 * q_body + 0.5 * q_last
        else:
            q_comb = q_stack
        rel, diag = extract_contrastive_visual_attention(q_comb, b_stack, sink_beta=sink_beta, valid_vis_mask=valid_vis_mask)
        diag["attn_layers_captured"] = len(self.query_attns)
        return rel, diag


# --------------------------------------------------------------------------------------
# Backends (Stub CPU & Qwen3-VL GPU)
# --------------------------------------------------------------------------------------


@dataclass
class ScoutResult:
    scores_shw: Tensor  # [S, Hc, Wc] float32 contrastive attention map
    diag: dict[str, float]
    scout_vit_ms: float
    scout_llm_ms: float
    n_visual_tokens: int
    mcq_out: dict[str, Any] | None = None
    gen_out: dict[str, Any] | None = None


class StubLongVideoBackend:
    """Offline CPU backend with deterministic sparse/dense/rect/scout ViTs, stub DINOv2 and stub LLM."""

    name = "stub"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.config import FovealConfig, GridConfig, PeripheralConfig  # noqa: PLC0415
        from jepacodec.foveal.sparse_vit import SparseFovealViT  # noqa: PLC0415
        from jepacodec.peripheral.encoder import PeripheralEncoder  # noqa: PLC0415

        self.device = device
        self.grid = args.grid
        self.native_size = args.native_size
        self.patch_size = args.patch_size
        dim = args.stub_dim
        torch.manual_seed(stable_seed("p3-stub-backend", args.seed))
        gcfg = GridConfig(native_size=args.native_size, peripheral_size=128, patch_size=args.patch_size,
                          grid_h=args.grid, grid_w=args.grid)
        fcfg = FovealConfig(backbone="stub", embed_dim=dim, depth=1, num_heads=4, use_per_frame_varlen=True)
        pcfg = PeripheralConfig(backbone="stub", embed_dim=dim)
        self.vit = SparseFovealViT(fcfg, gcfg, native_video_mode=False).to(device).eval()
        self.vit_video = SparseFovealViT(fcfg, gcfg, native_video_mode=True).to(device).eval()
        self.pe = PeripheralEncoder(pcfg, gcfg).to(device).eval()
        self.scorer = p15.StubMCQScorer(vis_dim=dim, seed=args.seed)

    @torch.no_grad()
    def periph_regions(self, frames: Tensor) -> Tensor:
        """``[T, 3, S, S] -> [T, R, D_p]``."""
        return self.pe(frames[None].to(self.device)).region_latents[0]

    @torch.no_grad()
    def encode_sparse(self, frames: Tensor, mask: Tensor) -> tuple[Tensor, list[Tensor] | None, Tensor]:
        t_idx, r_idx = mask.nonzero(as_tuple=True)
        out = self.vit(frames[None].to(self.device), t_idx[None].to(self.device), r_idx[None].to(self.device))
        return out.region_tokens[0], None, _coords(mask, self.grid).to(self.device)

    @torch.no_grad()
    def encode_dense(self, frames: Tensor) -> tuple[Tensor, list[Tensor] | None, Tensor]:
        out = self.vit.forward_dense(frames[None].to(self.device))
        return out.region_tokens[0], None, out.coords_tyx[0]

    @torch.no_grad()
    def encode_rect(self, rect_frames: Tensor, *, native_video: bool = False) -> tuple[Tensor, list[Tensor] | None, Tensor, tuple[int, int, int]]:
        vit = self.vit_video if native_video else self.vit
        out = vit.forward_rectangular_dense(rect_frames[None].to(self.device))
        S, Hp, Wp = [int(x) for x in out.grid_thw[0].tolist()]
        return out.region_tokens[0], None, out.coords_tyx[0], (S, Hp // 2, Wp // 2)

    @torch.no_grad()
    def run_scout(
        self,
        item: Any,
        scout_rect: Tensor,
        *,
        sink_beta: float = 0.5,
        need_direct_gen: bool = False,
        max_new_tokens: int = 32,
    ) -> ScoutResult:
        (tok, ds, coords, (S, Hc, Wc)), sv_ms = timed(self.device, lambda: self.encode_rect(scout_rect, native_video=True))
        del ds, coords
        # Deterministic query-dependent attention map over [S, Hc, Wc] derived from tokens + question hash.
        def _scout_llm() -> tuple[Tensor, dict[str, float], dict[str, Any] | None, dict[str, Any] | None]:
            flat = tok.reshape(S * Hc * Wc, -1).float()
            g = torch.Generator(device="cpu").manual_seed(stable_seed("p3-stub-scout-q", item.question))
            q_vec = torch.randn(flat.shape[-1], generator=g, dtype=torch.float32).to(flat.device)
            q_vec = F.normalize(q_vec, dim=-1)
            logits = (F.normalize(flat, dim=-1) @ q_vec) * 4.0
            a_q = F.softmax(logits, dim=-1).view(1, 1, 1, -1)
            a_b = torch.full_like(a_q, 1.0 / max(1, flat.shape[0]))
            rel, diag = extract_contrastive_visual_attention(a_q, a_b, sink_beta=sink_beta)
            diag["attn_layers_captured"] = 1
            mcq_out = gen_out = None
            if item.direct:
                if need_direct_gen:
                    text = self.scorer.generate(item.question, flat)
                    n = len(text.split())
                    gen_out = {"text": text, "num_generated_tokens": n, "hit_max_tokens": n >= max_new_tokens}
            else:
                lp = self.scorer.score(item.question, item.choices, flat, SCORING_PROTOCOL)
                mcq_out = {"logprobs": [float(v) for v in lp], "scoring_protocol": SCORING_PROTOCOL}
            return rel.view(S, Hc, Wc), diag, mcq_out, gen_out

        (scores, diag, mcq_out, gen_out), sl_ms = timed(self.device, _scout_llm)
        return ScoutResult(scores, diag, sv_ms, sl_ms, int(S * Hc * Wc), mcq_out, gen_out)

    def score_mcq(
        self,
        item: Any,
        tokens: Tensor,
        deepstack: list[Tensor] | None,
        coords: Tensor,
        tpr: int,
        fixed_grid_thw: tuple[int, int, int] | None,
    ) -> dict[str, Any]:
        del deepstack, coords, tpr, fixed_grid_thw
        lp = self.scorer.score(item.question, item.choices, tokens.reshape(-1, tokens.shape[-1]), SCORING_PROTOCOL)
        return {"logprobs": [float(v) for v in lp], "scoring_protocol": SCORING_PROTOCOL}

    def generate_direct(
        self,
        item: Any,
        tokens: Tensor,
        deepstack: list[Tensor] | None,
        coords: Tensor,
        tpr: int,
        max_new_tokens: int,
        fixed_grid_thw: tuple[int, int, int] | None,
    ) -> dict[str, Any]:
        del deepstack, coords, tpr, fixed_grid_thw
        text = self.scorer.generate(item.question, tokens.reshape(-1, tokens.shape[-1]))
        n = len(text.split())
        return {"text": text, "num_generated_tokens": n, "hit_max_tokens": n >= max_new_tokens}


class QwenLongVideoBackend:  # pragma: no cover - GPU + HF weights
    """Shared Qwen3-VL-4B (sparse ViT + native-video coarse scout + LLM) + frozen DINOv2-S/14."""

    name = "qwen3vl"

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from jepacodec.config import GridConfig, PeripheralConfig  # noqa: PLC0415
        from jepacodec.peripheral.encoder import PeripheralEncoder  # noqa: PLC0415

        self.device = device
        self.grid = args.grid
        self.periph_batch = int(args.periph_chunk)
        ns = SimpleNamespace(grid=args.grid, native_size=args.native_size, patch_size=args.patch_size,
                             model_id=args.model_id)
        self.b = p15.Qwen3VLBackend(ns, device)
        pcfg = PeripheralConfig(backbone="dinov2_vits14", embed_dim=384)
        pgrid = GridConfig(native_size=args.native_size, peripheral_size=224, patch_size=args.patch_size,
                           grid_h=args.grid, grid_w=args.grid)
        self.pe = PeripheralEncoder(pcfg, pgrid).to(device).eval()
        self.pe.load_backbone()
        self.pe.to(device)

        lm = getattr(getattr(self.b.oracle.model, "model", None), "language_model", None)
        self._lm_layers = list(getattr(lm, "layers", [])) if lm is not None else []
        n_l = len(self._lm_layers)
        if args.attn_layers:
            self._attn_layer_indices = [int(i) for i in args.attn_layers.split(",") if i.strip()]
        elif n_l > 0:
            self._attn_layer_indices = sorted({min(n_l - 1, max(0, int(round(f * n_l)))) for f in (0.35, 0.50, 0.65, 0.80)})
        else:
            self._attn_layer_indices = []

    @torch.no_grad()
    def periph_regions(self, frames: Tensor) -> Tensor:
        """Chunked bf16 DINOv2-S/14 forward so T=64/128 is fast and keeps low peak VRAM -> ``[T, R, 384]``."""
        T = int(frames.shape[0])
        chunks = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            for s in range(0, T, self.periph_batch):
                fr = frames[s : s + self.periph_batch].to(self.device)
                chunks.append(self.pe(fr[None]).region_latents[0].float())
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def encode_sparse(self, frames: Tensor, mask: Tensor) -> tuple[Tensor, list[Tensor] | None, Tensor]:
        t_idx, r_idx = mask.nonzero(as_tuple=True)
        bundle = self.b.encode_sparse(frames.to(self.device), t_idx, r_idx)
        return bundle.tokens, bundle.deepstack, _coords(mask, self.grid).to(self.device)

    @torch.no_grad()
    def encode_dense(self, frames: Tensor) -> tuple[Tensor, list[Tensor] | None, Tensor]:
        bundle = self.b.encode_dense(frames.to(self.device))
        T = int(frames.shape[0])
        R = self.grid * self.grid
        coords = _coords(torch.ones(T, R, dtype=torch.bool), self.grid).to(self.device)
        return bundle.tokens.reshape(T * R, 4, -1), (
            [d.reshape(T * R, 4, -1) for d in bundle.deepstack] if bundle.deepstack else None
        ), coords

    @torch.no_grad()
    def encode_rect(
        self, rect_frames: Tensor, *, native_video: bool = False
    ) -> tuple[Tensor, list[Tensor] | None, Tensor, tuple[int, int, int]]:
        vit = self.b.vit_video if native_video else self.b.vit
        out = vit.forward_rectangular_dense(rect_frames[None].to(self.device))
        ds = [d[0] for d in out.deepstack_tokens] if out.deepstack_tokens else None
        S, Hp, Wp = [int(x) for x in out.grid_thw[0].tolist()]
        return out.region_tokens[0], ds, out.coords_tyx[0], (S, Hp // 2, Wp // 2)

    @torch.no_grad()
    def run_scout(
        self,
        item: Any,
        scout_rect: Tensor,
        *,
        sink_beta: float = 0.5,
        need_direct_gen: bool = False,
        max_new_tokens: int = 32,
    ) -> ScoutResult:
        (tok, ds, coords, (S, Hc, Wc)), sv_ms = timed(self.device, lambda: self.encode_rect(scout_rect, native_video=True))
        n_vis = int(S * Hc * Wc)
        o = self.b.oracle
        flat_tok = tok.reshape(n_vis, -1)
        flat_ds = [d.reshape(n_vis, -1) for d in ds] if ds else None

        def _scout_llm() -> tuple[Tensor, dict[str, float], dict[str, Any] | None, dict[str, Any] | None]:
            if item.direct:
                prompt = o._user_prompt(f"{item.question}\nAnswer briefly.", n_vis)
            else:
                from jepacodec.oracle.taylor import scoring_prefix_and_candidates  # noqa: PLC0415

                _, text = o._mcq_text(item.question, item.choices)
                prefix_str, _ = scoring_prefix_and_candidates(
                    [chr(ord("A") + i) for i in range(len(item.choices))], SCORING_PROTOCOL
                )
                prompt = o._user_prompt(text, n_vis) + prefix_str
            ids, vmask = o._tokenize_prompt(prompt, n_vis)
            seq_len = int(ids.shape[1])
            vis_pos = torch.nonzero(vmask[0], as_tuple=False).flatten()
            vis_end = int(vis_pos[-1].item()) + 1  # <|vision_end|>: strictly causal BEFORE question tokens
            q_start = min(seq_len - 1, vis_end + 1)
            query_pos = torch.arange(q_start, seq_len, dtype=torch.long)

            collector = CrossModalAttentionCollector(
                self._lm_layers, self._attn_layer_indices, seq_len, vis_pos.cpu(), query_pos, vis_end
            )
            mcq_out = gen_out = None
            with collector:
                if item.direct:
                    if need_direct_gen:
                        ex = SimpleNamespace(question=item.question)
                        gen_out = self.b.generate_text_detailed(
                            ex, flat_tok, coords.to(self.device), flat_ds, tokens_per_region=1,
                            max_new_tokens=max_new_tokens,
                        )
                    else:
                        # Prefill-only scout pass (no autoregressive decode needed when coarse_scout arm isn't scored).
                        pos = o.position_ids(ids, vmask, coords_tyx=coords.to(self.device), tokens_per_region=1)
                        emb = o._embed(ids, vmask, flat_tok)
                        o._hidden_states(emb, torch.ones_like(ids), pos, vmask, flat_ds)
                else:
                    ex = SimpleNamespace(question=item.question, choices=list(item.choices))
                    out = self.b.score_detailed(
                        ex, flat_tok, coords.to(self.device), flat_ds, tokens_per_region=1,
                        scoring_protocol=SCORING_PROTOCOL,
                    )
                    logits = out.pop("logits")
                    mcq_out = {"logprobs": [float(v) for v in logits], **{k: v for k, v in out.items() if k != "logits"}}
            rel, diag = collector.aggregate(sink_beta=sink_beta)
            return rel.view(S, Hc, Wc), diag, mcq_out, gen_out

        (scores, diag, mcq_out, gen_out), sl_ms = timed(self.device, _scout_llm)
        return ScoutResult(scores, diag, sv_ms, sl_ms, n_vis, mcq_out, gen_out)

    def score_mcq(
        self,
        item: Any,
        tokens: Tensor,
        deepstack: list[Tensor] | None,
        coords: Tensor,
        tpr: int,
        fixed_grid_thw: tuple[int, int, int] | None,
    ) -> dict[str, Any]:
        flat_tok = tokens.reshape(-1, tokens.shape[-1])
        flat_ds = [d.reshape(-1, d.shape[-1]) for d in deepstack] if deepstack else None
        ex = SimpleNamespace(question=item.question, choices=list(item.choices))
        kw = {"fixed_grid_thw": fixed_grid_thw} if fixed_grid_thw is not None else {}
        out = self.b.score_detailed(
            ex, flat_tok, coords.to(self.device), flat_ds, tokens_per_region=tpr,
            scoring_protocol=SCORING_PROTOCOL, **kw,
        )
        logits = out.pop("logits")
        return {"logprobs": [float(v) for v in logits], **{k: v for k, v in out.items() if k != "logits"}}

    def generate_direct(
        self,
        item: Any,
        tokens: Tensor,
        deepstack: list[Tensor] | None,
        coords: Tensor,
        tpr: int,
        max_new_tokens: int,
        fixed_grid_thw: tuple[int, int, int] | None,
    ) -> dict[str, Any]:
        flat_tok = tokens.reshape(-1, tokens.shape[-1])
        flat_ds = [d.reshape(-1, d.shape[-1]) for d in deepstack] if deepstack else None
        ex = SimpleNamespace(question=item.question)
        return self.b.generate_text_detailed(
            ex, flat_tok, coords.to(self.device), flat_ds, tokens_per_region=tpr,
            max_new_tokens=max_new_tokens, fixed_grid_thw=fixed_grid_thw,
        )


def build_backend(args: argparse.Namespace, device: torch.device) -> Any:
    if args.dry_run_stub:
        return StubLongVideoBackend(args, device)
    return QwenLongVideoBackend(args, device)  # pragma: no cover


# --------------------------------------------------------------------------------------
# Items & Video loading (single decode at T frames shared across all arms)
# --------------------------------------------------------------------------------------


def load_eval_items(args: argparse.Namespace) -> list[Any]:
    if not args.manifest:
        if args.direct_recognition:
            return p2f.synthetic_direct_items(args.max_examples, args.seed, args.num_frames, args.native_size, args.grid)
        return p2f.synthetic_mcq_items(args.max_examples, args.seed)
    items = p2f.load_manifest_items(args.manifest, force_direct=bool(args.direct_recognition))
    if args.tasks:
        want = {t.strip() for t in args.tasks.split(",") if t.strip()}
        items = [it for it in items if it.task in want]
    items = p2f.interleave_by_task(items)
    if args.max_examples and args.max_examples > 0:
        items = items[: args.max_examples]
    return [it for grp in p2f.group_by_video(items) for it in grp]


def load_raw_video(item: Any, args: argparse.Namespace) -> tuple[Tensor, list[float]]:
    T, S = args.num_frames, args.native_size
    if item.synth is not None:
        # Procedural synthetic video at T frames (16:9 letterboxed when odd for aspect realism).
        from jepacodec.codec import synth_memory_bench as smb  # noqa: PLC0415

        sp = item.synth
        if sp["kind"] == "synth_memory":
            clip = smb.generate_synth_memory_clip(sp["scenario"], sp["idx"], seed=sp["seed"], T=max(8, T),
                                                  size=S, grid_h=args.grid, grid_w=args.grid)
            return clip.frames.float(), [float(t) for t in clip.timestamps_sec.tolist()]
        g = torch.Generator(device="cpu").manual_seed(stable_seed("p3-synth-raw", sp["seed"], sp["kind"]))
        h = S // 2 if sp.get("letterbox") else S
        base = torch.rand(T, 3, max(4, h // 16), max(4, S // 16), generator=g)
        frames = F.interpolate(base, size=(h, S), mode="bilinear", align_corners=False).clamp(0, 1)
        return frames, [t / 2.0 for t in range(T)]
    return _decode_raw(item.video_path, T, backends=("pyav", "ffmpeg", "torchvision", "cv2"))


# --------------------------------------------------------------------------------------
# Per-video & per-item evaluation
# --------------------------------------------------------------------------------------


@dataclass
class PreparedVideo:
    raw_frames: Tensor  # [T, 3, H_orig, W_orig]
    frames_512: Tensor  # [T, 3, S, S]
    valid: Tensor  # [R] bool
    times: list[float]
    decode_ms: float
    # Cached video-level signals / encodings shared across questions on the same video
    sobel_energy: Tensor | None = None
    static_sobel: Tensor | None = None
    sensor_ms: float = 0.0
    z_periph: Tensor | None = None
    periph_ms: float = 0.0
    scout_rect: Tensor | None = None
    # Query-agnostic encoded arms cached per video: arm -> (tok, ds, coords, tpr, fixed_thw, stages, info)
    static_arms: dict[str, dict[str, Any]] = field(default_factory=dict)


def _fe(stages: dict[str, float]) -> dict[str, float]:
    out = dict(stages)
    out["frontend_ms"] = sum(
        float(out.get(k, 0.0))
        for k in ("periph_ms", "sensor_ms", "scout_vit_ms", "scout_llm_ms", "route_ms",
                  "sparse_vit_ms", "dense_vit_ms", "rect_vit_ms")
    )
    return out


def prepare_video(
    item: Any,
    arms: Sequence[str],
    backend: Any,
    sensor: MotionCompensatedSobelSensor,
    args: argparse.Namespace,
    device: torch.device,
) -> PreparedVideo:
    T, g, S = args.num_frames, args.grid, args.native_size
    R = g * g
    K = int(args.k_regions)
    want = set(arms)

    (raw, times), dec_ms = timed(torch.device("cpu"), lambda: load_raw_video(item, args))
    frames_512, meta = letterbox_frames_with_meta(raw, S)
    valid = meta.valid_region_mask(g, g).bool()
    pv = PreparedVideo(raw_frames=raw, frames_512=frames_512, valid=valid, times=times, decode_ms=dec_ms)

    full_thw = (T, 2 * g, 2 * g)
    fixed = full_thw if args.fixed_mrope_extent else None

    # 1. Shared sensor (needed by sobel_b, hybrid_mem_delta, scout_zoom_*)
    need_sensor = bool(
        want
        & {
            "sparse_sobel_b_t64",
            "hybrid_mem_delta_t64",
            "scout_zoom_bu50_t64",
            "scout_zoom_sobel_bu50_t64",
            "scout_zoom_td100_t64",
            "scout_kf_bu50_t64",
        }
    )
    if need_sensor:
        fr_dev = frames_512.to(device)

        def _sense() -> tuple[Tensor, Tensor]:
            sensor.reset()
            so = sensor(fr_dev[None])
            sensor.reset()
            st = compute_static_sobel_magnitude(fr_dev[None], grid_h=g, grid_w=g)[0]
            return so.energy[0].float(), st.float()

        (pv.sobel_energy, pv.static_sobel), pv.sensor_ms = timed(device, _sense)

    # 2. Shared DINOv2 peripheral stream (kept on device so scene-memory routing runs on GPU!)
    if bool(want & set(PERIPH_ARMS)):
        pv.z_periph, pv.periph_ms = timed(device, lambda: backend.periph_regions(frames_512))

    # 3. Shared padding-free coarse scout frames (16 tokens/pair x T/2 pairs = ~480-512 all-valid tokens)
    if bool(want & set(SCOUT_ARMS)):
        pv.scout_rect = resize_frames_rectangular(raw, target_tokens_per_frame=int(args.scout_tpf),
                                                  patch_size=args.patch_size, merge_size=2)

    # 4. Query-agnostic arms (encoded once per video, reused across multiple questions on the same video)
    if "rect_dense_t4" in want:
        idx4 = uniform_frame_indices(T, 4)
        rect4 = resize_frames_rectangular(raw[idx4], target_tokens_per_frame=(K * 4) // 4,
                                          patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, hw), ms = timed(device, lambda: backend.encode_rect(rect4, native_video=False))
        pv.static_arms["rect_dense_t4"] = {
            "tok": tok, "ds": ds, "coords": coords, "tpr": 1, "fixed": None,
            "stages": _fe({"decode_ms": dec_ms, "rect_vit_ms": ms}),
            "info": {"rect_frames": 4, "rect_grid_shw": list(hw)},
        }

    if "rect_dense_t16_lo" in want:
        t16 = min(T, 16)
        idx16 = uniform_frame_indices(T, t16)
        rect16 = resize_frames_rectangular(raw[idx16], target_tokens_per_frame=max(1, (K * 4) // t16),
                                           patch_size=args.patch_size, merge_size=2)
        (tok, ds, coords, hw), ms = timed(device, lambda: backend.encode_rect(rect16, native_video=False))
        pv.static_arms["rect_dense_t16_lo"] = {
            "tok": tok, "ds": ds, "coords": coords, "tpr": 1, "fixed": None,
            "stages": _fe({"decode_ms": dec_ms, "rect_vit_ms": ms}),
            "info": {"rect_frames": t16, "rect_grid_shw": list(hw)},
        }

    if "dense_t16" in want:
        t16 = min(T, 16)
        idx16 = uniform_frame_indices(T, t16)
        fr16 = frames_512[idx16]
        (tok, ds, coords), ms = timed(device, lambda: backend.encode_dense(fr16))
        pv.static_arms["dense_t16"] = {
            "tok": tok, "ds": ds, "coords": coords, "tpr": 4,
            "fixed": (t16, 2 * g, 2 * g) if args.fixed_mrope_extent else None,
            "stages": _fe({"decode_ms": dec_ms, "dense_vit_ms": ms}),
            "info": {"dense_frames": t16},
        }

    if "sparse_sobel_b_t64" in want:
        assert pv.sobel_energy is not None
        mask, r_ms = timed(device, lambda: mask_sobel_b(pv.sobel_energy, K, valid_mask=valid.to(device)).cpu())
        (tok, ds, coords), v_ms = timed(device, lambda: backend.encode_sparse(frames_512, mask))
        pv.static_arms["sparse_sobel_b_t64"] = {
            "tok": tok, "ds": ds, "coords": coords, "tpr": 4, "fixed": fixed,
            "stages": _fe({"decode_ms": dec_ms, "sensor_ms": pv.sensor_ms, "route_ms": r_ms, "sparse_vit_ms": v_ms}),
            "info": {"mask_hex": pack_mask_hex(mask), "unique_frames": int(mask.any(dim=1).sum().item())},
        }

    if "hybrid_mem_delta_t64" in want:
        assert pv.z_periph is not None and pv.sobel_energy is not None
        (mask, hinfo), r_ms = timed(
            device,
            lambda: build_hybrid_mem_delta_mask(
                pv.z_periph, pv.sobel_energy, pv.static_sobel, valid.to(device), K,
                grid_h=g, grid_w=g, kf_frac=args.kf_frac, horiz_smooth=args.horiz_smooth,
            ),
        )
        mask_cpu = mask.cpu()
        (tok, ds, coords), v_ms = timed(device, lambda: backend.encode_sparse(frames_512, mask_cpu))
        pv.static_arms["hybrid_mem_delta_t64"] = {
            "tok": tok, "ds": ds, "coords": coords, "tpr": 4, "fixed": fixed,
            "stages": _fe({"decode_ms": dec_ms, "periph_ms": pv.periph_ms, "sensor_ms": pv.sensor_ms,
                           "route_ms": r_ms, "sparse_vit_ms": v_ms}),
            "info": {"mask_hex": pack_mask_hex(mask_cpu), **hinfo},
        }

    return pv


def _record_from_scored(
    item: Any,
    arm: str,
    n_visual_tokens: int,
    stages: dict[str, float],
    llm_ms: float,
    scored: dict[str, Any],
    args: argparse.Namespace,
    backend_name: str,
    info: dict[str, Any],
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "example_id": item.example_id,
        "video_id": item.video_id,
        "dataset": item.dataset,
        "task": item.task,
        "arm": arm,
        "n_visual_tokens": int(n_visual_tokens),
        "num_frames": int(args.num_frames),
        "backend": backend_name,
    }
    if item.direct:
        text = str(scored.get("text", ""))
        dm = p15.direct_metrics(item.answers, text)
        rec.update({
            "eval_method": "containment_match",
            "pred_text": text,
            "answer_text": item.answer_text,
            "correct": int(dm["correct"]),
            "boundary_correct": int(dm["boundary_correct"]),
            "unicode_exact": int(dm["unicode_exact"]),
            "char_edit_sim": float(dm["char_edit_sim"]),
            "is_empty_pred": bool(dm["is_empty_pred"]),
            "num_generated_tokens": int(scored.get("num_generated_tokens", 0)),
            "hit_max_tokens": bool(scored.get("hit_max_tokens", False)),
        })
    else:
        m = oracle_mod.mcq_metrics(scored["logprobs"], item.answer_idx)
        rec.update({
            "eval_method": "mcq_loglik",
            "answer_idx": item.answer_idx,
            "pred_idx": m["pred_idx"],
            "correct": int(m["correct"]),
            "margin": m["margin"],
            "cand_nll": m["cand_nll"],
            "logprobs": m["logprobs"],
            "scoring_protocol": scored.get("scoring_protocol", SCORING_PROTOCOL),
        })
        for k in ("candidate_prob_mass", "is_tie"):
            if k in scored:
                rec[k] = scored[k]
    st = {k: float(stages.get(k, 0.0)) for k in STAGE_KEYS}
    st["llm_ms"] = float(llm_ms)
    rec.update(st)
    rec["wall_clock_ms"] = st["frontend_ms"] + float(llm_ms)
    rec.update(p2f._jsonable(info))
    return rec


def evaluate_item(
    item: Any,
    pv: PreparedVideo,
    arms: Sequence[str],
    backend: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, Any]]:
    T, g, K = args.num_frames, args.grid, int(args.k_regions)
    full_thw = (T, 2 * g, 2 * g)
    fixed = full_thw if args.fixed_mrope_extent else None
    want = set(arms)
    recs: list[dict[str, Any]] = []

    # 1. Score query-agnostic arms
    for arm in arms:
        if arm not in pv.static_arms:
            continue
        a = pv.static_arms[arm]
        n_tok = int(a["tok"].shape[0] * a["tpr"])
        if item.direct:
            out, ms = timed(device, lambda a=a: backend.generate_direct(
                item, a["tok"], a["ds"], a["coords"], a["tpr"], args.max_new_tokens, a["fixed"]
            ))
        else:
            out, ms = timed(device, lambda a=a: backend.score_mcq(
                item, a["tok"], a["ds"], a["coords"], a["tpr"], a["fixed"]
            ))
        recs.append(_record_from_scored(item, arm, n_tok, a["stages"], ms, out, args, backend.name, a["info"]))

    # 2. Run Pass 1 Coarse Scout ONCE per question (shared by coarse_scout & all scout_zoom_* arms)
    if bool(want & set(SCOUT_ARMS)):
        assert pv.scout_rect is not None
        sr = backend.run_scout(
            item, pv.scout_rect, sink_beta=args.sink_beta,
            need_direct_gen=("coarse_scout_t64" in want), max_new_tokens=args.max_new_tokens,
        )
        scout_reg = upsample_scout_attention_to_regions(
            sr.scores_shw.to(device), T, grid_h=g, grid_w=g, valid_mask=pv.valid.to(device), temporal_stride=2, content_only=True
        )
        if "coarse_scout_t64" in want:
            scored = sr.gen_out if item.direct else sr.mcq_out
            assert scored is not None
            st = _fe({"decode_ms": pv.decode_ms, "scout_vit_ms": sr.scout_vit_ms})
            recs.append(_record_from_scored(
                item, "coarse_scout_t64", sr.n_visual_tokens, st, sr.scout_llm_ms, scored,
                args, backend.name, dict(sr.diag),
            ))

        for arm, bu_frac, bu_policy in (
            ("scout_zoom_bu50_t64", 0.5, "hybrid"),
            ("scout_zoom_sobel_bu50_t64", 0.5, "sobel_b"),
            ("scout_zoom_td100_t64", 0.0, "hybrid"),
        ):
            if arm not in want:
                continue
            assert pv.sobel_energy is not None
            uses_periph = bu_frac > 0 and bu_policy == "hybrid"
            z_p = pv.z_periph if uses_periph else None
            (mask, zinfo), r_ms = timed(
                device,
                lambda bf=bu_frac, bp=bu_policy, zp=z_p: build_retroactive_zoom_mask(
                    scout_reg, zp, pv.sobel_energy, pv.static_sobel, pv.valid.to(device), K,
                    bu_frac=bf, bu_policy=bp, grid_h=g, grid_w=g, kf_frac_bu=args.kf_frac,
                    detail_tie_weight=args.detail_tie_weight, horiz_smooth=args.zoom_horiz_smooth,
                ),
            )
            mask_cpu = mask.cpu()
            (tok, ds, coords), v_ms = timed(device, lambda m=mask_cpu: backend.encode_sparse(pv.frames_512, m))
            st = _fe({
                "decode_ms": pv.decode_ms,
                "periph_ms": pv.periph_ms if uses_periph else 0.0,
                "sensor_ms": pv.sensor_ms,
                "scout_vit_ms": sr.scout_vit_ms,
                "scout_llm_ms": sr.scout_llm_ms,
                "route_ms": r_ms,
                "sparse_vit_ms": v_ms,
            })
            if item.direct:
                out, ms = timed(device, lambda: backend.generate_direct(item, tok, ds, coords, 4, args.max_new_tokens, fixed))
            else:
                out, ms = timed(device, lambda: backend.score_mcq(item, tok, ds, coords, 4, fixed))
            info = {"mask_hex": pack_mask_hex(mask_cpu), **sr.diag, **zinfo}
            recs.append(_record_from_scored(item, arm, int(tok.shape[0] * 4), st, ms, out, args, backend.name, info))

        if "scout_kf_t64" in want:
            (mask, kinfo), r_ms = timed(
                device,
                lambda: build_scout_keyframe_mask(scout_reg, pv.valid.to(device), K, grid_h=g, grid_w=g),
            )
            mask_cpu = mask.cpu()
            (tok, ds, coords), v_ms = timed(device, lambda: backend.encode_sparse(pv.frames_512, mask_cpu))
            st = _fe({
                "decode_ms": pv.decode_ms,
                "scout_vit_ms": sr.scout_vit_ms,
                "scout_llm_ms": sr.scout_llm_ms,
                "route_ms": r_ms,
                "sparse_vit_ms": v_ms,
            })
            if item.direct:
                out, ms = timed(device, lambda: backend.generate_direct(item, tok, ds, coords, 4, args.max_new_tokens, fixed))
            else:
                out, ms = timed(device, lambda: backend.score_mcq(item, tok, ds, coords, 4, fixed))
            info = {"mask_hex": pack_mask_hex(mask_cpu), **sr.diag, **kinfo}
            recs.append(_record_from_scored(item, "scout_kf_t64", int(tok.shape[0] * 4), st, ms, out, args, backend.name, info))

        if "scout_kf_bu50_t64" in want:
            assert pv.sobel_energy is not None
            (mask, kinfo), r_ms = timed(
                device,
                lambda: build_scout_kf_delta_mask(
                    scout_reg, pv.sobel_energy, pv.valid.to(device), K,
                    kf_frac=args.kf_frac, grid_h=g, grid_w=g,
                ),
            )
            mask_cpu = mask.cpu()
            (tok, ds, coords), v_ms = timed(device, lambda m=mask_cpu: backend.encode_sparse(pv.frames_512, m))
            st = _fe({
                "decode_ms": pv.decode_ms,
                "periph_ms": 0.0,
                "sensor_ms": pv.sensor_ms,
                "scout_vit_ms": sr.scout_vit_ms,
                "scout_llm_ms": sr.scout_llm_ms,
                "route_ms": r_ms,
                "sparse_vit_ms": v_ms,
            })
            if item.direct:
                out, ms = timed(device, lambda: backend.generate_direct(item, tok, ds, coords, 4, args.max_new_tokens, fixed))
            else:
                out, ms = timed(device, lambda: backend.score_mcq(item, tok, ds, coords, 4, fixed))
            info = {"mask_hex": pack_mask_hex(mask_cpu), **sr.diag, **kinfo}
            recs.append(_record_from_scored(item, "scout_kf_bu50_t64", int(tok.shape[0] * 4), st, ms, out, args, backend.name, info))

    return recs


# --------------------------------------------------------------------------------------
# Summary & Paired Video-Clustered Bootstrap
# --------------------------------------------------------------------------------------


def _mean(rs: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rs if r.get(key) is not None and math.isfinite(float(r[key]))]
    return statistics.fmean(vals) if vals else None


def _median(rs: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rs if r.get(key) is not None and math.isfinite(float(r[key]))]
    return statistics.median(vals) if vals else None


def summarize(records: Sequence[dict[str, Any]], arms: Sequence[str], direct: bool, n_boot: int, seed: int) -> dict[str, Any]:
    primary = "boundary_correct" if direct else "correct"
    metrics = DIRECT_METRICS if direct else MCQ_METRICS
    by_arm = {a: [r for r in records if r["arm"] == a] for a in arms}

    rows = []
    for a in arms:
        rs = by_arm[a]
        if not rs:
            continue
        row: dict[str, Any] = {
            "arm": a,
            "n": len(rs),
            "tokens": _mean(rs, "n_visual_tokens"),
            "frontend_ms": _median(rs, "frontend_ms"),
            "llm_ms": _median(rs, "llm_ms"),
            "wall_clock_ms": _median(rs, "wall_clock_ms"),
            "scout_vit_ms": _median(rs, "scout_vit_ms"),
            "scout_llm_ms": _median(rs, "scout_llm_ms"),
            "periph_ms": _median(rs, "periph_ms"),
            "sparse_vit_ms": _median(rs, "sparse_vit_ms"),
            "attn_entropy_norm": _mean(rs, "attn_entropy_norm"),
            "attn_peak_ratio": _mean(rs, "attn_peak_ratio"),
            "unique_frames": _mean(rs, "unique_frames") or _mean(rs, "total_unique_frames"),
        }
        for m in metrics:
            row[m] = _mean(rs, m)
        rows.append(row)

    # Per-task breakdown
    tasks = sorted({str(r["task"]) for r in records})
    per_task: dict[str, dict[str, dict[str, Any]]] = {}
    for t in tasks:
        per_task[t] = {}
        for a in arms:
            rs = [r for r in by_arm[a] if str(r["task"]) == t]
            if rs:
                per_task[t][a] = {"n": len(rs), primary: _mean(rs, primary)}

    # Key paired video-clustered bootstrap comparisons
    pairs = [
        ("hybrid_mem_delta_t64", "rect_dense_t4"),
        ("hybrid_mem_delta_t64", "rect_dense_t16_lo"),
        ("hybrid_mem_delta_t64", "sparse_sobel_b_t64"),
        ("hybrid_mem_delta_t64", "dense_t16"),
        ("scout_zoom_bu50_t64", "rect_dense_t4"),
        ("scout_zoom_bu50_t64", "sparse_sobel_b_t64"),
        ("scout_zoom_bu50_t64", "coarse_scout_t64"),
        ("scout_zoom_bu50_t64", "hybrid_mem_delta_t64"),
        ("scout_zoom_bu50_t64", "dense_t16"),
        ("scout_zoom_sobel_bu50_t64", "rect_dense_t4"),
        ("scout_zoom_sobel_bu50_t64", "rect_dense_t16_lo"),
        ("scout_zoom_sobel_bu50_t64", "sparse_sobel_b_t64"),
        ("scout_zoom_sobel_bu50_t64", "coarse_scout_t64"),
        ("scout_zoom_sobel_bu50_t64", "scout_zoom_bu50_t64"),
        ("scout_zoom_sobel_bu50_t64", "scout_zoom_td100_t64"),
        ("scout_zoom_sobel_bu50_t64", "dense_t16"),
        ("scout_zoom_td100_t64", "rect_dense_t4"),
        ("scout_zoom_td100_t64", "sparse_sobel_b_t64"),
        ("scout_zoom_td100_t64", "coarse_scout_t64"),
        ("scout_zoom_td100_t64", "scout_kf_t64"),
        ("scout_zoom_td100_t64", "dense_t16"),
        ("scout_kf_t64", "rect_dense_t4"),
        ("scout_kf_t64", "sparse_sobel_b_t64"),
        ("scout_kf_t64", "dense_t16"),
        ("scout_kf_bu50_t64", "rect_dense_t4"),
        ("scout_kf_bu50_t64", "rect_dense_t16_lo"),
        ("scout_kf_bu50_t64", "sparse_sobel_b_t64"),
        ("scout_kf_bu50_t64", "coarse_scout_t64"),
        ("scout_kf_bu50_t64", "scout_kf_t64"),
        ("scout_kf_bu50_t64", "scout_zoom_bu50_t64"),
        ("scout_kf_bu50_t64", "scout_zoom_sobel_bu50_t64"),
        ("scout_kf_bu50_t64", "dense_t16"),
        ("coarse_scout_t64", "rect_dense_t4"),
        ("coarse_scout_t64", "dense_t16"),
        ("dense_t16", "rect_dense_t4"),
    ]
    comps = []
    for a, b in pairs:
        if not by_arm.get(a) or not by_arm.get(b):
            continue
        ra = [{**r, "correct": r.get(primary, 0)} for r in by_arm[a]]
        rb = [{**r, "correct": r.get(primary, 0)} for r in by_arm[b]]
        try:
            ci = paired_video_bootstrap_ci(ra, rb, n_boot=n_boot, seed=seed)
            comps.append({"a": a, "b": b, "metric": primary, **ci})
        except ValueError:
            pass

    return {"primary_metric": primary, "arms": rows, "per_task": per_task, "comparisons": comps}


def format_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    primary = summary["primary_metric"]
    lines = [
        f"# Phase 3 Long-Video Foveation Evaluation ({meta['backend']}, T={meta['num_frames']}, K={meta['k_regions']})",
        "",
        f"- items: {meta['n_items']} / videos: {meta['n_videos']}; direct={meta['direct']}; wall_s={meta['wall_s']:.1f}",
        "",
        "## Arms",
        "",
        f"| Arm | N | Tokens | {primary} | frontend ms | llm ms | wall ms | attn ent | attn peak | uniq frames |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def f(v: Any, fmt: str = ".3f") -> str:
        return "-" if v is None else format(float(v), fmt)
    for r in summary["arms"]:
        lines.append(
            f"| {r['arm']} | {r['n']} | {f(r['tokens'], '.0f')} | {f(r.get(primary))} | "
            f"{f(r['frontend_ms'], '.1f')} | {f(r['llm_ms'], '.1f')} | {f(r['wall_clock_ms'], '.1f')} | "
            f"{f(r['attn_entropy_norm'], '.3f')} | {f(r['attn_peak_ratio'], '.2f')} | {f(r['unique_frames'], '.1f')} |"
        )
    lines += [
        "",
        f"## Paired video-clustered bootstrap ({primary}, A - B)",
        "",
        "| A | B | Mean A | Mean B | Diff | CI95 | P(<=0) | V | Q |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for c in summary["comparisons"]:
        lines.append(
            f"| {c['a']} | {c['b']} | {c['acc_a']:.3f} | {c['acc_b']:.3f} | {c['diff']:+.3f} | "
            f"[{c['ci95_lo']:+.3f}, {c['ci95_hi']:+.3f}] | {c['p_le_0']:.3f} | {c['n_videos']} | {c['n_questions']} |"
        )
    if summary["per_task"]:
        arm_names = [r["arm"] for r in summary["arms"]]
        lines += ["", f"## Per-task ({primary})", "", "| Task | N | " + " | ".join(arm_names) + " |",
                  "|---|---:|" + "|".join("---:" for _ in arm_names) + "|"]
        for t, amap in summary["per_task"].items():
            n_t = next((v["n"] for v in amap.values()), 0)
            vals = [f(amap.get(a, {}).get(primary)) for a in arm_names]
            lines.append(f"| {t} | {n_t} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=str, default=None)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    ap.add_argument("--tasks", type=str, default=None, help="Optional comma-separated task filter")
    ap.add_argument("--max-examples", type=int, default=200)
    ap.add_argument("--direct-recognition", action="store_true")
    ap.add_argument("--num-frames", type=int, default=64)
    ap.add_argument("--k-regions", type=int, default=256)
    ap.add_argument("--native-size", type=int, default=512)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--scout-tpf", type=int, default=16, help="Target tokens per temporal pair in coarse scout")
    ap.add_argument("--kf-frac", type=float, default=0.5)
    ap.add_argument("--horiz-smooth", type=float, default=0.15)
    ap.add_argument("--zoom-horiz-smooth", type=float, default=0.20)
    ap.add_argument("--detail-tie-weight", type=float, default=0.20)
    ap.add_argument("--sink-beta", type=float, default=0.5)
    ap.add_argument("--attn-layers", type=str, default=None, help="Optional comma-separated decoder layer indices")
    ap.add_argument("--periph-chunk", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--fixed-mrope-extent", action="store_true", default=True)
    ap.add_argument("--no-fixed-mrope-extent", dest="fixed_mrope_extent", action="store_false")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run-stub", action="store_true")
    ap.add_argument("--stub-dim", type=int, default=32)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device("cpu" if args.dry_run_stub else args.device)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in DEFAULT_ARMS]
    if bad:
        raise SystemExit(f"unknown arm(s) {bad}; valid: {list(DEFAULT_ARMS)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "long_video_records.jsonl"

    items = load_eval_items(args)
    if not items:
        raise SystemExit("no evaluation items matched")
    direct = bool(items[0].direct)
    groups = p2f.group_by_video(items)

    existing = p2f.read_records(rec_path) if args.resume else []
    done = {(str(r["example_id"]), str(r["arm"])) for r in existing}
    if not args.resume and rec_path.exists():
        rec_path.unlink()

    backend = build_backend(args, device)
    sensor = MotionCompensatedSobelSensor(grid_h=args.grid, grid_w=args.grid).to(device).eval()

    t0 = time.perf_counter()
    records = list(existing)
    n_written = 0
    with rec_path.open("a", encoding="utf-8", newline="\n") as fh:
        for gi, grp in enumerate(groups):
            pending_items = [it for it in grp if any((it.example_id, a) not in done for a in arms)]
            if not pending_items:
                continue
            need_arms = [a for a in arms if any((it.example_id, a) not in done for it in pending_items)]
            pv = prepare_video(grp[0], need_arms, backend, sensor, args, device)
            for it in pending_items:
                it_arms = [a for a in arms if (it.example_id, a) not in done]
                new_recs = evaluate_item(it, pv, it_arms, backend, args, device)
                for r in new_recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    records.append(r)
                    done.add((str(r["example_id"]), str(r["arm"])))
                    n_written += 1
            fh.flush()
            if (gi + 1) % 10 == 0 or (gi + 1) == len(groups):
                print(f"[{gi + 1}/{len(groups)} videos] records={len(records)} (+{n_written} new) elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    wall_s = time.perf_counter() - t0
    summary = summarize(records, arms, direct, args.n_boot, args.seed)
    meta = {
        "backend": backend.name,
        "num_frames": args.num_frames,
        "k_regions": args.k_regions,
        "n_items": len(items),
        "n_videos": len(groups),
        "direct": direct,
        "wall_s": wall_s,
        "arms": arms,
        "tasks": args.tasks,
        "args": vars(args),
    }
    (out_dir / "long_video_summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = format_markdown(summary, meta)
    (out_dir / "long_video_summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
