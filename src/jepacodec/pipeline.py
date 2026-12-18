"""Phase 0 streaming pipeline: sensors -> peripheral JEPA -> memory -> router -> fovea.

One ``Phase0Pipeline`` instance processes a video as a stream of chunks
``[B, T, 3, H, W]`` and keeps the cross-chunk state (Sobel previous frame, JEPA
history latent, surprise memory, router normalizer statistics and staleness).

Per arm, only the signals the arm actually uses are computed, so wall-clock
benchmarks reflect real arm costs:

=====================  ==============  ======================  ============
arm                    Sobel sensor    peripheral + predictor  memory
=====================  ==============  ======================  ============
``A-dense`` / ``A-*``  no              no                      no
``B``                  yes             no                      no
``D``                  yes             yes                     no
``E-lite``             yes             yes                     cosine bank
``E-scene``            yes             yes                     scene memory
``E``                  yes             yes                     Titans MAC
=====================  ==============  ======================  ============

Skipped signals are returned as zero tensors (``mem_*`` as ``None``).  Pass
``compute_unused_signals=True`` to compute every available signal anyway (diagnostics);
routing still only uses the arm's own signals.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch import Tensor

from .config import Phase0Config
from .foveal.sparse_vit import FovealOutput, SparseFovealViT
from .memory.cosine_bank import CosineNoveltyBank
from .memory.scene_memory import SceneConditionedMemory
from .peripheral.encoder import PeripheralEncoder
from .peripheral.predictor import JEPATemporalPredictor
from .routing.router import DETERMINISTIC_ARMS, RoutingOutput, TriSignalRouter
from .sensors.sobel import MotionCompensatedSobelSensor

__all__ = ["PipelineChunkOutput", "Phase0Pipeline", "resolve_memory_kind"]

_MEMORY_ARMS = ("E", "E-lite", "E-scene")


@dataclass
class PipelineChunkOutput:
    """Everything the pipeline produced for one chunk.

    Attributes:
        routing: router output (scores, Top-K indices, selected mask, ...).
        foveal: foveal tokens of the ``K`` selected regions.
        sobel_energy: ``[B, T, R]`` raw motion-compensated Sobel energy (zeros if unused).
        jepa_error: ``[B, T, R]`` raw JEPA prediction error (zeros if unused).
        mem_surprise: ``[B, T, R]`` raw memory surprise, or ``None`` without memory.
        mem_readout: ``[B, M, mem_dim]`` memory readout tokens, or ``None`` without memory.
        peripheral_summary: ``[B, T, D_periph]`` per-frame mean of the region latents
            (zeros if the peripheral stream is unused).
    """

    routing: RoutingOutput
    foveal: FovealOutput
    sobel_energy: Tensor
    jepa_error: Tensor
    mem_surprise: Tensor | None
    mem_readout: Tensor | None
    peripheral_summary: Tensor


def resolve_memory_kind(cfg: Phase0Config) -> str:
    """Memory implied by the config: ``"none" | "cosine" | "titans" | "scene"``.

    The router arm is authoritative: only ``E`` / ``E-lite`` / ``E-scene`` use memory.
    ``E-lite`` is the cosine novelty bank and ``E-scene`` the scene-conditioned memory by
    definition; ``E`` uses Titans MAC unless ``memory.kind`` is explicitly ``"cosine"``.
    ``memory.kind == "none"`` disables memory for any arm (ablation).
    """
    arm = cfg.router.arm
    kind = cfg.memory.kind
    if arm not in _MEMORY_ARMS or kind == "none":
        return "none"
    if arm == "E-lite":
        return "cosine"
    if arm == "E-scene":
        return "scene"
    return "cosine" if kind == "cosine" else "titans"


def _build_titans(cfg: Phase0Config) -> nn.Module:
    """Lazily construct ``TitansMACMemory`` (tolerant to minor constructor differences)."""
    from .memory.titans_mac import TitansMACMemory  # noqa: PLC0415 - optional module

    in_dim = cfg.peripheral.embed_dim
    if hasattr(TitansMACMemory, "from_config"):
        return TitansMACMemory.from_config(cfg.memory, embed_dim=in_dim, grid=cfg.grid)
    try:
        params = inspect.signature(TitansMACMemory.__init__).parameters
    except (TypeError, ValueError):  # pragma: no cover
        params = {}
    if "embed_dim" in params:
        m = cfg.memory
        return TitansMACMemory(
            embed_dim=in_dim,
            mem_dim=m.mem_dim,
            hidden_dim=m.hidden_dim,
            grid_h=cfg.grid.grid_h,
            grid_w=cfg.grid.grid_w,
            num_readout_tokens=m.num_readout_tokens,
        )
    if "in_dim" in params:
        return TitansMACMemory(cfg.memory, in_dim=in_dim)
    return TitansMACMemory(cfg.memory)


def _memory_step(memory: nn.Module, z: Tensor) -> tuple[Tensor, Tensor | None]:
    """Run one chunk through a memory module; returns ``(surprise, readout)``."""
    fn = getattr(memory, "step_chunk", None) or memory
    out = fn(z)
    if isinstance(out, dict):
        return out["surprise"], out.get("readout")
    if isinstance(out, (tuple, list)):
        return out[0], (out[1] if len(out) > 1 else None)
    return out.surprise, getattr(out, "readout", None)


def _memory_reset(memory: nn.Module, batch_size: int, device: torch.device) -> None:
    reset = getattr(memory, "reset", None)
    if reset is None:
        return
    try:
        reset(batch_size, device)
    except TypeError:
        reset()


class Phase0Pipeline(nn.Module):
    """Stateful streaming Phase 0 pipeline for one router arm.

    Args:
        cfg: full ``Phase0Config``; ``cfg.router.arm`` selects the arm.
        attn_impl: foveal per-frame attention implementation (``"mask"`` | ``"padded"`` |
            ``"flash_varlen"``).
        robust_norm: median/IQR online normalization in the router.
        compute_unused_signals: compute every available signal even if the arm ignores it.
    """

    def __init__(
        self,
        cfg: Phase0Config | None = None,
        attn_impl: str = "padded",
        robust_norm: bool = False,
        compute_unused_signals: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg or Phase0Config()
        g = self.cfg.grid
        self.arm = self.cfg.router.arm
        self.compute_unused_signals = bool(compute_unused_signals)
        self.memory_kind = resolve_memory_kind(self.cfg)

        deterministic = self.arm in DETERMINISTIC_ARMS
        self.uses_sobel = (not deterministic) or self.compute_unused_signals
        self.uses_peripheral = self.arm in ("D", "E-lite", "E-scene", "E") or self.compute_unused_signals
        self.uses_memory = self.memory_kind != "none"

        self.sobel: MotionCompensatedSobelSensor | None = (
            MotionCompensatedSobelSensor(grid_h=g.grid_h, grid_w=g.grid_w) if self.uses_sobel else None
        )
        self.encoder: PeripheralEncoder | None = (
            PeripheralEncoder(self.cfg.peripheral, g) if self.uses_peripheral else None
        )
        self.predictor: JEPATemporalPredictor | None = (
            JEPATemporalPredictor(self.cfg.peripheral, g) if self.uses_peripheral else None
        )
        self.memory: nn.Module | None
        if self.memory_kind == "cosine":
            self.memory = CosineNoveltyBank(self.cfg.memory, in_dim=self.cfg.peripheral.embed_dim)
        elif self.memory_kind == "scene":
            self.memory = SceneConditionedMemory.from_config(
                self.cfg.memory, embed_dim=self.cfg.peripheral.embed_dim, grid=g
            )
        elif self.memory_kind == "titans":
            self.memory = _build_titans(self.cfg)
        else:
            self.memory = None
        self.router = TriSignalRouter(
            self.cfg.router,
            grid_h=g.grid_h,
            grid_w=g.grid_w,
            default_k=g.foveal_regions_per_chunk,
            robust_norm=robust_norm,
        )
        self.fovea = SparseFovealViT(self.cfg.foveal, g, attn_impl=attn_impl)
        self._prev_z: Tensor | None = None

    # ------------------------------------------------------------------ state
    @property
    def num_regions(self) -> int:
        return self.cfg.grid.num_regions

    def _device(self) -> torch.device:
        for p in self.parameters():
            return p.device
        return torch.device("cpu")

    def reset(self, batch_size: int, device: torch.device | str | None = None) -> None:
        """Start a new stream: clear every piece of cross-chunk state."""
        device = torch.device(device) if device is not None else self._device()
        if self.sobel is not None:
            self.sobel.reset()
        self._prev_z = None
        if self.memory is not None:
            _memory_reset(self.memory, batch_size, device)
        self.router.reset(batch_size, device, reset_stats=True)

    # --------------------------------------------------------------- forward
    def process_chunk(self, frames: Tensor, k: int | None = None) -> PipelineChunkOutput:
        """Process one chunk ``[B, T, 3, H, W]`` (RGB in ``[0, 1]``) of the stream.

        Args:
            frames: native-resolution frames.
            k: optional Top-K override (defaults to ``grid.foveal_regions_per_chunk``).
        """
        if frames.dim() != 5 or frames.shape[2] != 3:
            raise ValueError(f"frames must be [B, T, 3, H, W], got {tuple(frames.shape)}")
        B, T = frames.shape[:2]
        R = self.num_regions
        D = self.cfg.peripheral.embed_dim
        zeros = frames.new_zeros(B, T, R)

        # 1) Sobel tripwire.
        if self.uses_sobel and self.sobel is not None:
            sobel_energy = self.sobel(frames).energy
        else:
            sobel_energy = zeros

        # 2) Peripheral encoder + causal JEPA predictor.
        if self.uses_peripheral and self.encoder is not None and self.predictor is not None:
            periph = self.encoder(frames)
            z = periph.region_latents  # [B, T, R, D]
            prev = self._prev_z
            if prev is not None and (prev.shape[0] != B or prev.device != z.device):
                prev = None
            jepa_error = self.predictor(z, prev_z=prev).error
            self._prev_z = z[:, -1].detach()
            peripheral_summary = z.mean(dim=2)
        else:
            z = None
            jepa_error = zeros
            peripheral_summary = frames.new_zeros(B, T, D)

        # 3) Long-term surprise memory.
        mem_surprise: Tensor | None = None
        mem_readout: Tensor | None = None
        if self.memory is not None and z is not None:
            mem_surprise, mem_readout = _memory_step(self.memory, z)

        # 4) Router: only the arm's own signals.
        if self.arm in DETERMINISTIC_ARMS:
            routing = self.router(None, zeros, None, k=k)
        elif self.arm == "B":
            routing = self.router(None, sobel_energy, None, k=k)
        else:
            routing = self.router(
                jepa_error, sobel_energy, mem_surprise if self.uses_memory else None, k=k
            )

        # 5) Sparse foveal encoding of the selected regions.
        foveal = self.fovea(frames, routing.topk_t, routing.topk_r)

        return PipelineChunkOutput(
            routing=routing,
            foveal=foveal,
            sobel_energy=sobel_energy,
            jepa_error=jepa_error,
            mem_surprise=mem_surprise,
            mem_readout=mem_readout,
            peripheral_summary=peripheral_summary,
        )

    forward = process_chunk

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"arm={self.arm!r}, memory={self.memory_kind!r}"

