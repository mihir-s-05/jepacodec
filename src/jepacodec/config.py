"""Shared Phase 0 configuration dataclasses.

These dataclasses are the shared interface contract between the sensor,
peripheral, memory, router and foveal sub-packages. Keep field names and
defaults stable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ROUTER_ARMS: tuple[str, ...] = (
    "A-dense",
    "A-strided-hi-res",
    "A-strided-hi-fps",
    "B",
    "D",
    "E-lite",
    "E-scene",
    "E",
)
PERIPHERAL_BACKBONES: tuple[str, ...] = ("stub", "dinov2_vits14", "dinov3_vits16", "vjepa21_vitb16")
MEMORY_KINDS: tuple[str, ...] = ("none", "cosine", "titans", "scene")
FOVEAL_BACKBONES: tuple[str, ...] = ("stub", "onevision_large", "qwen3_vl_4b")


@dataclass
class GridConfig:
    native_size: int = 512
    peripheral_size: int = 256
    patch_size: int = 16
    grid_h: int = 8
    grid_w: int = 8
    chunk_frames: int = 8
    fps: float = 4.0
    foveal_regions_per_chunk: int = 108
    tokens_per_region: int = 4

    @property
    def num_regions(self) -> int:
        return self.grid_h * self.grid_w


@dataclass
class RouterConfig:
    arm: str = "E"  # one of ROUTER_ARMS
    w_global: float = 1.0
    w_local: float = 1.0
    w_sobel: float = 0.6
    w_mem: float = 0.6
    w_staleness: float = 0.25
    cut_threshold: float = 1.5
    cut_sharpness: float = 4.0
    novelty_floor: float = 0.02
    sobel_threshold: float = 2.0
    mem_threshold: float = 0.25
    mem_sharpness: float = 2.0
    max_staleness: int = 32
    norm_eps: float = 1e-6
    ema_decay: float = 0.95
    # Fraction in [0, 1) of the per-chunk Top-K budget reserved for deterministic,
    # spatially + temporally spread coverage (A-strided-hi-fps priority). 0.0 = off
    # (legacy behaviour); 0.25 enables the coverage reserve.
    coverage_reserve: float = 0.0

    def __post_init__(self) -> None:
        if self.arm not in ROUTER_ARMS:
            raise ValueError(f"RouterConfig.arm={self.arm!r} not in {ROUTER_ARMS}")
        if not 0.0 <= float(self.coverage_reserve) < 1.0:
            raise ValueError(f"RouterConfig.coverage_reserve={self.coverage_reserve!r} not in [0, 1)")


@dataclass
class PeripheralConfig:
    backbone: str = "stub"  # one of PERIPHERAL_BACKBONES
    model_id: str | None = None
    embed_dim: int = 384
    predictor_layers: int = 4
    predictor_heads: int = 6
    mem_dim: int = 256
    # Untrained predictor == exact persistence; skip the delta transformer at inference.
    persistence_only: bool = True
    # Seed of the deterministic (shared across arms) backbone -> embed_dim projection.
    proj_seed: int = 0

    def __post_init__(self) -> None:
        if self.backbone not in PERIPHERAL_BACKBONES:
            raise ValueError(
                f"PeripheralConfig.backbone={self.backbone!r} not in {PERIPHERAL_BACKBONES}"
            )


@dataclass
class MemoryConfig:
    kind: str = "titans"  # one of MEMORY_KINDS
    mem_dim: int = 256
    hidden_dim: int = 512
    bank_size: int = 4096
    num_readout_tokens: int = 8
    titans_lr: float = 0.015
    titans_momentum: float = 0.5
    titans_forget: float = 0.005
    use_ring_context: bool = True
    # Arm E-scene: scene-conditioned nonparametric memory.
    scene_bank_size: int = 128
    scene_match_threshold: float = 0.85
    scene_search_radius: int = 1

    def __post_init__(self) -> None:
        if self.kind not in MEMORY_KINDS:
            raise ValueError(f"MemoryConfig.kind={self.kind!r} not in {MEMORY_KINDS}")


@dataclass
class FovealConfig:
    backbone: str = "stub"  # one of FOVEAL_BACKBONES
    model_id: str | None = None
    embed_dim: int = 1024
    depth: int = 24
    num_heads: int = 16
    use_per_frame_varlen: bool = True

    def __post_init__(self) -> None:
        if self.backbone not in FOVEAL_BACKBONES:
            raise ValueError(f"FovealConfig.backbone={self.backbone!r} not in {FOVEAL_BACKBONES}")


@dataclass
class Phase0Config:
    grid: GridConfig = field(default_factory=GridConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    peripheral: PeripheralConfig = field(default_factory=PeripheralConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    foveal: FovealConfig = field(default_factory=FovealConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Phase0Config":
        return cls(
            grid=GridConfig(**d.get("grid", {})),
            router=RouterConfig(**d.get("router", {})),
            peripheral=PeripheralConfig(**d.get("peripheral", {})),
            memory=MemoryConfig(**d.get("memory", {})),
            foveal=FovealConfig(**d.get("foveal", {})),
        )


__all__ = [
    "ROUTER_ARMS",
    "PERIPHERAL_BACKBONES",
    "MEMORY_KINDS",
    "FOVEAL_BACKBONES",
    "GridConfig",
    "RouterConfig",
    "PeripheralConfig",
    "MemoryConfig",
    "FovealConfig",
    "Phase0Config",
]
