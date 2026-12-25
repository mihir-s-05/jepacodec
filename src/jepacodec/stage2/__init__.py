"""Stage 2: Dual-stream codec-foveated LoRA VLM and distilled ZoomRouter."""

from __future__ import annotations

from jepacodec.stage2.dual_stream import (
    DualStreamConfig,
    DualStreamFoveatedBridge,
    DualStreamTokens,
    ZeroInitStreamAdapter,
    ZoomRouterHead,
    adaptive_token_split,
    zoom_distillation_loss,
)
from jepacodec.stage2.lora import (
    LoRALinear,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
)

__all__ = [
    "DualStreamConfig",
    "DualStreamFoveatedBridge",
    "DualStreamTokens",
    "LoRALinear",
    "ZeroInitStreamAdapter",
    "ZoomRouterHead",
    "adaptive_token_split",
    "inject_lora",
    "load_lora_state_dict",
    "lora_state_dict",
    "zoom_distillation_loss",
]
