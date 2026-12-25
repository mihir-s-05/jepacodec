"""Zero-dependency pure PyTorch LoRA primitives for Stage 2 foveated VLM fine-tuning."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "LoRALinear",
    "inject_lora",
    "load_lora_state_dict",
    "lora_state_dict",
]


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen :class:`nn.Linear` layer.

    Keeps trainable factors ``lora_A`` and ``lora_B`` in ``float32`` to avoid low-precision
    optimizer drift under bf16/fp16 training; ``lora_B`` is zero-initialized so step 0 is an
    exact identity with respect to ``base``.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base).__name__}")
        if int(r) < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r}")
        if float(dropout) < 0.0 or float(dropout) >= 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.drop: nn.Module = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling
        return base_out + delta.to(base_out.dtype)

    def merge_to_base(self) -> nn.Linear:
        """Return a plain :class:`nn.Linear` with the LoRA update merged into ``base``."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
            merged.weight.copy_(
                self.base.weight.detach()
                + delta.to(device=self.base.weight.device, dtype=self.base.weight.dtype)
            )
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias.detach())
        return merged


def inject_lora(
    root: nn.Module,
    target_names: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> list[str]:
    """Freeze ``root`` and wrap matching leaf :class:`nn.Linear` modules with :class:`LoRALinear`.

    Returns the sorted list of replaced module paths.
    """
    for p in root.parameters():
        p.requires_grad_(False)

    targets = set(target_names)
    replaced: list[str] = []
    for parent_name, parent_mod in list(root.named_modules()):
        if isinstance(parent_mod, LoRALinear):
            continue
        for child_name, child_mod in list(parent_mod.named_children()):
            if child_name not in targets:
                continue
            if isinstance(child_mod, LoRALinear) or not isinstance(child_mod, nn.Linear):
                continue
            wrapped = LoRALinear(child_mod, r=r, alpha=alpha, dropout=dropout)
            setattr(parent_mod, child_name, wrapped)
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            replaced.append(full_name)
    return sorted(replaced)


def _lora_param_map(root: nn.Module) -> dict[str, nn.Parameter]:
    params: dict[str, nn.Parameter] = {}
    for mod_name, mod in root.named_modules():
        if not isinstance(mod, LoRALinear):
            continue
        prefix = f"{mod_name}." if mod_name else ""
        params[f"{prefix}lora_A"] = mod.lora_A
        params[f"{prefix}lora_B"] = mod.lora_B
    return params


def lora_state_dict(root: nn.Module) -> dict[str, Tensor]:
    """Extract detached CPU copies of ONLY ``lora_A`` and ``lora_B`` tensors."""
    return {k: v.detach().cpu().clone() for k, v in _lora_param_map(root).items()}


def load_lora_state_dict(root: nn.Module, state: Mapping[str, Tensor]) -> None:
    """Load ONLY ``lora_A`` and ``lora_B`` tensors into matching :class:`LoRALinear` modules.

    Raises :class:`KeyError` on missing or unexpected keys and :class:`ValueError` on shape
    mismatches.
    """
    expected = _lora_param_map(root)
    exp_keys = set(expected.keys())
    got_keys = set(state.keys())
    missing = sorted(exp_keys - got_keys)
    unexpected = sorted(got_keys - exp_keys)
    if missing:
        raise KeyError(f"Missing LoRA state keys: {missing[:8]}")
    if unexpected:
        raise KeyError(f"Unexpected LoRA state keys: {unexpected[:8]}")
    with torch.no_grad():
        for k in sorted(exp_keys):
            target = expected[k]
            src = state[k]
            if tuple(src.shape) != tuple(target.shape):
                raise ValueError(
                    f"LoRA shape mismatch for {k!r}: expected {tuple(target.shape)}, got {tuple(src.shape)}"
                )
            target.copy_(src.to(device=target.device, dtype=target.dtype))
