"""First-order Taylor oracle for distilling the router from a VLM teacher."""

from .taylor import (
    PeripheralToFovealProjector,
    Qwen3VLTaylorOracle,
    compute_taylor_loss_impact,
    fit_projector,
    router_distillation_loss,
)

__all__ = [
    "PeripheralToFovealProjector",
    "fit_projector",
    "compute_taylor_loss_impact",
    "router_distillation_loss",
    "Qwen3VLTaylorOracle",
]
