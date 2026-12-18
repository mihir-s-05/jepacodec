"""First-order Taylor oracle for distilling the router from a VLM teacher."""

from .taylor import (
    InterventionReport,
    PeripheralToFovealProjector,
    Qwen3VLTaylorOracle,
    compute_taylor_loss_impact,
    fit_projector,
    mrope_position_ids_from_coords,
    router_distillation_loss,
    run_taylor_intervention_validation,
    sort_visual_tokens_raster,
    spearman_corr,
)

__all__ = [
    "PeripheralToFovealProjector",
    "fit_projector",
    "compute_taylor_loss_impact",
    "router_distillation_loss",
    "spearman_corr",
    "InterventionReport",
    "run_taylor_intervention_validation",
    "mrope_position_ids_from_coords",
    "sort_visual_tokens_raster",
    "Qwen3VLTaylorOracle",
]
