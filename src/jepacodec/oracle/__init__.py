"""First-order Taylor oracle for distilling the router from a VLM teacher."""

from .taylor import (
    DEFAULT_SCORING_PROTOCOL,
    SCORING_PROTOCOLS,
    InterventionReport,
    PeripheralToFovealProjector,
    Qwen3VLTaylorOracle,
    compute_taylor_loss_impact,
    extract_choice_letter,
    fit_projector,
    mrope_position_ids_from_coords,
    router_distillation_loss,
    run_taylor_intervention_validation,
    scoring_prefix_and_candidates,
    sort_visual_tokens_raster,
    spearman_corr,
    verify_continuation_tokenization,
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
    "SCORING_PROTOCOLS",
    "DEFAULT_SCORING_PROTOCOL",
    "scoring_prefix_and_candidates",
    "verify_continuation_tokenization",
    "extract_choice_letter",
]
