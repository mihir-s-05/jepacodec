"""Synthetic diagnostic benchmarks and real-video QA loaders for the Phase 0 foveal router."""

from __future__ import annotations

from .real_video import (
    MME_DEV_TASKS,
    MME_EVAL_TASKS,
    MVBENCH_EVAL_TASKS,
    MVBENCH_TASK_SOURCES,
    VideoQAExample,
    build_mme_videoocr_manifest,
    build_mvbench_manifest,
    decode_video_frames,
    letterbox_frames,
    load_manifest,
    paired_video_bootstrap_ci,
    save_manifest,
)
from .synthetic_slices import (
    SLICE_IDS,
    DiagnosticClip,
    compute_s3_decomposed_metrics,
    generate_diagnostic_suite,
    generate_handheld_foliage_clip,
    generate_micro_events_clip,
    generate_recurring_cuts_clip,
    generate_relocated_object_clip,
    generate_slice,
)

SLICE_GENERATORS = {
    "micro_events": generate_micro_events_clip,
    "handheld_foliage": generate_handheld_foliage_clip,
    "recurring_cuts": generate_recurring_cuts_clip,
    "relocated_object": generate_relocated_object_clip,
}

__all__ = [
    "SLICE_IDS",
    "SLICE_GENERATORS",
    "DiagnosticClip",
    "generate_micro_events_clip",
    "generate_handheld_foliage_clip",
    "generate_recurring_cuts_clip",
    "generate_relocated_object_clip",
    "generate_slice",
    "generate_diagnostic_suite",
    "compute_s3_decomposed_metrics",
    "MME_EVAL_TASKS",
    "MME_DEV_TASKS",
    "MVBENCH_EVAL_TASKS",
    "MVBENCH_TASK_SOURCES",
    "VideoQAExample",
    "build_mme_videoocr_manifest",
    "build_mvbench_manifest",
    "save_manifest",
    "load_manifest",
    "decode_video_frames",
    "letterbox_frames",
    "paired_video_bootstrap_ci",
]
