"""Synthetic diagnostic benchmarks for the Phase 0 foveal router."""

from __future__ import annotations

from .synthetic_slices import (
    SLICE_IDS,
    DiagnosticClip,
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
]
