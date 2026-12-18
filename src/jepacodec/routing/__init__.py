"""Tri-signal median cut-gated router (arms A-*, B, D, E-lite, E)."""

from .router import (
    DETERMINISTIC_ARMS,
    SUPPORTED_ARMS,
    OnlineSignalNormalizer,
    RoutingOutput,
    TriSignalRouter,
)

__all__ = [
    "RoutingOutput",
    "OnlineSignalNormalizer",
    "TriSignalRouter",
    "SUPPORTED_ARMS",
    "DETERMINISTIC_ARMS",
]
