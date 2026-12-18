"""jepacodec: JEPA-guided foveated video tokenization (Phase 0).

Sub-packages are imported lazily so that sibling modules (router, foveal, ...)
can be developed independently without import-order coupling.
"""

from __future__ import annotations

from .config import (
    FovealConfig,
    GridConfig,
    MemoryConfig,
    PeripheralConfig,
    Phase0Config,
    RouterConfig,
)

__version__ = "0.0.1"

__all__ = [
    "__version__",
    "GridConfig",
    "RouterConfig",
    "PeripheralConfig",
    "MemoryConfig",
    "FovealConfig",
    "Phase0Config",
]
