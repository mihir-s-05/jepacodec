"""Sparse native-resolution foveal ViT over the routed macro-regions."""

from .sparse_vit import (
    FovealOutput,
    SparseFovealViT,
    build_block_diagonal_mask,
    evaluate_sparse_retention,
    extract_region_patches,
)

__all__ = [
    "FovealOutput",
    "SparseFovealViT",
    "extract_region_patches",
    "evaluate_sparse_retention",
    "build_block_diagonal_mask",
]
