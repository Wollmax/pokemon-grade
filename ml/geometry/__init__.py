"""Модуль геометрии карт Pokémon (выпрямление перспективы, центровка, кропы)."""

from __future__ import annotations

from ml.geometry.homography import (
    CANONICAL_HEIGHT,
    CANONICAL_SIZE,
    CANONICAL_WIDTH,
    CARD_ASPECT_RATIO,
    DEFAULT_SLAB_INSET_RATIO,
    GeometryError,
    RectificationResult,
    SlabInsetSpec,
    canonical_bbox_to_normalized,
    compute_homography,
    compute_slab_crop_corners,
    extract_card_corners,
    mask_to_normalized_bbox,
    normalized_bbox_to_canonical,
    order_corners,
    project_bbox_to_normalized,
    rectify_card,
    transform_points,
    warp_image,
    warp_mask,
)

__all__ = [
    "CANONICAL_HEIGHT",
    "CANONICAL_SIZE",
    "CANONICAL_WIDTH",
    "CARD_ASPECT_RATIO",
    "DEFAULT_SLAB_INSET_RATIO",
    "GeometryError",
    "RectificationResult",
    "SlabInsetSpec",
    "canonical_bbox_to_normalized",
    "compute_homography",
    "compute_slab_crop_corners",
    "extract_card_corners",
    "mask_to_normalized_bbox",
    "normalized_bbox_to_canonical",
    "order_corners",
    "project_bbox_to_normalized",
    "rectify_card",
    "transform_points",
    "warp_image",
    "warp_mask",
]
