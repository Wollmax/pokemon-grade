"""Модуль нарезки канонического скана 1500x2100 px на кропы и обратного маппинга координат.

Отвечает за подготовку кропов без потери разрешения для Этапа 4 (детекция дефектов YOLOv11m):
- 4 кропа углов строго 512x512 px (``corner_tl``, ``corner_tr``, ``corner_br``, ``corner_bl``);
- 4 полосы краев (``edge_top``, ``edge_bottom``, ``edge_left``, ``edge_right``);
- перекрывающиеся тайлы поверхности (``surface_r{row}_c{col}``) со 100% покрытием карты;
- точное проецирование локальных координат дефектов (в пикселях кропа и в [0.0, 1.0])
  обратно в ``NormalizedBBox`` целой карты 1500x2100 px.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.geometry.homography import (
    CANONICAL_SIZE,
    GeometryError,
    _validate_image,
    _validate_output_size,
    canonical_bbox_to_normalized,
    normalized_bbox_to_canonical,
)
from shared.contracts import NormalizedBBox

CORNER_CROP_SIZE: int = 512
DEFAULT_EDGE_WIDTH: int = 256
DEFAULT_EDGE_SEGMENT_LENGTH: int = 640
DEFAULT_SURFACE_TILE_SIZE: int = 640
DEFAULT_SURFACE_OVERLAP: float = 0.25


class CropKind(StrEnum):
    """Тип вырезанной области канонического скана."""

    CORNER = "corner"
    EDGE = "edge"
    SURFACE = "surface"


@dataclass(frozen=True, slots=True)
class CropRegion:
    """Один кроп канонического скана без даунскейла с привязкой к глобальным координатам."""

    kind: CropKind
    name: str
    image: NDArray[np.uint8]
    bbox_px: tuple[int, int, int, int]
    bbox_norm: NormalizedBBox

    @property
    def width(self) -> int:
        return self.bbox_px[2] - self.bbox_px[0]

    @property
    def height(self) -> int:
        return self.bbox_px[3] - self.bbox_px[1]


@dataclass(frozen=True, slots=True)
class CardCropsBundle:
    """Полный набор кропов (углы, края, тайлы поверхности) одного канонического скана."""

    corners: tuple[CropRegion, ...]
    edges: tuple[CropRegion, ...]
    surface_tiles: tuple[CropRegion, ...]

    @property
    def all_crops(self) -> tuple[CropRegion, ...]:
        return self.corners + self.edges + self.surface_tiles

    def get(self, name: str) -> CropRegion:
        """Возвращает кроп по его уникальному имени."""
        for crop in self.all_crops:
            if crop.name == name:
                return crop
        raise GeometryError(f"Кроп с именем {name!r} не найден")


def _validate_canonical_scan(
    image: NDArray[Any],
    *,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
) -> tuple[NDArray[np.uint8], int, int]:
    width, height = _validate_output_size(canonical_size)
    img = _validate_image(image)
    if img.shape[:2] != (height, width):
        raise GeometryError(
            f"Ожидался канонический скан размером {(height, width)}, получена форма {img.shape[:2]}"
        )
    return img, width, height


def _slice_crop(
    img: NDArray[np.uint8],
    *,
    kind: CropKind,
    name: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    canonical_size: tuple[int, int],
) -> CropRegion:
    patch = np.ascontiguousarray(img[y1:y2, x1:x2], dtype=np.uint8)
    bbox_px = (int(x1), int(y1), int(x2), int(y2))
    bbox_norm = canonical_bbox_to_normalized(
        (float(x1), float(y1), float(x2), float(y2)),
        output_size=canonical_size,
        clip=False,
    )
    return CropRegion(
        kind=kind,
        name=name,
        image=patch,
        bbox_px=bbox_px,
        bbox_norm=bbox_norm,
    )


def _compute_axis_tile_starts(total_len: int, tile_len: int, overlap: float) -> list[int]:
    if tile_len >= total_len:
        return [0]

    stride = max(1, int(math.floor(float(tile_len) * (1.0 - overlap))))
    starts = [0]
    while starts[-1] + tile_len < total_len:
        next_start = starts[-1] + stride
        if next_start + tile_len >= total_len:
            last_start = total_len - tile_len
            if last_start > starts[-1]:
                starts.append(last_start)
            break
        starts.append(next_start)
    return starts


def _normalize_tile_size(
    tile_size: int | tuple[int, int],
    *,
    max_width: int,
    max_height: int,
) -> tuple[int, int]:
    if isinstance(tile_size, int):
        tile_w, tile_h = tile_size, tile_size
    elif isinstance(tile_size, tuple) and len(tile_size) == 2:
        tile_w, tile_h = int(tile_size[0]), int(tile_size[1])
    else:
        raise GeometryError(
            f"tile_size должен быть int или кортежем (width, height), получено {tile_size!r}"
        )

    if tile_w < 2 or tile_h < 2:
        raise GeometryError(f"tile_size должен быть >= 2 px, получено {(tile_w, tile_h)}")
    if tile_w > max_width or tile_h > max_height:
        raise GeometryError(
            f"tile_size {(tile_w, tile_h)} превышает размер скана {(max_width, max_height)}"
        )
    return tile_w, tile_h


def _resolve_crop_bbox(
    crop: CropRegion | tuple[int, int, int, int] | tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    if isinstance(crop, CropRegion):
        x1, y1, x2, y2 = (float(v) for v in crop.bbox_px)
    else:
        if len(crop) != 4:
            raise GeometryError(f"Ожидался bbox длины 4, получено {crop!r}")
        x1, y1, x2, y2 = (float(v) for v in crop)

    if not all(np.isfinite((x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
        raise GeometryError(f"Некорректный bbox кропа: {(x1, y1, x2, y2)}")
    return x1, y1, x2, y2


def generate_corner_crops(
    image: NDArray[Any],
    *,
    corner_size: int = CORNER_CROP_SIZE,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
) -> tuple[CropRegion, ...]:
    """Нарезает 4 кропа углов строго ``corner_size x corner_size`` (по умолчанию 512x512 px)."""
    img, width, height = _validate_canonical_scan(image, canonical_size=canonical_size)
    size = int(corner_size)
    if size < 2 or size > min(width, height):
        raise GeometryError(f"corner_size={size} должен быть в диапазоне [2, {min(width, height)}]")

    specs = (
        ("corner_tl", 0, 0, size, size),
        ("corner_tr", width - size, 0, width, size),
        ("corner_br", width - size, height - size, width, height),
        ("corner_bl", 0, height - size, size, height),
    )
    return tuple(
        _slice_crop(
            img,
            kind=CropKind.CORNER,
            name=name,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            canonical_size=(width, height),
        )
        for name, x1, y1, x2, y2 in specs
    )


def generate_edge_crops(
    image: NDArray[Any],
    *,
    edge_width: int = DEFAULT_EDGE_WIDTH,
    segment_length: int | None = None,
    segment_overlap: float = DEFAULT_SURFACE_OVERLAP,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
) -> tuple[CropRegion, ...]:
    """Нарезает 4 полосы краев без даунскейла (опционально — сегментами с перекрытием)."""
    img, width, height = _validate_canonical_scan(image, canonical_size=canonical_size)
    strip = int(edge_width)
    if strip < 2 or strip > min(width, height):
        raise GeometryError(f"edge_width={strip} должен быть в диапазоне [2, {min(width, height)}]")

    if segment_length is None:
        specs: list[tuple[str, int, int, int, int]] = [
            ("edge_top", 0, 0, width, strip),
            ("edge_bottom", 0, height - strip, width, height),
            ("edge_left", 0, 0, strip, height),
            ("edge_right", width - strip, 0, width, height),
        ]
    else:
        seg_len = int(segment_length)
        if seg_len < 2:
            raise GeometryError(f"segment_length={seg_len} должен быть >= 2 px")
        ov = float(segment_overlap)
        if not np.isfinite(ov) or ov < 0.0 or ov >= 1.0:
            raise GeometryError(
                f"segment_overlap должен быть в диапазоне [0.0, 1.0), получено {segment_overlap}"
            )

        seg_w = min(width, seg_len)
        seg_h = min(height, seg_len)
        xs = _compute_axis_tile_starts(width, seg_w, ov)
        ys = _compute_axis_tile_starts(height, seg_h, ov)

        specs = []
        for idx, x1 in enumerate(xs):
            specs.append((f"edge_top_{idx}", x1, 0, x1 + seg_w, strip))
        for idx, x1 in enumerate(xs):
            specs.append((f"edge_bottom_{idx}", x1, height - strip, x1 + seg_w, height))
        for idx, y1 in enumerate(ys):
            specs.append((f"edge_left_{idx}", 0, y1, strip, y1 + seg_h))
        for idx, y1 in enumerate(ys):
            specs.append((f"edge_right_{idx}", width - strip, y1, width, y1 + seg_h))

    return tuple(
        _slice_crop(
            img,
            kind=CropKind.EDGE,
            name=name,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            canonical_size=(width, height),
        )
        for name, x1, y1, x2, y2 in specs
    )


def generate_surface_tiles(
    image: NDArray[Any],
    *,
    tile_size: int | tuple[int, int] = DEFAULT_SURFACE_TILE_SIZE,
    overlap: float = DEFAULT_SURFACE_OVERLAP,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
) -> tuple[CropRegion, ...]:
    """Нарезает карту на перекрывающиеся тайлы поверхности со 100% покрытием площади."""
    img, width, height = _validate_canonical_scan(image, canonical_size=canonical_size)
    tile_w, tile_h = _normalize_tile_size(tile_size, max_width=width, max_height=height)

    ov = float(overlap)
    if not np.isfinite(ov) or ov < 0.0 or ov >= 1.0:
        raise GeometryError(f"overlap должен быть в диапазоне [0.0, 1.0), получено {overlap}")

    xs = _compute_axis_tile_starts(width, tile_w, ov)
    ys = _compute_axis_tile_starts(height, tile_h, ov)

    tiles: list[CropRegion] = []
    for row_idx, y1 in enumerate(ys):
        y2 = y1 + tile_h
        for col_idx, x1 in enumerate(xs):
            x2 = x1 + tile_w
            tiles.append(
                _slice_crop(
                    img,
                    kind=CropKind.SURFACE,
                    name=f"surface_r{row_idx}_c{col_idx}",
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    canonical_size=(width, height),
                )
            )
    return tuple(tiles)


def generate_all_crops(
    image: NDArray[Any],
    *,
    corner_size: int = CORNER_CROP_SIZE,
    edge_width: int = DEFAULT_EDGE_WIDTH,
    edge_segment_length: int | None = None,
    edge_segment_overlap: float = DEFAULT_SURFACE_OVERLAP,
    tile_size: int | tuple[int, int] = DEFAULT_SURFACE_TILE_SIZE,
    overlap: float = DEFAULT_SURFACE_OVERLAP,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
) -> CardCropsBundle:
    """Генерирует полный набор кропов (4 угла, края/сегменты краев, тайлы поверхности)."""
    corners = generate_corner_crops(
        image,
        corner_size=corner_size,
        canonical_size=canonical_size,
    )
    edges = generate_edge_crops(
        image,
        edge_width=edge_width,
        segment_length=edge_segment_length,
        segment_overlap=edge_segment_overlap,
        canonical_size=canonical_size,
    )
    surface_tiles = generate_surface_tiles(
        image,
        tile_size=tile_size,
        overlap=overlap,
        canonical_size=canonical_size,
    )
    return CardCropsBundle(
        corners=corners,
        edges=edges,
        surface_tiles=surface_tiles,
    )


def crop_pixel_bbox_to_canonical(
    crop: CropRegion | tuple[int, int, int, int] | tuple[float, float, float, float],
    local_bbox_px: tuple[float, float, float, float],
    *,
    clip: bool = True,
) -> tuple[float, float, float, float]:
    """Переводит локальный пиксельный bbox кропа в пиксельные координаты канонического скана."""
    crop_x1, crop_y1, crop_x2, crop_y2 = _resolve_crop_bbox(crop)
    crop_w = crop_x2 - crop_x1
    crop_h = crop_y2 - crop_y1

    lx1, ly1, lx2, ly2 = (float(v) for v in local_bbox_px)
    if not all(np.isfinite((lx1, ly1, lx2, ly2))) or lx2 <= lx1 or ly2 <= ly1:
        raise GeometryError(f"Некорректный локальный bbox в пикселях: {local_bbox_px}")

    if clip:
        lx1 = min(crop_w, max(0.0, lx1))
        ly1 = min(crop_h, max(0.0, ly1))
        lx2 = min(crop_w, max(0.0, lx2))
        ly2 = min(crop_h, max(0.0, ly2))
        if lx2 <= lx1 or ly2 <= ly1:
            raise GeometryError(
                f"Локальный bbox {local_bbox_px} не пересекает границы кропа ({crop_w}x{crop_h})"
            )
    elif lx1 < 0.0 or ly1 < 0.0 or lx2 > crop_w or ly2 > crop_h:
        raise GeometryError(
            f"Локальный bbox {local_bbox_px} выходит за границы кропа ({crop_w}x{crop_h})"
        )

    return (
        crop_x1 + lx1,
        crop_y1 + ly1,
        crop_x1 + lx2,
        crop_y1 + ly2,
    )


def crop_pixel_bbox_to_normalized(
    crop: CropRegion | tuple[int, int, int, int] | tuple[float, float, float, float],
    local_bbox_px: tuple[float, float, float, float],
    *,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
    clip: bool = True,
) -> NormalizedBBox:
    """Переводит локальный пиксельный bbox кропа в ``NormalizedBBox`` целой карты."""
    canonical_xyxy = crop_pixel_bbox_to_canonical(crop, local_bbox_px, clip=clip)
    return canonical_bbox_to_normalized(
        canonical_xyxy,
        output_size=canonical_size,
        clip=clip,
    )


def crop_normalized_bbox_to_normalized(
    crop: CropRegion | tuple[int, int, int, int] | tuple[float, float, float, float],
    local_bbox_norm: tuple[float, float, float, float] | NormalizedBBox,
    *,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
    clip: bool = True,
) -> NormalizedBBox:
    """Переводит нормализованный bbox [0.0, 1.0] кропа в ``NormalizedBBox`` целой карты."""
    crop_x1, crop_y1, crop_x2, crop_y2 = _resolve_crop_bbox(crop)
    crop_w = crop_x2 - crop_x1
    crop_h = crop_y2 - crop_y1

    if isinstance(local_bbox_norm, NormalizedBBox):
        nx1, ny1, nx2, ny2 = (
            local_bbox_norm.x1,
            local_bbox_norm.y1,
            local_bbox_norm.x2,
            local_bbox_norm.y2,
        )
    else:
        if len(local_bbox_norm) != 4:
            raise GeometryError(f"Ожидался bbox длины 4, получено {local_bbox_norm!r}")
        nx1, ny1, nx2, ny2 = (float(v) for v in local_bbox_norm)

    if not all(np.isfinite((nx1, ny1, nx2, ny2))) or nx2 <= nx1 or ny2 <= ny1:
        raise GeometryError(f"Некорректный нормализованный bbox кропа: {local_bbox_norm}")

    if clip:
        nx1 = min(1.0, max(0.0, nx1))
        ny1 = min(1.0, max(0.0, ny1))
        nx2 = min(1.0, max(0.0, nx2))
        ny2 = min(1.0, max(0.0, ny2))
        if nx2 <= nx1 or ny2 <= ny1:
            raise GeometryError(
                f"Нормализованный bbox {local_bbox_norm} не пересекает диапазон [0.0, 1.0]"
            )
    elif nx1 < 0.0 or ny1 < 0.0 or nx2 > 1.0 or ny2 > 1.0:
        raise GeometryError(f"Нормализованный bbox {local_bbox_norm} вышел за пределы [0.0, 1.0]")

    local_px = (
        nx1 * crop_w,
        ny1 * crop_h,
        nx2 * crop_w,
        ny2 * crop_h,
    )
    return crop_pixel_bbox_to_normalized(
        (crop_x1, crop_y1, crop_x2, crop_y2),
        local_px,
        canonical_size=canonical_size,
        clip=clip,
    )


def normalized_bbox_to_crop_pixel(
    crop: CropRegion | tuple[int, int, int, int] | tuple[float, float, float, float],
    bbox: NormalizedBBox,
    *,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
) -> tuple[float, float, float, float] | None:
    """Проецирует глобальный ``NormalizedBBox`` в пиксели кропа (``None``, если нет пересечения)."""
    crop_x1, crop_y1, crop_x2, crop_y2 = _resolve_crop_bbox(crop)
    gx1, gy1, gx2, gy2 = normalized_bbox_to_canonical(bbox, output_size=canonical_size)

    ix1 = max(crop_x1, gx1)
    iy1 = max(crop_y1, gy1)
    ix2 = min(crop_x2, gx2)
    iy2 = min(crop_y2, gy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return None

    return (
        ix1 - crop_x1,
        iy1 - crop_y1,
        ix2 - crop_x1,
        iy2 - crop_y1,
    )
