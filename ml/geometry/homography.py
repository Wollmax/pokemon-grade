"""OpenCV-модуль гомографии: выпрямление перспективы карты и жесткий кроп слаба.

Отвечает за Этап 1 геометрического пайплайна:
- устойчивое извлечение и упорядочивание 4 углов карты из маски (включая скругленные углы
  и шумные маски YOLOv11s-seg);
- автоматическое приведение к портретной ориентации 1500x2100 px (пропорции 63x88 мм);
- защиту от Domain Shift для карт в слабах (PSA/BGS/CGC/TAG) через проективное поджатие
  контура внутрь без двойного ресамплинга;
- перенос вспомогательных масок (внутренней рамки) и преобразование координат в
  нормализованный контракт NormalizedBBox ([0.0, 1.0]).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from shared.contracts import NormalizedBBox

CANONICAL_WIDTH: int = 1500
CANONICAL_HEIGHT: int = 2100
CANONICAL_SIZE: tuple[int, int] = (CANONICAL_WIDTH, CANONICAL_HEIGHT)
CARD_ASPECT_RATIO: float = 63.0 / 88.0
DEFAULT_SLAB_INSET_RATIO: float = 0.02

_APPROX_EPSILON_FACTORS: tuple[float, ...] = (
    0.005,
    0.008,
    0.01,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
    0.06,
    0.08,
    0.10,
    0.12,
    0.15,
)
_IOU_EVAL_MAX_SIDE: int = 512
_MIN_HOMOGRAPHY_DET: float = 1e-12
_MAX_REPROJECTION_ERROR_PX: float = 1.0

SlabInsetSpec = float | tuple[float, float, float, float]


class GeometryError(ValueError):
    """Исключение при некорректной маске, вырожденном контуре или матрице гомографии."""


@dataclass(frozen=True, slots=True)
class RectificationResult:
    """Результат выпрямления карты в канонический скан 1500x2100 px."""

    warped_image: NDArray[np.uint8]
    homography_matrix: NDArray[np.float64]
    inverse_homography_matrix: NDArray[np.float64]
    ordered_corners: NDArray[np.float32]
    crop_corners: NDArray[np.float32]
    warped_inner_mask: NDArray[np.uint8] | None = None
    is_slabbed: bool = False
    slab_inset_ratios: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    rotated_to_portrait: bool = False


def _validate_output_size(output_size: tuple[int, int]) -> tuple[int, int]:
    width, height = output_size
    if width < 2 or height < 2:
        raise GeometryError(f"output_size должен быть не меньше (2, 2), получено: {output_size}")
    return int(width), int(height)


def _canonical_dst_corners(output_size: tuple[int, int]) -> NDArray[np.float32]:
    width, height = _validate_output_size(output_size)
    return np.array(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ],
        dtype=np.float32,
    )


def _normalize_slab_inset(
    slab_inset_ratio: SlabInsetSpec,
) -> tuple[float, float, float, float]:
    if isinstance(slab_inset_ratio, (int, float)):
        val = float(slab_inset_ratio)
        ratios = (val, val, val, val)
    elif len(slab_inset_ratio) == 4:
        ratios = tuple(float(v) for v in slab_inset_ratio)  # type: ignore[assignment]
    else:
        raise GeometryError(
            "slab_inset_ratio должен быть числом или кортежем (left, top, right, bottom)"
        )

    left, top, right, bottom = ratios
    for name, value in (
        ("left", left),
        ("top", top),
        ("right", right),
        ("bottom", bottom),
    ):
        if not np.isfinite(value) or value < 0.0 or value >= 0.5:
            raise GeometryError(
                f"Некорректный отступ слаба {name}={value}: ожидается диапазон [0.0, 0.5)"
            )

    if left + right >= 0.9 or top + bottom >= 0.9:
        raise GeometryError(
            f"Суммарный отступ слаба по оси не может достигать или превышать 0.9: {ratios}"
        )
    return ratios


def _binarize_mask(
    mask: NDArray[Any],
    *,
    mask_threshold: float = 0.5,
    name: str = "mask",
) -> NDArray[np.uint8]:
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.size == 0:
        raise GeometryError(
            f"{name} должна быть непустой 2D-маской (H, W), получена форма {arr.shape}"
        )

    if arr.dtype == np.bool_:
        binary = arr.astype(np.uint8) * np.uint8(255)
    elif np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise GeometryError(f"{name} содержит NaN или Inf значения")
        binary = (arr >= mask_threshold).astype(np.uint8) * np.uint8(255)
    else:
        binary = (arr > 0).astype(np.uint8) * np.uint8(255)
    return np.asarray(binary, dtype=np.uint8)


def _validate_image(image: NDArray[Any]) -> NDArray[np.uint8]:
    arr = np.asarray(image)
    if arr.size == 0 or arr.ndim not in (2, 3):
        raise GeometryError(
            f"Изображение должно быть непустым 2D или 3D массивом, получена форма {arr.shape}"
        )
    if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
        raise GeometryError(f"Неподдерживаемое число каналов изображения: {arr.shape[2]}")
    if arr.dtype != np.uint8:
        if not np.all(np.isfinite(arr)):
            raise GeometryError("Изображение содержит NaN или Inf значения")
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.asarray(arr, dtype=np.uint8)


def _signed_area(quad: NDArray[np.float64]) -> float:
    x = quad[:, 0]
    y = quad[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _is_strictly_convex_cw(quad: NDArray[np.float64], eps: float = 1e-3) -> bool:
    """Проверяет строгую выпуклость четырехугольника по часовой стрелке (Y вниз)."""
    for idx in range(4):
        p0 = quad[idx]
        p1 = quad[(idx + 1) % 4]
        p2 = quad[(idx + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        cross = float(v1[0] * v2[1] - v1[1] * v2[0])
        if cross <= eps:
            return False
    return True


def _order_corners_with_flag(
    corners: NDArray[Any] | Sequence[Sequence[float]],
    *,
    enforce_portrait: bool = True,
    min_area_px: float = 100.0,
) -> tuple[NDArray[np.float32], bool]:
    pts = np.asarray(corners, dtype=np.float64)
    if pts.shape == (4, 1, 2):
        pts = pts.reshape(4, 2)
    if pts.shape != (4, 2):
        raise GeometryError(f"Ожидаются 4 угла формы (4, 2), получена форма {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise GeometryError("Координаты углов содержат NaN или Inf")

    # 1. Сортируем вершины по углу вокруг центроида (по часовой стрелке в системе Y вниз).
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    cw_pts = pts[np.argsort(angles)]
    if _signed_area(cw_pts) < 0.0:
        cw_pts = cw_pts[::-1]

    area = abs(_signed_area(cw_pts))
    if area < min_area_px:
        raise GeometryError(
            f"Площадь четырехугольника слишком мала ({area:.1f} px² < {min_area_px:.1f} px²)"
        )

    if not _is_strictly_convex_cw(cw_pts):
        raise GeometryError("Четырехугольник углов карты не является строго выпуклым")

    edge_lengths = np.linalg.norm(np.roll(cw_pts, -1, axis=0) - cw_pts, axis=1)
    if float(np.min(edge_lengths)) < 1.0:
        raise GeometryError("Обнаружена вырожденная сторона четырехугольника (< 1 px)")

    # 2. Выбираем начальную вершину (top-left) по минимуму x + y.
    sums = cw_pts[:, 0] + cw_pts[:, 1]
    tl_idx = int(np.argmin(sums))
    ordered = np.roll(cw_pts, -tl_idx, axis=0)

    # 3. Если карта расположена горизонтально, поворачиваем на 90° в портретную ориентацию.
    rotated_to_portrait = False
    if enforce_portrait:
        top_len = float(np.linalg.norm(ordered[1] - ordered[0]))
        bottom_len = float(np.linalg.norm(ordered[2] - ordered[3]))
        right_len = float(np.linalg.norm(ordered[2] - ordered[1]))
        left_len = float(np.linalg.norm(ordered[0] - ordered[3]))
        avg_width = 0.5 * (top_len + bottom_len)
        avg_height = 0.5 * (left_len + right_len)

        if avg_width > avg_height:
            # Из двух сохраняющих ориентацию сдвигов (+1 = 90° CW, -1 = 90° CCW)
            # выбираем тот, чья новая top-left вершина (P3 или P1) ближе к верхнему левому углу.
            sum_p1 = float(ordered[1, 0] + ordered[1, 1])
            sum_p3 = float(ordered[3, 0] + ordered[3, 1])
            if sum_p1 < sum_p3:
                ordered = np.roll(ordered, -1, axis=0)
            else:
                ordered = np.roll(ordered, 1, axis=0)
            rotated_to_portrait = True

    return np.asarray(ordered, dtype=np.float32), rotated_to_portrait


def order_corners(
    corners: NDArray[Any] | Sequence[Sequence[float]],
    *,
    enforce_portrait: bool = True,
    min_area_px: float = 100.0,
) -> NDArray[np.float32]:
    """Валидирует и упорядочивает 4 угла в порядок [TL, TR, BR, BL].

    При ``enforce_portrait=True`` горизонтально ориентированный контур автоматически
    переориентируется на 90° в портретную ориентацию без зеркалирования.
    """
    ordered, _ = _order_corners_with_flag(
        corners,
        enforce_portrait=enforce_portrait,
        min_area_px=min_area_px,
    )
    return ordered


def _intersect_lines(
    p1: NDArray[np.float64],
    d1: NDArray[np.float64],
    p2: NDArray[np.float64],
    d2: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Пересечение двух прямых (p1 + t*d1) и (p2 + s*d2)."""
    denom = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(denom) < 1e-8:
        return None
    diff = p2 - p1
    t = float(diff[0] * d2[1] - diff[1] * d2[0]) / denom
    pt = p1 + t * d1
    if not np.all(np.isfinite(pt)):
        return None
    return np.asarray(pt, dtype=np.float64)


def _quad_from_dominant_edges(polygon: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Извлекает 4 угла пересечением 4 самых длинных сторон выпуклого N-угольника."""
    n = len(polygon)
    if n < 5:
        return None

    edges: list[tuple[int, float, NDArray[np.float64], NDArray[np.float64]]] = []
    for idx in range(n):
        p_start = polygon[idx]
        p_end = polygon[(idx + 1) % n]
        vec = p_end - p_start
        length = float(np.linalg.norm(vec))
        if length < 1e-6:
            continue
        edges.append((idx, length, p_start, vec / length))

    if len(edges) < 4:
        return None

    # Оставляем 4 самые длинные стороны, сохраняя их циклический порядок вдоль контура.
    longest_four = sorted(edges, key=lambda item: item[1], reverse=True)[:4]
    longest_four.sort(key=lambda item: item[0])

    intersections: list[NDArray[np.float64]] = []
    for i in range(4):
        _, _, p1, d1 = longest_four[i]
        _, _, p2, d2 = longest_four[(i + 1) % 4]
        pt = _intersect_lines(p1, d1, p2, d2)
        if pt is None:
            return None
        intersections.append(pt)

    return np.asarray(intersections, dtype=np.float64)


def _refine_quad_with_edge_lines(
    rough_quad: NDArray[np.float64],
    contour_pts: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Уточняет 4 угла по средним участкам сторон контура через робастный cv2.fitLine.

    Средний интервал t in [0.15, 0.85] исключает скругленные углы карты, а метрика
    DIST_HUBER устойчива к локальным зубцам и выбросам сегментационной маски.
    """
    edge_starts = rough_quad
    edge_vecs = np.roll(rough_quad, -1, axis=0) - rough_quad
    edge_lens = np.linalg.norm(edge_vecs, axis=1)
    if float(np.min(edge_lens)) < 5.0:
        return None
    edge_dirs = edge_vecs / edge_lens[:, None]

    # Векторизованно вычисляем проекцию и расстояние всех точек контура до 4 сторон.
    rel = contour_pts[:, None, :] - edge_starts[None, :, :]  # (M, 4, 2)
    t_proj = np.sum(rel * edge_dirs[None, :, :], axis=2) / edge_lens[None, :]  # (M, 4)
    perp_dist = np.abs(
        rel[:, :, 0] * edge_dirs[None, :, 1] - rel[:, :, 1] * edge_dirs[None, :, 0]
    )  # (M, 4)

    # Расстояние до отрезка (с учетом выхода за [0, 1]) для выбора ближайшей стороны.
    t_clamped = np.clip(t_proj, 0.0, 1.0)
    closest_pts = edge_starts[None, :, :] + (t_clamped[:, :, None] * edge_vecs[None, :, :])
    seg_dist = np.linalg.norm(contour_pts[:, None, :] - closest_pts, axis=2)
    nearest_edge = np.argmin(seg_dist, axis=1)

    fitted_lines: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    for edge_idx in range(4):
        max_perp = max(4.0, 0.08 * float(edge_lens[edge_idx]))
        inlier_mask = (
            (nearest_edge == edge_idx)
            & (t_proj[:, edge_idx] >= 0.15)
            & (t_proj[:, edge_idx] <= 0.85)
            & (perp_dist[:, edge_idx] <= max_perp)
        )
        inliers = contour_pts[inlier_mask]
        if len(inliers) < 3:
            return None

        line_params = cv2.fitLine(
            inliers.astype(np.float32),
            cv2.DIST_HUBER,
            0.0,
            0.01,
            0.01,
        ).reshape(-1)
        direction = np.array([float(line_params[0]), float(line_params[1])], dtype=np.float64)
        point = np.array([float(line_params[2]), float(line_params[3])], dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if norm < 1e-8 or not np.all(np.isfinite(line_params)):
            return None
        fitted_lines.append((point, direction / norm))

    corners: list[NDArray[np.float64]] = []
    for edge_idx in range(4):
        p1, d1 = fitted_lines[edge_idx]
        p2, d2 = fitted_lines[(edge_idx + 1) % 4]
        pt = _intersect_lines(p1, d1, p2, d2)
        if pt is None:
            return None
        corners.append(pt)

    return np.asarray(corners, dtype=np.float64)


def _is_candidate_valid(
    candidate: NDArray[np.float64],
    hull_bbox: tuple[float, float, float, float],
    min_area_px: float,
) -> NDArray[np.float64] | None:
    if candidate.shape != (4, 2) or not np.all(np.isfinite(candidate)):
        return None

    x0, y0, bw, bh = hull_bbox
    margin = 0.35 * max(bw, bh)
    if (
        float(np.min(candidate[:, 0])) < x0 - margin
        or float(np.max(candidate[:, 0])) > x0 + bw + margin
        or float(np.min(candidate[:, 1])) < y0 - margin
        or float(np.max(candidate[:, 1])) > y0 + bh + margin
    ):
        return None

    centroid = candidate.mean(axis=0)
    angles = np.arctan2(candidate[:, 1] - centroid[1], candidate[:, 0] - centroid[0])
    cw = candidate[np.argsort(angles)]
    if _signed_area(cw) < 0.0:
        cw = cw[::-1]

    if abs(_signed_area(cw)) < min_area_px:
        return None
    if not _is_strictly_convex_cw(cw):
        return None
    return np.asarray(cw, dtype=np.float64)


def _compute_quad_mask_iou(
    quad: NDArray[np.float64],
    roi_filled_mask: NDArray[np.uint8],
    roi_origin: tuple[int, int],
    scale: float,
) -> float:
    ox, oy = roi_origin
    h, w = roi_filled_mask.shape
    scaled_quad = np.empty_like(quad, dtype=np.float64)
    scaled_quad[:, 0] = (quad[:, 0] - ox) * scale
    scaled_quad[:, 1] = (quad[:, 1] - oy) * scale

    quad_canvas = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(quad_canvas, np.round(scaled_quad).astype(np.int32), 255)

    intersection = int(np.count_nonzero((quad_canvas > 0) & (roi_filled_mask > 0)))
    union = int(np.count_nonzero((quad_canvas > 0) | (roi_filled_mask > 0)))
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def _extract_card_corners_with_flag(
    mask: NDArray[Any],
    *,
    mask_threshold: float = 0.5,
    min_area_ratio: float = 0.01,
    min_area_px: float = 100.0,
    enforce_portrait: bool = True,
) -> tuple[NDArray[np.float32], bool]:
    binary = _binarize_mask(mask, mask_threshold=mask_threshold, name="card_mask")
    img_h, img_w = binary.shape
    if int(np.count_nonzero(binary)) == 0:
        raise GeometryError("Маска карты пуста (нет активных пикселей)")

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise GeometryError("Не удалось найти внешний контур на маске карты")

    largest_contour = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(largest_contour))
    min_required_area = max(min_area_px, min_area_ratio * float(img_h * img_w))
    if contour_area < min_required_area:
        raise GeometryError(
            f"Площадь контура карты слишком мала ({contour_area:.1f} px² < "
            f"{min_required_area:.1f} px²)"
        )

    hull = cv2.convexHull(largest_contour)
    hull_peri = float(cv2.arcLength(hull, True))
    if hull_peri < 4.0:
        raise GeometryError("Вырожденный периметр выпуклой оболочки контура карты")

    bx, by, bw, bh = cv2.boundingRect(hull)
    hull_bbox = (float(bx), float(by), float(bw), float(bh))

    # Подготавливаем компактный ROI-буфер для быстрой оценки IoU кандидатов.
    pad = max(4, int(round(0.35 * max(bw, bh))))
    roi_x0 = bx - pad
    roi_y0 = by - pad
    roi_w = bw + 2 * pad
    roi_h = bh + 2 * pad
    max_roi_side = max(roi_w, roi_h)
    eval_scale = min(1.0, float(_IOU_EVAL_MAX_SIDE) / float(max(1, max_roi_side)))
    eval_w = max(8, int(round(roi_w * eval_scale)))
    eval_h = max(8, int(round(roi_h * eval_scale)))

    roi_filled_mask = np.zeros((eval_h, eval_w), dtype=np.uint8)
    shifted_contour = largest_contour.reshape(-1, 2).astype(np.float64)
    shifted_contour_scaled = np.empty_like(shifted_contour)
    shifted_contour_scaled[:, 0] = (shifted_contour[:, 0] - roi_x0) * eval_scale
    shifted_contour_scaled[:, 1] = (shifted_contour[:, 1] - roi_y0) * eval_scale
    cv2.drawContours(
        roi_filled_mask,
        [np.round(shifted_contour_scaled).astype(np.int32)],
        -1,
        255,
        thickness=cv2.FILLED,
    )

    raw_candidates: list[NDArray[np.float64]] = []
    ngon_for_reduction: NDArray[np.float64] | None = None

    for eps_factor in _APPROX_EPSILON_FACTORS:
        approx = cv2.approxPolyDP(hull, eps_factor * hull_peri, True)
        num_vertices = len(approx)
        if num_vertices == 4:
            raw_candidates.append(approx.reshape(4, 2).astype(np.float64))
        elif 5 <= num_vertices <= 12 and ngon_for_reduction is None:
            ngon_for_reduction = approx.reshape(num_vertices, 2).astype(np.float64)

    if ngon_for_reduction is not None:
        reduced = _quad_from_dominant_edges(ngon_for_reduction)
        if reduced is not None:
            raw_candidates.append(reduced)

    # Надежный фоллбек через минимальный повернутый прямоугольник.
    min_rect = cv2.minAreaRect(hull)
    raw_candidates.append(cv2.boxPoints(min_rect).astype(np.float64))

    valid_candidates: list[tuple[float, NDArray[np.float64]]] = []
    for raw_cand in raw_candidates:
        validated = _is_candidate_valid(raw_cand, hull_bbox, min_area_px)
        if validated is None:
            continue
        iou = _compute_quad_mask_iou(
            validated,
            roi_filled_mask,
            (roi_x0, roi_y0),
            eval_scale,
        )
        valid_candidates.append((iou, validated))

    if not valid_candidates:
        raise GeometryError("Не удалось аппроксимировать маску карты валидным четырехугольником")

    best_iou, best_quad = max(valid_candidates, key=lambda item: item[0])

    # Уточняем углы через робастную регрессию прямых по средним участкам сторон контура.
    refined = _refine_quad_with_edge_lines(best_quad, shifted_contour)
    if refined is not None:
        refined_valid = _is_candidate_valid(refined, hull_bbox, min_area_px)
        if refined_valid is not None:
            refined_iou = _compute_quad_mask_iou(
                refined_valid,
                roi_filled_mask,
                (roi_x0, roi_y0),
                eval_scale,
            )
            if refined_iou >= best_iou - 1e-3:
                best_quad = refined_valid

    return _order_corners_with_flag(
        best_quad,
        enforce_portrait=enforce_portrait,
        min_area_px=min_area_px,
    )


def extract_card_corners(
    mask: NDArray[Any],
    *,
    mask_threshold: float = 0.5,
    min_area_ratio: float = 0.01,
    min_area_px: float = 100.0,
    enforce_portrait: bool = True,
) -> NDArray[np.float32]:
    """Извлекает и упорядочивает 4 угла [TL, TR, BR, BL] из бинарной/вероятностной маски."""
    corners, _ = _extract_card_corners_with_flag(
        mask,
        mask_threshold=mask_threshold,
        min_area_ratio=min_area_ratio,
        min_area_px=min_area_px,
        enforce_portrait=enforce_portrait,
    )
    return corners


def _validate_homography_matrix(
    homography: NDArray[np.float64],
    src_quad: NDArray[np.float32],
    dst_quad: NDArray[np.float32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    h_mat = np.asarray(homography, dtype=np.float64)
    if h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        raise GeometryError("Матрица гомографии имеет некорректную форму или NaN/Inf")

    det = float(np.linalg.det(h_mat))
    if not np.isfinite(det) or abs(det) <= _MIN_HOMOGRAPHY_DET:
        raise GeometryError(f"Вырожденная матрица гомографии (det={det:.3e})")

    # Проверяем, что все 4 угла проецируются в положительную полуплоскость (w > 0).
    src_h = np.concatenate(
        [src_quad.astype(np.float64), np.ones((4, 1), dtype=np.float64)],
        axis=1,
    )
    projected = src_h @ h_mat.T
    if float(np.min(projected[:, 2])) <= 1e-6:
        raise GeometryError("Вырожденная проекция гомографии (отрицательная глубина угла)")

    proj_xy = projected[:, :2] / projected[:, 2:3]
    max_err = float(np.max(np.linalg.norm(proj_xy - dst_quad.astype(np.float64), axis=1)))
    if max_err > _MAX_REPROJECTION_ERROR_PX:
        raise GeometryError(f"Слишком большая ошибка репроекции гомографии ({max_err:.3f} px)")

    try:
        h_inv = np.linalg.inv(h_mat)
    except np.linalg.LinAlgError as exc:
        raise GeometryError("Не удалось обратить матрицу гомографии") from exc

    if not np.all(np.isfinite(h_inv)):
        raise GeometryError("Обратная матрица гомографии содержит NaN или Inf")

    if abs(float(h_mat[2, 2])) > 1e-12:
        h_mat = h_mat / float(h_mat[2, 2])
    if abs(float(h_inv[2, 2])) > 1e-12:
        h_inv = h_inv / float(h_inv[2, 2])

    return np.asarray(h_mat, dtype=np.float64), np.asarray(h_inv, dtype=np.float64)


def _validate_ordered_cw_quad(
    ordered_corners: NDArray[Any] | Sequence[Sequence[float]],
    *,
    min_area_px: float = 100.0,
) -> NDArray[np.float32]:
    """Проверяет уже упорядоченные углы [TL, TR, BR, BL] без изменения их начальной вершины."""
    pts = np.asarray(ordered_corners, dtype=np.float64)
    if pts.shape == (4, 1, 2):
        pts = pts.reshape(4, 2)
    if pts.shape != (4, 2):
        raise GeometryError(f"Ожидаются 4 угла формы (4, 2), получена форма {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise GeometryError("Координаты углов содержат NaN или Inf")

    area = abs(_signed_area(pts))
    if area < min_area_px:
        raise GeometryError(
            f"Площадь четырехугольника слишком мала ({area:.1f} px² < {min_area_px:.1f} px²)"
        )
    if not _is_strictly_convex_cw(pts):
        raise GeometryError(
            "Упорядоченные углы должны образовывать строго выпуклый CW-четырехугольник"
        )
    return np.asarray(pts, dtype=np.float32)


def compute_slab_crop_corners(
    ordered_corners: NDArray[Any] | Sequence[Sequence[float]],
    slab_inset_ratio: SlabInsetSpec = DEFAULT_SLAB_INSET_RATIO,
    *,
    output_size: tuple[int, int] = CANONICAL_SIZE,
) -> NDArray[np.float32]:
    """Вычисляет 4 поджатых угла внутри контура карты с учетом перспективы.

    Отступы применяются в канонической плоскости карты и проецируются обратно в исходное
    изображение через обратную базовую гомографию, сохраняя перспективное сокращение.
    """
    src_quad = _validate_ordered_cw_quad(ordered_corners)
    left, top, right, bottom = _normalize_slab_inset(slab_inset_ratio)
    if left == 0.0 and top == 0.0 and right == 0.0 and bottom == 0.0:
        return src_quad

    width, height = _validate_output_size(output_size)
    dst_quad = _canonical_dst_corners((width, height))
    base_h_raw = np.asarray(cv2.getPerspectiveTransform(src_quad, dst_quad), dtype=np.float64)
    _, base_h_inv = _validate_homography_matrix(base_h_raw, src_quad, dst_quad)

    x_min = left * float(width - 1)
    x_max = (1.0 - right) * float(width - 1)
    y_min = top * float(height - 1)
    y_max = (1.0 - bottom) * float(height - 1)

    inset_canonical = np.array(
        [
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
        ],
        dtype=np.float64,
    )
    crop_corners = transform_points(inset_canonical, base_h_inv)
    return np.asarray(crop_corners, dtype=np.float32)


def _compute_homography_bundle(
    ordered_corners: NDArray[np.float32],
    *,
    output_size: tuple[int, int] = CANONICAL_SIZE,
    is_slabbed: bool = False,
    slab_inset_ratio: SlabInsetSpec = DEFAULT_SLAB_INSET_RATIO,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float32],
    tuple[float, float, float, float],
]:
    width, height = _validate_output_size(output_size)
    dst_quad = _canonical_dst_corners((width, height))

    if is_slabbed:
        ratios = _normalize_slab_inset(slab_inset_ratio)
        crop_corners = compute_slab_crop_corners(
            ordered_corners,
            ratios,
            output_size=(width, height),
        )
    else:
        ratios = (0.0, 0.0, 0.0, 0.0)
        crop_corners = np.asarray(ordered_corners, dtype=np.float32)

    h_raw = np.asarray(cv2.getPerspectiveTransform(crop_corners, dst_quad), dtype=np.float64)
    h_mat, h_inv = _validate_homography_matrix(h_raw, crop_corners, dst_quad)
    return h_mat, h_inv, crop_corners, ratios


def compute_homography(
    corners: NDArray[Any] | Sequence[Sequence[float]],
    *,
    output_size: tuple[int, int] = CANONICAL_SIZE,
    is_slabbed: bool = False,
    slab_inset_ratio: SlabInsetSpec = DEFAULT_SLAB_INSET_RATIO,
    enforce_portrait: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Вычисляет прямую и обратную матрицы гомографии (3x3 float64) для 4 углов карты."""
    ordered = order_corners(corners, enforce_portrait=enforce_portrait)
    h_mat, h_inv, _, _ = _compute_homography_bundle(
        ordered,
        output_size=output_size,
        is_slabbed=is_slabbed,
        slab_inset_ratio=slab_inset_ratio,
    )
    return h_mat, h_inv


def warp_image(
    image: NDArray[Any],
    homography_matrix: NDArray[np.float64],
    *,
    output_size: tuple[int, int] = CANONICAL_SIZE,
    interpolation: int = cv2.INTER_CUBIC,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> NDArray[np.uint8]:
    """Применяет матрицу гомографии к изображению и возвращает скан ``output_size``."""
    img = _validate_image(image)
    width, height = _validate_output_size(output_size)
    h_mat = np.asarray(homography_matrix, dtype=np.float64)
    if h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        raise GeometryError("Некорректная матрица гомографии для warp_image")

    warped = cv2.warpPerspective(
        img,
        h_mat,
        (width, height),
        flags=interpolation,
        borderMode=border_mode,
    )
    return np.asarray(warped, dtype=np.uint8)


def warp_mask(
    mask: NDArray[Any],
    homography_matrix: NDArray[np.float64],
    *,
    output_size: tuple[int, int] = CANONICAL_SIZE,
    mask_threshold: float = 0.5,
) -> NDArray[np.uint8]:
    """Переносит бинарную/вероятностную маску в каноническое пространство 1500x2100 px."""
    binary = _binarize_mask(mask, mask_threshold=mask_threshold, name="mask")
    width, height = _validate_output_size(output_size)
    h_mat = np.asarray(homography_matrix, dtype=np.float64)
    if h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        raise GeometryError("Некорректная матрица гомографии для warp_mask")

    warped = cv2.warpPerspective(
        binary,
        h_mat,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.asarray((warped > 0).astype(np.uint8) * np.uint8(255), dtype=np.uint8)


def transform_points(
    points: NDArray[Any] | Sequence[Sequence[float]],
    homography_matrix: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Проецирует массив 2D-точек формы (N, 2) через матрицу гомографии 3x3."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        raise GeometryError(
            f"Ожидается непустой массив точек формы (N, 2), получена форма {pts.shape}"
        )
    if not np.all(np.isfinite(pts)):
        raise GeometryError("Координаты точек содержат NaN или Inf")

    h_mat = np.asarray(homography_matrix, dtype=np.float64)
    if h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        raise GeometryError("Некорректная матрица гомографии для transform_points")

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    pts_h = np.concatenate([pts, ones], axis=1)
    projected = pts_h @ h_mat.T
    w = projected[:, 2]
    if np.any(np.abs(w) < 1e-9):
        raise GeometryError("Вырожденная проекция точки (w ≈ 0)")

    xy = projected[:, :2] / w[:, None]
    if not np.all(np.isfinite(xy)):
        raise GeometryError("Результат проекции точек содержит NaN или Inf")
    return np.asarray(xy, dtype=np.float32)


def canonical_bbox_to_normalized(
    bbox_xyxy: tuple[float, float, float, float],
    *,
    output_size: tuple[int, int] = CANONICAL_SIZE,
    clip: bool = True,
) -> NormalizedBBox:
    """Конвертирует пиксельный bbox (x1, y1, x2, y2) канонического скана в NormalizedBBox."""
    width, height = _validate_output_size(output_size)
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    if not all(np.isfinite((x1, y1, x2, y2))):
        raise GeometryError("Координаты bbox содержат NaN или Inf")

    nx1 = x1 / float(width)
    ny1 = y1 / float(height)
    nx2 = x2 / float(width)
    ny2 = y2 / float(height)

    if clip:
        nx1 = min(1.0, max(0.0, nx1))
        ny1 = min(1.0, max(0.0, ny1))
        nx2 = min(1.0, max(0.0, nx2))
        ny2 = min(1.0, max(0.0, ny2))

    if nx2 <= nx1 or ny2 <= ny1 or nx1 < 0.0 or ny1 < 0.0 or nx2 > 1.0 or ny2 > 1.0:
        raise GeometryError(
            "Нормализованный bbox вышел за пределы [0.0, 1.0] или имеет нулевую площадь: "
            f"({nx1:.4f}, {ny1:.4f}, {nx2:.4f}, {ny2:.4f})"
        )
    return NormalizedBBox(x1=nx1, y1=ny1, x2=nx2, y2=ny2)


def normalized_bbox_to_canonical(
    bbox: NormalizedBBox,
    *,
    output_size: tuple[int, int] = CANONICAL_SIZE,
) -> tuple[float, float, float, float]:
    """Конвертирует NormalizedBBox ([0.0, 1.0]) в пиксельные координаты канонического скана."""
    width, height = _validate_output_size(output_size)
    return (
        bbox.x1 * float(width),
        bbox.y1 * float(height),
        bbox.x2 * float(width),
        bbox.y2 * float(height),
    )


def project_bbox_to_normalized(
    bbox_xyxy: tuple[float, float, float, float],
    homography_matrix: NDArray[np.float64],
    *,
    output_size: tuple[int, int] = CANONICAL_SIZE,
    clip: bool = True,
) -> NormalizedBBox:
    """Проецирует bbox (x1, y1, x2, y2) из исходного фото в NormalizedBBox скана."""
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    if not all(np.isfinite((x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
        raise GeometryError(f"Некорректный исходный bbox (x1, y1, x2, y2): {bbox_xyxy}")

    corners = np.array(
        [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2],
        ],
        dtype=np.float64,
    )
    projected = transform_points(corners, homography_matrix)
    px1 = float(np.min(projected[:, 0]))
    py1 = float(np.min(projected[:, 1]))
    px2 = float(np.max(projected[:, 0]))
    py2 = float(np.max(projected[:, 1]))
    return canonical_bbox_to_normalized(
        (px1, py1, px2, py2),
        output_size=output_size,
        clip=clip,
    )


def mask_to_normalized_bbox(
    warped_mask: NDArray[Any],
    *,
    mask_threshold: float = 0.5,
) -> NormalizedBBox:
    """Возвращает плотный NormalizedBBox активной области канонической маски."""
    binary = _binarize_mask(warped_mask, mask_threshold=mask_threshold, name="warped_mask")
    ys, xs = np.nonzero(binary)
    if len(xs) == 0:
        raise GeometryError("Каноническая маска пуста: невозможно вычислить NormalizedBBox")

    height, width = binary.shape
    x1 = float(int(xs.min())) / float(width)
    y1 = float(int(ys.min())) / float(height)
    x2 = float(int(xs.max()) + 1) / float(width)
    y2 = float(int(ys.max()) + 1) / float(height)
    return NormalizedBBox(x1=x1, y1=y1, x2=x2, y2=y2)


def rectify_card(
    image: NDArray[Any],
    *,
    card_mask: NDArray[Any] | None = None,
    corners: NDArray[Any] | Sequence[Sequence[float]] | None = None,
    inner_mask: NDArray[Any] | None = None,
    is_slabbed: bool = False,
    slab_inset_ratio: SlabInsetSpec = DEFAULT_SLAB_INSET_RATIO,
    output_size: tuple[int, int] = CANONICAL_SIZE,
    mask_threshold: float = 0.5,
    min_area_ratio: float = 0.01,
    min_area_px: float = 100.0,
    enforce_portrait: bool = True,
    interpolation: int = cv2.INTER_CUBIC,
) -> RectificationResult:
    """Выпрямляет перспективу карты в канонический скан 1500x2100 px.

    Принимает либо бинарную/вероятностную маску ``card_mask``, либо готовые 4 угла
    ``corners``. Для карт в слабах (``is_slabbed=True``) выполняет жесткий внутренний
    кроп с пересчетом матрицы гомографии и сопутствующей маски внутренней рамки.
    """
    img = _validate_image(image)
    img_h, img_w = img.shape[:2]
    width, height = _validate_output_size(output_size)

    if (card_mask is None) == (corners is None):
        raise GeometryError(
            "Необходимо передать ровно один источник контура: card_mask или corners"
        )

    if card_mask is not None:
        mask_arr = np.asarray(card_mask)
        if mask_arr.shape[:2] != (img_h, img_w):
            raise GeometryError(
                f"Размер card_mask {mask_arr.shape[:2]} не совпадает с изображением "
                f"{(img_h, img_w)}"
            )
        ordered_corners, rotated = _extract_card_corners_with_flag(
            card_mask,
            mask_threshold=mask_threshold,
            min_area_ratio=min_area_ratio,
            min_area_px=min_area_px,
            enforce_portrait=enforce_portrait,
        )
    else:
        assert corners is not None
        ordered_corners, rotated = _order_corners_with_flag(
            corners,
            enforce_portrait=enforce_portrait,
            min_area_px=min_area_px,
        )

    if inner_mask is not None:
        inner_arr = np.asarray(inner_mask)
        if inner_arr.shape[:2] != (img_h, img_w):
            raise GeometryError(
                f"Размер inner_mask {inner_arr.shape[:2]} не совпадает с изображением "
                f"{(img_h, img_w)}"
            )

    h_mat, h_inv, crop_corners, ratios = _compute_homography_bundle(
        ordered_corners,
        output_size=(width, height),
        is_slabbed=is_slabbed,
        slab_inset_ratio=slab_inset_ratio,
    )

    warped_img = warp_image(
        img,
        h_mat,
        output_size=(width, height),
        interpolation=interpolation,
    )
    warped_inner = (
        warp_mask(
            inner_mask,
            h_mat,
            output_size=(width, height),
            mask_threshold=mask_threshold,
        )
        if inner_mask is not None
        else None
    )

    return RectificationResult(
        warped_image=warped_img,
        homography_matrix=h_mat,
        inverse_homography_matrix=h_inv,
        ordered_corners=ordered_corners,
        crop_corners=crop_corners,
        warped_inner_mask=warped_inner,
        is_slabbed=is_slabbed,
        slab_inset_ratios=ratios,
        rotated_to_portrait=rotated,
    )
