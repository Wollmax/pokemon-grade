"""OpenCV-модуль математического расчета центровки карты (Этап 2 геометрического пайплайна).

Вычисляет отступы внутренней рамки от краев канонического скана 1500x2100 px
по центральной полосе каждой стороны (устойчиво к скругленным углам и мелкому шуму маски)
и переводит их в проценты и субгрейд ``score_10`` по порогам шкал PSA / BGS / CGC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ml.geometry.homography import (
    CANONICAL_SIZE,
    GeometryError,
    _binarize_mask,
    _validate_output_size,
)
from shared.contracts import CardSide, CenteringMetrics, GradingScale

DEFAULT_CENTRAL_BAND_RATIO: float = 0.60
DEFAULT_MIN_INNER_AREA_RATIO: float = 0.05

# Кусочно-линейные пороги (max_axis_pct, score_10) по шкалам и сторонам карты.
# Для каждой оси берется max(pct_a, pct_b) in [50.0, 100.0].
CENTERING_SCORE_THRESHOLDS: dict[GradingScale, dict[CardSide, tuple[tuple[float, float], ...]]] = {
    GradingScale.PSA: {
        CardSide.FRONT: (
            (55.0, 10.0),
            (60.0, 9.0),
            (65.0, 8.0),
            (70.0, 7.0),
            (80.0, 6.0),
            (85.0, 5.0),
            (90.0, 3.0),
            (100.0, 1.0),
        ),
        CardSide.BACK: (
            (75.0, 10.0),
            (90.0, 9.0),
            (95.0, 5.0),
            (100.0, 1.0),
        ),
    },
    GradingScale.BGS: {
        CardSide.FRONT: (
            (50.5, 10.0),
            (55.0, 9.5),
            (60.0, 9.0),
            (65.0, 8.5),
            (70.0, 8.0),
            (75.0, 7.5),
            (80.0, 7.0),
            (85.0, 5.5),
            (90.0, 3.5),
            (100.0, 1.0),
        ),
        CardSide.BACK: (
            (55.0, 10.0),
            (60.0, 9.5),
            (65.0, 9.0),
            (70.0, 8.5),
            (75.0, 8.0),
            (85.0, 6.5),
            (90.0, 4.5),
            (100.0, 1.0),
        ),
    },
    GradingScale.CGC: {
        CardSide.FRONT: (
            (55.0, 10.0),
            (60.0, 9.0),
            (65.0, 8.0),
            (70.0, 7.0),
            (75.0, 6.0),
            (80.0, 5.0),
            (85.0, 4.0),
            (90.0, 3.0),
            (92.0, 2.0),
            (100.0, 1.0),
        ),
        CardSide.BACK: (
            (75.0, 10.0),
            (80.0, 9.0),
            (85.0, 8.0),
            (90.0, 7.0),
            (95.0, 4.0),
            (100.0, 1.0),
        ),
    },
}


@dataclass(frozen=True, slots=True)
class CenteringMeasurement:
    """Сырые пиксельные и процентные замеры отступов внутренней рамки."""

    left_px: float
    right_px: float
    top_px: float
    bottom_px: float
    left_pct: float
    right_pct: float
    top_pct: float
    bottom_pct: float
    max_horizontal_pct: float
    max_vertical_pct: float
    worst_axis_pct: float


def _coerce_side(side: CardSide | str) -> CardSide:
    try:
        return CardSide(side)
    except ValueError as exc:
        raise GeometryError(f"Некорректная сторона карты side={side!r}") from exc


def _coerce_scale(scale: GradingScale | str) -> GradingScale:
    try:
        return GradingScale(scale)
    except ValueError as exc:
        raise GeometryError(f"Некорректная шкала грейдинга scale={scale!r}") from exc


def _split_axis_percentages(first_px: float, second_px: float) -> tuple[float, float]:
    total = first_px + second_px
    if total <= 0.0 or not np.isfinite(total):
        raise GeometryError(
            f"Нулевой или некорректный суммарный отступ рамки по оси: {first_px}, {second_px}"
        )
    first_pct = round(100.0 * first_px / total, 2)
    second_pct = round(100.0 - first_pct, 2)
    if first_pct + second_pct != 100.0:
        second_pct = 100.0 - first_pct
    return first_pct, second_pct


def score_centering(
    worst_pct: float,
    *,
    side: CardSide,
    scale: GradingScale = GradingScale.PSA,
) -> float:
    """Переводит худший процент смещения по осям (50.0–100.0) в балл ``1.0–10.0``."""
    resolved_side = _coerce_side(side)
    resolved_scale = _coerce_scale(scale)

    pct = float(worst_pct)
    if not np.isfinite(pct) or pct < 50.0 or pct > 100.0:
        raise GeometryError(
            f"Худший процент центровки должен быть в диапазоне [50.0, 100.0], получено {worst_pct}"
        )

    breakpoints = CENTERING_SCORE_THRESHOLDS[resolved_scale][resolved_side]
    first_limit, first_score = breakpoints[0]
    if pct <= first_limit:
        return float(first_score)

    for idx in range(1, len(breakpoints)):
        prev_limit, prev_score = breakpoints[idx - 1]
        curr_limit, curr_score = breakpoints[idx]
        if pct <= curr_limit:
            span = curr_limit - prev_limit
            if span <= 0.0:
                return float(curr_score)
            alpha = (pct - prev_limit) / span
            interpolated = prev_score + alpha * (curr_score - prev_score)
            return round(max(1.0, min(10.0, interpolated)), 2)

    return float(breakpoints[-1][1])


def measure_border_margins(
    inner_mask: NDArray[Any],
    *,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
    mask_threshold: float = 0.5,
    central_band_ratio: float = DEFAULT_CENTRAL_BAND_RATIO,
    min_area_ratio: float = DEFAULT_MIN_INNER_AREA_RATIO,
) -> CenteringMeasurement:
    """Измеряет отступы внутренней рамки на канонической маске (1500x2100 px)."""
    expected_w, expected_h = _validate_output_size(canonical_size)
    if not np.isfinite(central_band_ratio) or central_band_ratio <= 0.0 or central_band_ratio > 1.0:
        raise GeometryError(
            f"central_band_ratio должен быть в (0.0, 1.0], получено {central_band_ratio}"
        )
    if not np.isfinite(min_area_ratio) or min_area_ratio <= 0.0 or min_area_ratio >= 1.0:
        raise GeometryError(f"min_area_ratio должен быть в (0.0, 1.0), получено {min_area_ratio}")

    binary = _binarize_mask(inner_mask, mask_threshold=mask_threshold, name="inner_mask")
    if binary.shape != (expected_h, expected_w):
        raise GeometryError(
            f"Ожидалась маска внутренней рамки {(expected_h, expected_w)}, "
            f"получена форма {binary.shape}"
        )

    if int(np.count_nonzero(binary)) == 0:
        raise GeometryError("Маска внутренней рамки пуста (нет активных пикселей)")

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise GeometryError("Не удалось выделить внешний контур внутренней рамки")

    largest_contour = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(largest_contour))
    min_required_area = min_area_ratio * float(expected_w * expected_h)
    if contour_area < min_required_area:
        raise GeometryError(
            f"Площадь внутренней рамки слишком мала ({contour_area:.1f} px² < "
            f"{min_required_area:.1f} px²)"
        )

    bx, by, bw, bh = cv2.boundingRect(largest_contour)
    if bw < 10 or bh < 10:
        raise GeometryError(f"Вырожденный габарит внутренней рамки: {bw}x{bh} px")

    # Оставляем только крупнейшую связную область и заполняем возможные внутренние дыры маски.
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, [largest_contour], -1, 255, thickness=cv2.FILLED)

    # Горизонтальные отступы (левый/правый) в центральной вертикальной полосе без углов.
    margin_y = int(round(0.5 * (1.0 - central_band_ratio) * float(bh)))
    y_start = by + margin_y
    y_end = max(y_start + 1, by + bh - margin_y)
    band_h = filled[y_start:y_end, :] > 0
    valid_rows = np.any(band_h, axis=1)
    if not bool(np.any(valid_rows)):
        raise GeometryError("Центральная горизонтальная полоса внутренней рамки пуста")

    active_rows = band_h[valid_rows]
    left_samples = np.argmax(active_rows, axis=1).astype(np.float64)
    right_samples = np.argmax(active_rows[:, ::-1], axis=1).astype(np.float64)

    # Вертикальные отступы (верхний/нижний) в центральной горизонтальной полосе без углов.
    margin_x = int(round(0.5 * (1.0 - central_band_ratio) * float(bw)))
    x_start = bx + margin_x
    x_end = max(x_start + 1, bx + bw - margin_x)
    band_v = filled[:, x_start:x_end] > 0
    valid_cols = np.any(band_v, axis=0)
    if not bool(np.any(valid_cols)):
        raise GeometryError("Центральная вертикальная полоса внутренней рамки пуста")

    active_cols = band_v[:, valid_cols]
    top_samples = np.argmax(active_cols, axis=0).astype(np.float64)
    bottom_samples = np.argmax(active_cols[::-1, :], axis=0).astype(np.float64)

    left_px = float(np.median(left_samples))
    right_px = float(np.median(right_samples))
    top_px = float(np.median(top_samples))
    bottom_px = float(np.median(bottom_samples))

    if left_px + right_px <= 0.0:
        raise GeometryError(
            "Внутренняя рамка касается обоих боковых краев (нулевой суммарный боковой отступ)"
        )
    if top_px + bottom_px <= 0.0:
        raise GeometryError(
            "Внутренняя рамка касается верхнего и нижнего краев (нулевой вертикальный отступ)"
        )

    left_pct, right_pct = _split_axis_percentages(left_px, right_px)
    top_pct, bottom_pct = _split_axis_percentages(top_px, bottom_px)

    max_horizontal_pct = max(left_pct, right_pct)
    max_vertical_pct = max(top_pct, bottom_pct)
    worst_axis_pct = max(max_horizontal_pct, max_vertical_pct)

    return CenteringMeasurement(
        left_px=left_px,
        right_px=right_px,
        top_px=top_px,
        bottom_px=bottom_px,
        left_pct=left_pct,
        right_pct=right_pct,
        top_pct=top_pct,
        bottom_pct=bottom_pct,
        max_horizontal_pct=max_horizontal_pct,
        max_vertical_pct=max_vertical_pct,
        worst_axis_pct=worst_axis_pct,
    )


def compute_centering(
    inner_mask: NDArray[Any],
    side: CardSide,
    scale: GradingScale = GradingScale.PSA,
    *,
    canonical_size: tuple[int, int] = CANONICAL_SIZE,
    mask_threshold: float = 0.5,
    central_band_ratio: float = DEFAULT_CENTRAL_BAND_RATIO,
    min_area_ratio: float = DEFAULT_MIN_INNER_AREA_RATIO,
) -> CenteringMetrics:
    """Рассчитывает геометрическую центровку карты и возвращает контракт ``CenteringMetrics``."""
    resolved_side = _coerce_side(side)
    resolved_scale = _coerce_scale(scale)

    measurement = measure_border_margins(
        inner_mask,
        canonical_size=canonical_size,
        mask_threshold=mask_threshold,
        central_band_ratio=central_band_ratio,
        min_area_ratio=min_area_ratio,
    )
    score = score_centering(
        measurement.worst_axis_pct,
        side=resolved_side,
        scale=resolved_scale,
    )

    return CenteringMetrics(
        side=resolved_side,
        left_pct=measurement.left_pct,
        right_pct=measurement.right_pct,
        top_pct=measurement.top_pct,
        bottom_pct=measurement.bottom_pct,
        score_10=score,
    )


def aggregate_centering_subgrade(
    front: CenteringMetrics,
    back: CenteringMetrics,
) -> float:
    """Агрегирует итоговый субгрейд центровки (``SubGrades.centering``) по лицу и обороту."""
    if front.side != CardSide.FRONT:
        raise GeometryError(f"Ожидалась центровка лицевой стороны (front), получено {front.side}")
    if back.side != CardSide.BACK:
        raise GeometryError(f"Ожидалась центровка оборотной стороны (back), получено {back.side}")

    combined = min(float(front.score_10), float(back.score_10))
    return round(max(1.0, min(10.0, combined)), 2)
