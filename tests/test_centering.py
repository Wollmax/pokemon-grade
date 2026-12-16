"""Юнит-тесты OpenCV-модуля расчета центровки (ml/geometry/centering.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from ml.geometry import (
    CANONICAL_HEIGHT,
    CANONICAL_WIDTH,
    GeometryError,
    aggregate_centering_subgrade,
    compute_centering,
    measure_border_margins,
    rectify_card,
    score_centering,
)
from shared.contracts import CardSide, CenteringMetrics, GradingScale


def _make_inner_mask(
    *,
    left_px: int,
    right_px: int,
    top_px: int,
    bottom_px: int,
    width: int = CANONICAL_WIDTH,
    height: int = CANONICAL_HEIGHT,
    corner_radius: int = 0,
) -> NDArray[np.uint8]:
    """Создает бинарную маску внутренней рамки с заданными отступами."""
    x1 = left_px
    x2 = width - right_px
    y1 = top_px
    y2 = height - bottom_px
    assert x2 > x1 and y2 > y1

    mask = np.zeros((height, width), dtype=np.uint8)
    if corner_radius <= 0:
        mask[y1:y2, x1:x2] = 255
        return mask

    r = min(corner_radius, (x2 - x1) // 3, (y2 - y1) // 3)
    cv2.rectangle(mask, (x1 + r, y1), (x2 - r - 1, y2 - 1), 255, -1)
    cv2.rectangle(mask, (x1, y1 + r), (x2 - 1, y2 - r - 1), 255, -1)
    for cx, cy in (
        (x1 + r, y1 + r),
        (x2 - r - 1, y1 + r),
        (x2 - r - 1, y2 - r - 1),
        (x1 + r, y2 - r - 1),
    ):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask


def test_perfect_centering_all_scales() -> None:
    mask = _make_inner_mask(left_px=100, right_px=100, top_px=140, bottom_px=140)

    for scale in (GradingScale.PSA, GradingScale.BGS, GradingScale.CGC):
        for side in (CardSide.FRONT, CardSide.BACK):
            metrics = compute_centering(mask, side=side, scale=scale)
            assert isinstance(metrics, CenteringMetrics)
            assert metrics.side == side
            assert metrics.left_pct == 50.0
            assert metrics.right_pct == 50.0
            assert metrics.top_pct == 50.0
            assert metrics.bottom_pct == 50.0
            assert metrics.left_pct + metrics.right_pct == 100.0
            assert metrics.top_pct + metrics.bottom_pct == 100.0
            assert metrics.score_10 == 10.0


@pytest.mark.parametrize(
    ("left_px", "right_px", "top_px", "bottom_px", "exp_left", "exp_top"),
    [
        (110, 90, 120, 120, 55.0, 50.0),
        (80, 120, 180, 120, 40.0, 60.0),
        (150, 50, 90, 210, 75.0, 30.0),
        (107, 98, 133, 147, 52.2, 47.5),
    ],
)
def test_asymmetric_centering_accuracy_and_sum_invariant(
    left_px: int,
    right_px: int,
    top_px: int,
    bottom_px: int,
    exp_left: float,
    exp_top: float,
) -> None:
    mask = _make_inner_mask(
        left_px=left_px,
        right_px=right_px,
        top_px=top_px,
        bottom_px=bottom_px,
    )
    metrics = compute_centering(mask, side=CardSide.FRONT, scale=GradingScale.PSA)

    assert metrics.left_pct + metrics.right_pct == 100.0
    assert metrics.top_pct + metrics.bottom_pct == 100.0
    assert abs(metrics.left_pct - exp_left) <= 0.1
    assert abs(metrics.top_pct - exp_top) <= 0.1


def test_robust_to_rounded_corners_noise_holes_and_edge_spikes() -> None:
    # Эталонная центровка: L=116, R=84 -> 58.0 / 42.0; T=126, B=174 -> 42.0 / 58.0.
    mask = _make_inner_mask(
        left_px=116,
        right_px=84,
        top_px=126,
        bottom_px=174,
        corner_radius=130,
    )

    rng = np.random.default_rng(42)
    # Добавляем случайные внешние шумовые пятна по краям.
    for _ in range(30):
        x = int(rng.integers(0, CANONICAL_WIDTH - 12))
        y = int(rng.integers(0, CANONICAL_HEIGHT - 12))
        if x < 90 or x > CANONICAL_WIDTH - 75:
            cv2.rectangle(mask, (x, y), (x + 8, y + 8), 255, -1)

    # Добавляем внутренние дыры и локальные зубцы/выступы на границе.
    cv2.circle(mask, (750, 1050), 90, 0, -1)
    mask[900:915, 40:116] = 255  # локальный шип слева на 15 строк
    mask[1200:1215, 1416:1460] = 255  # локальный шип справа

    measurement = measure_border_margins(mask)
    assert abs(measurement.left_pct - 58.0) < 0.5
    assert abs(measurement.right_pct - 42.0) < 0.5
    assert abs(measurement.top_pct - 42.0) < 0.5
    assert abs(measurement.bottom_pct - 58.0) < 0.5
    assert measurement.left_pct + measurement.right_pct == 100.0
    assert measurement.top_pct + measurement.bottom_pct == 100.0


def test_probabilistic_float_mask_and_hollow_frame_mask() -> None:
    filled = _make_inner_mask(left_px=104, right_px=96, top_px=150, bottom_px=150)
    # Полая рамка толщиной 12 px вместо сплошной заливки.
    eroded = cv2.erode(filled, np.ones((25, 25), dtype=np.uint8))
    hollow = cv2.subtract(filled, eroded)
    prob_hollow = hollow.astype(np.float32) / 255.0

    metrics = compute_centering(prob_hollow, side=CardSide.FRONT, scale=GradingScale.PSA)
    assert abs(metrics.left_pct - 52.0) < 0.5
    assert abs(metrics.top_pct - 50.0) < 0.5
    assert metrics.score_10 == 10.0


def test_scale_and_side_thresholds() -> None:
    # PSA: Front 55/45 -> 10.0, 60/40 -> 9.0, 65/35 -> 8.0, Back 75/25 -> 10.0, 90/10 -> 9.0
    assert score_centering(55.0, side=CardSide.FRONT, scale=GradingScale.PSA) == 10.0
    assert score_centering(60.0, side=CardSide.FRONT, scale=GradingScale.PSA) == 9.0
    assert 9.0 < score_centering(58.0, side=CardSide.FRONT, scale=GradingScale.PSA) < 10.0
    assert score_centering(65.0, side=CardSide.FRONT, scale=GradingScale.PSA) == 8.0
    assert score_centering(75.0, side=CardSide.BACK, scale=GradingScale.PSA) == 10.0
    assert score_centering(90.0, side=CardSide.BACK, scale=GradingScale.PSA) == 9.0
    assert score_centering(95.0, side=CardSide.BACK, scale=GradingScale.PSA) < 6.0

    # BGS строже PSA на границе 55/45 и 75/25 оборота
    assert score_centering(50.0, side=CardSide.FRONT, scale=GradingScale.BGS) == 10.0
    assert score_centering(55.0, side=CardSide.FRONT, scale=GradingScale.BGS) == 9.5
    assert score_centering(75.0, side=CardSide.BACK, scale=GradingScale.BGS) == 8.0

    # CGC: Front 55/45 -> 10.0, 75/25 -> 6.0; Back 75/25 -> 10.0, 80/20 -> 9.0
    assert score_centering(55.0, side=CardSide.FRONT, scale=GradingScale.CGC) == 10.0
    assert score_centering(75.0, side=CardSide.FRONT, scale=GradingScale.CGC) == 6.0
    assert score_centering(75.0, side=CardSide.BACK, scale=GradingScale.CGC) == 10.0
    assert score_centering(80.0, side=CardSide.BACK, scale=GradingScale.CGC) == 9.0
    assert score_centering(100.0, side=CardSide.FRONT, scale=GradingScale.CGC) == 1.0


def test_front_and_back_centering_differs_for_same_mask() -> None:
    # Центровка 70/30: для PSA Front это 7.0, для PSA Back это 10.0 (допуск до 75/25).
    mask = _make_inner_mask(left_px=140, right_px=60, top_px=150, bottom_px=150)

    front = compute_centering(mask, side=CardSide.FRONT, scale=GradingScale.PSA)
    back = compute_centering(mask, side=CardSide.BACK, scale=GradingScale.PSA)

    assert front.left_pct == 70.0
    assert back.left_pct == 70.0
    assert front.score_10 == 7.0
    assert back.score_10 == 10.0
    assert aggregate_centering_subgrade(front, back) == 7.0


def test_end_to_end_with_rectify_card_under_2_percent_error() -> None:
    # Эталон: L=124, R=76 (62/38), T=138, B=162 (46/54).
    canonical_inner = _make_inner_mask(
        left_px=124,
        right_px=76,
        top_px=138,
        bottom_px=162,
        corner_radius=45,
    )
    canonical_card = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH, 3), 210, dtype=np.uint8)
    canonical_card[canonical_inner > 0] = (50, 90, 160)
    canonical_outer = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH), 255, dtype=np.uint8)

    src_quad = np.array(
        [
            [0.0, 0.0],
            [float(CANONICAL_WIDTH - 1), 0.0],
            [float(CANONICAL_WIDTH - 1), float(CANONICAL_HEIGHT - 1)],
            [0.0, float(CANONICAL_HEIGHT - 1)],
        ],
        dtype=np.float32,
    )
    dst_quad = np.array(
        [
            [320.0, 180.0],
            [960.0, 220.0],
            [1020.0, 1140.0],
            [270.0, 1080.0],
        ],
        dtype=np.float32,
    )
    h_to_scene = np.asarray(cv2.getPerspectiveTransform(src_quad, dst_quad), dtype=np.float64)
    scene_img = cv2.warpPerspective(canonical_card, h_to_scene, (1400, 1400))
    scene_card_mask = cv2.warpPerspective(
        canonical_outer,
        h_to_scene,
        (1400, 1400),
        flags=cv2.INTER_NEAREST,
    )
    scene_inner_mask = cv2.warpPerspective(
        canonical_inner,
        h_to_scene,
        (1400, 1400),
        flags=cv2.INTER_NEAREST,
    )

    rectified = rectify_card(
        scene_img,
        card_mask=scene_card_mask,
        inner_mask=scene_inner_mask,
    )
    assert rectified.warped_inner_mask is not None
    metrics = compute_centering(
        rectified.warped_inner_mask,
        side=CardSide.FRONT,
        scale=GradingScale.PSA,
    )

    # Критерий готовности Фазы 2: расхождение <= 2.0% от эталонного замера.
    assert abs(metrics.left_pct - 62.0) <= 2.0
    assert abs(metrics.top_pct - 46.0) <= 2.0
    assert metrics.left_pct + metrics.right_pct == 100.0
    assert metrics.top_pct + metrics.bottom_pct == 100.0


def test_centering_error_cases() -> None:
    empty = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH), dtype=np.uint8)
    with pytest.raises(GeometryError):
        compute_centering(empty, side=CardSide.FRONT)

    wrong_size = np.full((CANONICAL_WIDTH, CANONICAL_HEIGHT), 255, dtype=np.uint8)
    with pytest.raises(GeometryError):
        compute_centering(wrong_size, side=CardSide.FRONT)

    tiny_blob = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH), dtype=np.uint8)
    tiny_blob[1000:1020, 700:720] = 255
    with pytest.raises(GeometryError):
        compute_centering(tiny_blob, side=CardSide.FRONT)

    full_no_border = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH), 255, dtype=np.uint8)
    with pytest.raises(GeometryError):
        compute_centering(full_no_border, side=CardSide.FRONT)

    nan_mask = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH), dtype=np.float32)
    nan_mask[100, 100] = np.nan
    with pytest.raises(GeometryError):
        compute_centering(nan_mask, side=CardSide.FRONT)

    with pytest.raises(GeometryError):
        score_centering(49.0, side=CardSide.FRONT)
    with pytest.raises(GeometryError):
        score_centering(101.0, side=CardSide.FRONT)

    valid_front = compute_centering(
        _make_inner_mask(left_px=100, right_px=100, top_px=100, bottom_px=100),
        side=CardSide.FRONT,
    )
    with pytest.raises(GeometryError):
        aggregate_centering_subgrade(valid_front, valid_front)
