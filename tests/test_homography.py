"""Юнит-тесты OpenCV-модуля гомографии (ml/geometry/homography.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from ml.geometry import (
    CANONICAL_HEIGHT,
    CANONICAL_SIZE,
    CANONICAL_WIDTH,
    GeometryError,
    RectificationResult,
    canonical_bbox_to_normalized,
    compute_homography,
    extract_card_corners,
    mask_to_normalized_bbox,
    normalized_bbox_to_canonical,
    order_corners,
    project_bbox_to_normalized,
    rectify_card,
    transform_points,
    warp_mask,
)
from shared.contracts import NormalizedBBox


def _make_canonical_card(
    *,
    width: int = CANONICAL_WIDTH,
    height: int = CANONICAL_HEIGHT,
    inner_margin_x: float = 0.12,
    inner_margin_y: float = 0.10,
    slab_border_ratio: float = 0.0,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Создает синтетическую карту в каноническом пространстве и маску внутренней рамки.

    Цвета углов внутри карты уникальны (BGR):
    - TL: красный (0, 0, 255)
    - TR: зеленый (0, 255, 0)
    - BR: синий (255, 0, 0)
    - BL: желтый (0, 255, 255)
    Центральная внутренняя рамка — темно-синяя (180, 120, 40).
    Опциональная внешняя кромка слаба (если slab_border_ratio > 0) — ярко-пурпурная (255, 0, 255).
    """
    card = np.full((height, width, 3), 230, dtype=np.uint8)

    ix1 = int(round(inner_margin_x * width))
    ix2 = int(round((1.0 - inner_margin_x) * width))
    iy1 = int(round(inner_margin_y * height))
    iy2 = int(round((1.0 - inner_margin_y) * height))

    # Уникальные цветовые маркеры в 4 квадрантах внутри рамки, чтобы проверять ориентацию.
    patch_w = width // 5
    patch_h = height // 6
    card[iy1 : iy1 + patch_h, ix1 : ix1 + patch_w] = (0, 0, 255)  # TL: red
    card[iy1 : iy1 + patch_h, ix2 - patch_w : ix2] = (0, 255, 0)  # TR: green
    card[iy2 - patch_h : iy2, ix2 - patch_w : ix2] = (255, 0, 0)  # BR: blue
    card[iy2 - patch_h : iy2, ix1 : ix1 + patch_w] = (0, 255, 255)  # BL: yellow

    # Внутреннее окно арта.
    ax1 = int(round(0.25 * width))
    ax2 = int(round(0.75 * width))
    ay1 = int(round(0.22 * height))
    ay2 = int(round(0.78 * height))
    card[ay1:ay2, ax1:ax2] = (180, 120, 40)

    inner_mask = np.zeros((height, width), dtype=np.uint8)
    inner_mask[ay1:ay2, ax1:ax2] = 255

    if slab_border_ratio > 0.0:
        bx = int(round(slab_border_ratio * width))
        by = int(round(slab_border_ratio * height))
        card[:by, :] = (255, 0, 255)
        card[height - by :, :] = (255, 0, 255)
        card[:, :bx] = (255, 0, 255)
        card[:, width - bx :] = (255, 0, 255)

    return card, inner_mask


def _make_rounded_rect_mask(
    width: int,
    height: int,
    radius: int,
) -> NDArray[np.uint8]:
    """Рисует бинарную маску прямоугольника со скругленными углами."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(mask, (radius, 0), (width - radius - 1, height - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (width - 1, height - radius - 1), 255, -1)
    for cx, cy in (
        (radius, radius),
        (width - radius - 1, radius),
        (width - radius - 1, height - radius - 1),
        (radius, height - radius - 1),
    ):
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    return mask


def _warp_canonical_to_scene(
    canonical_img: NDArray[np.uint8],
    canonical_card_mask: NDArray[np.uint8],
    canonical_inner_mask: NDArray[np.uint8],
    dst_quad: NDArray[np.float32],
    scene_size: tuple[int, int] = (1400, 1400),
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.float64]]:
    """Проецирует каноническую карту на темный фон с заданной перспективой."""
    h, w = canonical_img.shape[:2]
    src_quad = np.array(
        [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]],
        dtype=np.float32,
    )
    h_to_scene = np.asarray(cv2.getPerspectiveTransform(src_quad, dst_quad), dtype=np.float64)
    scene_w, scene_h = scene_size

    scene = np.full((scene_h, scene_w, 3), 25, dtype=np.uint8)
    warped_card = cv2.warpPerspective(
        canonical_img,
        h_to_scene,
        (scene_w, scene_h),
        flags=cv2.INTER_LINEAR,
    )
    scene_card_mask = cv2.warpPerspective(
        canonical_card_mask,
        h_to_scene,
        (scene_w, scene_h),
        flags=cv2.INTER_NEAREST,
    )
    scene_inner_mask = cv2.warpPerspective(
        canonical_inner_mask,
        h_to_scene,
        (scene_w, scene_h),
        flags=cv2.INTER_NEAREST,
    )
    scene[scene_card_mask > 0] = warped_card[scene_card_mask > 0]
    return scene, scene_card_mask, scene_inner_mask, h_to_scene


def test_perspective_rectification_and_inner_mask_alignment() -> None:
    card, inner_mask = _make_canonical_card()
    full_mask = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH), 255, dtype=np.uint8)

    dst_quad = np.array(
        [
            [360.0, 170.0],
            [980.0, 230.0],
            [1060.0, 1180.0],
            [290.0, 1110.0],
        ],
        dtype=np.float32,
    )
    scene, scene_card_mask, scene_inner_mask, _ = _warp_canonical_to_scene(
        card, full_mask, inner_mask, dst_quad
    )

    result = rectify_card(scene, card_mask=scene_card_mask, inner_mask=scene_inner_mask)
    assert isinstance(result, RectificationResult)
    assert result.warped_image.shape == (CANONICAL_HEIGHT, CANONICAL_WIDTH, 3)
    assert result.warped_image.dtype == np.uint8
    assert result.rotated_to_portrait is False
    assert result.is_slabbed is False
    assert result.warped_inner_mask is not None
    assert result.warped_inner_mask.shape == (CANONICAL_HEIGHT, CANONICAL_WIDTH)

    # Проверяем точность восстановленных углов и обратимость матрицы гомографии.
    max_corner_err = float(np.max(np.linalg.norm(result.ordered_corners - dst_quad, axis=1)))
    assert max_corner_err < 3.0

    identity = result.homography_matrix @ result.inverse_homography_matrix
    identity = identity / identity[2, 2]
    assert np.allclose(identity, np.eye(3), atol=1e-6)

    # Проверяем цвета маркеров в 4 квадрантах (ориентация TL/TR/BR/BL сохранена).
    tl_px = result.warped_image[350, 260]
    tr_px = result.warped_image[350, 1240]
    br_px = result.warped_image[1750, 1240]
    bl_px = result.warped_image[1750, 260]
    assert tl_px[2] > 200 and tl_px[0] < 40 and tl_px[1] < 40  # Red
    assert tr_px[1] > 200 and tr_px[0] < 40 and tr_px[2] < 40  # Green
    assert br_px[0] > 200 and br_px[1] < 40 and br_px[2] < 40  # Blue
    assert bl_px[1] > 200 and bl_px[2] > 200 and bl_px[0] < 40  # Yellow

    # Проверяем точный перенос маски внутренней рамки (IoU > 0.98).
    inter = int(np.count_nonzero((result.warped_inner_mask > 0) & (inner_mask > 0)))
    union = int(np.count_nonzero((result.warped_inner_mask > 0) | (inner_mask > 0)))
    assert inter / union > 0.98


def test_landscape_orientation_auto_rotates_to_portrait() -> None:
    card, inner_mask = _make_canonical_card()
    full_mask = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH), 255, dtype=np.uint8)

    # Проецируем карту горизонтально (поворот на 90° против часовой стрелки + перспектива).
    landscape_quad = np.array(
        [
            [200.0, 900.0],  # canonical TL -> bottom-left в сцене
            [230.0, 320.0],  # canonical TR -> top-left в сцене
            [1150.0, 350.0],  # canonical BR -> top-right в сцене
            [1110.0, 930.0],  # canonical BL -> bottom-right в сцене
        ],
        dtype=np.float32,
    )
    scene, scene_card_mask, scene_inner_mask, _ = _warp_canonical_to_scene(
        card, full_mask, inner_mask, landscape_quad
    )

    result = rectify_card(scene, card_mask=scene_card_mask, inner_mask=scene_inner_mask)
    assert result.warped_image.shape == (CANONICAL_HEIGHT, CANONICAL_WIDTH, 3)
    assert result.rotated_to_portrait is True
    assert result.warped_inner_mask is not None

    # Внутреннее окно арта должно сохранить портретные пропорции (не сплющено).
    inner_bbox = mask_to_normalized_bbox(result.warped_inner_mask)
    assert abs((inner_bbox.x2 - inner_bbox.x1) - 0.50) < 0.03
    assert abs((inner_bbox.y2 - inner_bbox.y1) - 0.56) < 0.03


def test_landscape_with_slab_crop_preserves_portrait_orientation() -> None:
    card, inner_mask = _make_canonical_card(slab_border_ratio=0.04)
    full_mask = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH), 255, dtype=np.uint8)

    landscape_quad = np.array(
        [
            [180.0, 920.0],
            [180.0, 320.0],
            [1020.0, 320.0],
            [1020.0, 920.0],
        ],
        dtype=np.float32,
    )
    scene, scene_card_mask, scene_inner_mask, _ = _warp_canonical_to_scene(
        card, full_mask, inner_mask, landscape_quad
    )

    result = rectify_card(
        scene,
        card_mask=scene_card_mask,
        inner_mask=scene_inner_mask,
        is_slabbed=True,
        slab_inset_ratio=0.06,
    )
    assert result.rotated_to_portrait is True
    assert result.is_slabbed is True
    assert result.warped_image.shape == (CANONICAL_HEIGHT, CANONICAL_WIDTH, 3)

    # Пурпурной рамки слаба (255, 0, 255) не должно остаться ни в одном пикселе.
    magenta_mask = (
        (result.warped_image[:, :, 0] > 200)
        & (result.warped_image[:, :, 1] < 50)
        & (result.warped_image[:, :, 2] > 200)
    )
    assert int(np.count_nonzero(magenta_mask)) == 0

    # Проверка, что внутренняя маска по-прежнему в портретных пропорциях (примерно 0.5 / 0.88).
    assert result.warped_inner_mask is not None
    inner_bbox = mask_to_normalized_bbox(result.warped_inner_mask)
    expected_w = 0.50 / (1.0 - 0.12)
    expected_h = 0.56 / (1.0 - 0.12)
    assert abs((inner_bbox.x2 - inner_bbox.x1) - expected_w) < 0.03
    assert abs((inner_bbox.y2 - inner_bbox.y1) - expected_h) < 0.03


def test_rounded_corners_and_noisy_probability_mask() -> None:
    card, inner_mask = _make_canonical_card()
    # Скругленные углы ~5% ширины (как у реальных карт Pokémon).
    rounded_mask = _make_rounded_rect_mask(CANONICAL_WIDTH, CANONICAL_HEIGHT, radius=75)

    dst_quad = np.array(
        [
            [330.0, 180.0],
            [970.0, 210.0],
            [1020.0, 1140.0],
            [270.0, 1090.0],
        ],
        dtype=np.float32,
    )
    scene, scene_card_mask, scene_inner_mask, _ = _warp_canonical_to_scene(
        card, rounded_mask, inner_mask, dst_quad
    )

    # Имитируем неровную вероятностную маску YOLOv11s-seg:
    # небольшие зубцы на границе, внутренняя дырка и пара изолированных шумовых пятен.
    rng = np.random.default_rng(42)
    prob_mask = (scene_card_mask > 0).astype(np.float32) * 0.92
    contours, _ = cv2.findContours(scene_card_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    border_pts = contours[0].reshape(-1, 2)
    for pt in border_pts[::18]:
        r = int(rng.integers(2, 5))
        val = float(rng.choice([0.05, 0.95]))
        cv2.circle(prob_mask, (int(pt[0]), int(pt[1])), r, val, -1)

    # Внутренняя дырка и внешние шумовые пятна.
    cv2.circle(prob_mask, (650, 650), 25, 0.0, -1)
    cv2.rectangle(prob_mask, (20, 20), (45, 45), 0.95, -1)
    cv2.rectangle(prob_mask, (1320, 1300), (1360, 1340), 0.95, -1)

    corners = extract_card_corners(prob_mask, mask_threshold=0.5)
    max_err = float(np.max(np.linalg.norm(corners - dst_quad, axis=1)))
    assert max_err < 6.0

    result = rectify_card(scene, card_mask=prob_mask, inner_mask=scene_inner_mask)
    assert result.warped_image.shape == (CANONICAL_HEIGHT, CANONICAL_WIDTH, 3)
    assert result.warped_inner_mask is not None
    inter = int(np.count_nonzero((result.warped_inner_mask > 0) & (inner_mask > 0)))
    union = int(np.count_nonzero((result.warped_inner_mask > 0) | (inner_mask > 0)))
    assert inter / union > 0.96


def test_slab_inset_removes_bezel_and_label_and_keeps_mask_aligned() -> None:
    # Моделируем карту с толстой внешней рамкой пластикового слаба (4% с каждой стороны)
    # и дополнительной верхней полосой этикетки (7% сверху).
    card, inner_mask = _make_canonical_card(slab_border_ratio=0.04)
    label_height = int(round(0.07 * CANONICAL_HEIGHT))
    card[:label_height, :] = (255, 0, 255)
    full_mask = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH), 255, dtype=np.uint8)

    dst_quad = np.array(
        [
            [350.0, 140.0],
            [990.0, 190.0],
            [1050.0, 1210.0],
            [290.0, 1140.0],
        ],
        dtype=np.float32,
    )
    scene, scene_card_mask, scene_inner_mask, _ = _warp_canonical_to_scene(
        card, full_mask, inner_mask, dst_quad
    )

    inset = (0.05, 0.08, 0.05, 0.05)
    result = rectify_card(
        scene,
        card_mask=scene_card_mask,
        inner_mask=scene_inner_mask,
        is_slabbed=True,
        slab_inset_ratio=inset,
    )
    assert result.is_slabbed is True
    assert result.slab_inset_ratios == inset
    assert result.warped_image.shape == (CANONICAL_HEIGHT, CANONICAL_WIDTH, 3)

    # Ни одного пикселя этикетки или пластикового бортика слаба не должно попасть в скан.
    magenta_mask = (
        (result.warped_image[:, :, 0] > 200)
        & (result.warped_image[:, :, 1] < 50)
        & (result.warped_image[:, :, 2] > 200)
    )
    assert int(np.count_nonzero(magenta_mask)) == 0

    # crop_corners должны быть строго внутри ordered_corners.
    for pt in result.crop_corners:
        assert cv2.pointPolygonTest(result.ordered_corners, (float(pt[0]), float(pt[1])), False) > 0

    # Проверка совмещения warped_inner_mask с темно-синим артом (180, 120, 40) в warped_image.
    assert result.warped_inner_mask is not None
    art_pixels = (
        (np.abs(result.warped_image[:, :, 0].astype(np.int16) - 180) < 25)
        & (np.abs(result.warped_image[:, :, 1].astype(np.int16) - 120) < 25)
        & (np.abs(result.warped_image[:, :, 2].astype(np.int16) - 40) < 25)
    )
    mask_pixels = result.warped_inner_mask > 0
    alignment_iou = int(np.count_nonzero(art_pixels & mask_pixels)) / int(
        np.count_nonzero(art_pixels | mask_pixels)
    )
    assert alignment_iou > 0.97


def test_bbox_and_point_projections_to_normalized_bbox() -> None:
    card, inner_mask = _make_canonical_card()
    full_mask = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH), 255, dtype=np.uint8)
    dst_quad = np.array(
        [
            [340.0, 160.0],
            [960.0, 220.0],
            [1040.0, 1180.0],
            [280.0, 1120.0],
        ],
        dtype=np.float32,
    )
    scene, _, _, h_to_scene = _warp_canonical_to_scene(card, full_mask, inner_mask, dst_quad)

    # Известный дефект в каноническом пространстве [0.20..0.30, 0.40..0.50].
    expected = NormalizedBBox(x1=0.20, y1=0.40, x2=0.30, y2=0.50)
    cx1, cy1, cx2, cy2 = normalized_bbox_to_canonical(expected)
    canonical_pts = np.array([[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]], dtype=np.float64)
    scene_pts = transform_points(canonical_pts, h_to_scene)
    src_bbox = (
        float(np.min(scene_pts[:, 0])),
        float(np.min(scene_pts[:, 1])),
        float(np.max(scene_pts[:, 0])),
        float(np.max(scene_pts[:, 1])),
    )

    # Проецируем обратно в каноническое пространство через гомографию.
    result = rectify_card(scene, corners=dst_quad)
    projected = project_bbox_to_normalized(src_bbox, result.homography_matrix)
    assert isinstance(projected, NormalizedBBox)
    # Из-за axis-aligned огибающей в сцене проецированный bbox содержит исходный квадрат.
    assert projected.x1 <= expected.x1 + 0.01
    assert projected.y1 <= expected.y1 + 0.01
    assert projected.x2 >= expected.x2 - 0.01
    assert projected.y2 >= expected.y2 - 0.01
    assert abs(projected.x1 - expected.x1) < 0.03
    assert abs(projected.y2 - expected.y2) < 0.03

    # Проверка roundtrip canonical <-> normalized.
    roundtrip = canonical_bbox_to_normalized(normalized_bbox_to_canonical(expected))
    assert roundtrip == expected

    # Проверка самостоятельного warp_mask (строго бинарные значения 0 и 255).
    warped_m = warp_mask(
        cv2.warpPerspective(inner_mask, h_to_scene, (1400, 1400), flags=cv2.INTER_NEAREST),
        result.homography_matrix,
    )
    assert set(np.unique(warped_m).tolist()).issubset({0, 255})


def test_order_corners_handles_shuffled_input_and_tilts() -> None:
    # Перемешанные углы портретной карты.
    tl, tr, br, bl = (100.0, 120.0), (400.0, 130.0), (410.0, 560.0), (95.0, 550.0)
    shuffled = [br, tl, bl, tr]
    ordered = order_corners(shuffled)
    assert np.allclose(ordered, np.array([tl, tr, br, bl], dtype=np.float32))

    # Проверка compute_homography напрямую.
    h_mat, h_inv = compute_homography(shuffled)
    mapped = transform_points(ordered, h_mat)
    expected_dst = np.array(
        [
            [0.0, 0.0],
            [CANONICAL_WIDTH - 1, 0.0],
            [CANONICAL_WIDTH - 1, CANONICAL_HEIGHT - 1],
            [0.0, CANONICAL_HEIGHT - 1],
        ],
        dtype=np.float32,
    )
    assert np.allclose(mapped, expected_dst, atol=1e-3)
    assert np.allclose(transform_points(expected_dst, h_inv), ordered, atol=1e-3)


@pytest.mark.parametrize(
    "bad_corners",
    [
        # Вогнутый (невыпуклый) четырехугольник
        [(100, 100), (500, 100), (250, 250), (100, 500)],
        # Коллинеарные точки (нулевая площадь)
        [(10, 10), (100, 100), (200, 200), (300, 300)],
        # Дублирующиеся углы
        [(100, 100), (400, 100), (400, 500), (400, 500)],
        # Слишком маленькая площадь
        [(0, 0), (5, 0), (5, 5), (0, 5)],
        # NaN в координатах
        [(0, 0), (300, 0), (300, float("nan")), (0, 420)],
    ],
)
def test_invalid_corners_raise_geometry_error(bad_corners: list[tuple[float, float]]) -> None:
    with pytest.raises(GeometryError):
        order_corners(bad_corners)


def test_invalid_masks_and_arguments_raise_geometry_error() -> None:
    img = np.zeros((600, 600, 3), dtype=np.uint8)

    # Пустая маска
    empty_mask = np.zeros((600, 600), dtype=np.uint8)
    with pytest.raises(GeometryError):
        rectify_card(img, card_mask=empty_mask)

    # Слишком маленькая маска (< 1% площади)
    tiny_mask = np.zeros((600, 600), dtype=np.uint8)
    cv2.rectangle(tiny_mask, (100, 100), (120, 120), 255, -1)
    with pytest.raises(GeometryError):
        rectify_card(img, card_mask=tiny_mask, min_area_ratio=0.01)

    # Несовпадение размеров card_mask и image
    wrong_shape_mask = np.full((300, 300), 255, dtype=np.uint8)
    with pytest.raises(GeometryError):
        rectify_card(img, card_mask=wrong_shape_mask)

    # Несовпадение размеров inner_mask и image
    valid_corners = [(100, 50), (400, 50), (400, 470), (100, 470)]
    with pytest.raises(GeometryError):
        rectify_card(img, corners=valid_corners, inner_mask=wrong_shape_mask)

    # Не передан ни card_mask, ни corners — или переданы оба одновременно
    with pytest.raises(GeometryError):
        rectify_card(img)

    full_mask = np.full((600, 600), 255, dtype=np.uint8)
    with pytest.raises(GeometryError):
        rectify_card(img, card_mask=full_mask, corners=valid_corners)

    # Некорректный slab_inset_ratio
    with pytest.raises(GeometryError):
        rectify_card(img, corners=valid_corners, is_slabbed=True, slab_inset_ratio=-0.05)
    with pytest.raises(GeometryError):
        rectify_card(img, corners=valid_corners, is_slabbed=True, slab_inset_ratio=0.5)
    with pytest.raises(GeometryError):
        rectify_card(
            img,
            corners=valid_corners,
            is_slabbed=True,
            slab_inset_ratio=(0.45, 0.05, 0.45, 0.05),
        )

    # Пустая каноническая маска для mask_to_normalized_bbox
    with pytest.raises(GeometryError):
        mask_to_normalized_bbox(np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH), dtype=np.uint8))

    # BBox полностью за пределами канонического скана
    with pytest.raises(GeometryError):
        canonical_bbox_to_normalized((2000.0, 2500.0, 2200.0, 2700.0), output_size=CANONICAL_SIZE)
