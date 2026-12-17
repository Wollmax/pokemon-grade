"""Юнит-тесты генератора кропов и обратного маппинга координат (ml/geometry/crops.py)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from ml.geometry import (
    CANONICAL_HEIGHT,
    CANONICAL_WIDTH,
    CORNER_CROP_SIZE,
    DEFAULT_EDGE_SEGMENT_LENGTH,
    CardCropsBundle,
    CropKind,
    CropRegion,
    GeometryError,
    crop_normalized_bbox_to_normalized,
    crop_pixel_bbox_to_canonical,
    crop_pixel_bbox_to_normalized,
    generate_all_crops,
    generate_corner_crops,
    generate_edge_crops,
    generate_surface_tiles,
    normalized_bbox_to_crop_pixel,
)
from shared.contracts import NormalizedBBox


def _make_unique_canonical_scan() -> NDArray[np.uint8]:
    """Создает скан 1500x2100x3 с уникальными значениями по координатам."""
    ys = np.arange(CANONICAL_HEIGHT, dtype=np.uint16)[:, None]
    xs = np.arange(CANONICAL_WIDTH, dtype=np.uint16)[None, :]
    ch0 = np.broadcast_to((xs % 256).astype(np.uint8), (CANONICAL_HEIGHT, CANONICAL_WIDTH))
    ch1 = np.broadcast_to((ys % 256).astype(np.uint8), (CANONICAL_HEIGHT, CANONICAL_WIDTH))
    ch2 = (((xs // 8) + (ys // 16)) % 256).astype(np.uint8)
    return np.stack([ch0, ch1, ch2], axis=-1)


def test_corner_crops_strictly_512x512_and_lossless() -> None:
    scan = _make_unique_canonical_scan()
    corners = generate_corner_crops(scan)

    assert len(corners) == 4
    assert [c.name for c in corners] == ["corner_tl", "corner_tr", "corner_br", "corner_bl"]

    expected_boxes = {
        "corner_tl": (0, 0, CORNER_CROP_SIZE, CORNER_CROP_SIZE),
        "corner_tr": (CANONICAL_WIDTH - CORNER_CROP_SIZE, 0, CANONICAL_WIDTH, CORNER_CROP_SIZE),
        "corner_br": (
            CANONICAL_WIDTH - CORNER_CROP_SIZE,
            CANONICAL_HEIGHT - CORNER_CROP_SIZE,
            CANONICAL_WIDTH,
            CANONICAL_HEIGHT,
        ),
        "corner_bl": (0, CANONICAL_HEIGHT - CORNER_CROP_SIZE, CORNER_CROP_SIZE, CANONICAL_HEIGHT),
    }

    for crop in corners:
        assert isinstance(crop, CropRegion)
        assert crop.kind == CropKind.CORNER
        assert crop.image.shape == (512, 512, 3)
        assert crop.image.dtype == np.uint8
        assert crop.width == 512
        assert crop.height == 512
        assert crop.bbox_px == expected_boxes[crop.name]
        x1, y1, x2, y2 = crop.bbox_px
        assert np.array_equal(crop.image, scan[y1:y2, x1:x2])


def test_edge_crops_dimensions_and_content() -> None:
    scan = _make_unique_canonical_scan()
    edges = generate_edge_crops(scan, edge_width=240)

    assert len(edges) == 4
    assert [e.name for e in edges] == ["edge_top", "edge_bottom", "edge_left", "edge_right"]

    by_name = {e.name: e for e in edges}
    assert by_name["edge_top"].image.shape == (240, CANONICAL_WIDTH, 3)
    assert by_name["edge_bottom"].image.shape == (240, CANONICAL_WIDTH, 3)
    assert by_name["edge_left"].image.shape == (CANONICAL_HEIGHT, 240, 3)
    assert by_name["edge_right"].image.shape == (CANONICAL_HEIGHT, 240, 3)

    for edge in edges:
        assert edge.kind == CropKind.EDGE
        x1, y1, x2, y2 = edge.bbox_px
        assert np.array_equal(edge.image, scan[y1:y2, x1:x2])


def test_edge_crops_segmented_tiling_and_roundtrip() -> None:
    scan = _make_unique_canonical_scan()
    edges = generate_edge_crops(scan, edge_width=256, segment_length=DEFAULT_EDGE_SEGMENT_LENGTH)

    # 1500 px при 640/0.25 -> 3 сегмента (top, bottom); 2100 px -> 5 сегментов (left, right)
    assert len(edges) == 16
    top_segs = [e for e in edges if e.name.startswith("edge_top_")]
    left_segs = [e for e in edges if e.name.startswith("edge_left_")]
    assert len(top_segs) == 3
    assert len(left_segs) == 5
    assert all(e.image.shape == (256, 640, 3) for e in top_segs)
    assert all(e.image.shape == (640, 256, 3) for e in left_segs)

    # Полное покрытие по всей длине краёв
    top_cov = np.zeros(CANONICAL_WIDTH, dtype=np.int32)
    for seg in top_segs:
        top_cov[seg.bbox_px[0] : seg.bbox_px[2]] += 1
    assert bool(np.all(top_cov >= 1))

    left_cov = np.zeros(CANONICAL_HEIGHT, dtype=np.int32)
    for seg in left_segs:
        left_cov[seg.bbox_px[1] : seg.bbox_px[3]] += 1
    assert bool(np.all(left_cov >= 1))

    # Round-trip координат на сегменте края
    seg = left_segs[2]
    local_px = (20.0, 100.0, 120.0, 220.0)
    norm = crop_pixel_bbox_to_normalized(seg, local_px)
    rec = normalized_bbox_to_crop_pixel(seg, norm)
    assert rec is not None
    assert np.allclose(rec, local_px, atol=1e-4)


@pytest.mark.parametrize(
    ("tile_size", "overlap"),
    [
        (640, 0.25),
        ((512, 700), 0.20),
        (500, 0.0),
        (750, 0.50),
    ],
)
def test_surface_tiles_full_coverage_and_overlap(
    tile_size: int | tuple[int, int],
    overlap: float,
) -> None:
    scan = _make_unique_canonical_scan()
    tiles = generate_surface_tiles(scan, tile_size=tile_size, overlap=overlap)
    assert len(tiles) > 0

    exp_w, exp_h = (tile_size, tile_size) if isinstance(tile_size, int) else tile_size
    coverage = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH), dtype=np.int32)

    for tile in tiles:
        assert tile.kind == CropKind.SURFACE
        assert tile.image.shape == (exp_h, exp_w, 3)
        x1, y1, x2, y2 = tile.bbox_px
        assert np.array_equal(tile.image, scan[y1:y2, x1:x2])
        coverage[y1:y2, x1:x2] += 1

    # 100% покрытие площади канонического скана 1500x2100 px.
    assert bool(np.all(coverage >= 1))

    # Проверяем реальное перекрытие между соседними тайлами по X и Y.
    if overlap > 0.0:
        row0 = [t for t in tiles if t.name.startswith("surface_r0_")]
        for left_tile, right_tile in zip(row0, row0[1:], strict=False):
            ov_px = left_tile.bbox_px[2] - right_tile.bbox_px[0]
            assert ov_px / float(exp_w) >= overlap - 1e-6


def test_generate_all_crops_bundle_and_grayscale_support() -> None:
    gray_scan = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH), dtype=np.uint8)
    bundle = generate_all_crops(gray_scan)

    assert isinstance(bundle, CardCropsBundle)
    assert len(bundle.corners) == 4
    assert len(bundle.edges) == 4
    assert len(bundle.surface_tiles) == 15  # (3 cols x 5 rows) при 640px, overlap=0.25
    assert len(bundle.all_crops) == 23
    assert bundle.get("corner_br").image.shape == (512, 512)

    with pytest.raises(GeometryError):
        bundle.get("nonexistent_crop")


def test_roundtrip_coordinate_mapping_from_crops_to_normalized_bbox() -> None:
    scan = _make_unique_canonical_scan()
    bundle = generate_all_crops(scan)

    for crop_name, local_px in (
        ("corner_tl", (20.0, 30.0, 120.0, 180.0)),
        ("corner_br", (400.0, 410.0, 500.0, 510.0)),
        ("edge_bottom", (310.0, 40.0, 450.0, 210.0)),
        ("surface_r2_c1", (100.0, 120.0, 260.0, 300.0)),
    ):
        crop = bundle.get(crop_name)
        global_norm = crop_pixel_bbox_to_normalized(crop, local_px)
        assert isinstance(global_norm, NormalizedBBox)

        # Round-trip обратно в пиксели того же кропа.
        recovered_px = normalized_bbox_to_crop_pixel(crop, global_norm)
        assert recovered_px is not None
        assert np.allclose(recovered_px, local_px, atol=1e-4)

        # Проверка варианта из нормализованных координат [0.0, 1.0] кропа.
        local_norm = NormalizedBBox(
            x1=local_px[0] / crop.width,
            y1=local_px[1] / crop.height,
            x2=local_px[2] / crop.width,
            y2=local_px[3] / crop.height,
        )
        from_local_norm = crop_normalized_bbox_to_normalized(crop, local_norm)
        assert np.isclose(from_local_norm.x1, global_norm.x1, atol=1e-6)
        assert np.isclose(from_local_norm.y1, global_norm.y1, atol=1e-6)
        assert np.isclose(from_local_norm.x2, global_norm.x2, atol=1e-6)
        assert np.isclose(from_local_norm.y2, global_norm.y2, atol=1e-6)


def test_coordinate_mapping_clipping_and_disjoint_cases() -> None:
    scan = _make_unique_canonical_scan()
    bundle = generate_all_crops(scan)
    corner_br = bundle.get("corner_br")  # (988, 1588, 1500, 2100)

    # Выход за границы кропа справа/снизу с clip=True корректно обрезается до 1.0.
    clipped = crop_pixel_bbox_to_normalized(corner_br, (480.0, 490.0, 540.0, 530.0), clip=True)
    assert clipped.x1 == pytest.approx((988.0 + 480.0) / CANONICAL_WIDTH)
    assert clipped.y1 == pytest.approx((1588.0 + 490.0) / CANONICAL_HEIGHT)
    assert clipped.x2 == 1.0
    assert clipped.y2 == 1.0

    # Нормализованный кортеж кропа с небольшим перехлестом [-0.05, 1.05].
    clipped_norm = crop_normalized_bbox_to_normalized(
        corner_br,
        (-0.05, 0.5, 0.5, 1.05),
        clip=True,
    )
    assert clipped_norm.x1 == pytest.approx(988.0 / CANONICAL_WIDTH)
    assert clipped_norm.y2 == 1.0

    # Без clip=True выход за пределы кропа должен падать с GeometryError.
    with pytest.raises(GeometryError):
        crop_pixel_bbox_to_canonical(corner_br, (-1.0, 10.0, 50.0, 50.0), clip=False)
    with pytest.raises(GeometryError):
        crop_normalized_bbox_to_normalized(corner_br, (-0.1, 0.1, 0.5, 0.5), clip=False)

    # Бокс целиком за пределами кропа невалиден даже при clip=True.
    with pytest.raises(GeometryError):
        crop_pixel_bbox_to_normalized(corner_br, (520.0, 10.0, 560.0, 40.0), clip=True)

    # Непересекающийся глобальный bbox возвращает None при проекции в кроп.
    tl_only = NormalizedBBox(x1=0.01, y1=0.01, x2=0.10, y2=0.10)
    assert normalized_bbox_to_crop_pixel(corner_br, tl_only) is None


def test_crops_validation_errors() -> None:
    wrong_shape = np.zeros((1000, 1000, 3), dtype=np.uint8)
    with pytest.raises(GeometryError):
        generate_all_crops(wrong_shape)

    landscape_shape = np.zeros((CANONICAL_WIDTH, CANONICAL_HEIGHT, 3), dtype=np.uint8)
    with pytest.raises(GeometryError):
        generate_corner_crops(landscape_shape)

    scan = _make_unique_canonical_scan()
    with pytest.raises(GeometryError):
        generate_corner_crops(scan, corner_size=1)
    with pytest.raises(GeometryError):
        generate_corner_crops(scan, corner_size=2000)
    with pytest.raises(GeometryError):
        generate_edge_crops(scan, edge_width=1600)
    with pytest.raises(GeometryError):
        generate_surface_tiles(scan, tile_size=640, overlap=1.0)
    with pytest.raises(GeometryError):
        generate_surface_tiles(scan, tile_size=640, overlap=-0.1)
    with pytest.raises(GeometryError):
        generate_surface_tiles(scan, tile_size=1600, overlap=0.25)
