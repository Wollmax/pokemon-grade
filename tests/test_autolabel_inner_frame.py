"""Юнит-тесты для авто-генерации YOLO-seg масок card + inner_frame."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.data.autolabel_inner_frame import (
    CARD_CLASS_ID,
    INNER_FRAME_CLASS_ID,
    compute_centering_pct,
    detect_inner_frame_margins,
    format_yolo_seg_line,
    generate_inner_frame_dataset,
    load_tag_centering_ground_truth,
    project_quad_to_normalized,
)


def _make_synthetic_card(
    width: int = 600,
    height: int = 840,
    *,
    left_px: int = 36,
    right_px: int = 24,
    top_px: int = 40,
    bottom_px: int = 40,
    border_bgr: tuple[int, int, int] = (140, 70, 30),
    inner_bgr: tuple[int, int, int] = (230, 210, 170),
) -> np.ndarray:
    img = np.full((height, width, 3), border_bgr, dtype=np.uint8)
    img[top_px : height - bottom_px, left_px : width - right_px] = inner_bgr
    return img


@dataclass
class _DummySegResult:
    card_mask: np.ndarray


class _FullMaskSegmenter:
    def segment(self, image_bgr: np.ndarray) -> _DummySegResult:
        h, w = image_bgr.shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)
        return _DummySegResult(card_mask=mask)


def test_detect_inner_frame_margins_asymmetric_card() -> None:
    card = _make_synthetic_card(600, 840, left_px=36, right_px=24, top_px=40, bottom_px=40)
    res = detect_inner_frame_margins(card)
    assert res is not None
    assert abs(res.left_pct - 60.0) < 2.5
    assert abs(res.right_pct - 40.0) < 2.5
    assert abs(res.top_pct - 50.0) < 2.5
    assert abs(res.bottom_pct - 50.0) < 2.5
    assert res.confidence > 0.5


def test_detect_inner_frame_margins_uniform_image_returns_none() -> None:
    flat = np.full((840, 600, 3), (120, 120, 120), dtype=np.uint8)
    assert detect_inner_frame_margins(flat) is None
    assert detect_inner_frame_margins(flat, side="front") is None


def test_detect_inner_frame_margins_front_ignores_deep_artwork_bar() -> None:
    # Синтетическая лицевая карта 1500x2100: реальная рамка 65/55 по X и 60/60 по Y,
    # но на y=160 px (внутри 9.5% высоты) есть контрастная полоса шапки HP/арта.
    card = _make_synthetic_card(
        1500,
        2100,
        left_px=65,
        right_px=55,
        top_px=60,
        bottom_px=60,
        border_bgr=(190, 190, 190),
        inner_bgr=(150, 175, 200),
    )
    card[155:195, 110:1390] = (10, 10, 220)
    res = detect_inner_frame_margins(card, side="front")
    assert res is not None
    assert abs(res.left_pct - (100.0 * 65 / 120)) < 2.0
    assert abs(res.top_pct - 50.0) < 2.0
    assert res.y1 < 100


def test_compute_centering_pct_sums_to_100() -> None:
    lp, rp, tp, bp = compute_centering_pct(30, 40, 569, 799, 600, 840)
    assert lp + rp == pytest.approx(100.0)
    assert tp + bp == pytest.approx(100.0)
    assert lp == pytest.approx(50.0)
    assert tp == pytest.approx(50.0)


def test_format_and_project_normalized_bounds() -> None:
    corners = np.array([[-5.0, 0.0], [610.0, 0.0], [600.0, 850.0], [0.0, 840.0]], dtype=np.float32)
    pts = project_quad_to_normalized(corners, 600, 840)
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in pts)
    line = format_yolo_seg_line(INNER_FRAME_CLASS_ID, pts)
    tokens = line.split()
    assert int(tokens[0]) == INNER_FRAME_CLASS_ID
    assert len(tokens) == 9


def test_load_tag_centering_ground_truth_from_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "tag.zip"
    payload = {
        "certificate": "T1234567",
        "labels": {
            "centering": {
                "front": {"left": 52, "right": 48, "top": 49, "bottom": 51},
                "back": {"left": 55, "right": 45, "top": 50, "bottom": 50},
            }
        },
    }
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("dataset/samples/T1234567/metadata.json", json.dumps(payload))

    gt = load_tag_centering_ground_truth(zip_path)
    assert ("T1234567", "front") in gt
    assert gt[("T1234567", "front")].left == pytest.approx(52.0)
    assert gt[("T1234567", "back")].left == pytest.approx(55.0)


def test_generate_inner_frame_dataset_filters_by_tag_error(tmp_path: Path) -> None:
    images_dir = tmp_path / "imgs"
    images_dir.mkdir()
    out_dir = tmp_path / "out"
    zip_path = tmp_path / "tag.zip"

    # Карта 1: 60/40 горизонтально, 50/50 вертикально (совпадает с GT -> accepted).
    card_ok = _make_synthetic_card(600, 840, left_px=36, right_px=24, top_px=40, bottom_px=40)
    ok_buf = cv2.imencode(".jpg", card_ok)[1]
    (images_dir / "A1_front.jpg").write_bytes(ok_buf.tobytes())

    # Карта 2: та же геометрия 60/40, но GT = 45/55 (ошибка 15% -> rejected_error).
    (images_dir / "A2_back.jpg").write_bytes(ok_buf.tobytes())

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "dataset/samples/A1/metadata.json",
            json.dumps(
                {
                    "certificate": "A1",
                    "labels": {
                        "centering": {
                            "front": {"left": 60, "right": 40, "top": 50, "bottom": 50},
                        }
                    },
                }
            ),
        )
        zf.writestr(
            "dataset/samples/A2/metadata.json",
            json.dumps(
                {
                    "certificate": "A2",
                    "labels": {
                        "centering": {
                            "back": {"left": 45, "right": 55, "top": 50, "bottom": 50},
                        }
                    },
                }
            ),
        )

    report = generate_inner_frame_dataset(
        images_dir,
        zip_path,
        out_dir,
        segmenter=_FullMaskSegmenter(),
        max_error_pct=2.5,
        is_slabbed=False,
    )
    assert report.total_candidates == 2
    assert report.accepted == 1
    assert report.rejected_error == 1
    label_file = out_dir / "labels" / "A1_front.txt"
    assert label_file.is_file()
    lines = [line for line in label_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert int(lines[0].split()[0]) == CARD_CLASS_ID
    assert int(lines[1].split()[0]) == INNER_FRAME_CLASS_ID
    assert not (out_dir / "labels" / "A2_back.txt").exists()
