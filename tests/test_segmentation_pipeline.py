"""Юнит-тесты пайплайна подготовки датасета, YAML-конфига и ONNX-декодера сегментации."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.app.inference import OnnxCardSegmenter
from ml.data.prepare_segmentation_dataset import (
    parse_and_normalize_polygon_label,
    prepare_segmentation_dataset,
)
from ml.train.train_segmentation import load_train_config


def _write_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (120, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


def _write_label(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_prepare_segmentation_dataset_validates_and_deduplicates(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    out_dir = tmp_path / "processed"

    ds1 = raw_root / "ds_alpha"
    ds2 = raw_root / "ds_beta"

    # Уникальный train-образец
    _write_png(ds1 / "train" / "images" / "card_1.png", (10, 20, 30))
    _write_label(ds1 / "train" / "labels" / "card_1.txt", "3 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")

    # Битое изображение (должно быть пропущено)
    corrupt_img = ds1 / "train" / "images" / "corrupt.jpg"
    corrupt_img.parent.mkdir(parents=True, exist_ok=True)
    corrupt_img.write_bytes(b"not-an-image")
    _write_label(ds1 / "train" / "labels" / "corrupt.txt", "0 0.1 0.1 0.9 0.1 0.9 0.9\n")

    # Пустой / некорректный лейбл (должен быть пропущен)
    _write_png(ds1 / "valid" / "images" / "bad_lbl.png", (40, 50, 60))
    _write_label(ds1 / "valid" / "labels" / "bad_lbl.txt", "0 0.5 0.5 0.2 0.2\n")

    # Дубликат между train (ds1) и test (ds2) -> должен остаться только в test!
    _write_png(ds1 / "train" / "images" / "shared.png", (200, 100, 50))
    _write_label(ds1 / "train" / "labels" / "shared.txt", "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n")

    _write_png(ds2 / "test" / "images" / "shared_copy.png", (200, 100, 50))
    _write_label(
        ds2 / "test" / "labels" / "shared_copy.txt",
        "2 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n",
    )

    stats = prepare_segmentation_dataset(
        raw_root=raw_root,
        output_dir=out_dir,
        datasets=["ds_alpha", "ds_beta"],
    )

    assert stats.total_scanned == 5
    assert stats.corrupted_images == 1
    assert stats.invalid_labels == 1
    assert stats.duplicates_removed == 1
    assert stats.train_count == 1
    assert stats.val_count == 0
    assert stats.test_count == 1
    assert stats.data_yaml_path.is_file()

    # Проверяем, что класс приведен к 0
    test_labels = list((out_dir / "test" / "labels").glob("*.txt"))
    assert len(test_labels) == 1
    assert test_labels[0].read_text(encoding="utf-8").startswith("0 ")


def test_parse_polygon_label_clips_small_overshoot(tmp_path: Path) -> None:
    lbl = tmp_path / "poly.txt"
    lbl.write_text("5 -0.01 0.1 1.01 0.1 0.9 0.9 0.1 0.9\n", encoding="utf-8")
    parsed = parse_and_normalize_polygon_label(lbl)
    assert parsed is not None
    assert len(parsed) == 1
    assert parsed[0].startswith("0 0.000000 0.100000 1.000000")


def test_load_segmentation_yaml_config() -> None:
    cfg = load_train_config(Path("ml/configs/segmentation_yolo11s.yaml"))
    assert cfg["model"] == "yolo11s-seg.pt"
    assert cfg["amp"] is True
    assert cfg["imgsz"] == 640
    assert cfg["batch"] == 8


class _FakeMeta:
    def __init__(self, name: str, shape: list[int]) -> None:
        self.name = name
        self.shape = shape


class _FakeOrtSession:
    def __init__(self, outputs: list[np.ndarray]) -> None:
        self._outputs = outputs

    def get_inputs(self) -> list[_FakeMeta]:
        return [_FakeMeta("images", [1, 3, 640, 640])]

    def run(self, output_names: Any, input_feed: dict[str, Any]) -> list[np.ndarray]:
        _ = (output_names, input_feed)
        return self._outputs


def test_onnx_card_segmenter_decodes_yolov11_two_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    # output0: [1, 37, 2] -> 4 box + 1 class + 32 mask coeffs
    output0 = np.zeros((1, 37, 2), dtype=np.float32)
    # Второй кандидат увереннее
    output0[0, :4, 1] = [320.0, 320.0, 400.0, 560.0]  # cx, cy, w, h в 640x640
    output0[0, 4, 1] = 0.92
    output0[0, 5, 1] = 1.0  # первый коэффициент маски = 1.0

    # output1: [1, 32, 160, 160]
    output1 = np.full((1, 32, 160, 160), -10.0, dtype=np.float32)
    output1[0, 0, 20:140, 40:120] = 8.0  # положительные логиты внутри карты

    monkeypatch.setattr(
        "backend.app.inference.ort.InferenceSession",
        lambda *args, **kwargs: _FakeOrtSession([output0, output1]),
    )

    segmenter = OnnxCardSegmenter("dummy_seg.onnx")
    image = np.zeros((840, 600, 3), dtype=np.uint8)
    result = segmenter.segment(image)

    assert result.backend_name == "onnx:dummy_seg.onnx"
    assert result.card_mask.shape == (840, 600)
    assert result.inner_mask.shape == (840, 600)
    assert np.count_nonzero(result.card_mask) > 0
    assert result.card_mask[420, 300] == 255
    assert result.card_mask[10, 10] == 0


def test_onnx_card_segmenter_preserves_4d_backward_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prob_4d = np.zeros((1, 2, 160, 160), dtype=np.float32)
    prob_4d[0, 0, 20:140, 30:130] = 0.95
    prob_4d[0, 1, 35:125, 45:115] = 0.95

    monkeypatch.setattr(
        "backend.app.inference.ort.InferenceSession",
        lambda *args, **kwargs: _FakeOrtSession([prob_4d]),
    )

    segmenter = OnnxCardSegmenter("legacy_4d.onnx")
    image = np.zeros((700, 500, 3), dtype=np.uint8)
    result = segmenter.segment(image)

    assert result.backend_name == "onnx:legacy_4d.onnx"
    assert result.card_mask.shape == (700, 500)
    assert result.inner_mask.shape == (700, 500)
    assert result.card_mask[350, 250] == 255
    assert result.inner_mask[350, 250] == 255
    assert result.card_mask[5, 5] == 0
