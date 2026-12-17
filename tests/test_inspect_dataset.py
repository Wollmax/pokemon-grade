"""Тесты ``ml/data/inspect_dataset.py``: счета, сплиты, битые файлы, разметка и CLI.

Реальных фотографий нет: изображения генерируются через numpy (массив ``uint8``
формы ``(48, 64, 3)``) и сохраняются через ``cv2.imencode`` + ``Path.write_bytes()``
во временную папку pytest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy
import pytest

from ml.data.inspect_dataset import DatasetReport, SizeStats, inspect_dataset, main

IMAGE_SHAPE = (48, 64, 3)  # (height, width, channels)


def _write_image(path: Path) -> None:
    """Сохраняет синтетическое изображение по пути ``path`` (формат — по расширению)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = numpy.zeros(IMAGE_SHAPE, dtype=numpy.uint8)
    ok, encoded = cv2.imencode(path.suffix, image)
    assert ok
    path.write_bytes(encoded.tobytes())


def _write_bad_image(path: Path) -> None:
    """Сохраняет файл с расширением изображения, но с недопустимым содержимым."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not an image")


def test_counts_and_splits(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    _write_image(root / "train" / "images" / "a.jpg")
    _write_image(root / "valid" / "images" / "b.png")
    _write_image(root / "test" / "images" / "c.jpg")
    (root / "notes.txt").write_text("посторонний файл", encoding="utf-8")

    report = inspect_dataset(root)

    assert report.total_images == 3
    assert report.counts_by_split == {"train": 1, "val": 1, "test": 1}
    assert report.counts_by_extension == {".jpg": 2, ".png": 1}
    assert report.is_ok is True
    assert report.has_labels is False
    assert report.images_without_label == []
    assert report.corrupt_files == []
    assert report.width_stats == SizeStats(min=64.0, median=64.0, max=64.0)
    assert report.height_stats == SizeStats(min=48.0, median=48.0, max=48.0)


def test_corrupt_file_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    _write_bad_image(root / "train" / "images" / "bad.jpg")

    report = inspect_dataset(root)

    assert report.corrupt_files == ["train/images/bad.jpg"]
    assert report.is_ok is False
    assert report.total_images == 1
    assert report.width_stats == SizeStats(min=0.0, median=0.0, max=0.0)
    assert report.height_stats == SizeStats(min=0.0, median=0.0, max=0.0)


def test_images_without_label(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    _write_image(root / "train" / "images" / "a.jpg")
    _write_image(root / "train" / "images" / "b.jpg")
    labels_dir = root / "train" / "labels"
    labels_dir.mkdir(parents=True)
    (labels_dir / "a.txt").write_text("0 0.5 0.5 0.2 0.3", encoding="utf-8")

    report = inspect_dataset(root)

    assert report.has_labels is True
    assert report.images_without_label == ["train/images/b.jpg"]


def test_unassigned_split_and_label_next_to_image(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    _write_image(root / "cards" / "a.jpg")
    (root / "cards" / "a.txt").write_text("0 0.5 0.5 0.2 0.3", encoding="utf-8")

    report = inspect_dataset(root)

    assert report.counts_by_split == {"unassigned": 1}
    assert report.has_labels is True
    assert report.images_without_label == []


def test_non_ascii_path_is_read(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    _write_image(root / "train" / "images" / "Карта №1.jpg")

    report = inspect_dataset(root)

    assert report.total_images == 1
    assert report.corrupt_files == []
    assert report.is_ok is True


def test_cli_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "ds"
    _write_image(root / "train" / "images" / "a.jpg")
    output_path = tmp_path / "ds_report.json"
    monkeypatch.setattr(
        sys, "argv", ["inspect_dataset", "--input", str(root), "--output", str(output_path)]
    )

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 0
    assert output_path.is_file()
    report = DatasetReport.model_validate_json(output_path.read_text(encoding="utf-8"))
    assert report == inspect_dataset(root)
    assert report.total_images == 1
    assert report.is_ok is True
    assert json.loads(capsys.readouterr().out) == report.model_dump()


def test_cli_exit_code_1_when_dataset_is_not_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ds"
    _write_bad_image(root / "train" / "images" / "bad.jpg")
    monkeypatch.setattr(sys, "argv", ["inspect_dataset", "--input", str(root)])

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 1


def test_cli_missing_input_exits_with_code_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_dir = tmp_path / "no_such_folder"
    monkeypatch.setattr(sys, "argv", ["inspect_dataset", "--input", str(missing_dir)])

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(missing_dir) in captured.err
