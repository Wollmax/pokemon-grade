"""Тесты фильтрации смазанных фотографий по дисперсии Лапласиана."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.data.blur_filter import BlurFilterReport, filter_directory, laplacian_variance, main


def _make_raw_dir(tmp_path: Path) -> Path:
    """Создает временную папку raw с синтетическими и битыми файлами."""
    raw = tmp_path / "raw"
    raw.mkdir()

    rng = np.random.default_rng(seed=0)
    sharp_img = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    blurred_img = cv2.GaussianBlur(sharp_img, (0, 0), sigmaX=8.0)

    cv2.imencode(".png", sharp_img)[1].tofile(raw / "резкая.png")
    cv2.imencode(".png", blurred_img)[1].tofile(raw / "смазанная.png")
    (raw / "broken.jpg").write_bytes(b"not an image")
    (raw / "notes.txt").write_text("", encoding="utf-8")
    return raw


def test_laplacian_variance_sharp_greater_than_blurred() -> None:
    """Резкий шум должен иметь значительно большую дисперсию Лапласиана, чем размытый."""
    rng = np.random.default_rng(seed=0)
    sharp = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    blurred = np.asarray(cv2.GaussianBlur(sharp, (0, 0), sigmaX=8.0), dtype=np.uint8)

    assert laplacian_variance(sharp) > laplacian_variance(blurred) * 10


def test_filter_directory_copies_only_sharp_files(tmp_path: Path) -> None:
    """Копируются только резкие фото, а все поддерживаемые файлы попадают в JSONL-отчет."""
    raw = _make_raw_dir(tmp_path)
    out = tmp_path / "out"

    report = filter_directory(raw, out)

    assert report == BlurFilterReport(total=3, sharp=1, blurred=1, failed=1)
    assert sorted(p.name for p in out.iterdir()) == ["blur_report.jsonl", "резкая.png"]

    lines = (out / "blur_report.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3

    records = [json.loads(line) for line in lines]
    broken_record = next(rec for rec in records if rec["file"] == "broken.jpg")
    assert broken_record["blur_score"] is None
    assert broken_record["is_sharp"] is None
    assert isinstance(broken_record["error"], str)
    assert broken_record["error"]


def test_cli_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI корректно обрабатывает существующую папку и возвращает 1 для несуществующей."""
    raw = _make_raw_dir(tmp_path)
    out = tmp_path / "out"

    exit_code = main(["--input-dir", str(raw), "--output-dir", str(out)])
    assert exit_code == 0

    captured = capsys.readouterr()
    assert "total=3 sharp=1 blurred=1 failed=1" in captured.out

    missing_code = main(["--input-dir", str(tmp_path / "missing"), "--output-dir", str(out)])
    assert missing_code == 1
