"""Тесты фильтрации пересвеченных фотографий по доле бликов."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.data.glare_filter import GlareFilterReport, filter_directory, glare_ratio, main


def _make_raw_dir(tmp_path: Path) -> Path:
    """Создает временную папку raw с синтетическими и битыми файлами."""
    raw = tmp_path / "raw"
    raw.mkdir()

    rng = np.random.default_rng(seed=0)
    clean_img = rng.integers(0, 128, size=(256, 256, 3), dtype=np.uint8)
    glare_img = np.full((256, 256, 3), 255, dtype=np.uint8)

    cv2.imencode(".png", clean_img)[1].tofile(raw / "чистая.png")
    cv2.imencode(".png", glare_img)[1].tofile(raw / "блик.png")
    (raw / "broken.jpg").write_bytes(b"not an image")
    (raw / "notes.txt").write_text("", encoding="utf-8")
    return raw


def test_glare_ratio_bounds() -> None:
    """Полностью черное изображение дает 0.0, полностью белое — 1.0."""
    black = np.zeros((64, 64, 3), dtype=np.uint8)
    white = np.full((64, 64, 3), 255, dtype=np.uint8)

    assert glare_ratio(black) == 0.0
    assert glare_ratio(white) == 1.0


def test_filter_directory_copies_only_clean_files(tmp_path: Path) -> None:
    """Копируются только чистые фото, а все поддерживаемые файлы попадают в JSONL-отчет."""
    raw = _make_raw_dir(tmp_path)
    out = tmp_path / "out"

    report = filter_directory(raw, out)

    assert report == GlareFilterReport(total=3, clean=1, glare=1, failed=1)
    assert sorted(p.name for p in out.iterdir()) == ["glare_report.jsonl", "чистая.png"]

    lines = (out / "glare_report.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3

    records = [json.loads(line) for line in lines]
    broken_record = next(rec for rec in records if rec["file"] == "broken.jpg")
    assert broken_record["glare_ratio"] is None
    assert broken_record["is_clean"] is None
    assert isinstance(broken_record["error"], str)
    assert broken_record["error"]


def test_cli_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI корректно обрабатывает существующую папку и возвращает 1 для несуществующей."""
    raw = _make_raw_dir(tmp_path)
    out = tmp_path / "out"

    exit_code = main(["--input-dir", str(raw), "--output-dir", str(out)])
    assert exit_code == 0

    captured = capsys.readouterr()
    assert "total=3 clean=1 glare=1 failed=1" in captured.out

    missing_code = main(["--input-dir", str(tmp_path / "missing"), "--output-dir", str(out)])
    assert missing_code == 1
