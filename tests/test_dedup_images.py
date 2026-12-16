"""Тесты побайтовой дедупликации изображений по SHA-256."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ml.data.dedup_images import (
    DedupReport,
    dedup_directory,
    detect_split,
    find_duplicates,
    main,
    sha256_of_file,
)


def _write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_duplicate_across_splits_prefers_test_over_train(tmp_path: Path) -> None:
    """При совпадении байтов в train и test оригиналом становится файл из test."""
    raw = tmp_path / "raw"
    payload = b"same-image-bytes"
    _write_bytes(raw / "train" / "images" / "a.jpg", payload)
    _write_bytes(raw / "test" / "images" / "b.jpg", payload)

    report = dedup_directory(raw)

    assert report == DedupReport(total=2, unique=1, duplicates=1, failed=0, copied=0)

    records = [
        json.loads(line)
        for line in (raw / "dedup_report.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["file"] for r in records] == ["test/images/b.jpg", "train/images/a.jpg"]
    assert list(records[0].keys()) == [
        "file",
        "sha256",
        "size_bytes",
        "split",
        "is_duplicate",
        "duplicate_of",
    ]

    orig, dup = records
    assert orig["is_duplicate"] is False
    assert orig["duplicate_of"] is None
    assert orig["split"] == "test"

    assert dup["is_duplicate"] is True
    assert dup["duplicate_of"] == "test/images/b.jpg"
    assert dup["split"] == "train"


def test_duplicate_in_same_split_prefers_alphabetical_first(tmp_path: Path) -> None:
    """В одном сплите оригиналом становится первый по алфавиту относительный путь."""
    raw = tmp_path / "raw"
    payload = b"duplicate-in-train"
    _write_bytes(raw / "train" / "z_last.png", payload)
    _write_bytes(raw / "train" / "a_first.png", payload)

    records = find_duplicates(raw)

    assert len(records) == 2
    by_file = {rec.file: rec for rec in records}
    assert by_file["train/a_first.png"].is_duplicate is False
    assert by_file["train/a_first.png"].duplicate_of is None
    assert by_file["train/z_last.png"].is_duplicate is True
    assert by_file["train/z_last.png"].duplicate_of == "train/a_first.png"


def test_different_bytes_are_both_unique(tmp_path: Path) -> None:
    """Файлы с разными байтами не считаются дубликатами."""
    raw = tmp_path / "raw"
    _write_bytes(raw / "a.jpg", b"image-one")
    _write_bytes(raw / "b.jpg", b"image-two")

    report = dedup_directory(raw)

    assert report == DedupReport(total=2, unique=2, duplicates=0, failed=0, copied=0)
    records = find_duplicates(raw)
    assert all(not rec.is_duplicate and rec.duplicate_of is None for rec in records)


def test_non_image_files_are_ignored(tmp_path: Path) -> None:
    """Неподдерживаемые расширения (.txt, .json) игнорируются при обходе."""
    raw = tmp_path / "raw"
    _write_bytes(raw / "card.webp", b"webp-bytes")
    _write_bytes(raw / "card.txt", b"0 0.5 0.5 0.2 0.2")
    _write_bytes(raw / "meta.json", b'{"ok": true}')

    records = find_duplicates(raw)

    assert [rec.file for rec in records] == ["card.webp"]


def test_detect_split_mappings() -> None:
    """valid распознается как val, незнакомая папка — как unassigned."""
    assert detect_split(Path("valid/images/a.jpg")) == "val"
    assert detect_split(Path("val/a.jpg")) == "val"
    assert detect_split(Path("test/images/a.jpg")) == "test"
    assert detect_split(Path("train/a.jpg")) == "train"
    assert detect_split(Path("misc/folder/a.jpg")) == "unassigned"
    assert detect_split(Path("a.jpg")) == "unassigned"


def test_copy_unique_to_preserves_structure_and_copies_labels(tmp_path: Path) -> None:
    """Копирует оригиналы с сохранением структуры и разметки, пропуская дубликаты."""
    raw = tmp_path / "raw"
    out = tmp_path / "unique_out"

    # Оригинал 1 (в val) с разметкой в соседней папке labels/
    _write_bytes(raw / "val" / "images" / "orig1.jpg", b"img-1")
    _write_bytes(raw / "val" / "labels" / "orig1.txt", b"0 0.5 0.5 0.5 0.5")
    # Дубликат orig1 в train с разметкой рядом — не должен копироваться
    _write_bytes(raw / "train" / "images" / "dup1.jpg", b"img-1")
    _write_bytes(raw / "train" / "images" / "dup1.txt", b"dup-label")

    # Оригинал 2 с разметкой рядом с изображением
    _write_bytes(raw / "extra" / "orig2.bmp", b"img-2")
    _write_bytes(raw / "extra" / "orig2.txt", b"1 0.1 0.2 0.3 0.4")

    report = dedup_directory(raw, copy_unique_to=out)

    assert report == DedupReport(total=3, unique=2, duplicates=1, failed=0, copied=2)
    assert (out / "val" / "images" / "orig1.jpg").read_bytes() == b"img-1"
    assert (out / "val" / "labels" / "orig1.txt").read_bytes() == b"0 0.5 0.5 0.5 0.5"
    assert (out / "extra" / "orig2.bmp").read_bytes() == b"img-2"
    assert (out / "extra" / "orig2.txt").read_bytes() == b"1 0.1 0.2 0.3 0.4"

    assert not (out / "train" / "images" / "dup1.jpg").exists()
    assert not (out / "train" / "images" / "dup1.txt").exists()


def test_copy_unique_to_inside_input_dir_raises_value_error(tmp_path: Path) -> None:
    """Если --copy-unique-to находится внутри --input-dir, выбрасывается ValueError."""
    raw = tmp_path / "raw"
    _write_bytes(raw / "a.jpg", b"abc")

    with pytest.raises(ValueError):
        dedup_directory(raw, copy_unique_to=raw / "nested_out")

    with pytest.raises(ValueError):
        dedup_directory(raw, copy_unique_to=raw)


def test_cli_main_success_and_error_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI пишет отчет, печатает сводку, возвращает 0; для пустой или отсутствующей папки — 1."""
    raw = tmp_path / "raw"
    _write_bytes(raw / "a.png", b"alpha")
    _write_bytes(raw / "b.png", b"alpha")
    report_file = tmp_path / "custom" / "report.jsonl"

    code = main(["--input-dir", str(raw), "--report", str(report_file)])
    assert code == 0
    assert report_file.is_file()

    captured = capsys.readouterr()
    assert f"total=2 unique=1 duplicates=1 failed=0 copied=0 report={report_file}" in captured.out

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert main(["--input-dir", str(empty_dir)]) == 1

    missing_dir = tmp_path / "missing"
    assert main(["--input-dir", str(missing_dir)]) == 1


def test_cyrillic_filenames_handled_correctly(tmp_path: Path) -> None:
    """Имена файлов с кириллицей корректно попадают в отчет UTF-8 без экранирования."""
    raw = tmp_path / "сырые_фото"
    payload = b"cyrillic-card-bytes"
    _write_bytes(raw / "train" / "чаризард.jpg", payload)
    _write_bytes(raw / "test" / "пикачу.jpeg", payload)

    out = tmp_path / "уникальные"
    code = main(["--input-dir", str(raw), "--copy-unique-to", str(out)])
    assert code == 0

    report_text = (raw / "dedup_report.jsonl").read_text(encoding="utf-8")
    assert "пикачу.jpeg" in report_text
    assert "чаризард.jpg" in report_text
    assert "\\u" not in report_text
    assert (out / "test" / "пикачу.jpeg").read_bytes() == payload


def test_unreadable_file_recorded_as_failed_and_skipped_on_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Нечитаемый файл (OSError) попадает в failed, не копируется, а sha256 равен None."""
    raw = tmp_path / "raw"
    out = tmp_path / "out"
    ok_file = _write_bytes(raw / "ok.jpg", b"ok-bytes")
    bad_file = _write_bytes(raw / "bad.jpg", b"bad-bytes")

    assert sha256_of_file(ok_file) == hashlib.sha256(b"ok-bytes").hexdigest()

    orig_read_bytes = Path.read_bytes

    def fake_read_bytes(self: Path) -> bytes:
        if self == bad_file:
            raise OSError("permission denied")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)

    report = dedup_directory(raw, copy_unique_to=out)

    assert report == DedupReport(total=2, unique=1, duplicates=0, failed=1, copied=1)
    assert (out / "ok.jpg").is_file()
    assert not (out / "bad.jpg").exists()

    records = {
        rec["file"]: rec
        for rec in (
            json.loads(line)
            for line in (raw / "dedup_report.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    assert records["bad.jpg"]["sha256"] is None
    assert records["bad.jpg"]["is_duplicate"] is False
    assert records["bad.jpg"]["duplicate_of"] is None
