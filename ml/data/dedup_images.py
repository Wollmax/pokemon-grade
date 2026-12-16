"""CLI-скрипт для побайтовой дедупликации изображений по SHA-256."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

_SPLIT_PRIORITY: dict[str, int] = {
    "test": 3,
    "val": 2,
    "train": 1,
    "unassigned": 0,
}


@dataclass(frozen=True, slots=True)
class DedupRecord:
    """Запись об одном изображении в отчете дедупликации."""

    file: str
    sha256: str | None
    size_bytes: int
    split: str
    is_duplicate: bool
    duplicate_of: str | None


@dataclass(frozen=True, slots=True)
class DedupReport:
    """Сводная статистика дедупликации директории."""

    total: int
    unique: int
    duplicates: int
    failed: int
    copied: int


def sha256_of_file(path: Path) -> str:
    """Вычисляет SHA-256 (hex) содержимого файла."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detect_split(relative_path: Path) -> str:
    """Определяет сплит (test/val/train/unassigned) по именам папок в относительном пути."""
    for part in relative_path.parent.parts:
        normalized = part.lower()
        if normalized == "test":
            return "test"
        if normalized in {"val", "valid"}:
            return "val"
        if normalized == "train":
            return "train"
    return "unassigned"


def find_label(image_path: Path) -> Path | None:
    """Ищет файл разметки .txt рядом с изображением или в соседней папке labels."""
    sibling_label = image_path.with_suffix(".txt")
    if sibling_label.is_file():
        return sibling_label

    if image_path.parent.name.lower() == "images":
        labels_dir_label = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        if labels_dir_label.is_file():
            return labels_dir_label

    return None


def find_duplicates(input_dir: str | Path) -> list[DedupRecord]:
    """Рекурсивно ищет изображения в input_dir и помечает побайтовые дубликаты."""
    in_path = Path(input_dir)
    if not in_path.exists() or not in_path.is_dir():
        raise FileNotFoundError(f"входная папка не найдена: {in_path}")

    candidates = sorted(
        (
            entry
            for entry in in_path.rglob("*")
            if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda entry: entry.relative_to(in_path).as_posix(),
    )

    hashed_items: list[tuple[str, str, int, str]] = []
    failed_records: list[DedupRecord] = []

    for file_path in candidates:
        rel_path = file_path.relative_to(in_path)
        rel_str = rel_path.as_posix()
        split = detect_split(rel_path)

        try:
            data = file_path.read_bytes()
        except OSError:
            failed_records.append(
                DedupRecord(
                    file=rel_str,
                    sha256=None,
                    size_bytes=0,
                    split=split,
                    is_duplicate=False,
                    duplicate_of=None,
                )
            )
            continue

        digest = hashlib.sha256(data).hexdigest()
        hashed_items.append((rel_str, digest, len(data), split))

    groups: dict[str, list[tuple[str, str, int, str]]] = defaultdict(list)
    for item in hashed_items:
        groups[item[1]].append(item)

    records: list[DedupRecord] = list(failed_records)
    for group in groups.values():
        original = min(group, key=lambda item: (-_SPLIT_PRIORITY[item[3]], item[0]))
        original_file = original[0]

        for rel_str, digest, size_bytes, split in group:
            is_dup = rel_str != original_file
            records.append(
                DedupRecord(
                    file=rel_str,
                    sha256=digest,
                    size_bytes=size_bytes,
                    split=split,
                    is_duplicate=is_dup,
                    duplicate_of=original_file if is_dup else None,
                )
            )

    records.sort(key=lambda rec: rec.file)
    return records


def _validate_copy_target(input_dir: Path, copy_unique_to: Path) -> None:
    """Проверяет, что папка назначения не находится внутри входной папки."""
    resolved_in = input_dir.resolve()
    resolved_out = copy_unique_to.resolve()
    if resolved_out == resolved_in or resolved_out.is_relative_to(resolved_in):
        raise ValueError(
            f"папка назначения не должна находиться внутри входной папки: {copy_unique_to}"
        )


def dedup_directory(
    input_dir: str | Path,
    copy_unique_to: str | Path | None = None,
    *,
    report_path: str | Path | None = None,
) -> DedupReport:
    """Находит дубликаты в input_dir, пишет JSONL-отчет и опционально копирует оригиналы."""
    in_path = Path(input_dir)
    if not in_path.exists() or not in_path.is_dir():
        raise FileNotFoundError(f"входная папка не найдена: {in_path}")

    out_path = Path(copy_unique_to) if copy_unique_to is not None else None
    if out_path is not None:
        _validate_copy_target(in_path, out_path)

    records = find_duplicates(in_path)

    resolved_report = (
        Path(report_path) if report_path is not None else in_path / "dedup_report.jsonl"
    )
    resolved_report.parent.mkdir(parents=True, exist_ok=True)

    with resolved_report.open("w", encoding="utf-8") as report_file:
        for rec in records:
            payload = {
                "file": rec.file,
                "sha256": rec.sha256,
                "size_bytes": rec.size_bytes,
                "split": rec.split,
                "is_duplicate": rec.is_duplicate,
                "duplicate_of": rec.duplicate_of,
            }
            report_file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    copied = 0
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        for rec in records:
            if rec.sha256 is None or rec.is_duplicate:
                continue

            src_img = in_path / rec.file
            dst_img = out_path / rec.file
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_img)
            copied += 1

            label_src = find_label(src_img)
            if label_src is not None:
                label_rel = label_src.relative_to(in_path)
                label_dst = out_path / label_rel
                label_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(label_src, label_dst)

    total = len(records)
    failed = sum(1 for rec in records if rec.sha256 is None)
    duplicates = sum(1 for rec in records if rec.is_duplicate)
    unique = sum(1 for rec in records if rec.sha256 is not None and not rec.is_duplicate)

    return DedupReport(
        total=total,
        unique=unique,
        duplicates=duplicates,
        failed=failed,
        copied=copied,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Поиск побайтовых дубликатов изображений по SHA-256.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Папка с исходным датасетом.",
    )
    parser.add_argument(
        "--copy-unique-to",
        type=Path,
        default=None,
        help="Опциональная папка для копирования оригиналов и их файлов разметки.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь к JSONL-отчету (по умолчанию <input-dir>/dedup_report.jsonl).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    report_path = args.report if args.report is not None else args.input_dir / "dedup_report.jsonl"

    try:
        report = dedup_directory(
            args.input_dir,
            args.copy_unique_to,
            report_path=report_path,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(
        f"total={report.total} unique={report.unique} duplicates={report.duplicates} "
        f"failed={report.failed} copied={report.copied} report={report_path}"
    )
    return 1 if report.total == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
