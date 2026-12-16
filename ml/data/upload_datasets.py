"""CLI-скрипт идемпотентной загрузки локального датасета в Backblaze B2.

Утилита переноса данных: рекурсивно отправляет файлы датасета в объектное
хранилище под префикс ``datasets/<dataset>/``, пропускает уже существующие
ключи и пишет JSONL-отчет. Координаты и bbox не затрагиваются.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from shared.storage import ObjectStorageClient, StorageError

DEFAULT_DATASETS_PREFIX: str = "datasets"


@dataclass(frozen=True, slots=True)
class UploadReport:
    """Сводная статистика загрузки одного датасета."""

    dataset: str
    total: int
    uploaded: int
    skipped: int
    failed: int


def _normalize_dataset(dataset: str) -> str:
    """Проверяет, что имя датасета — непустой безопасный сегмент ключа."""
    if not dataset or "/" in dataset or "\\" in dataset or ".." in dataset:
        raise ValueError(f"некорректное имя датасета: {dataset!r}")
    return dataset


def _normalize_prefix(prefix: str) -> str:
    """Проверяет префикс и отбрасывает ведущие/хвостовые слэши."""
    if "\\" in prefix or ".." in prefix:
        raise ValueError(f"некорректный префикс: {prefix!r}")
    cleaned = prefix.strip("/")
    if not cleaned:
        raise ValueError(f"префикс не может быть пустым: {prefix!r}")
    return cleaned


def _normalize_relative_path(relative_path: str | Path) -> str:
    """Приводит относительный путь к POSIX-виду и запрещает выход из датасета."""
    normalized = str(relative_path).replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    if not parts or ".." in parts:
        raise ValueError(f"некорректный относительный путь: {relative_path!r}")
    return "/".join(parts)


def dataset_key(
    dataset: str,
    relative_path: str | Path,
    *,
    prefix: str = DEFAULT_DATASETS_PREFIX,
) -> str:
    """Собирает нормализованный ключ объекта для файла датасета."""
    dataset_segment = _normalize_dataset(dataset)
    prefix_segment = _normalize_prefix(prefix)
    relative = _normalize_relative_path(relative_path)
    return f"{prefix_segment}/{dataset_segment}/{relative}"


def _collect_files(input_dir: Path, report_file: Path | None) -> list[Path]:
    """Рекурсивно собирает файлы датасета в детерминированном порядке."""
    resolved_report = report_file.resolve() if report_file is not None else None
    candidates: list[Path] = []
    for entry in input_dir.rglob("*"):
        if not entry.is_file():
            continue
        if resolved_report is not None and entry.resolve() == resolved_report:
            continue
        candidates.append(entry)
    candidates.sort(key=lambda entry: entry.relative_to(input_dir).as_posix())
    return candidates


def _error_text(exc: BaseException) -> str:
    """Возвращает непустое текстовое описание ошибки."""
    return str(exc) or type(exc).__name__


def upload_directory(
    input_dir: str | Path,
    *,
    storage: ObjectStorageClient,
    dataset: str | None = None,
    prefix: str = DEFAULT_DATASETS_PREFIX,
    report_path: str | Path | None = None,
) -> UploadReport:
    """Идемпотентно загружает директорию датасета в хранилище и пишет JSONL-отчет."""
    in_path = Path(input_dir)
    if not in_path.exists() or not in_path.is_dir():
        raise FileNotFoundError(f"входная папка не найдена: {in_path}")

    dataset_name = _normalize_dataset(dataset if dataset is not None else in_path.resolve().name)
    prefix_segment = _normalize_prefix(prefix)

    resolved_report = (
        Path(report_path)
        if report_path is not None
        else in_path.parent / f"{dataset_name}_b2_upload_report.jsonl"
    )
    resolved_report.parent.mkdir(parents=True, exist_ok=True)

    candidates = _collect_files(in_path, resolved_report)

    existing = set(storage.list_keys(prefix=f"{prefix_segment}/{dataset_name}/"))

    records: list[dict[str, object]] = []
    uploaded = 0
    skipped = 0
    failed = 0

    for file_path in candidates:
        relative = file_path.relative_to(in_path).as_posix()
        key = dataset_key(dataset_name, relative, prefix=prefix_segment)

        try:
            size_bytes = file_path.stat().st_size
        except OSError as exc:
            records.append(
                {
                    "file": relative,
                    "key": key,
                    "size_bytes": 0,
                    "status": "failed",
                    "error": _error_text(exc),
                }
            )
            failed += 1
            continue

        if key in existing:
            records.append(
                {
                    "file": relative,
                    "key": key,
                    "size_bytes": size_bytes,
                    "status": "skipped",
                    "error": None,
                }
            )
            skipped += 1
            continue

        try:
            storage.upload_file(file_path, key)
        except (StorageError, OSError) as exc:
            records.append(
                {
                    "file": relative,
                    "key": key,
                    "size_bytes": size_bytes,
                    "status": "failed",
                    "error": _error_text(exc),
                }
            )
            failed += 1
            continue

        records.append(
            {
                "file": relative,
                "key": key,
                "size_bytes": size_bytes,
                "status": "uploaded",
                "error": None,
            }
        )
        uploaded += 1

    with resolved_report.open("w", encoding="utf-8") as report_file:
        for record in records:
            report_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return UploadReport(
        dataset=dataset_name,
        total=len(records),
        uploaded=uploaded,
        skipped=skipped,
        failed=failed,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Идемпотентная загрузка локального датасета в Backblaze B2.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Локальная папка с датасетом.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Имя датасета (по умолчанию имя входной папки).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=DEFAULT_DATASETS_PREFIX,
        help="Корневой префикс в бакете (по умолчанию datasets).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь к JSONL-отчету (по умолчанию <input-dir>/../<dataset>_b2_upload_report.jsonl).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    dataset_name = args.dataset if args.dataset is not None else Path(args.input_dir).resolve().name
    report_path = (
        args.report
        if args.report is not None
        else Path(args.input_dir).parent / f"{dataset_name}_b2_upload_report.jsonl"
    )

    try:
        storage = ObjectStorageClient()
        report = upload_directory(
            args.input_dir,
            storage=storage,
            dataset=args.dataset,
            prefix=args.prefix,
            report_path=report_path,
        )
    except (FileNotFoundError, ValueError, StorageError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(
        f"dataset={report.dataset} total={report.total} uploaded={report.uploaded} "
        f"skipped={report.skipped} failed={report.failed} report={report_path}"
    )
    return 1 if report.total == 0 or report.failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
