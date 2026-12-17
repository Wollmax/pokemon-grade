"""CLI-скрипт регистрации отфильтрованного датасета в таблицу dataset_samples.

Читает JSONL-манифест с метаданными и ground-truth грейдами, валидирует
локальные файлы относительно ``--input-dir``, формирует ключи объектов B2 в
том же формате, что ``ml/data/upload_datasets.py``, и батчевыми INSERT-чанками
регистрирует строки в Supabase (либо выполняет только валидацию при
``--dry-run``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml.data.upload_datasets import dataset_key

DEFAULT_DATASETS_PREFIX: str = "datasets"
MAX_INSERT_CHUNK_BYTES: int = 12_000
SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
VALID_QUALITY_FLAGS: frozenset[str] = frozenset({"ok", "blurry", "glare", "rejected"})

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True, slots=True)
class SampleMetadata:
    """Метаданные одного образца из JSONL-манифеста."""

    image: str
    source: str
    source_cert_number: str | None = None
    grading_company: str | None = None
    ground_truth_grade: float | None = None
    back_image: str | None = None
    is_slabbed: bool = True
    quality_flag: str = "ok"


@dataclass(frozen=True, slots=True)
class DatasetSampleRow:
    """Готовая строка для вставки в ``dataset_samples`` (без поля ``split``)."""

    source: str
    source_cert_number: str | None
    is_slabbed: bool
    front_image_key: str
    back_image_key: str | None
    grading_company: str | None
    ground_truth_grade: float | None
    quality_flag: str


@dataclass(frozen=True, slots=True)
class BuildResult:
    """Результат валидации и сборки строк без подключения к БД."""

    rows: list[DatasetSampleRow]
    skipped: int
    errors: list[str]


@dataclass(frozen=True, slots=True)
class RegisterReport:
    """Сводный отчёт регистрации датасета."""

    dataset: str
    total: int
    prepared: int
    inserted: int
    skipped: int
    failed: int
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Возвращает отчёт в виде JSON-сериализуемого словаря."""
        return {
            "dataset": self.dataset,
            "total": self.total,
            "prepared": self.prepared,
            "inserted": self.inserted,
            "skipped": self.skipped,
            "failed": self.failed,
            "errors": list(self.errors),
        }


class _RecordValidationError(ValueError):
    """Ошибка валидации отдельной записи (не прерывает обработку пачки)."""


def _parse_optional_string(
    payload: dict[str, Any],
    field_name: str,
) -> tuple[str | None, str | None]:
    """Извлекает необязательное строковое поле и нормализует пустую строку в None."""
    value = payload.get(field_name)
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, f"поле {field_name} должно быть строкой или null"
    cleaned = value.strip()
    return (cleaned or None), None


def _parse_metadata_object(payload: object) -> tuple[SampleMetadata | None, str | None]:
    """Преобразует JSON-объект строки манифеста в SampleMetadata."""
    if not isinstance(payload, dict):
        return None, "ожидается JSON-объект"

    image = payload.get("image")
    if not isinstance(image, str) or not image.strip():
        return None, "отсутствует или пусто обязательное поле image"
    source = payload.get("source")
    if not isinstance(source, str) or not source.strip():
        return None, "отсутствует или пусто обязательное поле source"

    source_cert_number, error = _parse_optional_string(payload, "source_cert_number")
    if error is not None:
        return None, error
    grading_company, error = _parse_optional_string(payload, "grading_company")
    if error is not None:
        return None, error
    back_image, error = _parse_optional_string(payload, "back_image")
    if error is not None:
        return None, error

    grade = payload.get("ground_truth_grade")
    grade_value: float | None = None
    if grade is not None:
        if isinstance(grade, bool) or not isinstance(grade, (int, float)):
            return None, "поле ground_truth_grade должно быть числом или null"
        grade_value = float(grade)

    is_slabbed = payload.get("is_slabbed", True)
    if not isinstance(is_slabbed, bool):
        return None, "поле is_slabbed должно быть булевым"

    quality_flag = payload.get("quality_flag", "ok")
    if not isinstance(quality_flag, str):
        return None, "поле quality_flag должно быть строкой"

    return (
        SampleMetadata(
            image=image.strip(),
            source=source.strip(),
            source_cert_number=source_cert_number,
            grading_company=grading_company,
            ground_truth_grade=grade_value,
            back_image=back_image,
            is_slabbed=is_slabbed,
            quality_flag=quality_flag,
        ),
        None,
    )


def load_metadata(metadata_path: str | Path) -> tuple[list[SampleMetadata], list[str]]:
    """Загружает JSONL-манифест метаданных, пропуская пустые строки.

    Возвращает список валидных записей и список человекочитаемых ошибок с
    номерами проблемных строк (нумерация с 1). Неизвестные ключи игнорируются.
    """
    path = Path(metadata_path)
    records: list[SampleMetadata] = []
    errors: list[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"строка {line_number}: некорректный JSON ({exc.msg})")
                continue
            record, error = _parse_metadata_object(payload)
            if error is not None or record is None:
                errors.append(f"строка {line_number}: {error or 'некорректная запись'}")
                continue
            records.append(record)

    return records, errors


def _require_text(value: object, field_name: str) -> str:
    """Проверяет обязательное непустое строковое поле записи."""
    if not isinstance(value, str) or not value.strip():
        raise _RecordValidationError(f"поле {field_name} должно быть непустой строкой")
    return value.strip()


def _optional_text(value: object, field_name: str) -> str | None:
    """Нормализует необязательное строковое поле: обрезка и пустая строка -> None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise _RecordValidationError(f"поле {field_name} должно быть строкой или null")
    cleaned = value.strip()
    return cleaned or None


def _normalize_relative_path(value: str) -> str:
    """Приводит путь к POSIX-виду и запрещает абсолютные пути и ``..``."""
    normalized = value.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized:
        raise _RecordValidationError("пустой путь изображения")
    if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
        raise _RecordValidationError(f"абсолютный путь запрещён: {value!r}")
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    if not parts or ".." in parts:
        raise _RecordValidationError(f"некорректный относительный путь: {value!r}")
    return "/".join(parts)


def _validate_image_path(input_root: Path, raw_image: str) -> str:
    """Проверяет расширение, существование и нахождение файла внутри input-dir."""
    normalized = _normalize_relative_path(raw_image)
    if Path(normalized).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise _RecordValidationError(f"неподдерживаемое расширение изображения: {raw_image!r}")
    candidate = (input_root / normalized).resolve()
    try:
        candidate.relative_to(input_root)
    except ValueError as exc:
        raise _RecordValidationError(f"путь выходит за пределы input-dir: {raw_image!r}") from exc
    if not candidate.is_file():
        raise _RecordValidationError(f"файл не найден: {raw_image!r}")
    return normalized


def _build_row(
    record: SampleMetadata,
    input_root: Path,
    *,
    dataset: str,
    prefix: str,
) -> DatasetSampleRow:
    """Валидирует одну запись и собирает из неё строку dataset_samples."""
    image = _require_text(record.image, "image")
    front_relative = _validate_image_path(input_root, image)
    front_image_key = dataset_key(dataset, front_relative, prefix=prefix)

    source = _require_text(record.source, "source")
    source_cert_number = _optional_text(record.source_cert_number, "source_cert_number")
    grading_company = _optional_text(record.grading_company, "grading_company")
    if source_cert_number is not None and grading_company is None:
        raise _RecordValidationError("source_cert_number требует указания grading_company")

    raw_grade = record.ground_truth_grade
    grade_value: float | None
    if raw_grade is None:
        grade_value = None
    else:
        if isinstance(raw_grade, bool) or not isinstance(raw_grade, (int, float)):
            raise _RecordValidationError("поле ground_truth_grade должно быть числом или null")
        grade_value = float(raw_grade)
        if not 1.0 <= grade_value <= 10.0:
            raise _RecordValidationError(f"ground_truth_grade вне диапазона [1, 10]: {raw_grade!r}")

    quality_flag = record.quality_flag.strip() if isinstance(record.quality_flag, str) else ""
    if quality_flag not in VALID_QUALITY_FLAGS:
        raise _RecordValidationError(f"недопустимый quality_flag: {record.quality_flag!r}")

    if not isinstance(record.is_slabbed, bool):
        raise _RecordValidationError("поле is_slabbed должно быть булевым")

    back_image_raw = _optional_text(record.back_image, "back_image")
    back_image_key: str | None = None
    if back_image_raw is not None:
        back_relative = _validate_image_path(input_root, back_image_raw)
        back_image_key = dataset_key(dataset, back_relative, prefix=prefix)

    return DatasetSampleRow(
        source=source,
        source_cert_number=source_cert_number,
        is_slabbed=record.is_slabbed,
        front_image_key=front_image_key,
        back_image_key=back_image_key,
        grading_company=grading_company,
        ground_truth_grade=grade_value,
        quality_flag=quality_flag,
    )


def build_sample_rows(
    input_dir: str | Path,
    records: Sequence[SampleMetadata],
    *,
    dataset: str,
    prefix: str = DEFAULT_DATASETS_PREFIX,
) -> BuildResult:
    """Валидирует записи относительно input_dir и собирает строки для БД."""
    input_path = Path(input_dir)
    if not input_path.exists() or not input_path.is_dir():
        raise FileNotFoundError(f"входная папка не найдена: {input_path}")
    input_root = input_path.resolve()

    rows: list[DatasetSampleRow] = []
    errors: list[str] = []
    skipped = 0
    seen_front_keys: set[str] = set()
    seen_cert_pairs: set[tuple[str, str]] = set()

    for record in records:
        try:
            row = _build_row(record, input_root, dataset=dataset, prefix=prefix)
        except _RecordValidationError as exc:
            errors.append(f"{record.image}: {exc}")
            continue

        cert_pair: tuple[str, str] | None = None
        if row.grading_company is not None and row.source_cert_number is not None:
            cert_pair = (row.grading_company, row.source_cert_number)

        if row.front_image_key in seen_front_keys:
            skipped += 1
            continue
        if cert_pair is not None and cert_pair in seen_cert_pairs:
            skipped += 1
            continue

        seen_front_keys.add(row.front_image_key)
        if cert_pair is not None:
            seen_cert_pairs.add(cert_pair)
        rows.append(row)

    return BuildResult(rows=rows, skipped=skipped, errors=errors)


def _row_params(row: DatasetSampleRow) -> tuple[object, ...]:
    """Возвращает параметры одной строки в порядке placeholders INSERT-запроса."""
    return (
        row.source,
        row.source_cert_number,
        row.is_slabbed,
        row.front_image_key,
        row.back_image_key,
        row.grading_company,
        row.ground_truth_grade,
        row.quality_flag,
    )


def _build_insert_sql(row_count: int) -> str:
    """Строит INSERT-запрос с защитой от дублей по front_image_key и сертификату."""
    row_placeholder = "(%s, %s, %s, %s, %s, %s, %s, %s)"
    values_sql = ",\n        ".join(row_placeholder for _ in range(row_count))
    return (
        "INSERT INTO dataset_samples (\n"
        "    source, source_cert_number, is_slabbed, front_image_key, back_image_key,\n"
        "    grading_company, ground_truth_grade, split, quality_flag\n"
        ")\n"
        "SELECT\n"
        "    v.source::text, v.source_cert_number::text, v.is_slabbed::boolean,\n"
        "    v.front_image_key::text, v.back_image_key::text,\n"
        "    v.grading_company::text, v.ground_truth_grade::numeric(3, 1),\n"
        "    'unassigned', v.quality_flag::text\n"
        "FROM (VALUES\n"
        f"        {values_sql}\n"
        ") AS v(\n"
        "    source, source_cert_number, is_slabbed, front_image_key, back_image_key,\n"
        "    grading_company, ground_truth_grade, quality_flag\n"
        ")\n"
        "WHERE NOT EXISTS (\n"
        "    SELECT 1 FROM dataset_samples d WHERE d.front_image_key = v.front_image_key\n"
        ")\n"
        "ON CONFLICT (grading_company, source_cert_number) DO NOTHING\n"
        "RETURNING id"
    )


def _estimate_chunk_bytes(rows: Sequence[DatasetSampleRow]) -> int:
    """Оценивает исходящий объём SQL-текста и параметров для чанка в UTF-8 байтах."""
    total = len(_build_insert_sql(len(rows)).encode("utf-8"))
    for row in rows:
        for value in _row_params(row):
            total += len(str(value).encode("utf-8"))
    return total


def split_into_chunks(
    rows: Sequence[DatasetSampleRow],
    max_bytes: int = MAX_INSERT_CHUNK_BYTES,
) -> list[list[DatasetSampleRow]]:
    """Жадно разбивает строки на чанки, помещающиеся в лимит трафика Session Pooler.

    Одиночная строка, превышающая ``max_bytes``, попадает в отдельный чанк.
    Порядок строк сохраняется.
    """
    chunks: list[list[DatasetSampleRow]] = []
    current: list[DatasetSampleRow] = []
    for row in rows:
        if not current:
            current = [row]
            continue
        candidate = [*current, row]
        if _estimate_chunk_bytes(candidate) <= max_bytes:
            current = candidate
        else:
            chunks.append(current)
            current = [row]
    if current:
        chunks.append(current)
    return chunks


def insert_dataset_samples(
    conn: Any,
    rows: Sequence[DatasetSampleRow],
) -> tuple[int, int]:
    """Вставляет строки в dataset_samples одним multi-row INSERT-запросом.

    Возвращает ``(inserted, skipped_existing)``. Строки с уже существующим
    ``front_image_key`` отфильтровываются через ``NOT EXISTS``, дубли
    ``front_image_key`` внутри пачки отбрасываются в Python, а конфликты по
    ``(grading_company, source_cert_number)`` игнорируются через ``ON CONFLICT``.
    """
    if not rows:
        return 0, 0

    unique_rows: list[DatasetSampleRow] = []
    seen_front_keys: set[str] = set()
    for row in rows:
        if row.front_image_key in seen_front_keys:
            continue
        seen_front_keys.add(row.front_image_key)
        unique_rows.append(row)

    sql = _build_insert_sql(len(unique_rows))
    params: list[object] = []
    for row in unique_rows:
        params.extend(_row_params(row))

    with conn.cursor() as cur:
        cur.execute(sql, params)
        inserted = len(cur.fetchall())
    conn.commit()
    return inserted, len(rows) - inserted


def register_dataset_samples(
    input_dir: str | Path,
    metadata_path: str | Path,
    *,
    dataset: str,
    prefix: str = DEFAULT_DATASETS_PREFIX,
    dry_run: bool = False,
    conn: Any | None = None,
) -> RegisterReport:
    """Оркестрирует загрузку метаданных, валидацию и запись в Supabase."""
    records, load_errors = load_metadata(metadata_path)
    total = len(records) + len(load_errors)
    build_result = build_sample_rows(
        input_dir,
        records,
        dataset=dataset,
        prefix=prefix,
    )
    errors = [*load_errors, *build_result.errors]
    failed = len(errors)
    prepared = len(build_result.rows)
    skipped = build_result.skipped
    inserted = 0

    if not dry_run and prepared > 0:
        chunks = split_into_chunks(build_result.rows)
        if conn is None:
            for chunk in chunks:
                from backend.app.db import get_db_connection

                active_conn = get_db_connection()
                try:
                    chunk_inserted, chunk_skipped = insert_dataset_samples(active_conn, chunk)
                finally:
                    active_conn.close()
                inserted += chunk_inserted
                skipped += chunk_skipped
        else:
            for chunk in chunks:
                chunk_inserted, chunk_skipped = insert_dataset_samples(conn, chunk)
                inserted += chunk_inserted
                skipped += chunk_skipped

    return RegisterReport(
        dataset=dataset,
        total=total,
        prepared=prepared,
        inserted=inserted,
        skipped=skipped,
        failed=failed,
        errors=tuple(errors),
    )


def _build_parser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Регистрация отфильтрованного датасета в dataset_samples.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Локальная папка с датасетом.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="JSONL-манифест метаданных и ground-truth грейдов.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Имя датасета (сегмент ключа в B2).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=DEFAULT_DATASETS_PREFIX,
        help="Корневой префикс в бакете (по умолчанию datasets).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Только валидировать записи, не подключаясь к БД.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь к JSON-отчёту.",
    )
    return parser


def _reconfigure_utf8() -> None:
    """Переключает stdout/stderr в UTF-8, если потоки это поддерживают."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    _reconfigure_utf8()
    args = _build_parser().parse_args(argv)

    try:
        report = register_dataset_samples(
            args.input_dir,
            args.metadata,
            dataset=args.dataset,
            prefix=args.prefix,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    print(payload)
    if args.report is not None:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(payload + "\n", encoding="utf-8")

    return 0 if report.failed == 0 and report.prepared > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
