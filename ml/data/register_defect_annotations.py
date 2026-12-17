"""CLI-скрипт валидации, дедупликации и регистрации разметки дефектов в Supabase.

Читает JSONL-файл с аннотациями дефектов, проверяет каждую запись по контрактам
``shared/contracts.py`` и ограничениям таблицы ``defect_annotations``, удаляет
дубликаты внутри батча и идемпотентно записывает строки чанками в PostgreSQL
(с учётом лимита исходящего SQL в Supabase Session Pooler).
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from shared.contracts import CardSide, DefectType, NormalizedBBox

MAX_INSERT_CHUNK_BYTES: int = 12_000


@dataclass(frozen=True, slots=True)
class DefectAnnotationRow:
    """Валидированная строка разметки для вставки в ``defect_annotations``."""

    sample_id: str
    side: CardSide
    defect_type: DefectType
    severity: int
    bbox: NormalizedBBox
    annotator: str
    is_verified: bool


@dataclass(frozen=True, slots=True)
class LoadAnnotationsResult:
    """Результат чтения, валидации и дедупликации JSONL-файла аннотаций."""

    rows: list[DefectAnnotationRow]
    skipped: int
    errors: list[str]


@dataclass(frozen=True, slots=True)
class RegisterAnnotationsReport:
    """Сводный отчёт регистрации аннотаций дефектов."""

    total: int
    prepared: int
    inserted: int
    skipped: int
    failed: int
    chunks: int
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Возвращает отчёт в виде JSON-сериализуемого словаря."""
        return {
            "total": self.total,
            "prepared": self.prepared,
            "inserted": self.inserted,
            "skipped": self.skipped,
            "failed": self.failed,
            "chunks": self.chunks,
            "errors": list(self.errors),
        }


class _AnnotationValidationError(ValueError):
    """Ошибка валидации отдельной строки JSONL-разметки."""


def _parse_sample_id(value: object) -> str:
    """Проверяет UUID-строку и возвращает канонический строковый вид."""
    if not isinstance(value, str) or not value.strip():
        raise _AnnotationValidationError("поле sample_id должно быть непустой UUID-строкой")
    try:
        parsed = uuid.UUID(value.strip())
    except ValueError as exc:
        raise _AnnotationValidationError(f"некорректный UUID в sample_id: {value!r}") from exc
    return str(parsed)


def _parse_side(value: object) -> CardSide:
    """Проверяет сторону карты по контракту CardSide."""
    if not isinstance(value, str):
        raise _AnnotationValidationError("поле side должно быть строкой ('front' или 'back')")
    try:
        return CardSide(value)
    except ValueError as exc:
        raise _AnnotationValidationError(f"недопустимое значение side: {value!r}") from exc


def _parse_defect_type(value: object) -> DefectType:
    """Проверяет класс дефекта по контракту DefectType."""
    if not isinstance(value, str):
        raise _AnnotationValidationError("поле defect_type должно быть строкой")
    try:
        return DefectType(value)
    except ValueError as exc:
        raise _AnnotationValidationError(f"недопустимый defect_type: {value!r}") from exc


def _parse_severity(value: object) -> int:
    """Проверяет целочисленную серьёзность дефекта в диапазоне 1..5."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise _AnnotationValidationError("поле severity должно быть целым числом от 1 до 5")
    if not 1 <= value <= 5:
        raise _AnnotationValidationError(f"поле severity вне диапазона [1, 5]: {value!r}")
    return value


def _parse_bbox(value: object) -> NormalizedBBox:
    """Проверяет нормализованный bbox по контракту NormalizedBBox."""
    if not isinstance(value, dict):
        raise _AnnotationValidationError("поле bbox должно быть JSON-объектом")
    try:
        parsed = NormalizedBBox.model_validate(value)
    except ValidationError as exc:
        raise _AnnotationValidationError(f"некорректный bbox: {exc.errors()[0]['msg']}") from exc
    return NormalizedBBox(
        x1=float(parsed.x1),
        y1=float(parsed.y1),
        x2=float(parsed.x2),
        y2=float(parsed.y2),
    )


def _parse_annotator(value: object) -> str:
    """Проверяет непустое имя разметчика."""
    if not isinstance(value, str) or not value.strip():
        raise _AnnotationValidationError("поле annotator должно быть непустой строкой")
    return value.strip()


def _parse_is_verified(value: object) -> bool:
    """Проверяет булево поле is_verified."""
    if not isinstance(value, bool):
        raise _AnnotationValidationError("поле is_verified должно быть булевым")
    return value


def _validate_annotation_payload(payload: object) -> DefectAnnotationRow:
    """Валидирует JSON-объект одной аннотации и строит DefectAnnotationRow."""
    if not isinstance(payload, dict):
        raise _AnnotationValidationError("ожидается JSON-объект")

    sample_id = _parse_sample_id(payload.get("sample_id"))
    side = _parse_side(payload.get("side"))
    defect_type = _parse_defect_type(payload.get("defect_type"))
    severity = _parse_severity(payload.get("severity"))
    bbox = _parse_bbox(payload.get("bbox"))
    annotator = _parse_annotator(payload.get("annotator"))
    is_verified = _parse_is_verified(payload.get("is_verified", False))

    return DefectAnnotationRow(
        sample_id=sample_id,
        side=side,
        defect_type=defect_type,
        severity=severity,
        bbox=bbox,
        annotator=annotator,
        is_verified=is_verified,
    )


def _dedup_key(row: DefectAnnotationRow) -> tuple[str, str, str, float, float, float, float]:
    """Возвращает канонический ключ дедупликации аннотации."""
    return (
        row.sample_id,
        row.side.value,
        row.defect_type.value,
        float(row.bbox.x1),
        float(row.bbox.y1),
        float(row.bbox.x2),
        float(row.bbox.y2),
    )


def load_and_validate_annotations(annotations_path: str | Path) -> LoadAnnotationsResult:
    """Загружает JSONL-файл аннотаций, валидирует и дедуплицирует строки.

    Пустые строки пропускаются; ошибки парсинга и валидации возвращаются с
    номерами строк (нумерация с 1). Неизвестные ключи игнорируются.
    """
    path = Path(annotations_path)
    if not path.is_file():
        raise FileNotFoundError(f"файл аннотаций не найден: {path}")

    rows: list[DefectAnnotationRow] = []
    errors: list[str] = []
    skipped = 0
    seen_keys: set[tuple[str, str, str, float, float, float, float]] = set()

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

            try:
                row = _validate_annotation_payload(payload)
            except _AnnotationValidationError as exc:
                errors.append(f"строка {line_number}: {exc}")
                continue

            key = _dedup_key(row)
            if key in seen_keys:
                skipped += 1
                continue
            seen_keys.add(key)
            rows.append(row)

    return LoadAnnotationsResult(rows=rows, skipped=skipped, errors=errors)


def _bbox_to_json(bbox: NormalizedBBox) -> str:
    """Сериализует bbox в канонический JSON для столбца ``bbox_json``."""
    return json.dumps(
        {
            "x1": float(bbox.x1),
            "y1": float(bbox.y1),
            "x2": float(bbox.x2),
            "y2": float(bbox.y2),
        },
        separators=(",", ":"),
    )


def _row_params(row: DefectAnnotationRow) -> tuple[object, ...]:
    """Возвращает параметры одной строки в порядке placeholders INSERT-запроса."""
    return (
        row.sample_id,
        row.side.value,
        row.defect_type.value,
        row.severity,
        _bbox_to_json(row.bbox),
        row.annotator,
        row.is_verified,
    )


def _build_insert_sql(row_count: int) -> str:
    """Строит идемпотентный INSERT-запрос с явными кастами типов PostgreSQL."""
    row_placeholder = "(%s, %s, %s, %s, %s, %s, %s)"
    values_sql = ",\n        ".join(row_placeholder for _ in range(row_count))
    return (
        "INSERT INTO defect_annotations (\n"
        "    sample_id, side, defect_type, severity, bbox_json, annotator, is_verified\n"
        ")\n"
        "SELECT\n"
        "    v.sample_id::uuid,\n"
        "    v.side::text,\n"
        "    v.defect_type::text,\n"
        "    v.severity::smallint,\n"
        "    v.bbox_json::jsonb,\n"
        "    v.annotator::text,\n"
        "    v.is_verified::boolean\n"
        "FROM (VALUES\n"
        f"        {values_sql}\n"
        ") AS v(\n"
        "    sample_id, side, defect_type, severity, bbox_json, annotator, is_verified\n"
        ")\n"
        "WHERE NOT EXISTS (\n"
        "    SELECT 1 FROM defect_annotations existing\n"
        "    WHERE existing.sample_id = v.sample_id::uuid\n"
        "      AND existing.side = v.side::text\n"
        "      AND existing.defect_type = v.defect_type::text\n"
        "      AND existing.bbox_json = v.bbox_json::jsonb\n"
        ")\n"
        "RETURNING id"
    )


def _estimate_chunk_bytes(rows: Sequence[DefectAnnotationRow]) -> int:
    """Оценивает исходящий объём SQL-текста и параметров для чанка в UTF-8 байтах."""
    total = len(_build_insert_sql(len(rows)).encode("utf-8"))
    for row in rows:
        for value in _row_params(row):
            total += len(str(value).encode("utf-8"))
    return total


def chunk_annotation_rows(
    rows: Sequence[DefectAnnotationRow],
    *,
    max_bytes: int = MAX_INSERT_CHUNK_BYTES,
) -> list[list[DefectAnnotationRow]]:
    """Жадно разбивает строки на чанки, помещающиеся в лимит Session Pooler.

    Одиночная строка, превышающая ``max_bytes``, попадает в отдельный чанк.
    Порядок строк сохраняется.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes должен быть положительным целым числом")

    chunks: list[list[DefectAnnotationRow]] = []
    current: list[DefectAnnotationRow] = []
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


def insert_defect_annotations(
    conn: Any,
    rows: Sequence[DefectAnnotationRow],
) -> tuple[int, int]:
    """Вставляет строки в ``defect_annotations`` одним идемпотентным INSERT-запросом.

    Возвращает ``(inserted, skipped_existing)``. Дубли внутри переданной пачки
    отбрасываются в Python, а уже существующие в БД записи отфильтровываются
    через ``WHERE NOT EXISTS``.
    """
    if not rows:
        return 0, 0

    unique_rows: list[DefectAnnotationRow] = []
    seen_keys: set[tuple[str, str, str, float, float, float, float]] = set()
    for row in rows:
        key = _dedup_key(row)
        if key in seen_keys:
            continue
        seen_keys.add(key)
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


def register_defect_annotations(
    annotations_path: str | Path,
    *,
    dry_run: bool = False,
    conn: Any | None = None,
    max_chunk_bytes: int = MAX_INSERT_CHUNK_BYTES,
) -> RegisterAnnotationsReport:
    """Оркестрирует загрузку, валидацию, чанкинг и запись разметки в Supabase."""
    load_result = load_and_validate_annotations(annotations_path)
    prepared = len(load_result.rows)
    skipped = load_result.skipped
    failed = len(load_result.errors)
    total = prepared + skipped + failed
    inserted = 0
    chunks_count = 0

    if not dry_run and prepared > 0:
        chunks = chunk_annotation_rows(load_result.rows, max_bytes=max_chunk_bytes)
        chunks_count = len(chunks)
        if conn is None:
            from backend.app.db import get_db_connection

            for chunk in chunks:
                active_conn = get_db_connection()
                try:
                    chunk_inserted, chunk_skipped = insert_defect_annotations(active_conn, chunk)
                finally:
                    active_conn.close()
                inserted += chunk_inserted
                skipped += chunk_skipped
        else:
            for chunk in chunks:
                chunk_inserted, chunk_skipped = insert_defect_annotations(conn, chunk)
                inserted += chunk_inserted
                skipped += chunk_skipped

    return RegisterAnnotationsReport(
        total=total,
        prepared=prepared,
        inserted=inserted,
        skipped=skipped,
        failed=failed,
        chunks=chunks_count,
        errors=tuple(load_result.errors),
    )


def _build_parser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Валидация и регистрация разметки дефектов в defect_annotations.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Путь к JSONL-файлу с аннотациями дефектов.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Только валидировать и дедуплицировать записи без подключения к БД.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь для сохранения JSON-отчёта.",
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
        report = register_defect_annotations(
            args.annotations,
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
