"""CLI-скрипт сборки и валидации манифеста пула карт с ground-truth грейдами.

Читает исходную CSV-таблицу с метаданными и локальными изображениями,
проверяет строки по правилам валидации и записывает JSONL-манифест,
совместимый с ``load_metadata()`` из ``ml/data/register_dataset_samples.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VALID_GRADING_COMPANIES: tuple[str, ...] = ("PSA", "CGC", "TAG", "BGS")
VALID_QUALITY_FLAGS: frozenset[str] = frozenset({"ok", "blurry", "glare", "rejected"})
REQUIRED_COLUMNS: tuple[str, ...] = (
    "image",
    "source",
    "source_cert_number",
    "grading_company",
    "ground_truth_grade",
    "source_url",
    "license",
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True, slots=True)
class PoolManifestReport:
    """Сводный отчёт сборки и валидации манифеста пула."""

    total_rows: int
    valid: int
    skipped_duplicates: int
    errors: tuple[str, ...]
    grade_counts: dict[str, int]
    company_counts: dict[str, int]
    front_images: int
    back_images: int
    is_ready: bool

    def to_dict(self) -> dict[str, object]:
        """Возвращает отчёт в виде JSON-сериализуемого словаря."""
        return {
            "total_rows": self.total_rows,
            "valid": self.valid,
            "skipped_duplicates": self.skipped_duplicates,
            "errors": list(self.errors),
            "grade_counts": dict(self.grade_counts),
            "company_counts": dict(self.company_counts),
            "front_images": self.front_images,
            "back_images": self.back_images,
            "is_ready": self.is_ready,
        }


class _RowValidationError(ValueError):
    """Ошибка валидации одной строки CSV (не прерывает обработку)."""


def _normalize_relative_path(value: str) -> str:
    """Приводит путь к POSIX-виду и запрещает абсолютные пути и ``..``."""
    normalized = value.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized:
        raise _RowValidationError("пустой путь изображения")
    if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
        raise _RowValidationError(f"абсолютный путь запрещён: {value!r}")
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    if not parts or ".." in parts:
        raise _RowValidationError(f"некорректный относительный путь: {value!r}")
    return "/".join(parts)


def _validate_image_path(input_root: Path, raw_value: str, field_name: str) -> str:
    """Проверяет расширение, существование и нахождение файла внутри input-dir."""
    normalized = _normalize_relative_path(raw_value)
    if Path(normalized).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise _RowValidationError(
            f"{field_name}: неподдерживаемое расширение изображения: {raw_value!r}"
        )
    candidate = (input_root / normalized).resolve()
    try:
        candidate.relative_to(input_root)
    except ValueError as exc:
        raise _RowValidationError(
            f"{field_name}: путь выходит за пределы input-dir: {raw_value!r}"
        ) from exc
    if not candidate.is_file():
        raise _RowValidationError(f"{field_name}: файл не найден: {raw_value!r}")
    return normalized


def _require_text(row: dict[str, Any], field_name: str) -> str:
    """Возвращает непустую строку после ``.strip()`` или выбрасывает ошибку."""
    raw_value = row.get(field_name)
    value = raw_value.strip() if isinstance(raw_value, str) else ""
    if not value:
        raise _RowValidationError(f"обязательное поле {field_name} пустое")
    return value


def _parse_grade(raw_value: Any) -> float:
    """Проверяет ground_truth_grade (finite, [1, 10], не более 1 знака)."""
    text = raw_value.strip() if isinstance(raw_value, str) else ""
    if not text:
        raise _RowValidationError("обязательное поле ground_truth_grade пустое")
    try:
        grade = float(text)
    except ValueError as exc:
        raise _RowValidationError(f"ground_truth_grade не является числом: {raw_value!r}") from exc
    if not math.isfinite(grade):
        raise _RowValidationError(f"ground_truth_grade должно быть конечным числом: {raw_value!r}")
    if not 1.0 <= grade <= 10.0:
        raise _RowValidationError(f"ground_truth_grade вне диапазона [1, 10]: {raw_value!r}")
    if abs(grade * 10 - round(grade * 10)) > 1e-9:
        raise _RowValidationError(
            f"ground_truth_grade имеет более одного знака после запятой: {raw_value!r}"
        )
    return round(grade, 1)


def _parse_bool(raw_value: Any, field_name: str) -> bool:
    """Регистронезависимо разбирает true/false; пустое значение для is_slabbed -> True."""
    text = raw_value.strip() if isinstance(raw_value, str) else ""
    if not text:
        return True
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise _RowValidationError(f"недопустимое значение {field_name}: {raw_value!r}")


def _validate_row(input_root: Path, row: dict[str, Any]) -> dict[str, object]:
    """Валидирует строку CSV и возвращает запись для JSONL-манифеста."""
    raw_image = _require_text(row, "image")
    image = _validate_image_path(input_root, raw_image, "image")

    raw_back = row.get("back_image")
    back_text = raw_back.strip() if isinstance(raw_back, str) else ""
    back_image: str | None = None
    if back_text:
        back_image = _validate_image_path(input_root, back_text, "back_image")
        if back_image == image:
            raise _RowValidationError("back_image совпадает с image")

    source = _require_text(row, "source")
    source_cert_number = _require_text(row, "source_cert_number")
    source_url = _require_text(row, "source_url")
    license_name = _require_text(row, "license")

    grading_company = _require_text(row, "grading_company").upper()
    if grading_company not in VALID_GRADING_COMPANIES:
        raise _RowValidationError(f"недопустимая grading_company: {row.get('grading_company')!r}")

    grade = _parse_grade(row.get("ground_truth_grade"))

    raw_slabbed = row.get("is_slabbed")
    if raw_slabbed is None or (isinstance(raw_slabbed, str) and not raw_slabbed.strip()):
        is_slabbed = True
    else:
        is_slabbed = _parse_bool(raw_slabbed, "is_slabbed")

    raw_quality = row.get("quality_flag")
    quality_text = raw_quality.strip() if isinstance(raw_quality, str) else ""
    quality_flag = quality_text or "ok"
    if quality_flag not in VALID_QUALITY_FLAGS:
        raise _RowValidationError(f"недопустимый quality_flag: {raw_quality!r}")

    return {
        "image": image,
        "source": source,
        "source_cert_number": source_cert_number,
        "grading_company": grading_company,
        "ground_truth_grade": grade,
        "back_image": back_image,
        "is_slabbed": is_slabbed,
        "quality_flag": quality_flag,
        "source_url": source_url,
        "license": license_name,
    }


def build_pool_manifest(
    input_dir: str | Path,
    source_table: str | Path,
    output_manifest: str | Path,
    *,
    min_samples: int = 1500,
) -> PoolManifestReport:
    """Валидирует CSV-таблицу, пишет JSONL-манифест и возвращает отчёт."""
    input_path = Path(input_dir)
    if not input_path.exists() or not input_path.is_dir():
        raise FileNotFoundError(f"входная папка не найдена: {input_path}")
    source_path = Path(source_table)
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(f"исходная таблица не найдена: {source_path}")

    input_root = input_path.resolve()
    output_path = Path(output_manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    skipped_duplicates = 0
    errors: list[str] = []
    grade_counts: dict[str, int] = {}
    company_counts: dict[str, int] = {company: 0 for company in VALID_GRADING_COMPANIES}
    seen_images: set[str] = set()
    seen_certs: set[tuple[str, str]] = set()
    manifest_records: list[dict[str, object]] = []

    with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        missing_columns = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
        if missing_columns:
            total_rows = sum(1 for _ in reader)
            errors.append(
                "строка 1: отсутствуют обязательные колонки: " + ", ".join(missing_columns)
            )
        else:
            for line_number, row in enumerate(reader, start=2):
                total_rows += 1
                try:
                    record = _validate_row(input_root, row)
                except _RowValidationError as exc:
                    errors.append(f"строка {line_number}: {exc}")
                    continue

                image_key = str(record["image"])
                cert_key = (
                    str(record["grading_company"]),
                    str(record["source_cert_number"]),
                )
                if image_key in seen_images or cert_key in seen_certs:
                    skipped_duplicates += 1
                    continue

                seen_images.add(image_key)
                seen_certs.add(cert_key)
                manifest_records.append(record)

                grade_key = f"{float(record['ground_truth_grade']):.1f}"
                grade_counts[grade_key] = grade_counts.get(grade_key, 0) + 1
                company = str(record["grading_company"])
                company_counts[company] += 1

    with output_path.open("w", encoding="utf-8") as manifest_file:
        for record in manifest_records:
            manifest_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    grade_counts = dict(sorted(grade_counts.items(), key=lambda item: float(item[0])))

    valid = len(manifest_records)
    front_images = valid
    back_images = sum(1 for record in manifest_records if record["back_image"] is not None)
    is_ready = not errors and valid >= min_samples

    return PoolManifestReport(
        total_rows=total_rows,
        valid=valid,
        skipped_duplicates=skipped_duplicates,
        errors=tuple(errors),
        grade_counts=grade_counts,
        company_counts=company_counts,
        front_images=front_images,
        back_images=back_images,
        is_ready=is_ready,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Сборка и валидация манифеста пула карт с ground-truth грейдами.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Папка с изображениями датасета.",
    )
    parser.add_argument(
        "--source-table",
        type=Path,
        required=True,
        help="Исходная CSV-таблица с метаданными.",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        required=True,
        help="Путь к выходному JSONL-манифесту.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=1500,
        help="Минимальное число валидных записей для is_ready (по умолчанию 1500).",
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
        report = build_pool_manifest(
            args.input_dir,
            args.source_table,
            args.output_manifest,
            min_samples=args.min_samples,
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

    return 0 if report.is_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
