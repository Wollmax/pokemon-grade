"""CLI-скрипт для фильтрации пересвеченных фотографий по доле бликов."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

DEFAULT_MAX_GLARE_RATIO: float = 0.15  # стартовое значение бэкенда, калибрует Lead
DEFAULT_GLARE_THRESHOLD: int = 248  # как в бэкенде
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})


@dataclass(frozen=True, slots=True)
class GlareFilterReport:
    """Сводная статистика фильтрации директории по пересветам."""

    total: int  # файлов с поддерживаемым расширением
    clean: int  # glare_ratio <= max_glare_ratio (скопированы в output_dir)
    glare: int  # glare_ratio > max_glare_ratio
    failed: int  # не удалось прочитать или декодировать


def glare_ratio(
    image_bgr: NDArray[np.uint8],
    *,
    glare_threshold: int = DEFAULT_GLARE_THRESHOLD,
) -> float:
    """Вычисляет долю пересвеченных пикселей BGR-изображения."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.clip(np.mean(gray >= glare_threshold), 0.0, 1.0))


def score_image(path: str | Path, *, glare_threshold: int = DEFAULT_GLARE_THRESHOLD) -> float:
    """Читает изображение без уменьшения и возвращает метрику glare_ratio."""
    file_path = Path(path)
    data = file_path.read_bytes()
    if not data:
        raise ValueError(f"не удалось прочитать изображение: {file_path}")

    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"не удалось прочитать изображение: {file_path}")

    return glare_ratio(np.asarray(image, dtype=np.uint8), glare_threshold=glare_threshold)


def filter_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    max_glare_ratio: float = DEFAULT_MAX_GLARE_RATIO,
    report_path: str | Path | None = None,
) -> GlareFilterReport:
    """Отбирает фото без пересветов из input_dir, копирует их в output_dir и пишет JSONL-отчет."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    if not in_path.exists() or not in_path.is_dir():
        raise FileNotFoundError(f"входная папка не найдена: {in_path}")

    out_path.mkdir(parents=True, exist_ok=True)
    resolved_report = (
        Path(report_path) if report_path is not None else out_path / "glare_report.jsonl"
    )
    resolved_report.parent.mkdir(parents=True, exist_ok=True)

    candidates = sorted(
        (
            entry
            for entry in in_path.iterdir()
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda entry: entry.name,
    )

    clean = 0
    glare = 0
    failed = 0

    with resolved_report.open("w", encoding="utf-8") as report_file:
        for file_path in candidates:
            record: dict[str, str | float | bool | None]
            try:
                score = score_image(file_path)
                is_clean = score <= max_glare_ratio
                if is_clean:
                    shutil.copy2(file_path, out_path / file_path.name)
                    clean += 1
                else:
                    glare += 1
                record = {
                    "file": file_path.name,
                    "glare_ratio": score,
                    "is_clean": is_clean,
                    "error": None,
                }
            except (OSError, ValueError, cv2.error) as exc:
                failed += 1
                record = {
                    "file": file_path.name,
                    "glare_ratio": None,
                    "is_clean": None,
                    "error": str(exc),
                }

            report_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return GlareFilterReport(
        total=len(candidates),
        clean=clean,
        glare=glare,
        failed=failed,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Фильтрация пересвеченных фотографий по доле бликов.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Папка с исходными фотографиями.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Папка для копирования чистых фотографий.",
    )
    parser.add_argument(
        "--max-glare-ratio",
        type=float,
        default=DEFAULT_MAX_GLARE_RATIO,
        help=f"Максимальная доля бликов для чистого фото (по умолчанию {DEFAULT_MAX_GLARE_RATIO}).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь к JSONL-отчету (по умолчанию <output-dir>/glare_report.jsonl).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    report_path = args.report if args.report is not None else args.output_dir / "glare_report.jsonl"

    try:
        report = filter_directory(
            args.input_dir,
            args.output_dir,
            max_glare_ratio=args.max_glare_ratio,
            report_path=report_path,
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(
        f"total={report.total} clean={report.clean} glare={report.glare} "
        f"failed={report.failed} report={report_path}"
    )
    return 1 if report.total == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
