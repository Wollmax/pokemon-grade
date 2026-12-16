"""CLI-скрипт для фильтрации смазанных фотографий по дисперсии Лапласиана."""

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

DEFAULT_BLUR_THRESHOLD: float = 100.0  # стартовое значение, калибрует Lead на реальных данных
DEFAULT_MAX_SIDE: int = 1500
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})


@dataclass(frozen=True, slots=True)
class BlurFilterReport:
    """Сводная статистика фильтрации директории по резкости."""

    total: int  # файлов с поддерживаемым расширением
    sharp: int  # blur_score >= threshold
    blurred: int  # blur_score < threshold
    failed: int  # не удалось прочитать или декодировать


def _resize_if_needed(image_bgr: NDArray[np.uint8], max_side: int) -> NDArray[np.uint8]:
    """Уменьшает изображение, если его длинная сторона превышает max_side."""
    if max_side <= 0:
        raise ValueError("max_side должен быть положительным целым числом")

    height, width = image_bgr.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image_bgr

    scale = max_side / float(longest)
    if width >= height:
        new_width = max_side
        new_height = max(1, round(height * scale))
    else:
        new_height = max_side
        new_width = max(1, round(width * scale))

    resized = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return np.asarray(resized, dtype=np.uint8)


def laplacian_variance(image_bgr: NDArray[np.uint8]) -> float:
    """Вычисляет дисперсию Лапласиана для BGR-изображения (выше = резче)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def score_image(path: str | Path, *, max_side: int = DEFAULT_MAX_SIDE) -> float:
    """Читает изображение, нормализует масштаб и возвращает метрику blur_score."""
    file_path = Path(path)
    data = file_path.read_bytes()
    if not data:
        raise ValueError(f"не удалось прочитать изображение: {file_path}")

    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"не удалось прочитать изображение: {file_path}")

    resized = _resize_if_needed(np.asarray(image, dtype=np.uint8), max_side)
    return laplacian_variance(resized)


def filter_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    threshold: float = DEFAULT_BLUR_THRESHOLD,
    max_side: int = DEFAULT_MAX_SIDE,
    report_path: str | Path | None = None,
) -> BlurFilterReport:
    """Отбирает резкие фото из input_dir, копирует их в output_dir и пишет JSONL-отчет."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    if not in_path.exists() or not in_path.is_dir():
        raise FileNotFoundError(f"входная папка не найдена: {in_path}")

    out_path.mkdir(parents=True, exist_ok=True)
    resolved_report = (
        Path(report_path) if report_path is not None else out_path / "blur_report.jsonl"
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

    sharp = 0
    blurred = 0
    failed = 0

    with resolved_report.open("w", encoding="utf-8") as report_file:
        for file_path in candidates:
            record: dict[str, str | float | bool | None]
            try:
                score = score_image(file_path, max_side=max_side)
                is_sharp = score >= threshold
                if is_sharp:
                    shutil.copy2(file_path, out_path / file_path.name)
                    sharp += 1
                else:
                    blurred += 1
                record = {
                    "file": file_path.name,
                    "blur_score": score,
                    "is_sharp": is_sharp,
                    "error": None,
                }
            except (OSError, ValueError, cv2.error) as exc:
                failed += 1
                record = {
                    "file": file_path.name,
                    "blur_score": None,
                    "is_sharp": None,
                    "error": str(exc),
                }

            report_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return BlurFilterReport(
        total=len(candidates),
        sharp=sharp,
        blurred=blurred,
        failed=failed,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Фильтрация смазанных фотографий по дисперсии Лапласиана.",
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
        help="Папка для копирования резких фотографий.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_BLUR_THRESHOLD,
        help=f"Порог резкости blur_score (по умолчанию {DEFAULT_BLUR_THRESHOLD}).",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=DEFAULT_MAX_SIDE,
        help=f"Максимальная сторона изображения перед расчетом (по умолчанию {DEFAULT_MAX_SIDE}).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь к JSONL-отчету (по умолчанию <output-dir>/blur_report.jsonl).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    report_path = args.report if args.report is not None else args.output_dir / "blur_report.jsonl"

    try:
        report = filter_directory(
            args.input_dir,
            args.output_dir,
            threshold=args.threshold,
            max_side=args.max_side,
            report_path=report_path,
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(
        f"total={report.total} sharp={report.sharp} blurred={report.blurred} "
        f"failed={report.failed} report={report_path}"
    )
    return 1 if report.total == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
