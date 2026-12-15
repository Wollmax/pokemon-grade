"""Проверка скачанного датасета и отчет о его качестве (ml/data/inspect_dataset.py).

Скрипт только собирает факты для Lead: на диске ничего не меняет, кроме сохранения
отчета через ``--output``. Датасет скачивает и распаковывает человек вручную в
``data/raw/<имя_датасета>/``.

Запуск из корня репозитория::

    python -m ml.data.inspect_dataset --input data/raw/<папка> \
        [--output data/raw/<папка>_report.json]

Коды выхода: ``0`` — ``is_ok`` истинен; ``1`` — папка пуста или есть битые файлы;
``2`` — папка ``--input`` не существует.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy
from pydantic import BaseModel

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
SPLIT_DIR_NAMES: dict[str, str] = {"train": "train", "val": "val", "valid": "val", "test": "test"}


class SizeStats(BaseModel):
    """Min / median / max размера в пикселях по успешно прочитанным изображениям."""

    min: float
    median: float
    max: float


class DatasetReport(BaseModel):
    """Отчет о качестве распакованного датасета.

    Все пути в списках — относительные от корня датасета, разделитель ``/``.
    """

    root: str
    total_images: int
    counts_by_extension: dict[str, int]
    counts_by_split: dict[str, int]
    has_labels: bool
    images_without_label: list[str]
    corrupt_files: list[str]
    width_stats: SizeStats
    height_stats: SizeStats
    is_ok: bool


def find_label(image_path: Path) -> Path | None:
    """Ищет разметку ``.txt`` с тем же stem, что у изображения.

    Сначала рядом с изображением, затем в соседней папке ``labels`` — если изображение
    лежит в папке ``images`` (раскладка Roboflow ``images/`` + ``labels/``).
    """
    label_path = image_path.with_suffix(".txt")
    if label_path.is_file():
        return label_path
    if image_path.parent.name == "images":
        sibling_label = image_path.parent.parent / "labels" / label_path.name
        if sibling_label.is_file():
            return sibling_label
    return None


def read_image_size(path: Path) -> tuple[int, int] | None:
    """Возвращает ``(width, height)`` или ``None``, если файл не декодируется.

    Файл читается целиком через ``Path.read_bytes()``: ``cv2.imread`` не работает
    с не-ASCII путями в Windows.
    """
    try:
        data = path.read_bytes()
        image = cv2.imdecode(numpy.frombuffer(data, numpy.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None
    if image is None:
        return None
    height, width = image.shape[:2]
    return int(width), int(height)


def _detect_split(relative_path: Path) -> str:
    """Сплит по имени папки в относительном пути (``valid`` считается ``val``)."""
    for directory in relative_path.parts[:-1]:
        split = SPLIT_DIR_NAMES.get(directory)
        if split is not None:
            return split
    return "unassigned"


def _size_stats(values: list[int]) -> SizeStats:
    """Min / median / max; если читаемых изображений нет — нули."""
    if not values:
        return SizeStats(min=0.0, median=0.0, max=0.0)
    return SizeStats(
        min=float(min(values)),
        median=float(statistics.median(values)),
        max=float(max(values)),
    )


def inspect_dataset(root: Path) -> DatasetReport:
    """Собирает отчет по всем изображениям в ``root`` (рекурсивно), ничего не меняя на диске."""
    image_paths = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    )

    extension_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    corrupt_files: list[str] = []
    unlabeled_images: list[str] = []
    widths: list[int] = []
    heights: list[int] = []
    labeled_count = 0

    for image_path in image_paths:
        relative_path = image_path.relative_to(root)
        extension = image_path.suffix.lower()
        extension_counts[extension] = extension_counts.get(extension, 0) + 1
        split = _detect_split(relative_path)
        split_counts[split] = split_counts.get(split, 0) + 1

        size = read_image_size(image_path)
        if size is None:
            corrupt_files.append(relative_path.as_posix())
        else:
            widths.append(size[0])
            heights.append(size[1])

        if find_label(image_path) is None:
            unlabeled_images.append(relative_path.as_posix())
        else:
            labeled_count += 1

    has_labels = labeled_count > 0
    split_order = ("train", "val", "test", "unassigned")
    return DatasetReport(
        root=root.as_posix(),
        total_images=len(image_paths),
        counts_by_extension=dict(sorted(extension_counts.items())),
        counts_by_split={name: split_counts[name] for name in split_order if name in split_counts},
        has_labels=has_labels,
        images_without_label=unlabeled_images if has_labels else [],
        corrupt_files=corrupt_files,
        width_stats=_size_stats(widths),
        height_stats=_size_stats(heights),
        is_ok=len(image_paths) > 0 and not corrupt_files,
    )


def main() -> None:
    """Точка входа CLI: печатает JSON отчета в stdout и завершается кодом 0 / 1 / 2."""
    # В консоль Windows Python пишет Unicode сам, а в перенаправленные потоки (pipe, файл)
    # попадает кодировка локали: JSON и сообщения с не-ASCII именами отдаем как UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Проверяет распакованный датасет и печатает JSON-отчет о его качестве.",
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="путь к распакованной папке датасета"
    )
    parser.add_argument("--output", type=Path, help="куда сохранить тот же JSON (UTF-8)")
    args = parser.parse_args()
    input_dir: Path = args.input
    output_path: Path | None = args.output

    if not input_dir.is_dir():
        print(f"Ошибка: папка не найдена: {input_dir}", file=sys.stderr)
        raise SystemExit(2)

    report = inspect_dataset(input_dir)
    text = json.dumps(report.model_dump(), indent=2, ensure_ascii=False)
    print(text)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(f"{text}\n", encoding="utf-8")
    raise SystemExit(0 if report.is_ok else 1)


if __name__ == "__main__":
    main()
