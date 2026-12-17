"""CLI-скрипт слияния реального и синтетического YOLO-датасетов дефектов."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from shared.contracts import DefectType

DEFECT_CLASS_NAMES: tuple[str, ...] = tuple(dt.value for dt in DefectType)
DEFECT_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(DEFECT_CLASS_NAMES)}
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
SPLITS: tuple[str, ...] = ("train", "val", "test")
SYNTHETIC_PREFIX: str = "syn__"


@dataclass(frozen=True, slots=True)
class MergeReport:
    """Сводный отчет по слиянию реального и синтетического датасетов."""

    real_counts: dict[str, int]
    synthetic_added: int
    skipped_invalid: int
    real_train_boxes_by_class: dict[str, int]
    synthetic_train_boxes_by_class: dict[str, int]
    total_train_boxes_by_class: dict[str, int]
    dataset_yaml: str
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Преобразует отчет в JSON-сериализуемый словарь."""
        return {
            "real_counts": dict(self.real_counts),
            "synthetic_added": self.synthetic_added,
            "skipped_invalid": self.skipped_invalid,
            "real_train_boxes_by_class": dict(self.real_train_boxes_by_class),
            "synthetic_train_boxes_by_class": dict(self.synthetic_train_boxes_by_class),
            "total_train_boxes_by_class": dict(self.total_train_boxes_by_class),
            "dataset_yaml": self.dataset_yaml,
            "errors": list(self.errors),
        }


def parse_yolo_label_file(
    label_path: Path,
) -> tuple[list[tuple[int, float, float, float, float]], str | None]:
    """Читает и валидирует YOLO-разметку (.txt) для 8 классов дефектов.

    Возвращает кортеж `(boxes, error_message)`. Если файл пуст и не содержит ошибок,
    возвращает `([], None)`.
    """
    try:
        content = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], f"{label_path}: не удалось прочитать файл ({exc})"

    boxes: list[tuple[int, float, float, float, float]] = []
    num_classes = len(DEFECT_CLASS_NAMES)

    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) != 5:
            return (
                [],
                f"{label_path}:{line_no}: ожидалось 5 токенов, получено {len(parts)}",
            )

        try:
            class_id = int(parts[0])
        except ValueError:
            return [], f"{label_path}:{line_no}: некорректный class_id '{parts[0]}'"

        if class_id < 0 or class_id >= num_classes:
            return (
                [],
                f"{label_path}:{line_no}: class_id={class_id} вне диапазона 0..{num_classes - 1}",
            )

        try:
            cx, cy, w, h = (float(token) for token in parts[1:])
        except ValueError:
            return [], f"{label_path}:{line_no}: некорректные числовые координаты"

        if not all(math.isfinite(val) for val in (cx, cy, w, h)):
            return [], f"{label_path}:{line_no}: координаты должны быть конечными числами"

        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            return (
                [],
                f"{label_path}:{line_no}: координаты вне допустимых границ "
                f"(cx={cx}, cy={cy}, w={w}, h={h})",
            )

        boxes.append((class_id, cx, cy, w, h))

    return boxes, None


def _resolve_synthetic_dirs(synthetic_dir: Path) -> tuple[Path, Path]:
    """Определяет папки изображений и лейблов в синтетическом датасете."""
    candidates = (
        (synthetic_dir / "images" / "train", synthetic_dir / "labels" / "train"),
        (synthetic_dir / "train" / "images", synthetic_dir / "train" / "labels"),
        (synthetic_dir / "images", synthetic_dir / "labels"),
    )
    for images_dir, labels_dir in candidates:
        if images_dir.is_dir() and labels_dir.is_dir():
            return images_dir, labels_dir
    raise FileNotFoundError(
        f"в {synthetic_dir} не найдена структура images/+labels/ или images/train/+labels/train/"
    )


def _list_images(directory: Path) -> list[Path]:
    """Возвращает отсортированный список поддерживаемых изображений в папке."""
    if not directory.is_dir():
        return []
    return sorted(
        (
            entry
            for entry in directory.iterdir()
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda entry: entry.name,
    )


def _select_synthetic_candidates(
    candidates: list[tuple[Path, Path, list[tuple[int, float, float, float, float]]]],
    *,
    allowed_class_ids: set[int] | None,
    max_synthetic: int | None,
    max_synthetic_per_class: int | None,
    seed: int,
) -> list[tuple[Path, Path, list[tuple[int, float, float, float, float]]]]:
    """Фильтрует и детерминированно отбирает синтетические примеры."""
    if allowed_class_ids is not None:
        filtered = [
            item for item in candidates if any(cid in allowed_class_ids for cid, *_ in item[2])
        ]
    else:
        filtered = list(candidates)

    if max_synthetic == 0 or max_synthetic_per_class == 0:
        return []

    if max_synthetic is not None or max_synthetic_per_class is not None:
        rng = random.Random(seed)
        rng.shuffle(filtered)

    if max_synthetic_per_class is not None:
        per_class_counts: dict[int, int] = {idx: 0 for idx in range(len(DEFECT_CLASS_NAMES))}
        selected: list[tuple[Path, Path, list[tuple[int, float, float, float, float]]]] = []
        for item in filtered:
            present_classes = {cid for cid, *_ in item[2]}
            if any(per_class_counts[cid] < max_synthetic_per_class for cid in present_classes):
                selected.append(item)
                for cid in present_classes:
                    per_class_counts[cid] += 1
        filtered = selected

    if max_synthetic is not None:
        filtered = filtered[:max_synthetic]

    return filtered


def merge_defects_datasets(
    real_dir: str | Path,
    synthetic_dir: str | Path,
    output_dir: str | Path,
    *,
    classes: Sequence[str] | None = None,
    max_synthetic: int | None = None,
    max_synthetic_per_class: int | None = None,
    seed: int = 42,
) -> MergeReport:
    """Объединяет реальный YOLO-датасет и синтетику (строго только в train)."""
    real_path = Path(real_dir)
    synthetic_path = Path(synthetic_dir)
    out_path = Path(output_dir)

    if not real_path.is_dir():
        raise FileNotFoundError(f"папка реального датасета не найдена: {real_path}")
    if not synthetic_path.is_dir():
        raise FileNotFoundError(f"папка синтетического датасета не найдена: {synthetic_path}")
    if max_synthetic is not None and max_synthetic < 0:
        raise ValueError(f"max_synthetic должен быть >= 0, получено {max_synthetic}")
    if max_synthetic_per_class is not None and max_synthetic_per_class < 0:
        raise ValueError(
            f"max_synthetic_per_class должен быть >= 0, получено {max_synthetic_per_class}"
        )

    allowed_class_ids: set[int] | None = None
    if classes is not None:
        unknown = [name for name in classes if name not in DEFECT_NAME_TO_ID]
        if unknown:
            raise ValueError(f"неизвестные классы дефектов: {', '.join(unknown)}")
        allowed_class_ids = {DEFECT_NAME_TO_ID[name] for name in classes}

    syn_images_dir, syn_labels_dir = _resolve_synthetic_dirs(synthetic_path)

    for split in SPLITS:
        (out_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / split).mkdir(parents=True, exist_ok=True)

    real_counts: dict[str, int] = {split: 0 for split in SPLITS}
    real_train_boxes_by_class: dict[str, int] = {name: 0 for name in DEFECT_CLASS_NAMES}
    synthetic_train_boxes_by_class: dict[str, int] = {name: 0 for name in DEFECT_CLASS_NAMES}
    errors: list[str] = []
    skipped_invalid = 0

    for split in SPLITS:
        split_images_dir = real_path / "images" / split
        split_labels_dir = real_path / "labels" / split
        out_split_images = out_path / "images" / split
        out_split_labels = out_path / "labels" / split

        for img_path in _list_images(split_images_dir):
            label_path = split_labels_dir / f"{img_path.stem}.txt"
            if label_path.is_file():
                boxes, err = parse_yolo_label_file(label_path)
                if err is not None:
                    skipped_invalid += 1
                    errors.append(err)
                    continue
                shutil.copy2(img_path, out_split_images / img_path.name)
                shutil.copy2(label_path, out_split_labels / label_path.name)
                if split == "train":
                    for class_id, *_ in boxes:
                        real_train_boxes_by_class[DEFECT_CLASS_NAMES[class_id]] += 1
            else:
                # Реальные изображения без .txt считаются валидными негативными примерами.
                shutil.copy2(img_path, out_split_images / img_path.name)
                (out_split_labels / f"{img_path.stem}.txt").write_text("", encoding="utf-8")

            real_counts[split] += 1

    syn_candidates: list[tuple[Path, Path, list[tuple[int, float, float, float, float]]]] = []
    for img_path in _list_images(syn_images_dir):
        label_path = syn_labels_dir / f"{img_path.stem}.txt"
        if not label_path.is_file():
            skipped_invalid += 1
            errors.append(f"отсутствует label-файл для синтетики: {img_path.name}")
            continue

        boxes, err = parse_yolo_label_file(label_path)
        if err is not None:
            skipped_invalid += 1
            errors.append(err)
            continue

        if not boxes:
            skipped_invalid += 1
            errors.append(f"пустой label-файл для синтетики: {label_path}")
            continue

        syn_candidates.append((img_path, label_path, boxes))

    selected_syn = _select_synthetic_candidates(
        syn_candidates,
        allowed_class_ids=allowed_class_ids,
        max_synthetic=max_synthetic,
        max_synthetic_per_class=max_synthetic_per_class,
        seed=seed,
    )

    out_train_images = out_path / "images" / "train"
    out_train_labels = out_path / "labels" / "train"
    synthetic_added = 0

    for img_path, label_path, boxes in selected_syn:
        shutil.copy2(img_path, out_train_images / f"{SYNTHETIC_PREFIX}{img_path.name}")
        shutil.copy2(label_path, out_train_labels / f"{SYNTHETIC_PREFIX}{label_path.name}")
        synthetic_added += 1
        for class_id, *_ in boxes:
            synthetic_train_boxes_by_class[DEFECT_CLASS_NAMES[class_id]] += 1

    total_train_boxes_by_class = {
        name: real_train_boxes_by_class[name] + synthetic_train_boxes_by_class[name]
        for name in DEFECT_CLASS_NAMES
    }

    dataset_yaml_path = out_path / "dataset.yaml"
    dataset_config = {
        "path": out_path.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(DEFECT_CLASS_NAMES),
        "names": {idx: name for idx, name in enumerate(DEFECT_CLASS_NAMES)},
    }
    yaml_content = yaml.safe_dump(dataset_config, sort_keys=False, allow_unicode=True)
    dataset_yaml_path.write_text(yaml_content, encoding="utf-8")

    return MergeReport(
        real_counts=real_counts,
        synthetic_added=synthetic_added,
        skipped_invalid=skipped_invalid,
        real_train_boxes_by_class=real_train_boxes_by_class,
        synthetic_train_boxes_by_class=synthetic_train_boxes_by_class,
        total_train_boxes_by_class=total_train_boxes_by_class,
        dataset_yaml=dataset_yaml_path.as_posix(),
        errors=tuple(errors),
    )


def _build_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Слияние реального и синтетического YOLO-датасетов дефектов (8 классов).",
    )
    parser.add_argument(
        "--real-dir",
        type=Path,
        required=True,
        help="Корень реального YOLO-датасета (images/{train,val,test}, labels/{train,val,test}).",
    )
    parser.add_argument(
        "--synthetic-dir",
        type=Path,
        required=True,
        help=(
            "Корень синтетического YOLO-датасета (images/+labels/ или images/train/+labels/train/)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Папка для объединенного YOLO-датасета.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Фильтр классов синтетики (имена из DefectType).",
    )
    parser.add_argument(
        "--max-synthetic",
        type=int,
        default=None,
        help="Максимальное число синтетических изображений в train (>= 0).",
    )
    parser.add_argument(
        "--max-synthetic-per-class",
        type=int,
        default=None,
        help="Максимальное число синтетических изображений на класс (>= 0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed для детерминированного отбора синтетики (по умолчанию 42).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь для сохранения JSON-отчета.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        report = merge_defects_datasets(
            real_dir=args.real_dir,
            synthetic_dir=args.synthetic_dir,
            output_dir=args.output_dir,
            classes=args.classes,
            max_synthetic=args.max_synthetic,
            max_synthetic_per_class=args.max_synthetic_per_class,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    payload = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    print(payload)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")

    total_train = report.real_counts["train"] + report.synthetic_added
    if total_train == 0:
        print("в итоговом train оказалось 0 изображений", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
