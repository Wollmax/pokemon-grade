"""CLI-конвертер разметки COCO JSON (CVAT/Roboflow/Label Studio) в формат YOLO detect/segment."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from shared.contracts import DefectType

DETECT_CLASSES: tuple[str, ...] = tuple(defect.value for defect in DefectType)
SEGMENT_CLASSES: tuple[str, ...] = ("card", "inner_frame")

_WS_OR_HYPHEN_RE = re.compile(r"[\s\-]+")


@dataclass(frozen=True, slots=True)
class ConversionSummary:
    """Итоговая статистика конвертации COCO JSON в YOLO-датасет."""

    task: Literal["detect", "segment"]
    split: str
    total_images: int
    converted_images: int
    missing_images: int
    empty_images: int
    annotations_written: int
    annotations_skipped: int
    skipped_rle: int
    unknown_categories: dict[str, int]
    class_counts: dict[str, int]


def _normalize_class_name(name: str) -> str:
    """Нормализовать имя класса: нижний регистр, пробелы и дефисы в '_'."""
    return _WS_OR_HYPHEN_RE.sub("_", name.strip().lower())


def load_class_map(path: Path | None) -> dict[str, str]:
    """Загрузить JSON-файл маппинга имён категорий (alias -> canonical_name)."""
    if path is None:
        return {}
    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Файл class-map должен содержать JSON-объект: {path}")
    normalized: dict[str, str] = {}
    for key, value in raw_data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"Ключи и значения в class-map должны быть строками: {path}")
        normalized[_normalize_class_name(key)] = _normalize_class_name(value)
    return normalized


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def coco_bbox_to_yolo(
    bbox: Sequence[float],
    img_width: int,
    img_height: int,
) -> tuple[float, float, float, float] | None:
    """Преобразовать COCO bbox [x, y, w, h] в нормализованный YOLO (cx, cy, nw, nh)."""
    if img_width <= 0 or img_height <= 0 or len(bbox) != 4:
        return None
    x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        return None
    if w <= 0.0 or h <= 0.0:
        return None

    nx1 = _clamp01(x / img_width)
    ny1 = _clamp01(y / img_height)
    nx2 = _clamp01((x + w) / img_width)
    ny2 = _clamp01((y + h) / img_height)

    nw = nx2 - nx1
    nh = ny2 - ny1
    if nw <= 0.0 or nh <= 0.0:
        return None

    cx = _clamp01((nx1 + nx2) / 2.0)
    cy = _clamp01((ny1 + ny2) / 2.0)
    return (cx, cy, _clamp01(nw), _clamp01(nh))


def coco_polygon_to_yolo(
    polygon: Sequence[float],
    img_width: int,
    img_height: int,
) -> list[float] | None:
    """Преобразовать COCO-полигон [x1, y1, ...] в нормализованный список координат [0.0, 1.0]."""
    if img_width <= 0 or img_height <= 0:
        return None
    if len(polygon) < 6 or len(polygon) % 2 != 0:
        return None

    normalized: list[float] = []
    for idx in range(0, len(polygon), 2):
        x = float(polygon[idx])
        y = float(polygon[idx + 1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        normalized.append(_clamp01(x / img_width))
        normalized.append(_clamp01(y / img_height))
    return normalized


def _resolve_image_path(images_dir: Path, file_name: str) -> Path | None:
    """Найти файл изображения в images_dir: сначала по file_name, затем по basename."""
    rel_path = Path(file_name.replace("\\", "/"))
    candidate = images_dir / rel_path
    if candidate.is_file():
        return candidate
    by_basename = images_dir / rel_path.name
    if by_basename.is_file():
        return by_basename
    return None


def _get_target_classes(task: Literal["detect", "segment"]) -> tuple[str, ...]:
    if task == "detect":
        return DETECT_CLASSES
    if task == "segment":
        return SEGMENT_CLASSES
    raise ValueError(f"Неизвестная задача: {task!r}. Ожидается 'detect' или 'segment'.")


def _build_category_lookup(
    categories: Sequence[dict[str, Any]],
    target_classes: tuple[str, ...],
    class_map: dict[str, str],
    *,
    strict_classes: bool,
    task: str,
) -> tuple[dict[int, tuple[int, str]], dict[int, str], dict[str, int]]:
    target_to_id = {name: idx for idx, name in enumerate(target_classes)}
    normalized_map = {
        _normalize_class_name(k): _normalize_class_name(v) for k, v in class_map.items()
    }

    cat_lookup: dict[int, tuple[int, str]] = {}
    unknown_by_id: dict[int, str] = {}
    unknown_counts: dict[str, int] = {}

    for cat in categories:
        cat_id = int(cat["id"])
        raw_name = str(cat["name"])
        norm_name = _normalize_class_name(raw_name)
        mapped_name = normalized_map.get(norm_name, norm_name)
        if mapped_name in target_to_id:
            cat_lookup[cat_id] = (target_to_id[mapped_name], mapped_name)
        else:
            if strict_classes:
                raise ValueError(
                    f"Неизвестная категория {raw_name!r} (нормализовано: {mapped_name!r}) "
                    f"для задачи {task!r}. Допустимые классы: {list(target_classes)}"
                )
            unknown_by_id[cat_id] = raw_name
            unknown_counts.setdefault(raw_name, 0)

    return cat_lookup, unknown_by_id, unknown_counts


def _convert_annotation_lines(
    ann: dict[str, Any],
    *,
    task: Literal["detect", "segment"],
    class_id: int,
    img_width: int,
    img_height: int,
) -> tuple[list[str], int, int]:
    """Вернуть (строки YOLO, пропущено_аннотаций, пропущено_rle) для одной COCO-аннотации."""
    if task == "detect":
        bbox = ann.get("bbox")
        if not isinstance(bbox, (list, tuple)):
            return [], 1, 0
        yolo_box = coco_bbox_to_yolo(bbox, img_width, img_height)
        if yolo_box is None:
            return [], 1, 0
        cx, cy, nw, nh = yolo_box
        return [f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"], 0, 0

    seg = ann.get("segmentation")
    if isinstance(seg, dict):
        return [], 1, 1
    if not isinstance(seg, list) or not seg:
        return [], 1, 0

    polygons = [seg] if isinstance(seg[0], (int, float)) else seg
    lines: list[str] = []
    skipped = 0
    for poly in polygons:
        if not isinstance(poly, (list, tuple)):
            skipped += 1
            continue
        yolo_poly = coco_polygon_to_yolo(poly, img_width, img_height)
        if yolo_poly is None:
            skipped += 1
            continue
        coords_str = " ".join(f"{coord:.6f}" for coord in yolo_poly)
        lines.append(f"{class_id} {coords_str}")

    if not lines and skipped == 0:
        skipped = 1
    return lines, skipped, 0


def convert_coco_dataset(
    coco_json: Path,
    images_dir: Path,
    output_dir: Path,
    *,
    task: Literal["detect", "segment"],
    split: str = "train",
    class_map: dict[str, str] | None = None,
    strict_classes: bool = False,
    include_empty: bool = False,
    report_path: Path | None = None,
) -> ConversionSummary:
    """Конвертировать датасет из COCO JSON в структуру YOLO (images/labels/data.yaml)."""
    target_classes = _get_target_classes(task)
    coco_data = json.loads(coco_json.read_text(encoding="utf-8"))

    images: list[dict[str, Any]] = coco_data.get("images", [])
    annotations: list[dict[str, Any]] = coco_data.get("annotations", [])
    categories: list[dict[str, Any]] = coco_data.get("categories", [])

    cat_lookup, unknown_by_id, unknown_categories = _build_category_lookup(
        categories,
        target_classes,
        class_map or {},
        strict_classes=strict_classes,
        task=task,
    )

    anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        anns_by_image[int(ann["image_id"])].append(ann)

    images_out_dir = output_dir / "images" / split
    labels_out_dir = output_dir / "labels" / split
    images_out_dir.mkdir(parents=True, exist_ok=True)
    labels_out_dir.mkdir(parents=True, exist_ok=True)

    converted_images = 0
    missing_images = 0
    empty_images = 0
    annotations_written = 0
    annotations_skipped = 0
    skipped_rle = 0
    class_counts: dict[str, int] = {name: 0 for name in target_classes}
    report_records: list[dict[str, Any]] = []

    for img in images:
        image_id = int(img["id"])
        file_name = str(img["file_name"])
        img_anns = anns_by_image.get(image_id, [])

        src_path = _resolve_image_path(images_dir, file_name)
        if src_path is None:
            missing_images += 1
            annotations_skipped += len(img_anns)
            report_records.append(
                {
                    "image_id": image_id,
                    "file_name": file_name,
                    "status": "missing_image",
                    "annotations_written": 0,
                    "annotations_skipped": len(img_anns),
                    "error": f"Image file not found: {file_name}",
                }
            )
            continue

        img_width = int(img.get("width", 0))
        img_height = int(img.get("height", 0))
        if img_width <= 0 or img_height <= 0:
            annotations_skipped += len(img_anns)
            report_records.append(
                {
                    "image_id": image_id,
                    "file_name": file_name,
                    "status": "invalid_image_size",
                    "annotations_written": 0,
                    "annotations_skipped": len(img_anns),
                    "error": f"Invalid image dimensions: {img_width}x{img_height}",
                }
            )
            continue

        label_lines: list[str] = []
        img_written = 0
        img_skipped = 0

        for ann in img_anns:
            cat_id = int(ann["category_id"])
            if cat_id not in cat_lookup:
                unknown_name = unknown_by_id.get(cat_id, f"category_{cat_id}")
                if strict_classes:
                    raise ValueError(
                        f"Неизвестный category_id={cat_id} ({unknown_name!r}) в аннотации."
                    )
                unknown_categories[unknown_name] = unknown_categories.get(unknown_name, 0) + 1
                img_skipped += 1
                continue

            class_id, class_name = cat_lookup[cat_id]
            lines, skipped_cnt, rle_cnt = _convert_annotation_lines(
                ann,
                task=task,
                class_id=class_id,
                img_width=img_width,
                img_height=img_height,
            )
            if lines:
                label_lines.extend(lines)
                written_cnt = len(lines)
                img_written += written_cnt
                class_counts[class_name] += written_cnt
            img_skipped += skipped_cnt
            skipped_rle += rle_cnt

        annotations_written += img_written
        annotations_skipped += img_skipped

        if not label_lines:
            empty_images += 1
            if not include_empty:
                report_records.append(
                    {
                        "image_id": image_id,
                        "file_name": file_name,
                        "status": "empty_skipped",
                        "annotations_written": 0,
                        "annotations_skipped": img_skipped,
                        "error": None,
                    }
                )
                continue
            status = "empty_included"
        else:
            status = "converted"

        shutil.copy2(src_path, images_out_dir / src_path.name)
        label_content = "\n".join(label_lines) + ("\n" if label_lines else "")
        (labels_out_dir / f"{src_path.stem}.txt").write_text(label_content, encoding="utf-8")
        converted_images += 1

        report_records.append(
            {
                "image_id": image_id,
                "file_name": file_name,
                "status": status,
                "annotations_written": img_written,
                "annotations_skipped": img_skipped,
                "error": None,
            }
        )

    data_yaml = {
        "path": str(output_dir.resolve()),
        split: f"images/{split}",
        "nc": len(target_classes),
        "names": {idx: name for idx, name in enumerate(target_classes)},
    }
    (output_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as fh:
            for record in report_records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return ConversionSummary(
        task=task,
        split=split,
        total_images=len(images),
        converted_images=converted_images,
        missing_images=missing_images,
        empty_images=empty_images,
        annotations_written=annotations_written,
        annotations_skipped=annotations_skipped,
        skipped_rle=skipped_rle,
        unknown_categories=unknown_categories,
        class_counts=class_counts,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Конвертер разметки COCO JSON (CVAT/Roboflow/Label Studio) в YOLO detect/seg."
    )
    parser.add_argument("--coco-json", type=Path, required=True, help="Путь к COCO JSON файлу.")
    parser.add_argument(
        "--images-dir", type=Path, required=True, help="Директория с исходными изображениями."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Выходная директория YOLO-датасета."
    )
    parser.add_argument(
        "--task",
        choices=("detect", "segment"),
        required=True,
        help="Режим конвертации: detect (дефекты) или segment (card + inner_frame).",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="train",
        help="Целевой сплит датасета (по умолчанию: train).",
    )
    parser.add_argument(
        "--class-map",
        type=Path,
        default=None,
        help="Опциональный JSON-файл с маппингом имён категорий.",
    )
    parser.add_argument(
        "--strict-classes",
        action="store_true",
        help="Падать с ошибкой при встрече неизвестной категории.",
    )
    parser.add_argument(
        "--include-empty",
        action="store_true",
        help="Включать изображения без валидных аннотаций (создавать пустой .txt).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь для сохранения построчного JSONL-отчёта по изображениям.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        class_map = load_class_map(args.class_map)
        summary = convert_coco_dataset(
            coco_json=args.coco_json,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            task=args.task,
            split=args.split,
            class_map=class_map,
            strict_classes=args.strict_classes,
            include_empty=args.include_empty,
            report_path=args.report,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
