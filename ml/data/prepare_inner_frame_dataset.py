"""Валидация и подготовка 2-классового полигонального датасета (card + inner_frame)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError

CLASS_NAMES: tuple[str, ...] = ("card", "inner_frame")
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

_CARD_ALIASES: frozenset[str] = frozenset({"card", "pokemon_card", "outer_card", "card_contour"})
_INNER_FRAME_ALIASES: frozenset[str] = frozenset(
    {"inner_frame", "inner_border", "frame", "artwork_frame", "border_inner"}
)

_SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test",
}
_SPLIT_PRIORITY: dict[str, int] = {
    "test": 3,
    "val": 2,
    "train": 1,
}


@dataclass(frozen=True, slots=True)
class _ParsedPolygon:
    class_id: int
    coords: tuple[float, ...]
    bbox: tuple[float, float, float, float]
    area: float


@dataclass(frozen=True, slots=True)
class _CandidateSample:
    split: str
    image_path: Path
    image_hash: str
    normalized_label_lines: tuple[str, ...]
    has_inner_frame: bool


@dataclass(frozen=True, slots=True)
class InnerFrameDatasetReport:
    """Итоговый отчёт валидации и подготовки 2-классового датасета."""

    total_scanned: int
    corrupted_images: int
    invalid_labels: int
    duplicates_removed: int
    split_counts: dict[str, int]
    card_only_count: int
    both_classes_count: int
    data_yaml: str
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Возвращает JSON-сериализуемое представление отчёта."""
        return {
            "total_scanned": self.total_scanned,
            "corrupted_images": self.corrupted_images,
            "invalid_labels": self.invalid_labels,
            "duplicates_removed": self.duplicates_removed,
            "split_counts": dict(self.split_counts),
            "card_only_count": self.card_only_count,
            "both_classes_count": self.both_classes_count,
            "data_yaml": self.data_yaml,
            "errors": list(self.errors),
        }


def polygon_area(points: Sequence[tuple[float, float]]) -> float:
    """Вычисляет площадь простого полигона по формуле шнурования (Shoelace)."""
    if len(points) < 3:
        return 0.0
    total = 0.0
    n = len(points)
    for idx in range(n):
        x1, y1 = points[idx]
        x2, y2 = points[(idx + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * abs(total)


def _normalize_class_name(name: object) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def load_class_mapping(input_dir: Path) -> dict[int, int]:
    """Строит маппинг исходных ID классов в канонические {0: card, 1: inner_frame}."""
    data_yaml = input_dir / "data.yaml"
    if not data_yaml.is_file():
        return {0: 0, 1: 1}

    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "names" not in payload or payload["names"] is None:
        return {0: 0, 1: 1}

    names = payload["names"]
    pairs: list[tuple[int, object]] = []
    if isinstance(names, list):
        pairs = list(enumerate(names))
    elif isinstance(names, dict):
        for raw_id, raw_name in names.items():
            try:
                pairs.append((int(raw_id), raw_name))
            except (TypeError, ValueError):
                continue
    else:
        return {0: 0, 1: 1}

    mapping: dict[int, int] = {}
    for src_id, raw_name in pairs:
        norm = _normalize_class_name(raw_name)
        if norm in _CARD_ALIASES:
            mapping[src_id] = 0
        elif norm in _INNER_FRAME_ALIASES:
            mapping[src_id] = 1
    return mapping


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_valid_image(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img_loaded:
            img_loaded.load()
            width, height = img_loaded.size
        return width > 0 and height > 0
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def parse_and_validate_label(
    label_path: Path,
    class_mapping: dict[int, int],
    *,
    min_area_ratio: float = 0.50,
    max_area_ratio: float = 0.96,
    containment_eps: float = 0.01,
    allow_card_only: bool = False,
) -> tuple[tuple[str, ...] | None, str | None]:
    """Валидирует YOLO-seg лейбл и геометрические инварианты card <-> inner_frame."""
    if not label_path.is_file():
        return None, "missing_label"
    try:
        raw_text = label_path.read_text(encoding="utf-8")
    except OSError:
        return None, "unreadable_label"

    polygons: list[_ParsedPolygon] = []
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        try:
            src_class_id = int(parts[0])
        except ValueError:
            return None, "invalid_class_id"

        target_class_id = class_mapping.get(src_class_id)
        if target_class_id is None:
            continue

        coord_tokens = parts[1:]
        if len(coord_tokens) < 6 or len(coord_tokens) % 2 != 0:
            return None, "invalid_polygon_vertices"

        try:
            coords = [float(token) for token in coord_tokens]
        except ValueError:
            return None, "invalid_coordinates"

        if any(not math.isfinite(val) for val in coords):
            return None, "non_finite_coordinates"
        if any(val < 0.0 or val > 1.0 for val in coords):
            return None, "coordinates_out_of_bounds"

        points = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
        area = polygon_area(points)
        if area <= 0.0:
            return None, "zero_area_polygon"

        xs = coords[0::2]
        ys = coords[1::2]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        polygons.append(
            _ParsedPolygon(
                class_id=target_class_id,
                coords=tuple(coords),
                bbox=bbox,
                area=area,
            )
        )

    card_polygons = [p for p in polygons if p.class_id == 0]
    inner_polygons = [p for p in polygons if p.class_id == 1]

    if not card_polygons:
        return None, "missing_card"

    if not inner_polygons and not allow_card_only:
        return None, "missing_inner_frame"

    if inner_polygons:
        largest_card = max(card_polygons, key=lambda p: p.area)
        cx1, cy1, cx2, cy2 = largest_card.bbox
        for inner in inner_polygons:
            ix1, iy1, ix2, iy2 = inner.bbox
            if (
                ix1 < cx1 - containment_eps
                or iy1 < cy1 - containment_eps
                or ix2 > cx2 + containment_eps
                or iy2 > cy2 + containment_eps
            ):
                return None, "inner_frame_outside_card"

            area_ratio = inner.area / largest_card.area
            if area_ratio < min_area_ratio:
                return None, "inner_frame_area_too_small"
            if area_ratio > max_area_ratio:
                return None, "inner_frame_area_too_large"

    formatted_lines = tuple(
        f"{poly.class_id} " + " ".join(f"{val:.6f}" for val in poly.coords) for poly in polygons
    )
    return formatted_lines, None


def _collect_input_items(input_dir: Path) -> tuple[bool, list[tuple[str | None, Path, Path]]]:
    """Собирает пары (split_or_None, image_path, label_path) и признак наличия сплитов."""
    items: list[tuple[str | None, Path, Path]] = []

    # Вариант 1: {train,val|valid,test}/images + labels
    split_first_dirs = [
        d
        for d in sorted(input_dir.iterdir())
        if d.is_dir() and d.name.lower() in _SPLIT_ALIASES and (d / "images").is_dir()
    ]
    if split_first_dirs:
        for split_dir in split_first_dirs:
            split_name = _SPLIT_ALIASES[split_dir.name.lower()]
            images_dir = split_dir / "images"
            labels_dir = split_dir / "labels"
            for img_path in sorted(images_dir.rglob("*")):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                rel = img_path.relative_to(images_dir)
                items.append((split_name, img_path, labels_dir / rel.with_suffix(".txt")))
        return True, items

    # Вариант 2: images/{train,val|valid,test} + labels/{train,val|valid,test}
    images_root = input_dir / "images"
    labels_root = input_dir / "labels"
    if images_root.is_dir():
        split_second_dirs = [
            d
            for d in sorted(images_root.iterdir())
            if d.is_dir() and d.name.lower() in _SPLIT_ALIASES
        ]
        if split_second_dirs:
            for split_img_dir in split_second_dirs:
                split_name = _SPLIT_ALIASES[split_img_dir.name.lower()]
                split_lbl_dir = labels_root / split_img_dir.name
                for img_path in sorted(split_img_dir.rglob("*")):
                    if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    rel = img_path.relative_to(split_img_dir)
                    items.append((split_name, img_path, split_lbl_dir / rel.with_suffix(".txt")))
            return True, items

        # Вариант 3: плоский вход images/ + labels/
        for img_path in sorted(images_root.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rel = img_path.relative_to(images_root)
            items.append((None, img_path, labels_root / rel.with_suffix(".txt")))
        return False, items

    raise FileNotFoundError(
        f"Не найдена структура YOLO-seg (images/ или train/images/) в {input_dir}"
    )


def _assign_flat_splits(
    samples: list[_CandidateSample],
    *,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> list[_CandidateSample]:
    if not samples:
        return []
    ordered = sorted(samples, key=lambda s: s.image_path.as_posix())
    rng = random.Random(seed)
    rng.shuffle(ordered)

    n = len(ordered)
    n_test = int(round(n * test_ratio)) if test_ratio > 0 else 0
    n_val = int(round(n * val_ratio)) if val_ratio > 0 else 0
    if n_test + n_val >= n:
        excess = n_test + n_val - (n - 1)
        reduce_val = min(n_val, excess)
        n_val -= reduce_val
        excess -= reduce_val
        if excess > 0:
            n_test = max(0, n_test - excess)

    assigned: list[_CandidateSample] = []
    for idx, sample in enumerate(ordered):
        if idx < n_test:
            split = "test"
        elif idx < n_test + n_val:
            split = "val"
        else:
            split = "train"
        assigned.append(
            _CandidateSample(
                split=split,
                image_path=sample.image_path,
                image_hash=sample.image_hash,
                normalized_label_lines=sample.normalized_label_lines,
                has_inner_frame=sample.has_inner_frame,
            )
        )
    return assigned


def prepare_inner_frame_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    min_area_ratio: float = 0.50,
    max_area_ratio: float = 0.96,
    containment_eps: float = 0.01,
    allow_card_only: bool = False,
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> InnerFrameDatasetReport:
    """Валидирует, дедуплицирует и сохраняет 2-классовый YOLO-seg датасет (card + inner_frame)."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)

    if not in_path.is_dir():
        raise FileNotFoundError(f"Входная директория не найдена: {in_path}")
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("Сумма val_ratio и test_ratio должна быть в [0.0, 1.0)")

    class_mapping = load_class_mapping(in_path)
    has_splits, items = _collect_input_items(in_path)

    total_scanned = 0
    corrupted_images = 0
    invalid_labels = 0
    duplicates_removed = 0
    errors: list[str] = []
    selected_by_hash: dict[str, _CandidateSample] = {}

    for split_name, img_path, lbl_path in items:
        total_scanned += 1

        if not _is_valid_image(img_path):
            corrupted_images += 1
            errors.append(f"{img_path.name}: corrupted_image")
            continue

        label_lines, reason = parse_and_validate_label(
            lbl_path,
            class_mapping,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
            containment_eps=containment_eps,
            allow_card_only=allow_card_only,
        )
        if label_lines is None:
            invalid_labels += 1
            errors.append(f"{img_path.name}: {reason}")
            continue

        has_inner = any(line.startswith("1 ") for line in label_lines)
        img_hash = _compute_file_sha256(img_path)
        candidate = _CandidateSample(
            split=split_name or "train",
            image_path=img_path,
            image_hash=img_hash,
            normalized_label_lines=label_lines,
            has_inner_frame=has_inner,
        )

        existing = selected_by_hash.get(img_hash)
        if existing is not None:
            duplicates_removed += 1
            if has_splits and _SPLIT_PRIORITY[candidate.split] > _SPLIT_PRIORITY[existing.split]:
                selected_by_hash[img_hash] = candidate
        else:
            selected_by_hash[img_hash] = candidate

    final_samples = list(selected_by_hash.values())
    if not has_splits:
        final_samples = _assign_flat_splits(
            final_samples,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )

    if out_path.exists():
        shutil.rmtree(out_path)

    split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for split in ("train", "val", "test"):
        (out_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / split).mkdir(parents=True, exist_ok=True)

    used_stems: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    card_only_count = 0
    both_classes_count = 0

    for sample in final_samples:
        split_counts[sample.split] += 1
        if sample.has_inner_frame:
            both_classes_count += 1
        else:
            card_only_count += 1

        stem = sample.image_path.stem
        if stem in used_stems[sample.split]:
            stem = f"{stem}_{sample.image_hash[:8]}"
        used_stems[sample.split].add(stem)

        dst_img = out_path / "images" / sample.split / f"{stem}{sample.image_path.suffix.lower()}"
        dst_lbl = out_path / "labels" / sample.split / f"{stem}.txt"

        shutil.copy2(sample.image_path, dst_img)
        dst_lbl.write_text("\n".join(sample.normalized_label_lines) + "\n", encoding="utf-8")

    data_yaml_path = out_path / "data.yaml"
    yaml_payload: dict[str, object] = {
        "path": out_path.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 2,
        "names": {0: "card", 1: "inner_frame"},
    }
    data_yaml_path.write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    return InnerFrameDatasetReport(
        total_scanned=total_scanned,
        corrupted_images=corrupted_images,
        invalid_labels=invalid_labels,
        duplicates_removed=duplicates_removed,
        split_counts=split_counts,
        card_only_count=card_only_count,
        both_classes_count=both_classes_count,
        data_yaml=data_yaml_path.as_posix(),
        errors=tuple(errors),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Валидация и подготовка 2-классового YOLO-seg датасета (card + inner_frame)."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Исходный датасет")
    parser.add_argument("--output-dir", type=Path, required=True, help="Выходной датасет")
    parser.add_argument("--min-area-ratio", type=float, default=0.50)
    parser.add_argument("--max-area-ratio", type=float, default=0.96)
    parser.add_argument("--containment-eps", type=float, default=0.01)
    parser.add_argument(
        "--allow-card-only",
        action="store_true",
        help="Разрешать изображения только с классом card без inner_frame",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, default=None, help="Путь для сохранения JSON-отчёта")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    report = prepare_inner_frame_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        containment_eps=args.containment_eps,
        allow_card_only=args.allow_card_only,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    json_text = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json_text)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json_text + "\n", encoding="utf-8")

    return 0 if report.split_counts.get("train", 0) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
