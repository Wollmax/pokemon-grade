"""Подготовка и объединение полигональных датасетов для YOLOv11s-seg (сегментация карты)."""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

DEFAULT_RAW_ROOT = Path("data/raw/roboflow")
DEFAULT_OUTPUT_DIR = Path("data/processed/segmentation_yolo")
DEFAULT_DATASETS: tuple[str, ...] = (
    "pokemon-scanner-rzy69",
    "pokemon-card-corners-jbrsi",
    "card-segmentation-gldmt",
)
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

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
class CandidateSample:
    """Один валидированный кандидат (изображение + полигоны) из исходного датасета."""

    dataset_name: str
    split: str
    image_path: Path
    image_hash: str
    normalized_label_lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DatasetPrepareStats:
    """Итоговая статистика подготовки объединённого датасета."""

    total_scanned: int
    corrupted_images: int
    invalid_labels: int
    duplicates_removed: int
    train_count: int
    val_count: int
    test_count: int
    data_yaml_path: Path


def compute_file_sha256(path: Path) -> str:
    """Вычисляет SHA-256 хеш файла для дедупликации без утечки между сплитами."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_image(path: Path) -> bool:
    """Проверяет, что файл является читаемым непустым изображением."""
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


def parse_and_normalize_polygon_label(label_path: Path) -> tuple[str, ...] | None:
    """Валидирует YOLO-seg полигональный файл разметки и приводит класс к `0` (card).

    Возвращает кортеж нормализованных строк или `None`, если файл пуст/некорректен.
    """
    if not label_path.is_file():
        return None
    try:
        raw_text = label_path.read_text(encoding="utf-8")
    except OSError:
        return None

    normalized_lines: list[str] = []
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        # Минимум: class_id + 3 пары координат (x, y) = 7 токенов; всего нечетное число.
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue

        try:
            coords = [float(token) for token in parts[1:]]
        except ValueError:
            continue

        if any(not math.isfinite(val) for val in coords):
            continue
        # Отбрасываем явно сломанные координаты далеко за пределами [0, 1].
        if any(val < -0.05 or val > 1.05 for val in coords):
            continue

        clipped = [min(1.0, max(0.0, val)) for val in coords]
        xs = clipped[0::2]
        ys = clipped[1::2]
        if (max(xs) - min(xs)) < 1e-3 or (max(ys) - min(ys)) < 1e-3:
            continue

        formatted_coords = " ".join(f"{val:.6f}" for val in clipped)
        normalized_lines.append(f"0 {formatted_coords}")

    if not normalized_lines:
        return None
    return tuple(normalized_lines)


def _find_label_for_image(images_dir: Path, labels_dir: Path, image_path: Path) -> Path:
    rel = image_path.relative_to(images_dir)
    return labels_dir / rel.with_suffix(".txt")


def prepare_segmentation_dataset(
    raw_root: Path = DEFAULT_RAW_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    *,
    clean_output: bool = True,
) -> DatasetPrepareStats:
    """Объединяет несколько YOLO-seg датасетов с валидацией и дедупликацией по SHA-256."""
    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)

    total_scanned = 0
    corrupted_images = 0
    invalid_labels = 0
    selected_by_hash: dict[str, CandidateSample] = {}
    duplicates_removed = 0

    for dataset_name in datasets:
        ds_dir = raw_root / dataset_name
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"Директория датасета не найдена: {ds_dir}")

        for split_dir in sorted(ds_dir.iterdir()):
            if not split_dir.is_dir():
                continue
            target_split = _SPLIT_ALIASES.get(split_dir.name.lower())
            if target_split is None:
                continue

            images_dir = split_dir / "images"
            labels_dir = split_dir / "labels"
            if not images_dir.is_dir() or not labels_dir.is_dir():
                continue

            for img_path in sorted(images_dir.rglob("*")):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                total_scanned += 1

                if not is_valid_image(img_path):
                    corrupted_images += 1
                    continue

                label_path = _find_label_for_image(images_dir, labels_dir, img_path)
                label_lines = parse_and_normalize_polygon_label(label_path)
                if label_lines is None:
                    invalid_labels += 1
                    continue

                img_hash = compute_file_sha256(img_path)
                candidate = CandidateSample(
                    dataset_name=dataset_name,
                    split=target_split,
                    image_path=img_path,
                    image_hash=img_hash,
                    normalized_label_lines=label_lines,
                )

                existing = selected_by_hash.get(img_hash)
                if existing is not None:
                    duplicates_removed += 1
                    # При коллизии хеша между сплитами приоритет у test > val > train,
                    # чтобы полностью исключить утечку в train.
                    if _SPLIT_PRIORITY[candidate.split] > _SPLIT_PRIORITY[existing.split]:
                        selected_by_hash[img_hash] = candidate
                else:
                    selected_by_hash[img_hash] = candidate

    split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for split_name in ("train", "val", "test"):
        (output_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split_name / "labels").mkdir(parents=True, exist_ok=True)

    for sample in selected_by_hash.values():
        split_counts[sample.split] += 1
        stem = (
            f"{sample.dataset_name}_{sample.split}_{sample.image_path.stem}_{sample.image_hash[:8]}"
        )
        dst_img = output_dir / sample.split / "images" / f"{stem}{sample.image_path.suffix.lower()}"
        dst_lbl = output_dir / sample.split / "labels" / f"{stem}.txt"

        shutil.copy2(sample.image_path, dst_img)
        dst_lbl.write_text("\n".join(sample.normalized_label_lines) + "\n", encoding="utf-8")

    data_yaml_path = output_dir / "data.yaml"
    yaml_payload: dict[str, object] = {
        "path": str(output_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "nc": 1,
        "names": ["card"],
    }
    if split_counts["test"] > 0:
        yaml_payload["test"] = "test/images"

    data_yaml_path.write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    stats = DatasetPrepareStats(
        total_scanned=total_scanned,
        corrupted_images=corrupted_images,
        invalid_labels=invalid_labels,
        duplicates_removed=duplicates_removed,
        train_count=split_counts["train"],
        val_count=split_counts["val"],
        test_count=split_counts["test"],
        data_yaml_path=data_yaml_path,
    )
    logger.info("Датасет подготовлен: %s", stats)
    return stats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Объединение и валидация полигональных датасетов карт для YOLOv11s-seg."
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Список имен подкаталогов датасетов внутри --raw-root",
    )
    parser.add_argument(
        "--no-clean", action="store_true", help="Не очищать output-dir перед записью"
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    stats = prepare_segmentation_dataset(
        raw_root=args.raw_root,
        output_dir=args.output_dir,
        datasets=args.datasets,
        clean_output=not args.no_clean,
    )
    print(
        f"Prepared segmentation dataset at {stats.data_yaml_path}: "
        f"scanned={stats.total_scanned}, train={stats.train_count}, "
        f"val={stats.val_count}, test={stats.test_count}, "
        f"duplicates_removed={stats.duplicates_removed}, "
        f"corrupted_images={stats.corrupted_images}, invalid_labels={stats.invalid_labels}"
    )


if __name__ == "__main__":
    main()
