"""Подготовка кроп-ориентированного датасета дефектов для YOLOv11m (nc=8)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import shutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from backend.app.inference import DEFECT_CLASS_ORDER, OnnxCardSegmenter, SegmentationOutput
from backend.app.model_registry import ModelRegistry, ModelStage
from ml.geometry.crops import (
    DEFAULT_EDGE_SEGMENT_LENGTH,
    DEFAULT_SURFACE_OVERLAP,
    CropRegion,
    generate_all_crops,
    normalized_bbox_to_crop_pixel,
)
from ml.geometry.homography import (
    CANONICAL_HEIGHT,
    CANONICAL_SIZE,
    CANONICAL_WIDTH,
    GeometryError,
    project_bbox_to_normalized,
    rectify_card,
)
from shared.contracts import NormalizedBBox

logger = logging.getLogger(__name__)

DEFAULT_RAW_ROOT = Path("data/raw/roboflow")
DEFAULT_OUTPUT_DIR = Path("data/processed/defects_yolo")
DEFAULT_DATASETS: tuple[str, ...] = (
    "group-6-major-project_card-grader",
    "iapregrading_cardchecker",
)
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

DEFECT_CLASS_NAMES: tuple[str, ...] = tuple(dt.value for dt in DEFECT_CLASS_ORDER)
DEFECT_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(DEFECT_CLASS_NAMES)}
ACTIVE_V01_CLASSES: tuple[str, ...] = ("corner_wear", "edge_wear", "scratch")

_FALLBACK_SOURCE_NAMES: tuple[str, ...] = ("Card", "Corner Wear", "Edge Wear", "Scratch")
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


class CardSegmenterLike(Protocol):
    """Минимальный интерфейс сегментатора карты для подготовки кроп-датасета."""

    def segment(self, image: NDArray[np.uint8]) -> SegmentationOutput: ...


@dataclass(frozen=True, slots=True)
class SourceDefectBox:
    """Нормализованный bbox дефекта в системе исходного изображения."""

    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class CandidateDefectSample:
    """Один уникальный валидированный образец карты после SHA-256 дедупликации."""

    dataset_name: str
    split: str
    image_path: Path
    image_hash: str
    boxes: tuple[SourceDefectBox, ...]


@dataclass(frozen=True, slots=True)
class DefectsPrepareStats:
    """Сводная статистика подготовки кроп-датасета дефектов."""

    total_scanned: int
    corrupted_images: int
    invalid_labels: int
    no_defect_images_skipped: int
    duplicates_removed: int
    rectification_fallbacks: int
    unique_images: dict[str, int]
    positive_crops: dict[str, int]
    negative_crops: dict[str, int]
    total_crops: dict[str, int]
    class_box_counts: dict[str, int]
    active_classes: tuple[str, ...]
    data_yaml_path: Path
    summary_json_path: Path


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


def _normalize_class_name(raw_name: str) -> str:
    return raw_name.strip().lower().replace("-", "_").replace(" ", "_")


def load_source_class_mapping(dataset_dir: Path) -> dict[int, int]:
    """Строит маппинг исходных ID классов в 8-классовую схему `DEFECT_CLASS_ORDER`.

    Класс `Card` (и прочие неизвестные классы) отбрасываются.
    """
    data_yaml = dataset_dir / "data.yaml"
    names: list[str] = list(_FALLBACK_SOURCE_NAMES)
    if data_yaml.is_file():
        payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        raw_names = payload.get("names") if isinstance(payload, dict) else None
        if isinstance(raw_names, list) and raw_names:
            names = [str(item) for item in raw_names]
        elif isinstance(raw_names, dict) and raw_names:
            max_idx = max(int(k) for k in raw_names)
            names = [
                str(raw_names.get(idx, raw_names.get(str(idx), ""))) for idx in range(max_idx + 1)
            ]

    mapping: dict[int, int] = {}
    for src_idx, raw_name in enumerate(names):
        norm_name = _normalize_class_name(raw_name)
        if norm_name == "card":
            continue
        target_id = DEFECT_NAME_TO_ID.get(norm_name)
        if target_id is not None:
            mapping[src_idx] = target_id
    return mapping


def parse_and_remap_defect_label(
    label_path: Path,
    class_mapping: dict[int, int],
) -> tuple[SourceDefectBox, ...] | None:
    """Читает YOLO-разметку (bbox или полигон), фильтрует `Card` и перемаппивает классы.

    Возвращает `None`, если файл отсутствует/нечитаем, и пустой кортеж, если валидных
    дефектов (после исключения `Card`) не найдено.
    """
    if not label_path.is_file():
        return None
    try:
        raw_text = label_path.read_text(encoding="utf-8")
    except OSError:
        return None

    parsed_boxes: list[SourceDefectBox] = []
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 5:
            continue
        try:
            src_cls = int(float(parts[0]))
        except ValueError:
            continue

        target_cls = class_mapping.get(src_cls)
        if target_cls is None:
            continue

        try:
            coords = [float(token) for token in parts[1:]]
        except ValueError:
            continue
        if any(not math.isfinite(val) for val in coords):
            continue

        if len(coords) == 4:
            cx, cy, bw, bh = coords
            if bw <= 0.0 or bh <= 0.0:
                continue
            x1, y1, x2, y2 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs = coords[0::2]
            ys = coords[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        else:
            continue

        if x2 < -0.05 or y2 < -0.05 or x1 > 1.05 or y1 > 1.05:
            continue

        cx1 = min(1.0, max(0.0, x1))
        cy1 = min(1.0, max(0.0, y1))
        cx2 = min(1.0, max(0.0, x2))
        cy2 = min(1.0, max(0.0, y2))
        if (cx2 - cx1) < 1e-4 or (cy2 - cy1) < 1e-4:
            continue

        parsed_boxes.append(SourceDefectBox(class_id=target_cls, x1=cx1, y1=cy1, x2=cx2, y2=cy2))

    return tuple(parsed_boxes)


def _find_label_for_image(images_dir: Path, labels_dir: Path, image_path: Path) -> Path:
    rel = image_path.relative_to(images_dir)
    return labels_dir / rel.with_suffix(".txt")


def collect_deduplicated_samples(
    raw_root: Path,
    datasets: Sequence[str],
) -> tuple[list[CandidateDefectSample], int, int, int, int, int]:
    """Сканирует исходные наборы, дедуплицирует по SHA-256 с приоритетом `test > val > train`."""
    total_scanned = 0
    corrupted_images = 0
    invalid_labels = 0
    no_defect_images_skipped = 0
    duplicates_removed = 0
    selected_by_hash: dict[str, CandidateDefectSample] = {}

    for dataset_name in datasets:
        ds_dir = raw_root / dataset_name
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"Директория датасета не найдена: {ds_dir}")
        class_mapping = load_source_class_mapping(ds_dir)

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
                boxes = parse_and_remap_defect_label(label_path, class_mapping)
                if boxes is None:
                    invalid_labels += 1
                    continue
                if not boxes:
                    no_defect_images_skipped += 1
                    continue

                img_hash = compute_file_sha256(img_path)
                candidate = CandidateDefectSample(
                    dataset_name=dataset_name,
                    split=target_split,
                    image_path=img_path,
                    image_hash=img_hash,
                    boxes=boxes,
                )

                existing = selected_by_hash.get(img_hash)
                if existing is not None:
                    duplicates_removed += 1
                    if _SPLIT_PRIORITY[candidate.split] > _SPLIT_PRIORITY[existing.split]:
                        selected_by_hash[img_hash] = candidate
                else:
                    selected_by_hash[img_hash] = candidate

    samples = sorted(
        selected_by_hash.values(),
        key=lambda s: (_SPLIT_PRIORITY[s.split], s.dataset_name, s.image_path.name, s.image_hash),
    )
    validate_no_split_leakage(samples)
    return (
        samples,
        total_scanned,
        corrupted_images,
        invalid_labels,
        no_defect_images_skipped,
        duplicates_removed,
    )


def validate_no_split_leakage(samples: Sequence[CandidateDefectSample]) -> None:
    """Проверяет, что ни один SHA-256 хеш изображения не встречается в двух разных сплитах."""
    seen: dict[str, str] = {}
    for sample in samples:
        prev = seen.get(sample.image_hash)
        if prev is not None and prev != sample.split:
            raise ValueError(
                f"Обнаружена утечка данных: hash={sample.image_hash} "
                f"в сплитах {prev} и {sample.split}"
            )
        seen[sample.image_hash] = sample.split


def resolve_production_segmenter(seg_model_path: Path | None = None) -> CardSegmenterLike:
    """Загружает продакшн `OnnxCardSegmenter` из переданного пути или `ModelRegistry`."""
    if seg_model_path is not None:
        if not seg_model_path.is_file():
            raise FileNotFoundError(f"Модель сегментации не найдена: {seg_model_path}")
        return OnnxCardSegmenter(seg_model_path)

    bundle = ModelRegistry().load_active_bundle(allow_fallback_on_error=False)
    resolved_path = bundle.get_path(ModelStage.SEGMENTATION)
    if resolved_path is None or not resolved_path.is_file():
        raise FileNotFoundError(
            "Не удалось получить продакшн-модель сегментации (segmentation) из ModelRegistry/B2."
        )
    logger.info("Используется продакшн-сегментатор: %s (%s)", bundle.bundle_version, resolved_path)
    return OnnxCardSegmenter(resolved_path)


def _rectify_sample_or_fallback(
    image_bgr: NDArray[np.uint8],
    segmenter: CardSegmenterLike,
) -> tuple[NDArray[np.uint8], NDArray[np.float64], bool]:
    """Выпрямляет фото через `OnnxCardSegmenter` + `rectify_card` (с resize-фоллбеком)."""
    img_h, img_w = image_bgr.shape[:2]
    try:
        seg_out = segmenter.segment(image_bgr)
        rect = rectify_card(
            image_bgr,
            card_mask=seg_out.card_mask,
            inner_mask=seg_out.inner_mask,
        )
        return rect.warped_image, rect.homography_matrix, False
    except GeometryError as exc:
        logger.warning("Фоллбек выпрямления кадра (%dx%d): %s", img_w, img_h, exc)
        sx = float(CANONICAL_WIDTH) / float(max(1, img_w))
        sy = float(CANONICAL_HEIGHT) / float(max(1, img_h))
        homography = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        resized = cv2.resize(
            image_bgr,
            (CANONICAL_WIDTH, CANONICAL_HEIGHT),
            interpolation=cv2.INTER_CUBIC,
        )
        return np.asarray(resized, dtype=np.uint8), homography, True


def _project_source_boxes_to_canonical(
    boxes: Sequence[SourceDefectBox],
    homography_matrix: NDArray[np.float64],
    image_width: int,
    image_height: int,
) -> list[tuple[int, NormalizedBBox]]:
    """Переносит исходные bbox дефектов в `NormalizedBBox` канонического скана 1500x2100."""
    projected: list[tuple[int, NormalizedBBox]] = []
    for box in boxes:
        x1_px = box.x1 * float(image_width)
        y1_px = box.y1 * float(image_height)
        x2_px = box.x2 * float(image_width)
        y2_px = box.y2 * float(image_height)
        if x2_px <= x1_px or y2_px <= y1_px:
            continue
        try:
            norm_bbox = project_bbox_to_normalized(
                (x1_px, y1_px, x2_px, y2_px),
                homography_matrix,
                output_size=CANONICAL_SIZE,
                clip=True,
            )
        except GeometryError:
            continue
        projected.append((box.class_id, norm_bbox))
    return projected


def project_canonical_defects_to_crop(
    crop: CropRegion,
    canonical_defects: Sequence[tuple[int, NormalizedBBox]],
    *,
    min_visibility: float = 0.25,
    min_box_px: float = 4.0,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Проецирует канонические дефекты в YOLO-разметку конкретного кропа."""
    lines: list[str] = []
    class_ids: list[int] = []
    crop_w = float(crop.width)
    crop_h = float(crop.height)

    for class_id, global_bbox in canonical_defects:
        local_px = normalized_bbox_to_crop_pixel(crop, global_bbox, canonical_size=CANONICAL_SIZE)
        if local_px is None:
            continue

        lx1, ly1, lx2, ly2 = local_px
        lw = lx2 - lx1
        lh = ly2 - ly1
        if lw < min_box_px or lh < min_box_px:
            continue

        global_w_px = (global_bbox.x2 - global_bbox.x1) * float(CANONICAL_WIDTH)
        global_h_px = (global_bbox.y2 - global_bbox.y1) * float(CANONICAL_HEIGHT)
        global_area = max(1e-6, global_w_px * global_h_px)
        visibility = (lw * lh) / global_area
        if visibility < min_visibility:
            continue

        cx = min(1.0, max(0.0, ((lx1 + lx2) * 0.5) / crop_w))
        cy = min(1.0, max(0.0, ((ly1 + ly2) * 0.5) / crop_h))
        nw = min(1.0, max(1e-5, lw / crop_w))
        nh = min(1.0, max(1e-5, lh / crop_h))
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        class_ids.append(class_id)

    return tuple(lines), tuple(class_ids)


def _prune_negative_crops(
    neg_stems: list[str],
    positive_count: int,
    *,
    images_dir: Path,
    labels_dir: Path,
    negative_ratio: float,
    rng: random.Random,
) -> int:
    """Оставляет контролируемую долю негативных кропов (~20-30%), удаляя лишние с диска."""
    if not neg_stems:
        return 0
    if negative_ratio <= 0.0:
        keep_set: set[str] = set()
    elif positive_count == 0:
        keep_set = set(neg_stems)
    else:
        target_neg = int(round(positive_count * negative_ratio / max(1e-6, 1.0 - negative_ratio)))
        target_neg = min(len(neg_stems), max(1, target_neg))
        keep_set = set(rng.sample(neg_stems, k=target_neg))

    for stem in neg_stems:
        if stem not in keep_set:
            (images_dir / f"{stem}.jpg").unlink(missing_ok=True)
            (labels_dir / f"{stem}.txt").unlink(missing_ok=True)
    return len(keep_set)


def prepare_defects_dataset(
    raw_root: Path = DEFAULT_RAW_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    *,
    seg_model_path: Path | None = None,
    segmenter: CardSegmenterLike | None = None,
    negative_ratio: float = 0.25,
    min_visibility: float = 0.25,
    min_box_px: float = 4.0,
    edge_segment_length: int | None = DEFAULT_EDGE_SEGMENT_LENGTH,
    edge_segment_overlap: float = DEFAULT_SURFACE_OVERLAP,
    seed: int = 42,
    clean_output: bool = True,
) -> DefectsPrepareStats:
    """Готовит кроп-датасет дефектов в `output_dir` через `seg-yolo11s` + `crops.py`."""
    if not (0.0 <= negative_ratio < 1.0):
        raise ValueError(f"negative_ratio должен быть в [0.0, 1.0), получено: {negative_ratio}")

    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)

    (
        samples,
        total_scanned,
        corrupted_images,
        invalid_labels,
        no_defect_images_skipped,
        duplicates_removed,
    ) = collect_deduplicated_samples(raw_root, datasets)

    active_segmenter = segmenter or resolve_production_segmenter(seg_model_path)
    rng = random.Random(seed)

    for split_name in ("train", "val", "test"):
        (output_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split_name / "labels").mkdir(parents=True, exist_ok=True)

    pos_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    neg_stems_by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    unique_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    class_counter: Counter[int] = Counter()
    rectification_fallbacks = 0

    for idx, sample in enumerate(samples, start=1):
        img_bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            corrupted_images += 1
            continue

        img_h, img_w = img_bgr.shape[:2]
        warped_bgr, homography_mat, used_fallback = _rectify_sample_or_fallback(
            img_bgr, active_segmenter
        )
        if used_fallback:
            rectification_fallbacks += 1

        canonical_defects = _project_source_boxes_to_canonical(
            sample.boxes, homography_mat, img_w, img_h
        )
        if not canonical_defects:
            no_defect_images_skipped += 1
            continue

        unique_counts[sample.split] += 1
        bundle = generate_all_crops(
            warped_bgr,
            edge_segment_length=edge_segment_length,
            edge_segment_overlap=edge_segment_overlap,
        )
        base_stem = (
            f"{sample.dataset_name}_{sample.split}_{sample.image_path.stem}_{sample.image_hash[:8]}"
        )
        images_dir = output_dir / sample.split / "images"
        labels_dir = output_dir / sample.split / "labels"

        for crop in bundle.all_crops:
            label_lines, class_ids = project_canonical_defects_to_crop(
                crop,
                canonical_defects,
                min_visibility=min_visibility,
                min_box_px=min_box_px,
            )
            stem = f"{base_stem}_{crop.name}"
            img_out = images_dir / f"{stem}.jpg"
            lbl_out = labels_dir / f"{stem}.txt"

            if label_lines:
                cv2.imwrite(str(img_out), crop.image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                lbl_out.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
                pos_counts[sample.split] += 1
                class_counter.update(class_ids)
            elif negative_ratio > 0.0:
                cv2.imwrite(str(img_out), crop.image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                lbl_out.write_text("", encoding="utf-8")
                neg_stems_by_split[sample.split].append(stem)

        if idx % 200 == 0:
            logger.info("Обработано уникальных карт: %d / %d", idx, len(samples))

    neg_counts: dict[str, int] = {}
    total_counts: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        kept_neg = _prune_negative_crops(
            neg_stems_by_split[split_name],
            pos_counts[split_name],
            images_dir=output_dir / split_name / "images",
            labels_dir=output_dir / split_name / "labels",
            negative_ratio=negative_ratio,
            rng=rng,
        )
        neg_counts[split_name] = kept_neg
        total_counts[split_name] = pos_counts[split_name] + kept_neg

    data_yaml_path = output_dir / "data.yaml"
    yaml_payload: dict[str, Any] = {
        "path": str(output_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "nc": len(DEFECT_CLASS_NAMES),
        "names": list(DEFECT_CLASS_NAMES),
    }
    if total_counts["test"] > 0:
        yaml_payload["test"] = "test/images"

    data_yaml_path.write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    class_box_counts = {
        name: int(class_counter.get(idx, 0)) for idx, name in enumerate(DEFECT_CLASS_NAMES)
    }
    active_classes = tuple(name for name in DEFECT_CLASS_NAMES if class_box_counts.get(name, 0) > 0)

    summary_json_path = output_dir / "dataset_summary.json"
    summary_payload = {
        "datasets": list(datasets),
        "total_scanned": total_scanned,
        "corrupted_images": corrupted_images,
        "invalid_labels": invalid_labels,
        "no_defect_images_skipped": no_defect_images_skipped,
        "duplicates_removed": duplicates_removed,
        "rectification_fallbacks": rectification_fallbacks,
        "unique_images": unique_counts,
        "positive_crops": pos_counts,
        "negative_crops": neg_counts,
        "total_crops": total_counts,
        "negative_ratio_target": negative_ratio,
        "edge_segment_length": edge_segment_length,
        "edge_segment_overlap": edge_segment_overlap,
        "class_schema_nc": len(DEFECT_CLASS_NAMES),
        "class_schema_names": list(DEFECT_CLASS_NAMES),
        "active_classes_v01": list(active_classes),
        "expected_active_classes_v01": list(ACTIVE_V01_CLASSES),
        "class_box_counts": class_box_counts,
    }
    summary_json_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    stats = DefectsPrepareStats(
        total_scanned=total_scanned,
        corrupted_images=corrupted_images,
        invalid_labels=invalid_labels,
        no_defect_images_skipped=no_defect_images_skipped,
        duplicates_removed=duplicates_removed,
        rectification_fallbacks=rectification_fallbacks,
        unique_images=unique_counts,
        positive_crops=pos_counts,
        negative_crops=neg_counts,
        total_crops=total_counts,
        class_box_counts=class_box_counts,
        active_classes=active_classes,
        data_yaml_path=data_yaml_path,
        summary_json_path=summary_json_path,
    )
    logger.info("Кроп-датасет дефектов подготовлен: %s", stats)
    return stats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Подготовка кроп-ориентированного датасета дефектов для YOLOv11m."
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--seg-model", type=Path, default=None)
    parser.add_argument("--negative-ratio", type=float, default=0.25)
    parser.add_argument("--min-visibility", type=float, default=0.25)
    parser.add_argument("--min-box-px", type=float, default=4.0)
    parser.add_argument("--edge-segment-length", type=int, default=DEFAULT_EDGE_SEGMENT_LENGTH)
    parser.add_argument("--edge-segment-overlap", type=float, default=DEFAULT_SURFACE_OVERLAP)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-clean", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    edge_seg_len = args.edge_segment_length if args.edge_segment_length > 0 else None
    stats = prepare_defects_dataset(
        raw_root=args.raw_root,
        output_dir=args.output_dir,
        datasets=args.datasets,
        seg_model_path=args.seg_model,
        negative_ratio=args.negative_ratio,
        min_visibility=args.min_visibility,
        min_box_px=args.min_box_px,
        edge_segment_length=edge_seg_len,
        edge_segment_overlap=args.edge_segment_overlap,
        seed=args.seed,
        clean_output=not args.no_clean,
    )
    print(
        f"Prepared defects dataset at {stats.data_yaml_path}: "
        f"scanned={stats.total_scanned}, unique={stats.unique_images}, "
        f"crops={stats.total_crops}, active_classes={list(stats.active_classes)}, "
        f"duplicates_removed={stats.duplicates_removed}, "
        f"rectification_fallbacks={stats.rectification_fallbacks}"
    )


if __name__ == "__main__":
    main()
