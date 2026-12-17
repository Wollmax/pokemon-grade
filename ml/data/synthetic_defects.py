"""CLI-скрипт генерации синтетических дефектов карт с YOLO-разметкой."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from shared.contracts import DefectType

DEFAULT_OUTPUT_DIR = Path("data/processed/synthetic_defects")
DEFAULT_CLASS_NAMES: tuple[str, ...] = (
    "whitening",
    "corner_wear",
    "edge_wear",
    "scratch",
    "print_line",
    "dent",
    "crease",
    "stain",
)
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
MIN_IMAGE_SIDE: int = 64
JPEG_QUALITY: int = 95

DEFECT_CLASS_NAMES: tuple[str, ...] = tuple(dt.value for dt in DefectType)
DEFECT_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(DEFECT_CLASS_NAMES)}


@dataclass(frozen=True, slots=True)
class SyntheticDefect:
    """Один нанесенный дефект и его рамка в пикселях кропа."""

    class_id: int
    x1: int  # включительно
    y1: int  # включительно
    x2: int  # эксклюзивно
    y2: int  # эксклюзивно


@dataclass(frozen=True, slots=True)
class SyntheticReport:
    """Сводная статистика генерации."""

    total: int  # файлов изображений найдено во входной папке
    generated: int  # синтетических картинок записано
    failed: int  # исходников не обработано
    boxes_by_class: dict[str, int]  # число рамок по каждому классу из class_names


def read_image_bgr(path: str | Path) -> NDArray[np.uint8]:
    """Читает изображение в BGR, корректно работая с кириллическими путями."""
    file_path = Path(path)
    data = file_path.read_bytes()
    if not data:
        raise ValueError(f"не удалось прочитать изображение: {file_path}")

    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"не удалось прочитать изображение: {file_path}")
    return np.asarray(image, dtype=np.uint8)


def bbox_to_yolo_line(class_id: int, box: SyntheticDefect, width: int, height: int) -> str:
    """Преобразует рамку в пикселях в строку YOLO-разметки."""
    cx = (box.x1 + box.x2) / 2.0 / width
    cy = (box.y1 + box.y2) / 2.0 / height
    w = (box.x2 - box.x1) / width
    h = (box.y2 - box.y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _make_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    pad: int = 2,
) -> tuple[int, int, int, int]:
    """Расширяет рамку на pad px и обрезает по границам изображения."""
    bx1 = max(0, int(math.floor(x1)) - pad)
    by1 = max(0, int(math.floor(y1)) - pad)
    bx2 = min(width, int(math.ceil(x2)) + pad)
    by2 = min(height, int(math.ceil(y2)) + pad)
    bx1 = min(bx1, width - 1)
    by1 = min(by1, height - 1)
    bx2 = max(bx2, bx1 + 1)
    by2 = max(by2, by1 + 1)
    return bx1, by1, bx2, by2


def _blend_whitening(
    image_bgr: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Смешивает пиксели изображения с цветом по маске."""
    img_f = image_bgr.astype(np.float32)
    color_f = np.asarray(color, dtype=np.float32)
    mask_f = (mask.astype(np.float32) / 255.0) * np.float32(alpha)
    blended = img_f + (color_f - img_f) * mask_f[..., None]
    image_bgr[...] = np.clip(blended, 0.0, 255.0).astype(np.uint8)


def draw_whitening(image_bgr: NDArray[np.uint8], rng: np.random.Generator) -> SyntheticDefect:
    """Наносит побеление печати из нескольких перекрывающихся эллипсов."""
    height, width = image_bgr.shape[:2]
    center_x = int(rng.integers(0, width))
    center_y = int(rng.integers(0, height))
    ellipse_count = int(rng.integers(2, 4))

    mask = np.zeros((height, width), dtype=np.uint8)
    min_x = float(width)
    min_y = float(height)
    max_x = 0.0
    max_y = 0.0

    for _ in range(ellipse_count):
        rx = int(rng.integers(8, 31))
        ry = int(rng.integers(6, 25))
        angle = float(rng.uniform(0.0, 180.0))
        offset_x = int(rng.integers(-6, 7))
        offset_y = int(rng.integers(-6, 7))
        ell_x = center_x + offset_x
        ell_y = center_y + offset_y
        cv2.ellipse(
            mask,
            (ell_x, ell_y),
            (rx, ry),
            angle,
            0.0,
            360.0,
            255,
            -1,
        )

        rad = math.radians(angle)
        ext_x = math.sqrt((rx * math.cos(rad)) ** 2 + (ry * math.sin(rad)) ** 2)
        ext_y = math.sqrt((rx * math.sin(rad)) ** 2 + (ry * math.cos(rad)) ** 2)
        min_x = min(min_x, ell_x - ext_x)
        max_x = max(max_x, ell_x + ext_x)
        min_y = min(min_y, ell_y - ext_y)
        max_y = max(max_y, ell_y + ext_y)

    blurred = cv2.GaussianBlur(mask, (0, 0), 3.0)
    alpha = float(rng.uniform(0.55, 0.9))
    _blend_whitening(image_bgr, blurred, (250, 250, 250), alpha)

    x1, y1, x2, y2 = _make_bbox(min_x, min_y, max_x, max_y, width, height)
    return SyntheticDefect(DEFECT_NAME_TO_ID["whitening"], x1, y1, x2, y2)


def draw_corner_wear(image_bgr: NDArray[np.uint8], rng: np.random.Generator) -> SyntheticDefect:
    """Наносит износ одного из четырех углов изображения."""
    height, width = image_bgr.shape[:2]
    corner = int(rng.integers(0, 4))
    a = min(int(rng.integers(12, 49)), width)
    b = min(int(rng.integers(12, 49)), height)

    mask = np.zeros((height, width), dtype=np.uint8)
    if corner == 0:
        center = (0, 0)
        raw = (0.0, 0.0, float(a), float(b))
    elif corner == 1:
        center = (width - 1, 0)
        raw = (float(width - a), 0.0, float(width), float(b))
    elif corner == 2:
        center = (0, height - 1)
        raw = (0.0, float(height - b), float(a), float(height))
    else:
        center = (width - 1, height - 1)
        raw = (float(width - a), float(height - b), float(width), float(height))

    cv2.ellipse(mask, center, (a, b), 0.0, 0.0, 360.0, 255, -1)
    blurred = cv2.GaussianBlur(mask, (0, 0), 2.0)
    alpha = float(rng.uniform(0.6, 0.95))
    _blend_whitening(image_bgr, blurred, (250, 250, 250), alpha)

    x1, y1, x2, y2 = _make_bbox(*raw, width, height)
    return SyntheticDefect(DEFECT_NAME_TO_ID["corner_wear"], x1, y1, x2, y2)


def draw_edge_wear(image_bgr: NDArray[np.uint8], rng: np.random.Generator) -> SyntheticDefect:
    """Наносит износ вдоль одной из четырех сторон изображения."""
    height, width = image_bgr.shape[:2]
    side = int(rng.integers(0, 4))
    mask = np.zeros((height, width), dtype=np.uint8)

    if side in (0, 1):
        length = min(int(rng.integers(30, 181)), width)
        depth = min(int(rng.integers(3, 15)), height)
        x_start = int(rng.integers(0, width - length + 1))
        if side == 0:
            y_start = 0
        else:
            y_start = height - depth
        raw = (
            float(x_start),
            float(y_start),
            float(x_start + length),
            float(y_start + depth),
        )
    else:
        length = min(int(rng.integers(30, 181)), height)
        depth = min(int(rng.integers(3, 15)), width)
        y_start = int(rng.integers(0, height - length + 1))
        if side == 2:
            x_start = 0
        else:
            x_start = width - depth
        raw = (
            float(x_start),
            float(y_start),
            float(x_start + depth),
            float(y_start + length),
        )

    x1_raw, y1_raw, x2_raw, y2_raw = raw
    cv2.rectangle(
        mask,
        (int(x1_raw), int(y1_raw)),
        (int(x2_raw) - 1, int(y2_raw) - 1),
        255,
        -1,
    )
    blurred = cv2.GaussianBlur(mask, (0, 0), 1.5)
    alpha = float(rng.uniform(0.6, 0.95))
    _blend_whitening(image_bgr, blurred, (250, 250, 250), alpha)

    x1, y1, x2, y2 = _make_bbox(*raw, width, height)
    return SyntheticDefect(DEFECT_NAME_TO_ID["edge_wear"], x1, y1, x2, y2)


def draw_scratch(image_bgr: NDArray[np.uint8], rng: np.random.Generator) -> SyntheticDefect:
    """Наносит царапину в виде квадратичной кривой Безье."""
    height, width = image_bgr.shape[:2]
    p0_x = float(rng.uniform(0.0, float(width - 1)))
    p0_y = float(rng.uniform(0.0, float(height - 1)))
    length = float(rng.uniform(40.0, 260.0))
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    p2_x = p0_x + length * math.cos(angle)
    p2_y = p0_y + length * math.sin(angle)

    mid_x = (p0_x + p2_x) / 2.0
    mid_y = (p0_y + p2_y) / 2.0
    offset = float(rng.uniform(-15.0, 15.0))
    p1_x = mid_x - offset * math.sin(angle)
    p1_y = mid_y + offset * math.cos(angle)

    t = np.linspace(0.0, 1.0, 16)
    one_minus_t = 1.0 - t
    xs = one_minus_t**2 * p0_x + 2.0 * one_minus_t * t * p1_x + t**2 * p2_x
    ys = one_minus_t**2 * p0_y + 2.0 * one_minus_t * t * p1_y + t**2 * p2_y
    xs = np.clip(xs, 0.0, float(width - 1))
    ys = np.clip(ys, 0.0, float(height - 1))

    thickness = int(rng.integers(1, 4))
    points = np.round(np.stack([xs, ys], axis=1)).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.polylines(mask, [points.reshape(-1, 1, 2)], False, 255, thickness)
    alpha = float(rng.uniform(0.45, 0.85))
    _blend_whitening(image_bgr, mask, (230, 230, 230), alpha)

    half = thickness / 2.0
    raw = (
        float(xs.min()) - half,
        float(ys.min()) - half,
        float(xs.max()) + half,
        float(ys.max()) + half,
    )
    x1, y1, x2, y2 = _make_bbox(*raw, width, height)
    return SyntheticDefect(DEFECT_NAME_TO_ID["scratch"], x1, y1, x2, y2)


def draw_dent(image_bgr: NDArray[np.uint8], rng: np.random.Generator) -> SyntheticDefect:
    """Наносит вмятину с горизонтальным затенением."""
    height, width = image_bgr.shape[:2]
    a = min(int(rng.integers(10, 41)), width // 2)
    b = min(int(rng.integers(8, 31)), height // 2)
    a = max(a, 1)
    b = max(b, 1)
    center_x = int(rng.integers(a, width - a + 1))
    center_y = int(rng.integers(b, height - b + 1))

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(mask, (center_x, center_y), (a, b), 0.0, 0.0, 360.0, 255, -1)
    blurred = cv2.GaussianBlur(mask, (0, 0), 2.0)
    mask_f = blurred.astype(np.float32) / 255.0
    strength = float(rng.uniform(0.08, 0.2))

    columns = np.arange(width, dtype=np.float32)[None, :]
    dx = np.clip((columns - np.float32(center_x)) / np.float32(a), -1.0, 1.0)
    img_f = image_bgr.astype(np.float32)
    shaded = img_f * (1.0 + strength * dx * mask_f)[..., None]
    image_bgr[...] = np.clip(shaded, 0.0, 255.0).astype(np.uint8)

    raw = (
        float(center_x - a),
        float(center_y - b),
        float(center_x + a),
        float(center_y + b),
    )
    x1, y1, x2, y2 = _make_bbox(*raw, width, height)
    return SyntheticDefect(DEFECT_NAME_TO_ID["dent"], x1, y1, x2, y2)


def draw_print_line(image_bgr: NDArray[np.uint8], rng: np.random.Generator) -> SyntheticDefect:
    """Наносит тонкую линию печати/валика с малым наклоном."""
    height, width = image_bgr.shape[:2]
    start_x = float(rng.uniform(0.0, float(width - 1)))
    start_y = float(rng.uniform(0.0, float(height - 1)))
    length = float(rng.uniform(30.0, 180.0))
    angle = float(rng.uniform(-math.radians(8.0), math.radians(8.0)))
    end_x = min(max(start_x + length * math.cos(angle), 0.0), float(width - 1))
    end_y = min(max(start_y + length * math.sin(angle), 0.0), float(height - 1))

    thickness = int(rng.integers(1, 4))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.line(
        mask,
        (int(round(start_x)), int(round(start_y))),
        (int(round(end_x)), int(round(end_y))),
        255,
        thickness,
    )

    if int(rng.integers(0, 2)) == 0:
        color = (240, 240, 240)
    else:
        color = (40, 40, 40)
    alpha = float(rng.uniform(0.45, 0.8))
    _blend_whitening(image_bgr, mask, color, alpha)

    half = thickness / 2.0
    raw = (
        min(start_x, end_x) - half,
        min(start_y, end_y) - half,
        max(start_x, end_x) + half,
        max(start_y, end_y) + half,
    )
    x1, y1, x2, y2 = _make_bbox(*raw, width, height)
    return SyntheticDefect(DEFECT_NAME_TO_ID["print_line"], x1, y1, x2, y2)


def draw_crease(image_bgr: NDArray[np.uint8], rng: np.random.Generator) -> SyntheticDefect:
    """Наносит тонкий залом/складку под случайным углом с легким размытием."""
    height, width = image_bgr.shape[:2]
    start_x = float(rng.uniform(0.0, float(width - 1)))
    start_y = float(rng.uniform(0.0, float(height - 1)))
    length = float(rng.uniform(40.0, 220.0))
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    end_x = min(max(start_x + length * math.cos(angle), 0.0), float(width - 1))
    end_y = min(max(start_y + length * math.sin(angle), 0.0), float(height - 1))

    thickness = int(rng.integers(1, 4))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.line(
        mask,
        (int(round(start_x)), int(round(start_y))),
        (int(round(end_x)), int(round(end_y))),
        255,
        thickness,
    )
    blurred = cv2.GaussianBlur(mask, (0, 0), 1.2)

    if int(rng.integers(0, 2)) == 0:
        color = (50, 50, 50)
    else:
        color = (230, 230, 230)
    alpha = float(rng.uniform(0.35, 0.75))
    _blend_whitening(image_bgr, blurred, color, alpha)

    half = thickness / 2.0
    raw = (
        min(start_x, end_x) - half,
        min(start_y, end_y) - half,
        max(start_x, end_x) + half,
        max(start_y, end_y) + half,
    )
    x1, y1, x2, y2 = _make_bbox(*raw, width, height)
    return SyntheticDefect(DEFECT_NAME_TO_ID["crease"], x1, y1, x2, y2)


def draw_stain(image_bgr: NDArray[np.uint8], rng: np.random.Generator) -> SyntheticDefect:
    """Наносит желтовато-коричневое пятно из нескольких перекрывающихся эллипсов."""
    height, width = image_bgr.shape[:2]
    center_x = int(rng.integers(0, width))
    center_y = int(rng.integers(0, height))
    ellipse_count = int(rng.integers(2, 5))

    mask = np.zeros((height, width), dtype=np.uint8)
    min_x = float(width)
    min_y = float(height)
    max_x = 0.0
    max_y = 0.0

    for _ in range(ellipse_count):
        rx = int(rng.integers(8, 36))
        ry = int(rng.integers(8, 36))
        angle = float(rng.uniform(0.0, 180.0))
        offset_x = int(rng.integers(-10, 11))
        offset_y = int(rng.integers(-10, 11))
        ell_x = center_x + offset_x
        ell_y = center_y + offset_y
        cv2.ellipse(
            mask,
            (ell_x, ell_y),
            (rx, ry),
            angle,
            0.0,
            360.0,
            255,
            -1,
        )

        rad = math.radians(angle)
        ext_x = math.sqrt((rx * math.cos(rad)) ** 2 + (ry * math.sin(rad)) ** 2)
        ext_y = math.sqrt((rx * math.sin(rad)) ** 2 + (ry * math.cos(rad)) ** 2)
        min_x = min(min_x, ell_x - ext_x)
        max_x = max(max_x, ell_x + ext_x)
        min_y = min(min_y, ell_y - ext_y)
        max_y = max(max_y, ell_y + ext_y)

    blurred = cv2.GaussianBlur(mask, (0, 0), 3.0)
    alpha = float(rng.uniform(0.25, 0.55))
    _blend_whitening(image_bgr, blurred, (60, 130, 190), alpha)

    x1, y1, x2, y2 = _make_bbox(min_x, min_y, max_x, max_y, width, height)
    return SyntheticDefect(DEFECT_NAME_TO_ID["stain"], x1, y1, x2, y2)


_DRAWERS = {
    "whitening": draw_whitening,
    "corner_wear": draw_corner_wear,
    "edge_wear": draw_edge_wear,
    "scratch": draw_scratch,
    "print_line": draw_print_line,
    "dent": draw_dent,
    "crease": draw_crease,
    "stain": draw_stain,
}


def render_defect(
    image_bgr: NDArray[np.uint8], class_name: str, rng: np.random.Generator
) -> SyntheticDefect:
    """Наносит дефект по имени класса."""
    drawer = _DRAWERS.get(class_name)
    if drawer is None:
        raise ValueError(f"неизвестный класс дефекта: {class_name}")
    return drawer(image_bgr, rng)


def apply_random_defects(
    image_bgr: NDArray[np.uint8],
    *,
    rng: np.random.Generator,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    min_defects: int = 1,
    max_defects: int = 3,
) -> list[SyntheticDefect]:
    """Наносит на изображение случайное число случайных дефектов."""
    if min_defects < 1 or max_defects < min_defects:
        raise ValueError("некорректные ограничения числа дефектов")
    if not class_names:
        raise ValueError("class_names не может быть пустым")

    count = int(rng.integers(min_defects, max_defects + 1))
    defects: list[SyntheticDefect] = []
    for _ in range(count):
        class_name = class_names[int(rng.integers(len(class_names)))]
        defects.append(render_defect(image_bgr, class_name, rng))
    return defects


def generate_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    min_defects: int = 1,
    max_defects: int = 3,
    copies_per_image: int = 1,
    seed: int = 42,
) -> SyntheticReport:
    """Генерирует синтетические дефекты и сохраняет изображения, разметку и отчет."""
    in_path = Path(input_dir)
    if not in_path.exists() or not in_path.is_dir():
        raise FileNotFoundError(f"входная папка не найдена: {in_path}")
    if min_defects < 1 or max_defects < min_defects or copies_per_image < 1:
        raise ValueError("некорректные параметры генерации")

    out_path = Path(output_dir)
    images_dir = out_path / "train" / "images"
    labels_dir = out_path / "train" / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_path / "synthetic_report.jsonl"

    candidates = sorted(
        (
            entry
            for entry in in_path.iterdir()
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda entry: entry.name,
    )

    rng = np.random.default_rng(seed)
    boxes_by_class: dict[str, int] = {name: 0 for name in class_names}
    generated = 0
    failed = 0

    with report_path.open("w", encoding="utf-8", newline="\n") as report_file:
        for file_path in candidates:
            try:
                image = read_image_bgr(file_path)
                height, width = image.shape[:2]
                if width < MIN_IMAGE_SIDE or height < MIN_IMAGE_SIDE:
                    raise ValueError(f"изображение слишком маленькое: {width}x{height}")
            except (OSError, ValueError, cv2.error) as exc:
                failed += 1
                record = {"file": file_path.name, "error": str(exc)}
                report_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            for copy_index in range(1, copies_per_image + 1):
                work_image = image.copy()
                defects = apply_random_defects(
                    work_image,
                    rng=rng,
                    class_names=class_names,
                    min_defects=min_defects,
                    max_defects=max_defects,
                )
                stem = f"{file_path.stem}_syn{copy_index:03d}"

                encoded = cv2.imencode(
                    ".jpg",
                    work_image,
                    [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
                )[1]
                encoded.tofile(images_dir / f"{stem}.jpg")

                label_text = "".join(
                    bbox_to_yolo_line(defect.class_id, defect, width, height) + "\n"
                    for defect in defects
                )
                label_path = labels_dir / f"{stem}.txt"
                with label_path.open("w", encoding="utf-8", newline="\n") as f:
                    f.write(label_text)

                defect_records = []
                for defect in defects:
                    class_name = DEFECT_CLASS_NAMES[defect.class_id]
                    boxes_by_class[class_name] += 1
                    defect_records.append(
                        {
                            "class_id": defect.class_id,
                            "class_name": class_name,
                            "bbox_px": [
                                defect.x1,
                                defect.y1,
                                defect.x2,
                                defect.y2,
                            ],
                        }
                    )
                record = {
                    "file": f"train/images/{stem}.jpg",
                    "source": file_path.name,
                    "defects": defect_records,
                }
                report_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                generated += 1

    return SyntheticReport(
        total=len(candidates),
        generated=generated,
        failed=failed,
        boxes_by_class=boxes_by_class,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Генерация синтетических дефектов карт с YOLO-разметкой.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Папка с чистыми кропами карт.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Папка для датасета (по умолчанию {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_CLASS_NAMES),
        help="Список классов дефектов для генерации.",
    )
    parser.add_argument(
        "--min-defects",
        type=int,
        default=1,
        help="Минимальное число дефектов на изображение.",
    )
    parser.add_argument(
        "--max-defects",
        type=int,
        default=3,
        help="Максимальное число дефектов на изображение.",
    )
    parser.add_argument(
        "--copies",
        type=int,
        default=1,
        help="Число синтетических копий на исходник.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed генератора случайных чисел.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        report = generate_dataset(
            args.input_dir,
            args.output_dir,
            class_names=args.classes,
            min_defects=args.min_defects,
            max_defects=args.max_defects,
            copies_per_image=args.copies,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    report_path = args.output_dir / "synthetic_report.jsonl"
    print(
        f"total={report.total} generated={report.generated} failed={report.failed} "
        f"boxes={report.boxes_by_class} report={report_path}"
    )
    return 0 if report.generated > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
