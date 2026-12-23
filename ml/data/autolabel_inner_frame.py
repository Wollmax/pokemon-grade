"""Авто-генерация 2-классовых YOLO-seg масок (card + inner_frame) по TAG ground-truth.

Использует официальные замеры центровки (`left/right/top/bottom`) из `tag_reports_dataset.zip`
для автоматической верификации найденной OpenCV внутренней рамки на выровненном скане
`1500 × 2100 px`. Сохраняются только те пары `(card, inner_frame)`, у которых вычисленная
центровка совпала с TAG-отчётом в пределах допуска `--max-error-pct`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ml.geometry.homography import CANONICAL_HEIGHT, CANONICAL_WIDTH, GeometryError, rectify_card

CARD_CLASS_ID: int = 0
INNER_FRAME_CLASS_ID: int = 1
DEFAULT_CENTRAL_BAND_RATIO: float = 0.50
DEFAULT_MIN_MARGIN_RATIO: float = 0.025
DEFAULT_MAX_MARGIN_RATIO: float = 0.095
DEFAULT_OUTER_SEARCH_RATIO: float = 0.022
DEFAULT_FRONT_MIN_MARGIN_X: float = 0.022
DEFAULT_FRONT_MAX_MARGIN_X: float = 0.064
DEFAULT_FRONT_MIN_MARGIN_Y: float = 0.017
DEFAULT_FRONT_MAX_MARGIN_Y: float = 0.048
DEFAULT_FRONT_OUTER_SEARCH_Y: float = 0.020
DEFAULT_MAX_ERROR_PCT: float = 2.0


@dataclass(frozen=True, slots=True)
class TagCenteringGT:
    """Эталонные проценты центровки стороны карты из TAG-отчёта."""

    left: float
    right: float
    top: float
    bottom: float


@dataclass(frozen=True, slots=True)
class InnerFrameMargins:
    """Найденные координаты внешней карты и внутренней рамки в пикселях скана."""

    x1: int
    y1: int
    x2: int
    y2: int
    left_pct: float
    right_pct: float
    top_pct: float
    bottom_pct: float
    confidence: float
    outer_x1: int = 0
    outer_y1: int = 0
    outer_x2: int = 0
    outer_y2: int = 0


@dataclass(frozen=True, slots=True)
class AutoInnerFrameReport:
    """Итоговый отчёт авто-генерации масок card + inner_frame."""

    total_candidates: int
    processed: int
    accepted: int
    rejected_error: int
    rejected_detection: int
    failed_segmentation: int
    mean_h_error_pct: float | None
    mean_v_error_pct: float | None
    accepted_by_side: dict[str, int]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Возвращает JSON-сериализуемый словарь отчёта."""
        return {
            "total_candidates": self.total_candidates,
            "processed": self.processed,
            "accepted": self.accepted,
            "rejected_error": self.rejected_error,
            "rejected_detection": self.rejected_detection,
            "failed_segmentation": self.failed_segmentation,
            "mean_h_error_pct": (
                round(self.mean_h_error_pct, 3) if self.mean_h_error_pct is not None else None
            ),
            "mean_v_error_pct": (
                round(self.mean_v_error_pct, 3) if self.mean_v_error_pct is not None else None
            ),
            "accepted_by_side": dict(self.accepted_by_side),
            "errors": list(self.errors),
        }


def _parse_side_centering(raw: object) -> TagCenteringGT | None:
    if not isinstance(raw, dict):
        return None
    try:
        left = float(raw["left"])
        right = float(raw["right"])
        top = float(raw["top"])
        bottom = float(raw["bottom"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (0.0 < left < 100.0 and 0.0 < right < 100.0):
        return None
    if not (0.0 < top < 100.0 and 0.0 < bottom < 100.0):
        return None
    return TagCenteringGT(left=left, right=right, top=top, bottom=bottom)


def load_tag_centering_ground_truth(
    source: Path,
) -> dict[tuple[str, str], TagCenteringGT]:
    """Загружает эталонную центровку `(certificate, side) -> TagCenteringGT` из ZIP или папки."""
    result: dict[tuple[str, str], TagCenteringGT] = {}

    def _consume(payload: dict[str, Any]) -> None:
        cert = str(payload.get("certificate") or "").strip()
        if not cert:
            return
        centering = (payload.get("labels") or {}).get("centering")
        if not isinstance(centering, dict):
            return
        for side in ("front", "back"):
            parsed = _parse_side_centering(centering.get(side))
            if parsed is not None:
                result[(cert, side)] = parsed

    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            for name in zf.namelist():
                if not name.endswith("/metadata.json"):
                    continue
                data = json.loads(zf.read(name).decode("utf-8"))
                if isinstance(data, dict):
                    _consume(data)
    elif source.is_dir():
        for meta_path in source.rglob("metadata.json"):
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _consume(data)
    else:
        raise FileNotFoundError(f"Источник TAG-метаданных не найден: {source}")

    return result


def compute_centering_pct(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Вычисляет `(left_pct, right_pct, top_pct, bottom_pct)` по координатам рамки."""
    left_m = max(1.0, float(x1))
    right_m = max(1.0, float(width - 1 - x2))
    top_m = max(1.0, float(y1))
    bottom_m = max(1.0, float(height - 1 - y2))
    left_pct = 100.0 * left_m / (left_m + right_m)
    right_pct = 100.0 - left_pct
    top_pct = 100.0 * top_m / (top_m + bottom_m)
    bottom_pct = 100.0 - top_pct
    return left_pct, right_pct, top_pct, bottom_pct


def _find_outer_and_inner_edge(
    profile_lab: NDArray[np.float32],
    *,
    outer_max_idx: int,
    min_border_px: int,
    max_border_px: int,
) -> tuple[int, int | None, float]:
    """Двухшаговый поиск края карты и внутренней рамки по 1D-градиенту LAB.

    1) Находит внешний край карты (`outer_idx`) как максимум градиента в `[0, outer_max_idx]`.
    2) Находит внутреннюю рамку (`inner_idx`) как максимум градиента в
       `[outer_idx + min_border_px, outer_idx + max_border_px]`.
    """
    n = profile_lab.shape[0]
    if n < 12:
        return 0, None, 0.0

    # 4-пиксельный ступенчатый градиент устойчив к шуму JPEG и мелким царапинам.
    grad = np.linalg.norm(profile_lab[4:] - profile_lab[:-4], axis=1)

    outer_hi = min(len(grad), max(4, outer_max_idx - 2))
    outer_window = grad[:outer_hi]
    outer_idx = 0
    if outer_window.size > 0 and float(np.max(outer_window)) >= 15.0:
        outer_idx = int(np.argmax(outer_window)) + 2

    inner_lo = min(len(grad), outer_idx + max(4, min_border_px))
    inner_hi = min(len(grad), outer_idx + max(min_border_px + 4, max_border_px))
    if inner_hi <= inner_lo + 2:
        return outer_idx, None, 0.0

    inner_window = grad[inner_lo:inner_hi]
    peak_val = float(np.max(inner_window))
    if peak_val < 5.0:
        return outer_idx, None, 0.0

    inner_idx = inner_lo + int(np.argmax(inner_window)) + 2
    conf = min(1.0, peak_val / 25.0)
    return outer_idx, inner_idx, conf


def _find_outer_and_inner_peaks(
    profile_lab: NDArray[np.float32],
    *,
    outer_max_idx: int,
    min_border_px: int,
    max_border_px: int,
    max_peaks: int = 4,
) -> tuple[int, list[tuple[int, float]]]:
    """Находит внешний край карты и до ``max_peaks`` локальных пиков внутренней рамки."""
    n = profile_lab.shape[0]
    if n < 12:
        return 0, []

    grad = np.linalg.norm(profile_lab[4:] - profile_lab[:-4], axis=1)

    outer_hi = min(len(grad), max(4, outer_max_idx - 2))
    outer_window = grad[:outer_hi]
    outer_idx = 0
    if outer_window.size > 0 and float(np.max(outer_window)) >= 15.0:
        outer_idx = int(np.argmax(outer_window)) + 2

    inner_lo = min(len(grad), outer_idx + max(4, min_border_px))
    inner_hi = min(len(grad), outer_idx + max(min_border_px + 4, max_border_px))
    if inner_hi <= inner_lo + 2:
        return outer_idx, []

    inner_window = grad[inner_lo:inner_hi]
    max_g = float(np.max(inner_window))
    if max_g < 5.0:
        return outer_idx, []

    thr = max(5.0, 0.25 * max_g)
    peaks: list[tuple[int, float]] = []
    for i in range(1, len(inner_window) - 1):
        val = float(inner_window[i])
        if val >= thr and val >= float(inner_window[i - 1]) and val >= float(inner_window[i + 1]):
            peaks.append((inner_lo + i + 2, val))
    if not peaks:
        peaks.append((inner_lo + int(np.argmax(inner_window)) + 2, max_g))
    return outer_idx, peaks[:max_peaks]


def detect_inner_frame_margins(
    warped_bgr: NDArray[np.uint8],
    *,
    side: str = "back",
    central_band_ratio: float = DEFAULT_CENTRAL_BAND_RATIO,
    min_margin_ratio: float = DEFAULT_MIN_MARGIN_RATIO,
    max_margin_ratio: float = DEFAULT_MAX_MARGIN_RATIO,
    outer_search_ratio: float = DEFAULT_OUTER_SEARCH_RATIO,
) -> InnerFrameMargins | None:
    """Определяет внешнюю кромку карты и внутреннюю рамку на скане (`H × W × 3` BGR).

    Для ``side='front'`` использует физически согласованные окна поиска по X/Y и
    выбор 4-ки пиков с согласованной толщиной печатной рамки ``(L+R)/2 ≈ (T+B)/2``,
    чтобы не проваливаться в внутренний арт, шапку HP или текстовый блок.
    """
    if warped_bgr.ndim != 3 or warped_bgr.shape[2] != 3:
        raise ValueError("Ожидается цветное изображение BGR (H, W, 3).")

    h, w = warped_bgr.shape[:2]
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    band_h = max(16, int(h * central_band_ratio))
    y_lo = (h - band_h) // 2
    y_hi = y_lo + band_h

    band_w = max(16, int(w * central_band_ratio))
    x_lo = (w - band_w) // 2
    x_hi = x_lo + band_w

    if side == "front":
        outer_max_x = max(8, int(w * outer_search_ratio))
        min_bx = max(8, int(w * DEFAULT_FRONT_MIN_MARGIN_X))
        max_bx = max(min_bx + 8, int(w * DEFAULT_FRONT_MAX_MARGIN_X))
        search_w = min(w // 3, outer_max_x + max_bx + 8)

        outer_max_y = max(8, int(h * DEFAULT_FRONT_OUTER_SEARCH_Y))
        min_by = max(8, int(h * DEFAULT_FRONT_MIN_MARGIN_Y))
        max_by = max(min_by + 8, int(h * DEFAULT_FRONT_MAX_MARGIN_Y))
        search_h = min(h // 3, outer_max_y + max_by + 8)

        left_med = np.median(lab[y_lo:y_hi, :search_w], axis=0).astype(np.float32)
        right_med = np.median(lab[y_lo:y_hi, w - search_w :][:, ::-1], axis=0).astype(np.float32)
        top_med = np.median(lab[:search_h, x_lo:x_hi], axis=1).astype(np.float32)
        bottom_med = np.median(lab[h - search_h :, x_lo:x_hi][::-1, :], axis=1).astype(np.float32)

        ol, pl = _find_outer_and_inner_peaks(
            left_med, outer_max_idx=outer_max_x, min_border_px=min_bx, max_border_px=max_bx
        )
        or_off, pr = _find_outer_and_inner_peaks(
            right_med, outer_max_idx=outer_max_x, min_border_px=min_bx, max_border_px=max_bx
        )
        ot, pt = _find_outer_and_inner_peaks(
            top_med, outer_max_idx=outer_max_y, min_border_px=min_by, max_border_px=max_by
        )
        ob_off, pb = _find_outer_and_inner_peaks(
            bottom_med, outer_max_idx=outer_max_y, min_border_px=min_by, max_border_px=max_by
        )
        if not (pl and pr and pt and pb):
            return None

        best_quad: tuple[int, int, int, int, float] | None = None
        best_score = -1e9
        for cand_l, gl in pl:
            lm_px = cand_l - ol
            for cand_r, gr in pr:
                rm_px = cand_r - or_off
                avg_h_px = 0.5 * (lm_px + rm_px)
                for cand_t, gt_val in pt:
                    tm_px = cand_t - ot
                    for cand_b, gb in pb:
                        bm_px = cand_b - ob_off
                        avg_v_px = 0.5 * (tm_px + bm_px)
                        grad_sum = min(gl, 30.0) + min(gr, 30.0) + min(gt_val, 30.0) + min(gb, 30.0)
                        score = grad_sum - 1.5 * abs(avg_h_px - avg_v_px)
                        if score > best_score:
                            best_score = score
                            conf = min(1.0, min(gl, gr, gt_val, gb) / 25.0)
                            best_quad = (cand_l, cand_r, cand_t, cand_b, conf)
        if best_quad is None:
            return None
        il, ir_off, it, ib_off, confidence = best_quad
        lc = rc = tc = bc = confidence
    else:
        outer_max_x = max(8, int(w * outer_search_ratio))
        min_bx = max(8, int(w * min_margin_ratio))
        max_bx = max(min_bx + 8, int(w * max_margin_ratio))
        search_w = min(w // 3, outer_max_x + max_bx + 8)

        outer_max_y = max(8, int(h * outer_search_ratio))
        min_by = max(8, int(h * min_margin_ratio))
        max_by = max(min_by + 8, int(h * max_margin_ratio))
        search_h = min(h // 3, outer_max_y + max_by + 8)

        left_med = np.median(lab[y_lo:y_hi, :search_w], axis=0).astype(np.float32)
        right_med = np.median(lab[y_lo:y_hi, w - search_w :][:, ::-1], axis=0).astype(np.float32)
        top_med = np.median(lab[:search_h, x_lo:x_hi], axis=1).astype(np.float32)
        bottom_med = np.median(lab[h - search_h :, x_lo:x_hi][::-1, :], axis=1).astype(np.float32)

        ol, il, lc = _find_outer_and_inner_edge(
            left_med,
            outer_max_idx=outer_max_x,
            min_border_px=min_bx,
            max_border_px=max_bx,
        )
        or_off, ir_off, rc = _find_outer_and_inner_edge(
            right_med,
            outer_max_idx=outer_max_x,
            min_border_px=min_bx,
            max_border_px=max_bx,
        )
        ot, it, tc = _find_outer_and_inner_edge(
            top_med,
            outer_max_idx=outer_max_y,
            min_border_px=min_by,
            max_border_px=max_by,
        )
        ob_off, ib_off, bc = _find_outer_and_inner_edge(
            bottom_med,
            outer_max_idx=outer_max_y,
            min_border_px=min_by,
            max_border_px=max_by,
        )

        if il is None or ir_off is None or it is None or ib_off is None:
            return None

    ox1 = ol
    ox2 = w - 1 - or_off
    oy1 = ot
    oy2 = h - 1 - ob_off

    x1 = il
    x2 = w - 1 - ir_off
    y1 = it
    y2 = h - 1 - ib_off
    if x2 <= x1 + 20 or y2 <= y1 + 20 or ox2 <= ox1 + 40 or oy2 <= oy1 + 40:
        return None

    left_m = max(1.0, float(x1 - ox1))
    right_m = max(1.0, float(ox2 - x2))
    top_m = max(1.0, float(y1 - oy1))
    bottom_m = max(1.0, float(oy2 - y2))
    lp = 100.0 * left_m / (left_m + right_m)
    rp = 100.0 - lp
    tp = 100.0 * top_m / (top_m + bottom_m)
    bp = 100.0 - tp
    confidence = min(lc, rc, tc, bc)
    return InnerFrameMargins(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        left_pct=lp,
        right_pct=rp,
        top_pct=tp,
        bottom_pct=bp,
        confidence=confidence,
        outer_x1=ox1,
        outer_y1=oy1,
        outer_x2=ox2,
        outer_y2=oy2,
    )


def project_quad_to_normalized(
    corners_xy: NDArray[np.float32],
    orig_width: int,
    orig_height: int,
) -> list[tuple[float, float]]:
    """Нормализует 4 вершины `(4, 2)` к `[0.0, 1.0]`."""
    out: list[tuple[float, float]] = []
    denom_w = float(max(1, orig_width))
    denom_h = float(max(1, orig_height))
    for x, y in corners_xy:
        nx = max(0.0, min(1.0, float(x) / denom_w))
        ny = max(0.0, min(1.0, float(y) / denom_h))
        out.append((nx, ny))
    return out


def format_yolo_seg_line(class_id: int, points: Sequence[tuple[float, float]]) -> str:
    """Форматирует строку YOLO-seg `<class_id> <x1> <y1> ...`."""
    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in points)
    return f"{class_id} {coords}"


def _read_bgr(path: Path) -> NDArray[np.uint8]:
    buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось декодировать изображение: {path}")
    return img.astype(np.uint8, copy=False)


def generate_inner_frame_dataset(
    images_dir: Path,
    tag_source: Path,
    output_dir: Path,
    *,
    segmenter: Any,
    max_error_pct: float = DEFAULT_MAX_ERROR_PCT,
    sides: Sequence[str] = ("front", "back"),
    limit: int | None = None,
    is_slabbed: bool = True,
) -> AutoInnerFrameReport:
    """Генерирует и верифицирует YOLO-seg датасет `card + inner_frame` по TAG ground-truth."""
    gt_map = load_tag_centering_ground_truth(tag_source)
    out_images = output_dir / "images"
    out_labels = output_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[str, str, Path, TagCenteringGT]] = []
    for (cert, side), gt in sorted(gt_map.items()):
        if side not in sides:
            continue
        img_path = images_dir / f"{cert}_{side}.jpg"
        if img_path.is_file():
            candidates.append((cert, side, img_path, gt))
    if limit is not None:
        candidates = candidates[: max(0, int(limit))]

    processed = 0
    accepted = 0
    rejected_error = 0
    rejected_detection = 0
    failed_segmentation = 0
    h_errors: list[float] = []
    v_errors: list[float] = []
    accepted_by_side: dict[str, int] = {"front": 0, "back": 0}
    errors: list[str] = []

    for idx, (cert, side, img_path, gt) in enumerate(candidates, start=1):
        try:
            image_bgr = _read_bgr(img_path)
            orig_h, orig_w = image_bgr.shape[:2]
            seg = segmenter.segment(image_bgr)
            rect = rectify_card(
                image_bgr,
                card_mask=seg.card_mask,
                output_size=(CANONICAL_WIDTH, CANONICAL_HEIGHT),
                is_slabbed=is_slabbed,
            )
        except (GeometryError, ValueError, RuntimeError, OSError) as exc:
            failed_segmentation += 1
            if len(errors) < 50:
                errors.append(f"{img_path.name}: {exc}")
            continue

        processed += 1
        detected = detect_inner_frame_margins(rect.warped_image, side=side)
        if detected is None:
            rejected_detection += 1
            continue

        h_err = abs(detected.left_pct - gt.left)
        v_err = abs(detected.top_pct - gt.top)
        if h_err > max_error_pct or v_err > max_error_pct:
            rejected_error += 1
            continue

        # Проецируем уточнённые контуры внешней карты и inner_frame в координаты исходного фото.
        card_canonical = np.array(
            [
                [float(detected.outer_x1), float(detected.outer_y1)],
                [float(detected.outer_x2), float(detected.outer_y1)],
                [float(detected.outer_x2), float(detected.outer_y2)],
                [float(detected.outer_x1), float(detected.outer_y2)],
            ],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        card_orig = cv2.perspectiveTransform(
            card_canonical,
            rect.inverse_homography_matrix,
        ).reshape(-1, 2)

        frame_canonical = np.array(
            [
                [float(detected.x1), float(detected.y1)],
                [float(detected.x2), float(detected.y1)],
                [float(detected.x2), float(detected.y2)],
                [float(detected.x1), float(detected.y2)],
            ],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        frame_orig = cv2.perspectiveTransform(
            frame_canonical,
            rect.inverse_homography_matrix,
        ).reshape(-1, 2)

        card_norm = project_quad_to_normalized(card_orig, orig_w, orig_h)
        frame_norm = project_quad_to_normalized(frame_orig, orig_w, orig_h)

        stem = f"{cert}_{side}"
        shutil.copy2(img_path, out_images / f"{stem}.jpg")
        label_lines = [
            format_yolo_seg_line(CARD_CLASS_ID, card_norm),
            format_yolo_seg_line(INNER_FRAME_CLASS_ID, frame_norm),
        ]
        (out_labels / f"{stem}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")

        accepted += 1
        accepted_by_side[side] = accepted_by_side.get(side, 0) + 1
        h_errors.append(h_err)
        v_errors.append(v_err)

        if idx % 100 == 0:
            print(
                f"[inner-frame] {idx}/{len(candidates)} accepted={accepted}",
                file=sys.stderr,
                flush=True,
            )

    mean_h = sum(h_errors) / len(h_errors) if h_errors else None
    mean_v = sum(v_errors) / len(v_errors) if v_errors else None
    return AutoInnerFrameReport(
        total_candidates=len(candidates),
        processed=processed,
        accepted=accepted,
        rejected_error=rejected_error,
        rejected_detection=rejected_detection,
        failed_segmentation=failed_segmentation,
        mean_h_error_pct=mean_h,
        mean_v_error_pct=mean_v,
        accepted_by_side=accepted_by_side,
        errors=tuple(errors),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Авто-генерация YOLO-seg масок card + inner_frame по TAG ground-truth.",
    )
    parser.add_argument("--images-dir", type=Path, required=True, help="Папка со сканами TAG.")
    parser.add_argument(
        "--tag-source",
        type=Path,
        required=True,
        help="ZIP или папка с metadata.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Выходная папка (images/ + labels/).",
    )
    parser.add_argument("--seg-model", type=Path, required=True, help="Путь к segmentation.onnx.")
    parser.add_argument(
        "--max-error-pct",
        type=float,
        default=DEFAULT_MAX_ERROR_PCT,
        help="Макс. расхождение центровки с TAG (процентные пункты, по умолчанию 2.0).",
    )
    parser.add_argument(
        "--sides",
        type=str,
        default="front,back",
        help="Стороны через запятую (по умолчанию front,back).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число изображений.")
    parser.add_argument(
        "--slab-inset",
        action="store_true",
        help="Применять slab-inset при выпрямлении (по умолчанию выключено для 2-шагового поиска).",
    )
    parser.add_argument("--report", type=Path, default=None, help="Путь к JSON-отчёту.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")

    args = _build_parser().parse_args(argv)
    from backend.app.inference import build_segmenter

    segmenter = build_segmenter(args.seg_model)
    sides = tuple(s.strip() for s in args.sides.split(",") if s.strip() in ("front", "back"))
    if not sides:
        raise ValueError("Параметр --sides должен содержать хотя бы front или back.")

    report = generate_inner_frame_dataset(
        args.images_dir,
        args.tag_source,
        args.output_dir,
        segmenter=segmenter,
        max_error_pct=args.max_error_pct,
        sides=sides,
        limit=args.limit,
        is_slabbed=args.slab_inset,
    )
    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    print(payload)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    return 0 if report.accepted > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
