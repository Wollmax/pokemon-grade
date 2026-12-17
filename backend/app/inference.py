"""Модуль ML-инференса: пре-чек качества, ONNX-обертки и детерминированные фоллбеки."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from ml.geometry.centering import aggregate_centering_subgrade
from ml.geometry.crops import CardCropsBundle, CropRegion, crop_pixel_bbox_to_normalized
from shared.contracts import (
    CardSide,
    CenteringMetrics,
    DefectType,
    DetectedDefect,
    GradingScale,
    ImageQualityCheck,
    NormalizedBBox,
    SubGrades,
)

logger = logging.getLogger(__name__)

DEFAULT_MIN_BLUR_SCORE = 40.0
DEFAULT_MAX_GLARE_RATIO = 0.15
DEFAULT_GLARE_THRESHOLD = 248

DEFECT_CLASS_ORDER: tuple[DefectType, ...] = (
    DefectType.WHITENING,
    DefectType.CORNER_WEAR,
    DefectType.EDGE_WEAR,
    DefectType.SCRATCH,
    DefectType.PRINT_LINE,
    DefectType.DENT,
    DefectType.CREASE,
    DefectType.STAIN,
)

_GRADE_LABELS: tuple[str, ...] = ("10", "9", "8", "7", "6", "5", "4", "3", "2", "1")


def check_image_quality(
    image: NDArray[Any],
    side: CardSide,
    *,
    min_blur_score: float = DEFAULT_MIN_BLUR_SCORE,
    max_glare_ratio: float = DEFAULT_MAX_GLARE_RATIO,
    glare_threshold: int = DEFAULT_GLARE_THRESHOLD,
) -> ImageQualityCheck:
    """Проверяет резкость (дисперсия Лапласиана) и долю пересветов входного фото."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        gray = cv2.cvtColor(arr[:, :, :3].astype(np.uint8, copy=False), cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Ожидалось 2D или 3D изображение, получено shape={arr.shape}")

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_ratio = float(np.clip(np.mean(gray >= glare_threshold), 0.0, 1.0))

    reasons: list[str] = []
    if blur_score < min_blur_score:
        reasons.append(f"низкая резкость (blur={blur_score:.1f} < {min_blur_score:.1f})")
    if glare_ratio > max_glare_ratio:
        reasons.append(f"сильный блик (glare={glare_ratio:.3f} > {max_glare_ratio:.3f})")

    return ImageQualityCheck(
        side=side,
        is_acceptable=not reasons,
        blur_score=round(blur_score, 3),
        glare_ratio=round(glare_ratio, 6),
        rejection_reason="; ".join(reasons) if reasons else None,
    )


@dataclass(frozen=True, slots=True)
class SegmentationOutput:
    """Маски контура всей карты и внутренней рамки в координатах исходного фото."""

    card_mask: NDArray[np.uint8]
    inner_mask: NDArray[np.uint8]
    backend_name: str


class CardSegmenter(Protocol):
    """Протокол этапа 1: сегментация внешнего контура карты и внутренней рамки."""

    def segment(self, image: NDArray[np.uint8]) -> SegmentationOutput: ...


class DefectDetector(Protocol):
    """Протокол этапа 4: детекция дефектов на кропах канонического скана."""

    def detect(
        self,
        scan_1500x2100: NDArray[np.uint8],
        side: CardSide,
        crops: CardCropsBundle,
    ) -> list[DetectedDefect]: ...


@dataclass(frozen=True, slots=True)
class GradeAggregationOutput:
    """Результат агрегации субгрейдов и итогового распределения вероятностей."""

    subgrades: SubGrades
    predicted_grade: float
    grade_probabilities: dict[str, float]


class GradeAggregator(Protocol):
    """Протокол этапа 5: агрегация субгрейдов и вероятностей итогового грейда."""

    def aggregate(
        self,
        centering_front: CenteringMetrics,
        centering_back: CenteringMetrics,
        defects: list[DetectedDefect],
        scale: GradingScale,
    ) -> GradeAggregationOutput: ...


_GPU_DLLS_PRELOADED = False
_DLL_DIR_HANDLES: list[Any] = []


def _preload_gpu_dlls() -> None:
    """Однократно регистрирует CUDA/cuDNN DLL (через ORT или `torch/lib`) на Windows."""
    global _GPU_DLLS_PRELOADED
    if _GPU_DLLS_PRELOADED:
        return
    _GPU_DLLS_PRELOADED = True

    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" not in available:
        return

    preload_fn = getattr(ort, "preload_dlls", None)
    if callable(preload_fn):
        try:
            preload_fn()
        except Exception:
            pass

    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        try:
            import importlib.util

            spec = importlib.util.find_spec("torch")
            if spec and spec.origin:
                torch_lib = Path(spec.origin).parent / "lib"
                if torch_lib.is_dir():
                    lib_str = str(torch_lib)
                    if lib_str not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = lib_str + os.pathsep + os.environ.get("PATH", "")
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(lib_str))
        except Exception:
            pass


def _default_ort_providers() -> list[str]:
    _preload_gpu_dlls()
    available = ort.get_available_providers()
    providers: list[str] = []
    for candidate in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
        if candidate in available:
            providers.append(candidate)
    return providers or list(available)


def _build_ort_session_options() -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    raw_threads = os.getenv("ORT_INTRA_OP_THREADS", "").strip()
    if raw_threads:
        try:
            threads = int(raw_threads)
            if threads > 0:
                opts.intra_op_num_threads = threads
        except ValueError:
            pass
    return opts


def _create_inner_mask_from_card_mask(
    card_mask: NDArray[np.uint8],
    inset_x_ratio: float = 0.06,
    inset_y_ratio: float = 0.055,
) -> NDArray[np.uint8]:
    ys, xs = np.where(card_mask > 0)
    if xs.size == 0 or ys.size == 0:
        h, w = card_mask.shape[:2]
        x1, x2 = int(w * inset_x_ratio), int(w * (1.0 - inset_x_ratio))
        y1, y2 = int(h * inset_y_ratio), int(h * (1.0 - inset_y_ratio))
    else:
        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())
        box_w = max(1, max_x - min_x + 1)
        box_h = max(1, max_y - min_y + 1)
        dx = max(1, int(round(box_w * inset_x_ratio)))
        dy = max(1, int(round(box_h * inset_y_ratio)))
        x1, x2 = min_x + dx, max(min_x + dx + 1, max_x - dx + 1)
        y1, y2 = min_y + dy, max(min_y + dy + 1, max_y - dy + 1)

    inner = np.zeros_like(card_mask, dtype=np.uint8)
    inner[y1:y2, x1:x2] = 255
    return inner


class FallbackCardSegmenter:
    """Детерминированный OpenCV-фоллбек сегментации карты до загрузки `segmentation.onnx`."""

    def segment(self, image: NDArray[np.uint8]) -> SegmentationOutput:
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 140)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        card_mask = np.zeros((h, w), dtype=np.uint8)
        best_area = 0.0
        best_contour: NDArray[Any] | None = None
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area > best_area:
                best_area = area
                best_contour = cnt

        if best_contour is not None and best_area >= 0.20 * float(h * w):
            cv2.drawContours(card_mask, [best_contour], -1, 255, thickness=cv2.FILLED)
        else:
            margin_x = max(1, int(round(w * 0.02)))
            margin_y = max(1, int(round(h * 0.02)))
            card_mask[
                margin_y : max(margin_y + 1, h - margin_y),
                margin_x : max(margin_x + 1, w - margin_x),
            ] = 255

        inner_mask = _create_inner_mask_from_card_mask(card_mask)
        return SegmentationOutput(
            card_mask=card_mask,
            inner_mask=inner_mask,
            backend_name="fallback-opencv",
        )


@dataclass(frozen=True, slots=True)
class _LetterboxMeta:
    """Параметры letterbox-препроцессинга для обратного восстановления исходного размера."""

    orig_h: int
    orig_w: int
    new_h: int
    new_w: int
    top: int
    left: int


def _letterbox_image(
    image: NDArray[np.uint8],
    target_w: int,
    target_h: int,
) -> tuple[NDArray[np.float32], _LetterboxMeta]:
    """Масштабирует изображение с сохранением пропорций и паддингом (114, 114, 114)."""
    orig_h, orig_w = image.shape[:2]
    rgb = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)
    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0
    top = int(round(pad_h - 0.1))
    bottom = target_h - new_h - top
    left = int(round(pad_w - 0.1))
    right = target_w - new_w - left

    padded = cv2.copyMakeBorder(
        resized,
        top,
        max(0, bottom),
        left,
        max(0, right),
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    if padded.shape[0] != target_h or padded.shape[1] != target_w:
        padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    tensor = padded.astype(np.float32) / 255.0
    chw = np.transpose(tensor, (2, 0, 1))
    blob = np.expand_dims(np.ascontiguousarray(chw, dtype=np.float32), axis=0)
    meta = _LetterboxMeta(
        orig_h=orig_h,
        orig_w=orig_w,
        new_h=new_h,
        new_w=new_w,
        top=max(0, top),
        left=max(0, left),
    )
    return blob, meta


class OnnxCardSegmenter:
    """`onnxruntime`-обертка для модели сегментации `segmentation.onnx`."""

    _NUM_MASK_COEFFS = 32

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: list[str] | None = None,
        mask_threshold: float = 0.5,
        conf_threshold: float = 0.25,
    ) -> None:
        self.model_path = Path(model_path)
        self.mask_threshold = mask_threshold
        self.conf_threshold = conf_threshold
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=_build_ort_session_options(),
            providers=providers or _default_ort_providers(),
        )
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        shape = input_meta.shape
        self.input_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
        self.input_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 640
        self._fallback = FallbackCardSegmenter()

    def _preprocess_letterbox(
        self,
        image: NDArray[np.uint8],
    ) -> tuple[NDArray[np.float32], _LetterboxMeta]:
        return _letterbox_image(image, self.input_w, self.input_h)

    def _preprocess(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:
        blob, _ = self._preprocess_letterbox(image)
        return blob

    def _unletterbox_prob(
        self,
        prob_map: NDArray[np.float32],
        orig_h: int,
        orig_w: int,
        letterbox: _LetterboxMeta | None,
    ) -> NDArray[np.float32]:
        if letterbox is None:
            resized = cv2.resize(prob_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            return np.asarray(resized, dtype=np.float32)

        in_space = cv2.resize(
            prob_map,
            (self.input_w, self.input_h),
            interpolation=cv2.INTER_LINEAR,
        )
        y1 = letterbox.top
        y2 = min(self.input_h, letterbox.top + letterbox.new_h)
        x1 = letterbox.left
        x2 = min(self.input_w, letterbox.left + letterbox.new_w)
        cropped = in_space[y1:y2, x1:x2]
        if cropped.size == 0:
            cropped = in_space
        restored = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return np.asarray(restored, dtype=np.float32)

    def _decode_yolo_seg(
        self,
        output0: NDArray[Any],
        output1: NDArray[Any],
        orig_h: int,
        orig_w: int,
        letterbox: _LetterboxMeta | None,
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]] | None:
        """Декодирует нативный 2-выходной ONNX-формат Ultralytics YOLOv11-seg."""
        if output0.ndim != 3 or output1.ndim != 4:
            return None
        if output1.shape[1] != self._NUM_MASK_COEFFS:
            return None

        preds_raw = output0[0]
        if preds_raw.ndim != 2 or preds_raw.shape[0] <= 4 + self._NUM_MASK_COEFFS:
            return None
        nc = preds_raw.shape[0] - 4 - self._NUM_MASK_COEFFS
        if nc < 1:
            return None

        preds = preds_raw.T  # [N, 4 + nc + 32]
        class_scores = preds[:, 4 : 4 + nc]
        best_scores = np.max(class_scores, axis=1)
        best_idx = int(np.argmax(best_scores))
        if float(best_scores[best_idx]) < self.conf_threshold:
            return None

        cx, cy, bw, bh = (float(v) for v in preds[best_idx, :4])
        mask_coeffs = np.asarray(
            preds[best_idx, 4 + nc : 4 + nc + self._NUM_MASK_COEFFS],
            dtype=np.float32,
        )
        protos = np.asarray(output1[0], dtype=np.float32)  # [32, mh, mw]
        _, mh, mw = protos.shape

        raw_mask = np.tensordot(mask_coeffs, protos, axes=(0, 0))
        prob_mask = 1.0 / (1.0 + np.exp(-np.clip(raw_mask, -50.0, 50.0)))

        # Обрезаем маску по предсказанному bbox в масштабе прототипов.
        x1 = (cx - bw / 2.0) * (mw / float(self.input_w))
        y1 = (cy - bh / 2.0) * (mh / float(self.input_h))
        x2 = (cx + bw / 2.0) * (mw / float(self.input_w))
        y2 = (cy + bh / 2.0) * (mh / float(self.input_h))
        bx1 = max(0, int(np.floor(x1)))
        by1 = max(0, int(np.floor(y1)))
        bx2 = min(mw, int(np.ceil(x2)))
        by2 = min(mh, int(np.ceil(y2)))
        if bx2 <= bx1 or by2 <= by1:
            return None

        cropped_prob = np.zeros_like(prob_mask, dtype=np.float32)
        cropped_prob[by1:by2, bx1:bx2] = prob_mask[by1:by2, bx1:bx2]

        restored_prob = self._unletterbox_prob(cropped_prob, orig_h, orig_w, letterbox)
        card_mask = (restored_prob >= self.mask_threshold).astype(np.uint8) * 255
        if not np.any(card_mask):
            return None
        return card_mask, _create_inner_mask_from_card_mask(card_mask)

    def _decode_masks(
        self,
        outputs: list[Any],
        orig_h: int,
        orig_w: int,
        *,
        letterbox: _LetterboxMeta | None = None,
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]] | None:
        if not outputs:
            return None

        primary = np.asarray(outputs[0])
        # Нативный 2-выходной формат Ultralytics YOLOv11-seg:
        # output0: [1, 4+nc+32, N], output1: [1, 32, mh, mw]
        if len(outputs) >= 2 and primary.ndim == 3:
            protos = np.asarray(outputs[1])
            decoded_yolo = self._decode_yolo_seg(primary, protos, orig_h, orig_w, letterbox)
            if decoded_yolo is not None:
                return decoded_yolo

        # Обратная совместимость: 4D вероятностная карта [1, 1|2, H, W]
        if primary.ndim == 4 and primary.shape[1] >= 2:
            card_prob = self._unletterbox_prob(
                np.asarray(primary[0, 0], dtype=np.float32),
                orig_h,
                orig_w,
                letterbox,
            )
            inner_prob = self._unletterbox_prob(
                np.asarray(primary[0, 1], dtype=np.float32),
                orig_h,
                orig_w,
                letterbox,
            )
            card_mask = (card_prob >= self.mask_threshold).astype(np.uint8) * 255
            inner_mask = (inner_prob >= self.mask_threshold).astype(np.uint8) * 255
            if np.any(card_mask):
                if not np.any(inner_mask):
                    inner_mask = _create_inner_mask_from_card_mask(card_mask)
                return card_mask, inner_mask
        if primary.ndim == 4 and primary.shape[1] == 1:
            card_prob = self._unletterbox_prob(
                np.asarray(primary[0, 0], dtype=np.float32),
                orig_h,
                orig_w,
                letterbox,
            )
            card_mask = (card_prob >= self.mask_threshold).astype(np.uint8) * 255
            if np.any(card_mask):
                return card_mask, _create_inner_mask_from_card_mask(card_mask)
        return None

    def segment(self, image: NDArray[np.uint8]) -> SegmentationOutput:
        h, w = image.shape[:2]
        blob, meta = self._preprocess_letterbox(image)
        outputs = self.session.run(None, {self.input_name: blob})
        decoded = self._decode_masks(outputs, h, w, letterbox=meta)
        if decoded is None:
            logger.warning(
                "ONNX segmentation вернула пустую/неподдерживаемую маску; используется фоллбек."
            )
            return self._fallback.segment(image)
        card_mask, inner_mask = decoded
        return SegmentationOutput(
            card_mask=card_mask,
            inner_mask=inner_mask,
            backend_name=f"onnx:{self.model_path.name}",
        )


class FallbackDefectDetector:
    """Детерминированный фоллбек детектора дефектов до обучения `defects.onnx`."""

    def detect(
        self,
        scan_1500x2100: NDArray[np.uint8],
        side: CardSide,
        crops: CardCropsBundle,
    ) -> list[DetectedDefect]:
        _ = (scan_1500x2100, side, crops)
        return []


class OnnxDefectDetector:
    """`onnxruntime`-обертка для `defects.onnx` с обратным маппингом в `NormalizedBBox`."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: list[str] | None = None,
        conf_threshold: float = 0.25,
        nms_iou_threshold: float = 0.45,
        batch_size: int = 8,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.batch_size = max(1, int(batch_size))
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=_build_ort_session_options(),
            providers=providers or _default_ort_providers(),
        )
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        shape = input_meta.shape
        batch_dim = shape[0] if len(shape) >= 1 else 1
        self.supports_dynamic_batch = len(shape) >= 1 and (
            batch_dim is None
            or isinstance(batch_dim, str)
            or (isinstance(batch_dim, int) and batch_dim <= 0)
        )
        self.input_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
        self.input_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 640

    def _preprocess_crop_letterbox(
        self,
        crop_img: NDArray[np.uint8],
    ) -> tuple[NDArray[np.float32], _LetterboxMeta]:
        return _letterbox_image(crop_img, self.input_w, self.input_h)

    def _preprocess_crop(self, crop_img: NDArray[np.uint8]) -> NDArray[np.float32]:
        blob, _ = self._preprocess_crop_letterbox(crop_img)
        return blob

    def _parse_detections(
        self,
        raw_output: NDArray[Any],
        crop: CropRegion,
        side: CardSide,
        *,
        letterbox: _LetterboxMeta | None = None,
    ) -> list[DetectedDefect]:
        arr = np.asarray(raw_output)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[0] == 0:
            return []

        # Поддержка форматов: (N, 6) [x1, y1, x2, y2, conf, cls] или YOLO (4+nc, N)
        if arr.shape[1] == 6:
            rows = arr
        elif arr.shape[0] == 4 + len(DEFECT_CLASS_ORDER):
            preds = arr.T
            class_scores = preds[:, 4:]
            cls_ids = np.argmax(class_scores, axis=1)
            confs = class_scores[np.arange(len(preds)), cls_ids]
            keep = confs >= self.conf_threshold
            if not np.any(keep):
                return []
            preds = preds[keep]
            cls_ids = cls_ids[keep]
            confs = confs[keep]
            boxes_cxcywh = preds[:, :4]
            x1 = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0
            y1 = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0
            x2 = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0
            y2 = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0
            rows = np.column_stack([x1, y1, x2, y2, confs, cls_ids])
        else:
            return []

        if letterbox is not None:
            scale_x = float(letterbox.orig_w) / float(max(1, letterbox.new_w))
            scale_y = float(letterbox.orig_h) / float(max(1, letterbox.new_h))
            offset_x = float(letterbox.left)
            offset_y = float(letterbox.top)
        else:
            scale_x = crop.width / float(self.input_w)
            scale_y = crop.height / float(self.input_h)
            offset_x = 0.0
            offset_y = 0.0

        found: list[DetectedDefect] = []

        for row in rows:
            lx1, ly1, lx2, ly2, conf, cls_idx = (float(v) for v in row[:6])
            if conf < self.conf_threshold:
                continue
            cls_int = int(cls_idx)
            if cls_int < 0 or cls_int >= len(DEFECT_CLASS_ORDER):
                continue

            px1 = (lx1 - offset_x) * scale_x
            py1 = (ly1 - offset_y) * scale_y
            px2 = (lx2 - offset_x) * scale_x
            py2 = (ly2 - offset_y) * scale_y
            if px2 <= px1 or py2 <= py1:
                continue

            try:
                norm_bbox = crop_pixel_bbox_to_normalized(crop, (px1, py1, px2, py2), clip=True)
            except Exception:
                continue

            found.append(
                DetectedDefect(
                    side=side,
                    defect_type=DEFECT_CLASS_ORDER[cls_int],
                    confidence=round(min(1.0, max(0.0, conf)), 4),
                    severity=round(min(1.0, max(0.05, conf)), 4),
                    bbox=norm_bbox,
                )
            )
        return found

    def detect(
        self,
        scan_1500x2100: NDArray[np.uint8],
        side: CardSide,
        crops: CardCropsBundle,
    ) -> list[DetectedDefect]:
        _ = scan_1500x2100
        all_crops = crops.all_crops
        if not all_crops:
            return []

        raw_detections: list[DetectedDefect] = []
        if self.supports_dynamic_batch and self.batch_size > 1 and len(all_crops) > 1:
            for start in range(0, len(all_crops), self.batch_size):
                chunk = all_crops[start : start + self.batch_size]
                preprocessed = [self._preprocess_crop_letterbox(crop.image) for crop in chunk]
                batch_blob = np.ascontiguousarray(
                    np.concatenate([blob for blob, _ in preprocessed], axis=0),
                    dtype=np.float32,
                )
                outputs = self.session.run(None, {self.input_name: batch_blob})
                if not outputs:
                    continue
                batch_out = np.asarray(outputs[0])
                if batch_out.ndim == 3 and batch_out.shape[0] == len(chunk):
                    for idx, (crop, (_, meta)) in enumerate(zip(chunk, preprocessed, strict=True)):
                        raw_detections.extend(
                            self._parse_detections(batch_out[idx], crop, side, letterbox=meta)
                        )
                elif len(chunk) == 1:
                    raw_detections.extend(
                        self._parse_detections(
                            batch_out, chunk[0], side, letterbox=preprocessed[0][1]
                        )
                    )
        else:
            for crop in all_crops:
                blob, meta = self._preprocess_crop_letterbox(crop.image)
                outputs = self.session.run(None, {self.input_name: blob})
                if outputs:
                    raw_detections.extend(
                        self._parse_detections(outputs[0], crop, side, letterbox=meta)
                    )
        return _nms_defects(raw_detections, iou_threshold=self.nms_iou_threshold)


def _bbox_iou(a: NormalizedBBox, b: NormalizedBBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _nms_defects(
    detections: list[DetectedDefect],
    *,
    iou_threshold: float = 0.45,
) -> list[DetectedDefect]:
    kept: list[DetectedDefect] = []
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    for cand in ordered:
        if any(
            existing.side == cand.side
            and existing.defect_type == cand.defect_type
            and _bbox_iou(existing.bbox, cand.bbox) > iou_threshold
            for existing in kept
        ):
            continue
        kept.append(cand)
    return kept


def extract_aggregator_features(
    centering_front: CenteringMetrics,
    centering_back: CenteringMetrics,
    defects: list[DetectedDefect],
) -> NDArray[np.float32]:
    """Строит числовой вектор признаков для LightGBM/ONNX агрегатора грейда."""
    base_feats = [
        centering_front.score_10,
        centering_back.score_10,
        max(centering_front.left_pct, centering_front.right_pct),
        max(centering_front.top_pct, centering_front.bottom_pct),
        max(centering_back.left_pct, centering_back.right_pct),
        max(centering_back.top_pct, centering_back.bottom_pct),
    ]
    defect_feats: list[float] = []
    for side in (CardSide.FRONT, CardSide.BACK):
        for dtype in DEFECT_CLASS_ORDER:
            matched = [d for d in defects if d.side == side and d.defect_type == dtype]
            defect_feats.append(float(len(matched)))
            defect_feats.append(float(sum(d.severity for d in matched)))
            defect_feats.append(float(max((d.severity for d in matched), default=0.0)))
    return np.asarray(base_feats + defect_feats, dtype=np.float32)


def _normalize_grade_probabilities(raw_probs: dict[str, float]) -> dict[str, float]:
    cleaned = {k: max(0.0, float(v)) for k, v in raw_probs.items() if float(v) > 0.0}
    total = sum(cleaned.values())
    if total <= 0.0:
        return {"9": 1.0}
    normalized = {k: round(v / total, 6) for k, v in cleaned.items()}
    diff = round(1.0 - sum(normalized.values()), 6)
    if diff != 0.0 and normalized:
        top_key = max(normalized, key=lambda k: normalized[k])
        normalized[top_key] = round(max(0.0, normalized[top_key] + diff), 6)
    return normalized


def _compute_subgrades_from_defects(
    centering_front: CenteringMetrics,
    centering_back: CenteringMetrics,
    defects: list[DetectedDefect],
) -> SubGrades:
    centering_score = aggregate_centering_subgrade(centering_front, centering_back)

    def _score_for(types: set[DefectType], weight: float = 2.0) -> float:
        penalty = sum(d.severity * weight for d in defects if d.defect_type in types)
        return round(max(1.0, min(10.0, 10.0 - penalty)), 2)

    corners = _score_for({DefectType.CORNER_WEAR, DefectType.WHITENING}, weight=1.6)
    edges = _score_for({DefectType.EDGE_WEAR, DefectType.WHITENING}, weight=1.5)
    surface = _score_for(
        {
            DefectType.SCRATCH,
            DefectType.PRINT_LINE,
            DefectType.DENT,
            DefectType.CREASE,
            DefectType.STAIN,
        },
        weight=2.2,
    )
    return SubGrades(centering=centering_score, corners=corners, edges=edges, surface=surface)


class FallbackGradeAggregator:
    """Детерминированный табличный фоллбек агрегации грейда до обучения LightGBM."""

    def aggregate(
        self,
        centering_front: CenteringMetrics,
        centering_back: CenteringMetrics,
        defects: list[DetectedDefect],
        scale: GradingScale,
    ) -> GradeAggregationOutput:
        _ = scale
        subgrades = _compute_subgrades_from_defects(centering_front, centering_back, defects)
        min_sub = min(subgrades.centering, subgrades.corners, subgrades.edges, subgrades.surface)
        avg_sub = (
            subgrades.centering + subgrades.corners + subgrades.edges + subgrades.surface
        ) / 4.0
        raw_grade = max(1.0, min(10.0, 0.65 * min_sub + 0.35 * avg_sub))
        predicted_grade = round(raw_grade * 2.0) / 2.0

        # Мягкое распределение вокруг predicted_grade на целых баллах [1..10]
        raw_weights: dict[str, float] = {}
        for label in _GRADE_LABELS:
            g = float(label)
            dist = abs(g - raw_grade)
            if dist <= 2.5:
                raw_weights[label] = float(np.exp(-1.35 * (dist**2)))
        probs = _normalize_grade_probabilities(raw_weights)
        return GradeAggregationOutput(
            subgrades=subgrades,
            predicted_grade=predicted_grade,
            grade_probabilities=probs,
        )


class LightGBMGradeAggregator:
    """Обертка для обученного агрегатора грейда (`.onnx` или `.txt` LightGBM)."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self._ort_session: ort.InferenceSession | None = None
        self._lgbm_booster: Any = None
        self._fallback = FallbackGradeAggregator()

        if self.model_path.suffix.lower() == ".onnx":
            self._ort_session = ort.InferenceSession(
                str(self.model_path),
                sess_options=_build_ort_session_options(),
                providers=_default_ort_providers(),
            )
        else:
            import lightgbm as lgb

            self._lgbm_booster = lgb.Booster(model_file=str(self.model_path))

    def aggregate(
        self,
        centering_front: CenteringMetrics,
        centering_back: CenteringMetrics,
        defects: list[DetectedDefect],
        scale: GradingScale,
    ) -> GradeAggregationOutput:
        feats = extract_aggregator_features(centering_front, centering_back, defects).reshape(1, -1)
        subgrades = _compute_subgrades_from_defects(centering_front, centering_back, defects)

        probs_vec: NDArray[np.float64] | None = None
        if self._ort_session is not None:
            input_name = self._ort_session.get_inputs()[0].name
            outputs = self._ort_session.run(None, {input_name: feats})
            if outputs:
                candidate = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
                if candidate.size >= 2:
                    probs_vec = candidate
        elif self._lgbm_booster is not None:
            pred = np.asarray(self._lgbm_booster.predict(feats), dtype=np.float64).reshape(-1)
            if pred.size >= 2:
                probs_vec = pred

        if probs_vec is None:
            return self._fallback.aggregate(centering_front, centering_back, defects, scale)

        labels = _GRADE_LABELS[: len(probs_vec)]
        raw_probs = {label: float(val) for label, val in zip(labels, probs_vec, strict=False)}
        probs = _normalize_grade_probabilities(raw_probs)
        expected = sum(float(k) * v for k, v in probs.items())
        predicted_grade = round(max(1.0, min(10.0, expected)) * 2.0) / 2.0
        return GradeAggregationOutput(
            subgrades=subgrades,
            predicted_grade=predicted_grade,
            grade_probabilities=probs,
        )


def build_segmenter(model_path: Path | None) -> CardSegmenter:
    """Создает ONNX-сегментатор при наличии весов, иначе детерминированный фоллбек."""
    if model_path is not None and model_path.is_file():
        return OnnxCardSegmenter(model_path)
    return FallbackCardSegmenter()


def build_defect_detector(model_path: Path | None) -> DefectDetector:
    """Создает ONNX-детектор дефектов при наличии весов, иначе фоллбек."""
    if model_path is not None and model_path.is_file():
        batch_size = 8
        raw_batch = os.getenv("DEFECTS_BATCH_SIZE", "").strip()
        if raw_batch:
            try:
                parsed = int(raw_batch)
                if parsed >= 1:
                    batch_size = parsed
            except ValueError:
                pass
        return OnnxDefectDetector(model_path, batch_size=batch_size)
    return FallbackDefectDetector()


def build_grade_aggregator(model_path: Path | None) -> GradeAggregator:
    """Создает LightGBM/ONNX-агрегатор грейда при наличии весов, иначе фоллбек."""
    if model_path is not None and model_path.is_file():
        return LightGBMGradeAggregator(model_path)
    return FallbackGradeAggregator()
