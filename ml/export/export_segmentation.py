"""Экспорт YOLOv11s-seg в ONNX, smoke-тест с OnnxCardSegmenter и регистрация в B2/Supabase."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.db import get_db_connection
from backend.app.inference import OnnxCardSegmenter
from ml.geometry.homography import CANONICAL_HEIGHT, CANONICAL_WIDTH, rectify_card
from shared.storage import ObjectStorageClient

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS_PATH = Path("runs/segment/yolo11s_card_seg/weights/best.pt")
DEFAULT_ONNX_PATH = Path("runs/segment/yolo11s_card_seg/weights/segmentation.onnx")
DEFAULT_SUMMARY_PATH = Path("runs/segment/yolo11s_card_seg/train_summary.json")
PRODUCTION_MAP50_THRESHOLD = 0.95


@dataclass(frozen=True, slots=True)
class SmokeTestResult:
    """Результат smoke-теста экспортированной ONNX-модели на реальном фото."""

    image_path: Path
    backend_name: str
    card_mask_pixels: int
    warped_shape: tuple[int, ...]
    latency_ms: float


def export_yolo_to_onnx(
    weights_path: Path,
    output_onnx_path: Path,
    *,
    imgsz: int = 640,
    opset: int = 17,
    simplify: bool = True,
) -> Path:
    """Экспортирует `.pt` веса YOLOv11s-seg в ONNX (`opset=17`, `simplify=True`)."""
    from ultralytics import YOLO

    if not weights_path.is_file():
        raise FileNotFoundError(f"Файл весов не найден: {weights_path}")

    model = YOLO(str(weights_path))
    exported = model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=simplify)
    exported_path = Path(str(exported))
    if not exported_path.is_file():
        raise FileNotFoundError(f"ONNX-файл после экспорта не найден: {exported_path}")

    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != output_onnx_path.resolve():
        shutil.copy2(exported_path, output_onnx_path)
    logger.info("Экспортирован ONNX: %s", output_onnx_path)
    return output_onnx_path


def run_smoke_test(
    onnx_path: Path,
    sample_image_path: Path,
    *,
    providers: list[str] | None = None,
) -> SmokeTestResult:
    """Выполняет smoke-прогон OnnxCardSegmenter + rectify_card на реальном изображении."""
    if not sample_image_path.is_file():
        raise FileNotFoundError(f"Тестовое изображение не найдено: {sample_image_path}")

    image_bgr = cv2.imread(str(sample_image_path), cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError(f"Не удалось прочитать изображение: {sample_image_path}")

    segmenter = OnnxCardSegmenter(onnx_path, providers=providers)
    # Прогрев сессии ONNX Runtime перед замером latency
    _ = segmenter.segment(image_bgr)

    t0 = time.perf_counter()
    seg_out = segmenter.segment(image_bgr)
    rectified = rectify_card(
        image_bgr,
        card_mask=seg_out.card_mask,
        inner_mask=seg_out.inner_mask,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not seg_out.backend_name.startswith("onnx:"):
        raise RuntimeError(
            f"Smoke-тест упал в фоллбек ({seg_out.backend_name}) вместо ONNX-инференса."
        )
    mask_pixels = int(np.count_nonzero(seg_out.card_mask))
    if mask_pixels == 0:
        raise RuntimeError("OnnxCardSegmenter вернул пустую маску карты.")
    if rectified.warped_image.shape[:2] != (CANONICAL_HEIGHT, CANONICAL_WIDTH):
        raise RuntimeError(
            f"Неожиданный размер выпрямленного скана: {rectified.warped_image.shape}"
        )

    return SmokeTestResult(
        image_path=sample_image_path,
        backend_name=seg_out.backend_name,
        card_mask_pixels=mask_pixels,
        warped_shape=tuple(int(d) for d in rectified.warped_image.shape),
        latency_ms=latency_ms,
    )


def register_model_run(
    *,
    version_tag: str,
    artifact_s3_key: str,
    metrics: dict[str, Any],
    hyperparams: dict[str, Any],
    trained_by: str = "lead_pc_4070",
    is_production: bool = False,
) -> str:
    """Регистрирует обученную модель в таблице `model_runs` (Supabase/PostgreSQL)."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            if is_production:
                cur.execute(
                    """
                    UPDATE model_runs
                    SET is_production = FALSE
                    WHERE model_stage = 'segmentation' AND is_production = TRUE
                    """
                )
            cur.execute(
                """
                INSERT INTO model_runs (
                    model_stage,
                    version_tag,
                    trained_by,
                    artifact_s3_key,
                    metrics_json,
                    hyperparams_json,
                    is_production
                )
                VALUES ('segmentation', %s, %s, %s, %s::jsonb, %s::jsonb, %s)
                ON CONFLICT (version_tag) DO UPDATE SET
                    trained_by = EXCLUDED.trained_by,
                    artifact_s3_key = EXCLUDED.artifact_s3_key,
                    metrics_json = EXCLUDED.metrics_json,
                    hyperparams_json = EXCLUDED.hyperparams_json,
                    is_production = EXCLUDED.is_production
                RETURNING id::text
                """,
                (
                    version_tag,
                    trained_by,
                    artifact_s3_key,
                    json.dumps(metrics, ensure_ascii=False),
                    json.dumps(hyperparams, ensure_ascii=False),
                    is_production,
                ),
            )
            row = cur.fetchone()
            conn.commit()
    assert row is not None
    return str(row[0])


def _load_summary(summary_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if not summary_path.is_file():
        return {}, {}
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = dict(payload.get("metrics") or {})
    hyperparams = dict(payload.get("hyperparams") or {})
    return metrics, hyperparams


def _find_default_sample_image() -> Path | None:
    for split in ("test", "val"):
        img_dir = Path("data/processed/segmentation_yolo") / split / "images"
        if img_dir.is_dir():
            for candidate in sorted(img_dir.iterdir()):
                if candidate.is_file():
                    return candidate
    return None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Экспорт YOLOv11s-seg в ONNX, smoke-тест и публикация в B2 / model_runs."
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--output-onnx", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--sample-image", type=Path, default=None)
    parser.add_argument("--version-tag", type=str, default="seg-yolo11s-v0.1")
    parser.add_argument("--trained-by", type=str, default="lead_pc_4070")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--skip-db", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    onnx_path = export_yolo_to_onnx(
        args.weights,
        args.output_onnx,
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=True,
    )

    sample_image = args.sample_image or _find_default_sample_image()
    if sample_image is None:
        raise FileNotFoundError("Не найдено изображение для smoke-теста; передайте --sample-image.")
    smoke = run_smoke_test(onnx_path, sample_image)
    print(
        f"Smoke OK: backend={smoke.backend_name}, mask_px={smoke.card_mask_pixels}, "
        f"warped={smoke.warped_shape}, latency_ms={smoke.latency_ms}"
    )

    metrics, hyperparams = _load_summary(args.summary_json)
    metrics["smoke_latency_ms"] = smoke.latency_ms

    map50_val = float(metrics.get("mAP50(M)", 0.0))
    is_production = map50_val >= PRODUCTION_MAP50_THRESHOLD
    s3_key = f"models/segmentation/{args.version_tag}.onnx"

    if not args.skip_upload:
        storage = ObjectStorageClient()
        uploaded_key = storage.upload_file(onnx_path, s3_key)
        print(f"Uploaded to B2: s3://{storage.bucket_name}/{uploaded_key}")

    if not args.skip_db:
        run_id = register_model_run(
            version_tag=args.version_tag,
            artifact_s3_key=s3_key,
            metrics=metrics,
            hyperparams=hyperparams,
            trained_by=args.trained_by,
            is_production=is_production,
        )
        print(
            f"Registered in model_runs: id={run_id}, version_tag={args.version_tag}, "
            f"is_production={is_production}, mAP50(M)={map50_val}"
        )


if __name__ == "__main__":
    main()
