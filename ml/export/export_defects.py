"""Экспорт YOLOv11m детектора дефектов в ONNX, smoke-тест GradingPipeline и публикация в B2/DB."""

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
import onnxruntime as ort

from backend.app.db import get_db_connection
from backend.app.inference import (
    DEFECT_CLASS_ORDER,
    FallbackGradeAggregator,
    OnnxCardSegmenter,
    OnnxDefectDetector,
)
from backend.app.model_registry import ModelRegistry, ModelStage
from backend.app.pipeline import GradingPipeline
from shared.contracts import GradingResult
from shared.storage import ObjectStorageClient

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS_PATH = Path("runs/detect/yolo11m_defects/weights/best.pt")
DEFAULT_ONNX_PATH = Path("runs/detect/yolo11m_defects/weights/defects.onnx")
DEFAULT_SUMMARY_PATH = Path("runs/detect/yolo11m_defects/train_summary.json")
PRODUCTION_MAP50_THRESHOLD = 0.50


@dataclass(frozen=True, slots=True)
class DefectsSmokeResult:
    """Результат сквозного smoke-теста GradingPipeline (seg + defects)."""

    front_image_path: Path
    back_image_path: Path
    model_bundle_version: str
    defects_count: int
    defect_classes_found: tuple[str, ...]
    predicted_grade: float
    latency_ms: float


def export_defects_to_onnx(
    weights_path: Path,
    output_onnx_path: Path,
    *,
    imgsz: int = 640,
    opset: int = 17,
    simplify: bool = True,
    dynamic: bool = True,
) -> Path:
    """Экспортирует `.pt` веса YOLOv11m в ONNX (`opset=17`, `simplify=True`, `dynamic=True`)."""
    from ultralytics import YOLO

    if not weights_path.is_file():
        raise FileNotFoundError(f"Файл весов не найден: {weights_path}")

    model = YOLO(str(weights_path))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic,
    )
    exported_path = Path(str(exported))
    if not exported_path.is_file():
        raise FileNotFoundError(f"ONNX-файл после экспорта не найден: {exported_path}")

    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != output_onnx_path.resolve():
        shutil.copy2(exported_path, output_onnx_path)

    verify_onnx_defect_contract(output_onnx_path)
    logger.info("Экспортирован ONNX детектора дефектов: %s", output_onnx_path)
    return output_onnx_path


def verify_onnx_defect_contract(
    onnx_path: Path,
    *,
    providers: list[str] | None = None,
) -> tuple[int, ...]:
    """Проверяет, что выход ONNX соответствует 8-классовой схеме `DEFECT_CLASS_ORDER`."""
    session = ort.InferenceSession(
        str(onnx_path),
        providers=providers or ["CPUExecutionProvider"],
    )
    input_meta = session.get_inputs()[0]
    shape = input_meta.shape
    in_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
    in_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 640

    dummy = np.zeros((1, 3, in_h, in_w), dtype=np.float32)
    outputs = session.run(None, {input_meta.name: dummy})
    if not outputs:
        raise RuntimeError(f"ONNX-модель {onnx_path} не вернула ни одного выхода.")

    out_arr = np.asarray(outputs[0])
    expected_channels = 4 + len(DEFECT_CLASS_ORDER)
    if out_arr.ndim != 3 or out_arr.shape[0] != 1 or out_arr.shape[1] != expected_channels:
        raise RuntimeError(
            f"Нарушен контракт ONNX-выхода: ожидалось (1, {expected_channels}, N), "
            f"получено {out_arr.shape}"
        )

    batch_dim = shape[0] if len(shape) >= 1 else 1
    is_dynamic = len(shape) >= 1 and (
        batch_dim is None
        or isinstance(batch_dim, str)
        or (isinstance(batch_dim, int) and batch_dim <= 0)
    )
    if is_dynamic:
        dummy_b2 = np.zeros((2, 3, in_h, in_w), dtype=np.float32)
        outputs_b2 = session.run(None, {input_meta.name: dummy_b2})
        out_b2 = np.asarray(outputs_b2[0]) if outputs_b2 else np.empty((0,))
        if out_b2.ndim != 3 or out_b2.shape[0] != 2 or out_b2.shape[1] != expected_channels:
            raise RuntimeError(
                "Нарушен контракт динамического батча ONNX: "
                f"ожидалось (2, {expected_channels}, N), получено {out_b2.shape}"
            )
    return tuple(int(dim) for dim in out_arr.shape)


def _resolve_seg_model_path(seg_model_path: Path | None) -> Path:
    if seg_model_path is not None:
        if not seg_model_path.is_file():
            raise FileNotFoundError(f"Модель сегментации не найдена: {seg_model_path}")
        return seg_model_path

    bundle = ModelRegistry().load_active_bundle(allow_fallback_on_error=False)
    resolved = bundle.get_path(ModelStage.SEGMENTATION)
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError("Не удалось загрузить продакшн seg-yolo11s из ModelRegistry/B2.")
    return resolved


def run_pipeline_smoke_test(
    defects_onnx_path: Path,
    front_image_path: Path,
    back_image_path: Path,
    *,
    seg_model_path: Path | None = None,
    conf_threshold: float = 0.25,
    providers: list[str] | None = None,
) -> DefectsSmokeResult:
    """Выполняет сквозной smoke-тест `GradingPipeline` (`seg` + `defects.onnx`)."""
    for img_path in (front_image_path, back_image_path):
        if not img_path.is_file():
            raise FileNotFoundError(f"Тестовое изображение не найдено: {img_path}")

    front_bgr = cv2.imread(str(front_image_path), cv2.IMREAD_COLOR)
    back_bgr = cv2.imread(str(back_image_path), cv2.IMREAD_COLOR)
    if front_bgr is None or back_bgr is None:
        raise ValueError("Не удалось прочитать тестовые изображения для smoke-теста.")

    resolved_seg = _resolve_seg_model_path(seg_model_path)
    segmenter = OnnxCardSegmenter(resolved_seg, providers=providers)
    detector = OnnxDefectDetector(
        defects_onnx_path,
        providers=providers,
        conf_threshold=conf_threshold,
    )
    bundle_version = f"segmentation:{resolved_seg.stem}+defect_detector:{defects_onnx_path.stem}"
    pipeline = GradingPipeline(
        segmenter=segmenter,
        defect_detector=detector,
        grade_aggregator=FallbackGradeAggregator(),
        model_bundle_version=bundle_version,
        enable_catalog_lookup=False,
    )

    # Прогрев ONNX-сессий перед замером latency
    _ = pipeline.grade_card(front_bgr, back_bgr)

    t0 = time.perf_counter()
    result = pipeline.grade_card(front_bgr, back_bgr)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not isinstance(result, GradingResult):
        raise RuntimeError("GradingPipeline вернул объект некорректного типа.")

    found_classes = tuple(sorted({d.defect_type.value for d in result.defects}))
    return DefectsSmokeResult(
        front_image_path=front_image_path,
        back_image_path=back_image_path,
        model_bundle_version=result.model_bundle_version,
        defects_count=len(result.defects),
        defect_classes_found=found_classes,
        predicted_grade=result.predicted_grade,
        latency_ms=latency_ms,
    )


def register_defect_model_run(
    *,
    version_tag: str,
    artifact_s3_key: str,
    metrics: dict[str, Any],
    hyperparams: dict[str, Any],
    trained_by: str = "lead_pc_4070",
    is_production: bool = False,
) -> str:
    """Регистрирует модель детекции дефектов в `model_runs` (Supabase/PostgreSQL)."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            if is_production:
                cur.execute(
                    """
                    UPDATE model_runs
                    SET is_production = FALSE
                    WHERE model_stage = 'defect_detector' AND is_production = TRUE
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
                VALUES ('defect_detector', %s, %s, %s, %s::jsonb, %s::jsonb, %s)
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


def _find_default_smoke_pair() -> tuple[Path, Path]:
    candidates: list[Path] = []
    for ds_name in ("group-6-major-project_card-grader", "iapregrading_cardchecker"):
        for split in ("test", "valid"):
            img_dir = Path("data/raw/roboflow") / ds_name / split / "images"
            if img_dir.is_dir():
                for p in sorted(img_dir.iterdir()):
                    if p.is_file():
                        candidates.append(p)
                        if len(candidates) >= 2:
                            return candidates[0], candidates[1]
    raise FileNotFoundError(
        "Не найдены изображения из val/test для сквозного smoke-теста; "
        "передайте --front-image и --back-image."
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Экспорт YOLOv11m в defects.onnx, smoke-тест и публикация в B2 / model_runs."
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--output-onnx", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--seg-model", type=Path, default=None)
    parser.add_argument("--front-image", type=Path, default=None)
    parser.add_argument("--back-image", type=Path, default=None)
    parser.add_argument("--version-tag", type=str, default="defects-yolo11m-v0.1")
    parser.add_argument("--trained-by", type=str, default="lead_pc_4070")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--static", action="store_true", help="Экспортировать со статическим batch=1"
    )
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--skip-db", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    onnx_path = export_defects_to_onnx(
        args.weights,
        args.output_onnx,
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=True,
        dynamic=not args.static,
    )

    if args.front_image is not None and args.back_image is not None:
        front_img, back_img = args.front_image, args.back_image
    else:
        front_img, back_img = _find_default_smoke_pair()

    smoke = run_pipeline_smoke_test(
        onnx_path,
        front_img,
        back_img,
        seg_model_path=args.seg_model,
        conf_threshold=args.conf_threshold,
    )
    print(
        f"Smoke OK: bundle={smoke.model_bundle_version}, defects={smoke.defects_count}, "
        f"classes={list(smoke.defect_classes_found)}, grade={smoke.predicted_grade}, "
        f"latency_ms={smoke.latency_ms}"
    )

    metrics, hyperparams = _load_summary(args.summary_json)
    metrics["smoke_latency_ms"] = smoke.latency_ms
    metrics["smoke_defects_count"] = smoke.defects_count

    map50_val = float(metrics.get("mAP50", 0.0))
    is_production = map50_val >= PRODUCTION_MAP50_THRESHOLD
    s3_key = f"models/defect_detector/{args.version_tag}.onnx"

    if not args.skip_upload:
        storage = ObjectStorageClient()
        uploaded_key = storage.upload_file(onnx_path, s3_key)
        print(f"Uploaded to B2: s3://{storage.bucket_name}/{uploaded_key}")

    if not args.skip_db:
        run_id = register_defect_model_run(
            version_tag=args.version_tag,
            artifact_s3_key=s3_key,
            metrics=metrics,
            hyperparams=hyperparams,
            trained_by=args.trained_by,
            is_production=is_production,
        )
        print(
            f"Registered in model_runs: id={run_id}, version_tag={args.version_tag}, "
            f"is_production={is_production}, mAP50={map50_val}"
        )


if __name__ == "__main__":
    main()
