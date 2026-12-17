"""CLI-скрипт авто-разметки дефектов (active_learning_v1) через ONNX-пайплайн.

Прогоняет ``OnnxCardSegmenter`` + ``rectify_card`` + ``generate_all_crops`` +
``OnnxDefectDetector`` по фото из JSONL-манифеста (например, ``grade_pool_v1`` и
``tag_pool_v1``) и сохраняет нормализованные аннотации [0.0, 1.0] в JSONL.
При наличии доступа к Supabase может сразу сопоставить ``front_image_key`` с
``dataset_samples.id`` и записать строки в ``defect_annotations``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.inference import (
    CardSegmenter,
    DefectDetector,
    OnnxDefectDetector,
    build_segmenter,
)
from ml.data.upload_datasets import dataset_key
from ml.geometry.crops import DEFAULT_EDGE_SEGMENT_LENGTH, generate_all_crops
from ml.geometry.homography import GeometryError, rectify_card
from shared.contracts import CardSide, DetectedDefect

DEFAULT_ANNOTATOR = "active_learning_v1"
DEFAULT_CONF_THRESHOLD = 0.30
DEFAULT_DATASETS_PREFIX = "datasets"


@dataclass(frozen=True, slots=True)
class AutolabelReport:
    """Сводная статистика авто-разметки дефектов."""

    total_samples: int
    processed_samples: int
    sides_processed: int
    sides_failed: int
    annotations_written: int
    class_counts: dict[str, int]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Возвращает JSON-сериализуемый словарь отчёта."""
        return {
            "total_samples": self.total_samples,
            "processed_samples": self.processed_samples,
            "sides_processed": self.sides_processed,
            "sides_failed": self.sides_failed,
            "annotations_written": self.annotations_written,
            "class_counts": self.class_counts,
            "errors": list(self.errors),
        }


def severity_float_to_int(severity: float) -> int:
    """Переводит непрерывную серьёзность [0.0, 1.0] в дискретную 1..5 для PostgreSQL."""
    clamped = min(1.0, max(0.0, float(severity)))
    return min(5, max(1, int(round(clamped * 4.0)) + 1))


def _read_bgr_image(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def detect_side_defects(
    image_path: Path,
    *,
    side: CardSide,
    is_slabbed: bool,
    segmenter: CardSegmenter,
    defect_detector: DefectDetector,
) -> list[DetectedDefect]:
    """Сегментирует, выпрямляет сторону карты и возвращает список найденных дефектов."""
    bgr = _read_bgr_image(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {image_path}")

    seg = segmenter.segment(bgr)
    rectified = rectify_card(bgr, card_mask=seg.card_mask, is_slabbed=is_slabbed)
    crops = generate_all_crops(
        rectified.warped_image,
        edge_segment_length=DEFAULT_EDGE_SEGMENT_LENGTH,
    )
    return defect_detector.detect(rectified.warped_image, side=side, crops=crops)


def autolabel_manifest(
    input_dir: Path,
    manifest_path: Path,
    output_jsonl: Path,
    *,
    dataset: str,
    segmenter: CardSegmenter,
    defect_detector: DefectDetector,
    prefix: str = DEFAULT_DATASETS_PREFIX,
    annotator: str = DEFAULT_ANNOTATOR,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    limit: int | None = None,
) -> AutolabelReport:
    """Прогоняет детектор дефектов по манифесту и сохраняет аннотации в JSONL."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Манифест не найден: {manifest_path}")

    rows: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        rows.append(json.loads(text))
        if limit is not None and len(rows) >= limit:
            break

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    processed_samples = 0
    sides_processed = 0
    sides_failed = 0
    annotations_written = 0
    class_counts: dict[str, int] = {}
    errors: list[str] = []

    with output_jsonl.open("w", encoding="utf-8") as out_f:
        for idx, row in enumerate(rows, start=1):
            rel_front = str(row.get("image") or "").strip()
            if not rel_front:
                sides_failed += 1
                continue
            front_key = dataset_key(dataset, rel_front, prefix=prefix)
            cert = row.get("source_cert_number")
            is_slabbed = bool(row.get("is_slabbed", True))

            side_entries: list[tuple[CardSide, str]] = [(CardSide.FRONT, rel_front)]
            rel_back = str(row.get("back_image") or "").strip()
            if rel_back:
                side_entries.append((CardSide.BACK, rel_back))

            sample_had_ok = False
            for side, rel_path in side_entries:
                img_path = input_dir / rel_path
                try:
                    defects = detect_side_defects(
                        img_path,
                        side=side,
                        is_slabbed=is_slabbed,
                        segmenter=segmenter,
                        defect_detector=defect_detector,
                    )
                except (FileNotFoundError, GeometryError, ValueError, RuntimeError) as exc:
                    sides_failed += 1
                    if len(errors) < 50:
                        errors.append(f"{rel_path}: {exc}")
                    continue

                sides_processed += 1
                sample_had_ok = True
                for defect in defects:
                    if float(defect.confidence) < conf_threshold:
                        continue
                    record = {
                        "front_image_key": front_key,
                        "source_cert_number": cert,
                        "side": defect.side.value,
                        "defect_type": defect.defect_type.value,
                        "severity": severity_float_to_int(defect.severity),
                        "confidence": round(float(defect.confidence), 4),
                        "bbox": {
                            "x1": round(float(defect.bbox.x1), 6),
                            "y1": round(float(defect.bbox.y1), 6),
                            "x2": round(float(defect.bbox.x2), 6),
                            "y2": round(float(defect.bbox.y2), 6),
                        },
                        "annotator": annotator,
                        "is_verified": False,
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    annotations_written += 1
                    d_name = defect.defect_type.value
                    class_counts[d_name] = class_counts.get(d_name, 0) + 1

            if sample_had_ok:
                processed_samples += 1

            if idx % 100 == 0:
                print(
                    f"[autolabel] {idx}/{len(rows)} samples, annotations={annotations_written}",
                    file=sys.stderr,
                    flush=True,
                )

    return AutolabelReport(
        total_samples=len(rows),
        processed_samples=processed_samples,
        sides_processed=sides_processed,
        sides_failed=sides_failed,
        annotations_written=annotations_written,
        class_counts=dict(sorted(class_counts.items())),
        errors=tuple(errors),
    )


def resolve_sample_ids_to_annotations(
    autolabel_jsonl: Path,
    resolved_jsonl: Path,
    *,
    conn: Any,
) -> dict[str, int]:
    """Сопоставляет ``front_image_key`` с ``dataset_samples.id`` и пишет JSONL с ``sample_id``."""
    raw_rows = [
        json.loads(line)
        for line in autolabel_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    keys = sorted({str(r["front_image_key"]) for r in raw_rows if r.get("front_image_key")})
    key_to_id: dict[str, str] = {}
    chunk_size = 100
    with conn.cursor() as cur:
        for i in range(0, len(keys), chunk_size):
            batch = keys[i : i + chunk_size]
            cur.execute(
                "SELECT front_image_key, id::text FROM dataset_samples "
                "WHERE front_image_key = ANY(%s::text[])",
                (batch,),
            )
            for fkey, sid in cur.fetchall():
                key_to_id[str(fkey)] = str(sid)

    written = 0
    unmatched = 0
    resolved_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with resolved_jsonl.open("w", encoding="utf-8") as out_f:
        for row in raw_rows:
            sid = key_to_id.get(str(row.get("front_image_key") or ""))
            if not sid:
                unmatched += 1
                continue
            resolved = {
                "sample_id": sid,
                "side": row["side"],
                "defect_type": row["defect_type"],
                "severity": row["severity"],
                "bbox": row["bbox"],
                "annotator": row.get("annotator", DEFAULT_ANNOTATOR),
                "is_verified": bool(row.get("is_verified", False)),
            }
            out_f.write(json.dumps(resolved, ensure_ascii=False) + "\n")
            written += 1

    return {"total": len(raw_rows), "written": written, "unmatched": unmatched}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Авто-разметка дефектов через ONNX-модели (active_learning_v1).",
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Папка датасета.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL-манифест образцов.")
    parser.add_argument("--dataset", type=str, required=True, help="Имя датасета в B2.")
    parser.add_argument("--output", type=Path, required=True, help="Выходной JSONL аннотаций.")
    parser.add_argument("--seg-model", type=Path, required=True, help="Путь к segmentation.onnx.")
    parser.add_argument("--defects-model", type=Path, required=True, help="Путь к defects.onnx.")
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help="Порог уверенности детектора дефектов.",
    )
    parser.add_argument("--prefix", type=str, default=DEFAULT_DATASETS_PREFIX, help="Префикс B2.")
    parser.add_argument("--annotator", type=str, default=DEFAULT_ANNOTATOR, help="Поле annotator.")
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число образцов.")
    parser.add_argument("--report", type=Path, default=None, help="Путь к JSON-отчёту.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")

    args = _build_parser().parse_args(argv)
    segmenter = build_segmenter(args.seg_model)
    if args.defects_model is not None and args.defects_model.is_file():
        defect_detector: DefectDetector = OnnxDefectDetector(
            args.defects_model,
            conf_threshold=args.conf,
        )
    else:
        from backend.app.inference import build_defect_detector

        defect_detector = build_defect_detector(args.defects_model)

    report = autolabel_manifest(
        args.input_dir,
        args.manifest,
        args.output,
        dataset=args.dataset,
        segmenter=segmenter,
        defect_detector=defect_detector,
        prefix=args.prefix,
        annotator=args.annotator,
        conf_threshold=args.conf,
        limit=args.limit,
    )
    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    print(payload)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    return 0 if report.processed_samples > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
