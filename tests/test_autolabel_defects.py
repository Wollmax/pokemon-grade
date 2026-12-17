"""Офлайн-тесты для ml/data/autolabel_defects.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.inference import SegmentationOutput
from ml.data.autolabel_defects import (
    autolabel_manifest,
    main,
    resolve_sample_ids_to_annotations,
    severity_float_to_int,
)
from ml.geometry.crops import CardCropsBundle
from shared.contracts import CardSide, DefectType, DetectedDefect, NormalizedBBox


class _FakeSegmenter:
    def segment(self, image: np.ndarray) -> SegmentationOutput:
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[10 : h - 10, 10 : w - 10] = 255
        return SegmentationOutput(card_mask=mask, inner_mask=mask.copy(), backend_name="fake")


class _FakeDefectDetector:
    def detect(
        self,
        scan_1500x2100: np.ndarray,
        side: CardSide,
        crops: CardCropsBundle,
    ) -> list[DetectedDefect]:
        del scan_1500x2100, crops
        return [
            DetectedDefect(
                side=side,
                defect_type=DefectType.CORNER_WEAR,
                confidence=0.82,
                severity=0.5,
                bbox=NormalizedBBox(x1=0.02, y1=0.03, x2=0.12, y2=0.14),
            )
        ]


def _write_card_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((300, 210, 3), 180, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def test_severity_float_to_int_bounds() -> None:
    assert severity_float_to_int(-0.5) == 1
    assert severity_float_to_int(0.0) == 1
    assert severity_float_to_int(0.5) == 3
    assert severity_float_to_int(1.0) == 5
    assert severity_float_to_int(2.0) == 5


def test_autolabel_manifest_and_resolve(tmp_path: Path) -> None:
    ds_dir = tmp_path / "pool"
    _write_card_image(ds_dir / "images" / "1001_front.jpg")
    _write_card_image(ds_dir / "images" / "1001_back.jpg")

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "image": "images/1001_front.jpg",
                "back_image": "images/1001_back.jpg",
                "source_cert_number": "1001",
                "is_slabbed": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_jsonl = tmp_path / "autolabel.jsonl"
    report = autolabel_manifest(
        ds_dir,
        manifest,
        out_jsonl,
        dataset="grade_pool_v1",
        segmenter=_FakeSegmenter(),
        defect_detector=_FakeDefectDetector(),
    )
    assert report.processed_samples == 1
    assert report.sides_processed == 2
    assert report.annotations_written == 2
    assert report.class_counts == {"corner_wear": 2}

    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["front_image_key"] == "datasets/grade_pool_v1/images/1001_front.jpg"
    assert rows[0]["severity"] == 3
    assert rows[0]["annotator"] == "active_learning_v1"
    assert rows[0]["is_verified"] is False

    class _FakeCursor:
        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any) -> None:
            del sql, params

        def fetchall(self) -> list[tuple[str, str]]:
            return [
                (
                    "datasets/grade_pool_v1/images/1001_front.jpg",
                    "11111111-1111-1111-1111-111111111111",
                )
            ]

    class _FakeConn:
        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

    resolved_jsonl = tmp_path / "resolved.jsonl"
    res_stats = resolve_sample_ids_to_annotations(out_jsonl, resolved_jsonl, conn=_FakeConn())
    assert res_stats == {"total": 2, "written": 2, "unmatched": 0}
    resolved_rows = [
        json.loads(line) for line in resolved_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert resolved_rows[0]["sample_id"] == "11111111-1111-1111-1111-111111111111"


def test_cli_main_fallback_models(tmp_path: Path) -> None:
    ds_dir = tmp_path / "pool"
    _write_card_image(ds_dir / "images" / "2001_front.jpg")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"image": "images/2001_front.jpg", "is_slabbed": False}) + "\n",
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "out.jsonl"
    report_json = tmp_path / "report.json"

    code = main(
        [
            "--input-dir",
            str(ds_dir),
            "--manifest",
            str(manifest),
            "--dataset",
            "test_pool",
            "--output",
            str(out_jsonl),
            "--seg-model",
            str(tmp_path / "missing_seg.onnx"),
            "--defects-model",
            str(tmp_path / "missing_defects.onnx"),
            "--report",
            str(report_json),
        ]
    )
    assert code == 0
    assert json.loads(report_json.read_text(encoding="utf-8"))["processed_samples"] == 1
