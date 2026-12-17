"""Юнит-тесты подготовки датасета признаков, обучения LightGBM-агрегатора и интеграции."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.app.inference import (
    FallbackCardSegmenter,
    FallbackDefectDetector,
    LightGBMGradeAggregator,
    extract_aggregator_features,
)
from backend.app.pipeline import GradingPipeline
from ml.data.build_aggregator_dataset import (
    AGGREGATOR_FEATURE_NAMES,
    build_bootstrap_synthetic_dataset,
    build_dataset_from_manifest,
    grade_to_class_index,
    record_to_feature_row,
)
from ml.data.split_manifest import DefectAnnotationRecord, ManifestRecord
from ml.export.export_aggregator import (
    run_aggregator_smoke_test,
    should_promote_to_production,
)
from ml.train.train_aggregator import (
    evaluate_grade_predictions,
    load_aggregator_config,
    train_aggregator,
)
from shared.contracts import (
    CardSide,
    CenteringMetrics,
    DefectType,
    DetectedDefect,
    GradingResult,
    NormalizedBBox,
)


def test_feature_names_match_extract_aggregator_features() -> None:
    c_front = CenteringMetrics(
        side=CardSide.FRONT,
        left_pct=52.0,
        right_pct=48.0,
        top_pct=51.0,
        bottom_pct=49.0,
        score_10=10.0,
    )
    c_back = CenteringMetrics(
        side=CardSide.BACK,
        left_pct=55.0,
        right_pct=45.0,
        top_pct=53.0,
        bottom_pct=47.0,
        score_10=10.0,
    )
    vec = extract_aggregator_features(c_front, c_back, [])
    assert len(AGGREGATOR_FEATURE_NAMES) == len(vec) == 54
    assert grade_to_class_index(10.0) == 0
    assert grade_to_class_index(9.0) == 1
    assert grade_to_class_index(1.0) == 9


def test_record_to_feature_row_and_manifest_dataset(tmp_path: Path) -> None:
    bbox = NormalizedBBox(x1=0.1, y1=0.1, x2=0.2, y2=0.2)
    records = [
        ManifestRecord(
            id="s1",
            group_key="g1",
            source="psa_cert",
            is_slabbed=True,
            front_image_key="datasets/psa/s1_f.jpg",
            ground_truth_grade=9.0,
            subgrade_centering=9.5,
            split="train",
            defect_count=1,
            defects=[
                DefectAnnotationRecord(
                    id="d1",
                    side=CardSide.BACK,
                    defect_type=DefectType.WHITENING,
                    severity=3,
                    bbox=bbox,
                    annotator="manual",
                )
            ],
        ),
        ManifestRecord(
            id="s2",
            group_key="g2",
            source="psa_cert",
            is_slabbed=True,
            front_image_key="datasets/psa/s2_f.jpg",
            ground_truth_grade=10.0,
            subgrade_centering=10.0,
            split="val",
        ),
        ManifestRecord(
            id="s3",
            group_key="g3",
            source="psa_cert",
            is_slabbed=True,
            front_image_key="datasets/psa/s3_f.jpg",
            ground_truth_grade=7.0,
            subgrade_centering=8.0,
            split="test",
        ),
    ]

    row_s1 = record_to_feature_row(records[0])
    assert row_s1["target_class"] == 1
    assert row_s1["back_whitening_count"] == pytest.approx(1.0)
    assert row_s1["back_whitening_sum_sev"] == pytest.approx(0.6)
    assert row_s1["front_whitening_count"] == pytest.approx(0.0)

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(rec.model_dump_json() for rec in records) + "\n",
        encoding="utf-8",
    )
    stats = build_dataset_from_manifest(manifest_path, output_dir=tmp_path / "agg_ds")
    assert stats.data_source == "manifest"
    assert stats.feature_count == 54
    assert stats.split_counts == {"train": 1, "val": 1, "test": 1}

    # Проверка защиты от утечки group_key между сплитами
    leak_records = [
        records[0],
        records[1].model_copy(update={"group_key": "g1", "split": "val"}),
    ]
    leak_path = tmp_path / "leak.jsonl"
    leak_path.write_text(
        "\n".join(rec.model_dump_json() for rec in leak_records) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Утечка"):
        build_dataset_from_manifest(leak_path, output_dir=tmp_path / "leak_ds")


def test_load_aggregator_yaml_and_evaluate_metrics() -> None:
    cfg = load_aggregator_config(Path("ml/configs/grade_aggregator_lgbm.yaml"))
    assert cfg["objective"] == "multiclass"
    assert cfg["num_class"] == 10

    y_true = np.array([10.0, 9.0, 7.0, 4.0], dtype=np.float64)
    probs = np.zeros((4, 10), dtype=np.float64)
    probs[0, 0] = 0.9  # 10
    probs[1, 1] = 0.9  # 9
    probs[2, 3] = 0.9  # 7
    probs[3, 6] = 0.9  # 4
    probs += 0.01
    metrics = evaluate_grade_predictions(y_true, probs)
    assert metrics["qwk"] > 0.95
    assert metrics["within_1_acc"] == pytest.approx(1.0)
    assert metrics["exact_acc"] == pytest.approx(1.0)


def test_train_export_and_pipeline_integration_with_bootstrap(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    out_dir = tmp_path / "model"
    stats = build_bootstrap_synthetic_dataset(
        output_dir=ds_dir,
        train_count=300,
        val_count=80,
        test_count=80,
        seed=7,
    )
    assert stats.data_source == "bootstrap_synthetic"
    assert stats.split_counts == {"train": 300, "val": 80, "test": 80}

    summary = train_aggregator(
        Path("ml/configs/grade_aggregator_lgbm.yaml"),
        data_dir_override=ds_dir,
        output_dir_override=out_dir,
    )
    assert summary.model_txt_path.is_file()
    assert summary.metrics["qwk"] > 0.70
    assert summary.metrics["within_1_acc"] >= 0.70
    assert summary.metrics["test_qwk"] > 0.70

    # Bootstrap-модель никогда не допускается в Production
    assert (
        should_promote_to_production(summary.data_source, {"qwk": 0.90, "within_1_acc": 0.92})
        is False
    )
    assert should_promote_to_production("manifest", {"qwk": 0.90, "within_1_acc": 0.92}) is True
    assert should_promote_to_production("manifest", {"qwk": 0.60, "within_1_acc": 0.92}) is False

    smoke = run_aggregator_smoke_test(summary.model_txt_path)
    assert smoke.clean_card_grade > smoke.damaged_card_grade
    assert smoke.clean_prob_sum == pytest.approx(1.0, abs=1e-3)

    # Проверяем прямую работу внутри GradingPipeline
    pipeline = GradingPipeline(
        segmenter=FallbackCardSegmenter(),
        defect_detector=FallbackDefectDetector(),
        grade_aggregator=LightGBMGradeAggregator(summary.model_txt_path),
        enable_catalog_lookup=False,
    )
    card_img = np.full((600, 420, 3), 140, dtype=np.uint8)
    result = pipeline.grade_card(card_img, card_img)
    assert isinstance(result, GradingResult)
    assert 1.0 <= result.predicted_grade <= 10.0
    assert sum(result.grade_probabilities.values()) == pytest.approx(1.0, abs=1e-3)

    saved_summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["data_source"] == "bootstrap_synthetic"
    assert isinstance(
        DetectedDefect(
            side=CardSide.FRONT,
            defect_type=DefectType.WHITENING,
            confidence=0.9,
            severity=0.5,
            bbox=NormalizedBBox(x1=0.1, y1=0.1, x2=0.2, y2=0.2),
        ),
        DetectedDefect,
    )
