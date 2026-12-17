"""Проверка, smoke-тест LightGBMGradeAggregator и публикация в Backblaze B2 / model_runs."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.app.db import get_db_connection
from backend.app.inference import LightGBMGradeAggregator
from ml.geometry.centering import score_centering
from shared.contracts import (
    CardSide,
    CenteringMetrics,
    DefectType,
    DetectedDefect,
    GradingScale,
    NormalizedBBox,
)
from shared.storage import ObjectStorageClient

logger = logging.getLogger(__name__)

DEFAULT_MODEL_TXT_PATH = Path("runs/aggregator/lgbm_v01/grade_aggregator.txt")
DEFAULT_SUMMARY_PATH = Path("runs/aggregator/lgbm_v01/train_summary.json")
PRODUCTION_QWK_THRESHOLD = 0.75
PRODUCTION_WITHIN_1_THRESHOLD = 0.85


@dataclass(frozen=True, slots=True)
class AggregatorSmokeResult:
    """Результат проверки контракта и поведения LightGBMGradeAggregator."""

    model_path: Path
    clean_card_grade: float
    damaged_card_grade: float
    clean_prob_sum: float
    damaged_prob_sum: float
    latency_ms: float


def run_aggregator_smoke_test(model_path: Path) -> AggregatorSmokeResult:
    """Проверяет `LightGBMGradeAggregator` на эталонной (PSA 10) и дефектной картах."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Модель LightGBM не найдена: {model_path}")

    aggregator = LightGBMGradeAggregator(model_path)

    clean_front = CenteringMetrics(
        side=CardSide.FRONT,
        left_pct=50.5,
        right_pct=49.5,
        top_pct=51.0,
        bottom_pct=49.0,
        score_10=score_centering(51.0, side=CardSide.FRONT, scale=GradingScale.PSA),
    )
    clean_back = CenteringMetrics(
        side=CardSide.BACK,
        left_pct=52.0,
        right_pct=48.0,
        top_pct=51.0,
        bottom_pct=49.0,
        score_10=score_centering(52.0, side=CardSide.BACK, scale=GradingScale.PSA),
    )

    damaged_front = CenteringMetrics(
        side=CardSide.FRONT,
        left_pct=70.0,
        right_pct=30.0,
        top_pct=68.0,
        bottom_pct=32.0,
        score_10=score_centering(70.0, side=CardSide.FRONT, scale=GradingScale.PSA),
    )
    damaged_back = CenteringMetrics(
        side=CardSide.BACK,
        left_pct=76.0,
        right_pct=24.0,
        top_pct=75.0,
        bottom_pct=25.0,
        score_10=score_centering(76.0, side=CardSide.BACK, scale=GradingScale.PSA),
    )
    bbox = NormalizedBBox(x1=0.05, y1=0.05, x2=0.15, y2=0.15)
    defects = [
        DetectedDefect(
            side=CardSide.FRONT,
            defect_type=DefectType.CREASE,
            confidence=0.92,
            severity=0.85,
            bbox=bbox,
        ),
        DetectedDefect(
            side=CardSide.BACK,
            defect_type=DefectType.WHITENING,
            confidence=0.88,
            severity=0.75,
            bbox=bbox,
        ),
        DetectedDefect(
            side=CardSide.FRONT,
            defect_type=DefectType.SCRATCH,
            confidence=0.81,
            severity=0.70,
            bbox=bbox,
        ),
    ]

    t0 = time.perf_counter()
    clean_out = aggregator.aggregate(clean_front, clean_back, [], GradingScale.PSA)
    damaged_out = aggregator.aggregate(damaged_front, damaged_back, defects, GradingScale.PSA)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    clean_sum = sum(clean_out.grade_probabilities.values())
    damaged_sum = sum(damaged_out.grade_probabilities.values())
    if not math.isclose(clean_sum, 1.0, abs_tol=1e-3):
        raise RuntimeError(f"Сумма вероятностей чистой карты != 1.0: {clean_sum}")
    if not math.isclose(damaged_sum, 1.0, abs_tol=1e-3):
        raise RuntimeError(f"Сумма вероятностей дефектной карты != 1.0: {damaged_sum}")
    if clean_out.predicted_grade <= damaged_out.predicted_grade:
        raise RuntimeError(
            f"Нарушена монотонность грейда: clean={clean_out.predicted_grade} <= "
            f"damaged={damaged_out.predicted_grade}"
        )

    return AggregatorSmokeResult(
        model_path=model_path,
        clean_card_grade=clean_out.predicted_grade,
        damaged_card_grade=damaged_out.predicted_grade,
        clean_prob_sum=round(clean_sum, 6),
        damaged_prob_sum=round(damaged_sum, 6),
        latency_ms=latency_ms,
    )


def register_aggregator_model_run(
    *,
    version_tag: str,
    artifact_s3_key: str,
    metrics: dict[str, Any],
    hyperparams: dict[str, Any],
    trained_by: str = "lead_pc_4070",
    is_production: bool = False,
) -> str:
    """Регистрирует модель агрегатора грейда в таблице `model_runs` (Supabase)."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            if is_production:
                cur.execute(
                    """
                    UPDATE model_runs
                    SET is_production = FALSE
                    WHERE model_stage = 'grade_aggregator' AND is_production = TRUE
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
                VALUES ('grade_aggregator', %s, %s, %s, %s::jsonb, %s::jsonb, %s)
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


def _load_summary(summary_path: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    if not summary_path.is_file():
        return "unknown", {}, {}
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    data_source = str(payload.get("data_source", "unknown"))
    metrics = dict(payload.get("metrics") or {})
    hyperparams = dict(payload.get("hyperparams") or {})
    return data_source, metrics, hyperparams


def should_promote_to_production(data_source: str, metrics: dict[str, Any]) -> bool:
    """Модель переводится в Production только на реальном манифесте и при QWK/±1 выше порога."""
    if data_source != "manifest":
        return False
    qwk = float(metrics.get("qwk", 0.0))
    within_1 = float(metrics.get("within_1_acc", 0.0))
    return qwk >= PRODUCTION_QWK_THRESHOLD and within_1 >= PRODUCTION_WITHIN_1_THRESHOLD


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Проверка LightGBM-агрегатора и публикация в Backblaze B2 / model_runs."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_TXT_PATH)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--version-tag", type=str, default="grade-lgbm-v0.1")
    parser.add_argument("--trained-by", type=str, default="lead_pc_4070")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--skip-db", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    smoke = run_aggregator_smoke_test(args.model_path)
    print(
        f"Smoke OK: clean={smoke.clean_card_grade} (sum={smoke.clean_prob_sum}), "
        f"damaged={smoke.damaged_card_grade} (sum={smoke.damaged_prob_sum}), "
        f"latency_ms={smoke.latency_ms}"
    )

    data_source, metrics, hyperparams = _load_summary(args.summary_json)
    metrics["smoke_latency_ms"] = smoke.latency_ms
    is_production = should_promote_to_production(data_source, metrics)
    s3_key = f"models/grade_aggregator/{args.version_tag}{args.model_path.suffix}"

    if not args.skip_upload:
        storage = ObjectStorageClient()
        uploaded_key = storage.upload_file(args.model_path, s3_key)
        print(f"Uploaded to B2: s3://{storage.bucket_name}/{uploaded_key}")

    if not args.skip_db:
        run_id = register_aggregator_model_run(
            version_tag=args.version_tag,
            artifact_s3_key=s3_key,
            metrics=metrics,
            hyperparams=hyperparams,
            trained_by=args.trained_by,
            is_production=is_production,
        )
        print(
            f"Registered in model_runs: id={run_id}, version_tag={args.version_tag}, "
            f"data_source={data_source}, is_production={is_production}"
        )


if __name__ == "__main__":
    main()
