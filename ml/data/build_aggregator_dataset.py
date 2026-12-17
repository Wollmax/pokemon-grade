"""Подготовка табличного датасета признаков для LightGBM-агрегатора грейдов (Этап 5)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.inference import (
    _GRADE_LABELS,
    DEFECT_CLASS_ORDER,
    extract_aggregator_features,
)
from ml.data.split_manifest import ManifestRecord
from ml.geometry.centering import score_centering
from shared.contracts import (
    CardSide,
    CenteringMetrics,
    DefectType,
    DetectedDefect,
    GradingScale,
    NormalizedBBox,
)

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("data/processed/aggregator")

AGGREGATOR_FEATURE_NAMES: tuple[str, ...] = (
    "front_centering_score_10",
    "back_centering_score_10",
    "front_lr_max_pct",
    "front_tb_max_pct",
    "back_lr_max_pct",
    "back_tb_max_pct",
    *(
        f"{side.value}_{dtype.value}_{stat}"
        for side in (CardSide.FRONT, CardSide.BACK)
        for dtype in DEFECT_CLASS_ORDER
        for stat in ("count", "sum_sev", "max_sev")
    ),
)

GRADE_LABELS: tuple[str, ...] = _GRADE_LABELS


@dataclass(frozen=True, slots=True)
class AggregatorDatasetStats:
    """Итоговая статистика собранного табличного датасета агрегатора."""

    data_source: str
    feature_count: int
    split_counts: dict[str, int]
    grade_distribution: dict[str, dict[str, int]]
    output_dir: Path
    summary_json_path: Path


def grade_to_class_index(grade: float) -> int:
    """Переводит числовой грейд [1.0..10.0] в индекс класса [0..9] (`'10'` -> 0, `'1'` -> 9)."""
    clamped = min(10.0, max(1.0, float(grade)))
    rounded_int = int(min(10, max(1, round(clamped))))
    label = str(rounded_int)
    return GRADE_LABELS.index(label)


def class_index_to_grade(class_idx: int) -> float:
    """Обратный маппинг индекса класса [0..9] в числовой грейд."""
    return float(GRADE_LABELS[class_idx])


def _centering_from_subgrade(
    subgrade_centering: float | None,
    side: CardSide,
) -> CenteringMetrics:
    """Восстанавливает совместимый `CenteringMetrics` из табличного субгрейда."""
    if subgrade_centering is None:
        return CenteringMetrics(
            side=side,
            left_pct=50.0,
            right_pct=50.0,
            top_pct=50.0,
            bottom_pct=50.0,
            score_10=10.0,
        )

    target = min(10.0, max(1.0, float(subgrade_centering)))
    # Подбираем наибольший сдвиг по оси X из таблицы PSA, приближающий target score_10.
    best_major = 50.0
    best_diff = float("inf")
    for major_tenths in range(500, 901, 5):
        major = major_tenths / 10.0
        minor = round(100.0 - major, 2)
        sc = score_centering(major, side=side, scale=GradingScale.PSA)
        diff = abs(sc - target)
        if diff < best_diff:
            best_diff = diff
            best_major = major
            if diff < 0.05:
                break
    minor = round(100.0 - best_major, 2)
    actual_score = score_centering(best_major, side=side, scale=GradingScale.PSA)
    return CenteringMetrics(
        side=side,
        left_pct=best_major,
        right_pct=minor,
        top_pct=50.0,
        bottom_pct=50.0,
        score_10=actual_score,
    )


def load_manifest_records(manifest_path: Path) -> list[ManifestRecord]:
    """Читает записи `ManifestRecord` из `.jsonl` или `.parquet` манифеста."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Файл манифеста не найден: {manifest_path}")

    if manifest_path.suffix.lower() == ".jsonl":
        records: list[ManifestRecord] = []
        for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            records.append(ManifestRecord.model_validate_json(stripped))
        return records

    if manifest_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(manifest_path)
        records = []
        for row_dict in df.to_dict(orient="records"):
            raw_defects = row_dict.get("defects")
            if isinstance(raw_defects, str):
                row_dict["defects"] = json.loads(raw_defects) if raw_defects else []
            elif raw_defects is None or (
                isinstance(raw_defects, float) and math.isnan(raw_defects)
            ):
                row_dict["defects"] = []
            records.append(ManifestRecord.model_validate(row_dict))
        return records

    raise ValueError(f"Неподдерживаемый формат манифеста: {manifest_path.suffix}")


def record_to_feature_row(record: ManifestRecord) -> dict[str, Any]:
    """Преобразует `ManifestRecord` в словарь признаков (`AGGREGATOR_FEATURE_NAMES`) и таргета."""
    c_front = _centering_from_subgrade(record.subgrade_centering, CardSide.FRONT)
    c_back = _centering_from_subgrade(record.subgrade_centering, CardSide.BACK)

    defects = [
        DetectedDefect(
            side=ann.side,
            defect_type=ann.defect_type,
            confidence=1.0 if ann.is_verified else 0.85,
            severity=round(min(1.0, max(0.05, float(ann.severity) / 5.0)), 4),
            bbox=ann.bbox,
        )
        for ann in record.defects
    ]

    vec = extract_aggregator_features(c_front, c_back, defects)
    if len(vec) != len(AGGREGATOR_FEATURE_NAMES):
        raise RuntimeError(
            f"Ожидалось {len(AGGREGATOR_FEATURE_NAMES)} признаков, получено {len(vec)}"
        )

    row: dict[str, Any] = {
        "sample_id": record.id,
        "group_key": record.group_key,
        "split": record.split,
        "ground_truth_grade": float(record.ground_truth_grade),
        "target_class": grade_to_class_index(record.ground_truth_grade),
    }
    for name, val in zip(AGGREGATOR_FEATURE_NAMES, vec, strict=True):
        row[name] = float(val)
    return row


def build_dataset_from_manifest(
    manifest_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    clean_output: bool = True,
) -> AggregatorDatasetStats:
    """Строит табличный датасет признаков по локальному манифесту `split_manifest.py`."""
    records = load_manifest_records(manifest_path)
    if not records:
        raise ValueError(f"Манифест пуст: {manifest_path}")

    seen_groups: dict[str, str] = {}
    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rec in records:
        prev_split = seen_groups.get(rec.group_key)
        if prev_split is not None and prev_split != rec.split:
            raise ValueError(
                f"Утечка данных: group_key={rec.group_key!r} в сплитах {prev_split} и {rec.split}"
            )
        seen_groups[rec.group_key] = rec.split
        rows_by_split[rec.split].append(record_to_feature_row(rec))

    return _write_split_tables(
        rows_by_split,
        output_dir=output_dir,
        data_source="manifest",
        clean_output=clean_output,
        extra_meta={"manifest_path": str(manifest_path)},
    )


def _sample_centering_pair(
    rng: np.random.Generator,
    tier_quality: float,
) -> tuple[CenteringMetrics, CenteringMetrics]:
    """Генерирует согласованные метрики центровки лица и оборота под заданный уровень карты."""
    # tier_quality in [0.0, 1.0]: 1.0 -> идеальная карта (PSA 10), 0.0 -> плохая (PSA 1..4)
    front_dev = float(rng.exponential(scale=1.5 + (1.0 - tier_quality) * 14.0))
    back_dev = float(rng.exponential(scale=2.5 + (1.0 - tier_quality) * 18.0))

    def _make(side: CardSide, dev: float) -> CenteringMetrics:
        major_x = min(90.0, max(50.0, round(50.0 + dev * rng.uniform(0.4, 1.0), 2)))
        major_y = min(90.0, max(50.0, round(50.0 + dev * rng.uniform(0.3, 1.0), 2)))
        minor_x = round(100.0 - major_x, 2)
        minor_y = round(100.0 - major_y, 2)
        sc = score_centering(max(major_x, major_y), side=side, scale=GradingScale.PSA)
        return CenteringMetrics(
            side=side,
            left_pct=major_x,
            right_pct=minor_x,
            top_pct=major_y,
            bottom_pct=minor_y,
            score_10=sc,
        )

    return _make(CardSide.FRONT, front_dev), _make(CardSide.BACK, back_dev)


def _sample_synthetic_defects(
    rng: np.random.Generator,
    tier_quality: float,
) -> list[DetectedDefect]:
    """Генерирует дефекты по обеим сторонам карты в зависимости от качества карты."""
    dummy_bbox = NormalizedBBox(x1=0.05, y1=0.05, x2=0.12, y2=0.12)
    defects: list[DetectedDefect] = []

    # Чем ниже tier_quality, тем больше дефектов и тем выше их серьезность.
    expected_defects = max(0.0, (1.0 - tier_quality) * 7.5 + float(rng.normal(0.0, 0.6)))
    n_defects = int(rng.poisson(lam=max(0.05, expected_defects)))

    if tier_quality >= 0.88:
        # PSA 9-10: либо 0 дефектов, либо редкий слабый whitening/corner_wear
        n_defects = min(n_defects, 1)
        allowed = (DefectType.WHITENING, DefectType.CORNER_WEAR, DefectType.PRINT_LINE)
    elif tier_quality >= 0.65:
        allowed = (
            DefectType.WHITENING,
            DefectType.CORNER_WEAR,
            DefectType.EDGE_WEAR,
            DefectType.SCRATCH,
            DefectType.PRINT_LINE,
        )
    else:
        allowed = DEFECT_CLASS_ORDER

    for _ in range(n_defects):
        dtype = allowed[int(rng.integers(0, len(allowed)))]
        side = CardSide.BACK if float(rng.random()) < 0.62 else CardSide.FRONT
        base_sev = 0.15 + (1.0 - tier_quality) * 0.65 + float(rng.normal(0.0, 0.1))
        if dtype in {DefectType.CREASE, DefectType.DENT}:
            base_sev = max(base_sev, 0.55)
        severity = round(min(1.0, max(0.10, base_sev)), 4)
        defects.append(
            DetectedDefect(
                side=side,
                defect_type=dtype,
                confidence=round(float(rng.uniform(0.55, 0.98)), 4),
                severity=severity,
                bbox=dummy_bbox,
            )
        )
    return defects


def _compute_psa_like_target_grade(
    c_front: CenteringMetrics,
    c_back: CenteringMetrics,
    defects: Sequence[DetectedDefect],
    rng: np.random.Generator,
) -> float:
    """Моделирует итоговый грейд PSA 1..10 по центровке и штрафам дефектов + шум разметчика."""
    centering_sub = min(c_front.score_10, c_back.score_10)

    corner_pen = sum(
        d.severity * 1.65
        for d in defects
        if d.defect_type in {DefectType.CORNER_WEAR, DefectType.WHITENING}
    )
    edge_pen = sum(
        d.severity * 1.45
        for d in defects
        if d.defect_type in {DefectType.EDGE_WEAR, DefectType.WHITENING}
    )
    surface_pen = 0.0
    has_structural = False
    for d in defects:
        if d.defect_type in {DefectType.CREASE, DefectType.DENT}:
            surface_pen += d.severity * 3.4
            has_structural = True
        elif d.defect_type in {DefectType.SCRATCH, DefectType.PRINT_LINE, DefectType.STAIN}:
            surface_pen += d.severity * 2.1

    corners_sub = max(1.0, 10.0 - corner_pen)
    edges_sub = max(1.0, 10.0 - edge_pen)
    surface_sub = max(1.0, 10.0 - surface_pen)

    min_sub = min(centering_sub, corners_sub, edges_sub, surface_sub)
    avg_sub = (centering_sub + corners_sub + edges_sub + surface_sub) / 4.0
    raw_score = 0.70 * min_sub + 0.30 * avg_sub
    if has_structural:
        raw_score = min(raw_score, 6.5)

    noisy = raw_score + float(rng.normal(0.0, 0.30))
    return float(min(10, max(1, int(round(noisy)))))


def build_bootstrap_synthetic_dataset(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    train_count: int = 1800,
    val_count: int = 400,
    test_count: int = 400,
    seed: int = 42,
    clean_output: bool = True,
) -> AggregatorDatasetStats:
    """Генерирует калиброванный bootstrap-датасет признаков для проверки и v0.1 baseline."""
    rng = np.random.default_rng(seed)
    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    split_sizes = (("train", train_count), ("val", val_count), ("test", test_count))
    for split_name, count in split_sizes:
        for idx in range(count):
            # Равномерное покрытие по всем 10 уровням качества карты (от PSA 1 до PSA 10).
            tier_quality = float((idx % 10) / 9.0) * 0.90 + float(rng.uniform(0.0, 0.10))
            tier_quality = min(1.0, max(0.0, tier_quality))
            c_front, c_back = _sample_centering_pair(rng, tier_quality)
            defects = _sample_synthetic_defects(rng, tier_quality)
            gt_grade = _compute_psa_like_target_grade(c_front, c_back, defects, rng)

            vec = extract_aggregator_features(c_front, c_back, defects)
            row: dict[str, Any] = {
                "sample_id": f"bootstrap_{split_name}_{idx:05d}",
                "group_key": f"bootstrap_{split_name}_{idx:05d}",
                "split": split_name,
                "ground_truth_grade": gt_grade,
                "target_class": grade_to_class_index(gt_grade),
            }
            for name, val in zip(AGGREGATOR_FEATURE_NAMES, vec, strict=True):
                row[name] = float(val)
            rows_by_split[split_name].append(row)

    return _write_split_tables(
        rows_by_split,
        output_dir=output_dir,
        data_source="bootstrap_synthetic",
        clean_output=clean_output,
        extra_meta={"seed": seed},
    )


def _write_split_tables(
    rows_by_split: dict[str, list[dict[str, Any]]],
    *,
    output_dir: Path,
    data_source: str,
    clean_output: bool,
    extra_meta: dict[str, Any],
) -> AggregatorDatasetStats:
    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_counts: dict[str, int] = {}
    grade_distribution: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        split_rows = rows_by_split.get(split_name, [])
        df = pd.DataFrame(split_rows)
        if df.empty:
            cols = [
                "sample_id",
                "group_key",
                "split",
                "ground_truth_grade",
                "target_class",
                *AGGREGATOR_FEATURE_NAMES,
            ]
            df = pd.DataFrame(columns=cols)
        df.to_parquet(output_dir / f"{split_name}.parquet", index=False)
        split_counts[split_name] = len(df)
        cnt = Counter(str(int(round(g))) for g in df["ground_truth_grade"].tolist())
        grade_distribution[split_name] = {
            lbl: int(cnt.get(lbl, 0)) for lbl in GRADE_LABELS if cnt.get(lbl, 0) > 0
        }

    summary_path = output_dir / "dataset_summary.json"
    summary_payload = {
        "data_source": data_source,
        "feature_count": len(AGGREGATOR_FEATURE_NAMES),
        "feature_names": list(AGGREGATOR_FEATURE_NAMES),
        "grade_labels": list(GRADE_LABELS),
        "split_counts": split_counts,
        "grade_distribution": grade_distribution,
        **extra_meta,
    }
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    stats = AggregatorDatasetStats(
        data_source=data_source,
        feature_count=len(AGGREGATOR_FEATURE_NAMES),
        split_counts=split_counts,
        grade_distribution=grade_distribution,
        output_dir=output_dir,
        summary_json_path=summary_path,
    )
    logger.info("Датасет агрегатора готов: %s", stats)
    return stats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сборка табличного датасета признаков для LightGBM-агрегатора грейдов."
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Путь к .jsonl/.parquet")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--bootstrap-synthetic",
        action="store_true",
        help="Сгенерировать калиброванный bootstrap-датасет при пустой dataset_samples",
    )
    parser.add_argument("--train-count", type=int, default=1800)
    parser.add_argument("--val-count", type=int, default=400)
    parser.add_argument("--test-count", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-clean", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    if args.manifest is not None:
        stats = build_dataset_from_manifest(
            args.manifest,
            output_dir=args.output_dir,
            clean_output=not args.no_clean,
        )
    elif args.bootstrap_synthetic:
        stats = build_bootstrap_synthetic_dataset(
            output_dir=args.output_dir,
            train_count=args.train_count,
            val_count=args.val_count,
            test_count=args.test_count,
            seed=args.seed,
            clean_output=not args.no_clean,
        )
    else:
        raise SystemExit("Укажите --manifest <path> или --bootstrap-synthetic.")

    print(
        f"Prepared aggregator dataset ({stats.data_source}) at {stats.output_dir}: "
        f"features={stats.feature_count}, splits={stats.split_counts}"
    )


if __name__ == "__main__":
    main()
