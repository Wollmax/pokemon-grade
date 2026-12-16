"""Стратифицированное групповое разбиение датасета и выгрузка локального манифеста.

Отвечает за подготовку локального манифеста (`.jsonl` / `.parquet`) из таблиц
`dataset_samples` и `defect_annotations`, чтобы тренировочные скрипты не ходили
в PostgreSQL внутри цикла обучения:
- фильтрация качественных образцов (`quality_flag == 'ok'` и заданный `ground_truth_grade`);
- жесткая защита от утечки данных (group-aware split по `card_id`, при `NULL` —
  по паре `(grading_company, source_cert_number)`, иначе по `id`);
- детерминированная стратификация по `ground_truth_grade` (с биннингом редких
  значений грейда в соседние бины и поддержкой инкрементального сохранения
  уже зафиксированных сплитов vs полного пересчета);
- пакетное обновление поля `split` в `dataset_samples` и экспорт в `.jsonl` / `.parquet`.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from statistics import median
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, field_validator, model_validator

from shared.contracts import SCHEMA_VERSION, CardSide, DefectType, NormalizedBBox

SplitName = Literal["train", "val", "test"]
ManifestFormat = Literal["jsonl", "parquet", "both"]

ACTIVE_SPLITS: tuple[SplitName, ...] = ("train", "val", "test")
VALID_QUALITY_FLAG = "ok"
DEFAULT_DB_BATCH_SIZE = 200
DEFAULT_MIN_STRATUM_GROUPS = 3
_RATIO_TOLERANCE = 1e-6


class SplitManifestError(ValueError):
    """Базовая ошибка модуля разбиения и экспорта манифеста."""


class DataLeakageError(SplitManifestError):
    """Ошибка нарушения инварианта отсутствия утечки групп между сплитами."""


class MissingDependencyError(ImportError):
    """Ошибка отсутствия опциональных зависимостей `[ml]` (например, `pyarrow`)."""


class SplitRatios(BaseModel):
    """Пропорции разбиения выборки на `train` / `val` / `test`."""

    train: float = Field(default=0.7, ge=0.0, le=1.0)
    val: float = Field(default=0.15, ge=0.0, le=1.0)
    test: float = Field(default=0.15, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum(self) -> SplitRatios:
        values = (self.train, self.val, self.test)
        if any(not math.isfinite(v) for v in values):
            raise ValueError("Пропорции сплитов должны быть конечными числами.")
        total = sum(values)
        if total <= 0.0 or abs(total - 1.0) > _RATIO_TOLERANCE:
            raise ValueError(
                f"Сумма пропорций train/val/test должна быть равна 1.0, получено {total:.6f}."
            )
        return self

    def as_dict(self) -> dict[SplitName, float]:
        """Возвращает словарь пропорций по именам сплитов."""
        return {"train": self.train, "val": self.val, "test": self.test}

    def active_splits(self) -> tuple[SplitName, ...]:
        """Возвращает сплиты с ненулевой целевой долей."""
        ratios = self.as_dict()
        return tuple(split for split in ACTIVE_SPLITS if ratios[split] > 0.0)


class DefectAnnotationRecord(BaseModel):
    """Аннотация дефекта из таблицы `defect_annotations` с контрактом `shared/contracts.py`."""

    id: str
    side: CardSide
    defect_type: DefectType
    severity: int = Field(..., ge=1, le=5)
    bbox: NormalizedBBox
    annotator: str
    is_verified: bool = False
    created_at: str | None = None


class DatasetSampleRecord(BaseModel):
    """Запись образца из таблицы `dataset_samples`."""

    id: str
    card_id: str | None = None
    source: str
    source_cert_number: str | None = None
    is_slabbed: bool = True
    front_image_key: str
    back_image_key: str | None = None
    grading_company: str | None = None
    ground_truth_grade: float | None = None
    subgrade_centering: float | None = None
    subgrade_corners: float | None = None
    subgrade_edges: float | None = None
    subgrade_surface: float | None = None
    split: str = "unassigned"
    quality_flag: str = "ok"
    created_at: str | None = None

    @field_validator(
        "ground_truth_grade",
        "subgrade_centering",
        "subgrade_corners",
        "subgrade_edges",
        "subgrade_surface",
        mode="before",
    )
    @classmethod
    def _coerce_numeric(cls, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, Decimal):
            return float(value)
        return float(value)

    @field_validator("created_at", mode="before")
    @classmethod
    def _coerce_datetime(cls, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value.isoformat()
        return str(value)


class ManifestRecord(BaseModel):
    """Финальная запись локального манифеста для обучения моделей."""

    schema_version: str = SCHEMA_VERSION
    id: str
    card_id: str | None = None
    group_key: str
    source: str
    source_cert_number: str | None = None
    is_slabbed: bool
    front_image_key: str
    back_image_key: str | None = None
    grading_company: str | None = None
    ground_truth_grade: float
    subgrade_centering: float | None = None
    subgrade_corners: float | None = None
    subgrade_edges: float | None = None
    subgrade_surface: float | None = None
    split: SplitName
    quality_flag: str = VALID_QUALITY_FLAG
    created_at: str | None = None
    defect_count: int = Field(default=0, ge=0)
    defects: list[DefectAnnotationRecord] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SampleGroup:
    """Группа образцов одной карты/сертификата, неразделимая при разбиении."""

    group_key: str
    samples: tuple[DatasetSampleRecord, ...]
    representative_grade: float
    stratum_label: str
    fixed_split: SplitName | None = None

    @property
    def size(self) -> int:
        return len(self.samples)


@dataclass(frozen=True)
class SplitPlan:
    """Результат планирования сплитов и сводная статистика до записи в БД/файлы."""

    eligible_samples: tuple[DatasetSampleRecord, ...]
    excluded_count: int
    assignments: dict[str, SplitName]
    group_keys: dict[str, str]
    strata: dict[str, str]
    split_sample_counts: dict[SplitName, int]
    split_group_counts: dict[SplitName, int]
    split_grade_distributions: dict[SplitName, dict[str, int]]
    preserved_existing_count: int
    newly_assigned_count: int
    updated_db_count: int


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def compute_group_key(sample: DatasetSampleRecord) -> str:
    """Вычисляет ключ анти-утечки группы для образца `dataset_samples`.

    Приоритет группировки:
    1. `card_id`, если не пустой (`card:<card_id>`);
    2. нормализованная пара `(grading_company, source_cert_number)`, если `card_id IS NULL`;
    3. собственный `id` образца (`sample:<id>`).
    """
    card_id = _normalize_optional_text(sample.card_id)
    if card_id is not None:
        return f"card:{card_id}"

    company = _normalize_optional_text(sample.grading_company)
    cert_number = _normalize_optional_text(sample.source_cert_number)
    if company is not None and cert_number is not None:
        return f"cert:{company.upper()}:{cert_number}"

    return f"sample:{sample.id.strip()}"


def filter_eligible_samples(
    samples: Sequence[DatasetSampleRecord],
) -> tuple[list[DatasetSampleRecord], int]:
    """Отбирает образцы со статусом `quality_flag == 'ok'` и заданным грейдом."""
    eligible: list[DatasetSampleRecord] = []
    excluded = 0
    for sample in samples:
        grade = sample.ground_truth_grade
        if sample.quality_flag == VALID_QUALITY_FLAG and grade is not None and math.isfinite(grade):
            eligible.append(sample)
        else:
            excluded += 1

    eligible.sort(key=lambda item: (item.created_at or "", item.id))
    return eligible, excluded


def _choose_group_grade(grades: Sequence[float]) -> float:
    """Выбирает репрезентативный грейд группы (мода, при равенстве — медиана)."""
    counts = Counter(round(float(g), 1) for g in grades)
    max_freq = max(counts.values())
    top_grades = sorted(grade for grade, freq in counts.items() if freq == max_freq)
    if len(top_grades) == 1:
        return top_grades[0]
    return round(float(median(grades)), 1)


def _format_grade_label(grade: float) -> str:
    return f"{round(grade, 1):.1f}"


def build_grade_strata(
    group_grades: dict[str, float],
    *,
    min_stratum_groups: int = DEFAULT_MIN_STRATUM_GROUPS,
) -> dict[str, str]:
    """Строит страты по `ground_truth_grade` с объединением редких грейдов в ближайшие бины."""
    if not group_grades:
        return {}

    effective_min = max(1, min_stratum_groups)
    grade_to_groups: dict[float, list[str]] = defaultdict(list)
    for group_key, grade in sorted(group_grades.items()):
        grade_to_groups[round(float(grade), 1)].append(group_key)

    # Имена страт поддерживаются как множество исходных грейдов, чтобы сохранять точную метку.
    bins: dict[float, list[str]] = {g: list(keys) for g, keys in grade_to_groups.items()}
    bin_labels: dict[float, set[float]] = {g: {g} for g in bins}

    while len(bins) > 1:
        rare_bins = [
            (len(keys), grade) for grade, keys in bins.items() if len(keys) < effective_min
        ]
        if not rare_bins:
            break
        rare_bins.sort(key=lambda item: (item[0], item[1]))
        _, src_grade = rare_bins[0]

        candidates = [g for g in bins if g != src_grade]
        # Ближайший по числовой дистанции бин; при равенстве — детерминированный выбор.
        target_grade = min(
            candidates,
            key=lambda cand: (abs(cand - src_grade), len(bins[cand]), cand),
        )
        bins[target_grade].extend(bins.pop(src_grade))
        bin_labels[target_grade].update(bin_labels.pop(src_grade))

    strata: dict[str, str] = {}
    for rep_grade, keys in bins.items():
        orig_grades = sorted(bin_labels[rep_grade])
        if len(orig_grades) == 1:
            label = _format_grade_label(orig_grades[0])
        else:
            label = f"{_format_grade_label(orig_grades[0])}..{_format_grade_label(orig_grades[-1])}"
        for key in keys:
            strata[key] = label
    return strata


def _build_groups(
    samples: Sequence[DatasetSampleRecord],
    *,
    preserve_existing: bool,
    min_stratum_groups: int,
) -> list[SampleGroup]:
    grouped_samples: dict[str, list[DatasetSampleRecord]] = defaultdict(list)
    for sample in samples:
        grouped_samples[compute_group_key(sample)].append(sample)

    group_grades: dict[str, float] = {}
    fixed_splits: dict[str, SplitName | None] = {}

    for group_key in sorted(grouped_samples):
        members = sorted(
            grouped_samples[group_key],
            key=lambda item: (item.created_at or "", item.id),
        )
        grouped_samples[group_key] = members
        grades = [float(m.ground_truth_grade) for m in members if m.ground_truth_grade is not None]
        group_grades[group_key] = _choose_group_grade(grades)

        if preserve_existing:
            existing_set: set[SplitName] = {
                cast(SplitName, m.split) for m in members if m.split in ACTIVE_SPLITS
            }
            if len(existing_set) > 1:
                splits_sorted = ", ".join(sorted(existing_set))
                raise DataLeakageError(
                    f"Группа '{group_key}' уже содержит конфликтующие сплиты ({splits_sorted}). "
                    "Запустите разбиение с recompute=True / --recompute для пересчета."
                )
            fixed_splits[group_key] = next(iter(existing_set)) if existing_set else None
        else:
            fixed_splits[group_key] = None

    strata = build_grade_strata(group_grades, min_stratum_groups=min_stratum_groups)
    return [
        SampleGroup(
            group_key=group_key,
            samples=tuple(grouped_samples[group_key]),
            representative_grade=group_grades[group_key],
            stratum_label=strata[group_key],
            fixed_split=fixed_splits[group_key],
        )
        for group_key in sorted(grouped_samples)
    ]


def validate_no_leakage(
    samples: Sequence[DatasetSampleRecord],
    assignments: dict[str, SplitName],
) -> None:
    """Явная проверка-инвариант отсутствия утечек групп, `card_id` и сертификатов между сплитами."""
    group_splits: dict[str, set[SplitName]] = defaultdict(set)
    card_splits: dict[str, set[SplitName]] = defaultdict(set)
    cert_splits_no_card: dict[tuple[str, str], set[SplitName]] = defaultdict(set)

    for sample in samples:
        if sample.id not in assignments:
            raise SplitManifestError(f"Образцу '{sample.id}' не назначен сплит.")
        split = assignments[sample.id]
        group_splits[compute_group_key(sample)].add(split)

        card_id = _normalize_optional_text(sample.card_id)
        if card_id is not None:
            card_splits[card_id].add(split)
        else:
            company = _normalize_optional_text(sample.grading_company)
            cert_number = _normalize_optional_text(sample.source_cert_number)
            if company is not None and cert_number is not None:
                cert_splits_no_card[(company.upper(), cert_number)].add(split)

    leaked_groups = {key: sorted(splits) for key, splits in group_splits.items() if len(splits) > 1}
    if leaked_groups:
        group_leak = next(iter(leaked_groups.items()))
        raise DataLeakageError(
            f"Обнаружена утечка групп между сплитами ({len(leaked_groups)} шт.), "
            f"пример: {group_leak[0]} -> {group_leak[1]}."
        )

    leaked_cards = {key: sorted(splits) for key, splits in card_splits.items() if len(splits) > 1}
    if leaked_cards:
        card_leak = next(iter(leaked_cards.items()))
        raise DataLeakageError(
            f"Обнаружена утечка card_id между сплитами ({len(leaked_cards)} шт.), "
            f"пример: {card_leak[0]} -> {card_leak[1]}."
        )

    leaked_certs = {
        key: sorted(splits) for key, splits in cert_splits_no_card.items() if len(splits) > 1
    }
    if leaked_certs:
        cert_leak = next(iter(leaked_certs.items()))
        raise DataLeakageError(
            f"Обнаружена утечка сертификатов между сплитами ({len(leaked_certs)} шт.), "
            f"пример: {cert_leak[0]} -> {cert_leak[1]}."
        )


def _chi2_delta(current: float, size: int, target: float) -> float:
    """Нормированное изменение квадрата отклонения (Delta chi^2) при добавлении `size`."""
    denom = max(target, 1.0)
    return ((current + size - target) ** 2 - (current - target) ** 2) / denom


def plan_stratified_group_split(
    samples: Sequence[DatasetSampleRecord],
    *,
    ratios: SplitRatios | None = None,
    seed: int = 42,
    preserve_existing: bool = True,
    min_stratum_groups: int = DEFAULT_MIN_STRATUM_GROUPS,
) -> SplitPlan:
    """Детерминированно разбивает качественные образцы на `train` / `val` / `test` без утечек."""
    resolved_ratios = ratios or SplitRatios()
    ratio_map = resolved_ratios.as_dict()
    active_splits = resolved_ratios.active_splits()

    eligible, excluded_count = filter_eligible_samples(samples)
    if not eligible:
        return SplitPlan(
            eligible_samples=(),
            excluded_count=excluded_count,
            assignments={},
            group_keys={},
            strata={},
            split_sample_counts={s: 0 for s in ACTIVE_SPLITS},
            split_group_counts={s: 0 for s in ACTIVE_SPLITS},
            split_grade_distributions={s: {} for s in ACTIVE_SPLITS},
            preserved_existing_count=0,
            newly_assigned_count=0,
            updated_db_count=0,
        )

    groups = _build_groups(
        eligible,
        preserve_existing=preserve_existing,
        min_stratum_groups=min_stratum_groups,
    )

    total_samples = sum(group.size for group in groups)
    target_global: dict[SplitName, float] = {
        split: total_samples * ratio_map[split] for split in active_splits
    }

    stratum_totals: dict[str, int] = defaultdict(int)
    stratum_group_counts: dict[str, int] = defaultdict(int)
    for group in groups:
        stratum_totals[group.stratum_label] += group.size
        stratum_group_counts[group.stratum_label] += 1

    target_stratum: dict[str, dict[SplitName, float]] = {
        stratum: {split: count * ratio_map[split] for split in active_splits}
        for stratum, count in stratum_totals.items()
    }

    current_global: dict[SplitName, int] = {split: 0 for split in ACTIVE_SPLITS}
    current_stratum: dict[str, dict[SplitName, int]] = {
        stratum: {split: 0 for split in ACTIVE_SPLITS} for stratum in stratum_totals
    }

    group_assignments: dict[str, SplitName] = {}
    unassigned_groups: list[SampleGroup] = []
    preserved_existing_count = 0
    newly_assigned_count = 0

    for group in groups:
        if group.fixed_split is not None:
            split = group.fixed_split
            group_assignments[group.group_key] = split
            current_global[split] += group.size
            current_stratum[group.stratum_label][split] += group.size
            preserved_existing_count += sum(1 for m in group.samples if m.split == split)
            newly_assigned_count += sum(1 for m in group.samples if m.split != split)
        else:
            unassigned_groups.append(group)

    rng = random.Random(seed)
    # Сначала перемешиваем отсортированный список для воспроизводимости при любом порядке входа.
    unassigned_groups.sort(key=lambda item: item.group_key)
    rng.shuffle(unassigned_groups)
    # Редкие страты и более крупные группы распределяются первыми, одиночки заполняют остаток.
    unassigned_groups.sort(
        key=lambda item: (stratum_group_counts[item.stratum_label], -item.size),
    )

    for group in unassigned_groups:
        stratum = group.stratum_label
        size = group.size
        best_split = min(
            active_splits,
            key=lambda split: (
                0.8
                * _chi2_delta(current_stratum[stratum][split], size, target_stratum[stratum][split])
                + 0.2 * _chi2_delta(current_global[split], size, target_global[split]),
                current_global[split] / max(target_global[split], 1e-9),
                rng.random(),
            ),
        )
        group_assignments[group.group_key] = best_split
        current_global[best_split] += size
        current_stratum[stratum][best_split] += size
        newly_assigned_count += size

    assignments: dict[str, SplitName] = {}
    group_keys: dict[str, str] = {}
    strata: dict[str, str] = {}
    split_sample_counts: dict[SplitName, int] = {s: 0 for s in ACTIVE_SPLITS}
    split_group_counts: dict[SplitName, int] = {s: 0 for s in ACTIVE_SPLITS}
    grade_counters: dict[SplitName, Counter[str]] = {s: Counter() for s in ACTIVE_SPLITS}
    updated_db_count = 0

    for group in groups:
        assigned_split = group_assignments[group.group_key]
        split_group_counts[assigned_split] += 1
        for sample in group.samples:
            assignments[sample.id] = assigned_split
            group_keys[sample.id] = group.group_key
            strata[sample.id] = group.stratum_label
            split_sample_counts[assigned_split] += 1
            if sample.ground_truth_grade is not None:
                grade_counters[assigned_split][_format_grade_label(sample.ground_truth_grade)] += 1
            if sample.split != assigned_split:
                updated_db_count += 1

    validate_no_leakage(eligible, assignments)

    split_grade_distributions: dict[SplitName, dict[str, int]] = {
        split: dict(sorted(counter.items(), key=lambda kv: float(kv[0])))
        for split, counter in grade_counters.items()
    }

    return SplitPlan(
        eligible_samples=tuple(eligible),
        excluded_count=excluded_count,
        assignments=assignments,
        group_keys=group_keys,
        strata=strata,
        split_sample_counts=split_sample_counts,
        split_group_counts=split_group_counts,
        split_grade_distributions=split_grade_distributions,
        preserved_existing_count=preserved_existing_count,
        newly_assigned_count=newly_assigned_count,
        updated_db_count=updated_db_count,
    )


def build_manifest_records(
    plan: SplitPlan,
    annotations_by_sample: dict[str, list[DefectAnnotationRecord]] | None = None,
) -> list[ManifestRecord]:
    """Собирает валидированные записи манифеста из `SplitPlan` и `defect_annotations`."""
    annotations_map = annotations_by_sample or {}
    records: list[ManifestRecord] = []

    for sample in plan.eligible_samples:
        if sample.ground_truth_grade is None:
            continue
        split = plan.assignments[sample.id]
        defects = list(annotations_map.get(sample.id, ()))
        records.append(
            ManifestRecord(
                schema_version=SCHEMA_VERSION,
                id=sample.id,
                card_id=_normalize_optional_text(sample.card_id),
                group_key=plan.group_keys[sample.id],
                source=sample.source,
                source_cert_number=_normalize_optional_text(sample.source_cert_number),
                is_slabbed=sample.is_slabbed,
                front_image_key=sample.front_image_key,
                back_image_key=_normalize_optional_text(sample.back_image_key),
                grading_company=_normalize_optional_text(sample.grading_company),
                ground_truth_grade=float(sample.ground_truth_grade),
                subgrade_centering=sample.subgrade_centering,
                subgrade_corners=sample.subgrade_corners,
                subgrade_edges=sample.subgrade_edges,
                subgrade_surface=sample.subgrade_surface,
                split=split,
                quality_flag=sample.quality_flag,
                created_at=sample.created_at,
                defect_count=len(defects),
                defects=defects,
            )
        )

    split_order: dict[SplitName, int] = {"train": 0, "val": 1, "test": 2}
    records.sort(key=lambda item: (split_order[item.split], item.created_at or "", item.id))
    return records


def _iter_chunks(items: Sequence[str], chunk_size: int) -> Iterable[list[str]]:
    step = max(1, chunk_size)
    for start in range(0, len(items), step):
        yield list(items[start : start + step])


def fetch_dataset_samples(conn: Any) -> list[DatasetSampleRecord]:
    """Загружает все подходящие записи из `dataset_samples` одним запросом."""
    sql = """
        SELECT
            id::text,
            card_id::text,
            source,
            source_cert_number,
            is_slabbed,
            front_image_key,
            back_image_key,
            grading_company,
            ground_truth_grade,
            subgrade_centering,
            subgrade_corners,
            subgrade_edges,
            subgrade_surface,
            split,
            quality_flag,
            created_at
        FROM dataset_samples
        WHERE quality_flag = 'ok'
          AND ground_truth_grade IS NOT NULL
        ORDER BY created_at ASC, id ASC
    """
    with conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()

    return [
        DatasetSampleRecord(
            id=str(row[0]),
            card_id=str(row[1]) if row[1] is not None else None,
            source=str(row[2]),
            source_cert_number=str(row[3]) if row[3] is not None else None,
            is_slabbed=bool(row[4]),
            front_image_key=str(row[5]),
            back_image_key=str(row[6]) if row[6] is not None else None,
            grading_company=str(row[7]) if row[7] is not None else None,
            ground_truth_grade=row[8],
            subgrade_centering=row[9],
            subgrade_corners=row[10],
            subgrade_edges=row[11],
            subgrade_surface=row[12],
            split=str(row[13]),
            quality_flag=str(row[14]),
            created_at=row[15],
        )
        for row in rows
    ]


def fetch_defect_annotations(
    conn: Any,
    sample_ids: Sequence[str],
    *,
    batch_size: int = DEFAULT_DB_BATCH_SIZE,
) -> dict[str, list[DefectAnnotationRecord]]:
    """Загружает разметку дефектов из `defect_annotations` батчами по списку `sample_ids`."""
    result: dict[str, list[DefectAnnotationRecord]] = defaultdict(list)
    if not sample_ids:
        return result

    sql = """
        SELECT
            id::text,
            sample_id::text,
            side,
            defect_type,
            severity,
            bbox_json,
            annotator,
            is_verified,
            created_at
        FROM defect_annotations
        WHERE sample_id = ANY(%s::uuid[])
        ORDER BY sample_id ASC, side ASC, created_at ASC, id ASC
    """
    with conn.cursor() as cur:
        for chunk in _iter_chunks(sample_ids, batch_size):
            cur.execute(sql, (chunk,))
            for row in cur.fetchall():
                raw_bbox = json.loads(row[5]) if isinstance(row[5], str) else row[5]
                raw_created = (
                    row[8].isoformat()
                    if isinstance(row[8], datetime)
                    else (str(row[8]) if row[8] is not None else None)
                )
                annotation = DefectAnnotationRecord(
                    id=str(row[0]),
                    side=CardSide(str(row[2])),
                    defect_type=DefectType(str(row[3])),
                    severity=int(row[4]),
                    bbox=NormalizedBBox.model_validate(raw_bbox),
                    annotator=str(row[6]),
                    is_verified=bool(row[7]),
                    created_at=raw_created,
                )
                result[str(row[1])].append(annotation)
    return result


def update_sample_splits(
    conn: Any,
    plan: SplitPlan,
    *,
    batch_size: int = DEFAULT_DB_BATCH_SIZE,
    commit: bool = True,
) -> int:
    """Пакетно обновляет `split` в `dataset_samples` только для изменившихся строк."""
    ids_by_split: dict[SplitName, list[str]] = defaultdict(list)
    for sample in plan.eligible_samples:
        target_split = plan.assignments[sample.id]
        if sample.split != target_split:
            ids_by_split[target_split].append(sample.id)

    if not any(ids_by_split.values()):
        return 0

    sql = """
        UPDATE dataset_samples
        SET split = %s
        WHERE id = ANY(%s::uuid[])
          AND split IS DISTINCT FROM %s
    """
    updated = 0
    with conn.cursor() as cur:
        for split_name in ACTIVE_SPLITS:
            sample_ids = ids_by_split.get(split_name, [])
            for chunk in _iter_chunks(sample_ids, batch_size):
                cur.execute(sql, (split_name, chunk, split_name))
                rowcount = getattr(cur, "rowcount", -1)
                updated += rowcount if isinstance(rowcount, int) and rowcount >= 0 else len(chunk)

    if commit:
        conn.commit()
    return updated


def write_manifest_jsonl(records: Sequence[ManifestRecord], output_path: Path) -> Path:
    """Записывает манифест в формат `.jsonl` (UTF-8, по одной JSON-строке на образец)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record.model_dump(mode="json"), ensure_ascii=False))
            fh.write("\n")
    return output_path


def _build_parquet_schema(pa: Any) -> Any:
    bbox_type = pa.struct(
        [
            pa.field("x1", pa.float64(), nullable=False),
            pa.field("y1", pa.float64(), nullable=False),
            pa.field("x2", pa.float64(), nullable=False),
            pa.field("y2", pa.float64(), nullable=False),
        ]
    )
    defect_type = pa.struct(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("side", pa.string(), nullable=False),
            pa.field("defect_type", pa.string(), nullable=False),
            pa.field("severity", pa.int16(), nullable=False),
            pa.field("bbox", bbox_type, nullable=False),
            pa.field("annotator", pa.string(), nullable=False),
            pa.field("is_verified", pa.bool_(), nullable=False),
            pa.field("created_at", pa.string(), nullable=True),
        ]
    )
    return pa.schema(
        [
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("id", pa.string(), nullable=False),
            pa.field("card_id", pa.string(), nullable=True),
            pa.field("group_key", pa.string(), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("source_cert_number", pa.string(), nullable=True),
            pa.field("is_slabbed", pa.bool_(), nullable=False),
            pa.field("front_image_key", pa.string(), nullable=False),
            pa.field("back_image_key", pa.string(), nullable=True),
            pa.field("grading_company", pa.string(), nullable=True),
            pa.field("ground_truth_grade", pa.float64(), nullable=False),
            pa.field("subgrade_centering", pa.float64(), nullable=True),
            pa.field("subgrade_corners", pa.float64(), nullable=True),
            pa.field("subgrade_edges", pa.float64(), nullable=True),
            pa.field("subgrade_surface", pa.float64(), nullable=True),
            pa.field("split", pa.string(), nullable=False),
            pa.field("quality_flag", pa.string(), nullable=False),
            pa.field("created_at", pa.string(), nullable=True),
            pa.field("defect_count", pa.int32(), nullable=False),
            pa.field("defects", pa.list_(defect_type), nullable=False),
        ]
    )


def write_manifest_parquet(records: Sequence[ManifestRecord], output_path: Path) -> Path:
    """Записывает манифест в формат `.parquet` (требуются optional `[ml]` зависимости)."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise MissingDependencyError(
            "Для экспорта в формат .parquet установите optional-зависимости [ml]: "
            "`pip install -e '.[ml]'` (требуется `pyarrow`)."
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = _build_parquet_schema(pa)
    rows = [record.model_dump(mode="json") for record in records]
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, output_path, compression="snappy")
    return output_path


def resolve_output_paths(
    output: Path, fmt: ManifestFormat
) -> dict[Literal["jsonl", "parquet"], Path]:
    """Определяет пути выходных файлов для формата (`jsonl`, `parquet` или `both`)."""
    if fmt == "jsonl":
        path = (
            output / "dataset_manifest.jsonl"
            if output.is_dir()
            else (output if output.suffix.lower() == ".jsonl" else output.with_suffix(".jsonl"))
        )
        return {"jsonl": path}
    if fmt == "parquet":
        path = (
            output / "dataset_manifest.parquet"
            if output.is_dir()
            else (output if output.suffix.lower() == ".parquet" else output.with_suffix(".parquet"))
        )
        return {"parquet": path}

    if output.is_dir():
        stem = output / "dataset_manifest"
    elif output.suffix.lower() in {".jsonl", ".parquet"}:
        stem = output.with_suffix("")
    else:
        stem = output
    return {
        "jsonl": stem.with_suffix(".jsonl"),
        "parquet": stem.with_suffix(".parquet"),
    }


def export_manifest(
    records: Sequence[ManifestRecord],
    output: Path,
    *,
    fmt: ManifestFormat = "jsonl",
) -> dict[Literal["jsonl", "parquet"], Path]:
    """Экспортирует манифест в `.jsonl`, `.parquet` или оба формата сразу."""
    targets = resolve_output_paths(output, fmt)
    written: dict[Literal["jsonl", "parquet"], Path] = {}
    if "jsonl" in targets:
        written["jsonl"] = write_manifest_jsonl(records, targets["jsonl"])
    if "parquet" in targets:
        written["parquet"] = write_manifest_parquet(records, targets["parquet"])
    return written


def format_split_report(plan: SplitPlan, *, defect_total: int = 0) -> str:
    """Форматирует человекочитаемую сводку разбиения и распределения грейдов."""
    total = len(plan.eligible_samples)
    lines = [
        f"Образцов в выборке: {total} (исключено фильтрацией: {plan.excluded_count})",
        f"Сохранено существующих сплитов: {plan.preserved_existing_count}, "
        f"новых/измененных назначений: {plan.newly_assigned_count} "
        f"(строк к обновлению в БД: {plan.updated_db_count})",
        f"Суммарно дефектов в манифесте: {defect_total}",
        "",
        "| Сплит | Образцы | Доля | Группы (карты/серты) | Распределение грейдов |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for split in ACTIVE_SPLITS:
        count = plan.split_sample_counts[split]
        pct = (100.0 * count / total) if total > 0 else 0.0
        groups_cnt = plan.split_group_counts[split]
        grades_str = (
            ", ".join(
                f"{grade}:{cnt}" for grade, cnt in plan.split_grade_distributions[split].items()
            )
            or "—"
        )
        lines.append(f"| `{split}` | {count} | {pct:.1f}% | {groups_cnt} | {grades_str} |")
    return "\n".join(lines)
