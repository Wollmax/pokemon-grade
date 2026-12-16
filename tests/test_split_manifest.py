"""Юнит-тесты для ml/data/split_manifest.py и scripts/export_dataset_manifest.py (без живой БД)."""

from __future__ import annotations

import builtins
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from ml.data.split_manifest import (
    ACTIVE_SPLITS,
    DataLeakageError,
    DatasetSampleRecord,
    DefectAnnotationRecord,
    MissingDependencyError,
    SplitRatios,
    build_grade_strata,
    build_manifest_records,
    compute_group_key,
    export_manifest,
    fetch_dataset_samples,
    fetch_defect_annotations,
    filter_eligible_samples,
    plan_stratified_group_split,
    update_sample_splits,
    validate_no_leakage,
)
from scripts.export_dataset_manifest import parse_ratios, run_cli
from shared.contracts import SCHEMA_VERSION, CardSide, DefectType, NormalizedBBox


def _make_sample(
    sample_id: str,
    *,
    card_id: str | None = None,
    source: str = "psa_cert",
    source_cert_number: str | None = None,
    grading_company: str | None = "PSA",
    grade: float | None = 9.0,
    split: str = "unassigned",
    quality_flag: str = "ok",
    created_at: str = "2026-12-16T10:00:00+00:00",
) -> DatasetSampleRecord:
    return DatasetSampleRecord(
        id=sample_id,
        card_id=card_id,
        source=source,
        source_cert_number=source_cert_number,
        is_slabbed=True,
        front_image_key=f"datasets/front/{sample_id}.jpg",
        back_image_key=f"datasets/back/{sample_id}.jpg",
        grading_company=grading_company,
        ground_truth_grade=grade,
        subgrade_centering=9.5,
        subgrade_corners=9.0,
        subgrade_edges=9.0,
        subgrade_surface=9.0,
        split=split,
        quality_flag=quality_flag,
        created_at=created_at,
    )


class _FakeCursor:
    def __init__(self, responses: list[list[tuple[Any, ...]]] | None = None) -> None:
        self._responses = list(responses or [])
        self.executed: list[tuple[str, Any]] = []
        self.rowcount = -1
        self._current_rows: list[tuple[Any, ...]] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))
        if sql.lstrip().upper().startswith("UPDATE"):
            ids_param = params[1] if params and len(params) > 1 else []
            self.rowcount = len(ids_param)
            self._current_rows = []
        elif self._responses:
            self._current_rows = self._responses.pop(0)
        else:
            self._current_rows = []

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._current_rows)


class _FakeConn:
    def __init__(self, responses: list[list[tuple[Any, ...]]] | None = None) -> None:
        self.cursor_obj = _FakeCursor(responses)
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> _FakeConn:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


def test_filter_eligible_samples_rejects_bad_quality_and_missing_grade() -> None:
    samples = [
        _make_sample("s1", grade=10.0, quality_flag="ok"),
        _make_sample("s2", grade=9.0, quality_flag="blurry"),
        _make_sample("s3", grade=8.0, quality_flag="glare"),
        _make_sample("s4", grade=7.0, quality_flag="rejected"),
        _make_sample("s5", grade=None, quality_flag="ok"),
        _make_sample("s6", grade=float("nan"), quality_flag="ok"),
    ]
    eligible, excluded = filter_eligible_samples(samples)
    assert [s.id for s in eligible] == ["s1"]
    assert excluded == 5


def test_compute_group_key_priority_and_normalization() -> None:
    by_card = _make_sample(
        "s1", card_id="card-uuid-1", grading_company="PSA", source_cert_number="111"
    )
    by_cert_a = _make_sample(
        "s2", card_id=None, grading_company=" psa ", source_cert_number=" 999 "
    )
    by_cert_b = _make_sample("s3", card_id=None, grading_company="PSA", source_cert_number="999")
    by_id = _make_sample("s4", card_id=None, grading_company=None, source_cert_number=None)

    assert compute_group_key(by_card) == "card:card-uuid-1"
    assert compute_group_key(by_cert_a) == "cert:PSA:999"
    assert compute_group_key(by_cert_b) == "cert:PSA:999"
    assert compute_group_key(by_id) == "sample:s4"


def test_group_anti_leakage_across_card_and_cert() -> None:
    samples: list[DatasetSampleRecord] = []
    # Несколько образцов с одинаковым card_id (разные сертификаты/слабы одной карты)
    for idx in range(5):
        samples.append(
            _make_sample(
                f"dup-card-{idx}",
                card_id="charizard-base1-4",
                source_cert_number=f"CERT-{idx}",
                grade=9.0,
            )
        )
    # Два образца с card_id=None и одинаковым сертификатом
    samples.append(
        _make_sample(
            "dup-cert-1", card_id=None, grading_company="cgc", source_cert_number="777", grade=8.5
        )
    )
    samples.append(
        _make_sample(
            "dup-cert-2",
            card_id=None,
            grading_company="CGC",
            source_cert_number=" 777 ",
            grade=8.5,
        )
    )
    # Много уникальных образцов для заполнения всех сплитов
    for idx in range(30):
        samples.append(
            _make_sample(
                f"uniq-{idx}",
                card_id=f"card-{idx}",
                source_cert_number=f"U-{idx}",
                grade=10.0 if idx % 2 == 0 else 9.0,
            )
        )

    plan = plan_stratified_group_split(samples, seed=42)

    card_splits = {plan.assignments[f"dup-card-{i}"] for i in range(5)}
    assert len(card_splits) == 1

    cert_splits = {plan.assignments["dup-cert-1"], plan.assignments["dup-cert-2"]}
    assert len(cert_splits) == 1


def test_validate_no_leakage_detects_violations() -> None:
    s1 = _make_sample("s1", card_id="card-1")
    s2 = _make_sample("s2", card_id="card-1")
    with pytest.raises(DataLeakageError, match="утечка"):
        validate_no_leakage([s1, s2], {"s1": "train", "s2": "val"})

    c1 = _make_sample("c1", card_id=None, grading_company="PSA", source_cert_number="555")
    c2 = _make_sample("c2", card_id=None, grading_company="PSA", source_cert_number="555")
    with pytest.raises(DataLeakageError, match="утечка"):
        validate_no_leakage([c1, c2], {"c1": "train", "c2": "test"})


def test_stratification_proportions_and_rare_grade_binning() -> None:
    samples: list[DatasetSampleRecord] = []
    # 60 карт с 10.0, 40 с 9.0, 20 с 8.0, плюс 2 редкие (4.0 и 4.5)
    idx = 0
    for grade, count in ((10.0, 60), (9.0, 40), (8.0, 20), (4.5, 1), (4.0, 1)):
        for _ in range(count):
            samples.append(_make_sample(f"s-{idx:03d}", card_id=f"card-{idx:03d}", grade=grade))
            idx += 1

    plan = plan_stratified_group_split(
        samples,
        ratios=SplitRatios(train=0.7, val=0.15, test=0.15),
        seed=123,
    )
    total = len(samples)
    assert abs(plan.split_sample_counts["train"] / total - 0.70) < 0.04
    assert abs(plan.split_sample_counts["val"] / total - 0.15) < 0.04
    assert abs(plan.split_sample_counts["test"] / total - 0.15) < 0.04

    # Проверяем пропорции внутри массовых классов 10.0, 9.0 и 8.0
    for grade_key, expected_total in (("10.0", 60), ("9.0", 40), ("8.0", 20)):
        train_cnt = plan.split_grade_distributions["train"].get(grade_key, 0)
        val_cnt = plan.split_grade_distributions["val"].get(grade_key, 0)
        test_cnt = plan.split_grade_distributions["test"].get(grade_key, 0)
        assert train_cnt + val_cnt + test_cnt == expected_total
        assert abs(train_cnt / expected_total - 0.70) <= 0.10
        assert val_cnt >= 1
        assert test_cnt >= 1

    strata = build_grade_strata(
        {
            "g1": 10.0,
            "g2": 10.0,
            "g3": 10.0,
            "g4": 9.0,
            "g5": 9.0,
            "g6": 9.0,
            "rare": 4.5,
        },
        min_stratum_groups=3,
    )
    # Редкий грейд 4.5 должен объединиться с ближайшим (9.0), а не с 10.0
    assert strata["rare"] == strata["g4"]
    assert strata["g1"] == "10.0"


def test_deterministic_regardless_of_input_order_and_sensitive_to_seed() -> None:
    samples = [
        _make_sample(f"id-{i:03d}", card_id=f"card-{i:03d}", grade=9.0 if i % 3 else 10.0)
        for i in range(60)
    ]
    plan_a = plan_stratified_group_split(samples, seed=42)
    plan_b = plan_stratified_group_split(list(reversed(samples)), seed=42)
    plan_c = plan_stratified_group_split(samples, seed=99)

    assert plan_a.assignments == plan_b.assignments
    assert plan_a.assignments != plan_c.assignments


def test_preserve_existing_vs_recompute_mode() -> None:
    samples = [
        _make_sample("s0", card_id="card-0", grade=9.0, split="val"),
        # Новый образец той же карты должен унаследовать val
        _make_sample("s0-new", card_id="card-0", grade=9.0, split="unassigned"),
    ]
    for i in range(1, 20):
        fixed = "train" if i <= 10 else "unassigned"
        samples.append(_make_sample(f"s{i}", card_id=f"card-{i}", grade=9.0, split=fixed))

    plan_keep = plan_stratified_group_split(samples, preserve_existing=True, seed=7)
    assert plan_keep.assignments["s0"] == "val"
    assert plan_keep.assignments["s0-new"] == "val"
    for i in range(1, 11):
        assert plan_keep.assignments[f"s{i}"] == "train"
    # Новые образцы должны добрать test/val
    assert plan_keep.split_sample_counts["test"] >= 2

    # Конфликт существующих сплитов в одной группе блокируется в preserve_existing=True
    conflicting = [
        _make_sample("c1", card_id="same-card", split="train"),
        _make_sample("c2", card_id="same-card", split="test"),
    ]
    with pytest.raises(DataLeakageError, match="конфликтующие сплиты"):
        plan_stratified_group_split(conflicting, preserve_existing=True)

    # А в режиме пересчета конфликт разрешается
    plan_recompute = plan_stratified_group_split(conflicting, preserve_existing=False, seed=7)
    assert plan_recompute.assignments["c1"] == plan_recompute.assignments["c2"]


def test_build_and_export_manifest_jsonl_and_parquet(tmp_path: Path) -> None:
    samples = [
        _make_sample("s1", card_id="c1", grade=10.0),
        _make_sample("s2", card_id="c2", grade=9.0),
        _make_sample("s3", card_id="c3", grade=8.0),
    ]
    plan = plan_stratified_group_split(samples, seed=42)
    annotations = {
        "s1": [
            DefectAnnotationRecord(
                id="d1",
                side=CardSide.BACK,
                defect_type=DefectType.WHITENING,
                severity=2,
                bbox=NormalizedBBox(x1=0.02, y1=0.03, x2=0.12, y2=0.14),
                annotator="manual",
                is_verified=True,
                created_at="2026-12-16T10:05:00+00:00",
            )
        ]
    }
    records = build_manifest_records(plan, annotations)
    assert len(records) == 3
    by_id = {r.id: r for r in records}
    assert by_id["s1"].schema_version == SCHEMA_VERSION
    assert by_id["s1"].defect_count == 1
    assert by_id["s1"].defects[0].defect_type == DefectType.WHITENING
    assert by_id["s2"].defect_count == 0

    written = export_manifest(records, tmp_path / "dataset_manifest", fmt="both")
    assert set(written) == {"jsonl", "parquet"}
    assert written["jsonl"].exists()
    assert written["parquet"].exists()

    jsonl_rows = [
        json.loads(line) for line in written["jsonl"].read_text(encoding="utf-8").splitlines()
    ]
    assert len(jsonl_rows) == 3
    jsonl_by_id = {row["id"]: row for row in jsonl_rows}
    assert jsonl_by_id["s1"]["defects"][0]["bbox"] == {
        "x1": 0.02,
        "y1": 0.03,
        "x2": 0.12,
        "y2": 0.14,
    }
    assert jsonl_by_id["s2"]["defects"] == []

    pq_table = pq.read_table(written["parquet"])
    assert pq_table.num_rows == 3
    df = pd.read_parquet(written["parquet"])
    assert list(df["id"]) == [r.id for r in records]
    assert set(df["split"]).issubset(set(ACTIVE_SPLITS))


def test_export_empty_manifest_and_missing_pyarrow_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_plan = plan_stratified_group_split([])
    empty_records = build_manifest_records(empty_plan)
    assert empty_records == []

    written = export_manifest(empty_records, tmp_path / "empty", fmt="both")
    assert written["jsonl"].read_text(encoding="utf-8") == ""
    assert pq.read_table(written["parquet"]).num_rows == 0

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("No module named 'pyarrow'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(MissingDependencyError, match=r"\[ml\]"):
        export_manifest(empty_records, tmp_path / "fail.parquet", fmt="parquet")


def test_invalid_bbox_rejected_by_contract() -> None:
    with pytest.raises(ValidationError):
        NormalizedBBox(x1=0.5, y1=0.2, x2=0.4, y2=0.8)


def test_batch_db_fetch_and_update_sql_invariants() -> None:
    sample_rows = [
        (
            "00000000-0000-0000-0000-000000000001",
            "10000000-0000-0000-0000-000000000001",
            "psa_cert",
            "10001",
            True,
            "datasets/f1.jpg",
            "datasets/b1.jpg",
            "PSA",
            Decimal("10.0"),
            Decimal("10.0"),
            Decimal("10.0"),
            Decimal("10.0"),
            Decimal("10.0"),
            "unassigned",
            "ok",
            "2026-12-16T09:00:00+00:00",
        ),
        (
            "00000000-0000-0000-0000-000000000002",
            "10000000-0000-0000-0000-000000000002",
            "psa_cert",
            "10002",
            True,
            "datasets/f2.jpg",
            None,
            "PSA",
            Decimal("9.0"),
            None,
            None,
            None,
            None,
            "unassigned",
            "ok",
            "2026-12-16T09:01:00+00:00",
        ),
        (
            "00000000-0000-0000-0000-000000000003",
            "10000000-0000-0000-0000-000000000003",
            "psa_cert",
            "10003",
            True,
            "datasets/f3.jpg",
            None,
            "PSA",
            Decimal("8.0"),
            None,
            None,
            None,
            None,
            "unassigned",
            "ok",
            "2026-12-16T09:02:00+00:00",
        ),
    ]
    defect_rows_chunk1 = [
        (
            "20000000-0000-0000-0000-000000000001",
            "00000000-0000-0000-0000-000000000001",
            "front",
            "scratch",
            3,
            '{"x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4}',
            "manual",
            True,
            "2026-12-16T09:10:00+00:00",
        )
    ]
    defect_rows_chunk2: list[tuple[Any, ...]] = []

    conn = _FakeConn([sample_rows, defect_rows_chunk1, defect_rows_chunk2])
    samples = fetch_dataset_samples(conn)
    assert len(samples) == 3
    assert samples[0].ground_truth_grade == 10.0

    # Проверяем выборку дефектов батчами (batch_size=2 -> 2 SQL-запроса, а не 3)
    annotations = fetch_defect_annotations(conn, [s.id for s in samples], batch_size=2)
    assert len(annotations[samples[0].id]) == 1
    assert annotations[samples[0].id][0].defect_type == DefectType.SCRATCH
    assert len(conn.cursor_obj.executed) == 3

    plan = plan_stratified_group_split(samples, seed=42)
    updated_count = update_sample_splits(conn, plan, batch_size=2)
    assert updated_count == 3
    assert conn.committed is True

    update_queries = [
        (sql, params)
        for sql, params in conn.cursor_obj.executed
        if sql.lstrip().upper().startswith("UPDATE")
    ]
    assert update_queries
    assert all("ANY(%s::uuid[])" in sql for sql, _ in update_queries)
    updated_ids = [uid for _, params in update_queries for uid in params[1]]
    assert Counter(updated_ids) == Counter(s.id for s in samples)


def test_cli_dry_run_and_apply_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample_rows = [
        (
            f"00000000-0000-0000-0000-0000000000{i:02d}",
            f"10000000-0000-0000-0000-0000000000{i:02d}",
            "psa_cert",
            f"CERT-{i}",
            True,
            f"datasets/f{i}.jpg",
            f"datasets/b{i}.jpg",
            "PSA",
            Decimal("9.0") if i % 2 else Decimal("10.0"),
            None,
            None,
            None,
            None,
            "unassigned",
            "ok",
            f"2026-12-16T09:{i:02d}:00+00:00",
        )
        for i in range(1, 11)
    ]

    dry_conn = _FakeConn([sample_rows, []])
    monkeypatch.setattr("scripts.export_dataset_manifest.get_db_connection", lambda: dry_conn)

    dry_out = tmp_path / "dry" / "manifest"
    rc_dry = run_cli(
        [
            "--dry-run",
            "--apply-db",
            "--format",
            "both",
            "--output",
            str(dry_out),
            "--seed",
            "42",
            "--ratios",
            "0.7",
            "0.15",
            "0.15",
        ]
    )
    assert rc_dry == 0
    assert dry_conn.committed is False
    assert not any(
        sql.lstrip().upper().startswith("UPDATE") for sql, _ in dry_conn.cursor_obj.executed
    )
    assert not dry_out.with_suffix(".jsonl").exists()
    assert not dry_out.with_suffix(".parquet").exists()

    apply_conn = _FakeConn([sample_rows, []])
    monkeypatch.setattr("scripts.export_dataset_manifest.get_db_connection", lambda: apply_conn)

    real_out = tmp_path / "real" / "manifest"
    rc_apply = run_cli(
        [
            "--apply-db",
            "--format",
            "both",
            "--output",
            str(real_out),
            "--seed",
            "42",
            "--ratios",
            "0.7,0.15,0.15",
        ]
    )
    assert rc_apply == 0
    assert apply_conn.committed is True
    assert real_out.with_suffix(".jsonl").exists()
    assert real_out.with_suffix(".parquet").exists()


def test_parse_ratios_variants_and_errors() -> None:
    r1 = parse_ratios(["0.7", "0.15", "0.15"])
    r2 = parse_ratios(["0.8,0.1,0.1"])
    assert (r1.train, r1.val, r1.test) == (0.7, 0.15, 0.15)
    assert (r2.train, r2.val, r2.test) == (0.8, 0.1, 0.1)

    with pytest.raises(ValueError):
        parse_ratios(["0.7", "0.2"])
    with pytest.raises(ValueError):
        parse_ratios(["0.7", "0.2", "0.2"])

    assert run_cli(["--ratios", "0.7", "0.2", "0.2"]) == 2
