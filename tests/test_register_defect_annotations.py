"""Офлайн-тесты для ml/data/register_defect_annotations.py."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from ml.data.register_defect_annotations import (
    DefectAnnotationRow,
    chunk_annotation_rows,
    insert_defect_annotations,
    load_and_validate_annotations,
    main,
    register_defect_annotations,
)
from shared.contracts import CardSide, DefectType, NormalizedBBox


class _FakeCursor:
    """Фейковый курсор psycopg с фиксацией SQL, параметров и настраиваемым RETURNING."""

    def __init__(self, returning_rows_per_call: list[list[tuple[str]]] | None = None) -> None:
        self.executed: list[tuple[str, list[object]]] = []
        self._returning_queue = list(returning_rows_per_call or [])
        self._current_rows: list[tuple[str]] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def execute(self, sql: str, params: list[object]) -> None:
        self.executed.append((sql, list(params)))
        if self._returning_queue:
            self._current_rows = self._returning_queue.pop(0)
        else:
            row_count = len(params) // 7
            self._current_rows = [(f"id-{i}",) for i in range(row_count)]

    def fetchall(self) -> list[tuple[str]]:
        return list(self._current_rows)


class _FakeConnection:
    """Фейковое подключение к БД без сети."""

    def __init__(self, returning_rows_per_call: list[list[tuple[str]]] | None = None) -> None:
        self.cursor_obj = _FakeCursor(returning_rows_per_call=returning_rows_per_call)
        self.commit_count = 0
        self.close_count = 0

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def commit(self) -> None:
        self.commit_count += 1

    def close(self) -> None:
        self.close_count += 1


def _write_jsonl(path: Path, lines: list[str | dict[str, Any]]) -> Path:
    serialized = [line if isinstance(line, str) else json.dumps(line) for line in lines]
    path.write_text("\n".join(serialized) + "\n", encoding="utf-8")
    return path


def _sample_record(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "sample_id": "550E8400-E29B-41D4-A716-446655440000",
        "side": "front",
        "defect_type": "whitening",
        "severity": 3,
        "bbox": {"x1": 0.01, "y1": 0.02, "x2": 0.08, "y2": 0.09},
        "annotator": "manual",
    }
    base.update(overrides)
    return base


def test_load_valid_all_defect_types_and_sides(tmp_path: Path) -> None:
    """Проверяет все 8 классов DefectType, обе стороны, дефолт is_verified и игнор лишних ключей."""
    records = []
    for idx, defect_type in enumerate(DefectType):
        side = CardSide.FRONT.value if idx % 2 == 0 else CardSide.BACK.value
        record = _sample_record(
            defect_type=defect_type.value,
            side=side,
            severity=(idx % 5) + 1,
            bbox={"x1": 0.05 + idx * 0.01, "y1": 0.1, "x2": 0.2 + idx * 0.01, "y2": 0.3},
            extra_ignored="should_be_ignored",
        )
        if idx == 0:
            record["is_verified"] = True
        records.append(record)

    jsonl_path = _write_jsonl(tmp_path / "valid.jsonl", records)
    result = load_and_validate_annotations(jsonl_path)

    assert result.errors == []
    assert result.skipped == 0
    assert len(result.rows) == 8
    assert result.rows[0].sample_id == "550e8400-e29b-41d4-a716-446655440000"
    assert result.rows[0].is_verified is True
    assert all(row.is_verified is False for row in result.rows[1:])
    assert {row.defect_type for row in result.rows} == set(DefectType)
    assert {row.side for row in result.rows} == {CardSide.FRONT, CardSide.BACK}


def test_load_validation_errors_with_line_numbers(tmp_path: Path) -> None:
    """Проверяет сбор ошибок с номерами строк (с 1) и пропуск пустых строк."""
    lines: list[str | dict[str, Any]] = [
        "",
        "{broken json",
        _sample_record(sample_id="not-a-uuid"),
        _sample_record(side="left"),
        _sample_record(defect_type="unknown_defect"),
        _sample_record(severity=0),
        _sample_record(severity=6),
        _sample_record(severity=True),
        _sample_record(bbox={"x1": 0.5, "y1": 0.2, "x2": 0.5, "y2": 0.4}),
        _sample_record(bbox={"x1": 0.1, "y1": 0.2, "x2": 1.2, "y2": 0.4}),
        _sample_record(annotator="   "),
        _sample_record(is_verified="yes"),
        _sample_record(),
    ]
    jsonl_path = _write_jsonl(tmp_path / "errors.jsonl", lines)
    result = load_and_validate_annotations(jsonl_path)

    assert len(result.rows) == 1
    assert result.skipped == 0
    assert len(result.errors) == 11
    assert result.errors[0].startswith("строка 2:")
    assert result.errors[1].startswith("строка 3:")
    assert result.errors[2].startswith("строка 4:")
    assert result.errors[3].startswith("строка 5:")
    assert result.errors[4].startswith("строка 6:")
    assert result.errors[5].startswith("строка 7:")
    assert result.errors[6].startswith("строка 8:")
    assert result.errors[7].startswith("строка 9:")
    assert result.errors[8].startswith("строка 10:")
    assert result.errors[9].startswith("строка 11:")
    assert result.errors[10].startswith("строка 12:")


def test_load_deduplicates_within_batch(tmp_path: Path) -> None:
    """Дубликаты по (sample_id, side, defect_type, x1, y1, x2, y2) считаются в skipped."""
    first = _sample_record(severity=2, annotator="manual")
    dup_same_key = _sample_record(severity=5, annotator="active_learning_v1")
    different_side = _sample_record(side="back")

    jsonl_path = _write_jsonl(tmp_path / "dedup.jsonl", [first, dup_same_key, different_side])
    result = load_and_validate_annotations(jsonl_path)

    assert result.errors == []
    assert result.skipped == 1
    assert len(result.rows) == 2
    assert result.rows[0].side == CardSide.FRONT
    assert result.rows[1].side == CardSide.BACK


def test_chunk_annotation_rows_splits_and_preserves_order() -> None:
    """Чанкинг по max_bytes разбивает строки на несколько чанков и сохраняет порядок."""
    assert chunk_annotation_rows([]) == []

    rows = [
        DefectAnnotationRow(
            sample_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"sample-{i}")),
            side=CardSide.FRONT,
            defect_type=DefectType.SCRATCH,
            severity=(i % 5) + 1,
            bbox=NormalizedBBox(x1=0.1, y1=0.1, x2=0.2, y2=0.2),
            annotator=f"manual-{i}",
            is_verified=False,
        )
        for i in range(6)
    ]

    chunks = chunk_annotation_rows(rows, max_bytes=900)
    assert len(chunks) > 1
    flattened = [row for chunk in chunks for row in chunk]
    assert flattened == rows

    with pytest.raises(ValueError):
        chunk_annotation_rows(rows, max_bytes=0)


def test_insert_defect_annotations_sql_casts_and_empty_noop() -> None:
    """Проверяет SQL с NOT EXISTS, явными кастами, RETURNING id и подсчёт inserted/skipped."""
    conn_empty = _FakeConnection()
    assert insert_defect_annotations(conn_empty, []) == (0, 0)
    assert conn_empty.cursor_obj.executed == []
    assert conn_empty.commit_count == 0

    rows = [
        DefectAnnotationRow(
            sample_id="550e8400-e29b-41d4-a716-446655440000",
            side=CardSide.FRONT,
            defect_type=DefectType.WHITENING,
            severity=3,
            bbox=NormalizedBBox(x1=0.01, y1=0.02, x2=0.08, y2=0.09),
            annotator="manual",
            is_verified=False,
        ),
        DefectAnnotationRow(
            sample_id="550e8400-e29b-41d4-a716-446655440001",
            side=CardSide.BACK,
            defect_type=DefectType.CREASE,
            severity=5,
            bbox=NormalizedBBox(x1=0.1, y1=0.2, x2=0.3, y2=0.4),
            annotator="synthetic",
            is_verified=True,
        ),
    ]
    conn = _FakeConnection(returning_rows_per_call=[[("new-id-1",)]])
    inserted, skipped_existing = insert_defect_annotations(conn, rows)

    assert inserted == 1
    assert skipped_existing == 1
    assert conn.commit_count == 1
    assert len(conn.cursor_obj.executed) == 1

    sql, params = conn.cursor_obj.executed[0]
    assert "INSERT INTO defect_annotations" in sql
    assert "WHERE NOT EXISTS" in sql
    assert "::uuid" in sql
    assert "::text" in sql
    assert "::smallint" in sql
    assert "::jsonb" in sql
    assert "::boolean" in sql
    assert "RETURNING id" in sql
    assert len(params) == 14
    assert json.loads(str(params[4])) == {"x1": 0.01, "y1": 0.02, "x2": 0.08, "y2": 0.09}


def test_register_defect_annotations_dry_run_and_chunked_conn(tmp_path: Path) -> None:
    """dry_run=True не трогает conn; с conn != None пишет чанками и не закрывает conn."""
    records = [
        _sample_record(
            sample_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"card-{i}")),
            annotator="manual",
        )
        for i in range(4)
    ]
    jsonl_path = _write_jsonl(tmp_path / "batch.jsonl", records)

    dry_conn = _FakeConnection()
    dry_report = register_defect_annotations(jsonl_path, dry_run=True, conn=dry_conn)
    assert dry_report.total == 4
    assert dry_report.prepared == 4
    assert dry_report.inserted == 0
    assert dry_report.skipped == 0
    assert dry_report.failed == 0
    assert dry_report.chunks == 0
    assert dry_conn.cursor_obj.executed == []

    live_conn = _FakeConnection(
        returning_rows_per_call=[[("id-1",)], [("id-2",)], [], [("id-4",)]],
    )
    report = register_defect_annotations(
        jsonl_path,
        dry_run=False,
        conn=live_conn,
        max_chunk_bytes=800,
    )
    assert report.total == 4
    assert report.prepared == 4
    assert report.inserted == 3
    assert report.skipped == 1
    assert report.failed == 0
    assert report.chunks >= 2
    assert live_conn.close_count == 0


def test_cli_main_dry_run_and_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Проверяет stdout JSON, сохранение --report и коды возврата 0 и 1."""
    ok_path = _write_jsonl(tmp_path / "ok.jsonl", [_sample_record()])
    report_path = tmp_path / "nested" / "report.json"

    exit_ok = main(["--annotations", str(ok_path), "--dry-run", "--report", str(report_path)])
    assert exit_ok == 0

    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload == {
        "total": 1,
        "prepared": 1,
        "inserted": 0,
        "skipped": 0,
        "failed": 0,
        "chunks": 0,
        "errors": [],
    }
    assert report_path.is_file()
    raw_report = report_path.read_text(encoding="utf-8")
    assert raw_report.endswith("\n")
    assert json.loads(raw_report) == stdout_payload

    bad_path = _write_jsonl(tmp_path / "bad.jsonl", [_sample_record(severity=99)])
    exit_bad = main(["--annotations", str(bad_path), "--dry-run"])
    assert exit_bad == 1
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["failed"] == 1

    empty_path = _write_jsonl(tmp_path / "empty.jsonl", [""])
    exit_empty = main(["--annotations", str(empty_path), "--dry-run"])
    assert exit_empty == 1

    exit_missing = main(["--annotations", str(tmp_path / "missing.jsonl"), "--dry-run"])
    assert exit_missing == 1
