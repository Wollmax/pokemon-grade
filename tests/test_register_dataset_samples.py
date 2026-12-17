"""Офлайн-тесты для ml/data/register_dataset_samples.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from ml.data.register_dataset_samples import (
    DatasetSampleRow,
    SampleMetadata,
    build_sample_rows,
    insert_dataset_samples,
    load_metadata,
    main,
    register_dataset_samples,
)


class FakeCursor:
    """Контекстный менеджер курсора для фейкового соединения."""

    def __init__(self, connection: FakeConnection) -> None:
        self._connection = connection

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        self._connection.executed.append((sql, params))

    def fetchall(self) -> list[tuple[str]]:
        return [(identifier,) for identifier in self._connection.returned_ids]


class FakeConnection:
    """Фейковое соединение с БД без обращения к сети/Supabase."""

    def __init__(self, returned_ids: list[str] | None = None) -> None:
        self.returned_ids = list(returned_ids or [])
        self.executed: list[tuple[str, Any]] = []
        self.cursor_calls = 0
        self.commit_calls = 0
        self.close_calls = 0

    def cursor(self) -> FakeCursor:
        self.cursor_calls += 1
        return FakeCursor(self)

    def commit(self) -> None:
        self.commit_calls += 1

    def close(self) -> None:
        self.close_calls += 1


def _write_image(path: Path) -> None:
    """Создаёт минимальное валидное изображение на диске."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(path.suffix, image)
    assert ok
    path.write_bytes(encoded.tobytes())


def _write_jsonl(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_row(**overrides: Any) -> DatasetSampleRow:
    data: dict[str, Any] = {
        "source": "psa_cert",
        "source_cert_number": "111",
        "is_slabbed": True,
        "front_image_key": "datasets/ds/a.jpg",
        "back_image_key": None,
        "grading_company": "PSA",
        "ground_truth_grade": 9.0,
        "quality_flag": "ok",
    }
    data.update(overrides)
    return DatasetSampleRow(**data)


def test_build_sample_rows_maps_keys_and_normalizes_paths(tmp_path: Path) -> None:
    _write_image(tmp_path / "train" / "images" / "charizard_01.jpg")
    _write_image(tmp_path / "train" / "images" / "charizard_01_back.jpg")
    _write_image(tmp_path / "raw.png")

    records = [
        SampleMetadata(
            image="./train\\images\\charizard_01.jpg",
            source=" psa_cert ",
            source_cert_number=" 84512367 ",
            grading_company=" PSA ",
            ground_truth_grade=9,
            back_image="train/images/charizard_01_back.jpg",
        ),
        SampleMetadata(
            image="raw.png",
            source="manual_raw",
            ground_truth_grade=8.5,
            is_slabbed=False,
        ),
    ]

    result = build_sample_rows(
        tmp_path,
        records,
        dataset="psa_cards",
        prefix="custom-prefix",
    )

    assert result.errors == []
    assert result.skipped == 0
    assert len(result.rows) == 2

    front_row = result.rows[0]
    assert front_row.front_image_key == ("custom-prefix/psa_cards/train/images/charizard_01.jpg")
    assert front_row.back_image_key == (
        "custom-prefix/psa_cards/train/images/charizard_01_back.jpg"
    )
    assert front_row.source == "psa_cert"
    assert front_row.source_cert_number == "84512367"
    assert front_row.grading_company == "PSA"
    assert front_row.is_slabbed is True
    assert front_row.quality_flag == "ok"
    assert front_row.ground_truth_grade == 9.0
    assert isinstance(front_row.ground_truth_grade, float)

    raw_row = result.rows[1]
    assert raw_row.front_image_key == "custom-prefix/psa_cards/raw.png"
    assert raw_row.back_image_key is None
    assert raw_row.source == "manual_raw"
    assert raw_row.is_slabbed is False
    assert raw_row.quality_flag == "ok"
    assert raw_row.ground_truth_grade == 8.5
    assert raw_row.source_cert_number is None
    assert raw_row.grading_company is None


def test_build_sample_rows_collects_validation_errors(tmp_path: Path) -> None:
    good_path = tmp_path / "good.jpg"
    _write_image(good_path)
    (tmp_path / "note.txt").write_text("not an image", encoding="utf-8")
    absolute_path = str(good_path.resolve())

    records = [
        SampleMetadata(image="good.jpg", source="manual_raw", ground_truth_grade=8),
        SampleMetadata(image="missing.jpg", source="manual_raw"),
        SampleMetadata(image="../outside.jpg", source="manual_raw"),
        SampleMetadata(image=absolute_path, source="manual_raw"),
        SampleMetadata(image="note.txt", source="manual_raw"),
        SampleMetadata(image="good.jpg", source="manual_raw", ground_truth_grade=10.5),
        SampleMetadata(image="good.jpg", source="manual_raw", quality_flag="sharp"),
        SampleMetadata(
            image="good.jpg",
            source="psa_cert",
            source_cert_number="123",
            grading_company=None,
        ),
        SampleMetadata(
            image="good.jpg",
            source="psa_cert",
            source_cert_number="456",
            grading_company="PSA",
            back_image="missing_back.jpg",
        ),
    ]

    result = build_sample_rows(tmp_path, records, dataset="ds")

    assert len(result.rows) == 1
    assert result.rows[0].front_image_key == "datasets/ds/good.jpg"
    assert result.rows[0].ground_truth_grade == 8.0
    assert result.skipped == 0

    assert len(result.errors) == 8
    joined = "\n".join(result.errors)
    assert "missing.jpg" in joined
    assert "../outside.jpg" in joined
    assert absolute_path in joined
    assert "note.txt" in joined
    assert "10.5" in joined
    assert "sharp" in joined
    assert "grading_company" in joined
    assert "missing_back.jpg" in joined

    with pytest.raises(FileNotFoundError):
        build_sample_rows(tmp_path / "missing_dir", [], dataset="ds")


def test_build_sample_rows_deduplicates_within_batch(tmp_path: Path) -> None:
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        _write_image(tmp_path / name)

    records = [
        SampleMetadata(
            image="a.jpg",
            source="psa_cert",
            source_cert_number="111",
            grading_company="PSA",
        ),
        SampleMetadata(
            image="b.jpg",
            source="psa_cert",
            source_cert_number="111",
            grading_company="PSA",
        ),
        SampleMetadata(
            image="a.jpg",
            source="psa_cert",
            source_cert_number="222",
            grading_company="PSA",
        ),
        SampleMetadata(image="c.jpg", source="manual_raw"),
        SampleMetadata(image="d.jpg", source="manual_raw"),
    ]

    result = build_sample_rows(tmp_path, records, dataset="ds")

    assert result.errors == []
    assert result.skipped == 2
    assert [row.front_image_key for row in result.rows] == [
        "datasets/ds/a.jpg",
        "datasets/ds/c.jpg",
        "datasets/ds/d.jpg",
    ]
    assert result.rows[0].source_cert_number == "111"


def test_load_metadata_skips_blanks_and_reports_bad_lines(tmp_path: Path) -> None:
    metadata_path = tmp_path / "metadata.jsonl"
    lines = [
        json.dumps(
            {
                "image": "a.jpg",
                "source": "psa_cert",
                "source_cert_number": "1",
                "grading_company": "PSA",
                "ground_truth_grade": 9,
                "unknown_key": "ignored",
            }
        ),
        "",
        "   ",
        "{broken json",
        json.dumps({"source": "psa_cert"}),
        json.dumps(
            {
                "image": "b.jpg",
                "source": "manual_raw",
                "ground_truth_grade": 8.5,
                "is_slabbed": False,
                "quality_flag": "glare",
                "back_image": "  ",
                "source_cert_number": "",
            }
        ),
        json.dumps(["not", "an", "object"]),
    ]
    _write_jsonl(metadata_path, lines)

    records, errors = load_metadata(metadata_path)

    assert len(records) == 2
    first = records[0]
    assert first.image == "a.jpg"
    assert first.source == "psa_cert"
    assert first.source_cert_number == "1"
    assert first.grading_company == "PSA"
    assert first.ground_truth_grade == 9.0
    assert first.is_slabbed is True
    assert first.quality_flag == "ok"

    second = records[1]
    assert second.image == "b.jpg"
    assert second.source == "manual_raw"
    assert second.ground_truth_grade == 8.5
    assert second.is_slabbed is False
    assert second.quality_flag == "glare"
    assert second.back_image is None
    assert second.source_cert_number is None

    assert len(errors) == 3
    assert errors[0].startswith("строка 4:")
    assert errors[1].startswith("строка 5:")
    assert errors[2].startswith("строка 7:")

    with pytest.raises(FileNotFoundError):
        load_metadata(tmp_path / "missing.jsonl")


def test_insert_dataset_samples_empty_rows_does_not_touch_conn() -> None:
    conn = FakeConnection(returned_ids=["ignored"])

    assert insert_dataset_samples(conn, []) == (0, 0)
    assert conn.cursor_calls == 0
    assert conn.commit_calls == 0
    assert conn.executed == []


def test_insert_dataset_samples_executes_single_multi_row_insert() -> None:
    rows = [
        _make_row(source_cert_number="111", front_image_key="datasets/ds/a.jpg"),
        _make_row(
            source_cert_number="222",
            front_image_key="datasets/ds/b.jpg",
            back_image_key="datasets/ds/b_back.jpg",
            ground_truth_grade=9.5,
        ),
        _make_row(
            source="manual_raw",
            source_cert_number=None,
            grading_company=None,
            front_image_key="datasets/ds/c.jpg",
            ground_truth_grade=None,
            is_slabbed=False,
            quality_flag="glare",
        ),
    ]
    conn = FakeConnection(returned_ids=["id-1", "id-2"])

    result = insert_dataset_samples(conn, rows)

    assert result == (2, 1)
    assert conn.cursor_calls == 1
    assert conn.commit_calls == 1
    assert len(conn.executed) == 1

    sql, params = conn.executed[0]
    assert "INSERT INTO dataset_samples" in sql
    assert "ON CONFLICT (grading_company, source_cert_number) DO NOTHING" in sql
    assert "RETURNING id" in sql
    assert "'unassigned'" in sql
    assert sql.count("%s") == len(rows) * 8
    assert len(params) == len(rows) * 8
    assert params[:8] == [
        rows[0].source,
        rows[0].source_cert_number,
        rows[0].is_slabbed,
        rows[0].front_image_key,
        rows[0].back_image_key,
        rows[0].grading_company,
        rows[0].ground_truth_grade,
        rows[0].quality_flag,
    ]
    assert params[16] == "manual_raw"
    assert params[17] is None
    assert params[18] is False
    assert params[21] is None
    assert params[23] == "glare"


def test_register_dataset_samples_dry_run_does_not_touch_conn(tmp_path: Path) -> None:
    _write_image(tmp_path / "images" / "front_1.jpg")
    _write_image(tmp_path / "images" / "front_2.jpg")
    metadata_path = tmp_path / "metadata.jsonl"
    lines = [
        json.dumps(
            {
                "image": "images/front_1.jpg",
                "source": "psa_cert",
                "source_cert_number": "111",
                "grading_company": "PSA",
                "ground_truth_grade": 9,
            }
        ),
        json.dumps(
            {
                "image": "images/front_2.jpg",
                "source": "manual_raw",
                "ground_truth_grade": 8.5,
            }
        ),
        "{broken json",
        json.dumps({"image": "images/missing.jpg", "source": "manual_raw"}),
        json.dumps(
            {
                "image": "images/front_2.jpg",
                "source": "psa_cert",
                "source_cert_number": "222",
                "grading_company": "PSA",
            }
        ),
    ]
    _write_jsonl(metadata_path, lines)
    conn = FakeConnection(returned_ids=["id-1"])

    report = register_dataset_samples(
        tmp_path,
        metadata_path,
        dataset="psa_cards",
        dry_run=True,
        conn=conn,
    )

    assert report.dataset == "psa_cards"
    assert report.total == 5
    assert report.prepared == 2
    assert report.inserted == 0
    assert report.skipped == 1
    assert report.failed == 2
    assert len(report.errors) == 2
    assert any(error.startswith("строка 3:") for error in report.errors)
    assert conn.cursor_calls == 0
    assert conn.commit_calls == 0
    assert conn.close_calls == 0
    assert conn.executed == []
    assert report.to_dict() == {
        "dataset": "psa_cards",
        "total": 5,
        "prepared": 2,
        "inserted": 0,
        "skipped": 1,
        "failed": 2,
        "errors": list(report.errors),
    }


def test_main_dry_run_writes_stdout_json_and_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "psa_cards"
    _write_image(input_dir / "train" / "images" / "charizard_01.jpg")
    _write_image(input_dir / "train" / "images" / "raw_02.jpg")
    metadata_path = tmp_path / "metadata.jsonl"
    _write_jsonl(
        metadata_path,
        [
            json.dumps(
                {
                    "image": "train/images/charizard_01.jpg",
                    "source": "psa_cert",
                    "source_cert_number": "84512367",
                    "grading_company": "PSA",
                    "ground_truth_grade": 9,
                }
            ),
            json.dumps(
                {
                    "image": "train/images/raw_02.jpg",
                    "source": "manual_raw",
                    "ground_truth_grade": 8.5,
                    "is_slabbed": False,
                }
            ),
        ],
    )
    report_path = tmp_path / "nested" / "reports" / "register_report.json"

    exit_code = main(
        [
            "--input-dir",
            str(input_dir),
            "--metadata",
            str(metadata_path),
            "--dataset",
            "psa_cards",
            "--dry-run",
            "--report",
            str(report_path),
        ]
    )

    captured = capsys.readouterr()
    expected = {
        "dataset": "psa_cards",
        "total": 2,
        "prepared": 2,
        "inserted": 0,
        "skipped": 0,
        "failed": 0,
        "errors": [],
    }
    assert exit_code == 0
    assert captured.err == ""
    assert json.loads(captured.out) == expected
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert json.loads(report_text) == expected
    assert report_text.endswith("\n")


def test_main_returns_1_when_metadata_has_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "ds"
    _write_image(input_dir / "ok.jpg")
    metadata_path = tmp_path / "metadata.jsonl"
    _write_jsonl(
        metadata_path,
        [
            json.dumps({"image": "ok.jpg", "source": "manual_raw"}),
            "{broken json",
        ],
    )

    exit_code = main(
        [
            "--input-dir",
            str(input_dir),
            "--metadata",
            str(metadata_path),
            "--dataset",
            "ds",
            "--dry-run",
        ]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 1
    assert payload["total"] == 2
    assert payload["prepared"] == 1
    assert payload["failed"] == 1
    assert any(error.startswith("строка 2:") for error in payload["errors"])


def test_main_returns_1_with_stderr_when_input_dir_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    metadata_path = tmp_path / "metadata.jsonl"
    _write_jsonl(
        metadata_path,
        [json.dumps({"image": "a.jpg", "source": "manual_raw"})],
    )
    missing_input_dir = tmp_path / "missing_input"

    exit_code = main(
        [
            "--input-dir",
            str(missing_input_dir),
            "--metadata",
            str(metadata_path),
            "--dataset",
            "ds",
            "--dry-run",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "не найдена" in captured.err
    assert str(missing_input_dir) in captured.err
