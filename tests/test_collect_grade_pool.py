"""Офлайн-тесты для ml/data/collect_grade_pool.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from ml.data.collect_grade_pool import (
    REQUIRED_COLUMNS,
    PoolManifestReport,
    build_pool_manifest,
    main,
)
from ml.data.register_dataset_samples import load_metadata

CSV_FIELDS: list[str] = [
    *REQUIRED_COLUMNS,
    "back_image",
    "is_slabbed",
    "quality_flag",
]


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(path.suffix, image)
    assert ok
    path.write_bytes(encoded.tobytes())


def _row(**overrides: Any) -> dict[str, str]:
    data: dict[str, str] = {
        "image": "cards\\a.jpg",
        "source": "psa_cert",
        "source_cert_number": "111",
        "grading_company": "PSA",
        "ground_truth_grade": "10",
        "source_url": "https://example.com/cert/111",
        "license": "CC-BY-4.0",
        "back_image": "",
        "is_slabbed": "",
        "quality_flag": "",
    }
    data.update({key: str(value) for key, value in overrides.items()})
    return data


def _write_csv(path: Path, rows: list[dict[str, str]], fields: list[str] | None = None) -> None:
    fieldnames = fields or CSV_FIELDS
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def test_build_pool_manifest_valid_and_compatible_with_load_metadata(tmp_path: Path) -> None:
    _write_image(tmp_path / "cards" / "a.jpg")
    _write_image(tmp_path / "cards" / "a_back.png")
    _write_image(tmp_path / "cards" / "b.jpeg")
    csv_path = tmp_path / "pool.csv"
    manifest_path = tmp_path / "out" / "manifest.jsonl"
    rows = [
        _row(
            image="./cards\\a.jpg",
            back_image="cards/a_back.png",
            grading_company=" psa ",
            ground_truth_grade="10",
            is_slabbed="TRUE",
            quality_flag="ok",
        ),
        _row(
            image="cards/b.jpeg",
            source="cgc_auction",
            source_cert_number="222",
            grading_company="CGC",
            ground_truth_grade="9.5",
            is_slabbed="False",
            quality_flag="glare",
        ),
    ]
    _write_csv(csv_path, rows)

    report = build_pool_manifest(tmp_path, csv_path, manifest_path, min_samples=2)

    assert isinstance(report, PoolManifestReport)
    assert report.total_rows == 2
    assert report.valid == 2
    assert report.skipped_duplicates == 0
    assert report.errors == ()
    assert report.grade_counts == {"9.5": 1, "10.0": 1}
    assert report.company_counts == {"PSA": 1, "CGC": 1, "TAG": 0, "BGS": 0}
    assert report.front_images == 2
    assert report.back_images == 1
    assert report.is_ready is True

    payload = report.to_dict()
    assert payload["valid"] == 2
    assert payload["errors"] == []
    assert payload["is_ready"] is True

    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert list(first.keys()) == [
        "image",
        "source",
        "source_cert_number",
        "grading_company",
        "ground_truth_grade",
        "back_image",
        "is_slabbed",
        "quality_flag",
        "source_url",
        "license",
    ]
    assert first["image"] == "cards/a.jpg"
    assert first["back_image"] == "cards/a_back.png"
    assert first["grading_company"] == "PSA"
    assert first["ground_truth_grade"] == 10.0
    assert isinstance(first["ground_truth_grade"], float)
    assert first["is_slabbed"] is True
    assert first["quality_flag"] == "ok"

    second = json.loads(lines[1])
    assert second["back_image"] is None
    assert second["ground_truth_grade"] == 9.5
    assert second["is_slabbed"] is False
    assert second["quality_flag"] == "glare"

    records, errors = load_metadata(manifest_path)
    assert errors == []
    assert len(records) == 2
    assert records[0].image == "cards/a.jpg"
    assert records[0].source_cert_number == "111"
    assert records[0].grading_company == "PSA"
    assert records[0].ground_truth_grade == 10.0
    assert records[0].back_image == "cards/a_back.png"
    assert records[1].image == "cards/b.jpeg"
    assert records[1].is_slabbed is False
    assert records[1].quality_flag == "glare"


def test_build_pool_manifest_skips_duplicates_by_cert_and_image(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.jpg")
    _write_image(tmp_path / "b.jpg")
    _write_image(tmp_path / "c.jpg")
    csv_path = tmp_path / "pool.csv"
    manifest_path = tmp_path / "manifest.jsonl"
    rows = [
        _row(image="a.jpg", source_cert_number="111"),
        _row(image="b.jpg", source_cert_number="111"),
        _row(image="a.jpg", grading_company="CGC", source_cert_number="222"),
        _row(image="c.jpg", grading_company="BGS", source_cert_number="333"),
    ]
    _write_csv(csv_path, rows)

    report = build_pool_manifest(tmp_path, csv_path, manifest_path)

    assert report.total_rows == 4
    assert report.valid == 2
    assert report.skipped_duplicates == 2
    assert report.errors == ()
    assert report.company_counts["PSA"] == 1
    assert report.company_counts["BGS"] == 1
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["image"] for line in lines] == ["a.jpg", "c.jpg"]
    assert report.is_ready is False


def test_build_pool_manifest_collects_all_validation_errors(tmp_path: Path) -> None:
    _write_image(tmp_path / "ok.jpg")
    _write_image(tmp_path / "back.png")
    csv_path = tmp_path / "pool.csv"
    manifest_path = tmp_path / "manifest.jsonl"
    rows = [
        _row(image="missing.jpg", source_cert_number="1"),
        _row(image=str((tmp_path / "ok.jpg").resolve()), source_cert_number="2"),
        _row(image="../outside.jpg", source_cert_number="3"),
        _row(image="bad.gif", source_cert_number="4"),
        _row(image="ok.jpg", back_image="./ok.jpg", source_cert_number="5"),
        _row(image="ok.jpg", back_image="missing_back.png", source_cert_number="6"),
        _row(image="ok.jpg", source="   ", source_cert_number="7"),
        _row(image="ok.jpg", source_cert_number=""),
        _row(image="ok.jpg", source_url="", source_cert_number="8"),
        _row(image="ok.jpg", license="  ", source_cert_number="9"),
        _row(image="ok.jpg", grading_company="PSX", source_cert_number="10"),
        _row(image="ok.jpg", ground_truth_grade="NaN", source_cert_number="11"),
        _row(image="ok.jpg", ground_truth_grade="inf", source_cert_number="12"),
        _row(image="ok.jpg", ground_truth_grade="10.5", source_cert_number="13"),
        _row(image="ok.jpg", ground_truth_grade="0.5", source_cert_number="14"),
        _row(image="ok.jpg", ground_truth_grade="9.55", source_cert_number="15"),
        _row(image="ok.jpg", ground_truth_grade="abc", source_cert_number="16"),
        _row(image="ok.jpg", is_slabbed="yes", source_cert_number="17"),
        _row(image="ok.jpg", quality_flag="bad", source_cert_number="18"),
    ]
    # Явно оставляем пустой source_cert_number в строке 9 (индекс 7).
    rows[7]["source_cert_number"] = ""
    _write_csv(csv_path, rows)

    report = build_pool_manifest(tmp_path, csv_path, manifest_path)

    assert report.total_rows == len(rows)
    assert report.valid == 0
    assert report.errors and len(report.errors) == len(rows)
    assert report.errors[0].startswith("строка 2:")
    assert report.errors[-1].startswith(f"строка {len(rows) + 1}:")
    assert report.front_images == 0
    assert report.back_images == 0
    assert report.grade_counts == {}
    assert report.is_ready is False
    assert manifest_path.read_text(encoding="utf-8") == ""


def test_build_pool_manifest_accepts_slabbed_case_and_defaults(tmp_path: Path) -> None:
    for name in ("a.jpg", "b.png", "c.jpeg", "d.webp"):
        _write_image(tmp_path / name)
    csv_path = tmp_path / "pool.csv"
    manifest_path = tmp_path / "manifest.jsonl"
    rows = [
        _row(image="a.jpg", source_cert_number="1", is_slabbed="true", quality_flag=""),
        _row(image="b.png", source_cert_number="2", is_slabbed="FALSE", quality_flag="ok"),
        _row(image="c.jpeg", source_cert_number="3", is_slabbed="", quality_flag="blurry"),
        _row(image="d.webp", source_cert_number="4", is_slabbed="FaLsE", quality_flag="rejected"),
    ]
    _write_csv(csv_path, rows)

    report = build_pool_manifest(tmp_path, csv_path, manifest_path)

    assert report.errors == ()
    assert report.valid == 4
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [record["is_slabbed"] for record in records] == [True, False, True, False]
    assert [record["quality_flag"] for record in records] == [
        "ok",
        "ok",
        "blurry",
        "rejected",
    ]


def test_build_pool_manifest_handles_missing_required_columns(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.jpg")
    csv_path = tmp_path / "pool.csv"
    manifest_path = tmp_path / "manifest.jsonl"
    _write_csv(csv_path, [{"image": "a.jpg"}], fields=["image"])

    report = build_pool_manifest(tmp_path, csv_path, manifest_path)

    assert report.total_rows == 1
    assert report.valid == 0
    assert len(report.errors) == 1
    assert "отсутствуют обязательные колонки" in report.errors[0]
    assert report.is_ready is False
    assert manifest_path.read_text(encoding="utf-8") == ""


def test_main_exit_codes_ready_flag_and_report(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.jpg")
    csv_path = tmp_path / "pool.csv"
    manifest_path = tmp_path / "manifest.jsonl"
    report_path = tmp_path / "reports" / "report.json"
    _write_csv(csv_path, [_row(image="a.jpg")])

    ready_code = main(
        [
            "--input-dir",
            str(tmp_path),
            "--source-table",
            str(csv_path),
            "--output-manifest",
            str(manifest_path),
            "--min-samples",
            "1",
            "--report",
            str(report_path),
        ]
    )
    assert ready_code == 0
    ready_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert ready_report["is_ready"] is True
    assert ready_report["valid"] == 1
    assert len(manifest_path.read_text(encoding="utf-8").splitlines()) == 1

    not_ready_code = main(
        [
            "--input-dir",
            str(tmp_path),
            "--source-table",
            str(csv_path),
            "--output-manifest",
            str(manifest_path),
            "--min-samples",
            "2",
            "--report",
            str(report_path),
        ]
    )
    assert not_ready_code == 1
    not_ready_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert not_ready_report["is_ready"] is False
    assert not_ready_report["valid"] == 1
    assert len(manifest_path.read_text(encoding="utf-8").splitlines()) == 1


def test_main_errors_prevent_ready_state(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.jpg")
    csv_path = tmp_path / "pool.csv"
    manifest_path = tmp_path / "manifest.jsonl"
    _write_csv(
        csv_path,
        [
            _row(image="a.jpg", source_cert_number="1"),
            _row(image="missing.jpg", source_cert_number="2"),
        ],
    )

    code = main(
        [
            "--input-dir",
            str(tmp_path),
            "--source-table",
            str(csv_path),
            "--output-manifest",
            str(manifest_path),
            "--min-samples",
            "1",
        ]
    )

    assert code == 1
    assert len(manifest_path.read_text(encoding="utf-8").splitlines()) == 1


def test_build_pool_manifest_raises_for_missing_inputs(tmp_path: Path) -> None:
    csv_path = tmp_path / "pool.csv"
    _write_csv(csv_path, [])

    with pytest.raises(FileNotFoundError):
        build_pool_manifest(tmp_path / "missing", csv_path, tmp_path / "out.jsonl")
    with pytest.raises(FileNotFoundError):
        build_pool_manifest(tmp_path, tmp_path / "missing.csv", tmp_path / "out.jsonl")
