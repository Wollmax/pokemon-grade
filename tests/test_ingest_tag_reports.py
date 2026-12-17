"""Офлайн-тесты для ml/data/ingest_tag_reports.py."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from PIL import Image

from ml.data.ingest_tag_reports import (
    ingest_tag_reports,
    load_tag_records,
    main,
    parse_tag_metadata,
)


def _jpeg_bytes(color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 90), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _sample_metadata(
    cert: str, *, category: str = "Pokémon", grade: float = 9.5
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "certificate": cert,
        "card": {"name": "Pikachu", "category": category, "set": "Base Set", "number": "58/102"},
        "labels": {"tag_grade": grade},
        "images": {
            "front_main": f"https://example.com/{cert}_front.jpg",
            "back_main": f"https://example.com/{cert}_back.jpg",
            "front_surface_composite": f"https://example.com/{cert}_front_sfx.jpg",
            "back_surface_composite": f"https://example.com/{cert}_back_sfx.jpg",
        },
    }


def test_parse_tag_metadata_filters_non_pokemon_and_invalid_grade() -> None:
    assert parse_tag_metadata(_sample_metadata("C1", category="Magic")) is None
    assert parse_tag_metadata(_sample_metadata("C2", grade=11.0)) is None
    rec = parse_tag_metadata(_sample_metadata("C3", grade=8.5), image_variant="composite")
    assert rec is not None
    assert rec.certificate == "C3"
    assert rec.ground_truth_grade == 8.5
    assert rec.front_url.endswith("_front_sfx.jpg")


def test_ingest_tag_reports_zip_idempotent_and_manifest(tmp_path: Path) -> None:
    zip_path = tmp_path / "tag.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "dataset/samples/C100/metadata.json", json.dumps(_sample_metadata("C100", grade=10.0))
        )
        zf.writestr(
            "dataset/samples/C101/metadata.json",
            json.dumps(_sample_metadata("C101", category="Sports")),
        )
        zf.writestr(
            "dataset/samples/C102/metadata.json", json.dumps(_sample_metadata("C102", grade=7.5))
        )

    records, total, skipped = load_tag_records(zip_path)
    assert total == 3
    assert skipped == 1
    assert [r.certificate for r in records] == ["C100", "C102"]

    img_bytes = _jpeg_bytes()
    calls: list[str] = []

    def fake_fetcher(url: str, timeout: float) -> bytes:
        del timeout
        calls.append(url)
        if "C102_back" in url:
            raise TimeoutError("simulated timeout")
        return img_bytes

    out_dir = tmp_path / "tag_pool"
    manifest_path = tmp_path / "tag_manifest.jsonl"
    report = ingest_tag_reports(
        zip_path,
        out_dir,
        manifest_path,
        workers=2,
        retries=0,
        fetcher=fake_fetcher,
    )
    assert report.valid_records == 2
    assert report.downloaded_files == 3
    assert report.failed_downloads == 1
    assert report.manifest_rows == 1

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["source_cert_number"] == "C100"
    assert rows[0]["grading_company"] == "TAG"
    assert rows[0]["ground_truth_grade"] == 10.0
    assert (out_dir / rows[0]["image"]).is_file()
    assert (out_dir / rows[0]["back_image"]).is_file()

    # Повторный запуск не перекачивает существующие файлы
    calls.clear()
    report2 = ingest_tag_reports(
        zip_path,
        out_dir,
        manifest_path,
        workers=2,
        retries=0,
        fetcher=lambda u, t: img_bytes,
    )
    assert report2.skipped_existing == 3
    assert report2.downloaded_files == 1
    assert report2.manifest_rows == 2


def test_cli_main_from_directory(tmp_path: Path) -> None:
    sample_dir = tmp_path / "raw_tag" / "C200"
    sample_dir.mkdir(parents=True)
    (sample_dir / "metadata.json").write_text(
        json.dumps(_sample_metadata("C200", grade=9.0)),
        encoding="utf-8",
    )
    # Подкладываем заранее скачанные файлы, чтобы main отработал полностью офлайн
    out_dir = tmp_path / "out"
    (out_dir / "images").mkdir(parents=True)
    img_bytes = _jpeg_bytes()
    (out_dir / "images" / "C200_front.jpg").write_bytes(img_bytes)
    (out_dir / "images" / "C200_back.jpg").write_bytes(img_bytes)

    manifest_path = tmp_path / "manifest.jsonl"
    report_path = tmp_path / "report.json"
    code = main(
        [
            "--source",
            str(tmp_path / "raw_tag"),
            "--output-dir",
            str(out_dir),
            "--manifest",
            str(manifest_path),
            "--report",
            str(report_path),
        ]
    )
    assert code == 0
    assert manifest_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8"))["manifest_rows"] == 1
