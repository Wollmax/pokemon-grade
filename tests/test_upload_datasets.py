"""Офлайн юнит-тесты идемпотентной загрузки датасетов в B2 (ml/data/upload_datasets.py)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from ml.data.upload_datasets import (
    UploadReport,
    dataset_key,
    main,
    upload_directory,
)
from shared.storage import ObjectStorageClient, StorageSettings


def _make_settings() -> StorageSettings:
    return StorageSettings.model_validate(
        {
            "S3_ENDPOINT_URL": "https://example-account.r2.cloudflarestorage.com",
            "S3_BUCKET_NAME": "pokegrader-storage",
            "S3_ACCESS_KEY_ID": "real_access_key",
            "S3_SECRET_ACCESS_KEY": "real_secret_key",
            "S3_REGION": "auto",
        }
    )


def _make_client(mock_s3: MagicMock) -> ObjectStorageClient:
    return ObjectStorageClient(settings=_make_settings(), s3_client=mock_s3)


def _client_error(code: str, message: str = "error") -> ClientError:
    return ClientError(
        error_response={"Error": {"Code": code, "Message": message}},
        operation_name="TestOperation",
    )


def _write_file(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _read_report(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_dataset_key_builds_normalized_key() -> None:
    """Ключ собирается из префикса, датасета и POSIX-пути, небезопасные части отклоняются."""
    assert dataset_key("foo", "images/a.jpg") == "datasets/foo/images/a.jpg"
    assert (
        dataset_key("foo", r"labels\a.txt", prefix="/custom/root/")
        == "custom/root/foo/labels/a.txt"
    )
    assert dataset_key("foo", Path("images") / "b.png") == "datasets/foo/images/b.png"

    with pytest.raises(ValueError):
        dataset_key("", "a.jpg")
    with pytest.raises(ValueError):
        dataset_key("foo/bar", "a.jpg")
    with pytest.raises(ValueError):
        dataset_key("..", "a.jpg")
    with pytest.raises(ValueError):
        dataset_key("foo", "../a.jpg")
    with pytest.raises(ValueError):
        dataset_key("foo", "images/../../a.jpg")
    with pytest.raises(ValueError):
        dataset_key("foo", "a.jpg", prefix="")
    with pytest.raises(ValueError):
        dataset_key("foo", "a.jpg", prefix="../escape")


def test_upload_directory_uploads_new_and_skips_existing(tmp_path: Path) -> None:
    """Существующие ключи пропускаются, новые загружаются, JSONL пишется в порядке путей."""
    dataset_dir = tmp_path / "foo"
    image_payload = b"image-bytes"
    label_payload = b"0 0.5 0.5 0.1 0.1\n"
    yaml_payload = b"path: .\n"
    _write_file(dataset_dir / "images" / "a.jpg", image_payload)
    _write_file(dataset_dir / "labels" / "a.txt", label_payload)
    _write_file(dataset_dir / "data.yaml", yaml_payload)

    mock_s3 = MagicMock()
    mock_s3.list_objects_v2.return_value = {
        "Contents": [{"Key": "datasets/foo/labels/a.txt"}],
        "IsTruncated": False,
    }
    client = _make_client(mock_s3)

    report = upload_directory(dataset_dir, storage=client)

    assert report == UploadReport(dataset="foo", total=3, uploaded=2, skipped=1, failed=0)
    mock_s3.list_objects_v2.assert_called_once_with(
        Bucket="pokegrader-storage",
        Prefix="datasets/foo/",
    )

    uploaded_calls = mock_s3.upload_file.call_args_list
    assert len(uploaded_calls) == 2
    assert [call.args[2] for call in uploaded_calls] == [
        "datasets/foo/data.yaml",
        "datasets/foo/images/a.jpg",
    ]
    assert all(call.args[1] == "pokegrader-storage" for call in uploaded_calls)
    assert [Path(call.args[0]).name for call in uploaded_calls] == ["data.yaml", "a.jpg"]

    report_file = tmp_path / "foo_b2_upload_report.jsonl"
    assert report_file.is_file()
    records = _read_report(report_file)
    assert [record["file"] for record in records] == [
        "data.yaml",
        "images/a.jpg",
        "labels/a.txt",
    ]
    assert list(records[0].keys()) == ["file", "key", "size_bytes", "status", "error"]
    assert [record["key"] for record in records] == [
        "datasets/foo/data.yaml",
        "datasets/foo/images/a.jpg",
        "datasets/foo/labels/a.txt",
    ]
    assert [record["status"] for record in records] == ["uploaded", "uploaded", "skipped"]
    assert [record["size_bytes"] for record in records] == [
        len(yaml_payload),
        len(image_payload),
        len(label_payload),
    ]
    assert [record["error"] for record in records] == [None, None, None]


def test_upload_directory_continues_after_failed_upload(tmp_path: Path) -> None:
    """Ошибка загрузки одного файла не прерывает обработку остальных."""
    dataset_dir = tmp_path / "foo"
    _write_file(dataset_dir / "images" / "a.jpg", b"image-bytes")
    _write_file(dataset_dir / "labels" / "a.txt", b"0 0.5 0.5 0.1 0.1\n")
    _write_file(dataset_dir / "data.yaml", b"path: .\n")

    mock_s3 = MagicMock()
    mock_s3.list_objects_v2.return_value = {"Contents": [], "IsTruncated": False}

    def upload_side_effect(local_path: str, bucket: str, key: str) -> None:
        if key == "datasets/foo/labels/a.txt":
            raise _client_error("500", "upload exploded")

    mock_s3.upload_file.side_effect = upload_side_effect
    client = _make_client(mock_s3)

    report = upload_directory(dataset_dir, storage=client)

    assert report == UploadReport(dataset="foo", total=3, uploaded=2, skipped=0, failed=1)
    assert mock_s3.upload_file.call_count == 3

    records = _read_report(tmp_path / "foo_b2_upload_report.jsonl")
    statuses = {record["file"]: record["status"] for record in records}
    assert statuses == {
        "data.yaml": "uploaded",
        "images/a.jpg": "uploaded",
        "labels/a.txt": "failed",
    }
    failed_record = next(record for record in records if record["file"] == "labels/a.txt")
    assert failed_record["error"]
    assert isinstance(failed_record["error"], str)


def test_upload_directory_rejects_missing_dir(tmp_path: Path) -> None:
    """Несуществующая входная папка поднимает FileNotFoundError до обращения к хранилищу."""
    storage = MagicMock()

    with pytest.raises(FileNotFoundError):
        upload_directory(tmp_path / "missing", storage=storage)

    storage.list_keys.assert_not_called()


def test_cli_returns_codes_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI печатает сводку и возвращает 0 при успехе, 1 при отсутствующей папке."""
    dataset_dir = tmp_path / "foo"
    _write_file(dataset_dir / "images" / "a.jpg", b"image-bytes")

    mock_s3 = MagicMock()
    mock_s3.list_objects_v2.return_value = {"Contents": [], "IsTruncated": False}
    client = _make_client(mock_s3)
    monkeypatch.setattr("ml.data.upload_datasets.ObjectStorageClient", lambda: client)

    exit_code = main(["--input-dir", str(dataset_dir)])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "dataset=foo" in out
    assert "total=1 uploaded=1 skipped=0 failed=0" in out
    assert (tmp_path / "foo_b2_upload_report.jsonl").is_file()

    missing_code = main(["--input-dir", str(tmp_path / "missing")])

    assert missing_code == 1
