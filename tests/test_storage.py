"""Офлайн юнит-тесты клиента S3/R2 из shared/storage.py с моками boto3."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from shared.storage import (
    DEFAULT_REQUIRED_PREFIXES,
    ObjectStorageClient,
    StorageError,
    StorageSettings,
)


def _client_error(code: str, message: str = "error") -> ClientError:
    return ClientError(
        error_response={"Error": {"Code": code, "Message": message}},
        operation_name="TestOperation",
    )


def _make_settings(**overrides: str | None) -> StorageSettings:
    defaults: dict[str, str | None] = {
        "S3_ENDPOINT_URL": "https://example-account.r2.cloudflarestorage.com",
        "S3_BUCKET_NAME": "pokegrader-storage",
        "S3_ACCESS_KEY_ID": "real_access_key",
        "S3_SECRET_ACCESS_KEY": "real_secret_key",
        "S3_REGION": "auto",
    }
    defaults.update(overrides)
    return StorageSettings.model_validate(defaults)


def test_storage_settings_from_env_and_empty_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("S3_ENDPOINT_URL", "   ")
    monkeypatch.setenv("S3_BUCKET_NAME", "pokegrader-storage")
    monkeypatch.setenv("S3_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("S3_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("S3_REGION", "eu-central-1")

    settings = StorageSettings()
    assert settings.s3_endpoint_url is None
    assert settings.s3_bucket_name == "pokegrader-storage"
    assert settings.s3_region == "eu-central-1"
    assert settings.placeholder_fields() == []


def test_storage_settings_detects_placeholders() -> None:
    settings = _make_settings(
        S3_ENDPOINT_URL="https://<ACCOUNT_ID>.r2.cloudflarestorage.com",
        S3_ACCESS_KEY_ID="your_access_key_id",
        S3_SECRET_ACCESS_KEY="your_secret_access_key",
    )
    assert settings.placeholder_fields() == [
        "S3_ENDPOINT_URL",
        "S3_ACCESS_KEY_ID",
        "S3_SECRET_ACCESS_KEY",
    ]

    b2_settings = _make_settings(S3_ENDPOINT_URL="https://s3.<REGION>.backblazeb2.com")
    assert b2_settings.placeholder_fields() == ["S3_ENDPOINT_URL"]


def test_check_connection_success_and_failure() -> None:
    mock_s3 = MagicMock()
    client = ObjectStorageClient(settings=_make_settings(), s3_client=mock_s3)
    assert client.check_connection() is True
    mock_s3.head_bucket.assert_called_once_with(Bucket="pokegrader-storage")

    mock_s3.head_bucket.side_effect = _client_error("403", "AccessDenied")
    with pytest.raises(StorageError, match="pokegrader-storage"):
        client.check_connection()


def test_init_invalid_region_raises_storage_error() -> None:
    bad_settings = _make_settings(S3_REGION="us-east-005;")
    with pytest.raises(StorageError, match="S3-клиента"):
        ObjectStorageClient(settings=bad_settings)


def test_object_exists_handles_404_and_errors() -> None:
    mock_s3 = MagicMock()
    client = ObjectStorageClient(settings=_make_settings(), s3_client=mock_s3)

    assert client.object_exists("/datasets/sample.jpg") is True
    mock_s3.head_object.assert_called_with(
        Bucket="pokegrader-storage",
        Key="datasets/sample.jpg",
    )

    mock_s3.head_object.side_effect = _client_error("404", "Not Found")
    assert client.object_exists("datasets/missing.jpg") is False

    mock_s3.head_object.side_effect = _client_error("NoSuchKey", "Missing")
    assert client.object_exists("datasets/missing2.jpg") is False

    mock_s3.head_object.side_effect = _client_error("403", "Forbidden")
    with pytest.raises(StorageError):
        client.object_exists("datasets/forbidden.jpg")


def test_ensure_prefixes_creates_only_missing() -> None:
    mock_s3 = MagicMock()

    def head_side_effect(*, Bucket: str, Key: str) -> dict[str, object]:
        if Key == "datasets/":
            return {}
        raise _client_error("404", "Not Found")

    mock_s3.head_object.side_effect = head_side_effect
    client = ObjectStorageClient(settings=_make_settings(), s3_client=mock_s3)

    created = client.ensure_prefixes(DEFAULT_REQUIRED_PREFIXES)
    assert created == ["models/"]
    mock_s3.put_object.assert_called_once_with(
        Bucket="pokegrader-storage",
        Key="models/",
        Body=b"",
    )


def test_upload_and_download_file(tmp_path: Path) -> None:
    mock_s3 = MagicMock()
    client = ObjectStorageClient(settings=_make_settings(), s3_client=mock_s3)

    missing_file = tmp_path / "does_not_exist.onnx"
    with pytest.raises(FileNotFoundError):
        client.upload_file(missing_file, "models/seg.onnx")

    local_src = tmp_path / "seg.onnx"
    local_src.write_bytes(b"onnx-weights")
    key = client.upload_file(local_src, "/models/seg.onnx")
    assert key == "models/seg.onnx"
    mock_s3.upload_file.assert_called_once_with(
        str(local_src),
        "pokegrader-storage",
        "models/seg.onnx",
    )

    local_dst = tmp_path / "nested" / "dir" / "seg.onnx"
    result_path = client.download_file("models/seg.onnx", local_dst)
    assert result_path == local_dst
    assert local_dst.parent.is_dir()
    mock_s3.download_file.assert_called_once_with(
        "pokegrader-storage",
        "models/seg.onnx",
        str(local_dst),
    )


def test_list_keys_pagination_and_max_keys() -> None:
    mock_s3 = MagicMock()
    mock_s3.list_objects_v2.side_effect = [
        {
            "Contents": [{"Key": "datasets/a.jpg"}, {"Key": "datasets/b.jpg"}],
            "IsTruncated": True,
            "NextContinuationToken": "token-2",
        },
        {
            "Contents": [{"Key": "datasets/c.jpg"}],
            "IsTruncated": False,
        },
    ]
    client = ObjectStorageClient(settings=_make_settings(), s3_client=mock_s3)

    all_keys = client.list_keys(prefix="/datasets/")
    assert all_keys == ["datasets/a.jpg", "datasets/b.jpg", "datasets/c.jpg"]
    assert mock_s3.list_objects_v2.call_count == 2
    assert mock_s3.list_objects_v2.call_args_list[1].kwargs["ContinuationToken"] == "token-2"

    mock_s3.list_objects_v2.reset_mock()
    mock_s3.list_objects_v2.side_effect = [
        {
            "Contents": [{"Key": "models/m1.onnx"}, {"Key": "models/m2.onnx"}],
            "IsTruncated": True,
            "NextContinuationToken": "token-next",
        }
    ]
    limited = client.list_keys(prefix="models/", max_keys=1)
    assert limited == ["models/m1.onnx"]
    assert client.list_keys(prefix="models/", max_keys=0) == []
