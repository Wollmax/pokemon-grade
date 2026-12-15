"""Единый клиент объектного хранилища (Backblaze B2 / Cloudflare R2 / AWS S3) на boto3."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_REQUIRED_PREFIXES: tuple[str, ...] = ("datasets/", "models/")

_PLACEHOLDER_MARKERS: dict[str, tuple[str, ...]] = {
    "S3_ENDPOINT_URL": ("<ACCOUNT_ID>", "<REGION>"),
    "S3_ACCESS_KEY_ID": ("your_access_key_id",),
    "S3_SECRET_ACCESS_KEY": ("your_secret_access_key",),
}


class StorageError(RuntimeError):
    """Ошибка взаимодействия с S3/R2 хранилищем."""


class StorageSettings(BaseSettings):
    """Настройки S3/R2 из переменных окружения или `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    s3_endpoint_url: str | None = Field(default=None, validation_alias="S3_ENDPOINT_URL")
    s3_bucket_name: str = Field(..., validation_alias="S3_BUCKET_NAME")
    s3_access_key_id: str = Field(..., validation_alias="S3_ACCESS_KEY_ID")
    s3_secret_access_key: str = Field(..., validation_alias="S3_SECRET_ACCESS_KEY")
    s3_region: str = Field(default="auto", validation_alias="S3_REGION")

    @field_validator("s3_endpoint_url", mode="before")
    @classmethod
    def _empty_endpoint_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def placeholder_fields(self) -> list[str]:
        """Возвращает имена переменных окружения с незаполненными шаблонами."""
        values = {
            "S3_ENDPOINT_URL": self.s3_endpoint_url or "",
            "S3_ACCESS_KEY_ID": self.s3_access_key_id,
            "S3_SECRET_ACCESS_KEY": self.s3_secret_access_key,
        }
        flagged: list[str] = []
        for env_name, markers in _PLACEHOLDER_MARKERS.items():
            raw = values[env_name]
            if any(marker in raw for marker in markers):
                flagged.append(env_name)
        return flagged


def load_storage_settings() -> StorageSettings:
    """Загружает настройки S3/R2 из `.env` и окружения."""
    return StorageSettings()  # type: ignore[call-arg]


def _normalize_key(key: str) -> str:
    cleaned = key.strip().lstrip("/")
    if not cleaned:
        raise ValueError("Ключ объекта в хранилище не может быть пустым.")
    return cleaned


def _normalize_prefix(prefix: str) -> str:
    cleaned = _normalize_key(prefix)
    return cleaned if cleaned.endswith("/") else f"{cleaned}/"


class ObjectStorageClient:
    """Обертка над boto3 S3-клиентом для работы с датасетами и весами моделей."""

    def __init__(
        self,
        settings: StorageSettings | None = None,
        s3_client: Any | None = None,
    ) -> None:
        self._settings = settings or load_storage_settings()
        self.bucket_name: str = self._settings.s3_bucket_name
        if s3_client is not None:
            self._client: Any = s3_client
        else:
            try:
                self._client = boto3.client(
                    "s3",
                    endpoint_url=self._settings.s3_endpoint_url,
                    aws_access_key_id=self._settings.s3_access_key_id,
                    aws_secret_access_key=self._settings.s3_secret_access_key,
                    region_name=self._settings.s3_region,
                    config=Config(signature_version="s3v4"),
                )
            except (ClientError, BotoCoreError) as exc:
                raise StorageError(f"Ошибка инициализации S3-клиента: {exc}") from exc

    @property
    def settings(self) -> StorageSettings:
        """Возвращает текущие настройки подключения."""
        return self._settings

    def check_connection(self) -> bool:
        """Проверяет доступность бакета через HeadBucket."""
        try:
            self._client.head_bucket(Bucket=self.bucket_name)
        except (ClientError, BotoCoreError) as exc:
            raise StorageError(
                f"Не удалось подключиться к бакету '{self.bucket_name}': {exc}"
            ) from exc
        return True

    def object_exists(self, key: str) -> bool:
        """Проверяет существование объекта по ключу."""
        normalized_key = _normalize_key(key)
        try:
            self._client.head_object(Bucket=self.bucket_name, Key=normalized_key)
        except ClientError as exc:
            error_code = str(exc.response.get("Error", {}).get("Code", ""))
            if error_code in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise StorageError(
                f"Ошибка проверки объекта '{normalized_key}' в бакете '{self.bucket_name}': {exc}"
            ) from exc
        except BotoCoreError as exc:
            raise StorageError(
                f"Ошибка проверки объекта '{normalized_key}' в бакете '{self.bucket_name}': {exc}"
            ) from exc
        return True

    def ensure_prefixes(
        self,
        prefixes: Sequence[str] = DEFAULT_REQUIRED_PREFIXES,
    ) -> list[str]:
        """Создает маркеры обязательных префиксов (`datasets/`, `models/`), если их еще нет."""
        created: list[str] = []
        for raw_prefix in prefixes:
            prefix = _normalize_prefix(raw_prefix)
            if self.object_exists(prefix):
                continue
            try:
                self._client.put_object(Bucket=self.bucket_name, Key=prefix, Body=b"")
            except (ClientError, BotoCoreError) as exc:
                raise StorageError(
                    f"Не удалось создать префикс '{prefix}' в бакете '{self.bucket_name}': {exc}"
                ) from exc
            created.append(prefix)
        return created

    def upload_file(self, local_path: str | Path, key: str) -> str:
        """Загружает локальный файл в бакет и возвращает нормализованный ключ."""
        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"Локальный файл не найден: {path}")
        normalized_key = _normalize_key(key)
        try:
            self._client.upload_file(str(path), self.bucket_name, normalized_key)
        except (ClientError, BotoCoreError) as exc:
            raise StorageError(
                f"Не удалось загрузить файл '{path}' как '{normalized_key}': {exc}"
            ) from exc
        return normalized_key

    def download_file(self, key: str, local_path: str | Path) -> Path:
        """Скачивает объект из бакета на диск, создавая родительские директории."""
        normalized_key = _normalize_key(key)
        destination = Path(local_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._client.download_file(self.bucket_name, normalized_key, str(destination))
        except (ClientError, BotoCoreError) as exc:
            raise StorageError(
                f"Не удалось скачать объект '{normalized_key}' в '{destination}': {exc}"
            ) from exc
        return destination

    def list_keys(self, prefix: str = "", max_keys: int | None = None) -> list[str]:
        """Возвращает список ключей в бакете по префиксу с поддержкой пагинации."""
        if max_keys is not None and max_keys <= 0:
            return []

        cleaned_prefix = prefix.strip().lstrip("/")
        keys: list[str] = []
        continuation_token: str | None = None

        try:
            while True:
                params: dict[str, Any] = {"Bucket": self.bucket_name}
                if cleaned_prefix:
                    params["Prefix"] = cleaned_prefix
                if max_keys is not None:
                    params["MaxKeys"] = max_keys - len(keys)
                if continuation_token is not None:
                    params["ContinuationToken"] = continuation_token

                response: dict[str, Any] = self._client.list_objects_v2(**params)
                for item in response.get("Contents", []):
                    keys.append(str(item["Key"]))
                    if max_keys is not None and len(keys) >= max_keys:
                        return keys[:max_keys]

                if not response.get("IsTruncated"):
                    break
                next_token = response.get("NextContinuationToken")
                if not next_token:
                    break
                continuation_token = str(next_token)
        except (ClientError, BotoCoreError) as exc:
            raise StorageError(
                f"Не удалось получить список объектов в бакете '{self.bucket_name}': {exc}"
            ) from exc

        return keys
