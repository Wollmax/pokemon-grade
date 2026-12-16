"""Реестр моделей: загрузка активных записей из `model_runs` и кэширование артефактов из B2/S3."""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import psycopg
from pydantic import BaseModel, Field

from backend.app.db import get_db_connection
from shared.storage import ObjectStorageClient, StorageError

logger = logging.getLogger(__name__)

DEFAULT_MODEL_CACHE_DIR = Path(".cache/models")
FALLBACK_BUNDLE_VERSION = "fallback-v0"
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ModelStage(StrEnum):
    """Этапы ML-пайплайна в таблице `model_runs`."""

    SEGMENTATION = "segmentation"
    DEFECT_DETECTOR = "defect_detector"
    SUBGRADE_SCORER = "subgrade_scorer"
    GRADE_AGGREGATOR = "grade_aggregator"


class ModelRegistryError(RuntimeError):
    """Ошибка загрузки метаданных или артефактов моделей."""


class ModelRunRecord(BaseModel):
    """Запись об обученной модели из таблицы `model_runs`."""

    id: str
    model_stage: ModelStage
    version_tag: str
    trained_by: str
    artifact_s3_key: str
    metrics_json: dict[str, Any] = Field(default_factory=dict)
    hyperparams_json: dict[str, Any] = Field(default_factory=dict)
    is_production: bool = False
    created_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ModelBundle:
    """Набор локальных путей к активным весам и идентификатор бандла."""

    runs: dict[ModelStage, ModelRunRecord] = field(default_factory=dict)
    artifact_paths: dict[ModelStage, Path] = field(default_factory=dict)
    bundle_version: str = FALLBACK_BUNDLE_VERSION

    def get_path(self, stage: ModelStage) -> Path | None:
        """Возвращает локальный путь к артефакту этапа, если он доступен."""
        return self.artifact_paths.get(stage)


def _sanitize_segment(value: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip())
    return cleaned or "artifact"


def _build_bundle_version(
    runs: dict[ModelStage, ModelRunRecord],
    artifact_paths: dict[ModelStage, Path],
) -> str:
    if runs:
        parts = [
            f"{stage.value}:{runs[stage].version_tag}"
            for stage in sorted(runs, key=lambda s: s.value)
        ]
        return "+".join(parts)
    if artifact_paths:
        parts = [
            f"{stage.value}:local:{artifact_paths[stage].name}"
            for stage in sorted(artifact_paths, key=lambda s: s.value)
        ]
        return "+".join(parts)
    return FALLBACK_BUNDLE_VERSION


def _run_db_query_with_retry(
    connection_factory: Callable[[], psycopg.Connection[Any]],
    query_fn: Callable[[psycopg.Connection[Any]], Any],
    *,
    max_retries: int = 2,
    retry_backoff_sec: float = 0.25,
) -> Any:
    """Выполняет короткоживущий запрос к PostgreSQL с 1+ безопасным ретраем под Supabase pooler."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            with connection_factory() as conn:
                return query_fn(conn)
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries and retry_backoff_sec > 0:
                time.sleep(retry_backoff_sec * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def fetch_active_model_runs(
    connection_factory: Callable[[], psycopg.Connection[Any]] = get_db_connection,
    *,
    version_tags: dict[ModelStage, str] | None = None,
) -> dict[ModelStage, ModelRunRecord]:
    """Читает активные записи из `model_runs` (`is_production = TRUE` или по `version_tag`)."""

    def _query(conn: psycopg.Connection[Any]) -> dict[ModelStage, ModelRunRecord]:
        records: dict[ModelStage, ModelRunRecord] = {}
        with conn.cursor() as cur:
            if version_tags:
                tags = list(version_tags.values())
                cur.execute(
                    """
                    SELECT id::text, model_stage, version_tag, trained_by, artifact_s3_key,
                           metrics_json, hyperparams_json, is_production, created_at
                    FROM model_runs
                    WHERE version_tag = ANY(%s)
                    """,
                    (tags,),
                )
                for row in cur.fetchall():
                    rec = _row_to_record(row)
                    if version_tags.get(rec.model_stage) == rec.version_tag:
                        records[rec.model_stage] = rec

            missing_stages = [
                stage.value for stage in ModelStage if not version_tags or stage not in version_tags
            ]
            if missing_stages:
                cur.execute(
                    """
                    SELECT DISTINCT ON (model_stage)
                           id::text, model_stage, version_tag, trained_by, artifact_s3_key,
                           metrics_json, hyperparams_json, is_production, created_at
                    FROM model_runs
                    WHERE is_production = TRUE AND model_stage = ANY(%s)
                    ORDER BY model_stage, created_at DESC
                    """,
                    (missing_stages,),
                )
                for row in cur.fetchall():
                    rec = _row_to_record(row)
                    records.setdefault(rec.model_stage, rec)
        return records

    result: dict[ModelStage, ModelRunRecord] = _run_db_query_with_retry(connection_factory, _query)
    return result


def _row_to_record(row: tuple[Any, ...]) -> ModelRunRecord:
    (
        run_id,
        model_stage,
        version_tag,
        trained_by,
        artifact_s3_key,
        metrics_json,
        hyperparams_json,
        is_production,
        created_at,
    ) = row
    return ModelRunRecord(
        id=str(run_id),
        model_stage=ModelStage(str(model_stage)),
        version_tag=str(version_tag),
        trained_by=str(trained_by),
        artifact_s3_key=str(artifact_s3_key),
        metrics_json=dict(metrics_json or {}),
        hyperparams_json=dict(hyperparams_json or {}),
        is_production=bool(is_production),
        created_at=created_at,
    )


class ModelRegistry:
    """Управляет загрузкой метаданных `model_runs` и локальным кэшированием артефактов B2/S3."""

    def __init__(
        self,
        cache_dir: Path | str = DEFAULT_MODEL_CACHE_DIR,
        *,
        connection_factory: Callable[[], psycopg.Connection[Any]] = get_db_connection,
        storage_client_factory: Callable[[], ObjectStorageClient] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self._connection_factory = connection_factory
        self._storage_client_factory = storage_client_factory or ObjectStorageClient
        self._storage_client: ObjectStorageClient | None = None

    def _get_storage_client(self) -> ObjectStorageClient:
        if self._storage_client is None:
            self._storage_client = self._storage_client_factory()
        return self._storage_client

    def cache_path_for(self, run: ModelRunRecord) -> Path:
        """Возвращает детерминированный локальный путь кэша для артефакта модели."""
        filename = _sanitize_segment(Path(run.artifact_s3_key).name)
        version_dir = _sanitize_segment(run.version_tag)
        return self.cache_dir / run.model_stage.value / version_dir / filename

    def resolve_artifact(self, run: ModelRunRecord, *, force_download: bool = False) -> Path:
        """Возвращает путь к локальному кэшу артефакта, скачивая его из B2 при отсутствии."""
        dest = self.cache_path_for(run)
        if not force_download and dest.is_file() and dest.stat().st_size > 0:
            return dest

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_name(f"{dest.name}.tmp")
        try:
            client = self._get_storage_client()
            client.download_file(run.artifact_s3_key, tmp_path)
            if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                raise ModelRegistryError(
                    f"Скачанный артефакт '{run.artifact_s3_key}' пуст или отсутствует."
                )
            tmp_path.replace(dest)
        except StorageError as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise ModelRegistryError(
                f"Ошибка скачивания '{run.artifact_s3_key}' для '{run.version_tag}': {exc}"
            ) from exc
        return dest

    def load_active_bundle(
        self,
        *,
        version_tags: dict[ModelStage, str] | None = None,
        local_overrides: dict[ModelStage, Path] | None = None,
        allow_fallback_on_error: bool = True,
    ) -> ModelBundle:
        """Загружает активные модели из `model_runs` + B2 с поддержкой локальных переопределений."""
        artifact_paths: dict[ModelStage, Path] = {}
        env_overrides = _read_env_model_overrides()
        if env_overrides:
            artifact_paths.update(env_overrides)
        if local_overrides:
            for stage, path in local_overrides.items():
                if path.is_file():
                    artifact_paths[stage] = path

        runs: dict[ModelStage, ModelRunRecord] = {}
        try:
            runs = fetch_active_model_runs(
                self._connection_factory,
                version_tags=version_tags,
            )
        except Exception as exc:
            if not allow_fallback_on_error:
                raise ModelRegistryError(f"Ошибка чтения model_runs: {exc}") from exc
            logger.warning("Не удалось загрузить model_runs из БД, используется фоллбек: %s", exc)
            return ModelBundle(
                runs={},
                artifact_paths=artifact_paths,
                bundle_version=_build_bundle_version({}, artifact_paths),
            )

        for stage, run in runs.items():
            if stage in artifact_paths:
                continue
            try:
                artifact_paths[stage] = self.resolve_artifact(run)
            except Exception as exc:
                if not allow_fallback_on_error:
                    raise
                logger.warning(
                    "Не удалось скачать артефакт для %s (%s), этап переключен на фоллбек: %s",
                    stage.value,
                    run.version_tag,
                    exc,
                )

        resolved_runs = {stage: run for stage, run in runs.items() if stage in artifact_paths}
        return ModelBundle(
            runs=resolved_runs,
            artifact_paths=artifact_paths,
            bundle_version=_build_bundle_version(resolved_runs, artifact_paths),
        )


def _read_env_model_overrides() -> dict[ModelStage, Path]:
    mapping = {
        ModelStage.SEGMENTATION: "SEGMENTATION_MODEL_PATH",
        ModelStage.DEFECT_DETECTOR: "DEFECTS_MODEL_PATH",
        ModelStage.GRADE_AGGREGATOR: "AGGREGATOR_MODEL_PATH",
    }
    overrides: dict[ModelStage, Path] = {}
    for stage, env_name in mapping.items():
        raw = os.getenv(env_name, "").strip()
        if raw:
            candidate = Path(raw)
            if candidate.is_file():
                overrides[stage] = candidate
    return overrides
