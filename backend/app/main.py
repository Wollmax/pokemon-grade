"""FastAPI-приложение PokeGrader AI (`GET /health`, `POST /api/v1/grade`)."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psycopg
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from backend.app.db import check_db_health, get_db_connection
from backend.app.pipeline import GradingPipeline
from shared.contracts import SCHEMA_VERSION, GradingResult, GradingScale

logger = logging.getLogger(__name__)

MAX_UPLOAD_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB
MIN_IMAGE_DIMENSION_PX = 32
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEB_DIR = (REPO_ROOT / "frontend" / "web").resolve()


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


class HealthResponse(BaseModel):
    """Ответ эндпоинта `GET /health`."""

    status: str
    schema_version: str
    model_bundle_version: str
    db_connected: bool
    pgvector_installed: bool


def _decode_upload_to_bgr(raw_bytes: bytes, *, field_name: str) -> NDArray[np.uint8]:
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Файл '{field_name}' пустой.",
        )
    if len(raw_bytes) > MAX_UPLOAD_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Файл '{field_name}' превышает допустимый размер "
                f"({MAX_UPLOAD_IMAGE_BYTES // (1024 * 1024)} MB)."
            ),
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            rgb = np.asarray(oriented, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Файл '{field_name}' не является корректным изображением: {exc}",
        ) from exc

    h, w = rgb.shape[:2]
    if h < MIN_IMAGE_DIMENSION_PX or w < MIN_IMAGE_DIMENSION_PX:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Изображение '{field_name}' слишком маленькое ({w}x{h}); "
                f"минимум {MIN_IMAGE_DIMENSION_PX}x{MIN_IMAGE_DIMENSION_PX} px."
            ),
        )

    return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dtype=np.uint8)


def _persist_grading_request(
    connection_factory: Callable[[], psycopg.Connection[Any]],
    result: GradingResult,
    latency_ms: int,
) -> None:
    external_id = result.identified_card.external_id if result.identified_card else None
    probs_json = json.dumps(result.grade_probabilities)
    payload_json = result.model_dump_json()

    sql = """
        INSERT INTO grading_requests (
            detected_card_id,
            input_type,
            front_s3_key,
            back_s3_key,
            predicted_grade,
            grade_probabilities,
            result_payload,
            model_bundle_ver,
            latency_ms
        )
        VALUES (
            CASE WHEN %s::text IS NOT NULL
                 THEN (SELECT id FROM cards_catalog WHERE external_id = %s LIMIT 1)
                 ELSE NULL
            END,
            'photo',
            'inline://upload/front',
            'inline://upload/back',
            %s,
            %s::jsonb,
            %s::jsonb,
            %s,
            %s
        )
    """
    params = (
        external_id,
        external_id,
        result.predicted_grade,
        probs_json,
        payload_json,
        result.model_bundle_version,
        latency_ms,
    )

    for attempt in range(2):
        try:
            with connection_factory() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                conn.commit()
            return
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            if attempt == 0:
                time.sleep(0.2)
                continue
            logger.warning("Не удалось сохранить grading_requests в БД: %s", exc)
        except Exception as exc:
            logger.warning("Ошибка записи grading_requests в БД: %s", exc)
            return


def create_app(
    *,
    pipeline: GradingPipeline | None = None,
    connection_factory: Callable[[], psycopg.Connection[Any]] = get_db_connection,
    db_health_checker: Callable[[], Any] | None = None,
    save_requests: bool | None = None,
    web_dir: Path | None = None,
    cors_allow_origins: Sequence[str] | None = None,
) -> FastAPI:
    """Фабрика FastAPI-приложения с поддержкой DI для тестов и локального запуска."""
    application = FastAPI(
        title="PokeGrader AI Inference API",
        version=SCHEMA_VERSION,
        description="Сквозной пайплайн оценки грейда карт Pokémon (PSA/BGS/CGC).",
    )

    origins = (
        [origin.strip() for origin in cors_allow_origins if origin.strip()]
        if cors_allow_origins is not None
        else _parse_cors_origins(os.getenv("CORS_ALLOW_ORIGINS"))
    )
    if origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials="*" not in origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    state: dict[str, GradingPipeline | None] = {"pipeline": pipeline}
    should_save = (
        save_requests
        if save_requests is not None
        else os.getenv("SAVE_GRADING_REQUESTS", "true").strip().lower() not in {"0", "false", "no"}
    )

    def _get_pipeline() -> GradingPipeline:
        active = state["pipeline"]
        if active is None:
            active = GradingPipeline.from_registry(
                connection_factory=connection_factory,
            )
            state["pipeline"] = active
        return active

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        active_pipeline = _get_pipeline()
        if db_health_checker is not None:
            db_health = await asyncio.to_thread(db_health_checker)
        else:
            db_health = await asyncio.to_thread(check_db_health)

        overall_status = "ok" if db_health.is_healthy else "degraded"
        return HealthResponse(
            status=overall_status,
            schema_version=SCHEMA_VERSION,
            model_bundle_version=active_pipeline.model_bundle_version,
            db_connected=bool(db_health.connected),
            pgvector_installed=bool(db_health.pgvector_installed),
        )

    @application.post("/api/v1/grade", response_model=GradingResult)
    async def grade_endpoint(
        front: UploadFile = File(..., description="Фото лицевой стороны карты"),
        back: UploadFile = File(..., description="Фото оборотной стороны карты"),
        scale: GradingScale = Form(GradingScale.PSA),
        is_slabbed: bool = Form(False),
        grading_fee_usd: float = Form(25.0, ge=0.0),
    ) -> GradingResult:
        front_bytes = await front.read()
        back_bytes = await back.read()

        front_bgr = _decode_upload_to_bgr(front_bytes, field_name="front")
        back_bgr = _decode_upload_to_bgr(back_bytes, field_name="back")

        active_pipeline = _get_pipeline()
        started_at = time.perf_counter()
        result = await asyncio.to_thread(
            active_pipeline.grade_card,
            front_bgr,
            back_bgr,
            scale=scale,
            is_slabbed=is_slabbed,
            grading_fee_usd=grading_fee_usd,
        )
        latency_ms = int(round((time.perf_counter() - started_at) * 1000))

        if should_save:
            await asyncio.to_thread(
                _persist_grading_request,
                connection_factory,
                result,
                latency_ms,
            )

        return result

    resolved_web_dir = (web_dir if web_dir is not None else DEFAULT_WEB_DIR).resolve()
    if resolved_web_dir.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(resolved_web_dir)),
            name="static",
        )

        @application.get("/", include_in_schema=False)
        async def web_index() -> FileResponse:
            index_file = resolved_web_dir / "index.html"
            if not index_file.is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Файл веб-интерфейса index.html не найден.",
                )
            return FileResponse(index_file)

    return application


app = create_app()
