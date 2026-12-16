"""FastAPI-сервер идентификации карт Pokémon по фото (DINOv2 + Supabase pgvector)."""

from __future__ import annotations

import asyncio
import io
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import quote

import cv2
import numpy as np
import psycopg
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from backend.app.catalog import (
    CatalogMatch,
    count_catalog_cards,
    get_card_reference_url,
    search_similar_cards_detailed,
)
from backend.app.db import get_db_connection
from backend.app.embeddings import DINOv2Embedder
from shared.contracts import IdentifiedCard

MAX_IMAGE_BYTES = 15 * 1024 * 1024
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = (REPO_ROOT / "data").resolve()

T = TypeVar("T")


class HealthResponse(BaseModel):
    """Статус готовности API, БД и модели эмбеддингов."""

    status: str
    db_connected: bool
    catalog_count: int
    device: str


class CardMatchItem(BaseModel):
    """Одна найденная карта-кандидат для мобильного клиента."""

    card: IdentifiedCard
    set_code: str
    rarity: str | None = None
    is_holo: bool = False
    image_url: str
    price_raw_usd: float | None = None
    price_psa9_usd: float | None = None
    price_psa10_usd: float | None = None


class IdentifyResponse(BaseModel):
    """Ответ эндпоинта `POST /api/v1/identify`."""

    matches: list[CardMatchItem]
    latency_ms: float
    blur_score: float
    glare_ratio: float
    device: str


def compute_image_quality(pil_image: Image.Image) -> tuple[float, float]:
    """Оценивает резкость (дисперсия Лапласиана) и долю пересветов (`> 245`)."""
    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_ratio = float(np.mean(gray > 245))
    return round(blur_score, 2), round(glare_ratio, 4)


def _run_with_db_retry(
    connection_factory: Callable[[], psycopg.Connection[Any]],
    fn: Callable[[psycopg.Connection[Any]], T],
) -> T:
    """Открывает короткоживущее соединение с БД и повторяет запрос 1 раз при обрыве pooler."""
    last_exc: Exception | None = None
    for _ in range(2):
        try:
            with connection_factory() as conn:
                conn.autocommit = True
                return fn(conn)
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _to_match_item(match: CatalogMatch) -> CardMatchItem:
    encoded_id = quote(match.card.external_id, safe="")
    return CardMatchItem(
        card=match.card,
        set_code=match.set_code,
        rarity=match.rarity,
        is_holo=match.is_holo,
        image_url=f"/api/v1/cards/{encoded_id}/image?max_dim=480",
        price_raw_usd=match.price_raw_usd,
        price_psa9_usd=match.price_psa9_usd,
        price_psa10_usd=match.price_psa10_usd,
    )


def _resolve_local_image_path(reference_url: str, data_root: Path) -> Path:
    """Преобразует локальный путь эталона и блокирует выход за пределы `data_root`."""
    ref_path = Path(reference_url)
    candidate = (
        ref_path.resolve() if ref_path.is_absolute() else (data_root.parent / ref_path).resolve()
    )
    if not candidate.is_relative_to(data_root):
        raise HTTPException(status_code=403, detail="Недопустимый путь к изображению карты.")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Файл эталонной карты не найден на диске.")
    return candidate


def _get_embedder(request: Request) -> DINOv2Embedder:
    embedder: DINOv2Embedder | None = getattr(request.app.state, "embedder", None)
    if embedder is None:
        embedder = DINOv2Embedder(device="auto", use_amp=True)
        embedder.load_model()
        request.app.state.embedder = embedder
    return embedder


def create_app(
    embedder: DINOv2Embedder | None = None,
    connection_factory: Callable[[], psycopg.Connection[Any]] | None = None,
    data_root: Path | None = None,
) -> FastAPI:
    """Создает сконфигурированное FastAPI-приложение для сканера карт."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        if fastapi_app.state.embedder is None:
            loaded_embedder = DINOv2Embedder(device="auto", use_amp=True)
            await asyncio.to_thread(loaded_embedder.load_model)
            fastapi_app.state.embedder = loaded_embedder
        yield

    fastapi_app = FastAPI(
        title="PokeGrader Card Scanner API",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.embedder = embedder
    fastapi_app.state.inference_lock = threading.Lock()
    fastapi_app.state.connection_factory = connection_factory or get_db_connection
    fastapi_app.state.data_root = (data_root or DATA_ROOT).resolve()

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        active_embedder = _get_embedder(request)
        conn_factory: Callable[[], psycopg.Connection[Any]] = request.app.state.connection_factory
        try:
            catalog_count = await asyncio.to_thread(
                _run_with_db_retry,
                conn_factory,
                lambda conn: count_catalog_cards(conn, with_embedding_only=True),
            )
            return HealthResponse(
                status="ok",
                db_connected=True,
                catalog_count=catalog_count,
                device=str(active_embedder.device),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"База данных недоступна: {exc}",
            ) from exc

    @fastapi_app.post("/api/v1/identify", response_model=IdentifyResponse)
    async def identify_card(
        request: Request,
        file: UploadFile = File(...),
        top_k: int = Query(3, ge=1, le=10),
        language: str | None = Query(None),
        set_code: str | None = Query(None),
        ef_search: int | None = Query(None, ge=10, le=400),
    ) -> IdentifyResponse:
        started_at = time.perf_counter()
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Пустой файл изображения.")
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Размер изображения превышает лимит {MAX_IMAGE_BYTES // (1024 * 1024)} МБ.",
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                pil_image = ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail="Не удалось декодировать изображение.",
            ) from exc

        active_embedder = _get_embedder(request)
        lock: threading.Lock = request.app.state.inference_lock
        conn_factory: Callable[[], psycopg.Connection[Any]] = request.app.state.connection_factory

        def _run_pipeline() -> tuple[float, float, list[CatalogMatch]]:
            blur_score, glare_ratio = compute_image_quality(pil_image)
            with lock:
                embedding = active_embedder.embed_images([pil_image])[0]
            matches = _run_with_db_retry(
                conn_factory,
                lambda conn: search_similar_cards_detailed(
                    conn=conn,
                    query_embedding=embedding,
                    top_k=top_k,
                    language=language,
                    set_code=set_code,
                    register=False,
                    ef_search=ef_search,
                ),
            )
            return blur_score, glare_ratio, matches

        blur_score, glare_ratio, matches = await asyncio.to_thread(_run_pipeline)
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 1)

        return IdentifyResponse(
            matches=[_to_match_item(match) for match in matches],
            latency_ms=latency_ms,
            blur_score=blur_score,
            glare_ratio=glare_ratio,
            device=str(active_embedder.device),
        )

    @fastapi_app.get("/api/v1/cards/{external_id}/image")
    async def get_card_image(
        request: Request,
        external_id: str,
        max_dim: int | None = Query(None, ge=128, le=1500),
    ) -> Response:
        conn_factory: Callable[[], psycopg.Connection[Any]] = request.app.state.connection_factory
        reference_url = await asyncio.to_thread(
            _run_with_db_retry,
            conn_factory,
            lambda conn: get_card_reference_url(conn, external_id),
        )
        if reference_url is None:
            raise HTTPException(status_code=404, detail="Карта не найдена в каталоге.")
        if reference_url.startswith(("http://", "https://")):
            return RedirectResponse(url=reference_url, status_code=307)

        resolved_path = _resolve_local_image_path(reference_url, request.app.state.data_root)
        if max_dim is None:
            return FileResponse(resolved_path)

        def _render_thumbnail() -> bytes:
            with Image.open(resolved_path) as opened:
                img = ImageOps.exif_transpose(opened).convert("RGB")
                img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85, optimize=True)
                return buf.getvalue()

        thumb_bytes = await asyncio.to_thread(_render_thumbnail)
        return Response(
            content=thumb_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    return fastapi_app


app = create_app()
