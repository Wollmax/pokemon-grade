"""Слой работы с таблицей `cards_catalog` (PostgreSQL + pgvector)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field, field_validator

from backend.app.embeddings import DINOV2_BASE_DIM, l2_normalize
from shared.contracts import IdentifiedCard

_INSERT_COLUMNS = (
    "external_id",
    "name",
    "set_code",
    "set_name",
    "card_number",
    "language",
    "rarity",
    "is_holo",
    "reference_url",
    "embedding",
    "price_raw_usd",
    "price_psa9_usd",
    "price_psa10_usd",
)

_ROW_PLACEHOLDER = "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s)"

_ON_CONFLICT_UPDATE = """
ON CONFLICT (external_id) DO UPDATE SET
    name = EXCLUDED.name,
    set_code = EXCLUDED.set_code,
    set_name = EXCLUDED.set_name,
    card_number = EXCLUDED.card_number,
    language = EXCLUDED.language,
    rarity = EXCLUDED.rarity,
    is_holo = EXCLUDED.is_holo,
    reference_url = EXCLUDED.reference_url,
    embedding = COALESCE(EXCLUDED.embedding, cards_catalog.embedding),
    price_raw_usd = COALESCE(EXCLUDED.price_raw_usd, cards_catalog.price_raw_usd),
    price_psa9_usd = COALESCE(EXCLUDED.price_psa9_usd, cards_catalog.price_psa9_usd),
    price_psa10_usd = COALESCE(EXCLUDED.price_psa10_usd, cards_catalog.price_psa10_usd)
"""


def _coerce_embedding(
    embedding: Sequence[float] | np.ndarray,
    expected_dim: int = DINOV2_BASE_DIM,
) -> np.ndarray:
    arr = np.asarray(embedding, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise ValueError(
            f"Ожидался 1D вектор размерности {expected_dim}, получено shape={arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Эмбеддинг содержит NaN или бесконечные значения.")
    return l2_normalize(arr)


def format_vector_literal(vec: np.ndarray) -> str:
    """Форматирует 1D float32-вектор в компактный pgvector-литерал `[x1,x2,...]`."""
    return "[" + ",".join(f"{float(v):.5f}" for v in vec.tolist()) + "]"


class CatalogCardRecord(BaseModel):
    """Запись эталонной карты для идемпотентного upsert в `cards_catalog`."""

    model_config = {"arbitrary_types_allowed": True}

    external_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    set_code: str = Field(..., min_length=1)
    set_name: str = Field(..., min_length=1)
    card_number: str = Field(..., min_length=1)
    language: str = Field(default="en", min_length=1)
    rarity: str | None = None
    is_holo: bool = False
    reference_url: str = Field(..., min_length=1)
    embedding: np.ndarray | None = None
    price_raw_usd: float | None = None
    price_psa9_usd: float | None = None
    price_psa10_usd: float | None = None

    @field_validator("embedding", mode="before")
    @classmethod
    def _validate_embedding(cls, value: object) -> np.ndarray | None:
        if value is None:
            return None
        if isinstance(value, (np.ndarray, Sequence)) and not isinstance(value, (str, bytes)):
            return _coerce_embedding(value)
        raise TypeError(f"Неподдерживаемый тип embedding: {type(value)!r}")

    def to_row_values(self) -> tuple[Any, ...]:
        """Преобразует запись в кортеж значений для многострочного INSERT."""
        emb_literal = format_vector_literal(self.embedding) if self.embedding is not None else None
        return (
            self.external_id,
            self.name,
            self.set_code,
            self.set_name,
            self.card_number,
            self.language,
            self.rarity,
            self.is_holo,
            self.reference_url,
            emb_literal,
            self.price_raw_usd,
            self.price_psa9_usd,
            self.price_psa10_usd,
        )


def register_pgvector(conn: psycopg.Connection[Any]) -> None:
    """Регистрирует типы pgvector для соединения psycopg."""
    register_vector(conn)


def distance_to_confidence(cosine_distance: float) -> float:
    """Конвертирует косинусное расстояние pgvector (`<=>`) в уверенность [0.0, 1.0]."""
    dist = float(cosine_distance)
    if not math.isfinite(dist):
        return 0.0
    return max(0.0, min(1.0, 1.0 - dist))


def fetch_existing_external_ids(
    conn: psycopg.Connection[Any],
    external_ids: Sequence[str] | None = None,
    require_embedding: bool = True,
    chunk_size: int = 500,
) -> set[str]:
    """Возвращает множество `external_id`, уже загруженных в `cards_catalog`."""
    if external_ids is not None and not external_ids:
        return set()

    if external_ids is None:
        where_sql = "WHERE embedding IS NOT NULL" if require_embedding else ""
        sql = f"SELECT external_id FROM cards_catalog {where_sql}"
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
        return {str(row[0]) for row in rows}

    found: set[str] = set()
    where_prefix = "embedding IS NOT NULL AND " if require_embedding else ""
    sql = f"SELECT external_id FROM cards_catalog WHERE {where_prefix}external_id = ANY(%s)"
    for start in range(0, len(external_ids), chunk_size):
        batch = list(external_ids[start : start + chunk_size])
        with conn.cursor() as cur:
            cur.execute(sql, (batch,))
            found.update(str(row[0]) for row in cur.fetchall())
    return found


def count_catalog_cards(
    conn: psycopg.Connection[Any],
    with_embedding_only: bool = True,
) -> int:
    """Возвращает количество записей в `cards_catalog`."""
    where_sql = "WHERE embedding IS NOT NULL" if with_embedding_only else ""
    with conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM cards_catalog {where_sql}")
        row = cur.fetchone()
    return int(row[0]) if row is not None else 0


def _build_multirow_upsert_sql(row_count: int) -> str:
    cols = ", ".join(_INSERT_COLUMNS)
    placeholders = ", ".join([_ROW_PLACEHOLDER] * row_count)
    return f"INSERT INTO cards_catalog ({cols}) VALUES {placeholders} {_ON_CONFLICT_UPDATE}"


def _execute_upsert_chunk(
    conn: psycopg.Connection[Any],
    chunk: Sequence[CatalogCardRecord],
) -> None:
    sql = _build_multirow_upsert_sql(len(chunk))
    flat_params: list[Any] = []
    for record in chunk:
        flat_params.extend(record.to_row_values())
    with conn.cursor() as cur:
        cur.execute(sql, flat_params)
    conn.commit()


def _execute_upsert_chunk_with_retry(
    connection_factory: Callable[[], psycopg.Connection[Any]],
    chunk: Sequence[CatalogCardRecord],
    max_retries: int = 3,
    retry_backoff_sec: float = 0.5,
) -> None:
    """Выполняет upsert чанка через новое соединение с экспоненциальным backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            with connection_factory() as fresh_conn:
                _execute_upsert_chunk(fresh_conn, chunk)
            return
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries and retry_backoff_sec > 0:
                time.sleep(retry_backoff_sec * (attempt + 1))

    if len(chunk) > 1:
        mid = len(chunk) // 2
        _execute_upsert_chunk_with_retry(
            connection_factory,
            chunk[:mid],
            max_retries=max_retries,
            retry_backoff_sec=retry_backoff_sec,
        )
        _execute_upsert_chunk_with_retry(
            connection_factory,
            chunk[mid:],
            max_retries=max_retries,
            retry_backoff_sec=retry_backoff_sec,
        )
        return

    assert last_exc is not None
    raise last_exc


def _upload_subchunks_with_retry(
    connection_factory: Callable[[], psycopg.Connection[Any]],
    records: Sequence[CatalogCardRecord],
    subchunk_size: int,
    max_retries: int,
    retry_backoff_sec: float,
    max_workers: int,
) -> int:
    """Загружает записи мини-чанками через свежие соединения (при необходимости параллельно)."""
    subchunks = [
        records[start : start + subchunk_size] for start in range(0, len(records), subchunk_size)
    ]

    def _upload_one(subchunk: Sequence[CatalogCardRecord]) -> int:
        _execute_upsert_chunk_with_retry(
            connection_factory,
            subchunk,
            max_retries=max_retries,
            retry_backoff_sec=retry_backoff_sec,
        )
        return len(subchunk)

    if max_workers > 1 and len(subchunks) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(subchunks))) as pool:
            return sum(pool.map(_upload_one, subchunks))
    return sum(_upload_one(subchunk) for subchunk in subchunks)


def upsert_cards_batch(
    conn: psycopg.Connection[Any] | None,
    records: Sequence[CatalogCardRecord],
    batch_size: int = 200,
    register: bool = True,
    connection_factory: Callable[[], psycopg.Connection[Any]] | None = None,
    fallback_subchunk_size: int = 1,
    max_retries: int = 3,
    retry_backoff_sec: float = 0.5,
    prefer_fresh_connections: bool = False,
    max_workers: int = 1,
) -> int:
    """Батчевый идемпотентный upsert карт и эмбеддингов в `cards_catalog`."""
    if batch_size <= 0:
        raise ValueError("batch_size должен быть положительным целым числом.")
    if fallback_subchunk_size <= 0:
        raise ValueError("fallback_subchunk_size должен быть положительным целым числом.")
    if max_workers <= 0:
        raise ValueError("max_workers должен быть положительным целым числом.")
    if not records:
        return 0

    if prefer_fresh_connections and connection_factory is not None:
        return _upload_subchunks_with_retry(
            connection_factory=connection_factory,
            records=records,
            subchunk_size=fallback_subchunk_size,
            max_retries=max_retries,
            retry_backoff_sec=retry_backoff_sec,
            max_workers=max_workers,
        )

    if conn is None:
        raise ValueError("conn обязателен, если не используется prefer_fresh_connections.")

    if register:
        register_pgvector(conn)

    total = 0
    prefer_fresh_subchunks = False
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        if prefer_fresh_subchunks and connection_factory is not None:
            total += _upload_subchunks_with_retry(
                connection_factory=connection_factory,
                records=chunk,
                subchunk_size=fallback_subchunk_size,
                max_retries=max_retries,
                retry_backoff_sec=retry_backoff_sec,
                max_workers=max_workers,
            )
            continue

        try:
            _execute_upsert_chunk(conn, chunk)
            total += len(chunk)
        except (psycopg.OperationalError, psycopg.InterfaceError):
            if connection_factory is None:
                raise
            prefer_fresh_subchunks = True
            # При ограничении TLS/pooler отправляем мини-чанки с ретраями и адаптивным дроблением
            total += _upload_subchunks_with_retry(
                connection_factory=connection_factory,
                records=chunk,
                subchunk_size=fallback_subchunk_size,
                max_retries=max_retries,
                retry_backoff_sec=retry_backoff_sec,
                max_workers=max_workers,
            )
    return total


class CatalogMatch(BaseModel):
    """Расширенный результат поиска карты в `cards_catalog` с метаданными и ценами."""

    card: IdentifiedCard
    set_code: str
    rarity: str | None = None
    is_holo: bool = False
    reference_url: str
    price_raw_usd: float | None = None
    price_psa9_usd: float | None = None
    price_psa10_usd: float | None = None


def _execute_similarity_query(
    conn: psycopg.Connection[Any],
    query_embedding: Sequence[float] | np.ndarray,
    select_columns: str,
    top_k: int = 5,
    language: str | None = None,
    set_code: str | None = None,
    register: bool = True,
    ef_search: int | None = None,
) -> list[tuple[Any, ...]]:
    if top_k <= 0:
        raise ValueError("top_k должен быть положительным целым числом.")
    if ef_search is not None and ef_search <= 0:
        raise ValueError("ef_search должен быть положительным целым числом.")

    normalized_vec = _coerce_embedding(query_embedding)
    if register:
        register_pgvector(conn)

    filters = ["embedding IS NOT NULL"]
    filter_params: list[Any] = []
    if language is not None:
        filters.append("language = %s")
        filter_params.append(language)
    if set_code is not None:
        filters.append("set_code = %s")
        filter_params.append(set_code)

    where_sql = " AND ".join(filters)
    sql = f"""
        WITH query_vec AS (
            SELECT %s::vector AS target
        )
        SELECT
            {select_columns}
        FROM cards_catalog, query_vec
        WHERE {where_sql}
        ORDER BY cards_catalog.embedding <=> query_vec.target ASC
        LIMIT %s
    """
    params: list[Any] = [format_vector_literal(normalized_vec), *filter_params, top_k]

    with conn.cursor() as cur:
        if ef_search is not None:
            cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
        cur.execute(sql, params)
        return list(cur.fetchall())


def search_similar_cards(
    conn: psycopg.Connection[Any],
    query_embedding: Sequence[float] | np.ndarray,
    top_k: int = 5,
    language: str | None = None,
    set_code: str | None = None,
    register: bool = True,
    ef_search: int | None = None,
) -> list[IdentifiedCard]:
    """Ищет ближайшие карты в `cards_catalog` по косинусному расстоянию (`<=>`)."""
    select_cols = """
        cards_catalog.external_id,
        cards_catalog.name,
        cards_catalog.set_name,
        cards_catalog.card_number,
        (cards_catalog.embedding <=> query_vec.target) AS cosine_distance
    """
    rows = _execute_similarity_query(
        conn=conn,
        query_embedding=query_embedding,
        select_columns=select_cols,
        top_k=top_k,
        language=language,
        set_code=set_code,
        register=register,
        ef_search=ef_search,
    )

    results: list[IdentifiedCard] = []
    for row in rows:
        external_id, name, set_name, card_number, cosine_distance = row
        results.append(
            IdentifiedCard(
                external_id=str(external_id),
                name=str(name),
                set_name=str(set_name),
                card_number=str(card_number),
                match_confidence=distance_to_confidence(float(cosine_distance)),
            )
        )
    return results


def search_similar_cards_detailed(
    conn: psycopg.Connection[Any],
    query_embedding: Sequence[float] | np.ndarray,
    top_k: int = 5,
    language: str | None = None,
    set_code: str | None = None,
    register: bool = True,
    ef_search: int | None = None,
) -> list[CatalogMatch]:
    """Ищет ближайшие карты в `cards_catalog` с дополнительными метаданными и ценами."""
    select_cols = """
        cards_catalog.external_id,
        cards_catalog.name,
        cards_catalog.set_name,
        cards_catalog.card_number,
        (cards_catalog.embedding <=> query_vec.target) AS cosine_distance,
        cards_catalog.set_code,
        cards_catalog.rarity,
        cards_catalog.is_holo,
        cards_catalog.reference_url,
        cards_catalog.price_raw_usd,
        cards_catalog.price_psa9_usd,
        cards_catalog.price_psa10_usd
    """
    rows = _execute_similarity_query(
        conn=conn,
        query_embedding=query_embedding,
        select_columns=select_cols,
        top_k=top_k,
        language=language,
        set_code=set_code,
        register=register,
        ef_search=ef_search,
    )

    results: list[CatalogMatch] = []
    for row in rows:
        (
            external_id,
            name,
            set_name,
            card_number,
            cosine_distance,
            matched_set_code,
            rarity,
            is_holo,
            reference_url,
            price_raw_usd,
            price_psa9_usd,
            price_psa10_usd,
        ) = row
        results.append(
            CatalogMatch(
                card=IdentifiedCard(
                    external_id=str(external_id),
                    name=str(name),
                    set_name=str(set_name),
                    card_number=str(card_number),
                    match_confidence=distance_to_confidence(float(cosine_distance)),
                ),
                set_code=str(matched_set_code),
                rarity=str(rarity) if rarity is not None else None,
                is_holo=bool(is_holo),
                reference_url=str(reference_url),
                price_raw_usd=float(price_raw_usd) if price_raw_usd is not None else None,
                price_psa9_usd=float(price_psa9_usd) if price_psa9_usd is not None else None,
                price_psa10_usd=float(price_psa10_usd) if price_psa10_usd is not None else None,
            )
        )
    return results


def get_card_reference_url(
    conn: psycopg.Connection[Any],
    external_id: str,
) -> str | None:
    """Возвращает `reference_url` эталонной карты по `external_id` или None."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT reference_url FROM cards_catalog WHERE external_id = %s LIMIT 1",
            (external_id,),
        )
        row = cur.fetchone()
    if row is None or row[0] is None:
        return None
    return str(row[0])
