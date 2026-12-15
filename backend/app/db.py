"""Подключение к PostgreSQL + pgvector и проверка готовности схемы БД."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import psycopg
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

EXPECTED_TABLES: tuple[str, ...] = (
    "cards_catalog",
    "dataset_samples",
    "defect_annotations",
    "model_runs",
    "grading_requests",
)


class DatabaseSettings(BaseSettings):
    """Настройки подключения к PostgreSQL из переменных окружения или `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(..., validation_alias="DATABASE_URL")


def load_database_settings() -> DatabaseSettings:
    """Загружает строку подключения `DATABASE_URL` из `.env` и окружения."""
    return DatabaseSettings()  # type: ignore[call-arg]


@dataclass(frozen=True)
class DatabaseHealth:
    """Результат проверки состояния базы данных и схемы PokeGrader AI."""

    connected: bool
    pgvector_installed: bool
    existing_tables: tuple[str, ...]
    missing_tables: tuple[str, ...]
    error: str | None = None

    @property
    def is_healthy(self) -> bool:
        """Возвращает True, если БД доступна, установлен pgvector и созданы все таблицы."""
        return self.connected and self.pgvector_installed and not self.missing_tables


def get_db_connection(
    database_url: str | None = None,
    connect_timeout: int = 5,
) -> psycopg.Connection[Any]:
    """Открывает синхронное соединение psycopg с PostgreSQL (совместимо с Supabase pooler)."""
    dsn = database_url or load_database_settings().database_url
    return psycopg.connect(dsn, connect_timeout=connect_timeout, prepare_threshold=None)


def check_db_health(
    database_url: str | None = None,
    connect_timeout: int = 5,
) -> DatabaseHealth:
    """Проверяет соединение с PostgreSQL, расширение `vector` и 5 таблиц из `db/schema.sql`."""
    try:
        with get_db_connection(database_url=database_url, connect_timeout=connect_timeout) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')",
                )
                ext_row = cur.fetchone()
                pgvector_installed = bool(ext_row[0]) if ext_row is not None else False

                cur.execute(
                    """
                    SELECT table_name
                    FROM information_schema.tables
                    WHERE table_schema = 'public' AND table_name = ANY(%s)
                    """,
                    (list(EXPECTED_TABLES),),
                )
                found = {str(row[0]) for row in cur.fetchall()}
                existing_tables = tuple(table for table in EXPECTED_TABLES if table in found)
                missing_tables = tuple(table for table in EXPECTED_TABLES if table not in found)
                return DatabaseHealth(
                    connected=True,
                    pgvector_installed=pgvector_installed,
                    existing_tables=existing_tables,
                    missing_tables=missing_tables,
                )
    except Exception as exc:
        return DatabaseHealth(
            connected=False,
            pgvector_installed=False,
            existing_tables=(),
            missing_tables=EXPECTED_TABLES,
            error=str(exc),
        )
