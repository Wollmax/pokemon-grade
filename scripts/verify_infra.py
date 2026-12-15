"""CLI-утилита самопроверки инфраструктуры PokeGrader AI (PostgreSQL + pgvector и B2/R2/S3)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.db import EXPECTED_TABLES, check_db_health, load_database_settings  # noqa: E402
from shared.storage import (  # noqa: E402
    DEFAULT_REQUIRED_PREFIXES,
    ObjectStorageClient,
    StorageError,
    load_storage_settings,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Проверка подключения к PostgreSQL (Supabase / Docker + pgvector) "
            "и объектному хранилищу Backblaze B2 / R2 / S3."
        ),
    )
    parser.add_argument(
        "--check-db",
        action="store_true",
        help="Проверить подключение к PostgreSQL, расширение vector и 5 таблиц из db/schema.sql.",
    )
    parser.add_argument(
        "--check-s3",
        action="store_true",
        help="Проверить подключение к бакету Backblaze B2 / R2 / S3 и наличие префиксов.",
    )
    parser.add_argument(
        "--init-prefixes",
        action="store_true",
        help="Инициализировать обязательные префиксы datasets/ и models/ в бакете.",
    )
    return parser


def _run_db_check() -> bool:
    try:
        settings = load_database_settings()
    except ValidationError as exc:
        print(f"[FAIL] DB: не задана или некорректна переменная DATABASE_URL: {exc}")
        print("       Подсказка: скопируйте .env.example в .env и задайте DATABASE_URL.")
        return False

    if "change_me" in settings.database_url:
        print("[WARN] DB: в DATABASE_URL используется стандартный пароль из .env.example.")

    if "<" in settings.database_url or ">" in settings.database_url:
        print("[FAIL] DB: в DATABASE_URL остались шаблонные плейсхолдеры (<...>).")
        print(
            "       Подсказка: вставьте реальную строку подключения из Supabase "
            "(см. docs/STORAGE_SETUP.md)."
        )
        return False

    health = check_db_health(database_url=settings.database_url)
    if not health.connected:
        print(f"[FAIL] DB: не удалось подключиться к PostgreSQL: {health.error}")
        print(
            "       Подсказка: проверьте DATABASE_URL из Supabase (включая ?sslmode=require) "
            "или поднимите локальный Docker командой `docker compose up -d`."
        )
        return False

    if not health.pgvector_installed:
        print("[FAIL] DB: подключение есть, но расширение `vector` (pgvector) не установлено.")
        print(
            "       Подсказка: выполните db/schema.sql в Supabase SQL Editor "
            "или `CREATE EXTENSION vector;`."
        )
        return False

    if health.missing_tables:
        missing = ", ".join(health.missing_tables)
        print(f"[FAIL] DB: отсутствуют таблицы схемы: {missing}")
        print("       Подсказка: примените db/schema.sql в Supabase SQL Editor или к вашей БД.")
        return False

    print(
        f"[OK]   DB: PostgreSQL доступен, pgvector активен, "
        f"все {len(EXPECTED_TABLES)} таблиц на месте."
    )
    return True


def _run_s3_check(init_prefixes: bool) -> bool:
    try:
        settings = load_storage_settings()
    except ValidationError as exc:
        print(f"[FAIL] S3/R2: не заполнены обязательные переменные S3_*: {exc}")
        print("       Подсказка: настройте S3_* в .env по инструкции docs/STORAGE_SETUP.md.")
        return False

    placeholders = settings.placeholder_fields()
    if placeholders:
        joined = ", ".join(placeholders)
        print(f"[FAIL] S3/R2: в .env остались шаблонные значения ({joined}).")
        print("       Подсказка: замените их на реальные ключи по docs/STORAGE_SETUP.md.")
        return False

    try:
        client = ObjectStorageClient(settings=settings)
        client.check_connection()
    except StorageError as exc:
        print(f"[FAIL] S3/R2: {exc}")
        print(
            "       Подсказка: проверьте S3_ENDPOINT_URL, S3_BUCKET_NAME, "
            "S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY и S3_REGION (см. docs/STORAGE_SETUP.md)."
        )
        return False

    print(f"[OK]   S3/R2: бакет '{client.bucket_name}' доступен.")

    if init_prefixes:
        try:
            created = client.ensure_prefixes(DEFAULT_REQUIRED_PREFIXES)
        except StorageError as exc:
            print(f"[FAIL] S3/R2: ошибка инициализации префиксов: {exc}")
            return False
        if created:
            print(f"[OK]   S3/R2: созданы префиксы: {', '.join(created)}")
        else:
            print(
                "[OK]   S3/R2: обязательные префиксы уже существуют "
                f"({', '.join(DEFAULT_REQUIRED_PREFIXES)})."
            )
    else:
        missing_prefixes = [
            prefix for prefix in DEFAULT_REQUIRED_PREFIXES if not client.object_exists(prefix)
        ]
        if missing_prefixes:
            print(
                "[WARN] S3/R2: не найдены маркеры префиксов: "
                f"{', '.join(missing_prefixes)}. "
                "Запустите с флагом --init-prefixes для их создания."
            )

    return True


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path)
    else:
        print(
            "[WARN] Файл .env не найден в корне репозитория. "
            "Создайте его из .env.example (`cp .env.example .env`)."
        )

    run_db = args.check_db
    run_s3 = args.check_s3 or args.init_prefixes
    if not run_db and not run_s3:
        run_db = True
        run_s3 = True

    all_ok = True
    if run_db:
        all_ok = _run_db_check() and all_ok
    if run_s3:
        all_ok = _run_s3_check(init_prefixes=args.init_prefixes) and all_ok

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
