# AGENTS.md — Единые правила для ИИ-агентов (Antigravity и DeepSeek)

Этот файл — обязательная инструкция для всех ИИ-агентов в репозитории **PokeGrader AI**. Перед началом любой задачи агент обязан прочитать этот файл, `ARCHITECTURE.md` и `ROLES_AND_TASKS.md`, а также проверить доступность задачи через `python scripts/tasks.py list` и забронировать ее (`python scripts/tasks.py claim <id> --by <lead|worker> --branch <branch>`) до написания кода.

## 1. Роли агентов и границы доступа

| Уровень агента | Инструменты | Разрешенные директории | Запрещено менять напрямую |
| :--- | :--- | :--- | :--- |
| **Lead Agent** (Ты) | Antigravity + топовые модели | Весь репозиторий (`ARCHITECTURE.md`, `shared/`, `db/`, `backend/`, `frontend/`, `ml/geometry/`) | — |
| **Worker Agent** (Друг) | DeepSeek Flash 4.1 | `ml/data/`, `ml/configs/`, `ml/train/`, `ml/export/`, `tests/` (только по задаче) | `ARCHITECTURE.md`, `AGENTS.md`, `shared/`, `db/`, `backend/` |

## 2. Жесткий контракт стыка (ML ↔ Backend)

- Бэкенд **никогда** не импортирует тренировочный код из `ml/train/`.
- Единственный интерфейс между ML и Backend — скомпилированные веса (`.onnx` / `.txt` для LightGBM) + Pydantic-схемы из `shared/contracts.py`.
- Любое изменение полей в `shared/contracts.py` требует повышения `SCHEMA_VERSION` и одобрения Lead-разработчика.

## 3. Технический стек

- **Язык:** Python 3.11+ (строгая типизация, `ruff` + `mypy`).
- **База данных:** облачный **Supabase** (PostgreSQL 16+ с расширением `pgvector`, подключение через Session pooler, порт `5432`, IPv4, `?sslmode=require`). Локальный `docker-compose.yml` остается как опциональный резерв для локальных тестов.
- **Хранилище фото и весов:** **Backblaze B2** (S3-совместимое хранилище, приватный бакет `pokegrader-storage`, 10 GB бесплатно без карты, `S3_ENDPOINT_URL=https://s3.<REGION>.backblazeb2.com`, отдельные ключи `pokegrader-lead` и `pokegrader-worker`; возможная альтернатива — Cloudflare R2 / AWS S3). (+ DVC или приватный Hugging Face Hub при необходимости).
- **Инференс:** `onnxruntime`, `opencv-python-headless`, `FastAPI`.
- **Обучение:** PyTorch 2.x, Ultralytics (`YOLOv11`), `LightGBM`.

## 4. Правила для ML-кода (под RTX 4070 Mobile 8 GB VRAM)

1. Всегда включать **Mixed Precision (`AMP`: `fp16` или `bf16`)**.
2. `batch_size`, `imgsz` и `gradient_accumulation_steps` выносить в YAML-конфиги (`ml/configs/`), не хардкодить в `.py` файлах.
3. Координаты всех боксов и дефектов хранить в **нормализованном виде `[0.0, 1.0]`** относительно выровненного скана `1500 × 2100 px`.
4. На фото карт в слабах (PSA/BGS/CGC) обязательно применять кроп строго внутри контура самой карты — этикетка и пластик не должны попадать в обучающую выборку.

## 5. Строгие запреты для обоих агентов

- **Не коммитить в Git:** изображения, видео, датасеты, веса моделей (`.pt`, `.onnx`, `.pkl`, `.safetensors`), файлы `.env` и API-ключи.
- **Не пушить в `main` напрямую** — только через ветки (`feat/...`, `ml/...`, `fix/...`) и Pull Request.
- **Не ходить в PostgreSQL внутри цикла обучения по одной строке** — перед стартом эпох выгружать выборку в локальный манифест (`.parquet` / `.jsonl`).
- **Worker Agent (DeepSeek Flash 4.1):** не выполнять скрытых рефакторингов за пределами текущей задачи и не добавлять новые сторонние зависимости без согласования.

## 6. Чеклист перед сдачей PR

1. `ruff check . && ruff format --check .`
2. `mypy shared/ backend/`
3. `pytest tests/`
4. Проверить, что в `git status` нет медиафайлов, весов и секретов.
