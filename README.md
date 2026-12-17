# PokeGrader AI — Стартовая структура монорепозитория

Репозиторий для совместной разработки ИИ-грейдера карт Pokémon двумя участниками с разными по мощности ИИ-агентами (**Antigravity + топовые модели** как Lead и **DeepSeek Flash 4.1** как Worker).

## Структура папок

```text
poke-grader/
├── AGENTS.md                   # Обязательные правила и границы для обоих агентов
├── ARCHITECTURE.md             # Архитектура v1 (MVP) и поток данных
├── ROLES_AND_TASKS.md          # Распределение ролей и план MVP на 4 недели
├── ROADMAP.md                  # Фазы проекта и критерии готовности
├── PROGRESS.md                 # Текущий прогресс (обновляется Lead при мердже PR в `main`)
├── PROMPT_BUILDER.md           # Шаблоны промптов для агентов Lead / Worker
├── WORKFLOW_GIT.md             # Ветки, коммиты и синхронизация `PROGRESS.md`
├── README.md                   # Этот файл
├── .gitignore                  # Исключает фото, веса (.pt/.onnx) и .env
├── .env.example                # Шаблон переменных окружения (DATABASE_URL, S3_*)
├── pyproject.toml              # Зависимости, настройки ruff / mypy / pytest
├── docker-compose.yml          # Опциональный резерв PostgreSQL 16 + pgvector
├── db/
│   └── schema.sql              # Схема PostgreSQL 16 + pgvector (Supabase / резервный Docker)
├── shared/
│   ├── __init__.py
│   ├── storage.py              # Клиент объектного хранилища Backblaze B2 (S3)
│   └── contracts.py            # Жесткий Pydantic-контракт (ML <-> Backend)
├── ml/
│   ├── configs/                # YAML-конфиги под 8 GB VRAM (batch, amp, imgsz)
│   ├── data/                   # Скрипты сбора, фильтрации и конвертации разметки
│   ├── geometry/               # OpenCV гомография, расчет центровки, нарезка кропов
│   ├── train/                  # Скрипты обучения YOLOv11-seg, YOLOv11m, LightGBM
│   └── export/                 # Конвертация весов в ONNX и загрузка в Backblaze B2 (S3)
├── backend/
│   └── app/
│       ├── main.py             # FastAPI-приложение: /health, /api/v1/grade, веб-интерфейс
│       ├── api.py              # FastAPI-сервер идентификации карт: /api/v1/identify
│       ├── catalog.py          # Слой поиска по cards_catalog (pgvector)
│       ├── db.py               # Подключение к PostgreSQL + pgvector
│       ├── embeddings.py       # DINOv2-эмбеддинги (768-d, L2-нормализация)
│       ├── inference.py        # Загрузка ONNX-весов и сборка GradingResult
│       ├── model_registry.py   # Реестр моделей (model_runs + кэш артефактов из B2)
│       ├── pipeline.py         # Оркестратор сквозного инференса grade_card
│       └── pricing.py          # Интеграция цен (PriceCharting / JustTCG) и расчет ROI
├── frontend/
│   ├── web/                    # Веб-интерфейс съемки с маской-рамкой (index.html, app.js, styles.css)
│   └── android/                # Android-клиент сканера (Kotlin, Jetpack Compose, CameraX)
├── scripts/                    # tasks.py (трекер задач), build_cards_catalog.py, export_dataset_manifest.py, ...
├── docs/
│   └── STORAGE_SETUP.md        # Настройка Backblaze B2 + Supabase и .env
└── tests/                      # Unit-тесты (контракты, геометрия, бэкенд, ML-скрипты, трекер)
```

## Быстрый старт (первые 3 шага)

1. **Инициализация репозитория:** создайте приватный репозиторий на GitHub, положите в корень `AGENTS.md`, `ARCHITECTURE.md`, `ROLES_AND_TASKS.md` и `README.md`, в `db/` — `schema.sql`, в `shared/` — `contracts.py`. Включите обязательный Pull Request для мерджа в `main`.
2. **База данных (PostgreSQL + `pgvector`):** основной провайдер — облачный **Supabase** (подключение через Session pooler, порт `5432`, IPv4, `?sslmode=require`), где выполняется `db/schema.sql`. Локальный `docker-compose.yml` (`pgvector/pgvector:pg16`) остаётся как опциональный резерв для локальных тестов.
3. **Хранилище фото и весов (S3):** приватный бакет `pokegrader-storage` в **Backblaze B2** (10 GB бесплатно без карты, `S3_ENDPOINT_URL=https://s3.<REGION>.backblazeb2.com`, отдельные ключи `pokegrader-lead` и `pokegrader-worker`) с префиксами `datasets/` и `models/` для картинок и скомпилированных `.onnx` файлов (см. `docs/STORAGE_SETUP.md`; в качестве альтернативы возможны Cloudflare R2 / AWS S3).

## Рекомендуемый `.gitignore`

```gitignore
.env
.env.local
datasets/
*.jpg
*.jpeg
*.png
*.webp
*.mp4
*.mov
*.pt
*.pth
*.onnx
*.pkl
*.ckpt
*.safetensors
__pycache__/
.venv/
.mypy_cache/
.ruff_cache/
```
