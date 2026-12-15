# PokeGrader AI — Стартовая структура монорепозитория

Репозиторий для совместной разработки ИИ-грейдера карт Pokémon двумя участниками с разными по мощности ИИ-агентами (**Antigravity + топовые модели** как Lead и **DeepSeek Flash 4.1** как Worker).

## Структура папок

```text
poke-grader/
├── AGENTS.md                   # Обязательные правила и границы для обоих агентов
├── ARCHITECTURE.md             # Архитектура v1 (MVP) и поток данных
├── ROLES_AND_TASKS.md          # Распределение ролей и план MVP на 4 недели
├── README.md                   # Этот файл
├── .gitignore                  # Исключает фото, веса (.pt/.onnx) и .env
├── .env.example                # Шаблон переменных окружения (DATABASE_URL, R2_*)
├── pyproject.toml              # Зависимости, настройки ruff / mypy / pytest
├── db/
│   └── schema.sql              # Схема PostgreSQL 16 + pgvector (Docker / Supabase)
├── shared/
│   ├── __init__.py
│   └── contracts.py            # Жесткий Pydantic-контракт (ML <-> Backend)
├── ml/
│   ├── configs/                # YAML-конфиги под 8 GB VRAM (batch, amp, imgsz)
│   ├── data/                   # Скрипты сбора, фильтрации и конвертации разметки
│   ├── geometry/               # OpenCV гомография, расчет центровки, нарезка кропов
│   ├── train/                  # Скрипты обучения YOLOv11-seg, YOLOv11m, LightGBM
│   └── export/                 # Конвертация весов в ONNX и загрузка в R2/S3
├── backend/
│   └── app/
│       ├── main.py             # FastAPI точка входа
│       ├── db.py               # Подключение к PostgreSQL + pgvector
│       ├── inference.py        # Загрузка ONNX-весов и сборка GradingResult
│       └── pricing.py          # Интеграция цен (PriceCharting / JustTCG) и расчет ROI
├── frontend/                   # Интерфейс съемки с маской-рамкой
└── tests/
    └── test_contracts.py       # Тесты совместимости JSON-контрактов
```

## Быстрый старт (первые 3 шага)

1. **Инициализация репозитория:** создайте приватный репозиторий на GitHub, положите в корень `AGENTS.md`, `ARCHITECTURE.md`, `ROLES_AND_TASKS.md` и `README.md`, в `db/` — `schema.sql`, в `shared/` — `contracts.py`. Включите обязательный Pull Request для мерджа в `main`.
2. **База данных (PostgreSQL + `pgvector`):** поднимите локально через Docker (`pgvector/pgvector:pg16`) или создайте бесплатный проект в **Supabase** и выполните `db/schema.sql`.
3. **Хранилище фото и весов:** создайте бакет в **Cloudflare R2** (или AWS S3) с папками `datasets/` и `models/` для хранения картинок и скомпилированных `.onnx` файлов.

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
