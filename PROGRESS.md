# PROGRESS.md — Текущий прогресс проекта PokeGrader AI

**Последнее обновление:** 2026-12-16  
**Текущая фаза:** Фаза 3 — Детекция дефектов и рабочий MVP (Lead) / Фаза 1 — Данные (Worker)  
**Общий статус:** Завершен полный прогон каталога `cards_catalog` в Supabase (`DINOv2-base` + `pgvector`: 20 906 карт, `Top-1: 94.0%`, `Top-3: 98.0%`). Завершена Фаза 2 (`homography.py`, `centering.py`, `crops.py`, продакшн-модель `seg-yolo11s-v0.1` с `mAP@50(M)=0.9753`), реализован FastAPI-бэкенд (`/health`, `/api/v1/grade`) и минимальный веб-интерфейс съемки с маской-рамкой `63×88`, клиентским пре-чеком и отчетом `GradingResult` (`frontend/web/`).

## 1. Правило обновления этого файла

Актуальные блокировки задач в реальном времени ведутся в **Supabase** через `python scripts/tasks.py` (`todo` → `in_progress` → `review` → `done`).

После каждого смерженного Pull Request в `main` Lead-разработчик (или агент):
1. Закрывает задачу в БД: `python scripts/tasks.py done <task_id>`.
2. Обновляет дату в шапке этого файла.
3. Меняет статус задачи (`[ ]` → `[x]`) и при необходимости обновляет таблицу метрик.

## 2. Текущий спринт (Фаза 1 → Фаза 2)

| Статус | Задача | Владелец | Ветка / PR |
| :--- | :--- | :--- | :--- |
| `[x]` | Спроектировать архитектуру MVP (`ARCHITECTURE.md`) | Lead (Ты) | init |
| `[x]` | Описать правила агентов (`AGENTS.md`) и роли (`ROLES_AND_TASKS.md`) | Lead (Ты) | init |
| `[x]` | Создать схему БД (`db/schema.sql`) и контракты (`shared/contracts.py`) | Lead (Ты) | init |
| `[x]` | Подготовить дорожную карту (`ROADMAP.md`) и трекер (`PROGRESS.md`) | Lead (Ты) | init |
| `[x]` | Создать GitHub-репозиторий, запушить стартовые файлы, защитить `main` | Lead (Ты) | init |
| `[x]` | Добавить `docker-compose.yml` (Postgres + `pgvector`) и `pyproject.toml` | Lead (Ты) | init |
| `[x]` | Поднять бакет `pokegrader-storage` в Backblaze B2 (ключи `pokegrader-lead` / `pokegrader-worker`) и БД в Supabase, выдать доступы обоим участникам | Lead (Ты) | feat/storage-and-infra-check |
| `[x]` | Наполнить таблицу `cards_catalog` (`DINOv2-base` + `pgvector`, поиск `IdentifiedCard`, полный прогон 20 906 карт: `Top-1: 94.0%`, `Top-3: 98.0%`) | Lead (Ты) | fix/catalog-chunked-skip-existing + feat/catalog-match-subsets-and-sv |
| `[x]` | Реализовать OpenCV-модуль гомографии (`ml/geometry/homography.py`: `1500×2100 px`, автоповорот в портрет, жесткий кроп слаба, перенос масок и `NormalizedBBox`) | Lead (Ты) | feat/geometry-homography |
| `[x]` | Реализовать стратифицированное разбиение `train` / `val` / `test` и выгрузку локального манифеста (`.jsonl` / `.parquet`, `phase1-dataset-split-manifest`) | Lead (Ты) | feat/dataset-split-manifest |
| `[x]` | Реализовать геометрический расчет центровки (лицо + оборот, `PSA`/`BGS`/`CGC`) и генератор кропов (`ml/geometry/centering.py`, `ml/geometry/crops.py`) | Lead (Ты) | feat/centering-and-crops |
| `[x]` | Собрать FastAPI `/api/v1/grade`: ONNX-инференс, DINOv2+pgvector и расчет `GradingROI` (`phase3-backend-grade-api`) | Lead (Ты) | feat/backend-grade-api |
| `[x]` | Обучить `YOLOv11s-seg` (`AMP`), экспортировать `segmentation.onnx` и зарегистрировать в B2/`model_runs` (`phase2-train-segmentation`) | Lead (Ты) | ml/train-segmentation |
| `[x]` | Сделать минимальный веб-интерфейс съемки с маской-рамкой, проверкой резкости и отчетом (`phase3-web-capture-ui`) | Lead (Ты) | feat/web-capture-ui |
| `[ ]` | Скачать стартовые открытые датасеты (Roboflow / Kaggle) и проверить качество | Worker (Друг) | — |
| `[ ]` | Написать скрипт фильтрации смазанных фото (Лапласиан) в `ml/data/` | Worker (Друг) | — |

## 3. Журнал обученных моделей (Benchmark Log)

Заполняется после каждого завершенного эксперимента (соответствует таблице `model_runs` в БД).

| Версия | Этап | Железо | Размер выборки | Главная метрика | Статус |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `seg-yolo11s-v0.1` | `segmentation` (`YOLOv11s-seg`) | RTX 4070 Laptop (8 GB, AMP) | 2 432 train / 186 val / 28 test | `mAP@50(M): 0.9753`, `mAP@50-95(M): 0.9301` (`test: 1.000`) | Production (`is_production=TRUE`) |
| — | `defect_detector` (`YOLOv11m`) | — | — | `mAP@50: —` | Не обучена |
| — | `grade_aggregator` (`LightGBM`) | — | — | `QWK / ±1 acc: —` | Не обучена |

## 4. Открытые решения и блокеры

Перед началом Фазы 1 нужно закрыть 3 организационных вопроса:

1. **Где поднимаем PostgreSQL + `pgvector`?** `[x]` **[Решено]** Облачный **Supabase** (PostgreSQL 16 + `pgvector`, подключение через Session pooler, порт `5432`, IPv4, `?sslmode=require`). Локальный `docker-compose.yml` остается как опциональный резерв для локальных тестов.
2. **Где храним фото и `.onnx` веса?** `[x]` **[Решено]** **Backblaze B2** (S3-совместимое хранилище, приватный бакет `pokegrader-storage`, 10 GB бесплатно без карты, `S3_ENDPOINT_URL=https://s3.<REGION>.backblazeb2.com`, отдельные ключи `pokegrader-lead` и `pokegrader-worker`; Cloudflare R2 / AWS S3 возможны только как альтернатива).
3. **Какой API берем для рыночных цен (ROI)?** `[x]` **[Решено]** Основной источник — кэш в `cards_catalog` (`price_raw_usd`, `price_psa9_usd`, `price_psa10_usd`), дополненный подключаемым `HttpPriceProvider` (`PriceCharting` / `JustTCG` через `PRICE_API_PROVIDER` / `PRICE_API_KEY` с TTL-кэшем и безопасной деградацией в `insufficient_price_data`).

## 5. Журнал ключевых решений (Decision Log)

- **2026-12-15:** Выбрана многоступенчатая архитектура (`YOLOv11s-seg` + OpenCV центровка + `DINOv2`/`pgvector` + `YOLOv11m` дефекты + `LightGBM`) вместо монолитной VLM/CNN.
- **2026-12-15:** Зафиксировано разделение ролей под разную мощность агентов: Lead (Antigravity + топовые модели) отвечает за архитектуру, геометрию, бэкенд и ревью; Worker (DeepSeek Flash 4.1) — за изолированные скрипты данных, обучение YOLO по YAML и тесты.
- **2026-12-15:** Обучение на двух удаленных ПК разделяется по задачам/моделям (без синхронного DDP через интернет).
- **2026-12-15:** Выбрана и зафиксирована инфраструктура Фазы 0: **Supabase** (общая БД PostgreSQL 16 + `pgvector` для обоих ПК) и **Backblaze B2** (S3-совместимое хранилище с префиксами `datasets/` и `models/` — выбран вместо Cloudflare R2, так как не требует привязки банковской карты); реализованы `shared/storage.py`, `backend/app/db.py` и `scripts/verify_infra.py`.
- **2026-12-16:** Финально зафиксирован и синхронизирован во всех документах стек хранения и БД: **Supabase** (PostgreSQL 16 + `pgvector`, Session pooler, порт `5432`, IPv4, `?sslmode=require`; `docker-compose.yml` как опциональный резерв для локальных тестов) и **Backblaze B2** (приватный бакет `pokegrader-storage`, 10 GB бесплатно без карты, `S3_ENDPOINT_URL=https://s3.<REGION>.backblazeb2.com`, отдельные ключи `pokegrader-lead` и `pokegrader-worker`). Синхронизированы правила в `PROMPT_BUILDER.md` и `WORKFLOW_GIT.md`.
- **2026-12-16:** Для каталога карт (`cards_catalog`) выбрана загрузка `DINOv2-base` (`dinov2_vitb14`, 768-dim) через `torch.hub` (`facebookresearch/dinov2`) с собственным PIL/NumPy-препроцессингом (`224×224` bicubic, L2-нормализация, `AMP fp16/bf16` на CUDA и fallback на CPU). Локальный каталог парсится напрямую из TypeScript-файлов `data/raw/tcgdex-cards-database/data/` и сопоставляется со сканами в `data/raw/cards-images/` (по `set_code`, алиасам промо/китов и каноническим номерам карт) с опциональным фоллбеком на TCGdex REST API; поиск в `pgvector` использует CTE с одним векторным параметром и индексом `idx_cards_catalog_embedding` (`HNSW`), а upsert — многострочный `INSERT ... ON CONFLICT (external_id) DO UPDATE` с `prepare_threshold=None` и безопасным переподключением под ограничениями удаленного Supabase pooler.
- **2026-12-16:** При полном прогоне в Supabase Session pooler выявлен порог обрыва сокета (~21–24 KB суммарного исходящего SQL-трафика на одно соединение). Для устойчивой и быстрой загрузки (`~35+` строк/с без таймаутов) добавлены параллельные мини-чанки на свежих соединениях (`--db-subchunk-size 2`, `--db-workers 12` по умолчанию для `pooler.supabase.com`), экспоненциальный backoff с адаптивным дроблением при сбоях, режим свежего соединения для `--verify-sample` и защита батчей от единичных битых изображений (`embed_cards_resilient`). Дополнительно расширен матчер `scripts/build_cards_catalog.py` для `sv01`–`sv03`, подсетов (`TG`/`SV`/`GG`/`cel25cc`/`exu`/`miscp`), `ecard2` (`H01..H32`) и `30th-Anniversary-Card-List`: итого загружено 20 906 карт, `--verify-sample 100` подтвердил `Top-1: 94.0%`, `Top-3: 98.0%`, `avg_conf=0.888`, `avg_query=238.5ms`.
- **2026-12-16:** В модуле `ml/geometry/homography.py` реализовано устойчивое извлечение 4 углов карты из масок `YOLOv11s-seg`: выпуклая оболочка + адаптивный проход `cv2.approxPolyDP` + редукция N-угольника по 4 длиннейшим сторонам + фоллбек `cv2.minAreaRect`, выбор лучшего кандидата по ROI-IoU с заполненным внешним контуром и финальное уточнение пересечением прямых (`cv2.fitLine` с `DIST_HUBER` на средних участках сторон `t ∈ [0.15, 0.85]`, что восстанавливает истинные виртуальные углы на скругленных углах карт Pokémon и игнорирует краевые зубцы маски). Для защиты от утечки слаба (`is_slabbed=True`) используется проективное поджатие углов в канонической плоскости (`DEFAULT_SLAB_INSET_RATIO = 0.02`, поддерживается единый `float` и асимметричный кортеж `(left, top, right, bottom)`) с пересчетом единой матрицы гомографии — это исключает двойной ресамплинг и гарантирует попиксельное совмещение `warped_image`, `warped_inner_mask` и проекций `NormalizedBBox`.
- **2026-12-16:** В `ml/data/split_manifest.py` и `scripts/export_dataset_manifest.py` (`phase1-dataset-split-manifest`) реализовано детерминированное групповое стратифицированное разбиение (`quality_flag = 'ok'`, непустой `ground_truth_grade`) с жесткой защитой от утечки данных по приоритету `card_id` → `(grading_company, source_cert_number)` → `id` и явной проверкой-инвариантом `validate_no_leakage`. Стратификация использует нормированный критерий $\Delta\chi^2$ (баланс внутри страты и глобально с объединением редких грейдов в ближайшие числовые бины), поддерживает инкрементальное сохранение уже зафиксированных сплитов (`--recompute` для пересчета), пакетный `UPDATE ... WHERE id = ANY(%s::uuid[])` под Supabase pooler и экспорт в `.jsonl` и `.parquet` с явной PyArrow-схемой и контрактами `shared/contracts.py` (`CardSide`, `DefectType`, `NormalizedBBox`, `SCHEMA_VERSION`).
- **2026-12-16:** В `ml/geometry/centering.py` реализован расчет центровки по центральной полосе (`central_band_ratio=0.60`, медиана по крупнейшей связной компоненте маски с заполнением внутренних дыр) — это исключает влияние скругленных углов и локальных шумов маски, гарантирует точное равенство `left_pct + right_pct == 100.0` и `top_pct + bottom_pct == 100.0` и оценивает `score_10` по кусочно-линейным порогам `PSA` (55/45 фронт, 75/25 оборот), `BGS` и `CGC` с агрегацией `min(front, back)`. В `ml/geometry/crops.py` реализована нарезка канонического скана `1500×2100 px` без даунскейла (4 угла `512×512 px`, 4 полосы краев по `256 px`, перекрывающиеся тайлы поверхности `640×640 px` с `overlap=0.25` и 100% покрытием карты) и обратный маппинг локальных боксов (в пикселях и `[0.0, 1.0]`) в `NormalizedBBox` с клиппингом.
- **2026-12-16:** Реализован модульный FastAPI-бэкенд инференса (`backend/app/model_registry.py`, `inference.py`, `pricing.py`, `pipeline.py`, `main.py`) для `GET /health` и `POST /api/v1/grade`: загрузка активных весов из `model_runs` + B2 с локальным кэшированием, `ImageQualityCheck` (Лапласиан + пересветы), `onnxruntime`-обертки и детерминированные фоллбеки для сегментации/дефектов/LightGBM-агрегатора, идентификация через `DINOv2` + `pgvector` под блокировкой и расчет `GradingROI` через `CompositePriceProvider` (`cards_catalog` + `PriceCharting`/`JustTCG` с таймаутами и TTL-кэшем).
- **2026-12-16:** Обучена модель сегментации контура карты `YOLOv11s-seg` (`seg-yolo11s-v0.1`) на объединённом датасете из 3 полигональных наборов Roboflow (`2 432` train / `186` val / `28` test после SHA-256 дедупликации с приоритетом `test > val > train` и фильтрации некорректных лейблов). Под RTX 4070 Laptop (8 GB VRAM) и Windows использована конфигурация `ml/configs/segmentation_yolo11s.yaml` (`imgsz=640`, `batch=8`, `nbs=64`, `amp=true`, `workers=0`). Итоговые метрики: `val mAP@50(M) = 0.9753`, `mAP@50-95(M) = 0.9301`, `mAP@50(B) = 0.9729`, `test mAP@50(M) = 1.000`. Модель экспортирована в `segmentation.onnx` (`opset=17`, `simplify=True`), прошла smoke-тест `OnnxCardSegmenter` + `rectify_card` (`latency_ms=326.89`), загружена в Backblaze B2 (`models/segmentation/seg-yolo11s-v0.1.onnx`) и зарегистрирована в `model_runs` с `is_production=TRUE`. В `backend/app/inference.py` добавлено декодирование нативного 2-выходного ONNX-формата Ultralytics (`output0`/`output1`, `letterbox`/`unletterbox`) с полной обратной совместимостью с 4D-масками `(1, 1|2, H, W)`.
- **2026-12-16:** Реализован zero-build веб-интерфейс съемки и отчетов (`frontend/web/index.html`, `styles.css`, `app.js`), подключенный к FastAPI (`GET /`, `/static`, опциональный `CORSMiddleware` через `CORS_ALLOW_ORIGINS`): поддержка `getUserMedia` (`facingMode: "environment"`) с маской-рамкой `63/88`, fallback/десктопная загрузка файлов (включая drag-and-drop), клиентский пре-чек резкости (3×3 Лапласиан на `<canvas>`) и пересветов (`glare_ratio`) с возможностью принудительной отправки, а также полная визуализация `GradingResult` включая проекцию `NormalizedBBox` дефектов поверх превью.
