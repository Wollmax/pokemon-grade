-- Стандартная схема PostgreSQL 16+ с расширением pgvector (db/schema.sql)
-- Подходит для локального Docker (pgvector/pgvector:pg16), Supabase или любого PostgreSQL

CREATE EXTENSION IF NOT EXISTS "pgcrypto";
CREATE EXTENSION IF NOT EXISTS "vector";

-- 1. Каталог эталонных карт (для идентификации через DINOv2 и расчета ROI)
-- Размерность 768 соответствует DINOv2-base (для DINOv2-small используйте 384)
CREATE TABLE IF NOT EXISTS cards_catalog (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    external_id       TEXT UNIQUE NOT NULL,          -- например, 'base1-4' (TCGdex / Scrydex)
    name              TEXT NOT NULL,                 -- 'Charizard'
    set_code          TEXT NOT NULL,                 -- 'base1'
    set_name          TEXT NOT NULL,
    card_number       TEXT NOT NULL,                 -- '4/102'
    language          TEXT NOT NULL DEFAULT 'en',    -- 'en', 'jp', 'de'
    rarity            TEXT,
    is_holo           BOOLEAN NOT NULL DEFAULT FALSE,
    reference_url     TEXT NOT NULL,                 -- ссылка на эталонный скан в R2/S3
    embedding         vector(768),                   -- DINOv2 эмбеддинг лицевой стороны
    price_raw_usd     NUMERIC(10, 2),
    price_psa9_usd    NUMERIC(10, 2),
    price_psa10_usd   NUMERIC(10, 2),
    prices_updated_at TIMESTAMPTZ,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Быстрый векторный индекс HNSW для поиска ближайшей карты по косинусному расстоянию
CREATE INDEX IF NOT EXISTS idx_cards_catalog_embedding
    ON cards_catalog USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_cards_catalog_set_number
    ON cards_catalog (set_code, card_number);

-- 2. Обучающий датасет: метаданные образцов (сами фото лежат в R2 / S3)
CREATE TABLE IF NOT EXISTS dataset_samples (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    card_id             UUID REFERENCES cards_catalog(id) ON DELETE SET NULL,
    source              TEXT NOT NULL,             -- 'psa_cert', 'cgc_cert', 'ebay', 'manual_raw', 'synthetic'
    source_cert_number  TEXT,                      -- номер сертификата (для дедупликации)
    is_slabbed          BOOLEAN NOT NULL DEFAULT TRUE,
    front_image_key     TEXT NOT NULL,             -- ключ объекта в R2/S3
    back_image_key      TEXT,                      -- ключ оборота в R2/S3
    grading_company     TEXT,                      -- 'PSA', 'BGS', 'CGC', 'TAG'
    ground_truth_grade  NUMERIC(3, 1),             -- итоговый грейд (9.0, 9.5, 10.0)
    subgrade_centering  NUMERIC(3, 1),
    subgrade_corners    NUMERIC(3, 1),
    subgrade_edges      NUMERIC(3, 1),
    subgrade_surface    NUMERIC(3, 1),
    split               TEXT NOT NULL DEFAULT 'unassigned'
                        CHECK (split IN ('unassigned', 'train', 'val', 'test')),
    quality_flag        TEXT NOT NULL DEFAULT 'ok'
                        CHECK (quality_flag IN ('ok', 'blurry', 'glare', 'rejected')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (grading_company, source_cert_number)
);

CREATE INDEX IF NOT EXISTS idx_dataset_samples_split_grade
    ON dataset_samples (split, ground_truth_grade);

-- 3. Разметка дефектов и рамок (для обучения YOLOv11-seg и YOLOv11m)
CREATE TABLE IF NOT EXISTS defect_annotations (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    sample_id       UUID NOT NULL REFERENCES dataset_samples(id) ON DELETE CASCADE,
    side            TEXT NOT NULL CHECK (side IN ('front', 'back')),
    defect_type     TEXT NOT NULL CHECK (defect_type IN (
                        'whitening', 'corner_wear', 'edge_wear',
                        'scratch', 'print_line', 'dent', 'crease', 'stain'
                    )),
    severity        SMALLINT NOT NULL CHECK (severity BETWEEN 1 AND 5),
    -- Нормализованные координаты [0.0, 1.0] относительно выровненного скана 1500x2100
    bbox_json       JSONB NOT NULL,                -- {"x1": 0.01, "y1": 0.02, "x2": 0.08, "y2": 0.09}
    annotator       TEXT NOT NULL,                 -- 'manual', 'active_learning_v1', 'synthetic'
    is_verified     BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_defect_annotations_sample
    ON defect_annotations (sample_id, side);

-- 4. Реестр экспериментов и версий моделей (синхронизация между двумя ПК)
CREATE TABLE IF NOT EXISTS model_runs (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_stage      TEXT NOT NULL CHECK (model_stage IN (
                         'segmentation', 'defect_detector', 'subgrade_scorer', 'grade_aggregator'
                     )),
    version_tag      TEXT UNIQUE NOT NULL,          -- например, 'defects-yolo11m-v0.3'
    trained_by       TEXT NOT NULL,                 -- 'lead_pc_4070', 'friend_pc', 'cloud_4090'
    artifact_s3_key  TEXT NOT NULL,                 -- путь к .onnx / .txt в R2/S3
    metrics_json     JSONB NOT NULL,                -- {"mAP50": 0.84, "qwk": 0.89, "mae": 0.41}
    hyperparams_json JSONB NOT NULL,                -- {"batch": 16, "imgsz": 640, "amp": true}
    is_production    BOOLEAN NOT NULL DEFAULT FALSE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Логи пользовательских запросов на оценку (инференс + обратная связь)
CREATE TABLE IF NOT EXISTS grading_requests (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id             UUID,
    detected_card_id    UUID REFERENCES cards_catalog(id) ON DELETE SET NULL,
    input_type          TEXT NOT NULL CHECK (input_type IN ('photo', 'video')),
    front_s3_key        TEXT NOT NULL,
    back_s3_key         TEXT NOT NULL,
    predicted_grade     NUMERIC(3, 1) NOT NULL,
    grade_probabilities JSONB NOT NULL,            -- {"10": 0.28, "9": 0.62, "8": 0.10}
    result_payload      JSONB NOT NULL,            -- полный JSON по контракту GradingResult
    model_bundle_ver    TEXT NOT NULL,
    latency_ms          INTEGER,
    actual_psa_grade    NUMERIC(3, 1),             -- реальный итог, если карту отправили в PSA
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_grading_requests_created
    ON grading_requests (created_at DESC);

-- 6. Координация задач между агентами (атомарная бронь через Supabase / PostgreSQL)
CREATE TABLE IF NOT EXISTS agent_tasks (
    id          TEXT PRIMARY KEY,                  -- например, 'phase1-laplacian-filter'
    phase       TEXT NOT NULL,                     -- например, 'Фаза 1'
    title       TEXT NOT NULL,
    owner_role  TEXT NOT NULL CHECK (owner_role IN ('lead', 'worker', 'any')),
    status      TEXT NOT NULL DEFAULT 'todo'
                CHECK (status IN ('todo', 'in_progress', 'review', 'done')),
    claimed_by  TEXT,                              -- например, 'lead_pc', 'worker_pc', 'chat_2'
    branch      TEXT,                              -- например, 'ml/laplacian-filter'
    notes       TEXT,
    claimed_at  TIMESTAMPTZ,
    done_at     TIMESTAMPTZ,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_tasks_status
    ON agent_tasks (status, owner_role);
