# Настройка инфраструктуры: Backblaze B2 + Supabase и `.env`

В проекте PokeGrader AI зафиксирован единый облачный стек:
- **База данных (PostgreSQL 16 + `pgvector`):** облачный **Supabase** (общая БД для Lead и Worker, подключение через Session pooler, порт `5432`, IPv4, `?sslmode=require`). Локальный `docker-compose.yml` остается как опциональный резерв для локальных тестов.
- **Объектное хранилище (`datasets/` и `models/`):** **Backblaze B2** (S3-совместимое хранилище, приватный бакет `pokegrader-storage`, 10 GB бесплатно без карты, `S3_ENDPOINT_URL=https://s3.<REGION>.backblazeb2.com`, отдельные ключи `pokegrader-lead` и `pokegrader-worker`).

---

## Часть 1. Supabase (PostgreSQL + `pgvector`)

1. Создайте бесплатный проект в [Supabase](https://supabase.com/) (выберите ближайший регион, например `eu-central-1` / Frankfurt, и сохраните пароль от базы данных).
2. Откройте в левом меню **SQL Editor** → **New query**.
3. Скопируйте содержимое файла `db/schema.sql` из корня репозитория и нажмите **Run** — это включит расширение `vector` (`pgvector`) и создаст все 6 таблиц (`cards_catalog`, `dataset_samples`, `defect_annotations`, `model_runs`, `grading_requests`, `agent_tasks`).
4. Нажмите кнопку **Connect** в верхней панели проекта и скопируйте строку подключения для **Session Pooler** (порт `5432`, IPv4) в формате PostgreSQL URI.
5. Обязательно убедитесь, что в конце строки указано `?sslmode=require`, например:
   ```text
   postgresql://postgres.<PROJECT_REF>:<DB_PASSWORD>@aws-0-eu-central-1.pooler.supabase.com:5432/postgres?sslmode=require
   ```

---

## Часть 2. Backblaze B2 (S3-совместимый бакет)

### Шаг 1. Создайте приватный бакет
1. Зарегистрируйтесь или войдите в **Backblaze B2 Cloud Storage** → **Buckets** → **Create a Bucket**.
2. **Bucket Unique Name:** задайте **`pokegrader-storage`** (если имя уже занято глобально в B2, добавьте уникальный суффикс, например `pokegrader-storage-team`, и укажите его же в `S3_BUCKET_NAME`).
3. **Files in Bucket are:** выберите **Private**.
4. **Default Encryption / Object Lock:** можно оставить по умолчанию и нажать **Create a Bucket**.
5. На карточке созданного бакета посмотрите поле **Endpoint**, например:
   ```text
   s3.eu-central-003.backblazeb2.com
   ```
   Тогда:
   - `S3_ENDPOINT_URL=https://s3.eu-central-003.backblazeb2.com`
   - `S3_REGION=eu-central-003` (средний сегмент из домена эндпоинта).

### Шаг 2. Выпустите отдельные Application Keys для Lead и Worker
Для безопасной работы на двух ПК выпустите два отдельных ключа, ограниченных только этим бакетом:
1. Перейдите в **Application Keys** → **Add a New Application Key**.
2. **Name of Key:** `pokegrader-lead` (и второй для напарника: `pokegrader-worker`).
3. **Allow access to Bucket(s):** выберите только ваш бакет (`pokegrader-storage`).
4. **Type of Access:** выберите **Read and Write**.
5. Нажмите **Create New Key** и сразу сохраните:
   - `keyID` → пойдет в `S3_ACCESS_KEY_ID`
   - `applicationKey` → пойдет в `S3_SECRET_ACCESS_KEY` *(показывается один раз; передайте ключи напарнику по защищенному каналу, не через Git)*.

---

## Часть 3. Заполнение `.env` и самопроверка

1. Скопируйте шаблон в корень репозитория (файл `.env` добавлен в `.gitignore` и никогда не коммитится):
   ```bash
   cp .env.example .env
   ```
2. Заполните `.env` значениями из Supabase и Backblaze B2:
   ```dotenv
   DATABASE_URL=postgresql://postgres.<PROJECT_REF>:<DB_PASSWORD>@aws-0-eu-central-1.pooler.supabase.com:5432/postgres?sslmode=require

   S3_ENDPOINT_URL=https://s3.eu-central-003.backblazeb2.com
   S3_BUCKET_NAME=pokegrader-storage
   S3_ACCESS_KEY_ID=<keyID>
   S3_SECRET_ACCESS_KEY=<applicationKey>
   S3_REGION=eu-central-003
   ```
3. Запустите скрипт самопроверки и инициализации префиксов `datasets/` и `models/`:
   ```bash
   python scripts/verify_infra.py --check-db --check-s3 --init-prefixes
   ```
   Ожидаемый результат — статусы `[OK]` для БД (проверено соединение, `pgvector` и 5 основных таблиц; таблица координации `agent_tasks` создается схемой или командой `python scripts/tasks.py init`) и для бакета B2 (созданы или найдены префиксы `datasets/` и `models/`).

---

## Опциональный резерв и возможные альтернативы
- **Локальный Docker PostgreSQL (резерв для локальных тестов):** `docker compose up -d` и `DATABASE_URL=postgresql://pokegrader:change_me_local_dev@localhost:5432/pokegrader`.
- **Cloudflare R2 (возможная альтернатива при необходимости):** `S3_ENDPOINT_URL=https://<ACCOUNT_ID>.r2.cloudflarestorage.com`, `S3_REGION=auto`.
- **AWS S3 (возможная альтернатива):** оставьте `S3_ENDPOINT_URL=` пустым и укажите регион бакета (например, `S3_REGION=eu-central-1`).
