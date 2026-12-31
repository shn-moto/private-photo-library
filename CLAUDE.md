# Smart Photo Indexing - Claude Context

## Overview

Сервис индексации домашнего фотоархива с семантическим поиском по текстовому описанию (SigLIP).

**Stack:** Python 3.11 + PyTorch 2.6 + HuggingFace Transformers + PostgreSQL/pgvector + FastAPI + Docker (GPU)

## Quick Start

```bash
# 1. БД (один раз)
psql -U dev -d smart_photo_index -f sql/init_db.sql

# 2. Сборка и запуск Docker
docker-compose build
docker-compose up -d db         # PostgreSQL + pgvector
docker-compose up -d api        # API + Web UI на :8000
docker-compose up -d bot        # Telegram бот (optional)

# 3. Установка утилит на хосте (Windows)
pip install httpx pywin32 python-dotenv

# 4. Запуск индексации (с хоста Windows)
python scripts/fast_reindex.py --model SigLIP

# 5. Web UI
http://localhost:8000/
```

## Host Setup (Windows)

Индексация запускается скриптом с хоста Windows, а не из Docker контейнера. Это позволяет использовать NTFS USN Journal для мгновенного обнаружения изменений.

### Требования на хосте

```bash
# Python зависимости для скрипта индексации
pip install httpx pywin32 python-dotenv

# Опционально: Everything SDK для еще более быстрого сканирования
# Скачать Everything с https://www.voidtools.com/ и запустить
```

### Скрипт индексации (fast_reindex.py)

```bash
# Первый запуск - полное сканирование + сохранение USN checkpoint
python scripts/fast_reindex.py --model SigLIP

# Последующие запуски - только изменения через USN Journal (~0 сек)
python scripts/fast_reindex.py --model SigLIP

# Принудительное полное сканирование
python scripts/fast_reindex.py --model SigLIP --full-scan

# Указать другую модель
python scripts/fast_reindex.py --model ViT-L/14
```

### Как работает fast_reindex.py

1. **USN Journal** — читает NTFS журнал изменений (мгновенно, ~0 сек)
2. **Детекция изменений** — определяет added/modified/deleted файлы
3. **Cleanup deleted** — автоматически удаляет записи из БД для удаленных файлов
4. **API /files/unindexed** — проверяет файлы без эмбеддингов в БД
5. **Gzip + Multipart** — отправляет список файлов в API (100k файлов = 0.4 MB)
6. **API /reindex/files** — индексация в Docker с GPU

### Fallback при ошибках

- Если USN Journal недоступен → os.scandir (~12 сек на 100k файлов)
- Если Everything запущен → Everything SDK (~1 сек на 100k файлов)
- Если индексация была прервана → автоматически доиндексирует из /files/unindexed

### Cleanup orphaned (опционально)

```bash
# Проверка всех файлов в БД на существование (медленно, для больших баз)
python scripts/fast_reindex.py --cleanup
```

USN Journal детектит удаление файлов автоматически, но можно запустить полную проверку вручную.

## Project Structure

```
smart_photo_indexing/
├── main.py                 # Entry point (indexer daemon)
├── config/
│   └── settings.py         # Pydantic settings (.env)
├── services/
│   ├── clip_embedder.py    # SigLIP/CLIP via HuggingFace transformers
│   ├── image_processor.py  # HEIC/JPG/PNG/RAW loading, EXIF
│   ├── indexer.py          # Orchestrates indexing pipeline (batch GPU, upsert)
│   ├── file_monitor.py     # File system scanning
│   ├── duplicate_finder.py # Duplicate detection & deletion (cosine similarity)
│   ├── phash_service.py    # Perceptual hash duplicate detection (256-bit DCT)
│   └── album_service.py    # Album CRUD + photo management
├── api/
│   ├── main.py             # FastAPI endpoints + async reindex
│   └── static/
│       ├── index.html      # Web UI (search page)
│       ├── map.html        # Photo map with clusters (Leaflet)
│       ├── results.html    # Cluster results page
│       ├── admin.html      # Admin dashboard (indexing management, collapsible cards)
│       ├── albums.html     # Album list page
│       ├── album_detail.html # Album detail & photo viewer
│       ├── timeline.html   # Chronological photo feed (Google Photos style)
│       ├── family_tree.html # Family tree visualization (Graphviz)
│       ├── duplicates.html  # Duplicate detection & management
│       ├── album_picker.js # Reusable album picker component
│       ├── person_selector.js # Reusable person picker component
│       ├── face_reindex.js # Reusable per-photo face reindex component
│       ├── tag_manager.js  # Reusable tag CRUD component (lightbox, bulk, dots)
│       ├── tag_filter.js   # Reusable 3-state tag filter dropdown (include/exclude)
│       ├── geo_picker.js   # Reusable GPS assignment component (geocoding + assign)
│       ├── exif_info.js    # Reusable EXIF/photo info popup (badge + lightbox button + admin date/GPS editing)
│       ├── ai_helper.js    # Shared AI helper/integration glue for search and map assistants
│       ├── photo_ai_chat.js # Reusable AI Vision chat panel for lightbox (Gemini)
│       ├── lightbox_enhance.js # Zoom, pan, full-size loading, fullscreen for lightbox
│       └── library.html    # Book library (styled bookshelf, split books support)
├── bot/
│   └── telegram_bot.py     # Telegram bot for photo search
├── db/
│   └── database.py         # SQLAlchemy + pgvector
├── models/
│   └── data_models.py      # Pydantic + ORM models
├── scripts/
│   ├── fast_reindex.py     # Main indexing script (run from Windows host)
│   ├── find_duplicates.py  # CLI: find duplicates & generate report
│   ├── populate_exif_data.py # Extract EXIF/GPS from all photos in DB
│   ├── compute_phash.py    # Compute pHash on Windows host (fast, parallel)
│   ├── test_phash256.py    # Test 256-bit pHash on old report files
│   ├── restore_false_duplicates.py # Restore falsely deleted files from .photo_duplicates
│   ├── copy_duplicate_group.py # Copy duplicate group for manual review
│   ├── export_person_faces.py # Export assigned faces to folders (720p thumbnails)
│   ├── process_book_cambodia_v3.py # Split HTML book into chapters + extract images + pHash matching
│   ├── start_bot.sh        # Bot startup script (waits for cloudflared tunnel)
│   ├── test_cleanup.py     # Test cleanup logic
│   └── test_db.py          # Test DB connection
├── util/
│   ├── cleanup_orphaned.py # CLI: remove DB records for missing files
│   └── fix_video_extensions.py  # Rename misnamed video files
├── backups/
│   └── backup_db.bat        # DB backup script
├── sql/
│   ├── init_db.sql         # DB schema + HNSW indexes (1152-dim)
│   └── migrate_*.sql       # DB migrations
├── mybooks/                # HTML книги (монтируется как /app/mybooks в Docker)
├── reference/              # Reference scripts (not used in production)
├── docker-compose.yml      # 4 services: db, api, cloudflared, bot
├── Dockerfile              # PyTorch 2.6 + CUDA 12.4
├── run.bat                 # Windows launch script
├── test_basic.py           # Basic tests
└── requirements.txt        # Python dependencies
```

## Supported Image Formats

| Format | Extensions | Library |
|--------|------------|---------|
| JPEG | `.jpg`, `.jpeg` | Pillow/OpenCV |
| PNG | `.png` | Pillow/OpenCV |
| HEIC/HEIF | `.heic`, `.heif` | pillow-heif |
| WebP | `.webp` | Pillow |
| BMP | `.bmp` | Pillow/OpenCV |
| Nikon RAW | `.nef` | rawpy |
| Canon RAW | `.cr2` | rawpy |
| Sony RAW | `.arw` | rawpy |
| Adobe DNG | `.dng` | rawpy |
| Fujifilm | `.raf` | rawpy |
| Olympus | `.orf` | rawpy |
| Panasonic | `.rw2` | rawpy |

## Key Files

| File | Purpose |
|------|---------|
| `.env` | Config: DB, paths, CLIP model, device, Telegram token |
| `docker-compose.yml` | 4 services (db, api, cloudflared, bot) with GPU |
| `Dockerfile` | Base: `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` |
| `sql/init_db.sql` | DB schema + HNSW indexes for pgvector (1152-dim) |
| `requirements.txt` | Python deps (torch is in Docker image) |

## Database Schema

```sql
-- photo_index: основная таблица
## Database Schema (Multi-Model Support)

```sql
-- photo_index: основная таблица
CREATE TABLE photo_index (
    image_id SERIAL PRIMARY KEY,           -- единственный ID (UUID удален)
    file_path VARCHAR(1024) UNIQUE NOT NULL,
    file_name VARCHAR(256) NOT NULL,
    file_size INTEGER,
    file_format VARCHAR(10),
    width INTEGER, height INTEGER,
    created_at TIMESTAMP, modified_at TIMESTAMP,
    photo_date TIMESTAMP,

    -- Геолокация (GPS координаты из EXIF)
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,

    -- Мульти-модельные эмбеддинги (каждая модель в своей колонке)
    clip_embedding_vit_b32 vector(512),    -- ViT-B/32 (openai/clip-vit-base-patch32)
    clip_embedding_vit_b16 vector(512),    -- ViT-B/16 (openai/clip-vit-base-patch16)
    clip_embedding_vit_l14 vector(768),    -- ViT-L/14 (openai/clip-vit-large-patch14)
    clip_embedding_mistral vector(1024),   -- Mistral (mistralai/Mistral-Multimodal-Embed-1B), the search model
    clip_embedding_siglip vector(1152),    -- SigLIP (google/siglip-so400m-patch14-384)

    exif_data JSONB,
    faces_indexed INTEGER NOT NULL DEFAULT 0  -- Флаг индексации лиц
);

-- person: персоны (люди на фотографиях)
CREATE TABLE person (
    person_id SERIAL PRIMARY KEY,
    name VARCHAR(256) NOT NULL,
    description TEXT,
    cover_face_id INTEGER,  -- Лучшее лицо для аватара
    birth_date DATE,        -- Дата рождения
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- person_relation: связи между персонами (родитель, супруг)
CREATE TABLE person_relation (
    relation_id SERIAL PRIMARY KEY,
    person_id_from INTEGER NOT NULL REFERENCES person(person_id) ON DELETE CASCADE,
    person_id_to INTEGER NOT NULL REFERENCES person(person_id) ON DELETE CASCADE,
    relation_type VARCHAR(32) NOT NULL,  -- 'parent', 'spouse'
    created_at TIMESTAMP DEFAULT NOW(),
    CONSTRAINT chk_no_self_relation CHECK (person_id_from <> person_id_to),
    CONSTRAINT uq_person_relation UNIQUE (person_id_from, person_id_to, relation_type)
);

-- faces: лица на фотографиях
CREATE TABLE faces (
    face_id SERIAL PRIMARY KEY,
    image_id INTEGER NOT NULL REFERENCES photo_index(image_id) ON DELETE CASCADE,
    person_id INTEGER REFERENCES person(person_id) ON DELETE SET NULL,

    -- Bounding box (координаты в пикселях)
    bbox_x1 REAL NOT NULL,
    bbox_y1 REAL NOT NULL,
    bbox_x2 REAL NOT NULL,
    bbox_y2 REAL NOT NULL,

    -- Уверенность детекции (0.0 - 1.0)
    det_score REAL NOT NULL,

    -- Ключевые точки лица (JSON массив)
    landmarks JSONB,

    -- Атрибуты от InsightFace
    age INTEGER,
    gender INTEGER,  -- 0 = female, 1 = male

    -- Эмбеддинг лица (InsightFace buffalo_l = 512 измерений)
    face_embedding vector(512) NOT NULL,

    created_at TIMESTAMP DEFAULT NOW()
);

-- HNSW индексы для каждой модели (cosine similarity)
CREATE INDEX idx_clip_siglip_hnsw ON photo_index USING hnsw (clip_embedding_siglip vector_cosine_ops);
CREATE INDEX idx_clip_vit_b32_hnsw ON photo_index USING hnsw (clip_embedding_vit_b32 vector_cosine_ops);
CREATE INDEX idx_clip_vit_b16_hnsw ON photo_index USING hnsw (clip_embedding_vit_b16 vector_cosine_ops);
CREATE INDEX idx_clip_vit_l14_hnsw ON photo_index USING hnsw (clip_embedding_vit_l14 vector_cosine_ops);

-- HNSW индекс для поиска похожих лиц
CREATE INDEX idx_faces_embedding_hnsw ON faces USING hnsw (face_embedding vector_cosine_ops);

-- Индексы для геопоиска
CREATE INDEX idx_photo_index_geo ON photo_index (latitude, longitude) WHERE latitude IS NOT NULL;
CREATE INDEX idx_photo_index_photo_date ON photo_index (photo_date) WHERE photo_date IS NOT NULL;

-- scan_checkpoint: хранение USN Journal checkpoint
CREATE TABLE scan_checkpoint (
    id SERIAL PRIMARY KEY,
    drive_letter VARCHAR(10) NOT NULL UNIQUE,  -- e.g., "H:"
    last_usn BIGINT NOT NULL DEFAULT 0,        -- NTFS USN Journal position
    last_scan_time TIMESTAMP DEFAULT NOW(),
    files_count INTEGER DEFAULT 0
);

-- app_user: пользователи приложения
CREATE TABLE app_user (
    user_id SERIAL PRIMARY KEY,
    telegram_id BIGINT UNIQUE,
    username VARCHAR(128),
    display_name VARCHAR(256) NOT NULL,
    is_admin BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT NOW(),
    last_seen_at TIMESTAMP DEFAULT NOW()
);

-- album: фотоальбомы
CREATE TABLE album (
    album_id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES app_user(user_id) ON DELETE CASCADE,
    title VARCHAR(512) NOT NULL,
    description TEXT,
    cover_image_id INTEGER REFERENCES photo_index(image_id) ON DELETE SET NULL,
    is_public BOOLEAN DEFAULT FALSE,
    sort_order INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- album_photo: связь альбомов с фотографиями (many-to-many)
CREATE TABLE album_photo (
    album_id INTEGER REFERENCES album(album_id) ON DELETE CASCADE,
    image_id INTEGER REFERENCES photo_index(image_id) ON DELETE CASCADE,
    sort_order INTEGER DEFAULT 0,
    added_at TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (album_id, image_id)
);

-- api_section: секции API (группы прав доступа)
CREATE TABLE api_section (
    section_code VARCHAR(32) PRIMARY KEY,
    section_name VARCHAR(128) NOT NULL,
    description TEXT,
    is_public BOOLEAN NOT NULL DEFAULT FALSE,      -- Always allowed (auth, health, images)
    is_admin_only BOOLEAN NOT NULL DEFAULT FALSE,   -- Only admin can access
    sort_order INTEGER NOT NULL DEFAULT 0
);

-- api_function: функции API (гранулярные действия внутри секций)
CREATE TABLE api_function (
    function_code VARCHAR(64) PRIMARY KEY,
    section_code VARCHAR(32) NOT NULL REFERENCES api_section(section_code) ON DELETE CASCADE,
    function_name VARCHAR(128) NOT NULL,
    description TEXT,
    sort_order INTEGER NOT NULL DEFAULT 0
);

-- user_permission: права пользователя (legacy, kept for backward compat)
CREATE TABLE user_permission (
    user_id INTEGER NOT NULL REFERENCES app_user(user_id) ON DELETE CASCADE,
    section_code VARCHAR(32) NOT NULL REFERENCES api_section(section_code) ON DELETE CASCADE,
    PRIMARY KEY (user_id, section_code)
);

-- user_function_permission: права пользователя (many-to-many: user × function)
CREATE TABLE user_function_permission (
    user_id INTEGER NOT NULL REFERENCES app_user(user_id) ON DELETE CASCADE,
    function_code VARCHAR(64) NOT NULL REFERENCES api_function(function_code) ON DELETE CASCADE,
    PRIMARY KEY (user_id, function_code)
);
```

**Изменения в схеме БД:**
- **Удалены колонки:** `id` (UUID), `clip_embedding` (legacy), `clip_model`, `indexed`, `indexed_at`, `meta_data`
- **Мульти-модельная поддержка:** каждая CLIP модель хранится в отдельной колонке с правильной размерностью
- **image_id** - единственный первичный ключ (SERIAL, автоинкремент)
- **Проверка индексации:** `WHERE <embedding_column> IS NOT NULL` вместо `indexed=1`
- **Face detection:** таблицы `faces` и `person` реализованы и работают (InsightFace buffalo_l, 512 dim)

**Миграция:**
```bash
# 1. Создать новые колонки и перенести данные
psql -U dev -d smart_photo_index -f scripts/migrate_multi_model.sql

# 2. Удалить legacy колонки (после проверки)
psql -U dev -d smart_photo_index -f scripts/cleanup_legacy_columns.sql
```

## API Endpoints

```
GET    /health                  # service status
GET    /models                  # list available CLIP models with data in DB
GET    /stats                   # indexed photos count BY MODEL (показывает статистику по каждой модели)
POST   /search/text             # {"query": "cat on sofa", "top_k": 10, "translate": true, "model": "SigLIP", "formats": ["jpg", "heic"],
                                #  "multi_model": true, "person_ids": [1,2], "date_from": "2024-01-01", "date_to": "2024-12-31",
                                #  "min_lat": 10.0, "max_lat": 14.7, "min_lon": 102.3, "max_lon": 107.6,
                                #  "tag_ids": [1,2], "exclude_tag_ids": [3], "include_hidden": false,
                                #  "sort_by": "date-desc"}
                                # sort_by: "id-asc", "id-desc", "date-asc", "date-desc" (filter mode only)
                                # tag_ids: AND logic (photo must have ALL tags)
                                # exclude_tag_ids: OR logic (photo must have NONE of these tags)
                                # include_hidden: admin only, show photos with system tags
                                # multi_model=true: Reciprocal Rank Fusion по всем загруженным CLIP моделям
                                # Response: {results: [...], translated_query: str, model: str}
POST   /search/image            # multipart file upload (find similar), query param: model (optional)
                                # Response: {results: [...], model: str}
GET    /photo/{image_id}        # photo details (включая данные о лицах)
GET    /image/{image_id}/thumb  # thumbnail 400px (JPEG), 3-tier cache: memory → disk → generate
GET    /image/{image_id}/full   # full image max 2000px (JPEG)
GET    /image/{image_id}/original # full original-size image (JPEG quality 95, no resize limit)
POST   /photos/delete           # {"image_ids": [123, 456]} - move to TRASH_DIR
POST   /cleanup/orphaned        # удалить записи в БД для несуществующих файлов
                                # Body: ["path1", "path2"] - удалить указанные пути (fast)
                                # Body: null - проверить все файлы на диске (slow)
POST   /reindex/files           # multipart gzipped JSON file list + model param (used by fast_reindex.py)
GET    /reindex/status          # reindex progress (running, total, indexed, percentage, model)
GET    /files/unindexed?model=X # files without embeddings for model (used by fast_reindex.py)
GET    /scan/checkpoint/{drive} # get USN checkpoint for drive (e.g., "H:")
POST   /scan/checkpoint         # save USN checkpoint {drive_letter, last_usn, files_count}
POST   /duplicates              # find duplicates by CLIP (JSON: threshold, limit, path_filter)
DELETE /duplicates              # find & delete duplicates (query: threshold, path_filter)

# pHash Duplicate Detection (perceptual hash)
POST   /duplicates/phash        # find duplicates by pHash {threshold: 0, limit: 50000, path_filter: null, all_types: false}
                                # threshold: 0 = exact, <=6 = near-duplicates. all_types: match across formats
DELETE /duplicates/phash        # find & delete pHash duplicates (move to .photo_duplicates)
POST   /phash/reindex           # compute pHash for photos without it (background task in Docker)
GET    /phash/reindex/status    # progress: {running, total, computed, pending, speed_imgs_per_sec, eta_formatted}
POST   /phash/reindex/stop      # stop background pHash reindex (progress saved)
GET    /phash/pending           # files without pHash (for host script compute_phash.py)
POST   /phash/update            # batch update pHash {hashes: {id: hex}, failed: [id]}

# Map API (геолокация)
GET    /map/stats               # статистика по гео-данным (with_gps, date_range, geo_bounds)
POST   /map/clusters            # кластеры для карты {"min_lat", "max_lat", "min_lon", "max_lon", "zoom", "date_from?", "date_to?",
                                #  "person_ids?", "person_mode?": "or"|"and", "clip_query?", "clip_image_ids?"}
                                # Response: {clusters: [...], clip_image_ids?: [int]} (cached CLIP IDs for subsequent requests)
GET    /map/photos              # фото в bounding box (query: min_lat, max_lat, min_lon, max_lon, date_from?, date_to?,
                                #  person_ids?, person_mode?, clip_query?, clip_image_ids?, limit, offset)
POST   /map/search              # текстовый поиск в географической области (query params: min_lat..., body: TextSearchRequest)

# Geo Assignment API (привязка GPS координат)
GET    /geo/stats               # статистика по фото без GPS (total, with_gps, without_gps)
GET    /geo/folders             # папки с фото без GPS (path, count); фильтры: formats, tag_ids (все), exclude_tag_ids, album_id (0 = вне альбомов), zero (true = 0,0; false = без координат)
GET    /geo/albums              # альбомы с фото без GPS (count) + without_album; те же фильтры, кроме album_id
GET    /geo/photos              # фото без GPS (query: folder, limit, offset + те же фильтры)
POST   /geo/assign              # привязать GPS к фото {"image_ids": [1,2,3], "latitude": 54.5, "longitude": 16.5} или folder / tag_ids / album_id / zero + фильтры (общие условия: _geo_missing_conditions)
POST   /geo/geocode             # геокодирование текстового адреса → координаты
                                # Body: {"query": "Минск, Лопатина 5"}
                                # Response: {lat, lon, display, source} (source: exact/dms/gmaps/nominatim/gemini)
                                # Chain: decimal → DMS → Google Maps URL → Nominatim (OSM) → Gemini AI fallback

# Face Detection & Recognition API (InsightFace)
POST   /faces/reindex           # индексация лиц (body: {skip_indexed: bool, batch_size: int})
GET    /faces/reindex/status    # статус индексации лиц
GET    /photo/{image_id}/faces  # все лица на фото
POST   /photo/{image_id}/faces/reindex  # переиндексировать лица на одном фото (синхронно)
                                # query: det_thresh=0.45 (ge=0.05), threshold=0.6, hd=false (1280px)
                                # удаляет все лица, заново детектирует, авто-назначает персоны
POST   /photo/{image_id}/faces/auto-assign  # автоматическое назначение лиц на основе сходства
POST   /search/face             # поиск похожих лиц по загруженному фото
POST   /search/face/by_id/{face_id}  # поиск похожих лиц по face_id из БД

# Person Management API
GET    /persons                 # список всех персон (with_stats: face_count, photo_count)
POST   /persons                 # создание персоны {"name": "John Doe", "description": "..."}
GET    /persons/{person_id}     # информация о персоне
DELETE /persons/{person_id}     # удаление персоны (faces становятся unassigned)
POST   /persons/{person_id}/merge/{target_person_id}  # объединение двух персон
GET    /persons/{person_id}/photos  # все фото с этой персоной
POST   /faces/{face_id}/assign  # назначить лицо персоне {"person_id": 123}
DELETE /faces/{face_id}/assign  # отменить назначение лица
POST   /persons/{person_id}/auto-assign  # автоматически назначить похожие лица персоне
POST   /persons/maintenance/recalculate-covers  # пересчитать обложки для всех персон

# Person Relations & Family Tree API
GET    /persons/{person_id}/relations     # все связи персоны (обе стороны)
POST   /persons/relations                # создать связь {person_id_from, person_id_to, relation_type: "parent"|"spouse"}
DELETE /persons/relations/{relation_id}  # удалить связь
GET    /persons/family-tree              # полное дерево: {persons: [...], relations: [...]}
                                         # persons включают birth_date, cover_face_id, face_count, photo_count

# Photo Metadata Update API (admin)
POST   /photo/{image_id}/update          # обновить метаданные фото (admin only)
                                         # Body: {photo_date?: "ISO", latitude?: float, longitude?: float}
                                         # null/"" очищает значение

# Admin API (indexing management)
POST   /reindex/stop             # остановить CLIP индексацию (текущий батч завершится)
POST   /faces/reindex/stop       # остановить индексацию лиц (текущий батч завершится)
POST   /admin/index-all          # запустить последовательную индексацию {models, include_faces, include_phash, shutdown_after}
GET    /admin/index-all/status   # статус очереди индексации + прогресс текущей подзадачи
POST   /admin/index-all/stop     # остановить очередь (текущая задача завершится, остальные отменяются)
POST   /admin/shutdown-flag      # установить флаг выключения PC
GET    /admin/shutdown-flag      # проверить флаг выключения + статус завершения
GET    /admin/cache/stats        # статистика кэша миниатюр (file_count, total_size, memory_cache)
POST   /admin/cache/clear        # очистить кэш миниатюр (диск + память)
POST   /admin/cache/warm         # прогреть кэш (query: heavy_only, sizes)
GET    /admin/cache/warm/status   # статус прогрева кэша
POST   /admin/cache/warm/stop    # остановить прогрев кэша
POST   /admin/clip-tag-assign    # найти фото по CLIP и присвоить тег (admin only)
                                # Body: {prompt, tag_id, model, threshold, top_k, formats, exclude_faces}
                                # Response: {tagged, skipped, total_matched, image_ids}

# AI Assistant API (Gemini)
POST   /ai/clip-prompt           # оптимизация запроса для CLIP через Gemini {query: str, model?: str}
                                # Response: {clip_prompt: str, original_query: str}
POST   /ai/assistant              # AI помощник для карты — natural language → structured filter commands
                                # Body: {message: str, conversation_history: [], current_state: {}}
                                # Response: {actions: [{type, ...}], message: str, conversation_history: [...]}
                                # Action types: set_bounds, set_persons, set_date_range, set_formats, clear_filters, text_search
POST   /ai/search-assistant       # AI помощник для поиска (index.html) — аналогично /ai/assistant
                                # Body: {message: str, conversation_history: [], current_state: {}}
                                # Response: {actions: [{type, ...}], message: str, conversation_history: [...]}
                                # Action types: set_bounds, set_persons, set_formats, set_date_range, clear_filters, text_search
POST   /ai/photo-chat            # AI Vision Q&A о конкретном фото (Gemini Vision)
                                # Body: {image_id: int, message: str, conversation_history: []}
                                # Response: {message: str, conversation_history: [...]}
                                # Контекст: изображение (1024px JPEG) + EXIF + GPS + дата + имена персон + теги
                                # 7 авто-режимов: описание, локация, координаты, OCR, перевод, резюме, свободный вопрос
GET    /ai/context               # контекст для клиентского AI (persons + tags)

# Timeline API (хронологическая лента)
GET    /timeline/photos           # хронологическая лента фото (от новых к старым)
                                # Query: limit=60, offset=0, date_from?, date_to?
                                # Response: {photos: [...], total, has_more, offset, limit}
                                # Fields per photo: image_id, file_name, file_format, photo_date, width, height, rotation, file_size
                                # Sort: photo_date DESC NULLS LAST, image_id DESC

# Tag API (теги фотографий)
GET    /tags                     # список всех тегов {tags: [{tag_id, name, color, is_system}]}
POST   /tags                     # создать тег {"name": "отпуск", "color": "#4fc3f7"} (system tags — admin only)
DELETE /tags/{tag_id}            # удалить тег (system tags — admin only, cascade photo_tag)
GET    /photo/{image_id}/tags    # теги фото [{tag_id, name, color, is_system}]
POST   /photo/{image_id}/tags    # добавить теги {"tag_ids": [1,2]} + auto sync is_hidden
DELETE /photo/{image_id}/tags    # убрать теги {"tag_ids": [1,2]} + auto sync is_hidden
POST   /photos/tags/bulk         # массовое добавление/удаление тегов
                                 # {"image_ids": [...], "tag_ids": [...], "mode": "add"|"remove"}
                                 # Optimized: single SQL queries instead of N×M

# Album API (фотоальбомы)
GET    /albums                    # список альбомов (query: search, hidden, limit, offset); скрытых нет, hidden=true - только они; + hidden_count
POST   /albums                    # создать альбом {"title", "description", "is_public"}
GET    /albums/{album_id}         # информация об альбоме (с photo_count)
PUT    /albums/{album_id}         # обновить альбом {title, description, cover_image_id, is_public, is_hidden}
DELETE /albums/{album_id}         # удалить альбом (cascade album_photos)
GET    /albums/{album_id}/photos  # фото в альбоме (query: limit, offset)
POST   /albums/{album_id}/photos  # добавить фото {"image_ids": [1,2,3]}
DELETE /albums/{album_id}/photos  # удалить фото {"image_ids": [1,2,3]}
POST   /albums/{album_id}/cover/{image_id}  # установить обложку альбома
GET    /photo/{image_id}/albums   # альбомы, содержащие фото

# RBAC — User & Permission Management API
GET    /admin/sections            # список всех API секций {sections: [...]}
GET    /admin/users               # список всех пользователей с правами {users: [...]}
PUT    /admin/users/{user_id}     # обновить пользователя {is_admin, display_name}
DELETE /admin/users/{user_id}     # удалить пользователя (cascade sessions, permissions)
GET    /admin/users/{user_id}/permissions  # права пользователя {permissions: [section_codes]}
PUT    /admin/users/{user_id}/permissions  # установить права (полная замена) {permissions: [...]}
GET    /auth/check-telegram/{telegram_id}  # проверить наличие telegram пользователя в БД (internal only)

# Book Library API (библиотека книг)
GET    /books/list                # список книг в mybooks/ {books: [{name, url, size_mb, chapters, split}]}
                                # split books (dirs with index.html) have url=/books/dir/index.html, chapters=N
                                # single HTML files: url=/books/filename.html
                                # deduplication: monolithic HTML hidden when split version exists (year matching)
```

**Изменения в API:**
- Все поиски и статистика работают с моделью, указанной в `CLIP_MODEL` (.env)
- `SearchResult.image_id` теперь `int` (было `str`)
- Face detection endpoints полностью реализованы (InsightFace buffalo_l)
- Ответы поиска включают `model` для отображения используемой модели
- Ответы текстового поиска включают `translated_query` если запрос был переведен
```

## Postman Collection

**File:** `Smart_Photo_Indexing_API.postman_collection.json`

**Import:** File → Import in Postman

**Contains:**
- All API endpoints with example requests
- Environment variable: `{{base_url}}` = `http://localhost:8000`
- Examples for all CLIP models (ViT-B/32, ViT-B/16, ViT-L/14, SigLIP)
- Reindex with model selection
- Duplicate detection and deletion

## Web UI

Available at `http://localhost:8000/` when API is running.

**Layout:** Adaptive horizontal toolbar — filters left, search center, actions right. Stacks vertically on narrow screens (<900px).

**Features:**
- Text search with optional auto-translation (ru -> en, toggle via checkbox)
- SigLIP supports Russian natively, translation is optional
- Adjustable confidence threshold (0-90%, default 20%) — the chance that a photo shows what was asked, same scale as the badge
- Bursts and copies are folded under their best photo ("+N" badge, click to unfold)
- Results count selector (10/20/50/100)
- Results sorted by relevance (best match top-left)
- **File type filters** — checkboxes for JPG, HEIC, PNG, NEF
- **Auto-translate EN** — checkbox to toggle query translation (default: on)
- **Select mode** — click "Select" to enable multi-selection
- **Delete to trash** — move selected files to TRASH_DIR (preserving folder structure)
- **GPS badge (🌐)** on thumbnails when coordinates exist
  - **Ctrl+Click** — copies GPS coordinates to clipboard (format: `lat, lon`); green toast confirmation
  - **Ctrl+Hover** — globe icon changes to clipboard icon (📋) while Ctrl is held
- **Tag dots** — colored text pills on thumbnails (via `tag_manager.js`)
- **Tag filter** — 3-state dropdown: include (✓), exclude (✗), off. User can create new tags inline
- Lightbox preview (click on photo) with GPS button to open map
  - **Ctrl+Click on GPS button** — copies coordinates instead of opening map
  - Tag pills in lightbox with add/remove (all users for user tags, admin for system tags)
- Format badge on each thumbnail
- **Navigation** — links between Search and Map pages
- **AI Assistant** — chat-based smart search via Gemini LLM
  - Button in toolbar opens modal chat window
  - Natural language → structured search commands (persons, formats, dates, geo, CLIP)
  - Multi-model RRF search: query goes through all loaded CLIP models with Reciprocal Rank Fusion
  - Example chips: "Закат на пляже", "Дети играют в парке", "Старинная архитектура"
  - Conversation history for follow-up queries

## Map UI

Available at `http://localhost:8000/map.html` when API is running.

**Features:**
- World map with photo clusters (Leaflet.js) and base layer switcher
  - Default: OpenStreetMap Standard
  - Optional: Topographic (OpenTopoMap), Satellite (Esri), Dark (CartoDB)
- **File type filters** — checkboxes for JPG, HEIC, PNG, NEF (instant apply on change)
  - PNG unchecked by default
  - Filters passed to results.html when opening clusters
- **Date filters** — From/To date pickers for filtering photos
- **Server-side clustering** — clusters adapt to zoom level
- **Click on cluster** — zoom in or open photos in new tab
- **Photos view** (results.html) — gallery with pagination
  - Search/date filters shown when pagination is needed or when filters are active
  - File type filters from map are preserved
- **Text search within area** — CLIP search limited to geographic bounds
- Lightbox preview on results page with file path and image ID in status bar
- **Fullscreen mode** — button in toolbar to hide UI and maximize map
  - Native Fullscreen API on desktop/Android
  - CSS fallback on iOS (hides toolbar, maximizes map)
- **AI Assistant** — chat-based map filter assistant via Gemini LLM
  - Button in toolbar opens modal chat window
  - Natural language → structured filter commands (bounds, persons, dates, formats, text search)
  - Gemini geocodes place names to GPS bounds (e.g. "Камбоджа" → lat/lon bounding box)
  - CLIP text search via `/ai/clip-prompt` optimization
  - Person mode support: AND (all together) / OR (any of)
  - Conversation history for follow-up queries
  - Example chips: "Покажи Ивана в Камбодже", "Фото за лето 2024", "Только RAW"
- **Tag filter** — 3-state dropdown (include/exclude) synced with map clusters and results page
  - Tag filter state passed to results.html via URL params
  - Admin sees hidden photos (include_hidden) on map
- **CLIP text search in clusters** — optimized English prompt sent to API, original query displayed in UI
  - Cached CLIP image IDs passed between map → results.html for performance
  - Person mode (and/or) propagated to results page
- **Ctrl+Drag cluster D&D (admin)** — hold Ctrl to enable cluster marker dragging; drop to reassign all cluster photos' GPS coordinates
  - Blue glow + grab cursor on markers when Ctrl is held
  - Paginated fetch (limit=1000 loop) to handle large clusters
  - Clusters reload automatically after reassignment

## Geo Assignment UI

Available at `http://localhost:8000/geo_assign.html` when API is running.

**Purpose:** Simplified bulk GPS coordinate assignment to photos without leaving the browser.

**Layout:** 4-part grid:
- **Top toolbar** — navigation, select mode toggle, assign button, stats
- **Top-left panel** — list of folders with photos without GPS
- **Top-right panel** — interactive map with marker placement
- **Bottom panel** — photo thumbnails grid

**Features:**
- **Folder list** — shows only folders containing photos without GPS coordinates
  - Click folder to load its photos in the bottom grid
  - Folder count shows number of unassigned photos
  - Folders auto-hide when all photos are assigned
- **Map marker** — click anywhere to place/move marker (draggable)
  - Coordinates displayed in the info bar below map
  - Layer switcher: OpenStreetMap / Satellite
- **Photo selection** — two modes:
  - Default: assign coordinates to all photos in selected folder
  - Select mode: click "Выбрать фото" to enable multi-selection
- **Assign coordinates** — applies selected map point to chosen photos
  - If no photos are selected, assigns to all photos in the selected folder (regardless of UI pagination)
  - Photos disappear from grid after assignment
  - Stats update automatically

**Workflow:**
1. Select a folder from the left panel
2. Click on map to place marker at desired location
3. Either assign to all folder photos, or enable select mode and pick specific ones
4. Click "Привязать координаты" button

## Admin UI

Available at `http://localhost:8000/admin.html` when API is running.

**Purpose:** Centralized dashboard for managing all indexing tasks (CLIP, Faces, pHash).

**Features:**
- **DB Stats bar** — live counts: total photos, per-model CLIP counts, faces, pHash
- **Index All** — sequential queue: CLIP models -> Faces -> pHash
  - Checkboxes to select models and task types
  - Queue visualization: completed/current/pending tasks
  - Option to shutdown PC after completion
- **Individual indexer controls** — separate Start/Stop for each:
  - CLIP (with model selector dropdown)
  - Face detection
  - pHash computation
- **Progress bars** — same visual style as index.html (red CLIP, purple Faces, yellow pHash)
- **Quick links** — GPS Assignment, Search, Map
- **Polling** — status updates every 2 seconds, stats every 30 seconds

**Admin API Endpoints:**
```
POST   /reindex/stop             # stop CLIP indexing (current batch completes)
POST   /faces/reindex/stop       # stop face indexing (current batch completes)
POST   /admin/index-all          # start sequential indexing queue
                                 # body: {models: ["SigLIP"], include_faces: true, include_phash: true, shutdown_after: false}
GET    /admin/index-all/status   # queue status + sub-task progress
POST   /admin/index-all/stop     # stop queue (current task completes, remaining cancelled)
POST   /admin/shutdown-flag      # set shutdown flag
GET    /admin/shutdown-flag      # check shutdown flag + indexing completion status
GET    /admin/cache/stats        # thumbnail cache stats (file_count, total_size)
POST   /admin/cache/clear        # clear thumbnail cache
POST   /admin/cache/warm         # warm cache (query: heavy_only, sizes)
GET    /admin/cache/warm/status   # warm cache progress
POST   /admin/cache/warm/stop    # stop cache warm
```

## Config (.env)

```env
# PostgreSQL
POSTGRES_USER=dev
POSTGRES_PASSWORD=<REDACTED>
POSTGRES_DB=smart_photo_index
DATABASE_URL=postgresql://dev:<REDACTED>@localhost:5432/smart_photo_index

# Photos path (use / not \ on Windows)
PHOTOS_HOST_PATH=H:/PHOTO

# Model
CLIP_MODEL=SigLIP      # or ViT-B/32, ViT-B/16, ViT-L/14
CLIP_DEVICE=cuda        # or cpu

# API
API_HOST=0.0.0.0
API_PORT=8000

# Logging
LOG_LEVEL=INFO
LOG_FILE=/logs/indexer.log
LOGS_HOST_PATH=./logs

# Trash (deleted files moved here, preserving folder structure)
TRASH_DIR=/photos/.trash

# Telegram bot (optional)
TELEGRAM_BOT_TOKEN=your_token
TELEGRAM_ALLOWED_USERS=123456789

# Gemini AI Assistant (optional)
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash    # deployment may override this in .env
```

## Models

| Model | HuggingFace ID | Dim | Quality | Speed | Multilingual |
|-------|---------------|-----|---------|-------|--------------|
| **Mistral** | `mistralai/Mistral-Multimodal-Embed-1B` (pinned revision) | 1024 | Best, searched alone | ~10-20 img/s, CPU decoding is the limit | Yes |
| SigLIP so400m | `google/siglip-so400m-patch14-384` | 1152 | Great | ~3.5 img/s | Yes |
| ViT-B/32 | `openai/clip-vit-base-patch32` | 512 | Good | ~15 img/s | No |
| ViT-B/16 | `openai/clip-vit-base-patch16` | 512 | Better | ~10 img/s | No |
| ViT-L/14 | `openai/clip-vit-large-patch14` | 768 | Great | ~5 img/s | No |

**Common recommended model:** SigLIP so400m. Runtime/deployment choice is controlled by `.env` (`CLIP_MODEL`); code fallback in `settings.py` is `ViT-L/14`. Requires `sentencepiece` and `protobuf` packages.
Uses explicit `SiglipTokenizer` + `AutoImageProcessor` + `SiglipProcessor` (AutoProcessor broken in transformers 5.0).

## Dependencies (requirements.txt)

```
# Database
psycopg2-binary, sqlalchemy, pgvector

# Image processing
Pillow, opencv-python-headless, pillow-heif, rawpy

# Model
transformers, sentencepiece, protobuf

# Utilities
numpy, tqdm, pydantic, pydantic-settings, python-dotenv, watchdog

# Translation
deep-translator (Google Translate, optional)

# API
fastapi, uvicorn, python-multipart, httpx

# Telegram bot
python-telegram-bot

# Logging
loguru
```

**Note:** PyTorch is included in the Docker base image, not in requirements.txt.

## Indexing Architecture

Индексация запускается скриптом `fast_reindex.py` с Windows хоста, который отправляет список файлов в API.

**Скрипт:** [scripts/fast_reindex.py](scripts/fast_reindex.py)
- Использует NTFS USN Journal для мгновенного обнаружения изменений (~0 сек)
- Проверяет `/files/unindexed` API для файлов без эмбеддингов
- Отправляет gzip-сжатый список файлов в `POST /reindex/files`
- Сохраняет checkpoint в БД (таблица `scan_checkpoint`)

**API:** [api/main.py](api/main.py)
- `POST /reindex/files` — принимает список файлов и запускает индексацию на GPU
- `GET /files/unindexed?model=X` — возвращает файлы без эмбеддингов для модели
- `GET/POST /scan/checkpoint` — управление USN checkpoint

**Indexer Service:** [services/indexer.py](services/indexer.py)
- **Multi-model support:** сохраняет эмбеддинги в колонку для указанной модели
- **Upsert logic:** if record exists (by file_path) — UPDATE; otherwise INSERT
- **Batch processing:** 16 изображений на GPU за раз

**CLIPEmbedder:** [services/clip_embedder.py](services/clip_embedder.py)
- Поддерживает 4 модели: ViT-B/32, ViT-B/16, ViT-L/14, SigLIP
- Выбор модели через `.env` → `CLIP_MODEL` (default: SigLIP)
- `get_embedding_column()` возвращает имя колонки БД для текущей модели
- Маппинг: `CLIP_MODEL_COLUMNS` в [models/data_models.py](models/data_models.py)

**DuplicateFinder:** [services/duplicate_finder.py](services/duplicate_finder.py)
- Использует HNSW индекс для поиска дубликатов (K-NN вместо brute-force)
- Работает с текущей моделью (передается CLIPEmbedder instance)
- Threshold по умолчанию: 0.98 (98% сходство)
- `save_report()` сохраняет отчет в текстовый файл
- `delete_from_report()` удаляет дубликаты на основе отчета (с dry_run режимом)

**Database Changes:**
- `PhotoIndexRepository.add_photo()` возвращает `image_id` (int) вместо UUID
- `get_unindexed_photos()` принимает параметр `embedding_column` для фильтрации по модели
- Удален `FaceRepository` и все функции работы с лицами

**Web UI Changes:** [api/static/index.html](api/static/index.html)
- Добавлен переключатель размера плиток (XL/L/M/S) в Windows-стиле
- Фиксированные размеры плиток: 300px/200px/150px/100px
- Автоматическая grid-сетка вместо адаптивных колонок
- Отображение используемой модели и переведенного запроса в результатах поиска
- Статистика показывает проиндексировано для текущей модели

## Telegram bot (telegram_bot.py)

**Default model:** ViT-L/14 (can be changed via `/model` command)

**Features:**
- Text search with optional auto-translation (ru -> en)
- Image search (upload photo to find similar)
- **Model selection menu** — `/model` command shows inline keyboard with available models:
  - ViT-L/14 (default, 768 dim, best quality)
  - SigLIP so400m (1152 dim, multilingual)
  - ViT-B/32 (512 dim, fastest)
  - ViT-B/16 (512 dim, medium)
- Selected model is saved per user session
- Format filter: `BOT_FORMATS` env variable (default: jpg,jpeg,heic,heif,nef)
- Sends full-size images (not thumbnails)
- Shows current model in search messages
- **Photo map** — `/map` command returns link to map via cloudflared tunnel
- **Book library** — `/books` command returns link to library via cloudflared tunnel
- **User whitelist** — `TELEGRAM_ALLOWED_USERS` env variable limits access

**Commands:**
- `/start` — bot info and current model
- `/model` — open model selection menu
- `/map` — link to photo map (via cloudflared tunnel)
- `/books` — link to book library (via cloudflared tunnel)

**Cloudflared Integration:**
- Bot waits for cloudflared tunnel URL on startup (`scripts/start_bot.sh`)
- Gets tunnel URL from cloudflared metrics endpoint
- `/map` command returns public trycloudflare.com URL

**Usage:**
```bash
# Set environment variables
BOT_TOKEN=your_telegram_bot_token
TELEGRAM_ALLOWED_USERS=123456789,987654321  # comma-separated user IDs
API_URL=http://api:8000
TOP_K=3
BOT_FORMATS=jpg,jpeg,heic,heif,nef

# Run bot (starts cloudflared automatically)
docker-compose up -d cloudflared bot
```

**Model selection UI:**
Interactive inline keyboard with checkmarks showing current model:
```
✅ ViT-L/14
   SigLIP
   ViT-B/32
   ViT-B/16
```

Click any model to switch, selection persists for user session.

## Common Tasks

### Rebuild & restart API
```bash
docker-compose build --no-cache api
docker-compose up -d api
```

### Run indexing (from Windows host)
```bash
# Incremental (uses USN Journal)
python scripts/fast_reindex.py --model SigLIP

# Full scan
python scripts/fast_reindex.py --model SigLIP --full-scan
```

### View logs
```bash
docker logs smart_photo_api -f
# Detailed logs: logs\indexer.log
```

### Recreate database
```bash
psql -U dev -c "DROP DATABASE smart_photo_index;"
psql -U dev -c "CREATE DATABASE smart_photo_index;"
psql -U dev -d smart_photo_index -f sql/init_db.sql
```

### Migrate to multi-model schema
```bash
# 1. Add new columns and migrate data
psql -U dev -d smart_photo_index -f sql/migrate_multi_model.sql

# 2. Cleanup legacy columns (after verification)
psql -U dev -d smart_photo_index -f sql/cleanup_legacy_columns.sql

# 3. Reindex with new model
python scripts/fast_reindex.py --model ViT-L/14 --full-scan
```

### Test GPU in container
```bash
docker run --rm --gpus all pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime \
  python -c "import torch; print(torch.cuda.is_available())"
```

## Known Issues

1. **Windows TDR timeout** — reduce BATCH_SIZE_CLIP to 16 if GPU resets
2. **RAW processing is slow** — rawpy decodes on CPU
3. **Windows paths** — use `/` instead of `\` in PHOTOS_HOST_PATH
4. **SigLIP cache** — stored in `/root/.cache/huggingface` (Docker volume)
5. **transformers 5.0** — AutoProcessor/AutoTokenizer broken for SigLIP, must use explicit SiglipTokenizer

## Recent Changes (January 2026)

### Database Schema Refactoring
- **Multi-model support:** каждая CLIP модель теперь хранится в отдельной колонке с правильной размерностью
- **Удален UUID:** `image_id` теперь SERIAL PRIMARY KEY (автоинкремент integer)
- **Удалены legacy колонки:** `clip_embedding`, `clip_model`, `indexed`, `indexed_at`, `meta_data`
- **Face detection:** функционал распознавания лиц СОХРАНЕН (face_embedder, FaceIndexingService, person_service)
- **Новая логика индексации:** проверка `WHERE <embedding_column> IS NOT NULL` вместо `indexed=1`

### Code Changes
- **API:** все endpoints обновлены для работы с мульти-модельной схемой
  - `/stats` показывает статистику по каждой модели
  - Ответы поиска включают `model` и `translated_query` (если применимо)
  - `SearchResult.image_id` теперь `int` вместо `str`
  - Face detection endpoints сохранены и работают (lazy initialization)
- **Indexer:** `get_indexed_paths()` фильтрует по текущей модели
- **DuplicateFinder:** принимает `CLIPEmbedder` для определения используемой модели
- **Database:** `add_photo()` возвращает `int` вместо UUID string
- **Web UI:** добавлен переключатель размера плиток, отображение модели в результатах
- **Telegram Bot:** фильтр форматов, отправка полноразмерных изображений

### Migration Scripts
- `sql/migrate_multi_model.sql` — создание новых колонок и миграция данных
- `sql/cleanup_legacy_columns.sql` — удаление устаревших колонок
- `util/cleanup_orphaned.py` — удаление записей для несуществующих файлов (обновлен)
- `scripts/find_duplicates.py` — поиск дубликатов с поддержкой выбора модели

### Photo Map Feature
- **map.html:** интерактивная карта с кластерами фотографий (Leaflet + CartoDB Dark tiles)
  - Кластеры группируют фото по геолокации
  - Клик по кластеру → открывает results.html с фотографиями в этой области
  - Hover → popup с количеством фото
  - Фильтр по дате (от/до)
- **results.html:** просмотр фотографий кластера
  - Поддержка текстового поиска внутри географической области
  - Пагинация, lightbox просмотр
- **Map API endpoints:** `/map/stats`, `/map/clusters`, `/map/photos`, `/map/search`

### EXIF Data Population
- **populate_exif_data.py:** скрипт для извлечения EXIF из всех фото в БД
  - Использует `exifread` для надежного извлечения GPS и даты
  - Поддержка HEIC/HEIF через pillow-heif
  - Обработка батчами с ID-based pagination (исправлен баг с OFFSET)
  - Запуск: `docker exec smart_photo_api python /app/scripts/populate_exif_data.py`
- **image_processor.py:** исправлена функция `extract_exif()` — возвращает `None` вместо `{}` для файлов без EXIF
- **Indexer:** теперь извлекает EXIF при индексации новых файлов

### Cloudflared Tunnel Integration
- **docker-compose.yml:** добавлен сервис `cloudflared` для публичного доступа к API
  - Quick tunnel через trycloudflare.com (без регистрации)
  - Автоматический запуск после healthy API
  - Метрики на порту 2000 для получения URL туннеля
- **scripts/start_bot.sh:** скрипт запуска бота с ожиданием URL туннеля
  - Получает URL из cloudflared metrics endpoint
  - Передает URL через `TUNNEL_URL` env variable
- **telegram_bot.py:** команда `/map` возвращает ссылку на карту через туннель
  - Работает только для пользователей из whitelist
  - Показывает статистику (фото с GPS / всего)
- **map.html:** добавлена кнопка fullscreen для мобильных устройств
  - Native Fullscreen API на desktop/Android
  - CSS fallback на iOS (скрывает toolbar)

## Recent Changes (February 2026)

### Orphaned Records Cleanup (Feb 5, 2026)
- **fast_reindex.py автоматически удаляет записи для удаленных файлов**
  - USN Journal детектит удаленные файлы мгновенно
  - Автоматическая отправка deleted файлов в `/cleanup/orphaned`
  - Записи удаляются из БД сразу после детекции
- **Новый endpoint `/cleanup/orphaned`** — удаление orphaned записей
  - Fast mode: принимает gzip-сжатый список путей (используется fast_reindex.py)
  - Slow mode: проверяет все файлы через Docker volume (медленно)
  - Опциональный флаг `--cleanup` для полной проверки всех файлов
- **Оптимизация cleanup** — проверка существования на Windows хосте
  - Список файлов получается через `/files/index`
  - Проверка Path.exists() на локальной FS (быстро)
  - Отправка только missing файлов в API для удаления
  - Использует gzip сжатие как `/reindex/files`

### GPU Memory Optimization (Feb 5, 2026)
- **Problem:** IndexingService создавал новую копию CLIP модели вместо переиспользования из API
  - API: 3.27 GB (SigLIP)
  - Indexing: 6.54 GB (новая копия SigLIP)
  - **Итого:** ~10 GB при 8 GB доступных → GPU переполнение → падение скорости с 4-15 img/s до 0.1 img/s
- **Solution:** Переиспользование моделей через параметры конструкторов
  - `IndexingService(clip_embedder=...)` — принимает готовый embedder из API
  - `FaceIndexingService(face_embedder=...)` — принимает готовый face embedder
  - `api/main.py` — передает глобальные embedders в сервисы индексации
  - Добавлено логирование: "Переиспользую загруженную модель" / "Создаю новую модель"
- **Result:** Индексация использует только одну копию модели, GPU память в норме, скорость восстановлена

### Map Format Filters
- **map.html:** добавлены фильтры по типам файлов (JPG, HEIC, PNG, NEF)
  - Мгновенное применение при изменении чекбокса
  - PNG по умолчанию не выбран
  - Фильтры передаются в results.html при открытии кластера
- **results.html:** поддержка фильтров из URL параметра `formats`
- **API endpoints:** `/map/clusters` и `/map/photos` поддерживают параметр `formats`

### RAW/NEF Dimension Fixes
- **image_processor.py:** `get_image_dimensions()` теперь корректно возвращает размеры RAW файлов
  - Использует `rawpy` вместо PIL (PIL читает только встроенный thumbnail)
  - Учитывает `raw.sizes.flip` для 90° поворотов
- **face_embedder.py:** добавлена поддержка RAW файлов через `rawpy.postprocess()`
  - rawpy автоматически применяет поворот через `flip` — дополнительная EXIF ротация не нужна
- **api/main.py:** упрощена логика для face bbox
  - БД хранит повёрнутые размеры, API возвращает их напрямую
- **scripts/fix_nef_dimensions.py:** скрипт для исправления размеров NEF в БД
- **util/fix_photo_dimensions_report.py:** скрипт для исправления ориентации по EXIF

### Lightbox Improvements (Feb 6-7, 2026)
- **Face count display fix** ([index.html](api/static/index.html), [results.html](api/static/results.html)):
  - Исправлено отображение количества лиц в статусной строке lightbox
  - Формат: `Лица: X/Y` где X = распознанные (assigned), Y = всего лиц
  - Функция `loadFaceCount()` теперь загружает данные о лицах для корректного подсчета
  - Данные загружаются сразу при открытии фото, без необходимости нажимать кнопку показа лиц
- **results.html:** в статусной строке lightbox отображаются:
  - image_id
  - Путь к файлу (сокращённый)
  - Количество лиц (распознанные/всего)

### Map UI Improvements (Feb 7, 2026)
- **Cluster popup improvements** ([map.html](api/static/map.html)):
  - Убран бесполезный попап с координатами (координаты видны по положению кластера)
  - Новый попап показывает миниатюры первых 10 фотографий из кластера
  - Задержка показа 0.5 сек — попап не мешает при простом проведении мыши
  - Таймер отменяется при уходе мыши, предотвращая лишние запросы к API
  - Grid-сетка 5×2 с квадратными миниатюрами (aspect-ratio 1:1)
  - Состояния: "Загрузка превью..." → миниатюры или "Ошибка загрузки"
- **Убран loading popup при скролле карты:**
  - Моргающий попап "Загрузка кластеров..." отключён
  - Функция `showLoading()` теперь пустышка
  - Кластеры загружаются тихо в фоне без визуального отвлечения

### Geo Assignment UI Enhancements (Feb 7, 2026)
- **Delete functionality** ([geo_assign.html](api/static/geo_assign.html)):
  - Кнопка удаления выбранных фото (перемещение в корзину)
  - Диалог подтверждения удаления с escape-клавишей
  - Автоматическое обновление статистики и списка папок после удаления
  - Интеграция с API `/photos/delete` endpoint
- **Photo info header:**
  - Grid layout header: left (название + счетчик) / center (детали фото) / right (резерв)
  - При клике на фото показывается: image_id, размер файла, полный путь
  - Форматирование размера файла (B/KB/MB/GB)
  - Центральная секция появляется только при выборе фото
- **UX improvements:**
  - Фото исчезают из grid сразу после назначения координат или удаления
  - Папки автоматически скрываются когда все фото обработаны
  - Счётчик фото обновляется в реальном времени

### Person Service Fix (Feb 7, 2026)
- **PersonService.auto_assign_similar_faces** ([person_service.py](services/person_service.py)):
  - Исправлен pgvector query с bind parameters
  - Использование f-string для embedding interpolation вместо `:embedding` parameter
  - Решена проблема с SQL execution и vector type casting
  - Query теперь работает корректно с pgvector extension

### Face Export Script (Feb 7, 2026)
- **export_person_faces.py** ([scripts/export_person_faces.py](scripts/export_person_faces.py)):
  - Новый скрипт для экспорта лиц в отдельные папки по персонам
  - Создание 720p thumbnails с cropped face regions (margin 30%)
  - Поддержка всех форматов: JPEG, PNG, HEIC, RAW (через rawpy)
  - Применение EXIF orientation correction для правильного отображения
  - Progress bar с tqdm для отслеживания прогресса
  - Опция skip_existing для пропуска уже экспортированных файлов
  - Полезно для создания training datasets для face recognition
  - Запуск: `docker exec smart_photo_api python /app/scripts/export_person_faces.py --person-id 1 --output-dir /reports/faces`

### Person Filter on Map & Search (Feb 7, 2026)
- **PersonSelector component** ([person_selector.js](api/static/person_selector.js)):
  - Reusable JS class for selecting persons (face filter)
  - Dropdown with face thumbnails via `/faces/{face_id}/thumb`, text search, multi-select
  - Methods: `togglePerson()`, `removePerson()`, `clearSelection()`, `getSelectedIds()`
  - Loads persons from `/persons?limit=500`, filters those with `face_count > 0`
- **Face thumbnail endpoint** (`/faces/{face_id}/thumb`):
  - Crops face from photo using bbox with 20% padding
  - Scales bbox for fast_mode dimension mismatch (RAW embedded JPEG vs original)
- **Person filter API** — `person_ids` param added to:
  - `TextSearchRequest` — AND logic via `HAVING COUNT(DISTINCT person_id) = N`
  - `MapClusterRequest` — OR logic via subquery `SELECT image_id FROM faces WHERE person_id IN (...)`
  - `/map/photos` — OR logic via query param (comma-separated)
- **Map page** ([map.html](api/static/map.html)):
  - Person selector button in toolbar
  - Floating person chips on map with face avatars and close buttons
  - Map wrapped in `.map-wrapper` (position: relative) for correct chip positioning
  - Person chips hidden in fullscreen mode
- **Search page** ([index.html](api/static/index.html)):
  - Person selector in controls row
  - Selected persons shown as text tags with close buttons
- **Results page** ([results.html](api/static/results.html)):
  - `person_ids` passed from URL params to `/map/photos` API
- **Cover face fallback** ([person_service.py](services/person_service.py)):
  - `list_persons()` uses `COALESCE(cover_face_id, best_face_subquery)` — falls back to face with highest `det_score` when `cover_face_id` is NULL

### Instant Filters & iPad Layout (Feb 7, 2026)
- **Removed "Применить"/"Сбросить" buttons** from map.html and results.html
  - All filters (formats, dates, persons) now apply instantly on change
  - Date inputs trigger `loadClusters()`/`loadPhotos()` via `change` event
- **results.html iPad optimization:**
  - Compact toolbar: smaller padding (8px), gaps (8px), font sizes (12-13px)
  - Fixed date input width (130px), search box max-width 300px
  - Info panel pushed right with `margin-left: auto`
  - Filters panel always visible (search within area always useful)
  - Responsive breakpoints: tablet (1100px), phone (600px)
- **Mobile UI visual improvement:** translucent panels for mobile drawers and the selection bar (cosmetic enhancement)
- **map.html layout fix:**
  - Map wrapped in `.map-wrapper` with `position: relative; flex: 1`
  - Person chips positioned relative to map area, not viewport
  - Fullscreen CSS targets `.map-wrapper` instead of `#map`

### Geo Assignment Thumbnail Improvements (Feb 7, 2026)
- **Sorting by date** ([api/main.py](api/main.py)):
  - Photos now sorted by `photo_date` ascending (oldest first) with `nullslast()`
  - Changed from filename alphabetical sorting to chronological order
  - Makes it easier to assign GPS to photos taken in sequence
- **Larger thumbnails** ([geo_assign.html](api/static/geo_assign.html)):
  - Increased thumbnail size from 120px to 150px
  - Better visibility of photo details for GPS assignment workflow
- **Photo date display:**
  - Added date column to photo info header (ID | Дата | Размер | Путь)
  - Shows photo capture date/time in format: DD.MM.YYYY HH:MM
  - Date stored in `data-date` attribute and displayed on thumbnail click
  - Added `formatPhotoDate()` helper function for ISO date formatting
- **API enhancement:**
  - `/geo/photos` endpoint now returns `file_size` and `photo_date` fields

### pHash Duplicate Detection (Feb 8, 2026)
- **Perceptual hash (pHash)** — pixel-level duplicate detection (vs CLIP semantic similarity)
  - CLIP at 0.99 threshold matches semantically similar but different photos
  - pHash matches only true duplicates: copies, resizes, re-encodings
  - 256-bit DCT hash via `imagehash` library (hash_size=16), stored as 64-char hex in `phash VARCHAR(64)`
- **New service** ([phash_service.py](services/phash_service.py)):
  - `PHashService.reindex()` — compute pHash for all photos, per-file commit, stop_flag support
  - `PHashService.find_duplicates(threshold, limit, path_filter, same_format_only)` — in-memory vectorized comparison
  - `same_format_only=True` (default): only match within same format group (jpg/jpeg, heic/heif, raw)
  - Loads all hashes as 4 x `np.uint64` chunks, XOR + popcount via byte lookup table
  - Union-Find grouping for transitive duplicates, ~5-10 seconds for 82K photos
- **API endpoints:**
  - `POST /duplicates/phash` — find duplicates, save report, return groups (`all_types: false` by default)
  - `DELETE /duplicates/phash` — find & delete pHash duplicates (move to `.photo_duplicates` dir)
  - `POST /phash/reindex` — background task to compute pHash in Docker
  - `GET /phash/reindex/status` — progress from DB (computed, pending, speed, ETA)
  - `POST /phash/reindex/stop` — stop background reindex (progress saved)
  - `GET /phash/pending` + `POST /phash/update` — for host-side computation
- **Host-side script** ([compute_phash.py](scripts/compute_phash.py)):
  - Computes pHash on Windows host (bypasses Docker volume I/O), ~10 img/s on i9-9900K
  - ThreadPoolExecutor, sends results incrementally every `send_batch` files (no waiting for full batch)
  - Marks failed files with `phash=''` to avoid infinite retry loop
- **Test & restore scripts:**
  - [test_phash256.py](scripts/test_phash256.py) — test 256-bit hashes on old report files before full reindex
  - [restore_false_duplicates.py](scripts/restore_false_duplicates.py) — restore falsely deleted files from `.photo_duplicates`
- **UI progress bar** ([index.html](api/static/index.html)):
  - Yellow progress bar for pHash indexing (like red CLIP / purple faces)
  - Shows computed/total, percent, pending, speed (img/s), ETA
  - Polls `/phash/reindex/status` every 2 seconds
- **DB changes:**
  - `phash VARCHAR(64)` column on `photo_index` + btree index
  - Migration: [migrate_add_phash.sql](sql/migrate_add_phash.sql) — uses DO block (avoids PG UNION type warning)
  - Failed files stored as `phash=''` (excluded from duplicate search)
- **Duplicate finder optimization** ([duplicate_finder.py](services/duplicate_finder.py)):
  - Adaptive ef_search: 40 for threshold>=0.95, 80 otherwise
  - Batch size 500→2000, added timing/ETA logging
  - Removed unused `distance` from SELECT

### Admin UI (Feb 9, 2026)
- **New page** ([admin.html](api/static/admin.html)):
  - Centralized dashboard for indexing management
  - DB stats bar: total photos, per-model CLIP counts, faces, pHash
  - "Index All" sequential queue: CLIP models -> Faces -> pHash with queue visualization
  - Individual Start/Stop controls for CLIP (with model selector), Faces, pHash
  - Progress bars with shimmer animation (same style as index.html)
  - Shutdown PC option after indexing completes
  - Quick links to GPS Assignment, Search, Map
  - 2-second polling for progress, 30-second polling for stats
- **Stop endpoints:**
  - `POST /reindex/stop` — graceful CLIP stop (added `request_stop()` to IndexingService)
  - `POST /faces/reindex/stop` — graceful face stop (added `request_stop()` to FaceIndexingService)
  - Both stop after current batch completes, progress is saved
- **Index All queue:**
  - `POST /admin/index-all` — sequential execution of CLIP, faces, pHash
  - `GET /admin/index-all/status` — queue state + sub-task progress
  - `POST /admin/index-all/stop` — stops current task + cancels remaining
- **Shutdown flag:** `POST/GET /admin/shutdown-flag` for host-side shutdown polling
- **Stats endpoint enhanced:** `/stats` now includes `total_faces` and `phash_count`
- **Navigation:** Admin link (gear icon) added to all pages (index, map, results, geo_assign)

### Thumbnail Disk Cache (Feb 9, 2026)
- **Disk cache for thumbnails** — generated thumbnails cached to `/.thumb_cache/`
  - Cache key: `{image_id}_{size}.jpg` — unique per image and requested size
  - Cache stored on host-mapped folder (like trash/duplicates), not in Docker volume
  - Docker: `${PHOTOS_HOST_PATH}/../.thumb_cache:/.thumb_cache`
  - Cache validation: if source file modified after cache, thumbnail regenerated
  - First request: generates + saves to disk (X-Cache: MISS)
  - Subsequent requests: served directly via `FileResponse` (X-Cache: HIT, ~10x faster)
  - Fallback: if cache write fails, serves from memory as before
- **Cache warm (pre-generate)**:
  - `POST /admin/cache/warm?heavy_only=true&sizes=200,400` — background task
  - `heavy_only=true`: only RAW + HEIC formats (slow to decode)
  - `GET /admin/cache/warm/status` — progress (processed, cached, skipped, speed, ETA)
  - `POST /admin/cache/warm/stop` — graceful stop
  - Heavy formats: nef, cr2, arw, dng, raf, orf, rw2, heic, heif
- **Cache management endpoints:**
  - `GET /admin/cache/stats` — file count, total size (human-readable)
  - `POST /admin/cache/clear` — delete all cached thumbnails
- **Admin UI:** Thumbnail Cache card with stats, Warm/Stop/Clear buttons, progress bar
- **Config:** `THUMB_CACHE_DIR` env var (default: `/.thumb_cache`)

### Album Feature (Feb 11, 2026)
- **New feature: photo albums** — organize photos into named collections
- **Database:** 3 new tables: `app_user`, `album`, `album_photo` (many-to-many)
  - Migration: [migrate_add_albums.sql](sql/migrate_add_albums.sql)
  - ORM models: `AppUser`, `Album`, `AlbumPhoto` in [data_models.py](models/data_models.py)
- **Service:** [album_service.py](services/album_service.py) — `AlbumService` + `AlbumRepository`
  - CRUD for albums, add/remove photos, auto-cover selection
  - Initialized on API startup, uses session factory
- **API endpoints:** full CRUD for albums + photo management (see Album API section above)
- **UI pages:**
  - [albums.html](api/static/albums.html) — album list with grid cards, search, create/edit/delete
  - [album_detail.html](api/static/album_detail.html) — album viewer with photo grid, select mode, lightbox
  - [album_picker.js](api/static/album_picker.js) — reusable modal for adding photos to albums from any page
    - `AlbumPicker` class with `open(imageIds)`, `close()`, `destroy()`
    - Used from search results and album detail pages
- **Navigation:** Albums link added to all page toolbars

### Thumbnail Performance Optimization (Feb 11, 2026)
- **Problem:** Opening a cluster with 100+ cached thumbnails took 1.5+ seconds
  - Root cause: `async def` endpoints blocked the asyncio event loop
  - All blocking I/O (`os.path.exists`, `FileResponse`, `load_image_any_format`) ran sequentially
  - Even cache HITs waited for any cache MISS to complete
- **Fix 1: `async def` → `def`** for image-serving endpoints
  - `/image/{image_id}/thumb`, `/image/{image_id}/full`, `/faces/{face_id}/thumb`
  - FastAPI runs `def` endpoints in threadpool (40 parallel threads vs 1 event loop)
  - Result: 1.5s → 300ms per thumbnail
- **Fix 2: In-memory LRU cache** (`ThumbnailMemoryCache` class)
  - 3-tier caching: **MEM** (Python dict) → **DISK** (bind mount) → **MISS** (generate)
  - Thread-safe `OrderedDict` with LRU eviction, 150 MB limit (~5000 thumbnails)
  - `X-Cache` header: `MEM` / `DISK` / `MISS` for debugging
  - Memory cache stats exposed in `/admin/cache/stats` response
  - Clear cache also clears memory cache
  - First cluster view: ~300ms/thumb (DISK). Repeat view: <1ms/thumb (MEM)
- **Removed:** `FileResponse` import — all responses now use `Response(content=bytes)`

### AI Assistant — Gemini Smart Search (Feb 17, 2026)
- **Gemini LLM integration** — natural language photo search via structured commands
  - User describes what they want in free text (e.g. "найди Ивана в Камбодже" or "закат на пляже")
  - Gemini interprets query and returns JSON with structured actions
  - Actions executed client-side: set_bounds, set_persons, set_date_range, set_formats, clear_filters, text_search
  - No `eval()` — only whitelisted action types applied via JSON interpretation
  - Conversation history maintained for follow-up queries
  - Retry logic (3 attempts with backoff) for Gemini API rate limits
  - Truncated JSON repair for partial Gemini responses
- **3 new API endpoints:**
  - `POST /ai/clip-prompt` — optimize user query for CLIP visual search via Gemini
    - Input: `{query: str, model?: str}`, Output: `{clip_prompt: str, original_query: str}`
    - Reusable by both map and search assistants
  - `POST /ai/assistant` — map page AI assistant (interprets NL → filter actions)
    - Input: `{message: str, conversation_history: [], current_state: {}}`
    - Output: `{actions: [...], message: str, conversation_history: [...]}`
    - Geocodes place names to GPS bounds, matches person names to DB
  - `POST /ai/search-assistant` — search page AI assistant (same schema, search-specific prompt)
    - Optimizes for multi-model RRF search, geo bounds from place names, date extraction
- **Multi-model Reciprocal Rank Fusion (RRF) search:**
  - All 4 CLIP models loaded at startup (`clip_embedders` dict cache)
  - `TextSearchRequest.multi_model=True` triggers RRF across all models
  - No absolute per-model floors in search since Nov 19, 2026 (see that entry); they remain only for admin CLIP→tag (`noise_floors=True`)
  - Per-model adaptive cutoff: keep results >= best_score × relative_cutoff
  - RRF scoring: `sum(weight/(k + rank))` across models, k=60 (standard constant)
  - Final cutoff relative to a single-model rank-1 hit + 600 result hard limit, then SigLIP confidence (Dec 23, 2026)
  - Returned score = RRF score / best RRF score of the query (top match = 1.0)
  - `clip_search_image_ids()` — main RRF function
  - `fetch_search_results_by_ids()` — fetch results preserving RRF rank order
  - `search_by_filters_only()` — filter-only search (no CLIP query, by persons/dates/geo/formats)
- **Map UI** ([map.html](api/static/map.html)):
  - AI Assistant button (✨) in toolbar opens modal chat
  - Chat with green/red bubbles, example chips, animated loading dots
  - Actions applied: map bounds, person selector, date pickers, format checkboxes, text search
  - CLIP text search: optimized English prompt → API, original query displayed in UI
  - Cached `clip_image_ids` passed to results.html for performance (skip re-search)
  - Person mode (and/or) propagated to clusters and results
  - Fullscreen-responsive: chat modal adapts to mobile
- **Search UI** ([index.html](api/static/index.html)):
  - AI Assistant button in toolbar opens modal chat
  - `search()` function accepts `aiClipPrompt` and `aiDisplayQuery` parameters
  - AI sets filters (persons, formats, dates, geo), then triggers multi-model RRF search
  - Example chips: "Закат на пляже", "Дети играют в парке", "Старинная архитектура", "Сбросить фильтры"
- **Results page** ([results.html](api/static/results.html)):
  - `person_mode` param support (and/or) from URL
  - `clip_query` / `clip_image_ids` params from map AI search
  - Original AI query displayed as green chip instead of search box
  - Filename overlay on photo cards (truncated with ellipsis)
  - `file_name` field from API displayed in lightbox status bar
  - Person IDs passed to `/map/search` requests
- **MapClusterRequest** — new fields:
  - `person_mode: str` — "or" (default) or "and" for person filter logic
  - `clip_query: Optional[str]` — optimized CLIP query for text search within geo area
  - `clip_image_ids: Optional[List[int]]` — cached CLIP result IDs (skip re-search)
  - `original_query: Optional[str]` — original user query for display
- **`/map/photos`** — new query params: `person_mode`, `clip_query`, `clip_image_ids`
- **Config:**
  - `GEMINI_API_KEY` — optional, enables server-side AI endpoints (for Telegram bot etc.)
  - `GEMINI_MODEL` — default `gemini-3.5-flash` in `settings.py`; Docker Compose can provide its own fallback or deployment-specific override
  - Added to `config/settings.py` and `docker-compose.yml`

### Image Search by Upload (Feb 17, 2026)
- **Search by image** — find similar photos by uploading an image file
- **UI** ([index.html](api/static/index.html)):
  - Image search button with photo icon next to search input
  - Tooltip: "Поиск по изображению"
  - Hidden file input accepts `image/*` formats
  - Automatic search on file selection (no submit button needed)
  - Loading state on button during search
  - Uses current threshold and top_k settings
- **API endpoint** — `POST /search/image`:
  - Accepts multipart form data with `file`, `top_k`, `similarity_threshold`, `model`
  - Returns same `TextSearchResponse` format as text search
  - Uses CLIP image embedding for similarity search

### Bug Fixes & Refactoring (Feb 20, 2026)

#### Bugs Fixed
- **`on_progress` callback** (`api/main.py`): Index All → pHash task crashed with `TypeError` because callback had 4 params but `PHashService.reindex()` calls it with 5 (added `eta`). Now matches the direct pHash endpoint callback signature.
- **`ScanCheckpoint.last_usn`** (`models/data_models.py`): Changed `Integer` → `BigInteger` — NTFS USN Journal values are 64-bit; 32-bit ORM type could cause silent overflow on large volumes.
- **`DeleteRequest.image_ids`** (`api/main.py`): Changed `List[str]` → `List[int]` to match `image_id INT` DB column.
- **`SearchResult`**: Added `file_name: Optional[str]` field — was missing but referenced by frontend lightbox.
- **`photo_date` serialization**: Standardized to `.isoformat()` across all 5 call sites (was mixing `str()` and `.isoformat()`).
- **EXIF orientation** (`_apply_raw_orientation_pil`): Now uses `orientation_tag.values[0]` (int) instead of `str()` comparison — integer checks `== '6'` etc. never matched; also fixes mirrored orientations (2, 4, 5, 7) which were dead branches.

#### Security
- **Date SQL injection** (`_build_date_filter_sql`): `date_from`/`date_to` from user requests now validated with `datetime.strptime` before interpolation. Invalid strings silently ignored.
- **Format SQL injection** (`_build_format_filter_sql`): `ALLOWED_FORMATS` frozenset whitelist — unknown format values dropped before SQL interpolation.

#### Refactoring — Deduplication
New helper functions replacing copy-pasted code across 4–7 locations:
- `_build_format_filter_sql(formats)` — file format IN(...) filter
- `_build_geo_filter_sql(geo_filters)` — bounding-box geo filter (also adds `IS NOT NULL` guard)
- `_build_person_filter_sql(person_ids)` — AND-logic person filter via HAVING COUNT(DISTINCT person_id)
- `_load_persons_for_ai()` — person list for Gemini AI context
- `_call_gemini_api(...)` — full Gemini call logic: retry on 429, JSON parse, truncated JSON repair, action whitelist validation

`clip_search_image_ids`: filter SQL now built once before the model loop (was rebuilt N times per model).

`/ai/assistant` and `/ai/search-assistant`: each reduced from ~120 lines to ~20 lines; both now delegate to `_call_gemini_api`. Removed duplicate `ALLOWED_SEARCH_AI_ACTIONS` constant.

Removed dead code from `models/data_models.py`: unused `UUID`/`uuid` imports; duplicate `SearchResult`, `FaceAssignRequest`, `PersonClipSearchRequest` classes (canonical versions live in `api/main.py`).

### Telegram Auth & Tunnel Protection (Feb 2026)

**Goal:** Protect public Cloudflare tunnel access with Telegram-based session auth.

#### DB Migration — `sql/migrate_add_auth.sql`
- New table `user_session(token VARCHAR(64) PK, user_id FK, created_at, last_active_at)`
- Sessions expire after 30 minutes of inactivity

#### API Changes (`api/main.py`)
- **Middleware** detects tunnel access via `CF-Ray` header or `trycloudflare.com` in Host
- **Tunnel-blocked paths**: `admin.html`, `geo_assign.html`, all `/admin/`, `/reindex/`, `/faces/reindex`, `/cleanup/`, `/scan/`, `/geo/assign` — returns 403
- **Tunnel-blocked methods**: `POST /photos/delete`, `DELETE /duplicates*` — returns 403
- **Token flow**: `?token=` in URL → validate → set cookie `session=` → redirect to clean URL
- **Session cookie**: `HttpOnly; SameSite=Lax; max-age=86400`; throttled DB update (every 60s)
- **`POST /auth/session`** — trusted-only (no CF-Ray); upserts `app_user` by `telegram_id`, creates session token
- **`GET /auth/logout`** — deletes session from DB, clears cookie
- **`GET /auth/me`** — returns `{user_id, display_name, is_admin, via_tunnel}`
- **`/s/{token}`** short redirect: token in path → validate → set cookie → redirect `/map.html?_=TOKEN_PART`
  - Saves ~18 chars vs `/map.html?token=...` in Telegram messages
- **`/sf/{token}`** short redirect for timeline feed: same flow → redirect `/timeline.html?_=TOKEN_PART`
- **Album ownership**: `user_id` from session (not hardcoded `?user_id=1`); admin sees all albums
- **`Cache-Control: no-store`** on all HTML responses (via `_no_cache_html()` helper)
- **`SESSION_TIMEOUT_MINUTES = 30`** in `config/settings.py`

#### Bot Changes (`bot/telegram_bot.py`)
- `/map` command: calls `POST /auth/session` → gets token → sends `{TUNNEL_URL}/s/{token}`
- `/feed` command: same flow → sends `{TUNNEL_URL}/sf/{token}` → opens timeline.html
- Short link in message with "действительна 30 мин" notice

#### Frontend — Nav Link Cache-Busting
- **Problem**: Telegram browser on iOS caches HTML aggressively; `Cache-Control` headers don't help already-cached entries; no hard refresh possible in Telegram browser
- **Solution**: Timestamp appended to all nav-link hrefs in JS at page load:
  ```javascript
  const _ts = Date.now().toString(36);
  document.querySelectorAll('a.nav-link[href]').forEach(function(a) {
      var h = a.getAttribute('href');
      if (h && h.startsWith('/')) a.setAttribute('href', h + '?_=' + _ts);
  });
  ```
  Each navigation uses a unique URL → browser always fetches fresh HTML
- **CSS selector fix**: `[href^="/admin.html"]` (starts-with) instead of `[href="/admin.html"]` (exact) — needed after timestamp is appended to href attribute
- Applied to: `index.html`, `results.html`, `map.html`, `albums.html`

#### Frontend — Delete Button & Nav Links Hiding (via tunnel)
- `_isLocal` synchronous check: `window.location.hostname` matches `localhost/127.0.0.1/0.0.0.0`
- Non-local (tunnel): `deleteBtn` and `mobileDeleteBtn` removed from DOM via `.remove()`
- Non-local: CSS rule injected to hide `/admin.html` and `/geo_assign.html` nav links
- `albums.html`: `fetch('/albums')` without `user_id=1` — uses session cookie automatically

### index_failed Flag & GPU Stats Panel (Feb 22, 2026)

#### index_failed — broken/unreadable files
- **DB migration**: `sql/migrate_add_index_failed.sql` — adds `index_failed BOOLEAN NOT NULL DEFAULT FALSE` and `fail_reason VARCHAR(512)` to `photo_index`; partial index `WHERE index_failed = TRUE`
- **ORM**: `PhotoIndex.index_failed` + `PhotoIndex.fail_reason` in `models/data_models.py`
- **Indexer** (`services/indexer.py`):
  - When `get_embedding()` returns `None` → upserts record with `index_failed=True`, `fail_reason`
  - On successful embedding → clears `index_failed=False` (for files that were fixed)
  - `get_indexed_paths()` now returns union: paths with embedding **plus** `index_failed=TRUE` paths → broken files are silently skipped by `index_batch()`, no repeated WARNING spam
- **`/files/unindexed`**: filters `index_failed != TRUE` — broken files excluded from host-script indexing too
- **API endpoints**: `GET /admin/failed-files?limit=500`, `POST /admin/failed-files/reset`
- **`/stats`**: includes `failed_count`
- **Admin UI**: "Битые" counter in stats bar; Failed Files card (count badge, reset button, file list)

#### GPU Stats panel (`api/static/admin.html`)
- `GET /admin/gpu/stats`: nvidia-smi (used/free MB, util%, temp) + PyTorch `memory_allocated`/`memory_reserved`; per-model `gpu_memory_gb` delta
- `CLIPEmbedder.gpu_memory_gb`: measures CUDA memory delta before/after model load
- Admin UI: VRAM bar (green <80%, yellow 80–90%, orange 90–95%, red >95%), free headroom text, per-model bars, InsightFace indicator, refresh button with timestamp

### Dynamic Model Load/Unload (Feb 22, 2026)

- **Lazy startup**: only default CLIP model loaded at startup. Was: all 4 models prewarm = ~6 GB VRAM idle. Now: ~2.5 GB (SigLIP only)
- **`_unload_clip_model(model_name)`** helper in `api/main.py`:
  - Removes from `clip_embedders` dict
  - `del embedder.model` + `del embedder.processor` → releases PyTorch tensors
  - Clears `clip_embedder` global if it pointed to this model
  - Calls `gc.collect()` + `torch.cuda.empty_cache()`
- **Auto-unload before indexing**: both `_run_reindex()` and `_run_files_reindex()` unload all other CLIP models before starting GPU work → frees VRAM for batch activations
- **VRAM profile during SigLIP indexing**:
  - Idle (before): 7.6 GB (4 CLIP + InsightFace)
  - Idle (now): ~2.5 GB (SigLIP only)
  - During indexing: ~2.5 + ~1.3 GB batch = ~3.8 GB → plenty of headroom
- **`BATCH_SIZE_CLIP`**: 16 (was 8; safe now that other models unloaded before indexing)
- **New API endpoints**:
  - `GET /admin/models/status` — all 4 models: loaded/unloaded, `gpu_memory_gb`, `is_default`
  - `POST /admin/models/warm` — load a specific model on demand
  - `POST /admin/models/unload` — unload a specific model
- **Admin UI**: CLIP Models card — ● green/grey status dots, memory, Load/Unload buttons per model; "Загрузить все" / "Выгрузить все" buttons. Polls every 30s alongside GPU stats.

### Indexing Queue & Scan Optimization (Feb 22, 2026)

- **`_run_index_all` — one scan for all models**: before the model loop, calls `fast_scan_files()` ONCE → `discovered_files`. Each `_run_reindex(model, file_list=discovered_files)` call uses this list instead of rescanning. Was: N slow Docker bind-mount scans for N models.
- **`_run_reindex(model_name, file_list=None)`**: new optional `file_list` param. If `None` → scans filesystem itself (manual `/reindex` case). If provided → uses it directly (queue case).
- **EXIF dedup fix** (`services/indexer.py` update path): checks `existing.exif_data is None` before re-extracting EXIF. After first attempt sets `exif_data = {}` even if nothing found → subsequent model runs in multi-model indexing skip extraction silently (fixes 4× WEBP warning spam).

### Per-photo Face Reindex + InsightFace Fixes (Feb 22, 2026)

#### face_reindex.js (new shared component)
- `api/static/face_reindex.js` — reusable `FaceReindex` class, used by `index.html`, `results.html`, `album_detail.html`
- Popup with sliders: detection threshold (0.10–0.80) + assignment threshold (0.30–0.95)
- **HD checkbox** — enables 1280px detection, finds faces invisible at 640px (small/distant/portrait crops)
- Toast notifications: spinner during request → success/error with auto-dismiss

#### InsightFace attribute bugs fixed (`services/face_embedder.py`)
- **Bug 1 — det_thresh**: `app.det_thresh` is a wrapper attribute; ONNX detection model reads `app.det_model.det_thresh`. Fix: update both, restore both after each call.
- **Bug 2 — det_size (HD mode)**: `app.det_size` is passed as `metric` to `det_model.detect()`, not as `input_size`. The actual image resize uses `det_model.input_size` (set at prepare-time). Fix: set `det_model.input_size` directly, restore after.
- Both attributes restored after each call → no side effects on bulk indexing

#### API changes
- `POST /photo/{image_id}/faces/reindex` — new params:
  - `det_thresh: float` (ge=0.05, was hardcoded 0.45) — detection sensitivity
  - `hd: bool` (default false) — use (1280,1280) instead of (640,640)
- Removed: `POST /faces/reset-indexed`, `POST /admin/faces/recalculate-indexed`
- `face_indexer.py`: `index_image()` now accepts `min_det_score` + `det_size`

#### Results
- Photo 139794: 3rd face (det_score=0.294) found with det_thresh=0.25
- Photos 140666/140667 (portrait 3213×5712): 3rd face found with HD checkbox (det_score 0.83+, invisible at 640px due to scale 0.11×)

### Non-destructive Photo Rotation (Feb 24, 2026)

- **Goal**: rotate photos in lightbox without touching original files; persist rotation, recalculate face bboxes
- **Storage**: rotation stored in `exif_data["UserRotation"]` (0/90/180/270° CW) — no new DB column needed
- **`_apply_user_rotation(img, rotation)`** helper in `api/main.py`:
  - Uses PIL Transpose: 90 CW → `ROTATE_270`, 180 → `ROTATE_180`, 270 CW → `ROTATE_90`
  - Applied on top of EXIF auto-correction (`ImageOps.exif_transpose`)
- **`_get_photo_file_and_rotation(image_id)`** helper: reads `file_path` + `exif_data["UserRotation"]` from DB in one query
- **`POST /photo/{image_id}/rotate?degrees=90`** endpoint:
  - Reads current `UserRotation`, adds delta, normalizes to 0/90/180/270
  - Transforms face bboxes mathematically (no re-detection): 90°CW → `(H-y2, x1, H-y1, x2)`, etc.
  - Swaps `width`/`height` for 90°/270° rotations
  - Saves to `exif_data["UserRotation"]` with `flag_modified(photo, "exif_data")` (SQLAlchemy JSONB mutation)
  - Evicts memory cache (`evict_by_prefix(f"{image_id}_")`) + deletes disk cache files (glob by prefix)
  - Returns `{image_id, rotation, width, height}`
- **Thumbnail serving** (`get_image_thumbnail`):
  - Added `r: int = Query(0)` parameter — rotation hint from frontend URL
  - Memory cache key: `{image_id}_{size}_{r}` (rotation-aware, prevents stale hits)
  - Disk cache key: `{image_id}_{size}_{rotation}` when rotation≠0, `{image_id}_{size}` for 0 (backward compat)
  - DB query moved before disk cache check — rotation must be known before checking disk key
- **`/image/{id}/full`**, **`/faces/{id}/thumb`**: apply `_apply_user_rotation` after image load
- **Face reindex with rotation** (`POST /photo/{image_id}/faces/reindex`):
  - Reads `UserRotation` from `exif_data`, pre-loads rotated PIL → numpy array
  - Passes `image_data=` to `FaceIndexingService.index_image()` — detector sees rotated pixels
  - Bboxes stored relative to rotated dimensions (matching DB `width`/`height`)
  - `services/face_indexer.py`: `index_image()` accepts optional `image_data=None` parameter
- **`rotation` field in API responses**:
  - `SearchResult` model — `rotation: int = 0`
  - `MapPhotoItem` model — `rotation: int = 0`
  - `search_by_filters_only()`, `search_by_clip_embedding()`, `fetch_search_results_by_ids()` — SELECT `exif_data`, extract `UserRotation`
  - `get_map_photos()` — reads `photo.exif_data`, populates `rotation` in `MapPhotoItem`
  - `AlbumRepository.get_album_photos()` — includes `exif_data` in query, returns `rotation` field
- **Browser cache busting strategy**: `?r={rotation}` appended to thumbnail URLs → different URL per rotation state → browser never reuses old cached version
- **Rotation buttons** (↺ CCW / ↻ CW) added to lightbox in `index.html`, `results.html`, `album_detail.html`
- **Grid thumbnail update after rotate**: `rotateCurrentPhoto()` reads `data.rotation` from API response, updates grid `img.src` with `?r={newRotation}&_={ts}`
- **Cluster popup thumbnails** (`map.html`): `?r=${photo.rotation}` added to `/map/photos` thumbnail URLs

### Selection Bar & Search UX Improvements (Feb 25, 2026)

#### Unified Selection Bar (index.html, results.html)
- **Single selection bar for all devices** — removed selection buttons from top toolbar entirely
  - Old: toolbar showed `N выбрано`, `В альбом`, `Найти похожие`, `Удалить`, `Отмена` on desktop AND a duplicate bottom bar on mobile
  - New: only `Выбрать` button stays in toolbar; all actions live in the fixed bottom bar
- **Responsive bottom bar** (`mobile-selection-bar`):
  - `≥600px` (PC, tablet): icon + text labels — `→📚 В альбом`, `📷 Найти похожие`, `🗑 Удалить`, `✕ Отмена`
  - `<600px` (phone): icons only, square 46×46px buttons
  - `body.select-active .results-container { padding-bottom: 80px }` applies to **all** devices (was mobile-only)
- **Canonical IDs merged**: removed `mobileAlbumBtn`, `mobileSimilarBtn`, `mobileDeleteBtn`, `mobileCancelBtn`, `mobileSelCount` — bottom bar now uses `albumBtn`, `similarBtn`, `deleteBtn`, `cancelSelectBtn`, `selectionCount`
- **JS simplified**: removed "mobile bottom bar sync" block from `updateSelectionUI()`; `enterSelectMode`/`exitSelectMode` no longer manually toggle individual button styles
- **CSS**: `.sel-btn` (inline-flex, gap 6px), `.sel-icon` (inline-flex for emoji+SVG alignment), `.sel-text` (hidden on small phones)
- **Icons updated**:
  - "В альбом": `→📚` (arrow + same books icon as nav link `&#128218;`)
  - "Найти похожие": camera+lens SVG (Google Image Search style — camera body with concentric circles)
  - delete: `🗑`, cancel: `✕`

#### Search Loading Animation (index.html)
- **Skeleton cards** replace the old `<div class="loading"><div class="spinner">` placeholder
  - `showSkeleton(count)` fills mosaic grid with shimmering placeholder cards (matches current tile size)
  - `@keyframes skeleton-shimmer` — horizontal gradient sweep over dark blue cards
- **Button spinner** on `#searchBtn` during search:
  - `#searchBtn.searching { color: transparent }` + `::after` spinner overlay — button keeps its size
- Applied to all 4 search paths: text search, image upload, `searchById()`, `runSimilarSearch()`
- `runSimilarSearch()`: added proper `try/finally` block with `searchBtn.disabled` restore + error message in mosaic

### Chronological Photo Feed — Timeline (Feb 25, 2026)

#### New page: `api/static/timeline.html`
- **Google Photos-style justified grid** — photos arranged in rows of equal height, widths fill container
- **Day grouping** with Russian headers ("Сегодня · 25 февраля 2026", "Вчера · ...", etc.)
- **Infinite scroll** via `IntersectionObserver` (500px pre-fetch), 60 photos per batch
- **Adaptive row height**: 120px (phone) / 160px (tablet) / 200px (medium) / 240px (wide)
- **Lightbox** — full feature set matching index.html:
  - 🌐 GPS map button (shown when coordinates available)
  - 📚 Add to album (all users) via `album_picker.js`
  - 👤 Toggle faces (all users) — admin: auto-assign + full popup; non-admin: read-only popup
  - 🔄 Face reindex (admin only, hidden via `_isLocal` check) via `face_reindex.js`
  - ↺↻ Non-destructive rotation with cache-bust
  - Keyboard navigation (←/→/Esc) + touch swipe
- **Role-based face popup**: admin — person dropdown + save; non-admin — person name only + close button
- **Admin detection**: `_isLocal = /^(localhost|127\.0\.0\.1|0\.0\.0\.0)$/.test(hostname)` (same as index.html)
- **Shared JS components reused**: `album_picker.js`, `face_reindex.js` (no copy-paste)
- **Cache-busting nav links** + admin-only nav links hidden on tunnel access

#### New API endpoint: `GET /timeline/photos`
- Returns photos sorted `photo_date DESC NULLS LAST, image_id DESC`
- Params: `limit` (1–200, default 60), `offset`, `date_from?`, `date_to?` (YYYY-MM-DD)
- Response: `{photos, total, has_more, offset, limit}`
- Each photo: `image_id, file_name, file_format, photo_date, width, height, rotation, file_size`

#### New middleware redirect: `/sf/{token}`
- Validates session token → sets cookie → redirects to `/timeline.html?_=TOKEN_PART`
- Mirror of existing `/s/{token}` (which redirects to map.html)

#### New Telegram bot command: `/feed`
- Creates session → sends `{TUNNEL_URL}/sf/{token}` with total photo count
- Registered in bot commands menu alongside `/map`

### Tag System & Hidden Photos (Feb 26, 2026)

#### DB & ORM
- **`sql/migrate_add_tags.sql`** — migration: `tag` table, `photo_tag` table, `is_hidden BOOLEAN` on `photo_index`, 3 preset system tags (private, trash, document)
- **`models/data_models.py`**: `Tag`, `PhotoTag` ORM models; `PhotoIndex.is_hidden` column

#### API (`api/main.py`)
- **New Pydantic models**: `TagResponse`, `CreateTagRequest`, `PhotoTagsRequest`, `BulkTagRequest`
- **`TextSearchRequest`**: new `tag_ids: Optional[List[int]]` (AND logic), `exclude_tag_ids: Optional[List[int]]` (OR exclude logic), and `include_hidden: bool = False` (admin only) fields
- **`SearchResult`**: new `tags: Optional[List[TagResponse]]` field
- **`MapPhotoItem`**: new `tags: Optional[list] = None` field — tags returned in `/map/photos`
- **Helper functions**:
  - `_build_hidden_filter_sql(include_hidden)` — `AND NOT is_hidden` clause
  - `_build_tag_filter_sql(tag_ids)` — AND-logic tag filter via subquery with HAVING COUNT
  - `_build_exclude_tag_filter_sql(exclude_tag_ids)` — OR-logic exclude filter via NOT EXISTS subquery
  - `_batch_load_tags(session, image_ids)` — batch load tags for N photos in one JOIN query
  - `_sync_is_hidden(session, image_id)` — recalculates `is_hidden` flag; calls `session.flush()` first so ORM inserts are visible to raw SQL SELECT
  - `_validate_tags`, `_bulk_add_tags`, `_bulk_remove_tags`, `_bulk_sync_is_hidden` — optimized bulk operations (single SQL queries instead of N×M)
- **Search functions** (`search_by_filters_only`, `search_by_clip_embedding`, `fetch_search_results_by_ids`) — updated with `tag_ids`, `exclude_tag_ids`, `include_hidden` params and `tags` field in results
- **New Tag endpoints**: `GET/POST/DELETE /tags`, `GET/POST/DELETE /photo/{id}/tags`, `POST /photos/tags/bulk`
  - `POST /tags` — any user can create non-system tags; system tags admin-only
  - `DELETE /tags/{tag_id}` — any user can delete non-system tags; system tags admin-only
- **`/map/photos`** — loads tags via `_batch_load_tags()`, returns in `MapPhotoItem.tags`
- **`/map/clusters`** — supports `tag_ids`, `exclude_tag_ids`, `include_hidden` params
- **`GET /timeline/photos`** — applies `AND NOT is_hidden` unconditionally
- **`GET /photo/{image_id}`** — returns `tags` and `is_hidden` fields
- **`include_hidden` security** — verified against `request.state.is_admin`, tunnel users cannot bypass
- **Bug fix**: `_sync_is_hidden` calls `session.flush()` before raw SQL SELECT to avoid reading stale data

#### Frontend — `tag_filter.js` (new reusable component)
- **3-state tag toggle** — each tag cycles: off → include (✓ green) → exclude (✗ red) → off
  - `getIncluded()` / `getExcluded()` — return arrays of tag_ids for API
  - `setIncluded(ids)` / `setExcluded(ids)` — programmatic state set (from AI assistant)
- **Admin filter**: system tags shown only for admin users; regular users see only user tags
- **Create new tag inline** — "Новый тег..." input row at bottom of dropdown; Enter or click creates tag
- **Synced with search/map** — `onChanged` callback triggers cluster/search reload
- Used on: `index.html`, `map.html`, `results.html`

#### Frontend — `tag_manager.js` (new reusable component)
- IIFE module following `album_picker.js` pattern:
  - Injects all tag CSS once via `<style id="tag-manager-styles">`
  - `renderTagDots(el, tags)` — colored text pills on thumbnails (max 5, 9px)
  - `renderLightboxTags(el, tags, imageId, isAdmin, onChanged)` — lightbox pills with `×` remove + `+` add picker
  - `openBulkModal(imageIds, {isAdmin, onClose, onApplied})` — Add/Remove modal for bulk operations
  - `loadPhotoTags(imageId)` — `GET /photo/{id}/tags`, returns array
  - `openTagPicker` / `closeTagPicker` — inline dropdown with tag list
  - `invalidateCache()` — clears cached tag list
- **User tag creation** — all users can add/remove user tags on photos; system tags require admin
  - "Новый тег..." create input in both tag picker and bulk modal
  - Random color from `_TAG_COLORS` palette (10 hex colors)

#### Frontend — page updates
- **`index.html`**:
  - `include_hidden: true` added to search requests when `_isLocal` (admin sees hidden photos)
  - `TagManager.renderTagDots` called after `renderResults()` to show tags on thumbnails
  - Tag lightbox row uses `TagManager.renderLightboxTags`
  - Bulk tag button delegates to `TagManager.openBulkModal`
  - `onApplied` removes card from DOM and `currentResults` when system tag is added
  - Tag filter (`tag_filter.js`) in toolbar with include/exclude support
  - Delete handler: "не найден в БД" errors silently remove card from grid without alert
- **`map.html`**:
  - Tag filter in toolbar — 3-state toggle synced with cluster/photo API calls
  - `include_hidden` for admin users — hidden photos visible on map
  - Tag filter state passed to results.html via URL params (`tag_ids`, `exclude_tag_ids`)
- **`results.html`**:
  - Tag filter in toolbar — state loaded from URL params or user interaction
  - `TagManager.renderTagDots` called after `displayPhotos()` to show tags on photo cards
  - Tags passed to `/map/photos` API calls
- **`timeline.html`**:
  - Tag bulk operations supported (select mode → tag button → bulk modal)
  - Custom styled confirm dialog for delete (was: native `confirm()`)
  - Day-select buttons positioned right after date text (was: right-aligned to edge)
  - Selection bar centered (matching index.html style)
  - `onApplied` callback removes cards + `allPhotos` entries when system tag added; cleans up empty day-group headers
- **`album_detail.html`**:
  - `tag_manager.js` included
  - `TagManager.renderTagDots` on each card, lightbox tags row
- **`services/album_service.py`**: `AlbumRepository.get_album_photos()` batch-loads tags, returns `tags` per photo

### Map Results Pagination Fix (Feb 28, 2026)
- **Bug**: duplicate photos appearing across pages in `/map/photos` results
- **Cause**: `ORDER BY photo_date DESC NULLS LAST` without tiebreaker — PostgreSQL non-deterministic sort for same-date photos
- **Fix**: added `image_id DESC` as deterministic tiebreaker to ORDER BY clause

## Recent Changes (March 2026)

### Performance & Reliability Fixes (Mar 1, 2026)

#### Indexer — per-file savepoints
- **Problem**: a single broken file could rollback the entire batch, losing progress for all other files
- **Fix** (`services/indexer.py`): `session.begin_nested()` (SAVEPOINT) around each file in batch
  - Failed file → `nested.rollback()` (only that file reverts)
  - Successful file → `nested.commit()` (adds to batch)
  - One `session.commit()` at end of batch (was per-file commit)
  - Same savepoint pattern applied to `index_failed` marking

#### pHash — batched commits
- **Problem**: `session.commit()` after every single file (82K commits) — slow I/O
- **Fix** (`services/phash_service.py`): commit every 50 files instead of per-file
  - Stop flag handler commits pending files before exiting
  - Remaining uncommitted files committed at end of batch page

#### Person — batch UPDATE for auto-assign
- **Problem**: N+1 ORM queries — `session.query(Face).filter(face_id == row[0])` in a loop
- **Fix** (`services/person_service.py`): single `UPDATE faces SET person_id = :pid WHERE face_id IN (...)` replacing N separate ORM loads

#### Album — is_hidden filter fix
- **Problem**: `PhotoIndex.is_hidden == False` filter was a simple boolean check that could be stale
- **Fix** (`services/album_service.py`): replaced with `~exists(SELECT ... FROM photo_tag JOIN tag WHERE is_system = TRUE)` subquery — always consistent with actual tags

### Admin Protection for Person/Face Endpoints (Mar 1, 2026)
- All person management and face assignment endpoints now require admin:
  - `POST /persons`, `PUT /persons/{id}`, `DELETE /persons/{id}`, `POST /persons/{id}/merge/{target}`
  - `POST /faces/{id}/assign`, `DELETE /faces/{id}/assign`
  - `POST /persons/{id}/auto-assign`, `POST /persons/auto-assign-all`, `POST /persons/maintenance/recalculate-covers`
- Non-admin requests return 403 Forbidden
- Uses `getattr(request.state, "is_admin", False)` check (consistent with other admin endpoints)

### CLIP → Tag Assignment (Admin UI) (Mar 1, 2026)
- **New feature**: find photos by CLIP query and bulk-assign a tag
- **Use case**: auto-tag "документ", "скриншот", "мем" etc. via semantic search
- **Admin UI card** ([admin.html](api/static/admin.html)):
  - CLIP prompt input, model selector (SigLIP / ViT-L/14 / ViT-B/16 / ViT-B/32 / Multi-model RRF)
  - Tag dropdown (loaded from `/tags`), threshold slider (0=auto, 1-50% fixed)
  - Top K (10-5000), format checkboxes (JPG/HEIC/PNG/NEF), "exclude photos with faces" checkbox
  - 2-step workflow: "🔍 Превью" → shows matched count → "✓ Применить"
  - Preview shows photo count and thumbnail grid for visual verification
- **New API endpoint**: `POST /admin/clip-tag-assign`
  - Body: `ClipTagAssignRequest` — `prompt`, `tag_id`, `model`, `threshold`, `top_k`, `formats`, `exclude_faces`
  - Only assigns to photos that have **no tags** yet (skips already-tagged photos)
  - Supports single model or `multi` (RRF across all loaded models)
  - Returns `{tagged, skipped, total_matched, image_ids}`
  - Admin-only (`is_admin` check)
- **New Pydantic model**: `ClipTagAssignRequest` in `api/main.py`

### Geo Picker — Reusable GPS Assignment Component (Mar 1, 2026)
- **New component**: `api/static/geo_picker.js` — IIFE module following `album_picker.js` pattern
  - `GeoPicker({onAssigned})` constructor with callback
  - `open(imageIds)` — opens modal for GPS coordinate assignment
  - `close()` — closes modal, clears state
- **5-step geocoding chain** (`POST /geo/geocode`):
  1. **Decimal coordinates** — regex: `54.123, 16.456` or `-20.5 30.8`
  2. **DMS (degrees/minutes/seconds)** — regex: `40°26'46"N 79°58'56"W`
  3. **Google Maps URL** — regex extracts `@lat,lon` from URL
  4. **Nominatim (OSM)** — primary geocoder for text addresses, `accept-language: ru`, timeout 10s
  5. **Gemini AI** — fallback for ambiguous queries, `maxOutputTokens: 2048`, `responseMimeType: application/json`
- **API endpoint**: `POST /geo/geocode` — `GeocodeRequest(query: str)`
  - Returns `{lat, lon, display, source}` where source = `exact`/`dms`/`gmaps`/`nominatim`/`gemini`
  - Robust JSON extraction from Gemini (find first `{` to last `}`)
  - Logging: raw Gemini response logged for debugging
- **2-step confirmation** in `geo_picker.js`:
  - For `nominatim`/`gemini` sources: shows parsed result + "✅ Подтвердить" button
  - For `exact`/`dms`/`gmaps`: assigns immediately (coordinates are precise)
  - Input change resets pending confirmation state (forces re-geocode)
- **Integration** — geo picker button added to selection bar on 3 pages:
  - [index.html](api/static/index.html) — `onAssigned` creates GPS badges with `onclick → openMapFromCard()`
  - [results.html](api/static/results.html) — `onAssigned` creates GPS badges with `onclick → navigateToMap()`
  - [album_detail.html](api/static/album_detail.html) — `onAssigned` creates GPS badges
- **Lightbox GPS live update**:
  - If lightbox is open for assigned photo, `currentPhotoGPS` updated immediately
  - Globe button (🌐) appears in lightbox without reopening the photo
  - Fixed variable names in `timeline.html` (`currentLbImageId`, `lbMapBtn`)
- **GPS badge fix on thumbnails**:
  - Badge created as `<span>` with proper `onclick` handler and `title` attribute
  - Updates existing badge if coordinates were already present (was: skip)

### UX & Bug Fixes (Mar 1, 2026)

#### Tag filter hide on results.html
- **Problem**: tag filter dropdown was always visible on results.html even when no tags exist
- **Fix**: `tag_filter.js` now checks tag count and hides dropdown when no tags available

#### System tag stats on admin page
- **Problem**: admin.html stats bar didn't show system tag photo counts
- **Fix**: added system tag counts to `/stats` endpoint and admin UI stats bar

#### Overlay z-index on album_detail.html
- **Problem**: overlay elements appeared above lightbox
- **Fix**: corrected z-index stacking order

#### Tag dots positioning in tag_manager.js
- **Fix**: adjusted `bottom: 24px` for consistent tag pill placement on thumbnails

#### CLIP model reload after indexing chain
- **Problem**: after Index All queue completes, default CLIP model was unloaded (search broken)
- **Fix** (`api/main.py`): `_reload_default_clip_model()` helper called in `finally` blocks of all indexing functions

#### Timeline delete confirmation
- **Fix**: custom styled confirm dialog (was: native `confirm()` which is ugly)

#### Album select mode UX
- **Fix**: album detail page select mode improvements for consistency with index.html

#### Results.html delete without reload
- **Fix**: deleted cards removed from DOM immediately instead of full page reload; "не найден" errors handled silently

### Map Cluster Ctrl+Drag GPS Reassignment (Mar 1, 2026)
- **New feature**: admin can hold Ctrl and drag cluster markers to reassign GPS coordinates for all photos in the cluster
- **Visual feedback**: markers get blue glow + grab cursor when Ctrl is pressed
- **Implementation** ([map.html](api/static/map.html)):
  - `_ctrlPressed` state variable tracked via keydown/keyup/blur listeners
  - `_disableClusterDrag()` helper disables dragging on all cluster markers
  - `_reassignClusterGps(cluster, lat, lng)` — paginated fetch of cluster photos (limit=1000, has_more loop), then `POST /geo/assign`
  - Dragend handler calls reassign, clusters reload automatically
  - CSS `.drag-mode .cluster-marker` with blue box-shadow + grab cursor
- **Admin-only**: gated by `_isLocalMap` check (localhost detection)

### Ctrl+Click GPS Copy to Clipboard (Mar 1, 2026)
- **New feature**: Ctrl+Click on any 🌐 globe icon copies GPS coordinates to clipboard
- **Visual feedback**: when Ctrl is held, globe icons change to clipboard icon (📋) across all pages
- **Toast**: green notification "📋 lat, lon" appears for 1.5s on successful copy
- **Implementation**: on all 4 pages:
  - [index.html](api/static/index.html) — thumbnail badge + lightbox `#toggleMapBtn`
  - [results.html](api/static/results.html) — thumbnail badge + lightbox `#toggleMapBtn`
  - [timeline.html](api/static/timeline.html) — lightbox `#lbMapBtn`
  - [album_detail.html](api/static/album_detail.html) — thumbnail badge (+ added missing onclick handler) + lightbox `#toggleMapBtn`
- **CSS**: `body.gps-copy-mode` class toggled via keydown/keyup/blur listeners
  - `.gps-copy-mode .gps-badge` — hides emoji, shows 📋 via `::after`, cursor: copy
  - `.gps-copy-mode #toggleMapBtn` / `#lbMapBtn` — same treatment
  - `.gps-copy-toast` — fixed position green toast with fade animation
- **JS**: `copyGPS(lat, lon)` — `navigator.clipboard.writeText(lat.toFixed(6) + ', ' + lon.toFixed(6))`
- **Bonus**: removed duplicate `openMapFromCard()` function in index.html; added missing onclick to album_detail.html GPS badges

### AI Assistant Migration to Puter.js (Mar 2026)
- **Migrated from server-side Gemini to client-side Puter.js** — no API key required
  - Model: `inception/mercury` (free via Puter.js SDK)
  - All AI logic moved from Python/FastAPI to client-side JavaScript
  - Zero-config: works without `GEMINI_API_KEY` in `.env`
- **New file**: [ai_helper.js](api/static/ai_helper.js) — shared client-side AI module (IIFE pattern)
  - `AIHelper.searchAssistant(message, history, state)` — search page AI
  - `AIHelper.mapAssistant(message, history, state)` — map page AI
  - `AIHelper.optimizeClipPrompt(query, model)` — CLIP prompt optimization
  - `AIHelper.loadContext()` — loads persons + tags from `/ai/context` API
  - JSON repair logic ported from Python (truncated JSON handling)
  - System prompts ported from `_build_ai_system_prompt()` and `_build_search_ai_system_prompt()`
  - Retry logic (2 attempts with backoff)
- **New API endpoint**: `GET /ai/context` — returns `{persons: [...], tags: [...]}`
  - Lightweight endpoint for client-side system prompt building
  - Reuses existing `_load_persons_for_ai()` and `_load_tags_for_ai()` helpers
- **Frontend changes**:
  - Puter.js SDK added: `<script src="https://js.puter.com/v2/"></script>`
  - `index.html`: `sendAIMessage()` calls `AIHelper.searchAssistant()` instead of `fetch('/ai/search-assistant')`
  - `map.html`: `sendAIMessage()` calls `AIHelper.mapAssistant()` instead of `fetch('/ai/assistant')`
  - `map.html`: `_prepareClipSearch()` calls `AIHelper.optimizeClipPrompt()` instead of `fetch('/ai/clip-prompt')`
  - Fallback on error: direct CLIP search with translation (was: Gemini safety filter fallback)
- **Server-side AI endpoints preserved** (backward compatibility):
  - `POST /ai/assistant`, `POST /ai/search-assistant`, `POST /ai/clip-prompt` still work if `GEMINI_API_KEY` is set
  - Can be used by Telegram bot or other API consumers
- **Config**: `GEMINI_API_KEY` and `GEMINI_MODEL` no longer required for Web UI AI features

### AI Assistant — Return to Server-Side Gemini (Mar 3, 2026)
- **Reverted from Puter.js back to server-side Gemini API** for reliability and consistency
  - Puter.js `inception/mercury` model had lower quality for structured JSON output compared to Gemini
  - Server-side approach ensures consistent behavior across all clients (Web UI, Telegram bot, API consumers)
- **AI model**: `gemini-3-flash-preview` (`GEMINI_MODEL` in `.env`)
- **System prompts rewritten** for better quality:
  - CLIP prompt optimization improved (visual descriptions, not place names)
  - clip_prompt rules: describe CAMERA SEES (objects, textures, colors), NOT names/concepts
  - Person names replaced with visual descriptions ("a person", "a woman", "a child")
- **Named places — two-level geographic precision**:
  - Level A: City / Country / Region (e.g. "Камбоджа", "Бельско-Бяла") → `set_bounds` ONLY. GPS is sufficient
  - Level B: Specific POI inside a town (e.g. "каменоломня Либан в Кракове", "Kamieniołom Liban") → `set_bounds` + `text_search` with SHORT visual clip_prompt (2-4 words like "rocky stone quarry pit")
  - Multilingual support: place names in Russian, Polish, English recognized the same way
  - Examples: "фото из Камбоджи" → bounds only; "озеро в Кракове" → bounds + "lake water shore"
- **Frontend fix** ([index.html](api/static/index.html)):
  - `applySearchAIActions()` now calls `filterSearch()` when AI returns only filters (no text_search)
  - Previously called `search()` with empty query which failed

### Geocode API Integration into AI Assistant (Mar 3, 2026)
- **Problem**: Gemini geocodes place names approximately (e.g. the town's centre for a quarry inside it); Nominatim gives the precise point of the POI
- **Solution**: post-process AI `set_bounds` actions with actual geocode API call for precise coordinates
- **New helper**: `_geocode_place(query)` in `api/main.py`
  - Extracted from `geocode_location()` endpoint (Nominatim + Gemini fallback logic)
  - Returns `{"latitude", "longitude", "source", "display"}` or `None`
  - Reused by both `/geo/geocode` endpoint and AI post-processing
- **New helper**: `_refine_bounds_with_geocode(actions)` in `api/main.py`
  - Post-processes AI actions: for any `set_bounds` with `geocode_query`, geocodes it via Nominatim/Gemini
  - Re-centers bounding box on precise coordinates while keeping AI's bbox size
  - Logs refinement: `"Geocode refined set_bounds for 'X': center (old) → (new) [source: nominatim]"`
  - Falls back to AI's approximate bounds if geocoding fails
  - Removes `geocode_query` from action before sending to frontend
- **`geocode_query` field** in `set_bounds` action:
  - New optional field added to set_bounds in both AI system prompts (map + search)
  - AI provides the place name for server-side geocoding alongside its approximate coordinates
  - Prompt instruction: "geocode_query: REQUIRED when bounds are based on a place name. Use the most geographically specific form (original language OK)"
  - All examples in both prompts updated with `geocode_query`
- **Applied in both AI endpoints**:
  - `POST /ai/assistant` (map) — post-processes after `_call_gemini_api()`
  - `POST /ai/search-assistant` (search) — same post-processing
- **`geocode_location()` refactored** to reuse `_geocode_place()` for steps 4+5 (Nominatim + Gemini), keeping steps 1-3 (decimal/DMS/URL parsing) inline

### Similarity Badge Hidden in Filter Mode (Mar 3, 2026)
- **Problem**: thumbnails showed "100%" similarity badge in filter-only browsing (no CLIP search), cluttering the UI
- **Cause**: filter-only API (`search_by_filters_only`) returns `similarity=1.0` for all results
- **Fix** ([index.html](api/static/index.html)):
  - `renderCard()` now checks `filterMode` variable before rendering sim-badge
  - `filterMode = true` (filter browsing / infinite scroll) → no badge
  - `filterMode = false` (CLIP text/image search) → badge shown with color coding (green/yellow/red)

### Book Library — Split Books & Library UI (Mar 4, 2026)
- **New feature**: process HTML books into split chapters with pHash-matched photo links
- **Book processor v3** ([scripts/process_book_cambodia_v3.py](scripts/process_book_cambodia_v3.py)):
  - Splits monolithic HTML book (130 MB) into `index.html` (styled dark-theme TOC) + `chapter_N.html` files
  - Extracts base64-embedded images to separate `images/` directory
  - Matches extracted images to DB via 256-bit pHash (hamming distance ≤ 6)
  - Image links use `/map.html?image_id={id}` instead of hardcoded GPS coordinates
  - Single-pass HTML assembly (was: O(n×m) reverse string replacements in v2)
  - GPS coordinates parsed per section from HTML content
  - Unmatched images saved to `.photo_duplicates` with DB record and GPS
  - Performance: 18 chapters, 1282 images, 1280 matched, 97.9 MB output, 20.4s
- **Map image_id support** ([map.html](api/static/map.html)):
  - New URL parameter `image_id` — `/map.html?image_id=123`
  - `resolveImageId(imageId)` fetches `/photo/{id}`, gets lat/lon, centers map at zoom=15
  - Adds marker with thumbnail popup (300px image preview)
  - Book chapter image links → map centered on photo location
- **Library UI** ([api/static/library.html](api/static/library.html)):
  - Styled bookshelf page with leather-themed design (Playfair Display + EB Garamond fonts)
  - Dark background (#1a0f0a), 3D book cover cards with spine shadows
  - Multiple color schemes (brown, green, purple, navy, red)
  - Detects split books (shows chapter count) vs single HTML files
  - Uses `book.url` from API for correct linking
- **Books List API** (`GET /books/list`):
  - Scans `mybooks/` for split books (dirs with `index.html`) and single HTML files
  - Returns `{name, url, size_mb, chapters, split}` per book
  - Deduplication: monolithic HTML hidden when split version exists (year-based matching)
- **Telegram bot** `/books` command:
  - Creates session token → sends `{TUNNEL_URL}/sb/{token}` short link
  - Opens library.html in Telegram browser with auth cookie
  - Shows book count stats
- **Short redirect** `/sb/{token}`:
  - Validates token → sets session cookie → redirects to `/library.html`
  - Same pattern as `/s/{token}` (map) and `/sf/{token}` (timeline)

### RBAC — Function-Level Permissions (Mar 2026)

- **Function-level access control** — 25 API sections with ~34 granular functions, 3 permission tiers
  - **Public (3 sections, 3 functions):** `auth`, `health`, `images` — always accessible, no auth needed
  - **Assignable (12 sections, 20 functions):** granular per-function control within each section
    - `search` → `search.text`, `search.image`
    - `photos` → `photos.view`, `photos.rotate`, `photos.delete`
    - `timeline` → `timeline.view`
    - `tags` → `tags.view`, `tags.manage`
    - `albums` → `albums.view`, `albums.manage`
    - `map` → `map.view`, `map.photos`, `map.search`
    - `faces` → `faces.view`, `faces.reindex`
    - `face_search` → `face_search.search`
    - `persons` → `persons.view`, `persons.manage`
    - `ai` → `ai.assistant`
    - `books` → `books.view`
  - **Admin-only (10 sections, 11 functions):** 1:1 mapping (function_code = section_code) — only admin/localhost
- **Use case example:** user can read books with images, see map clusters (`map.view`), but NOT open clusters to browse photos (`map.photos` denied)
- **DB tables:**
  - `api_section` — 25 rows (section_code PK, name, description, is_public, is_admin_only)
  - `api_function` — ~34 rows (function_code PK, section_code FK, function_name, description, sort_order)
  - `user_function_permission` — many-to-many: user_id × function_code
  - `user_permission` — legacy, kept for backward compat (not used by middleware)
- **Function code naming:** dot notation `section.action` for assignable (e.g. `map.photos`, `tags.manage`); admin-only 1:1 (e.g. `geo`, `indexing`)
- **Middleware flow:**
  1. `_get_function_for_request(method, path)` — regex matching against `_FUNCTION_ROUTES_COMPILED` (~65 route patterns)
  2. `_check_function_permission(function_code, is_admin, user_permissions)` — public section → admin bypass → function_code in user_permissions
  3. Returns 403 JSON if denied
  4. Admin always has full access, localhost = admin (unchanged)
- **Caches:** `_sections_cache` + `_functions_cache` loaded from DB on startup via `_load_sections_cache()`
- **New users:** automatically get all 20 assignable functions on creation (via `/auth/session` or startup seeding)
- **API endpoints:**
  - `GET /admin/sections` — list all sections with nested `functions` array per section
  - `GET /admin/users` — list users with `permissions` as function_code list
  - `PUT /admin/users/{user_id}` — update is_admin, display_name
  - `DELETE /admin/users/{user_id}` — delete user (protects user_id=1)
  - `GET /admin/users/{user_id}/permissions` — user's function_code list
  - `PUT /admin/users/{user_id}/permissions` — full replace of function permissions (validates against api_function)
  - `GET /auth/check-telegram/{telegram_id}` — internal endpoint for bot DB check
  - `GET /auth/me` — includes `permissions` list of function_codes
- **Admin UI** ([admin.html](api/static/admin.html)):
  - "Пользователи и права" full-width card with user table
  - Expandable sections: click section header to expand and see individual function checkboxes
  - Section header checkbox: toggles all functions within (supports indeterminate state)
  - Count badge: `checked/total` per section (e.g. `2/3`)
  - Tooltip (?) on each function with endpoint description
  - "Все" / "Ничего" buttons for bulk toggle of all assignable functions
- **Telegram bot** ([telegram_bot.py](bot/telegram_bot.py)):
  - `restricted` decorator checks DB via `GET /auth/check-telegram/{telegram_id}`
  - Falls back to `TELEGRAM_ALLOWED_USERS` env if API unavailable
- **Migration:** `sql/migrate_add_functions.sql` (creates api_function + user_function_permission, migrates data from user_permission)

### Photo AI Chat — Vision Q&A in Lightbox (Mar 9, 2026)

- **New feature**: AI Vision chat panel in lightbox for Q&A about the currently viewed photo
- **Component**: [photo_ai_chat.js](api/static/photo_ai_chat.js) — IIFE module, sliding panel
  - `PhotoAIChat.init({getImageId})` — initializes with image ID getter function
  - `PhotoAIChat.open()` / `PhotoAIChat.close()` — toggle panel
  - `PhotoAIChat.onImageChanged()` — resets conversation when user navigates to another photo
  - Quick-action chips: "Что на фото?", "Где это?", "Что написано?", "Переведи текст"
  - Conversation history maintained per photo session
  - CSS injection (dark theme matching lightbox)
- **API endpoint**: `POST /ai/photo-chat`
  - `PhotoChatRequest`: `{image_id: int, message: str, conversation_history: []}`
  - Loads image, resizes to 1024px JPEG, base64 encodes for Gemini Vision
  - Image attached to first user message in conversation; follow-ups are text-only
  - Retry logic (3 attempts with backoff on 429)
  - `safetySettings: BLOCK_NONE` for all 4 categories (photos with people were blocked)
  - 7 auto-detected modes: description, location, coordinates, OCR, translation, summary, free-form
- **Rich photo context in system prompt** — gathered from DB before each Gemini call:
  - Current date
  - File metadata: name, format, dimensions, file size
  - Photo date (from EXIF)
  - GPS coordinates (if available)
  - EXIF fields: camera make/model, lens, focal length, aperture, shutter speed, ISO, flash, software
  - Tags (all assigned tags)
  - Detected faces: person name, bounding box, detection confidence (age/gender excluded — too inaccurate)
  - Context injected as `МЕТАДАННЫЕ ФОТОГРАФИИ` section in system prompt
  - Additional rules: use person names for "кто на фото?", use GPS+date for "где это?"
- **Integrated into all 4 lightbox pages**: index.html, results.html, album_detail.html, timeline.html
  - ✨ button in lightbox controls bar
  - Script tag `<script src="/photo_ai_chat.js"></script>`
  - `PhotoAIChat.init()` called after `LightboxEnhance.init()`

### Keyboard Input Fix in Lightbox (Mar 9, 2026)

- **Problem**: typing in AI chat textarea was intercepted by lightbox keyboard handlers
  - `-` key triggered zoom out (lightbox_enhance.js)
  - Arrow keys navigated photos instead of moving cursor in text
  - Escape closed lightbox instead of closing chat panel
- **Fix**: `INPUT`/`TEXTAREA` tag guard added to all keyboard handlers:
  - [lightbox_enhance.js](api/static/lightbox_enhance.js) — `_onKeyDown()`: skip `-`, `+`, `=`, `0`, `F11` when focused in input/textarea
  - [index.html](api/static/index.html) — skip ArrowLeft/ArrowRight/Escape
  - [results.html](api/static/results.html) — same
  - [album_detail.html](api/static/album_detail.html) — same
  - [timeline.html](api/static/timeline.html) — same
- **Escape priority**: if AI chat panel is open, Escape closes it first (not the lightbox)
  - Each page checks `document.querySelector('.photo-ai-panel.open')` before closing lightbox
  - `photo_ai_chat.js`: Escape handler moved from `document` to textarea's own `keydown` listener

### Person Relations & Family Tree (Mar 10, 2026)

- **New feature**: person relations (parent/spouse) and interactive family tree visualization
- **DB migration** ([migrate_add_person_relations.sql](sql/migrate_add_person_relations.sql)):
  - `birth_date DATE` column added to `person` table
  - `person_relation` table: `relation_id`, `person_id_from`, `person_id_to`, `relation_type` (parent/spouse)
  - Constraints: no self-relation, unique triple, cascade delete
- **ORM** ([data_models.py](models/data_models.py)): `PersonRelation` model with relationships to `Person`
- **PersonService** ([person_service.py](services/person_service.py)):
  - `add_relation()`, `delete_relation()`, `get_relations()`, `get_family_tree()`
  - `VALID_RELATION_TYPES = {"parent", "spouse"}`
  - Duplicate detection, both-direction queries
- **API endpoints**:
  - `GET /persons/{id}/relations` — all relations for a person
  - `POST /persons/relations` — create relation (admin only)
  - `DELETE /persons/relations/{id}` — delete relation (admin only)
  - `GET /persons/family-tree` — full tree: persons (with birth_date, face/photo counts) + all relations
  - `PUT /persons/{id}` — now supports `birth_date` field (ISO `YYYY-MM-DD`, `""` clears)
- **Family Tree UI** ([family_tree.html](api/static/family_tree.html)):
  - Interactive family tree page ("Родовое дерево" 🌳)
  - **Graphviz layout** via `@viz-js/viz@3.11.0` — DOT graph → JSON positions → HTML cards + SVG lines
  - **Person cards**: 140×140px, face avatar, name, birth date, photo count
  - **Spouse lines**: dashed red `#e94560` horizontal lines
  - **Co-parent lines**: dashed orange `#ff9800` (non-spouse parents sharing children)
  - **Parent→child lines**: solid colored — each parent couple gets unique color from `BRANCH_COLORS` palette
  - **Staggered rail levels** — branch lines in same inter-generation gap get unique vertical Y levels (`RAIL_MARGIN=14`, `RAIL_SPACING=10`) so lines never overlap
  - **Cross-unit co-parent adjacency** — when co-parents (e.g. ex-spouses) are in different spouse-pair units, Union-Find groups their units into super-groups with oriented adjacency; no unrelated cards can appear between co-parents
  - **3-pass post-processing**: spouse pairs → co-parent pairs → singles, then cross-unit super-groups
  - **Junction nodes**: invisible Graphviz nodes between parents; children edges originate from midpoint
  - **Connected component**: `?person_id=X` shows only the component containing that person (highlighted with orange border)
  - **Pan & zoom**: drag to pan, scroll wheel zoom, touch pinch; +/− buttons, "🌐 Всё" fit, "⟳ Сброс" reset
  - **Legend drawer** — collapsible left-side panel, hidden by default, toggle via ☰ button; shows spouse/co-parent line styles + color-coded parent couple branches
  - **Admin controls on tree** (admin only):
    - Toolbar "+" button to create new person (name + birth_date, no photos required)
    - Per-card "+" button to add relation (existing person search or create new person)
    - Per-card "✕" button to delete person (with confirmation)
    - Relation types: parent_of, child_of, spouse
    - Modal dialogs with tabs (existing person search / new person creation)
    - Toast notifications for action feedback
  - Click person card → opens search page filtered by that person (only if has photos)
  - Accessible from admin page (Персоны и связи → 🌳 button) and person popup in lightbox
- **Admin UI** ([admin.html](api/static/admin.html)):
  - "Персоны и связи" card: persons table with inline birth_date editing, add relation form, relations list
  - 🌳 link per person → opens tree focused on that person

### ExifInfo Admin Editing (Mar 10, 2026)

- **Admin can edit photo date and GPS** from the ℹ info popup in lightbox
- **ExifInfo component** ([exif_info.js](api/static/exif_info.js)):
  - `ExifInfo.show(imageId, isAdmin)` — accepts admin flag
  - **Date editing**: ✏️ button → inline `<input type="datetime-local">` with Save/Cancel → `POST /photo/{image_id}/update`
  - **GPS editing**: "🌐 Назначить GPS" / "🌐 Изменить GPS" → opens GeoPicker → `POST /geo/assign`
  - After changes, invalidates cache and reopens popup with fresh data
- **New API endpoint**: `POST /photo/{image_id}/update` (admin only)
  - Body: `{photo_date?: ISO, latitude?: float, longitude?: float}`
  - `null`/`""` clears value; validates date with `datetime.fromisoformat()`
  - Returns: `{image_id, updated: ["photo_date"|"gps"], photo_date, latitude, longitude}`
  - RBAC route: `photos.rotate` permission
- **All 4 pages updated**: `index.html`, `results.html`, `timeline.html`, `album_detail.html` pass `_isLocal` to `ExifInfo.show()`

### Admin Page Improvements (Mar 10, 2026)

- **Collapsible cards** — all admin cards can be collapsed/expanded by clicking the header
  - ▼ chevron on each card header, rotates to ► when collapsed
  - State persisted in `localStorage` per card title
  - Clicks on buttons/links/inputs inside header don't trigger collapse
- **Quick Links removed** — navigation links already available in toolbar
- **CLIP → Тег moved to bottom** — after "Персоны и связи" card, full-width (`grid-column: 1 / -1`)
- **"Персоны и связи" + "CLIP → Тег"** collapsed by default — always start collapsed regardless of `localStorage` (cards with initial `collapsed` class ignore saved state)

### Family Tree Admin Controls & Layout Fixes (Mar 11, 2026)

- **Admin controls on family tree** ([family_tree.html](api/static/family_tree.html)):
  - Admin detection via `_isAdmin` (localhost hostname check)
  - Toolbar "+ Персона" button — create person without photos (name + optional birth_date)
  - Per-card "+" button — add relation with existing or new person via modal dialog
  - Per-card "✕" button — delete person with confirmation dialog
  - Relation modal with 2 tabs: search existing persons / create new person
  - Relation types: parent_of (A → parent of B), child_of (A → child of B), spouse
  - Search with text filter, keyboard support (Escape closes modals)
  - Toast notifications for success/error feedback
  - Person card click → opens search only if person has photos (`photo_count > 0`)
- **Branch line overlap fix** — staggered rail Y levels:
  - Pre-compute gap zones between parent and child generations
  - Group branches by `gapKey = Math.round(maxParentBottom):Math.round(childY)`
  - Assign sequential index within each gap zone
  - Distribute rail Y levels evenly with `RAIL_MARGIN=14`, `RAIL_SPACING=10`
  - Clamped to safe bounds (8px from parent bottom / child top)
- **Cross-unit co-parent adjacency** — prevent unrelated cards between co-parents:
  - Detect co-parent links across different spouse-pair units (e.g. ex-spouses remarried)
  - Union-Find groups linked units into super-groups
  - Orient persons within units so co-parents face each other (leftU: co-parent rightmost, rightU: co-parent leftmost)
  - Super-groups placed adjacently with `CO_PARENT_GAP = H_GAP/2`
  - Result: `[Олег, Соня] | [Иван, Ольга]` — co-parents adjacent, no interlopers
- **Legend drawer** — collapsible left-side panel:
  - Hidden by default, toggle via ☰ button (vertically centered)
  - Slides out with CSS transition (0.25s ease)
  - Button follows panel edge when open
  - `max-height: 70vh` with overflow scroll for large trees
- **Admin cards always collapsed** ([admin.html](api/static/admin.html)):
  - Cards with initial `collapsed` class always start collapsed
  - `localStorage` state ignored for default-collapsed cards

### LAN Admin Access & Cover Face Fix (Mar 17, 2026)

- **Admin detection extended to all private networks** — all 10 frontend pages updated
  - Old regex: `/^(localhost|127\.0\.0\.1|0\.0\.0\.0)$/`
  - New regex: `/^(localhost|127\.0\.0\.1|0\.0\.0\.0|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)$/`
  - Covers all RFC1918 private IP ranges (192.168.x.x, 10.x.x.x, 172.16-31.x.x)
  - Backend unchanged — `_is_tunnel_request()` checks `CF-Ray` header, no CF-Ray = local = admin
  - Files: index.html, results.html, map.html, timeline.html, album_detail.html, albums.html, duplicates.html, library.html, family_tree.html
- **Cover face no longer auto-overridden** ([face_indexer.py](services/face_indexer.py), [person_service.py](services/person_service.py)):
  - `FaceIndexingService`: removed auto-override of `cover_face_id` by `det_score`; now only sets cover if `person.cover_face_id is None`
  - `PersonService.auto_assign_similar_faces()`: added `person.cover_face_id is None` guard before setting cover
  - Prevents overwriting manually chosen cover face during bulk operations
- **Deploy scripts cleanup** — 11 deploy/check scripts deleted, patterns added to `.gitignore`

### Late March 2026 Updates

- **User ↔ Person association + family-aware AI search**
  - `app_user.person_id` added via `sql/migrate_add_user_person.sql`
  - Admin users table now has a person picker to bind app users to a `person_id`
  - `/auth/me` returns bound person context; `/ai/assistant` and `/ai/search-assistant` inject family context
  - Queries like "покажи фото папы" now resolve through person relations instead of requiring explicit names
- **Family tree / person metadata enhancements**
  - `death_date` added to `person`, plus approximate date flags for birth/death handling in the tree UI
  - Admin page got a rich-text editor for person descriptions; family-tree tooltips render saved HTML descriptions
  - Family tree page can export the rendered tree to an image and the family HTML book links names back to the tree
- **Search UI simplification**
  - Search page removed the CLIP model selector and multi-model checkbox
  - Web search now always uses multi-model RRF on the main search page
- **Linux deployment / indexing reliability**
  - `insightface_models:/root/.insightface` Docker volume added so InsightFace models survive container recreation
  - Production Linux server uses GPU-enabled Docker deployment; effective device is controlled by server `.env` via `CLIP_DEVICE`
  - Batched indexing transaction handling fixed: `PhotoIndexRepository.add_photo()` no longer commits inside a batch, and nested savepoints are explicitly rolled back on per-file failures

### Linux Server Deployment (Mar 2026)

- **Server**: Ubuntu Linux at `<REDACTED>`, user `<REDACTED>`, project at `/home/photolib/photo_lib`
- **Docker**: GPU-capable Docker Compose deployment, 4 containers: db, api, bot, cloudflared
- **Workflow**: fix on Windows → git push → git pull on Linux → docker compose build/up
- **GitHub**: `git@github.com:shn-moto/private-photo-library.git`

## Recent Changes (July 2026)

### AI Assistants Moved from Gemini to Claude (Jul 27, 2026)

- **Why**: Google switched the Gemini API to prepaid billing, so the key was dropped.
- **Not a config swap** — the two APIs differ in message shape, roles, image encoding and response envelope, so all four call sites were rewritten against the official `anthropic` SDK (added to `requirements.txt`): the shared assistant helper (`_call_gemini_api` → `_call_claude_api`, used by `/ai/assistant` and `/ai/search-assistant`), `/ai/clip-prompt`, `/ai/photo-chat` (vision), and the Gemini fallback inside `_geocode_place`.
- **Model**: `ANTHROPIC_MODEL`, default `claude-sonnet-5-6` (since Dec 23, 2026; was `claude-sonnet-5`; efforts re-checked on it and kept: `low` = `medium` for the JSON turns, `max_tokens` raised because thinking counts towards it). `ANTHROPIC_API_KEY` in `.env`, both passed through `docker-compose.yml`. The `GEMINI_*` settings stay defined so an existing `.env` still parses, but nothing reads them any more.
- **API differences that shaped the code**:
  - `temperature` / `top_p` are **rejected** by current Claude models — removed; the prompts do the steering.
  - The manual 429 retry loop is gone: the SDK retries 429/5xx itself.
  - The answer is **not** `content[0]` — with thinking enabled a response can start with a thinking block, so `_claude_text()` picks the `text` block explicitly.
  - Gemini's `safetySettings: BLOCK_NONE` (needed there because photos of people tripped its filters) has no Claude equivalent; a declined request instead arrives as `stop_reason: "refusal"` and is surfaced as a 400.
  - Vision: `{"type": "image", "source": {"type": "base64", ...}}` blocks instead of `inlineData`; assistant role is `assistant`, not `model`.
  - `output_config={"effort": ...}` replaces the old generation config — `low` for the short structured-JSON turns, `medium` for vision Q&A.
- **Kept unchanged**: the JSON parser and its truncated-JSON repair, all system prompts, the action whitelist, and `_refine_bounds_with_geocode`.
- **Prompt caching is deliberately NOT enabled.** Measured first: the assistant system prompts (~2.3k and ~3k tokens) clear Sonnet 5's 1024-token minimum, but they interpolate `CURRENT SEARCH STATE` near the top, so almost nothing after it is cacheable without reordering the builders. The clip-prompt (~680) and geocode prompts are below the minimum, where a `cache_control` marker silently does nothing. The one clear win is `/ai/photo-chat`, which re-sends the same ~1500-token image on every follow-up turn. Left out for now because a cache write costs 1.25× and the default TTL is 5 minutes — with sporadic use every request would be a miss, i.e. a net cost increase.

### Google Photos Album Export (Jul 27, 2026)

- **Goal**: export a local album into Google Photos. Multi-user: every app user links their **own** Google account and exports into their own library — nothing is shared and no tokens live in `.env`.
- **Scope**: only `photoslibrary.appendonly` (+ `openid email` to display the linked account). Google removed every library-*read* scope in March 2025; upload + album creation survived, which is exactly what export needs. Consequence: the API cannot read back or share the created album — sharing is done by hand in the Google Photos app.
- **DB** (`sql/migrate_add_google_export.sql`):
  - `app_user.google_refresh_token / google_email / google_connected_at` — access tokens (1h) are never stored, only cached in process memory.
  - `google_album_export (album_id, user_id)` → Google album id/url; `google_export_item (album_id, user_id, image_id)` → per-photo state. Both keyed by user, so two users can export the same album independently. The item table makes re-export idempotent — Google does **not** de-duplicate API uploads.
  - RBAC: section `google` + assignable function `google.export`, granted to all existing users (manageable per-user from the admin page).
- **OAuth flow**: `POST /albums/{id}/export/google` answers `409 {needs_auth, auth_url}` when the user has no token; the frontend sends the browser to Google and the export auto-resumes on return (`?google_connected=1`).
  - **Identity travels in a one-shot `state`** (10 min TTL), *not* the session cookie: a flow started on the LAN address finishes on the tunnel domain, where that cookie does not exist. `/google/auth/callback` is in `_AUTH_PUBLIC_PATHS` for the same reason.
  - `access_type=offline` + `prompt=consent` are mandatory — without them a repeat authorization returns no refresh token.
  - `invalid_grant` on refresh (revoked token, or the 7-day expiry while the OAuth app sits in "Testing") clears the dead token and re-triggers consent instead of failing forever.
- **What gets uploaded** (`services/google_photos_service.py`):
  - **RAW** (NEF/CR2/ARW/…) → converted to JPEG (a NEF is ~25 MB of someone's Google quota) with our `UserRotation` baked in and EXIF rebuilt: date from `exif_data.DateTimeOriginal`, GPS from the lat/lon columns, plus Make/Model/lens.
  - **Everything else** → uploaded byte-for-byte so the original EXIF survives; Google dates items from EXIF, and a re-encode without it would file every photo under the upload date.
  - **JPEG additionally gets missing EXIF injected** via `piexif.insert()` (APP1 only, pixels untouched): `/geo/assign` and the map's Ctrl+Drag write GPS to the DB columns and never touch the file, so ~29.5k JPEGs would otherwise arrive in Google with no location. Only *missing* values are filled — camera EXIF always wins. HEIC needs none of this (99.7% already carry GPS); PNG is left alone (non-standard EXIF).
  - `piexif.insert()` requires a third argument when handed raw bytes, otherwise it raises instead of returning the image.
- **API**: `GET /google/status`, `POST /google/disconnect`, `GET /google/auth/callback`, `POST /albums/{id}/export/google`, `GET /albums/{id}/export/google/status`, `POST /albums/{id}/export/google/stop`.
- **Progress state is per user** (`dict[user_id]`), unlike the single global `_state` the indexers use — several users may export at once.
- **UI**: "Экспорт в Google Фото" in the album settings menu + a floating progress panel with a link to the created Google album; admin page shows the linked account with an "Отвязать" button.
- **Config**: `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` / `GOOGLE_OAUTH_REDIRECT_URI` in `.env` (app identity, not user data) and passed through `docker-compose.yml`. Redirect URI registered in Google Cloud: `https://<the tunnel domain>/google/auth/callback` (the real one is in the private `.env`) (+ localhost for debugging). Note Google rejects private IPs (192.168.x.x) as redirect URIs — hence the tunnel domain, with `return_url` bouncing the user back to wherever they started.

### GPU Auto-Detect at Boot — up.sh + systemd (Jul 23, 2026)

- **Problem**: the GPU is a temporary card, physically added/removed only across reboots (never hot-plug). Docker does not pass the GPU into a container unless the GPU overlay (`docker-compose.gpu.yml`) is applied, so with a card present but no overlay the app's `CLIP_DEVICE=auto` correctly-but-uselessly resolved to CPU. Forcing the overlay always (via `COMPOSE_FILE` in `.env`) is not an option either: with no card, the nvidia device reservation fails at container start (`nvidia-container-cli: nvml error: driver not loaded`, exit 128).
- **App-level auto-detect already exists**: `config/settings.py` `_resolve_device()` — `CLIP_DEVICE`/`FACE_DEVICE` default to `"auto"`, resolved once at startup to `cuda` if `torch.cuda.is_available()` else `cpu`. This can only see what Docker passed into the container, so the real gap is at the host/Docker level, not the app.
- **Solution — host-side detection at boot**:
  - `up.sh` (repo root, deployed to `/home/photolib/photo_lib/up.sh`): runs `nvidia-smi -L`; if a GPU is present → `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d`, else → `docker compose -f docker-compose.yml up -d`.
  - `photo-lib.service` (repo root → `/etc/systemd/system/`): oneshot unit, `After=docker.service network-online.target`, `ExecStart=/home/photolib/photo_lib/up.sh`, `WantedBy=multi-user.target`. Runs `up.sh` on every boot so the mode is re-evaluated after a card swap.
  - `.gitattributes` added: `*.sh` and `*.service` forced to `eol=lf` (repo is edited on Windows with `core.autocrlf=true`; CRLF would break `/bin/sh` and systemd on the Linux server).
- **Boot reconcile note**: containers use `restart: unless-stopped`, so on boot dockerd first restarts them with their last-baked config, then the systemd unit runs `up.sh` → `docker compose up -d` reconciles to the correct GPU/CPU config (recreates only if the card state changed). Normal reboots (no card change) = config matches = no churn.
- **One-time install (needs root)**: `sudo cp photo-lib.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable photo-lib.service`.
- **Result**: card in + reboot → CUDA; card out + reboot → CPU, container never crashes. No manual `.env` editing or overlay toggling. `CLIP_DEVICE=auto` stays and rides along to the right device.

## Recent Changes (May 2026)

### WiFi Sync — Photo-Date Watermark (May 12, 2026)

- **Problem**: `POST /upload/photo/{user_id}` set `app_user.last_sync_at = NOW()` (server time of upload). If iPhone Shortcut skipped a photo (e.g. iCloud Optimize Storage couldn't fetch full-res in background, or photo's `PHAsset.creationDate` didn't match the filter), the watermark still advanced on subsequent successful photos — the skipped one was permanently filtered out of all future syncs ("Date Taken after `last_sync_at`" excludes earlier photos).
- **Root cause witnessed**: 4 HEIC photos (`IMG_6001-6004`) consistently skipped across multiple `last_sync_at` resets. EXIF `DateTimeOriginal = 2026-05-01 18:37`, but Shortcut filter "Дата съёмки" excluded them while "Время съёмки" (time-only) found them. Diagnostic clue: photos had unusual `HostComputer: iPhone 11` EXIF tag — sign of on-device reprocessing (HDR/AI/edit/re-import) that desynced `PHAsset.creationDate` from EXIF `DateTimeOriginal`. Switching Shortcut filter to "Дата создания" (Date Added) recovered them.
- **Server fix** (`api/main.py` `/upload/photo`):
  - Accepts optional `creation_date` (ISO 8601) from any of: query param, `X-Photo-Creation-Date` header, or multipart form field
  - Parses via `datetime.fromisoformat()`, supports `Z` and `+HH:MM` offsets; if tz-aware, drops tzinfo to preserve iPhone's wall-clock time (Shortcut compares against naive local "Date Taken")
  - **EXIF fallback**: if `creation_date` param missing/invalid, reads `DateTimeOriginal` (tag 0x9003 in EXIF SubIFD 0x8769) directly from the just-saved file via PIL — works for HEIC (`pillow_heif.register_heif_opener()`), JPG, PNG. Falls back to main IFD `DateTime` (0x0132). Parsed from EXIF format `"YYYY:MM:DD HH:MM:SS"`.
  - SQL: `last_sync_at = GREATEST(COALESCE(last_sync_at, :ts), :ts)` — watermark moves forward only, and only up to the photo's own date (not server `NOW()`)
  - Falls back to `NOW()` only when both `creation_date` param AND EXIF DateTimeOriginal are unavailable (e.g. screenshots without EXIF)
  - Response includes `creation_date` echo and `creation_source` (`"param"` / `"exif"` / `null`) for debugging
- **Client side (iPhone Shortcut)**: in "Получить содержимое URL" for upload, append `?creation_date=<Date Created магическая переменная>` to URL, OR add header `X-Photo-Creation-Date` with the same value. Shortcut emits ISO 8601 automatically.
- **Result**: a photo that failed to send in batch N stays "before watermark" only by the bounds of its own creation date, so the next successful sync of newer photos won't skip past it. Combined with switching Shortcut filter to "Дата создания" (Date Added), eliminates the permanent-skip class of bugs.

### WiFi Sync — Dateless Photos No Longer Reset the Watermark (Aug 26, 2026)

- **Symptom**: whole days of photos never reached the server — a four-day hole (Aug 20-23) appeared in the middle of a heavily-shot trip, and the photos were never re-offered by the iPhone Shortcut afterwards.
- **Cause**: `/upload/photo/{user_id}` set `last_sync_at = NOW()` whenever a photo's date could not be determined (no `creation_date` param **and** no EXIF `DateTimeOriginal`) — typically screenshots and forwarded images, which carry no EXIF. `NOW()` is far ahead of every photo still queued behind it, so one such file mid-batch pushed the watermark past everything not yet uploaded, and the Shortcut's "Date Created after last_sync_at" filter then excluded them permanently. **Sorting the Shortcut's queue does not help** — `NOW()` ignores queue order entirely. 142 of one user's 4538 synced photos were dateless, i.e. 142 chances to lose the tail of a batch.
- **Fix**: when the date is unknown the watermark is now **left untouched** (with a WARNING logged). An undated photo says nothing about how far the sync has progressed, so advancing the watermark on it is unjustified; re-offering that file on the next run is harmless because the byte-level dedup skips it.
- **Verified live**: a dateless upload leaves `last_sync_at` unchanged and logs `last_sync_at left untouched`; before the fix the same upload moved it to the current time.
- **Dedup is unaffected and confirmed working**: deterministic path keyed on the photo's own date, then a length + SHA1 comparison against the file already at that path → `{"status": "duplicate"}`, nothing written, no DB row. Note the watermark **is** still advanced for duplicates (by the photo's own date), which is what lets a re-sync walk forward through an already-synced range without re-storing anything.
- **Recovery note**: rolling the watermark back re-offers everything after it. Photos already on the server are skipped, but the phone still transfers each file before the server can compare bytes — so a months-long rollback means many GB over WiFi even though nothing is duplicated.

### WiFi Sync — Overlap, and the Same Shot in Another Version (Dec 27, 2026)

- **Symptom**: every sync run lost what was taken within about a minute after the last synced photo (42 of 56 gaps since May); the server saw only 200s, the phone never sent them. The Shortcut's "after" filter behaves as if the date were a minute later.
- **Fix**: `GET /upload/sync/{user_id}` returns the watermark **minus 2 minutes** (`_SYNC_OVERLAP`); `app_user.last_sync_at` itself is unchanged. The last photos are therefore sent again on every run.
- **Dedup by shot, not only by bytes** (`services/storage.py` `find_same_shot`): the Shortcut sends the EDITED version (crop, portrait blur), the file on the server may be the full original. Same `DateTimeOriginal` + `SubSecTimeOriginal` (2 ms tolerance, an edit may round it) + camera model = the same shot, nothing stored. Burst frames differ in the milliseconds. Checked on 2004 pairs of original / edited. A copy the user made and edited on the phone counts as the same shot too.
- **The trash is looked into**: a photo moved to `TRASH_DIR` does not come back with the overlap. Undated files are also looked for in last month's folder (their folder is the upload month).
- Test: `tests/test_wifi_sync.py` (throwaway Postgres).

### Document Photo Tool (Sep 2, 2026)

- **Goal**: prepare a passport-style photo from an archive photo, driven from the AI chat in the lightbox. Poland only for now (karta pobytu, MOS upload + 35x45 mm print), built to extend.
- **Specs live as data** in `config/document_photo_specs.py` — adding a country/document is adding a dict entry, no code change. Every number carries `source` (where, when, how trusted) so the assistant can say "это со вторичных источников", and `calibration` recording what was measured against a real accepted output.
- **Geometry is anchored on the MOS editor's own two guides**, `Czubek glowy` at 11.0% from the top and `Podbrodek` at 87.5% (5.6 mm from the bottom), 76.5% = 34.4 mm between them — measured off editor screenshots, ~0.5 mm precision. Head is therefore crown-to-chin: the crown from the u2net mask (hair included, restricted to a band around the face so a raised hand cannot pass for the crown), the chin from the bbox. Two failures got us here: measuring the head with the bbox alone leaves the hair out and gives 37 mm heads (norm 32-36) with 1.8 mm of clearance; and anchoring the frame vertically on the eye line (58.7%, calibrated from one accepted output) put the whole head ~2 mm above BOTH guides when loaded back into the editor. Anchoring on the crown pins both at once — verified 4.84 mm vs their 4.95 mm. Where the eye lands is now reported, not enforced: no checked source for a Polish 35x45 eye-line tolerance was found, and an invented one only fired false warnings. Horizontal centring is nose-weighted (`0.7*nose + 0.3*eye_mid`) — on a slightly turned head the bbox centre drifts off the face axis.
- **Segmentation**: `u2net.onnx` run directly on the already-installed `onnxruntime`, mounted at `/models` (volume `doc_models`; the file was copied in to skip a 176 MB download). **`rembg` must not be added** — it pulls pymatting→numba→numpy 2.x against the project's `numpy<2` pin. Mask is clamped `(m-0.02)/0.96` so the background composites to exactly 255 and the halo shrinks.
- **The cut-out comes from its own service since Dec 24, 2026** (`services/matting_service.py`, compose service `matting`, not published): BEN2 finds the person, ViTMatte refines the border down to single hairs. u2net sees the whole photo as 320x320 and shaved the hair; it still gives the crown and is the fallback. About 42 s per photo on the CPU, peak 3.9 GB, so it cannot live inside the api (8 GB cap): each model runs in a child process that exits, idle the container takes ~20 MB. It refuses below `MATTING_MIN_FREE_MB` (6500) of free host memory. Any refusal or failure = the u2net cut plus a warning, `hair_kept: false` in the report, not cached, so the next turn tries again. The fine mask is cached per photo: later edits take ~1 s. The old wall colour is taken out of half-transparent hair (`_foreground`, blur fusion). Models (~330 MB, pinned revision + sha256) are downloaded into the `doc_models` volume on the first start.
- **Deploy**: `docker compose ... build api matting` and `up -d --no-deps matting` next to the api.
- **Background replacement is opt-in** (`remove_background`, default false; the assistant sets it only on an explicit request). The mask is always computed — the crown is read off it — but replacing the background takes the matting service about 45 s on the first turn. The report therefore measures two independent things: `background_whiteness` (how close to the required colour) and `background_spread`/`background_even` (shadows, gradient). Conflating them labelled a perfectly even beige wall "неоднородный", which is simply false; now the assistant can say "ровный, но не белый" and offer the swap.
- **Corrections are tone-only** (no retouch, no CLAHE — the specs forbid it and a fixed aggressive setting looks unnatural): illumination flattening, contrast, brightness, white balance. White balance is **white-patch estimated outside the face** — grey-world on the face literally greys out skin, which is not neutral. `light` defaults to `clip(unevenness*1.5, 0, 0.6)`.
- **Order of operations is a 100x performance fact**: crop and downscale to the output size FIRST, correct after. The illumination blur uses a sigma proportional to the face, so on a full-resolution 12 MP original that is a ~1000px-sigma convolution — 117 s per render. On the 684x883 crop the whole render is ~1 s (6.6 s cold including load/detect/segment). The field is low-frequency, so nothing is lost.
- **Delivery**: the preview is returned as a URL and deliberately kept OUT of `conversation_history` — re-sending a ~1500-token image every "усиль контраст" turn costs more than it is worth. The trade-off is explicit: the user judges the picture, the model steers by parameters and the numeric report. The last draft's parameters are restated in the system prompt so edits are relative. Detection + segmentation are cached per file (~30 min), so an edit turn only redoes the cheap part.
- **Two tools** in `/ai/photo-chat`: `prepare_document_photo` (profile + 4 adjustments + tilt fix) and `finalize_document_photo` (`save` | `download`). The finalize tool exists because "сохрани"/"скачай" must work as words — an earlier version only had buttons and the assistant kept telling the user to press a button that a stale cached JS had not rendered. A download cannot be started server-side, so it comes back as `action: {type: "download", url}` and the browser follows it.
- **Save** writes to `_DOCUMENTS/{user_id}/{YYYY-MM-DD}/`, then indexes CLIP and faces **inline** (not waiting for a batch) and tags it with the system tag `document`. Use `get_face_indexer()`, never the `face_indexer` global — on a fresh container the global is still None and faces get silently skipped.
- **Static files now revalidate** (`RevalidatingStaticFiles` sets `Cache-Control: no-cache`). The shared JS components are edited in place through a bind mount with no build step and no hashed filenames; plain `StaticFiles` sends no Cache-Control, so browsers cached `photo_ai_chat.js` heuristically and served a stale copy long after deploy — which is what hid the preview card.
- **Report fields must be coerced with `float()`/`bool()`** — they derive from numpy scalars, and a single `np.float32`/`np.bool_` makes the whole `/ai/photo-chat` response unserialisable.
- **RBAC**: section `documents`, assignable function `documents.create` (`sql/migrate_add_documents.sql`), granted to all existing users. Tunnel access allowed.
- **Not implemented**: head-contour validation (cut hair / cut ear / halo are official rejection reasons), glasses / expression / gaze checks are left to the vision model in prose.

### Dateless Photos Get the Index Date (Oct 28, 2026)

- **Problem**: photos without EXIF date (saved from Telegram, screenshots) were stored with `photo_date = NULL` and sank to the end of every date-sorted view (`NULLS LAST`), so a freshly added photo was effectively invisible in the timeline.
- **Fix** (`services/indexer.py`, INSERT path): when EXIF has no date, `photo_date` is set to the indexing time (`datetime.now()`, naive local time like EXIF dates). New photos now appear first in date-sorted results.
- Only new records are affected; existing `NULL` dates stay as they are, and a date already in the DB is never overwritten on re-index with another model.

## Recent Changes (November 2026)

### Search Fixes: Similar 500, Translation, Short Queries (Nov 19, 2026)

- **Context**: the web UI and the bot search via the AI assistant, which sends an English 5-15 word `clip_prompt` with `translate=false`. Most of what broke only showed on paths that bypass it (raw API, results.html search box, AI fallback), or on short queries.
- **`GET /search/similar/{id}` → 500 for every non-admin call** (tunnel, bot, anything without `include_hidden=true`), broken since Mar 1, 2026: the query aliased `photo_index` as `pi`, but `_HIDDEN_SUBQUERY` references `photo_index.image_id`, which an alias hides. Alias dropped. Rule: shared filter helpers assume the table is unaliased.
- **Translation**: the free Google endpoint behind `deep-translator` rejects every request from the server (`TooManyRequests`, IP-level block), so Russian went to CLIP untranslated. The English-only ViT models turn Cyrillic into a garbage embedding that still scores 0.31-0.33 on ~130 photos — "на море" found photos near home. Now `translate_query()` is async: Google in a thread, **Claude fallback** (`ANTHROPIC_MODEL`), LRU cache (1000), ASCII queries skipped. If Cyrillic still remains, multi-model search runs with **SigLIP only** (`MULTILINGUAL_CLIP_MODELS`).
- **Short queries came back empty** ("beach" → 0, "seaside" → 0, "in the forest" → 1, anything with a person filter → 0). Measured on 101k photos with ground truth from GPS (photo taken on the Baltic/Rimini coast, base rate 2.9%) and format (PNG ≈ screenshot):
  - short queries rank well in every model ("beach": 43-67% coastal in the top 100), but score lower than long prompts, and the absolute floors + slider were calibrated on long prompts;
  - meaningless text reaches the same best cosine as real queries in all 4 models, and a per-query z-score does not separate them either — **no absolute score can tell "no match" from "weak prompt"**.
  - Fix: no absolute floors in search (`noise_floors=False` default; admin CLIP→tag keeps them because it writes data); depth controlled by the RRF rank cutoff; **badge and slider are relative to the query's best match** (RRF score / best; UI colours ≥40% green, ≥20% amber).
  - End-to-end through the live API: mean precision @10/50/100 **0.33/0.30/0.28 → 0.48/0.42/0.39**, no empty results. Trade-off: "at the sea" @10 0.90 → 0.56 (ViT votes the floors used to drop); a ViT-only-floors variant was simulated — equal on average (0.59/0.57/0.55 vs 0.55/0.59/0.58), wins "at the sea", loses "seaside", so not adopted.
- Data note: ~13k photos carry bogus GPS (latitude −83/−84, "Antarctica") — exclude them from any GPS-based evaluation.

### Memories: on this day (Nov 23, 2026)

- **`GET /memories/on-this-day`** (`date=YYYY-MM-DD` default today, `per_year` 6, `min_total` 12, `max_window` 7): photos of the same month-day from earlier years, grouped by year (newest first).
  - Excluded: `is_hidden`, system tags (documents), `index_failed`, PNG/GIF (screenshots here) and images under 480 px on the short side.
  - `exclude_tags` (names, comma separated, case-insensitive): photos with these tags are left out too (non-system tags like `aero`, `документы`). `require_gps=true`: only real coordinates - not missing, not 0,0, not |latitude| > 75 (the bogus "Antarctica" ones).
  - Fewer than `min_total` candidates on the exact day - the window widens to ±1, ±3, ±7 days (`window_days` in the answer).
  - Per year: photos with recognised people first, at least 20 min apart (no bursts of one scene), then in time order.
  - Each photo: `image_id, photo_date, width, height, rotation, people` (person names from faces).
- **`GET /memories/feed`** (`before` ISO cursor default now, `limit` 60, `min_gap` 30 min, same `exclude_tags` / `require_gps`): photos newest first, one per moment (bursts thinned to one per `min_gap`), `next_before` to page on. Eva runs it when the day's selections are used up, so the slideshow never ends.
- Consumer: Eva (new_alisa) shows it as the TV slideshow when she is idle. Measured on the live DB: 23 Nov = 84 photos over 8 years, the ±1 day query 108 ms (index on `photo_date`, `to_char` filter).

### GPU sharing: idle unload, indexing gets the GPU (Nov 23, 2026)

- The 8 GB GPU is shared with Eva (voice assistant): her local router (llama.cpp, ~3.2 GB). photolib held ~3.7 GB idle (3 CLIP models + InsightFace), the GPU was full.
- **Search on the CPU, the GPU only for indexing** (`SEARCH_DEVICE`, default `cpu`):
  - Search-side models (`clip_embedders` cache, default `clip_embedder`, `face_embedder` / `get_face_indexer()`) load on `SEARCH_DEVICE`. One query text or one photo is fast on the CPU - search ran there before the host had a GPU.
  - `CLIP_DEVICE` / `FACE_DEVICE` (auto = cuda) are the indexing devices. CLIP reindex (`_run_reindex`, `_run_files_reindex`) reuses a loaded embedder only if it is already on that device (`_index_embedder`), else `IndexingService` loads its own GPU copy. Face reindex runs on its own `_face_gpu_indexer` (status/stop endpoints read it while it runs).
  - When indexing ends the GPU copy is dropped and `_free_gpu()` empties the CUDA cache, so the GPU is free outside indexing.
- **Idle unload**: `MODEL_IDLE_UNLOAD_MIN` (settings, default 10, 0 = off).
  - With no model request for that long and no indexing of any kind (`_indexing_now()`: reindex, phash, faces, auto-assign, index-all, cache warm), all search models leave memory (`_unload_idle_models`).
  - The `model_use_middleware` marks requests that need models (`_MODEL_PATH_PREFIXES`: search, faces, ai, reindex, duplicates, persons, map search, upload, documents, admin index/models) and brings the default CLIP model back if it was unloaded. Other models load lazily (`get_clip_embedder`, `get_face_indexer`).
  - Cost: the first search after a pause waits for the load (seconds).
- **`GET /admin/gpu/busy`** -> `{indexing, tasks, models_unloaded}`. Eva's gpu-arbiter (new_alisa `services/gpu-arbiter`) polls it: while photolib indexes, it stops Eva's GPU containers (`eva-router`), so indexing gets the whole GPU; after, it starts them again.

### Gentle GPU mode for indexing (Dec 22, 2026)

- **Problem**: indexing kept the GPU at 100 % (82 °C, fan 100 %; another card in the case blocks its airflow).
- **`services/gpu_throttle.py`**: CLIP indexing runs in bursts of `GPU_BURST_SIZE` (2) images, then sleeps so that the GPU works about `GPU_DUTY_PCT` (30) % of the time. At `GPU_TEMP_LIMIT` (70 °C) it pauses until 5° cooler, at most 30 s per burst.
- `.env`: `GPU_DUTY_PCT=100` = full speed, `GPU_TEMP_LIMIT=0` = no temperature pause; recreate `api` (and `cloudflared`) after a change.
- Embeddings are the same as at full speed (min cosine 0.9999999 on 64 photos, bursts of 4 against 16).
- **Faces on the GPU again**: `insightface` pulled in the CPU-only `onnxruntime` over `onnxruntime-gpu`, and 1.32 needs CUDA 13 (the image has 12.4), so faces silently ran on the CPU. The Dockerfile now removes both and installs `onnxruntime-gpu==1.23.2` (CUDA 12). On 48 photos: 11.9 img/s against 3.5 on the CPU, the same 39 faces. `FaceEmbedder.on_gpu` tells the real device (a warning is logged on a fallback); faces are throttled only on the GPU.

### Search confidence, repeats, dates without EXIF (Dec 23, 2026)

- **SigLIP text padding**: the text went in with `padding=True`, the model is trained on `padding="max_length"`. "screenshot" precision@50 0.14 → 0.96. Images are not affected, no reindex needed (`CLIPEmbedder._text_inputs`).
- **Absolute score**: with the padding fixed SigLIP's own sigmoid probability means the same for every query (`match_probability`). `services/search_scoring.confidence()` turns it into the share of right photos measured by eye. This replaces the Nov 19 conclusion "no absolute score".
  - The order is still the RRF fusion of 4 models; confidence decides whether to show a photo (`min_confidence`, default 0.20, = `similarity_threshold` of a `multi_model` search). "man playing guitar" 167 → 14 photos, "sumo wrestlers" → nothing. Meaningless words still find something.
  - `SearchResult.confidence` is what the badge shows, `similarity` only orders one list.
- **Filters**: `hnsw.iterative_scan = strict_order` next to `ef_search` (`_set_ef_search`): the index is read until LIMIT rows pass the filters (was 80-470 of 500). `/map/search` obeys person / date / format, `/search/person-clip` leaves hidden photos out.
- **Repeats**: `group_repeats()` - cosine ≥ 0.97 at any time, or ≥ 0.90 within 5 min; PNG never. They stay in the answer with `repeat_of`, do not use up `top_k`; the UI never selects a folded one.
- **Dates without EXIF** (`services/photo_date.py`): folder period first, then file name / file time if they agree with it, index time last. Source in `exif_data.PhotoDateSource` (`filename`, `folder`, `mtime`, `index_time`), shown as approximate; `folder` dates are left out of "on this day". Existing rows are not touched.
- **Indexing**: EXIF rotation applied before embedding (JPEG; HEIC and RAW were fine); a file replaced in place (size changed) gets its embeddings and pHash reset and is indexed again, faces stay; a failed GPU batch is retried file by file instead of ending the run.
- Tests: `tests/test_search_scoring.py`.

### Mistral instead of four models (Dec 23, 2026)

- **`CLIP_MODEL=Mistral`** (.env): search uses `clip_embedding_mistral` alone (`_search_models`). Any of the older names = the four older models fused as before; their columns and indexes are kept for that way back, but new photos get only Mistral vectors unless the older models are ticked in the admin page.
- On 12 queries judged by eye Mistral found 79 right photos of 112, the fused four 71, SigLIP 2 69; Russian without translation 71. Small sample.
- With one model that has an absolute score there is no fusion and no rank cutoff: `min_confidence` alone cuts the list. `services/search_scoring.py` holds its cosine -> confidence table and repeat thresholds.
- **Model code**: `trust_remote_code` at a pinned revision that was read (no network, no file writes). Raise the revision only after reading the new code.
- **Memory**: only the image half goes to the GPU (0.8 GB). On the CPU the halves become float32 on first use: the host has no AVX2 / bf16. `MALLOC_ARENA_MAX=2` saves ~2 GB with decoding threads.
- **Decode ahead**: the next batch is decoded while the GPU works (`CLIPEmbedder.prefetch`). HEIC decodes at ~10/s on 8 threads, that is the ceiling, not the GPU. Photos are reduced to >= 896 px (JPEG draft, RAW half size) before the model's own resize to 448.
- **Postgres**: `shared_buffers` 2 GB, `maintenance_work_mem` 1 GB, `shm_size` 2 GB for the parallel HNSW build (docker-compose.yml). Migration: `sql/migrate_add_mistral.sql`.

### Fixes after a code review (Dec 24, 2026)

- **Rights fail closed**: an API route missing from `_FUNCTION_ROUTES` is admin-only (`_UNMAPPED_FUNCTION`). A new endpoint for ordinary users needs a rule there, `tests/test_api_guards.py` fails without one. `/photos/move-to-trash` and `/reindex` used to be open to any user; both are also closed through the tunnel.
- **Indexing reports failures**: `_load_index_embedder()` waits up to `GPU_WAIT_SECONDS` (90) for GPU memory taken by others, then raises. A failed queue task goes to `failed` in `/admin/index-all/status` and is red on the admin page. Before, "CUDA out of memory" ended as "done, 0 photos".
- **Event loop**: slow searches run in the thread pool, so `/health` answers in ms while they work. Models are therefore used from several threads: locks in `clip_embedder`, `face_embedder` and `_model_load_lock`. Do not call a model straight from an `async def`.
- **Similar photos** use the HNSW index (3.4 s -> 0.05 s): the query vector must be a scalar subquery, a join makes Postgres scan the table. With a tag filter the comparison is exact (`+ 0` in ORDER BY): the index lost 14 of 50 results there.
- **Map search** applies date, format and person filters before taking the best 500, and the page reuses found ids only for the same filters inside the same area.
- **Memory**: the api container has 8 GB and no swap. `malloc_trim` runs when indexing frees its models (0.3-0.5 GB). Never run tests against the live api: an OOM kill also breaks the tunnel.

## Not Implemented

- Video file indexing — detected and skipped

### A place is searched by albums too (Dec 31, 2026)

- `set_bounds` of the search assistant carries `album_ids` (it gets the list of albums the asker sees); they come out as `place_album_ids`, the place's name as `place`.
- `/search/text` takes `place_album_ids` with the bounds: photos of these albums without coordinates (NULL or 0,0) pass the geo filter. A photo placed elsewhere does not. Ids of albums the caller may not see are ignored.
- Used by the search page, the Telegram bot and the voice assistant. Test: `tests/test_geo_filters.py` (throwaway Postgres).
