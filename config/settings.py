import os
from typing import Optional
from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Конфигурация приложения"""
    
    model_config = ConfigDict(
        extra='ignore',
        env_file='.env',
        env_file_encoding='utf-8'
    )
    
    # PostgreSQL (используем psycopg вместо psycopg2)
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", 
        "postgresql+psycopg://postgres:password@localhost:5432/smart_photo_index"
    )
    
    # CLIP модель (HuggingFace transformers)
    CLIP_MODEL: str = "Mistral"  # или SigLIP, ViT-L/14, ViT-B/16, ViT-B/32 (тогда поиск идёт по этим четырём вместе)
    # CLIP_DEVICE / FACE_DEVICE - устройство ИНДЕКСАЦИИ ("auto" = GPU, если есть).
    # Поиск (текст -> эмбеддинг, лицо на одном фото) идёт на SEARCH_DEVICE (CPU):
    # GPU делят другие сервисы (голосовой ассистент: роутер), photolib берёт его
    # только на время индексации, а они на это время уступают (GET /admin/gpu/busy).
    CLIP_DEVICE: str = "auto"
    SEARCH_DEVICE: str = "cpu"
    # Минут без запросов к моделям (и без индексации) - после этого поисковые модели
    # (CLIP и InsightFace) выгружаются из памяти; следующий запрос загрузит их снова.
    # 0 - не выгружать.
    MODEL_IDLE_UNLOAD_MIN: int = 10

    # Gentle GPU mode while indexing (services/gpu_throttle.py).
    GPU_DUTY_PCT: int = 30      # share of the time the GPU may be busy; 100 = full speed
    GPU_BURST_SIZE: int = 2     # images per CLIP burst between the pauses
    GPU_TEMP_LIMIT: int = 70    # °C: at this and above, pause until it cools down; 0 = off

    # InsightFace (face detection and embedding)
    FACE_MODEL: str = "buffalo_l"  # InsightFace model name
    FACE_DEVICE: str = "auto"  # "auto" = определить GPU автоматически, или "cuda"/"cpu"
    FACE_DET_SIZE: tuple = (640, 640)  # Detection input size
    FACE_MIN_SCORE: float = 0.65  # Minimum detection confidence
    FACE_BATCH_SIZE: int = 8  # Batch size for face indexing

    # Face similarity thresholds
    FACE_SIMILARITY_THRESHOLD: float = 0.6  # For auto-assignment
    FACE_SEARCH_THRESHOLD: float = 0.5  # For search results
    
    # Мониторинг файловой системы
    PHOTO_STORAGE_PATH: str = os.path.expanduser("~/Pictures")
    # Extra disks, mounted as subfolders of PHOTO_STORAGE_PATH. A live one is never
    # empty; an empty or unreadable one is treated as offline (see services/storage.py).
    EXTRA_STORAGE_DIRS: list = ["/photos/SSD1", "/photos/SSD2"]
    # Where the phones' Wi-Fi sync writes. Unset or offline -> <storage>/_WIFI_SYNC
    WIFI_SYNC_DIR: Optional[str] = None
    MONITORING_INTERVAL: int = 30000  # секунды (500 минут)
    SUPPORTED_FORMATS: list = [".heic", ".heif", ".jpg", ".jpeg", ".png", ".nef", ".cr2", ".arw"]
    
    # Обработка изображений
    IMAGE_MAX_SIZE: tuple = (1024, 1024)
    BATCH_SIZE_CLIP: int = 16  # Уменьшено для стабильности на Windows (TDR timeout)
    
    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_DEBUG: bool = False
    
    # Логирование (в Docker: /logs/app.log через bind mount)
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Optional[str] = None  # задаётся через .env
    
    # Корзина для удалённых файлов
    TRASH_DIR: str = "/.trash"
    
    # Папка для дубликатов (отдельно от обычной корзины)
    DUPLICATES_DIR: str = "/.photo_duplicates"

    # Кэширование
    CACHE_EMBEDDINGS: bool = True
    CACHE_DIR: str = "cache"
    THUMB_CACHE_DIR: str = "/.thumb_cache"

    # Gemini AI Assistant (legacy — kept so an existing .env still parses)
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-3.5-flash"

    # Claude AI Assistant (search/map assistants, CLIP prompt, photo vision chat)
    ANTHROPIC_API_KEY: Optional[str] = None
    ANTHROPIC_MODEL: str = "claude-sonnet-5-6"

    # Auth / Session
    SESSION_TIMEOUT_MINUTES: int = 30

    # Google Photos export (OAuth web client, per-user tokens stored in app_user)
    GOOGLE_CLIENT_ID: Optional[str] = None
    GOOGLE_CLIENT_SECRET: Optional[str] = None
    GOOGLE_OAUTH_REDIRECT_URI: str = "http://localhost:8000/google/auth/callback"


def _resolve_device(requested: str) -> str:
    """Определить устройство: auto → cuda если GPU доступна, иначе cpu"""
    if requested != "auto":
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


settings = Settings()

# Резолвим "auto" → "cuda"/"cpu" один раз при старте
settings.CLIP_DEVICE = _resolve_device(settings.CLIP_DEVICE)
settings.FACE_DEVICE = _resolve_device(settings.FACE_DEVICE)
settings.SEARCH_DEVICE = _resolve_device(settings.SEARCH_DEVICE)
