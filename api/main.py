"""REST API для поиска в индексе фотографий"""

import asyncio
import logging
import logging.handlers
import datetime
import json
import gzip
import os
import secrets
import threading
import time
from collections import OrderedDict
from fastapi import FastAPI, Request, UploadFile, File, Query, Body, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.routing import Route
from fastapi.responses import Response, JSONResponse, RedirectResponse, HTMLResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from typing import Dict, List, Optional, Tuple
import sys
from pathlib import Path
from PIL import Image
import httpx
from urllib.parse import urlencode, quote

# Добавить корневую папку в путь
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import text
from config.settings import settings
from db.database import DatabaseManager, PhotoIndexRepository
from services.search_scoring import DEFAULT_MIN_CONFIDENCE

# Настройка логирования: консоль (WARNING+) + файл (INFO+)
def setup_logging():
    """Настроить логирование для API: консоль + файл"""
    log_level = getattr(logging, settings.LOG_LEVEL)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    root_logger = logging.getLogger()
    
    # Проверить, не настроено ли уже логирование
    if root_logger.handlers:
        return
    
    root_logger.setLevel(log_level)

    # Консоль (только WARNING+)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Файл (все уровни) с ротацией
    if settings.LOG_FILE:
        log_dir = Path(settings.LOG_FILE).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            settings.LOG_FILE,
            maxBytes=50*1024*1024,  # 50MB
            backupCount=3,
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Заглушить шумные библиотеки
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

setup_logging()
logger = logging.getLogger(__name__)

# Опциональные импорты
try:
    from services.clip_embedder import CLIPEmbedder
    HAS_CLIP = True
except ImportError:
    HAS_CLIP = False
    logger.warning("CLIP embedder not available")

# Переводчик для русских запросов
try:
    from deep_translator import GoogleTranslator
    translator = GoogleTranslator(source="auto", target="en")
    HAS_TRANSLATOR = True
    logger.info("Translator initialized (auto -> en)")
except ImportError:
    translator = None
    HAS_TRANSLATOR = False
    logger.warning("deep-translator not available, queries won't be translated")

# Face detection и person management
try:
    from services.face_embedder import FaceEmbedder
    from services.face_indexer import FaceIndexingService, FaceRepository
    from services.person_service import PersonService
    HAS_FACE_DETECTOR = True
except ImportError as e:
    HAS_FACE_DETECTOR = False
    logger.warning(f"Face detection not available: {e}")

# Инициализация FastAPI приложения
app = FastAPI(
    title="Smart Photo Indexing API",
    description="API для поиска фотографий по тексту, изображению и лицам",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import re as _route_re

# ==================== Auth middleware ====================

SESSION_TIMEOUT_MINUTES = settings.SESSION_TIMEOUT_MINUTES
LOGIN_PASSWORD_TTL_MINUTES = 10
LOGIN_PASSWORD_MIN_INTERVAL_SECONDS = 60

# Пути, публично доступные без токена (auth bootstrap)
_AUTH_PUBLIC_PATHS = {
    "/health",
    "/auth/session",
    "/auth/check",
    "/auth/logout",
    "/auth/me",
    "/auth/request-password",
    "/auth/login",
    "/login.html",
    # OAuth callback: Google redirects the browser here. A flow started on the
    # LAN address lands on the tunnel domain without a session cookie, so the
    # user is identified by the one-shot `state` instead.
    "/google/auth/callback",
}

# Пути, заблокированные через Cloudflare tunnel (403 даже для авторизованных)
_TUNNEL_BLOCKED_PATHS = {"/admin.html", "/geo_assign.html", "/duplicates.html",
                         "/reindex", "/photos/move-to-trash"}
_TUNNEL_BLOCKED_PREFIXES = (
    "/admin/", "/reindex/", "/faces/reindex", "/phash/reindex",
    "/phash/pending", "/phash/update", "/cleanup/", "/scan/", "/files/", "/geo/assign",
)
_TUNNEL_BLOCKED_METHODS = {
    ("POST", "/photos/delete"),
    ("DELETE", "/duplicates"),
    ("DELETE", "/duplicates/phash"),
}

# ==================== Section-based RBAC ====================

# Sections that don't require permission check (always allowed)
_PUBLIC_SECTIONS = frozenset({"auth", "health", "images"})

# What a route missing from the list below needs: no user can hold it, so only an admin
# (or the LAN) gets through. A new endpoint is closed until somebody maps it.
_UNMAPPED_FUNCTION = "admin_only"

# Route → function mapping: list of (http_method, path_regex, function_code)
# Method "*" matches any HTTP method
# Checked in order — first match wins (most specific patterns first)
_FUNCTION_ROUTES = [
    # --- Public functions ---
    ("*",    r"^/auth/",                          "auth"),
    ("GET",  r"^/health$",                        "health"),
    ("GET",  r"^/models$",                        "health"),
    ("GET",  r"^/stats$",                         "health"),
    ("GET",  r"^/image/",                         "images"),

    # --- Assignable functions ---
    # Face search (must be before general /search/)
    ("POST", r"^/search/face",                    "face_search.search"),
    # Search
    ("POST", r"^/search/text$",                   "search.text"),
    ("POST", r"^/search/image$",                  "search.image"),
    ("GET",  r"^/search/similar/\d+$",            "search.image"),
    ("POST", r"^/search/person-clip$",            "search.text"),

    ("GET",  r"^/timeline/",                      "timeline.view"),
    ("GET",  r"^/memories/",                      "timeline.view"),

    # Tags
    ("GET",  r"^/tags$",                          "tags.view"),
    ("GET",  r"^/photo/\d+/tags$",                "tags.view"),
    ("POST", r"^/tags$",                          "tags.manage"),
    ("DELETE", r"^/tags/\d+$",                    "tags.manage"),
    ("POST", r"^/photo/\d+/tags$",                "tags.manage"),
    ("DELETE", r"^/photo/\d+/tags$",              "tags.manage"),
    ("POST", r"^/photos/tags/bulk$",              "tags.manage"),

    # Google Photos export — must precede the broader /albums rules below,
    # otherwise these paths would be checked as albums.view / albums.manage
    ("*",    r"^/albums/\d+/export/google",       "google.export"),
    ("*",    r"^/google/",                        "google.export"),

    # Albums
    ("GET",  r"^/photo/\d+/albums$",              "albums.view"),
    ("GET",  r"^/albums",                         "albums.view"),
    ("POST", r"^/albums/\d+/",                    "albums.manage"),
    ("DELETE", r"^/albums/\d+/",                  "albums.manage"),
    ("POST", r"^/albums$",                        "albums.manage"),
    ("PUT",  r"^/albums/\d+",                     "albums.manage"),
    ("DELETE", r"^/albums/\d+$",                  "albums.manage"),

    # Photos
    ("GET",  r"^/photo/\d+$",                     "photos.view"),
    ("POST", r"^/photo/\d+/rotate$",              "photos.rotate"),
    ("POST", r"^/photo/\d+/update$",              "photos.rotate"),
    ("POST", r"^/photos/delete$",                 "photos.delete"),
    ("POST", r"^/photos/move-to-trash$",          "photos.delete"),

    # Faces
    ("GET",  r"^/faces/\d+/thumb$",               "faces.view"),
    ("GET",  r"^/faces/stats$",                   "faces.view"),
    ("GET",  r"^/photo/\d+/faces$",               "faces.view"),
    ("POST", r"^/photo/\d+/faces/reindex$",       "faces.reindex"),
    ("POST", r"^/photo/\d+/faces/auto-assign$",   "faces.reindex"),
    ("POST", r"^/faces/reindex$",                 "faces.reindex"),
    ("GET",  r"^/faces/reindex/status$",          "faces.reindex"),

    # Map
    ("GET",  r"^/map/stats$",                     "map.view"),
    ("POST", r"^/map/clusters$",                  "map.view"),
    ("GET",  r"^/map/photo-location/\d+$",        "map.view"),
    ("GET",  r"^/map/photos",                     "map.photos"),
    ("POST", r"^/map/search$",                    "map.search"),

    # Persons
    ("GET",  r"^/persons/\d+/photos",             "persons.view"),
    ("GET",  r"^/persons",                        "persons.view"),
    ("POST", r"^/persons/\d+/",                   "persons.manage"),
    ("POST", r"^/persons$",                       "persons.manage"),
    ("POST", r"^/persons/(relations|maintenance|auto-assign-all)", "persons.manage"),
    ("DELETE", r"^/persons/relations/\d+$",       "persons.manage"),
    ("DELETE", r"^/persons/\d+$",                 "persons.manage"),
    ("PUT",  r"^/persons/\d+",                    "persons.manage"),

    ("*",    r"^/ai/",                            "ai.assistant"),
    ("*",    r"^/documents/",                     "documents.create"),
    ("GET",  r"^/books/",                         "books.view"),

    # Upload (no auth, user_id in path)
    ("POST", r"^/upload/photo/\d+$",              "photos.upload"),
    ("POST", r"^/upload/indexed$",                "photos.upload"),
    ("GET",  r"^/upload/sync/\d+$",               "photos.upload"),

    # --- Admin-only functions ---
    ("*",    r"^/geo/",                           "geo"),

    ("POST", r"^/reindex/stop$",                  "admin_queue"),
    ("POST", r"^/faces/reindex/stop$",            "admin_queue"),
    ("POST", r"^/reindex(/|$)",                   "indexing"),
    ("GET",  r"^/reindex/",                       "indexing"),
    ("GET",  r"^/files/unindexed",                "indexing"),
    ("POST", r"^/cleanup/",                       "indexing"),
    ("*",    r"^/scan/",                          "indexing"),

    ("POST", r"^/duplicates/phash",               "duplicates_phash"),
    ("DELETE", r"^/duplicates/phash",             "duplicates_phash"),
    ("*",    r"^/phash/",                         "duplicates_phash"),
    ("POST", r"^/duplicates$",                    "duplicates_clip"),
    ("DELETE", r"^/duplicates$",                  "duplicates_clip"),

    ("POST", r"^/faces/\d+/assign$",              "face_assign"),
    ("DELETE", r"^/faces/\d+/assign$",            "face_assign"),

    ("POST", r"^/admin/index-all",                "admin_queue"),
    ("GET",  r"^/admin/index-all/",               "admin_queue"),
    ("*",    r"^/admin/shutdown",                  "admin_queue"),

    ("*",    r"^/admin/gpu/",                     "admin_gpu"),
    ("*",    r"^/admin/models/",                  "admin_gpu"),
    ("*",    r"^/admin/failed",                   "admin_failed"),
    ("POST", r"^/admin/clip-tag-assign$",         "admin_clip_tag"),
    ("*",    r"^/admin/cache/",                   "admin_cache"),

    ("*",    r"^/admin/users",                    "admin_users"),
    ("*",    r"^/admin/sections",                 "admin_users"),
]

# Pre-compile regexes for performance
_FUNCTION_ROUTES_COMPILED = [(m, _route_re.compile(p), f) for m, p, f in _FUNCTION_ROUTES]

# Cache: loaded from DB on startup
_sections_cache: dict = {}  # section_code → {is_public, is_admin_only}
_functions_cache: dict = {}  # function_code → {section_code}


def _load_sections_cache():
    """Load API sections and functions from DB into memory cache."""
    global _sections_cache, _functions_cache
    if not db_manager:
        return
    try:
        session = db_manager.get_session()
        try:
            rows = session.execute(text("SELECT section_code, is_public, is_admin_only FROM api_section")).fetchall()
            _sections_cache = {
                row.section_code: {"is_public": bool(row.is_public), "is_admin_only": bool(row.is_admin_only)}
                for row in rows
            }
            func_rows = session.execute(text("SELECT function_code, section_code FROM api_function")).fetchall()
            _functions_cache = {
                row.function_code: {"section_code": row.section_code}
                for row in func_rows
            }
            logger.info(f"Loaded {len(_sections_cache)} API sections, {len(_functions_cache)} functions into cache")
        finally:
            session.close()
    except Exception as e:
        logger.warning(f"Failed to load API sections/functions: {e}")


def _get_function_for_request(method: str, path: str) -> str | None:
    """Map (method, path) → function_code. Returns None for static files/HTML pages,
    _UNMAPPED_FUNCTION for an API route the list does not know."""
    if path.startswith("/static/") or path.endswith(".html") or path == "/" or path == "/favicon.ico":
        return None
    # Short redirects handled before this point
    if path.startswith("/s/") or path.startswith("/sf/") or path.startswith("/sb/"):
        return None
    for route_method, pattern, func_code in _FUNCTION_ROUTES_COMPILED:
        if route_method == "*" or route_method == method:
            if pattern.search(path):
                return func_code
    # Mounts (pages, scripts, icons) have no path_regex match here: only real endpoints do
    if any(isinstance(route, Route) and route.path_regex.match(path) for route in app.routes):
        return _UNMAPPED_FUNCTION
    return None


def _check_function_permission(function_code: str | None, is_admin: bool, user_permissions: set) -> bool:
    """Check if user has permission for the given function."""
    if function_code is None:
        return True
    if is_admin:
        return True
    # Check if function belongs to a public section
    func_info = _functions_cache.get(function_code)
    if func_info:
        section_info = _sections_cache.get(func_info["section_code"])
        if section_info and section_info["is_public"]:
            return True
    # Check user function permission
    return function_code in user_permissions


def _seed_env_users():
    """Seed users from TELEGRAM_ALLOWED_USERS env var (one-time migration helper).
    Creates app_user records and grants default function permissions for telegram IDs
    that don't yet exist in the DB."""
    import os
    env_users = os.getenv("TELEGRAM_ALLOWED_USERS", "")
    if not env_users or not db_manager:
        return
    telegram_ids = [int(uid.strip()) for uid in env_users.split(",") if uid.strip()]
    if not telegram_ids:
        return
    _GRANT_DEFAULT_FUNCS_SQL = (
        "INSERT INTO user_function_permission (user_id, function_code) "
        "SELECT :uid, af.function_code FROM api_function af "
        "JOIN api_section s ON s.section_code = af.section_code "
        "WHERE s.is_public = FALSE AND s.is_admin_only = FALSE "
        "ON CONFLICT DO NOTHING"
    )
    try:
        session = db_manager.get_session()
        try:
            created = 0
            for tid in telegram_ids:
                existing = session.execute(
                    text("SELECT user_id FROM app_user WHERE telegram_id = :tid"),
                    {"tid": tid},
                ).fetchone()
                if existing:
                    # Ensure default function permissions exist
                    session.execute(text(_GRANT_DEFAULT_FUNCS_SQL), {"uid": existing.user_id})
                    continue
                # Create new user
                result = session.execute(
                    text("INSERT INTO app_user (telegram_id, display_name, username, is_admin) "
                         "VALUES (:tid, :dn, :uname, FALSE) RETURNING user_id"),
                    {"tid": tid, "dn": f"User {tid}", "uname": str(tid)},
                )
                user_id = result.fetchone().user_id
                # Grant default function permissions
                session.execute(text(_GRANT_DEFAULT_FUNCS_SQL), {"uid": user_id})
                created += 1
            session.commit()
            if created:
                logger.info(f"Seeded {created} users from TELEGRAM_ALLOWED_USERS env")
        finally:
            session.close()
    except Exception as e:
        logger.warning(f"Failed to seed env users: {e}")

# Throttle: не обновлять last_active_at в БД чаще раза в 60 сек на токен
_session_update_times: dict = {}
_login_password_store: dict = {}
_login_password_lock = threading.Lock()


def _set_request_state(request: Request, user_id, is_admin: bool, user_permissions=None):
    request.state.user_id = user_id
    request.state.is_admin = is_admin
    request.state.user_permissions = user_permissions or set()


def _build_next_url(path: str, query_params) -> str:
    if not query_params:
        return path
    qs = urlencode(list(query_params.multi_items()))
    return f"{path}?{qs}" if qs else path


def _build_login_redirect_response(next_url: str, reason: str = "auth"):
    location = f"/login.html?{urlencode({'next': next_url, 'reason': reason})}"
    resp = RedirectResponse(url=location, status_code=302)
    resp.delete_cookie("session")
    return resp


def _should_redirect_to_login(path: str) -> bool:
    return path == "/" or path.endswith(".html")


def _make_session_token(session, user_id: int) -> str:
    session.execute(
        text(
            f"DELETE FROM user_session WHERE user_id = :uid "
            f"AND last_active_at < NOW() - INTERVAL '{SESSION_TIMEOUT_MINUTES} minutes'"
        ),
        {"uid": user_id},
    )
    token = secrets.token_urlsafe(16)
    session.execute(
        text("INSERT INTO user_session (token, user_id) VALUES (:token, :uid)"),
        {"token": token, "uid": user_id},
    )
    return token


def _normalize_login_username(username: str) -> str:
    return (username or "").strip()


def _login_password_key(username: str) -> str:
    return _normalize_login_username(username).lower()


def _sanitize_next_url(next_url: Optional[str]) -> str:
    if not next_url:
        return "/"
    candidate = next_url.strip()
    if not candidate.startswith("/") or candidate.startswith("//"):
        return "/"
    if candidate.startswith("/login.html"):
        return "/"
    return candidate


def _prune_login_password_store():
    now = time.time()
    expired = []
    with _login_password_lock:
        for key, data in _login_password_store.items():
            if data["expires_at"] <= now:
                expired.append(key)
        for key in expired:
            _login_password_store.pop(key, None)


def _store_login_password(username: str, user_id: int, telegram_id: int, password: str):
    now = time.time()
    with _login_password_lock:
        _login_password_store[_login_password_key(username)] = {
            "user_id": user_id,
            "telegram_id": telegram_id,
            "username": username,
            "password": password,
            "expires_at": now + LOGIN_PASSWORD_TTL_MINUTES * 60,
            "last_sent_at": now,
        }


def _get_login_password_entry(username: str):
    _prune_login_password_store()
    with _login_password_lock:
        return _login_password_store.get(_login_password_key(username))


def _consume_login_password(username: str, password: str):
    _prune_login_password_store()
    key = _login_password_key(username)
    now = time.time()
    with _login_password_lock:
        entry = _login_password_store.get(key)
        if not entry:
            return None, "missing"
        if entry["expires_at"] <= now:
            _login_password_store.pop(key, None)
            return None, "expired"
        if secrets.compare_digest(entry["password"], password):
            _login_password_store.pop(key, None)
            return entry, None
        return None, "invalid"


def _public_host() -> str:
    """The site's public name for the login message. Not written in the code (the repo is public, 2026-12-15):
    taken from the OAuth redirect URI the deployment already sets; a local one gives the plain title."""
    from urllib.parse import urlparse
    host = urlparse(os.getenv("GOOGLE_OAUTH_REDIRECT_URI", "")).hostname or ""
    return host if host and host not in ("localhost", "127.0.0.1") else "Семейные фото"


async def _send_telegram_password(telegram_id: int, username: str, password: str) -> bool:
    bot_token = os.getenv("BOT_TOKEN", "").strip()
    if not bot_token:
        logger.warning("BOT_TOKEN is not configured for API login delivery")
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    text_message = (
        f"Вход в {_public_host()}\n\n"
        f"Логин: {username}\n"
        f"Пароль: {password}\n\n"
        f"Пароль действует {LOGIN_PASSWORD_TTL_MINUTES} минут."
    )
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json={"chat_id": telegram_id, "text": text_message})
        if resp.status_code != 200:
            logger.warning(f"Failed to send login password to telegram_id={telegram_id}: {resp.status_code} {resp.text[:200]}")
            return False
        data = resp.json()
        return bool(data.get("ok"))
    except Exception as e:
        logger.warning(f"Failed to send login password to telegram_id={telegram_id}: {e}")
        return False


def _is_tunnel_request(request: Request) -> bool:
    """True если запрос пришёл через Cloudflare tunnel."""
    if request.headers.get("CF-Ray"):
        return True
    if "trycloudflare.com" in request.headers.get("Host", ""):
        return True
    return False


def _get_session_user_sync(token: str):
    """Валидировать токен сессии. Возвращает dict или None. Вызывать в threadpool."""
    if not db_manager:
        return None
    try:
        session = db_manager.get_session()
        try:
            row = session.execute(
                text(
                    f"SELECT us.user_id, au.is_admin, au.display_name "
                    f"FROM user_session us JOIN app_user au USING(user_id) "
                    f"WHERE us.token = :token "
                    f"  AND us.last_active_at > NOW() - INTERVAL '{SESSION_TIMEOUT_MINUTES} minutes'"
                ),
                {"token": token},
            ).fetchone()
            if row:
                user_info = {"user_id": row.user_id, "is_admin": bool(row.is_admin), "display_name": row.display_name}
                # Load user function permissions
                if not user_info["is_admin"]:
                    perm_rows = session.execute(
                        text("SELECT function_code FROM user_function_permission WHERE user_id = :uid"),
                        {"uid": row.user_id},
                    ).fetchall()
                    user_info["permissions"] = {r.function_code for r in perm_rows}
                else:
                    user_info["permissions"] = set()  # admin has all permissions
                return user_info
            return None
        finally:
            session.close()
    except Exception as e:
        logger.warning(f"Session validation error: {e}")
        return None


async def _update_session_db(token: str):
    """Обновить last_active_at (async, fire-and-forget)."""
    loop = asyncio.get_event_loop()
    def _do():
        try:
            session = db_manager.get_session()
            try:
                session.execute(text("UPDATE user_session SET last_active_at = NOW() WHERE token = :token"), {"token": token})
                session.commit()
            finally:
                session.close()
        except Exception as e:
            logger.debug(f"Session update error: {e}")
    await loop.run_in_executor(None, _do)


def _maybe_update_session(token: str):
    """Планирует обновление last_active_at не чаще раза в 60 сек."""
    now = time.time()
    if now - _session_update_times.get(token, 0) > 60:
        _session_update_times[token] = now
        asyncio.create_task(_update_session_db(token))


def _no_cache_html(path: str, response):
    """Запрещаем кэширование HTML страниц (Telegram-браузер и Safari кэшируют агрессивно)."""
    if path.endswith(".html") or path == "/":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    method = request.method

    # Статику и public auth/html bootstrap пути — пропускаем без проверки
    if path.startswith("/static/") or path == "/favicon.ico":
        _set_request_state(request, 1, True)
        return _no_cache_html(path, await call_next(request))

    # Localhost / внутренняя сеть (нет CF-Ray) → доверенный → admin
    if not _is_tunnel_request(request):
        _set_request_state(request, 1, True)
        return _no_cache_html(path, await call_next(request))

    if path in _AUTH_PUBLIC_PATHS:
        token = request.query_params.get("token") or request.cookies.get("session")
        if token:
            loop = asyncio.get_event_loop()
            user = await loop.run_in_executor(None, _get_session_user_sync, token)
            if user:
                _set_request_state(request, user["user_id"], user["is_admin"], user.get("permissions", set()))
                _maybe_update_session(token)
                return _no_cache_html(path, await call_next(request))
        _set_request_state(request, None, False, set())
        return _no_cache_html(path, await call_next(request))

    # === Запрос через Cloudflare tunnel ===

    # Блокируем admin/maintenance пути
    if (path in _TUNNEL_BLOCKED_PATHS
            or any(path.startswith(p) for p in _TUNNEL_BLOCKED_PREFIXES)
            or (method, path) in _TUNNEL_BLOCKED_METHODS
            or path.endswith("/faces/reindex")):
        return JSONResponse({"detail": "Not available via public access"}, status_code=403)

    # /s/{token} — короткий редирект: валидируем токен → cookie → /map.html
    if path.startswith("/s/") and len(path) > 3:
        short_token = path[3:]
        loop = asyncio.get_event_loop()
        user = await loop.run_in_executor(None, _get_session_user_sync, short_token)
        if not user:
            return JSONResponse(
                {"detail": "Ссылка недействительна или истекла. Получите новую через бота (/map)."},
                status_code=401,
            )
        # cache-bust: уникальный URL чтобы Telegram/Safari не отдал старый кэш
        resp = RedirectResponse(url=f"/map.html?_={short_token[:6]}", status_code=302)
        resp.set_cookie(key="session", value=short_token, path="/", max_age=86400, httponly=True, samesite="lax", secure=True)
        return resp

    # /sf/{token} — короткий редирект для ленты: валидируем токен → cookie → /timeline.html
    if path.startswith("/sf/") and len(path) > 4:
        short_token = path[4:]
        loop = asyncio.get_event_loop()
        user = await loop.run_in_executor(None, _get_session_user_sync, short_token)
        if not user:
            return JSONResponse(
                {"detail": "Ссылка недействительна или истекла. Получите новую через бота (/feed)."},
                status_code=401,
            )
        resp = RedirectResponse(url=f"/timeline.html?_={short_token[:6]}", status_code=302)
        resp.set_cookie(key="session", value=short_token, path="/", max_age=86400, httponly=True, samesite="lax", secure=True)
        return resp

    # /sb/{token} — короткий редирект для библиотеки: валидируем токен → cookie → /library.html
    if path.startswith("/sb/") and len(path) > 4:
        short_token = path[4:]
        loop = asyncio.get_event_loop()
        user = await loop.run_in_executor(None, _get_session_user_sync, short_token)
        if not user:
            return JSONResponse(
                {"detail": "Ссылка недействительна или истекла. Получите новую через бота (/books)."},
                status_code=401,
            )
        resp = RedirectResponse(url=f"/library.html?_={short_token[:6]}", status_code=302)
        resp.set_cookie(key="session", value=short_token, path="/", max_age=86400, httponly=True, samesite="lax", secure=True)
        return resp

    # Читаем токен: сначала из URL ?token=, затем из cookie
    token = request.query_params.get("token")
    from_url = bool(token)
    if not token:
        token = request.cookies.get("session")

    if not token:
        if _should_redirect_to_login(path):
            return _build_login_redirect_response(_build_next_url(path, request.query_params))
        return JSONResponse({"detail": "Authentication required"}, status_code=401)

    # Валидируем токен в threadpool (sync DB)
    loop = asyncio.get_event_loop()
    user = await loop.run_in_executor(None, _get_session_user_sync, token)

    if not user:
        if _should_redirect_to_login(path):
            return _build_login_redirect_response(_build_next_url(path, request.query_params), reason="expired")
        resp = JSONResponse({"detail": "Session expired or invalid. Request a new link via Telegram bot."}, status_code=401)
        resp.delete_cookie("session")
        return resp

    # Токен из URL → ставим cookie и редиректим на чистый URL
    if from_url:
        # Собираем URL без параметра token
        params = dict(request.query_params)
        params.pop("token", None)
        clean_path = path
        if params:
            qs = "&".join(f"{k}={v}" for k, v in params.items())
            clean_path = f"{path}?{qs}"
        resp = RedirectResponse(url=clean_path, status_code=302)
        resp.set_cookie(
            key="session",
            value=token,
            path="/",
            max_age=86400,
            httponly=True,
            samesite="lax",
            secure=True,
        )
        return resp

    # Токен из cookie — всё ок, обновляем активность
    _set_request_state(request, user["user_id"], user["is_admin"], user.get("permissions", set()))
    _maybe_update_session(token)

    # === RBAC: проверка прав доступа к функции API ===
    function_code = _get_function_for_request(method, path)
    if not _check_function_permission(function_code, user["is_admin"], user.get("permissions", set())):
        logger.warning(f"[RBAC] DENIED user_id={user['user_id']} {method} {path} func={function_code} perms={user.get('permissions', set())}")
        return JSONResponse({"detail": "Access denied"}, status_code=403)

    return _no_cache_html(path, await call_next(request))



# ==================== In-memory thumbnail LRU cache ====================

class ThumbnailMemoryCache:
    """Thread-safe in-memory LRU cache for thumbnail bytes.
    Eliminates Docker bind mount I/O for repeated views."""

    def __init__(self, max_bytes: int = 150 * 1024 * 1024):  # 150 MB
        self._cache: OrderedDict = OrderedDict()  # key -> (bytes, len)
        self._current_bytes = 0
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> bytes | None:
        with self._lock:
            item = self._cache.get(key)
            if item is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                return item[0]
            self._misses += 1
            return None

    def put(self, key: str, data: bytes):
        size = len(data)
        with self._lock:
            if key in self._cache:
                self._current_bytes -= self._cache[key][1]
            self._cache[key] = (data, size)
            self._cache.move_to_end(key)
            self._current_bytes += size
            # Evict oldest entries if over limit
            while self._current_bytes > self._max_bytes and self._cache:
                _, (_, evicted_size) = self._cache.popitem(last=False)
                self._current_bytes -= evicted_size

    def evict_by_prefix(self, prefix: str):
        """Remove all cache entries whose key starts with prefix (e.g. '56417_')."""
        with self._lock:
            to_delete = [k for k in self._cache if k.startswith(prefix)]
            for k in to_delete:
                self._current_bytes -= self._cache[k][1]
                del self._cache[k]

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._current_bytes = 0

    @property
    def stats(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._cache),
                "size_bytes": self._current_bytes,
                "size_mb": round(self._current_bytes / (1024 * 1024), 1),
                "max_mb": round(self._max_bytes / (1024 * 1024), 1),
                "hits": self._hits,
                "misses": self._misses,
            }


_thumb_mem_cache = ThumbnailMemoryCache(max_bytes=150 * 1024 * 1024)  # ~5000 thumbs

# Глобальные сервисы
db_manager: Optional[DatabaseManager] = None
clip_embedders: dict = {}  # Кэш загруженных моделей {model_name: CLIPEmbedder}
clip_embedder: Optional['CLIPEmbedder'] = None  # Модель по умолчанию

# CLIP Indexing service (используется в _run_reindex)
active_indexing_service: Optional['IndexingService'] = None

# Face detection сервисы
face_embedder: Optional['FaceEmbedder'] = None
face_indexer: Optional['FaceIndexingService'] = None
person_service: Optional['PersonService'] = None

# Album service
album_service: Optional['AlbumService'] = None
google_photos_service: Optional['GooglePhotosService'] = None


# Loading: one at a time. Two requests that both miss the cache would load the model twice,
# and two copies do not fit into the container's memory.
_model_load_lock = threading.RLock()


def _unload_clip_model(model_name: str) -> bool:
    """Выгрузить CLIP модель из памяти GPU и вернуть True если модель была загружена."""
    global clip_embedder, clip_embedders
    import gc

    embedder = clip_embedders.pop(model_name, None)
    if embedder is None:
        return False

    # Release PyTorch tensors
    try:
        del embedder.model
    except Exception:
        pass
    try:
        del embedder.processor
    except Exception:
        pass

    # Update default embedder reference if it pointed to this model
    if clip_embedder is not None and clip_embedder.model_name == model_name:
        clip_embedder = None

    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    logger.info(f"CLIP модель выгружена из памяти: {model_name}")
    return True


def _reload_default_clip_model():
    """Reload the default CLIP model if it was unloaded during indexing."""
    global clip_embedder, clip_embedders
    if clip_embedder is not None:
        return  # Already loaded
    if not HAS_CLIP:
        return
    try:
        default_model = settings.CLIP_MODEL
        with _model_load_lock:
            if default_model in clip_embedders:
                clip_embedder = clip_embedders[default_model]
                logger.info(f"Восстановлена ссылка на модель по умолчанию: {default_model}")
            else:
                clip_embedder = CLIPEmbedder(default_model, settings.SEARCH_DEVICE)
                clip_embedders[default_model] = clip_embedder
                logger.info(f"Модель по умолчанию перезагружена: {default_model}")
    except Exception as e:
        logger.error(f"Не удалось перезагрузить модель по умолчанию: {e}", exc_info=True)


def _reload_clip_models(model_names: List[str]):
    """Reload previously loaded CLIP models after indexing completes."""
    global clip_embedder, clip_embedders
    if not HAS_CLIP:
        return
    for model_name in model_names:
        try:
            with _model_load_lock:
                if model_name in clip_embedders:
                    continue  # Already loaded
                embedder = CLIPEmbedder(model_name, settings.SEARCH_DEVICE)
                clip_embedders[model_name] = embedder
            if model_name == settings.CLIP_MODEL:
                clip_embedder = embedder
            logger.info(f"CLIP модель перезагружена после индексации: {model_name}")
        except Exception as e:
            logger.error(f"Не удалось перезагрузить модель {model_name}: {e}", exc_info=True)
    # Ensure default model reference is set
    _reload_default_clip_model()


# ── Devices: search on the CPU, the GPU only for indexing ──
# Search needs one text (or one photo) through a model - the CPU does it in a
# fraction of a second, as it did before the host had a GPU. The GPU (shared with
# Eva's router) is taken only by indexing: it loads its own copy there
# (settings.CLIP_DEVICE / FACE_DEVICE) and frees it when done.
_face_gpu_indexer: Optional['FaceIndexingService'] = None   # the face indexing run, while it runs


def _index_embedder(model_name: str):
    """A loaded embedder indexing may reuse: only one already on the indexing device."""
    for e in (clip_embedders.get(model_name), clip_embedder):
        if e is not None and e.model_name == model_name and e.device == settings.CLIP_DEVICE:
            return e
    return None     # IndexingService loads one on settings.CLIP_DEVICE


GPU_WAIT_SECONDS = 90


def _load_index_embedder(model_name: str) -> 'CLIPEmbedder':
    """The embedder for an indexing run; raises when there is none.

    Other GPU users of this host leave the card only after they notice that photolib
    indexes (they ask /admin/gpu/busy every 20 s): "out of memory" at the start is worth
    waiting for."""
    if not HAS_CLIP:
        raise RuntimeError("CLIP is not available")
    ready = _index_embedder(model_name)
    if ready is not None:
        return ready
    give_up = time.time() + GPU_WAIT_SECONDS
    while True:
        try:
            with _model_load_lock:
                return CLIPEmbedder(model_name, settings.CLIP_DEVICE)
        except Exception as e:
            if "out of memory" not in str(e).lower() or time.time() > give_up or _index_all_state["stop_requested"]:
                raise RuntimeError(f"Model {model_name} did not load, nothing was indexed: {e}") from e
            logger.warning(f"No GPU memory for {model_name} yet, waiting for the other GPU users: {str(e)[:120]}")
        _free_gpu()     # after the except block: the traceback held the half-loaded model
        time.sleep(10)


def _free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        # glibc keeps what the run freed (0.3-0.5 GB measured): the container has 8 GB, no swap
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass    # not glibc


# ── Idle unload: the search models (CPU) leave memory when not used ──
# Without indexing, nothing needs the models between searches: after
# MODEL_IDLE_UNLOAD_MIN minutes without a model request they are unloaded
# (CLIP ViT-L/14 + InsightFace, ~2-4 GB); a request that needs them brings the
# default CLIP model back (others load lazily in get_clip_embedder, faces in
# get_face_indexer). Cost: the first search after a pause waits for the load.
_model_use = {"last": time.time(), "unloaded": False}
_MODEL_PATH_PREFIXES = ("/search", "/reindex", "/faces", "/duplicates", "/phash", "/ai/", "/admin/index-all",
                        "/admin/clip-tag-assign", "/admin/models", "/persons", "/map/search", "/upload",
                        "/documents", "/files/unindexed")


def _uses_models(path: str) -> bool:
    return path.startswith(_MODEL_PATH_PREFIXES) or "/faces" in path or path.endswith("/auto-assign")


def _indexing_now() -> bool:
    states = [globals().get(n) for n in ("_reindex_state", "_phash_reindex_state", "_face_reindex_state",
                                         "_auto_assign_all_state", "_index_all_state", "_cache_warm_state")]
    return active_indexing_service is not None or any(s and s.get("running") for s in states)


def _unload_idle_models():
    global face_indexer, face_embedder
    import gc
    for name in list(clip_embedders):
        _unload_clip_model(name)
    if face_indexer is not None or face_embedder is not None:
        face_indexer = None
        face_embedder = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    _model_use["unloaded"] = True
    logger.info(f"Модели выгружены: {settings.MODEL_IDLE_UNLOAD_MIN} мин без запросов и без индексации")


async def _idle_unload_loop():
    while True:
        await asyncio.sleep(60)
        try:
            minutes = settings.MODEL_IDLE_UNLOAD_MIN
            if (minutes > 0 and not _model_use["unloaded"] and not _indexing_now()
                    and time.time() - _model_use["last"] > minutes * 60):
                await asyncio.get_event_loop().run_in_executor(None, _unload_idle_models)
        except Exception as e:
            logger.error(f"Idle unload: {e}", exc_info=True)


@app.middleware("http")
async def model_use_middleware(request: Request, call_next):
    if _uses_models(request.url.path):
        _model_use["last"] = time.time()
        if _model_use["unloaded"]:
            _model_use["unloaded"] = False
            await asyncio.get_event_loop().run_in_executor(None, _reload_default_clip_model)
    return await call_next(request)


@app.on_event("startup")
async def start_idle_unload():
    asyncio.create_task(_idle_unload_loop())


@app.get("/admin/gpu/busy")
async def gpu_busy():
    """Is photolib indexing now (any kind)? Other GPU users on this host (Eva's
    router) stop while it is and come back after - indexing gets the whole GPU."""
    names = ("_reindex_state", "_phash_reindex_state", "_face_reindex_state", "_auto_assign_all_state",
             "_index_all_state", "_cache_warm_state")
    tasks = [n.strip("_").replace("_state", "") for n in names if (globals().get(n) or {}).get("running")]
    if active_indexing_service is not None and "reindex" not in tasks:
        tasks.append("reindex")
    return {"indexing": bool(tasks), "tasks": tasks, "models_unloaded": _model_use["unloaded"]}


@app.on_event("startup")
async def startup():
    """Инициализация при запуске приложения"""
    global db_manager, clip_embedder, clip_embedders
    global face_embedder, face_indexer, person_service
    global album_service, google_photos_service

    logger.info("Инициализация API сервера...")

    db_manager = DatabaseManager(settings.DATABASE_URL)

    # Album service (не зависит от CLIP/Face)
    from services.album_service import AlbumService
    album_service = AlbumService(db_manager.get_session)
    logger.info("Album service инициализирован")

    # Google Photos export (работает только если заданы GOOGLE_CLIENT_ID/SECRET)
    from services.google_photos_service import GooglePhotosService
    google_photos_service = GooglePhotosService(db_manager.get_session)
    logger.info(
        "Google Photos service инициализирован"
        if google_photos_service.is_configured
        else "Google Photos service: OAuth не настроен (GOOGLE_CLIENT_ID/SECRET пусты)"
    )

    if HAS_CLIP:
        try:
            # Инициализировать модель по умолчанию
            clip_embedder = CLIPEmbedder(settings.CLIP_MODEL, settings.SEARCH_DEVICE)
            clip_embedders[settings.CLIP_MODEL] = clip_embedder
            logger.info(f"CLIP embedder инициализирован (lazy mode): {settings.CLIP_MODEL}")
        except Exception as e:
            logger.error(f"Ошибка инициализации CLIP: {e}", exc_info=True)

    # Инициализация face detection сервисов
    if HAS_FACE_DETECTOR:
        try:
            person_service = PersonService(db_manager.get_session)
            logger.info("Person service инициализирован")

            # Прогрев: загрузка InsightFace модели при старте (иначе первый запрос медленный)
            from services.face_embedder import FaceEmbedder
            face_embedder = FaceEmbedder(device=settings.SEARCH_DEVICE)
            logger.info("Face embedder прогрет при старте")
        except Exception as e:
            logger.error(f"Ошибка инициализации Face сервисов: {e}", exc_info=True)

    # Pre-scan cache stats in background (takes ~30s via bind mount, don't block startup)
    import threading
    threading.Thread(target=_scan_cache_stats_sync, daemon=True).start()

    # Load RBAC sections cache
    _load_sections_cache()

    # Seed users from TELEGRAM_ALLOWED_USERS env (migration helper — runs once)
    _seed_env_users()

    logger.info("API сервер готов к работе")


@app.on_event("shutdown")
async def shutdown():
    """Очистка при выключении приложения"""
    global db_manager

    logger.info("Завершение работы API сервера...")
    if db_manager:
        db_manager.close()


# ==================== Модели запросов ====================

class TextSearchRequest(BaseModel):
    """Запрос для текстового поиска"""
    query: str = ""
    top_k: int = 100
    offset: int = 0  # Для пагинации фильтрового поиска
    similarity_threshold: float = 0.1  # Lowered for single-word queries
    formats: Optional[List[str]] = None  # Фильтр по форматам: ["jpg", "nef", "heic"]
    translate: bool = True  # Автоперевод на английский
    model: Optional[str] = None  # Модель CLIP для поиска (если None - используется модель по умолчанию)
    person_ids: Optional[List[int]] = None  # Фильтр по персонам
    person_mode: str = "or"  # "or" = любой из выбранных, "and" = все на одном фото
    multi_model: bool = False  # Мультимодельный поиск (RRF по всем загруженным моделям)
    date_from: Optional[str] = None  # Фильтр по дате от (YYYY-MM-DD)
    date_to: Optional[str] = None  # Фильтр по дате до (YYYY-MM-DD)
    min_lat: Optional[float] = None  # Гео-фильтр: минимальная широта
    max_lat: Optional[float] = None  # Гео-фильтр: максимальная широта
    min_lon: Optional[float] = None  # Гео-фильтр: минимальная долгота
    max_lon: Optional[float] = None  # Гео-фильтр: максимальная долгота
    place_album_ids: Optional[List[int]] = None  # With the bounds: albums taken there, their photos without coordinates pass too
    tag_ids: Optional[List[int]] = None  # Фильтр по тегам (AND: фото должно иметь ВСЕ теги)
    exclude_tag_ids: Optional[List[int]] = None  # Исключить фото с любым из этих тегов (OR: фото не должно иметь НИ ОДНОГО)
    include_hidden: bool = False  # Только для админа: включить скрытые фото (с системными тегами)
    sort_by: Optional[str] = None  # Сортировка: id-asc, id-desc, date-asc, date-desc (default: relevance / date-desc)


class TagResponse(BaseModel):
    """Информация о теге"""
    tag_id: int
    name: str
    is_system: bool
    color: str


class CreateTagRequest(BaseModel):
    """Запрос на создание тега"""
    name: str
    color: str = '#6b7280'


class PhotoTagsRequest(BaseModel):
    """Запрос на добавление/удаление тегов к фото"""
    tag_ids: List[int]


class BulkTagRequest(BaseModel):
    """Запрос на пакетное тегирование"""
    image_ids: List[int]
    tag_ids: List[int]
    mode: str = "add"  # "add" | "remove"


class SearchResult(BaseModel):
    """Результат поиска"""
    image_id: int
    file_path: str
    file_name: Optional[str] = None
    similarity: float
    file_format: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    photo_date: Optional[str] = None
    rotation: int = 0
    tags: Optional[List[TagResponse]] = None
    # (models that ranked this photo, models that ran) for a multi-model search
    votes: Optional[int] = None
    models_run: Optional[int] = None
    # Expected chance (0..1) that the photo shows what was asked; `similarity` only
    # orders one result list. None when the search did not run SigLIP.
    confidence: Optional[float] = None
    # The better ranked photo of this list that this one repeats (burst, copy)
    repeat_of: Optional[int] = None


class TextSearchResponse(BaseModel):
    """Ответ текстового поиска"""
    results: List[SearchResult]
    translated_query: Optional[str] = None  # Показать что было переведено
    model: Optional[str] = None  # Какая модель использовалась для поиска
    has_more: bool = False  # Есть ли ещё результаты (для пагинации)


class DeleteRequest(BaseModel):
    """Запрос на удаление файлов"""
    image_ids: List[int]


class DeleteResponse(BaseModel):
    """Ответ на удаление файлов"""
    deleted: int
    errors: List[str] = []


class MoveToTrashRequest(BaseModel):
    """Запрос на перемещение файлов в корзину по текстовому запросу"""
    query: str
    model: Optional[str] = None  # Модель CLIP для поиска (если None - используется модель по умолчанию)
    top_k: int = 100  # Максимальное количество файлов для перемещения
    similarity_threshold: float = 0.1  # Порог схожести
    translate: bool = True  # Автоперевод на английский


class MoveToTrashResponse(BaseModel):
    """Ответ на перемещение файлов в корзину"""
    moved: int  # Количество перемещенных файлов
    found: int  # Количество найденных файлов
    errors: List[str] = []  # Ошибки при перемещении
    query: str  # Исходный запрос
    translated_query: Optional[str] = None  # Переведенный запрос


class AlbumCreateRequest(BaseModel):
    """Запрос на создание альбома"""
    title: str
    description: Optional[str] = None
    is_public: bool = False


class AlbumUpdateRequest(BaseModel):
    """Запрос на обновление альбома"""
    title: Optional[str] = None
    description: Optional[str] = None
    cover_image_id: Optional[int] = None
    is_public: Optional[bool] = None
    is_hidden: Optional[bool] = None  # убрать из списков, не удаляя


class AlbumAddPhotosRequest(BaseModel):
    """Запрос на добавление фото в альбом"""
    image_ids: List[int]


class AlbumRemovePhotosRequest(BaseModel):
    """Запрос на удаление фото из альбома"""
    image_ids: List[int]


class AIAssistantRequest(BaseModel):
    """Запрос к AI ассистенту"""
    message: str
    conversation_history: List[dict] = []
    current_state: dict = {}
    telegram_id: Optional[int] = None  # For bot: resolve user_id from telegram_id


# ==================== Endpoints ====================

# ==================== Auth API ====================


class AuthSessionRequest(BaseModel):
    telegram_id: int
    display_name: str
    username: Optional[str] = None


class LoginPasswordRequest(BaseModel):
    username: str


class LoginRequest(BaseModel):
    username: str
    password: str
    next: Optional[str] = None


@app.post("/auth/session")
async def create_auth_session(request_body: AuthSessionRequest, request: Request):
    """Создать сессию для Telegram пользователя. Только с доверенного IP (без CF-Ray)."""
    if _is_tunnel_request(request):
        raise HTTPException(status_code=403, detail="Only available from internal network")

    loop = asyncio.get_event_loop()

    def _create():
        session = db_manager.get_session()
        try:
            # Upsert app_user по telegram_id
            requested_username = _normalize_login_username(request_body.username or str(request_body.telegram_id))
            row = session.execute(
                text("SELECT user_id, username FROM app_user WHERE telegram_id = :tid"),
                {"tid": request_body.telegram_id},
            ).fetchone()
            if row:
                user_id = row.user_id
                update_sql = "UPDATE app_user SET display_name = :dn, last_seen_at = NOW()"
                params = {"dn": request_body.display_name, "uid": user_id}
                if not (row.username or "").strip() and requested_username:
                    update_sql += ", username = :uname"
                    params["uname"] = requested_username
                update_sql += " WHERE user_id = :uid"
                session.execute(text(update_sql), params)
            else:
                result = session.execute(
                    text("INSERT INTO app_user (telegram_id, display_name, username, is_admin) "
                         "VALUES (:tid, :dn, :uname, FALSE) RETURNING user_id"),
                    {"tid": request_body.telegram_id, "dn": request_body.display_name,
                     "uname": requested_username},
                )
                user_id = result.fetchone().user_id

                # Grant default function permissions (all assignable, non-admin sections)
                session.execute(
                    text("INSERT INTO user_function_permission (user_id, function_code) "
                         "SELECT :uid, af.function_code FROM api_function af "
                         "JOIN api_section s ON s.section_code = af.section_code "
                         "WHERE s.is_public = FALSE AND s.is_admin_only = FALSE "
                         "ON CONFLICT DO NOTHING"),
                    {"uid": user_id},
                )

            token = _make_session_token(session, user_id)
            session.commit()
            return {"token": token, "user_id": user_id}
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    result = await loop.run_in_executor(None, _create)
    return result


@app.post("/auth/request-password")
async def request_login_password(body: LoginPasswordRequest):
    """Send a short-lived login password to the user's Telegram."""
    username = _normalize_login_username(body.username)
    if not username:
        raise HTTPException(status_code=400, detail="Username is required")

    loop = asyncio.get_event_loop()

    def _load_user():
        session = db_manager.get_session()
        try:
            rows = session.execute(
                text(
                    "SELECT user_id, telegram_id, username FROM app_user "
                    "WHERE lower(username) = lower(:username)"
                ),
                {"username": username},
            ).fetchall()
            return rows
        finally:
            session.close()

    rows = await loop.run_in_executor(None, _load_user)
    if not rows:
        raise HTTPException(status_code=404, detail="User not found")
    if len(rows) > 1:
        raise HTTPException(status_code=409, detail="Username is not unique")

    row = rows[0]
    if not row.telegram_id:
        raise HTTPException(status_code=400, detail="Telegram is not linked for this user")

    existing = _get_login_password_entry(row.username or username)
    now = time.time()
    if existing and now - existing["last_sent_at"] < LOGIN_PASSWORD_MIN_INTERVAL_SECONDS:
        raise HTTPException(status_code=429, detail="Password was sent recently. Try again in a minute.")

    alphabet = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    password = "".join(secrets.choice(alphabet) for _ in range(8))
    telegram_sent = await _send_telegram_password(row.telegram_id, row.username or username, password)
    if not telegram_sent:
        raise HTTPException(status_code=503, detail="Failed to send password to Telegram")

    _store_login_password(row.username or username, row.user_id, row.telegram_id, password)
    return {
        "status": "sent",
        "detail": "Password sent to Telegram",
        "telegram_id": row.telegram_id,
        "username": row.username or username,
    }


@app.post("/auth/login")
async def login_with_password(body: LoginRequest):
    """Exchange username + one-time password for a session cookie."""
    username = _normalize_login_username(body.username)
    password = (body.password or "").strip().upper()
    if not username or not password:
        raise HTTPException(status_code=400, detail="Username and password are required")

    entry, error_code = _consume_login_password(username, password)
    if error_code == "missing":
        raise HTTPException(status_code=401, detail="Request a new password first")
    if error_code == "expired":
        raise HTTPException(status_code=401, detail="Password expired. Request a new one")
    if error_code == "invalid":
        raise HTTPException(status_code=401, detail="Invalid password")

    next_url = _sanitize_next_url(body.next)
    loop = asyncio.get_event_loop()

    def _create_session_from_password():
        session = db_manager.get_session()
        try:
            row = session.execute(
                text("SELECT user_id FROM app_user WHERE user_id = :uid"),
                {"uid": entry["user_id"]},
            ).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="User not found")
            token = _make_session_token(session, row.user_id)
            session.execute(
                text("UPDATE app_user SET last_seen_at = NOW() WHERE user_id = :uid"),
                {"uid": row.user_id},
            )
            session.commit()
            return {"token": token, "user_id": row.user_id}
        except HTTPException:
            raise
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    result = await loop.run_in_executor(None, _create_session_from_password)
    response = JSONResponse({
        "status": "ok",
        "redirect_to": next_url,
        "user_id": result["user_id"],
    })
    response.set_cookie(
        key="session",
        value=result["token"],
        path="/",
        max_age=86400,
        httponly=True,
        samesite="lax",
        secure=True,
    )
    return response


@app.get("/auth/check-telegram/{telegram_id}")
async def check_telegram_user(telegram_id: int, request: Request):
    """Проверить, существует ли пользователь с telegram_id в БД. Только внутренняя сеть."""
    if _is_tunnel_request(request):
        raise HTTPException(status_code=403, detail="Only available from internal network")
    loop = asyncio.get_event_loop()
    def _check():
        session = db_manager.get_session()
        try:
            row = session.execute(
                text("SELECT user_id FROM app_user WHERE telegram_id = :tid"),
                {"tid": telegram_id},
            ).fetchone()
            return {"allowed": row is not None, "telegram_id": telegram_id}
        finally:
            session.close()
    return await loop.run_in_executor(None, _check)


@app.get("/auth/check")
async def check_auth_session(token: str = Query(...)):
    """Проверить валидность токена сессии."""
    loop = asyncio.get_event_loop()
    user = await loop.run_in_executor(None, _get_session_user_sync, token)
    if not user:
        return {"valid": False}
    return {"valid": True, "display_name": user["display_name"], "is_admin": user["is_admin"]}


@app.get("/auth/me")
async def get_me(request: Request):
    """Возвращает возможности текущей сессии (для UI)."""
    is_tunnel = _is_tunnel_request(request)
    user_id = getattr(request.state, "user_id", None)
    is_admin = bool(getattr(request.state, "is_admin", False)) if user_id is not None else False
    perms = list(getattr(request.state, "user_permissions", set())) if user_id is not None and not is_admin else []
    if user_id is None:
        return {
            "authenticated": False,
            "user_id": None,
            "is_admin": False,
            "can_delete": False,
            "via_tunnel": is_tunnel,
            "permissions": [],
            "person_id": None,
            "person_name": None,
        }
    # Load person_id and person_name for current user
    person_id = None
    person_name = None
    try:
        session = db_manager.get_session()
        try:
            row = session.execute(
                text("SELECT u.person_id, p.name FROM app_user u "
                     "LEFT JOIN person p ON u.person_id = p.person_id "
                     "WHERE u.user_id = :uid"),
                {"uid": user_id}
            ).fetchone()
            if row:
                person_id = row.person_id
                person_name = row.name
        finally:
            session.close()
    except Exception:
        pass
    return {
        "authenticated": True,
        "user_id": user_id,
        "is_admin": is_admin,
        "can_delete": not is_tunnel,
        "via_tunnel": is_tunnel,
        "permissions": perms,
        "person_id": person_id,
        "person_name": person_name,
    }


@app.get("/auth/logout")
async def logout(request: Request):
    """Завершить сессию, удалить cookie."""
    token = request.cookies.get("session")
    if token:
        loop = asyncio.get_event_loop()
        def _del():
            session = db_manager.get_session()
            try:
                session.execute(text("DELETE FROM user_session WHERE token = :token"), {"token": token})
                session.commit()
            finally:
                session.close()
        await loop.run_in_executor(None, _del)
        _session_update_times.pop(token, None)
    resp = JSONResponse({"status": "logged out"})
    resp.delete_cookie("session")
    return resp


# ==================== RBAC: User & Permission Management ====================

@app.get("/admin/sections")
async def list_sections(request: Request):
    """Список всех API секций (для админ UI)."""
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin only")
    loop = asyncio.get_event_loop()
    def _load():
        session = db_manager.get_session()
        try:
            rows = session.execute(
                text("SELECT section_code, section_name, description, is_public, is_admin_only, sort_order "
                     "FROM api_section ORDER BY sort_order")
            ).fetchall()
            # Load functions grouped by section
            func_rows = session.execute(
                text("SELECT function_code, section_code, function_name, description, sort_order "
                     "FROM api_function ORDER BY section_code, sort_order")
            ).fetchall()
            funcs_by_section = {}
            for f in func_rows:
                funcs_by_section.setdefault(f.section_code, []).append({
                    "function_code": f.function_code,
                    "function_name": f.function_name,
                    "description": f.description,
                    "sort_order": f.sort_order,
                })
            return [
                {"section_code": r.section_code, "section_name": r.section_name,
                 "description": r.description, "is_public": bool(r.is_public),
                 "is_admin_only": bool(r.is_admin_only), "sort_order": r.sort_order,
                 "functions": funcs_by_section.get(r.section_code, [])}
                for r in rows
            ]
        finally:
            session.close()
    sections = await loop.run_in_executor(None, _load)
    return {"sections": sections}


@app.get("/admin/users")
async def list_users(request: Request):
    """Список всех пользователей с их правами."""
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin only")
    loop = asyncio.get_event_loop()
    def _load():
        session = db_manager.get_session()
        try:
            users = session.execute(
                text("SELECT u.user_id, u.telegram_id, u.username, u.display_name, u.is_admin, "
                     "u.created_at, u.last_seen_at, u.person_id, p.name as person_name "
                     "FROM app_user u LEFT JOIN person p ON u.person_id = p.person_id "
                     "ORDER BY u.user_id")
            ).fetchall()
            result = []
            for u in users:
                perms = session.execute(
                    text("SELECT function_code FROM user_function_permission WHERE user_id = :uid"),
                    {"uid": u.user_id},
                ).fetchall()
                result.append({
                    "user_id": u.user_id,
                    "telegram_id": u.telegram_id,
                    "username": u.username,
                    "display_name": u.display_name,
                    "is_admin": bool(u.is_admin),
                    "created_at": u.created_at.isoformat() if u.created_at else None,
                    "last_seen_at": u.last_seen_at.isoformat() if u.last_seen_at else None,
                    "person_id": u.person_id,
                    "person_name": u.person_name,
                    "permissions": [r.function_code for r in perms],
                })
            return result
        finally:
            session.close()
    users = await loop.run_in_executor(None, _load)
    return {"users": users}


class UserUpdateRequest(BaseModel):
    is_admin: Optional[bool] = None
    display_name: Optional[str] = None
    person_id: Optional[int] = None


@app.put("/admin/users/{user_id}")
async def update_user(user_id: int, body: UserUpdateRequest, request: Request):
    """Обновить пользователя (is_admin, display_name)."""
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin only")
    loop = asyncio.get_event_loop()
    def _update():
        session = db_manager.get_session()
        try:
            row = session.execute(text("SELECT user_id FROM app_user WHERE user_id = :uid"), {"uid": user_id}).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="User not found")
            updates = []
            params = {"uid": user_id}
            if body.is_admin is not None:
                updates.append("is_admin = :is_admin")
                params["is_admin"] = body.is_admin
            if body.display_name is not None:
                updates.append("display_name = :dn")
                params["dn"] = body.display_name
            if body.person_id is not None:
                # person_id=0 means clear association
                pid = body.person_id if body.person_id > 0 else None
                updates.append("person_id = :pid")
                params["pid"] = pid
            if updates:
                session.execute(text(f"UPDATE app_user SET {', '.join(updates)} WHERE user_id = :uid"), params)
                session.commit()
            return {"status": "ok"}
        except HTTPException:
            raise
        except Exception as e:
            session.rollback()
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            session.close()
    return await loop.run_in_executor(None, _update)


@app.delete("/admin/users/{user_id}")
async def delete_user(user_id: int, request: Request):
    """Удалить пользователя."""
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin only")
    if user_id == 1:
        raise HTTPException(status_code=400, detail="Cannot delete root admin")
    loop = asyncio.get_event_loop()
    def _delete():
        session = db_manager.get_session()
        try:
            session.execute(text("DELETE FROM app_user WHERE user_id = :uid"), {"uid": user_id})
            session.commit()
            return {"status": "ok"}
        except Exception as e:
            session.rollback()
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            session.close()
    return await loop.run_in_executor(None, _delete)


@app.get("/admin/users/{user_id}/permissions")
async def get_user_permissions(user_id: int, request: Request):
    """Получить права пользователя (function_codes)."""
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin only")
    loop = asyncio.get_event_loop()
    def _load():
        session = db_manager.get_session()
        try:
            rows = session.execute(
                text("SELECT function_code FROM user_function_permission WHERE user_id = :uid"),
                {"uid": user_id},
            ).fetchall()
            return [r.function_code for r in rows]
        finally:
            session.close()
    perms = await loop.run_in_executor(None, _load)
    return {"user_id": user_id, "permissions": perms}


class SetPermissionsRequest(BaseModel):
    permissions: List[str]  # list of function_codes


@app.put("/admin/users/{user_id}/permissions")
async def set_user_permissions(user_id: int, body: SetPermissionsRequest, request: Request):
    """Установить права пользователя (полная замена function_codes)."""
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin only")
    loop = asyncio.get_event_loop()
    def _set():
        session = db_manager.get_session()
        try:
            # Verify user exists
            row = session.execute(text("SELECT user_id FROM app_user WHERE user_id = :uid"), {"uid": user_id}).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="User not found")
            # Delete old function permissions
            session.execute(text("DELETE FROM user_function_permission WHERE user_id = :uid"), {"uid": user_id})
            # Insert new permissions (validate function_codes exist)
            if body.permissions:
                valid_funcs = session.execute(
                    text("SELECT function_code FROM api_function WHERE function_code = ANY(:codes)"),
                    {"codes": body.permissions},
                ).fetchall()
                valid_codes = {r.function_code for r in valid_funcs}
                for code in body.permissions:
                    if code in valid_codes:
                        session.execute(
                            text("INSERT INTO user_function_permission (user_id, function_code) VALUES (:uid, :fc) ON CONFLICT DO NOTHING"),
                            {"uid": user_id, "fc": code},
                        )
            session.commit()
            return {"status": "ok", "permissions": body.permissions}
        except HTTPException:
            raise
        except Exception as e:
            session.rollback()
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            session.close()
    return await loop.run_in_executor(None, _set)


@app.get("/health")
async def health_check():
    """Проверка здоровья API"""
    return {
        "status": "ok",
        "db_connected": db_manager.health_check() if db_manager else False,
        "clip_available": clip_embedder is not None,
        "face_detector_available": HAS_FACE_DETECTOR,
        "person_service_available": person_service is not None
    }


@app.get("/models")
async def get_available_models():
    """Получить список доступных CLIP моделей (только с данными в БД)"""
    from models.data_models import PhotoIndex, CLIP_MODEL_COLUMNS
    from sqlalchemy import func
    
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")
    
    session = db_manager.get_session()
    try:
        # Проверить какие модели имеют данные в БД
        models_with_data = []
        for model_name, column_name in CLIP_MODEL_COLUMNS.items():
            column = getattr(PhotoIndex, column_name)
            count = session.query(func.count(PhotoIndex.image_id)).filter(column != None).scalar() or 0
            if count > 0:
                models_with_data.append({
                    "name": model_name,
                    "count": count
                })
        
        return {
            "models": [m["name"] for m in models_with_data],
            "default": settings.CLIP_MODEL if any(m["name"] == settings.CLIP_MODEL for m in models_with_data) else (models_with_data[0]["name"] if models_with_data else None),
            "loaded": list(clip_embedders.keys()),
            "details": models_with_data
        }
    finally:
        session.close()


@app.get("/stats")
async def get_stats():
    """Получить статистику индексирования по моделям"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex, CLIP_MODEL_COLUMNS
    from sqlalchemy import func

    session = db_manager.get_session()
    try:
        from sqlalchemy import or_
        total_photos = session.query(PhotoIndex).count()
        
        # Статистика по моделям - считаем не-null значения для каждой колонки
        indexed_by_model = {}
        for model_name, column_name in CLIP_MODEL_COLUMNS.items():
            column = getattr(PhotoIndex, column_name)
            count = session.query(func.count(PhotoIndex.image_id)).filter(column != None).scalar() or 0
            indexed_by_model[model_name] = count
                
        # Общее число проиндексированных (хотя бы одной моделью)
        indexed_photos = session.query(PhotoIndex).filter(
            or_(*(getattr(PhotoIndex, column) != None for column in CLIP_MODEL_COLUMNS.values()))
        ).count()

        # Faces stats
        from models.data_models import Face
        total_faces = session.query(func.count(Face.face_id)).scalar() or 0

        # pHash stats
        phash_count = session.query(func.count(PhotoIndex.image_id)).filter(
            PhotoIndex.phash != None, PhotoIndex.phash != ''
        ).scalar() or 0

        # Failed files count
        failed_count = session.query(func.count(PhotoIndex.image_id)).filter(
            PhotoIndex.index_failed == True
        ).scalar() or 0

        # System tag stats
        from models.data_models import Tag, PhotoTag
        system_tag_counts = {}
        system_tags = session.query(Tag).filter(Tag.is_system == True).all()
        for tag in system_tags:
            cnt = session.query(func.count(PhotoTag.image_id)).filter(PhotoTag.tag_id == tag.tag_id).scalar() or 0
            system_tag_counts[tag.name] = cnt

        return {
            "total_photos": total_photos,
            "indexed_photos": indexed_photos,
            "pending_photos": total_photos - indexed_photos,
            "indexed_by_model": indexed_by_model,
            "active_model": clip_embedder.model_name if clip_embedder else None,
            "total_faces": total_faces,
            "phash_count": phash_count,
            "failed_count": failed_count,
            "system_tag_counts": system_tag_counts,
        }
    finally:
        session.close()


@app.get("/files/unindexed")
async def get_unindexed_files(model: Optional[str] = Query(None, description="CLIP model name")):
    """Get list of file paths that are not indexed for the specified model"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    from models.data_models import PhotoIndex, CLIP_MODEL_COLUMNS

    # Determine which model to check
    model_name = model or (clip_embedder.model_name if clip_embedder else settings.CLIP_MODEL)

    if model_name not in CLIP_MODEL_COLUMNS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")

    column_name = CLIP_MODEL_COLUMNS[model_name]
    column = getattr(PhotoIndex, column_name)

    session = db_manager.get_session()
    try:
        # Get file paths where embedding is NULL for this model AND not marked as permanently failed
        unindexed = session.query(PhotoIndex.file_path).filter(
            column == None,
            PhotoIndex.index_failed != True,
        ).all()
        return {
            "model": model_name,
            "count": len(unindexed),
            "files": [row.file_path for row in unindexed]
        }
    finally:
        session.close()


def get_clip_embedder(model_name: Optional[str] = None) -> 'CLIPEmbedder':
    """
    Получить CLIP embedder для указанной модели.
    Если модель уже загружена - вернуть из кэша, иначе загрузить и закэшировать.
    
    Args:
        model_name: Имя модели (ViT-B/32, ViT-B/16, ViT-L/14, SigLIP) или None для модели по умолчанию
        
    Returns:
        CLIPEmbedder instance
    """
    global clip_embedders, clip_embedder
    
    if not HAS_CLIP:
        raise HTTPException(status_code=503, detail="CLIP не доступен")
    
    # Использовать модель по умолчанию
    if model_name is None:
        if clip_embedder is None:
            raise HTTPException(status_code=503, detail="CLIP embedder не инициализирован")
        return clip_embedder
    
    # Проверить, загружена ли уже эта модель
    if model_name in clip_embedders:
        return clip_embedders[model_name]
    
    # Загрузить новую модель
    try:
        with _model_load_lock:
            if model_name in clip_embedders:    # another request loaded it meanwhile
                return clip_embedders[model_name]
            logger.info(f"Загрузка новой модели CLIP: {model_name}")
            new_embedder = CLIPEmbedder(model_name, settings.SEARCH_DEVICE)
            clip_embedders[model_name] = new_embedder
        logger.info(f"Модель {model_name} загружена и закэширована")
        return new_embedder
    except Exception as e:
        logger.error(f"Ошибка загрузки модели {model_name}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Не удалось загрузить модель {model_name}")


# Search queries repeat a lot (paging, re-sorting, the same chip clicked twice),
# so translations are cached instead of hitting a translator every time.
_translation_cache: "OrderedDict[str, str]" = OrderedDict()
_TRANSLATION_CACHE_MAX = 1000


async def _translate_with_claude(query: str) -> Optional[str]:
    """Fallback translator. The free Google endpoint used by deep-translator
    rate-limits by IP and has blocked this server outright (TooManyRequests on
    every call since at least 2026-11-11), which silently left every Russian
    query untranslated."""
    try:
        client = _get_anthropic_client()
        response = await client.messages.create(
            model=settings.ANTHROPIC_MODEL,
            max_tokens=1024,  # the thinking counts too
            system=("Translate the user's photo search query into English. "
                    "Reply with the translation only - no quotes, no comments. "
                    "If it is already English, repeat it unchanged."),
            messages=[{"role": "user", "content": query}],
            output_config={"effort": "low"},
        )
        # A refusal or a cut-off answer must not get into the translation cache
        if response.stop_reason != "end_turn":
            logger.warning(f"Claude translation stopped: {response.stop_reason}")
            return None
        return _claude_text(response) or None
    except Exception as e:
        logger.warning(f"Claude translation failed: {e}")
        return None


async def translate_query(query: str) -> str:
    """Translate a search query to English: Google first, Claude as fallback."""
    q = query.strip()
    # Plain ASCII is English already - no translator call needed
    if not q or q.isascii():
        return query
    cached = _translation_cache.get(q)
    if cached is not None:
        _translation_cache.move_to_end(q)
        return cached

    translated = None
    source = None
    if HAS_TRANSLATOR and translator:
        try:
            # deep-translator is blocking HTTP; keep it off the event loop
            translated = await asyncio.to_thread(translator.translate, q)
            source = "google"
        except Exception as e:
            logger.warning(f"Google translation failed, falling back to Claude: {e}")
    if not translated:
        translated = await _translate_with_claude(q)
        source = "claude"
    if not translated:
        return query

    translated = translated.strip()
    logger.info(f"Translated ({source}): '{q}' -> '{translated}'")
    _translation_cache[q] = translated
    if len(_translation_cache) > _TRANSLATION_CACHE_MAX:
        _translation_cache.popitem(last=False)
    return translated


# The OpenAI CLIP models only read English. Cyrillic text that reaches them
# (translation off, or the translator failing) becomes a garbage embedding that
# still scores above their noise floor - measured: "на море" got 130 "hits"
# per ViT model at cosine 0.31-0.33, photos with no sea at all. SigLIP is the
# only multilingual model, so such a query is searched with SigLIP alone.
MULTILINGUAL_CLIP_MODELS = ["SigLIP"]

# Mistral alone beat every mix with the older models (Dec 23, 2026), and it reads Russian.
# The older four are searched together while CLIP_MODEL names one of them: that is the way back.
FUSED_CLIP_MODELS = ["SigLIP", "ViT-L/14", "ViT-B/16", "ViT-B/32"]


def _search_models(query: str) -> List[str]:
    if settings.CLIP_MODEL == "Mistral":
        return ["Mistral"]
    return MULTILINGUAL_CLIP_MODELS if _needs_multilingual_model(query) else FUSED_CLIP_MODELS


def _needs_multilingual_model(query: str) -> bool:
    """True if the query still contains Cyrillic, i.e. it is not English."""
    return any(0x0400 <= ord(ch) <= 0x04FF for ch in query)


@app.post("/search/text", response_model=TextSearchResponse)
async def search_by_text(request: TextSearchRequest, fastapi_request: Request):
    """
    Поиск фотографий по текстовому описанию (CLIP)

    Если query пустой — возвращает фото по фильтрам (formats, person_ids).
    multi_model=True — мультимодельный поиск (RRF по всем загруженным моделям).

    Пример: {"query": "кошка на диване", "top_k": 10, "model": "SigLIP"}
    """
    # include_hidden доступен только администраторам
    include_hidden = request.include_hidden and getattr(fastapi_request.state, "is_admin", False)
    t_start = time.perf_counter()
    query = request.query
    if request.translate and query.strip():
        query = await translate_query(query)
    if request.place_album_ids:
        # which photos are in somebody's private album is not for everybody
        allowed = await run_in_threadpool(_load_albums_for_search, getattr(fastapi_request.state, "user_id", 1),
                                          getattr(fastapi_request.state, "is_admin", False))
        request.place_album_ids = [a for a in request.place_album_ids if a in allowed]
    # The model and the SQL take up to seconds: in a thread, or every other request waits
    return await run_in_threadpool(_search_by_text, request, include_hidden, query,
                                   time.perf_counter() - t_start)


def _search_by_text(request: TextSearchRequest, include_hidden: bool, query: str, t_tr_done: float):
    """/search/text after the translation: query is what the models get."""
    translated = query if query != request.query else None
    try:
        import time as _time
        t_start = _time.perf_counter() - t_tr_done

        # Build geo_filters if bounds provided
        geo_filters = None
        if request.min_lat is not None and request.max_lat is not None:
            geo_filters = {
                'min_lat': request.min_lat,
                'max_lat': request.max_lat,
                'min_lon': request.min_lon,
                'max_lon': request.max_lon,
                'album_ids': request.place_album_ids
            }

        # Если запрос пустой — поиск только по фильтрам (без CLIP).
        # Не требуем загруженную CLIP модель: фильтр-поиск работает на чистом SQL,
        # а во время индексации модель по умолчанию может быть выгружена (VRAM).
        if not request.query.strip():
            results = search_by_filters_only(
                top_k=request.top_k,
                offset=request.offset,
                formats=request.formats,
                person_ids=request.person_ids,
                person_mode=request.person_mode,
                date_from=request.date_from,
                date_to=request.date_to,
                geo_filters=geo_filters,
                tag_ids=request.tag_ids,
                exclude_tag_ids=request.exclude_tag_ids,
                include_hidden=include_hidden,
                sort_by=request.sort_by
            )
            logger.info(f"[SEARCH] Filter-only: {len(results)} results in {_time.perf_counter()-t_start:.3f}s")
            model_name = request.model or (clip_embedder.model_name if clip_embedder else settings.CLIP_MODEL)
            return TextSearchResponse(
                results=results,
                translated_query=None,
                model=model_name,
                has_more=len(results) == request.top_k
            )

        # Мультимодельный поиск (RRF по всем загруженным моделям)
        if request.multi_model:
            t_clip = _time.perf_counter()
            image_ids, sim_map, vote_map, conf_map = clip_search_image_ids(
                clip_query=query,
                top_k=500,
                formats=request.formats,
                person_ids=request.person_ids,
                person_mode=request.person_mode,
                date_from=request.date_from,
                date_to=request.date_to,
                geo_filters=geo_filters,
                tag_ids=request.tag_ids,
                exclude_tag_ids=request.exclude_tag_ids,
                include_hidden=include_hidden,
                min_confidence=request.similarity_threshold
            )
            t_clip_done = _time.perf_counter() - t_clip
            # Repeats of a shot stay in the answer, marked, and do not use up top_k
            repeats = find_repeats(image_ids)
            kept, shown = [], 0
            for i in image_ids:
                if i not in repeats:
                    if shown == request.top_k:
                        break
                    shown += 1
                kept.append(i)
            image_ids = kept
            t_fetch = _time.perf_counter()
            results = fetch_search_results_by_ids(image_ids, formats=request.formats,
                                                   date_from=request.date_from, date_to=request.date_to,
                                                   geo_filters=geo_filters,
                                                   exclude_tag_ids=request.exclude_tag_ids,
                                                   include_hidden=include_hidden,
                                                   similarity_map=sim_map, vote_map=vote_map,
                                                   confidence_map=conf_map, repeats=repeats)
            t_fetch_done = _time.perf_counter() - t_fetch
            t_total = _time.perf_counter() - t_start
            logger.info(f"[SEARCH] RRF '{request.query[:50]}' → {len(results)} results | "
                        f"translate: {t_tr_done:.3f}s, CLIP: {t_clip_done:.3f}s, fetch: {t_fetch_done:.3f}s, total: {t_total:.3f}s")

            return TextSearchResponse(
                results=results,
                translated_query=translated,
                model="Mistral" if settings.CLIP_MODEL == "Mistral" else "Multi-model RRF"
            )

        # Одномодельный поиск
        embedder = get_clip_embedder(request.model)
        t_emb = _time.perf_counter()
        text_embedding = embedder.embed_text(query)
        t_emb_done = _time.perf_counter() - t_emb

        if text_embedding is None:
            raise HTTPException(status_code=400, detail="Ошибка обработки текста")

        t_search = _time.perf_counter()
        results = search_by_clip_embedding(
            embedding=text_embedding.tolist(),
            top_k=request.top_k,
            threshold=request.similarity_threshold,
            model_name=embedder.model_name,
            formats=request.formats,
            person_ids=request.person_ids,
            person_mode=request.person_mode,
            date_from=request.date_from,
            date_to=request.date_to,
            geo_filters=geo_filters,
            tag_ids=request.tag_ids,
            exclude_tag_ids=request.exclude_tag_ids,
            include_hidden=include_hidden
        )
        t_search_done = _time.perf_counter() - t_search
        t_total = _time.perf_counter() - t_start
        logger.info(f"[SEARCH] {embedder.model_name} '{request.query[:50]}' → {len(results)} results | "
                    f"translate: {t_tr_done:.3f}s, embed: {t_emb_done:.3f}s, search: {t_search_done:.3f}s, total: {t_total:.3f}s")

        return TextSearchResponse(
            results=results,
            translated_query=translated,
            model=embedder.model_name
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка текстового поиска: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search/image", response_model=TextSearchResponse)
def search_by_image(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Query(100, ge=1, le=200),
    similarity_threshold: float = Query(0.1, ge=0, le=1),  # Lowered for better recall
    model: Optional[str] = Query(None, description="CLIP model (ViT-B/32, ViT-B/16, ViT-L/14, SigLIP)"),
    tag_ids: Optional[str] = Query(None, description="Comma-separated tag IDs to include (AND logic)"),
    exclude_tag_ids: Optional[str] = Query(None, description="Comma-separated tag IDs to exclude"),
    include_hidden: bool = Query(False)
):
    """
    Поиск похожих фотографий по загруженному изображению
    """
    try:
        # Получить embedder для указанной модели
        embedder = get_clip_embedder(model)
        
        import io
        from PIL import Image
        import numpy as np

        # Прочитать загруженный файл
        contents = file.file.read()
        from services.clip_embedder import upright_rgb
        image_array = np.array(upright_rgb(Image.open(io.BytesIO(contents))))

        # Получить эмбиддинг изображения
        image_embedding = embedder.embed_image(image_array)

        if image_embedding is None:
            raise HTTPException(status_code=400, detail="Ошибка обработки изображения")

        # Parse tag filter params
        parsed_tag_ids = [int(x) for x in tag_ids.split(',') if x.strip()] if tag_ids else None
        parsed_exclude_tag_ids = [int(x) for x in exclude_tag_ids.split(',') if x.strip()] if exclude_tag_ids else None

        # Security: include_hidden only for admin
        is_admin = getattr(request.state, "is_admin", False)
        safe_include_hidden = include_hidden and is_admin

        # Выполнить поиск
        results = search_by_clip_embedding(
            embedding=image_embedding.tolist(),
            top_k=top_k,
            threshold=similarity_threshold,
            model_name=embedder.model_name,
            tag_ids=parsed_tag_ids,
            exclude_tag_ids=parsed_exclude_tag_ids,
            include_hidden=safe_include_hidden
        )

        return TextSearchResponse(results=results, model=embedder.model_name)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка поиска по изображению: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/search/similar/{image_id}", response_model=TextSearchResponse)
def search_similar_by_id(
    image_id: int,
    request: Request,
    top_k: int = Query(50, ge=1, le=200),
    similarity_threshold: float = Query(0.01, ge=0, le=1),
    model: Optional[str] = Query(None),
    tag_ids: Optional[str] = Query(None, description="Comma-separated tag IDs to include (AND logic)"),
    exclude_tag_ids: Optional[str] = Query(None, description="Comma-separated tag IDs to exclude"),
    include_hidden: bool = Query(False)
):
    """
    Найти похожие фотографии по хранящемуся в БД эмбеддингу.
    Не требует повторной обработки изображения — использует уже вычисленный вектор.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import CLIP_MODEL_COLUMNS
    from sqlalchemy import text as sa_text

    model_name = model or (clip_embedder.model_name if clip_embedder else "SigLIP")
    embedding_col = CLIP_MODEL_COLUMNS.get(model_name)
    if not embedding_col:
        raise HTTPException(status_code=400, detail=f"Неизвестная модель: {model_name}")

    # Parse tag filter params
    parsed_tag_ids = [int(x) for x in tag_ids.split(',') if x.strip()] if tag_ids else None
    parsed_exclude_tag_ids = [int(x) for x in exclude_tag_ids.split(',') if x.strip()] if exclude_tag_ids else None

    # Security: include_hidden only for admin
    is_admin = getattr(request.state, "is_admin", False)
    if include_hidden and not is_admin:
        include_hidden = False

    # Build filter clauses
    tag_filter = _build_tag_filter_sql(parsed_tag_ids)
    exclude_filter = _build_tag_exclude_filter_sql(parsed_exclude_tag_ids)
    hidden_filter = _build_hidden_filter_sql(include_hidden)

    session = db_manager.get_session()
    try:
        # No alias on photo_index: the shared filter helpers reference it by its
        # table name (_HIDDEN_SUBQUERY uses photo_index.image_id), and an alias
        # hides that name - every non-admin call failed with "invalid reference
        # to FROM-clause entry for table photo_index".
        # The vector must reach ORDER BY as a scalar subquery: joined in as a row source it
        # kept the planner off the HNSW index, and every call read the whole table (3-4 s).
        ref = f"(SELECT r.{embedding_col} FROM photo_index r WHERE r.image_id = :ref_id)"
        _set_ef_search(session, top_k)
        # Few photos carry a tag: compare with all of them (+ 0 = not by the index, which
        # lost 14 of 50 when the tagged photos lie far from this one)
        exact = "+ 0" if parsed_tag_ids else ""
        query = sa_text(f"""
            SELECT
                photo_index.image_id, photo_index.file_path, photo_index.file_name,
                photo_index.file_format, photo_index.latitude, photo_index.longitude,
                photo_index.photo_date, photo_index.exif_data,
                1 - (photo_index.{embedding_col} <=> {ref}) AS similarity
            FROM photo_index
            WHERE photo_index.{embedding_col} IS NOT NULL
              AND photo_index.image_id != :ref_id
              AND 1 - (photo_index.{embedding_col} <=> {ref}) >= :threshold
              {hidden_filter}
              {tag_filter}
              {exclude_filter}
            ORDER BY (photo_index.{embedding_col} <=> {ref}) {exact}
            LIMIT :top_k
        """)

        rows = session.execute(query, {
            "ref_id": image_id,
            "threshold": similarity_threshold,
            "top_k": top_k
        }).fetchall()

        if not rows and session.execute(
            sa_text(f"SELECT 1 FROM photo_index WHERE image_id = :id AND {embedding_col} IS NOT NULL"),
            {"id": image_id}
        ).first() is None:
            raise HTTPException(status_code=404, detail="Эмбеддинг для этого фото не найден")

        results = []
        for row in rows:
            exif = row.exif_data if isinstance(row.exif_data, dict) else {}
            results.append(SearchResult(
                image_id=row.image_id,
                file_path=row.file_path,
                file_name=row.file_name,
                similarity=round(float(row.similarity), 4),
                file_format=row.file_format,
                latitude=row.latitude,
                longitude=row.longitude,
                photo_date=row.photo_date.isoformat() if row.photo_date else None,
                rotation=exif.get("UserRotation", 0) or 0
            ))

        # Batch-load tags for all results
        if results:
            tags_map = _batch_load_tags(session, [r.image_id for r in results])
            for r in results:
                r.tags = tags_map.get(r.image_id, [])

        return TextSearchResponse(results=results, model=model_name)

    finally:
        session.close()


@app.get("/photo/{image_id}")
async def get_photo_info(image_id: int):
    """Получить информацию о фотографии"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    try:
        from models.data_models import PhotoIndex, PhotoTag, Tag

        session = db_manager.get_session()

        try:
            photo = session.query(PhotoIndex).filter_by(image_id=image_id).first()

            if not photo:
                raise HTTPException(status_code=404, detail="Фотография не найдена")

            # Загрузить теги фото
            tags = session.query(Tag).join(PhotoTag, PhotoTag.tag_id == Tag.tag_id).filter(
                PhotoTag.image_id == image_id
            ).all()
            tags_data = [{"tag_id": t.tag_id, "name": t.name, "is_system": t.is_system, "color": t.color}
                         for t in tags]

            return {
                "image_id": photo.image_id,
                "file_path": photo.file_path,
                "file_name": photo.file_name,
                "file_format": photo.file_format,
                "width": photo.width,
                "height": photo.height,
                "file_size": photo.file_size,
                "photo_date": photo.photo_date,
                "latitude": photo.latitude,
                "longitude": photo.longitude,
                "exif_data": photo.exif_data,
                "rotation": (photo.exif_data or {}).get("UserRotation", 0) if isinstance(photo.exif_data, dict) else 0,
                "tags": tags_data,
                "is_hidden": any(t.get("is_system") for t in tags_data),
            }

        finally:
            session.close()

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка получения информации о фотографии: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Поворот фотографии ====================


@app.post("/photo/{image_id}/rotate")
async def rotate_photo(
    image_id: int,
    degrees: int = Query(90, description="Degrees to rotate CW (+) or CCW (-), multiple of 90"),
):
    """
    Повернуть фотографию (не разрушающий поворот).

    Поворот хранится в exif_data['UserRotation'] таблицы photo_index.
    Оригинальный файл не изменяется — поворот применяется при отдаче изображений.
    Bbox лиц пересчитываются математически без повторной детекции.

    degrees: +90 = по часовой стрелке, -90 = против (или 270)
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    # Normalize degrees to 90 / 180 / 270
    degrees = degrees % 360
    if degrees not in (0, 90, 180, 270):
        raise HTTPException(status_code=400, detail="degrees must be a multiple of 90")
    if degrees == 0:
        return {"image_id": image_id, "rotation": 0, "message": "No change"}

    from models.data_models import PhotoIndex, Face as FaceModel
    from sqlalchemy.orm.attributes import flag_modified
    import glob as _glob

    session = db_manager.get_session()
    try:
        photo = session.query(PhotoIndex).filter_by(image_id=image_id).first()
        if not photo:
            raise HTTPException(status_code=404, detail="Фотография не найдена")

        # Read current user rotation from exif_data
        exif = photo.exif_data if isinstance(photo.exif_data, dict) else {}
        old_rotation = exif.get("UserRotation", 0) or 0
        new_rotation = (old_rotation + degrees) % 360

        # Current DB dimensions (post-EXIF + post-old-rotation)
        W = photo.width or 1
        H = photo.height or 1

        # Transform face bboxes for the applied delta
        faces = session.query(FaceModel).filter_by(image_id=image_id).all()
        for face in faces:
            x1, y1, x2, y2 = face.bbox_x1, face.bbox_y1, face.bbox_x2, face.bbox_y2
            if degrees == 90:
                face.bbox_x1 = H - y2
                face.bbox_y1 = x1
                face.bbox_x2 = H - y1
                face.bbox_y2 = x2
            elif degrees == 180:
                face.bbox_x1 = W - x2
                face.bbox_y1 = H - y2
                face.bbox_x2 = W - x1
                face.bbox_y2 = H - y1
            elif degrees == 270:
                face.bbox_x1 = y1
                face.bbox_y1 = W - x2
                face.bbox_x2 = y2
                face.bbox_y2 = W - x1

        # Swap width/height for 90°/270°
        if degrees in (90, 270):
            photo.width, photo.height = H, W

        # Save rotation into exif_data (creates dict if was NULL)
        new_exif = dict(exif)
        new_exif["UserRotation"] = new_rotation
        photo.exif_data = new_exif
        flag_modified(photo, "exif_data")  # tell SQLAlchemy JSONB was mutated
        session.commit()

        # Invalidate thumbnail cache for this image
        _thumb_mem_cache.evict_by_prefix(f"{image_id}_")
        import os as _os
        cache_dir = settings.THUMB_CACHE_DIR
        for cache_file in _glob.glob(_os.path.join(cache_dir, f"{image_id}_*.jpg")):
            try:
                _os.remove(cache_file)
            except OSError:
                pass

        return {
            "image_id": image_id,
            "rotation": new_rotation,
            "width": photo.width,
            "height": photo.height,
        }

    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        logger.error(f"Ошибка поворота фото {image_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.post("/photo/{image_id}/update")
async def update_photo_metadata(
    image_id: int,
    request: Request,
):
    """
    Обновить метаданные фото (дата снимка, GPS).
    Только для админа (is_admin).
    Body JSON: {photo_date?: "2024-01-15T10:30:00", latitude?: 54.5, longitude?: 16.5}
    """
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администратора")
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex
    body = await request.json()

    session = db_manager.get_session()
    try:
        photo = session.query(PhotoIndex).filter_by(image_id=image_id).first()
        if not photo:
            raise HTTPException(status_code=404, detail="Фотография не найдена")

        updated_fields = []

        # Update photo_date
        if "photo_date" in body:
            val = body["photo_date"]
            # Set by hand, so it is no longer an approximate one
            from services.photo_date import SOURCE_KEY
            if isinstance(photo.exif_data, dict) and SOURCE_KEY in photo.exif_data:
                photo.exif_data = {k: v for k, v in photo.exif_data.items() if k != SOURCE_KEY}
            if val is None or val == "":
                photo.photo_date = None
                updated_fields.append("photo_date")
            else:
                from datetime import datetime as _dt
                try:
                    photo.photo_date = _dt.fromisoformat(val.replace("Z", "+00:00"))
                    updated_fields.append("photo_date")
                except (ValueError, AttributeError):
                    raise HTTPException(status_code=400, detail=f"Неверный формат даты: {val}")

        # Update GPS
        if "latitude" in body and "longitude" in body:
            lat = body["latitude"]
            lon = body["longitude"]
            if lat is None or lon is None:
                photo.latitude = None
                photo.longitude = None
            else:
                photo.latitude = float(lat)
                photo.longitude = float(lon)
            updated_fields.append("gps")

        if not updated_fields:
            raise HTTPException(status_code=400, detail="Нет полей для обновления")

        session.commit()

        # Invalidate exif cache in ExifInfo (client-side)
        return {
            "image_id": image_id,
            "updated": updated_fields,
            "photo_date": photo.photo_date.isoformat() if photo.photo_date else None,
            "latitude": photo.latitude,
            "longitude": photo.longitude,
        }
    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        logger.error(f"Ошибка обновления метаданных фото {image_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


# ==================== Endpoints для отдачи изображений ===================

def get_photo_path(image_id: str) -> Optional[str]:
    """Получить путь к файлу по image_id"""
    from models.data_models import PhotoIndex
    session = db_manager.get_session()
    try:
        photo = session.query(PhotoIndex).filter_by(image_id=image_id).first()
        return photo.file_path if photo else None
    finally:
        session.close()


# RAW форматы для обработки через rawpy
RAW_EXTENSIONS = {'.nef', '.cr2', '.arw', '.dng', '.raf', '.orf', '.rw2'}


def _apply_raw_orientation_pil(file_path: str, img: 'Image.Image') -> 'Image.Image':
    """
    Apply EXIF orientation to PIL Image from RAW file.

    RAW files processed with rawpy don't have EXIF in the resulting image,
    so we need to read orientation from the original file and apply it manually.

    Args:
        file_path: Path to original RAW file
        img: PIL Image to rotate

    Returns:
        Rotated PIL Image
    """
    try:
        import exifread

        with open(file_path, 'rb') as f:
            tags = exifread.process_file(f, details=False, stop_tag='Orientation')

        orientation_tag = tags.get('Image Orientation')
        if not orientation_tag:
            return img

        from PIL import Image

        # Use integer value from exifread tag (EXIF spec: 1-8)
        orientation_val = orientation_tag.values[0] if orientation_tag.values else 1

        if orientation_val == 6:    # Rotated 90 CW
            return img.transpose(Image.Transpose.ROTATE_270)
        elif orientation_val == 3:  # Rotated 180
            return img.transpose(Image.Transpose.ROTATE_180)
        elif orientation_val == 8:  # Rotated 90 CCW
            return img.transpose(Image.Transpose.ROTATE_90)
        elif orientation_val == 2:  # Mirrored horizontal
            return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif orientation_val == 4:  # Mirrored vertical
            return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        elif orientation_val == 5:  # Mirrored horizontal + Rotated 90 CW
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return img.transpose(Image.Transpose.ROTATE_270)
        elif orientation_val == 7:  # Mirrored horizontal + Rotated 90 CCW
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return img.transpose(Image.Transpose.ROTATE_90)

        return img
    except ImportError:
        logger.debug("exifread not available for RAW orientation")
        return img
    except Exception as e:
        logger.debug(f"Failed to apply RAW orientation: {e}")
        return img


def load_image_any_format(file_path: str, fast_mode: bool = False) -> 'Image.Image':
    """
    Загрузить изображение любого формата (включая RAW)

    Args:
        file_path: путь к файлу
        fast_mode: True для быстрой загрузки (embedded JPEG для RAW) - для превью
                   False для полного качества - для просмотра
    """
    from PIL import Image, ImageOps
    import os
    import io

    ext = os.path.splitext(file_path)[1].lower()

    if ext in RAW_EXTENSIONS:
        try:
            import rawpy

            # Для превью: извлекаем встроенный JPEG (очень быстро)
            # Embedded JPEG обычно уже повернут правильно камерой
            if fast_mode:
                try:
                    with rawpy.imread(file_path) as raw:
                        thumb = raw.extract_thumb()
                        if thumb.format == rawpy.ThumbFormat.JPEG:
                            img = Image.open(io.BytesIO(thumb.data))
                            # Apply EXIF orientation if present in embedded JPEG
                            return ImageOps.exif_transpose(img)
                        elif thumb.format == rawpy.ThumbFormat.BITMAP:
                            # BITMAP doesn't have EXIF, need manual rotation
                            img = Image.fromarray(thumb.data)
                            return _apply_raw_orientation_pil(file_path, img)
                except Exception:
                    # Если нет встроенного превью, используем half_size
                    pass

            # Полная обработка RAW (или fallback для превью)
            # rawpy.postprocess() automatically applies rotation based on raw.sizes.flip
            # DO NOT apply additional EXIF rotation - it would double-rotate!
            with rawpy.imread(file_path) as raw:
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    no_auto_bright=False,
                    output_bps=8,
                    half_size=fast_mode  # half_size для превью если нет embedded JPEG
                )
            img = Image.fromarray(rgb)
            return img

        except ImportError:
            logger.warning(f"rawpy не установлен, не могу загрузить {file_path}")
            raise
        except Exception as e:
            logger.error(f"Ошибка загрузки RAW {file_path}: {e}")
            raise

    # HEIC/HEIF
    if ext in {'.heic', '.heif'}:
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            pass

    # Load image and apply EXIF orientation correction
    img = Image.open(file_path)
    # CRITICAL: Apply EXIF transpose to match the orientation that face detection sees
    from PIL import ImageOps
    img = ImageOps.exif_transpose(img)
    return img


def _apply_user_rotation(img: 'Image.Image', rotation: int) -> 'Image.Image':
    """Apply user-stored CW rotation (0/90/180/270) to a PIL image."""
    from PIL import Image as _Image
    if rotation == 90:
        return img.transpose(_Image.Transpose.ROTATE_270)   # 90° CW
    elif rotation == 180:
        return img.transpose(_Image.Transpose.ROTATE_180)
    elif rotation == 270:
        return img.transpose(_Image.Transpose.ROTATE_90)    # 90° CCW = 270° CW
    return img


def _fix_dimensions_for_exif(width, height, exif_data, file_format=None):
    """
    Correct DB-stored dimensions for EXIF orientation.
    DB may store raw pixel dimensions (pre-rotation) for JPEG/HEIC, but face bboxes
    are relative to the post-EXIF-rotation image. Returns post-rotation dimensions.
    
    RAW files are skipped because get_image_dimensions() already handles rotation
    for RAW via rawpy flip detection.
    
    EXIF Orientation values involving 90° rotation (5,6,7,8) require width/height swap.
    """
    if not width or not height or not exif_data or not isinstance(exif_data, dict):
        return width, height
    
    # RAW files already have correct post-rotation dimensions in DB
    raw_formats = {"nef", "cr2", "arw", "dng", "raf", "orf", "rw2"}
    if file_format and file_format.lower().lstrip('.') in raw_formats:
        # For RAW: only account for UserRotation
        user_rotation = exif_data.get("UserRotation", 0) or 0
        if user_rotation in (90, 270):
            return height, width
        return width, height
    
    orientation = exif_data.get("Orientation", "")
    orientation_str = str(orientation)
    
    # Detect 90° rotation from EXIF orientation string (as stored by exifread)
    # "Rotated 90 CW", "Rotated 90 CCW", "Rotated 270 CW" etc.
    needs_swap = False
    if "90" in orientation_str or "270" in orientation_str:
        needs_swap = True
    
    # Also handle numeric orientation values (5,6,7,8)
    try:
        orient_val = int(orientation)
        if orient_val in (5, 6, 7, 8):
            needs_swap = True
    except (ValueError, TypeError):
        pass
    
    # Account for UserRotation on top of EXIF
    user_rotation = exif_data.get("UserRotation", 0) or 0
    if user_rotation in (90, 270):
        needs_swap = not needs_swap
    
    if needs_swap:
        return height, width
    return width, height


def _get_photo_file_and_rotation(image_id: str):
    """Return (file_path, rotation) from DB using exif_data['UserRotation'], or (None, 0)."""
    from models.data_models import PhotoIndex
    session = db_manager.get_session()
    try:
        photo = session.query(
            PhotoIndex.file_path, PhotoIndex.exif_data
        ).filter_by(image_id=image_id).first()
        if photo:
            rotation = 0
            if photo.exif_data and isinstance(photo.exif_data, dict):
                rotation = photo.exif_data.get("UserRotation", 0) or 0
            return photo.file_path, rotation
        return None, 0
    finally:
        session.close()


@app.get("/image/{image_id}/thumb")
def get_image_thumbnail(
    image_id: str,
    size: int = Query(400, ge=50, le=800, description="Max thumbnail size in pixels"),
    r: int = Query(0, description="Rotation hint for memory cache keying (0/90/180/270)")
):
    """Получить миниатюру изображения: memory cache → disk cache → generate"""
    import os, io
    mem_key = f"{image_id}_{size}_{r}"
    _cache_headers = {"Cache-Control": "public, max-age=86400"}

    # 1. Memory cache — instant, no I/O at all
    cached_bytes = _thumb_mem_cache.get(mem_key)
    if cached_bytes is not None:
        return Response(
            content=cached_bytes,
            media_type="image/jpeg",
            headers={**_cache_headers, "X-Cache": "MEM"}
        )

    # 2. DB query — needed before disk cache check to include rotation in disk key.
    #    Cheap primary-key lookup; avoids serving stale pre-rotation thumbnails.
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    file_path, rotation = _get_photo_file_and_rotation(image_id)
    if not file_path:
        raise HTTPException(status_code=404, detail="Изображение не найдено")

    # Disk cache key encodes rotation so stale pre-rotation files are ignored.
    # rotation=0 uses the original key format for backward compatibility.
    disk_key = f"{image_id}_{size}" if not rotation else f"{image_id}_{size}_{rotation}"
    cache_file = os.path.join(settings.THUMB_CACHE_DIR, f"{disk_key}.jpg")

    # 3. Disk cache — read file, store in memory for next time
    if os.path.exists(cache_file):
        try:
            data = open(cache_file, 'rb').read()
            _thumb_mem_cache.put(mem_key, data)
            return Response(
                content=data,
                media_type="image/jpeg",
                headers={**_cache_headers, "X-Cache": "DISK"}
            )
        except OSError:
            pass  # fall through to generate

    # 4. Generate — cache miss
    try:
        # fast_mode=True для RAW: half_size ускоряет в ~4 раза
        img = load_image_any_format(file_path, fast_mode=True)
        if rotation:
            img = _apply_user_rotation(img, rotation)
        img.thumbnail((size, size), Image.Resampling.LANCZOS)

        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')

        quality = 85 if size >= 300 else 75

        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=quality)
        data = buffer.getvalue()

        # Save to disk cache (rotation-aware key)
        os.makedirs(settings.THUMB_CACHE_DIR, exist_ok=True)
        try:
            with open(cache_file, 'wb') as f:
                f.write(data)
        except OSError as cache_err:
            logger.warning(f"Failed to cache thumb {cache_file}: {cache_err}")

        # Store in memory cache
        _thumb_mem_cache.put(mem_key, data)

        return Response(
            content=data,
            media_type="image/jpeg",
            headers={**_cache_headers, "X-Cache": "MISS"}
        )

    except Exception as e:
        logger.error(f"Ошибка создания миниатюры {image_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/image/{image_id}/full")
def get_image_full(image_id: str):
    """Получить полное изображение"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    file_path, rotation = _get_photo_file_and_rotation(image_id)
    if not file_path:
        raise HTTPException(status_code=404, detail="Изображение не найдено")

    try:
        import io

        # fast_mode=False для полного качества при просмотре
        img = load_image_any_format(file_path, fast_mode=False)
        if rotation:
            img = _apply_user_rotation(img, rotation)

        # Ограничить размер для веба (макс 2000px)
        max_size = 2000
        if max(img.size) > max_size:
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')

        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=90)
        buffer.seek(0)

        return Response(content=buffer.read(), media_type="image/jpeg")

    except Exception as e:
        logger.error(f"Ошибка загрузки изображения {image_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/image/{image_id}/original")
def get_image_original(image_id: str):
    """Получить оригинальное изображение без ограничения размера (для зума)"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    file_path, rotation = _get_photo_file_and_rotation(image_id)
    if not file_path:
        raise HTTPException(status_code=404, detail="Изображение не найдено")

    try:
        import io

        img = load_image_any_format(file_path, fast_mode=False)
        if rotation:
            img = _apply_user_rotation(img, rotation)

        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')

        buffer = io.BytesIO()
        # Качество 95 для максимальной детализации
        img.save(buffer, format='JPEG', quality=95)
        buffer.seek(0)

        return Response(content=buffer.read(), media_type="image/jpeg")

    except Exception as e:
        logger.error(f"Ошибка загрузки оригинала {image_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Удаление файлов ====================

@app.post("/photos/delete", response_model=DeleteResponse)
async def delete_photos(request: DeleteRequest):
    """
    Удалить фотографии (переместить в корзину)

    Файлы перемещаются в системную корзину, а не удаляются безвозвратно.
    Записи из БД удаляются.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex
    import os

    deleted = 0
    errors = []

    session = db_manager.get_session()
    try:
        for image_id in request.image_ids:
            try:
                # Найти запись в БД
                photo = session.query(PhotoIndex).filter_by(image_id=image_id).first()
                if not photo:
                    errors.append(f"{image_id}: не найден в БД")
                    continue

                file_path = photo.file_path

                # Проверить существование файла
                if not os.path.exists(file_path):
                    # Файл уже удалён - просто удалим запись из БД
                    session.delete(photo)
                    session.commit()
                    deleted += 1
                    logger.info(f"Запись удалена (файл не существует): {file_path}")
                    continue

                # Переместить файл в корзину
                try:
                    import shutil
                    trash_dir = settings.TRASH_DIR
                    rel = os.path.relpath(file_path, "/photos")
                    dest = os.path.join(trash_dir, rel)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    shutil.move(file_path, dest)
                    logger.info(f"Файл перемещён в корзину: {dest}")
                except Exception as e:
                    errors.append(f"{image_id}: ошибка удаления файла - {e}")
                    continue

                # Удалить запись о фото
                session.delete(photo)
                session.commit()

                deleted += 1

            except Exception as e:
                session.rollback()
                errors.append(f"{image_id}: {str(e)}")
                logger.error(f"Ошибка удаления {image_id}: {e}")

        return DeleteResponse(deleted=deleted, errors=errors)

    finally:
        session.close()


@app.post("/photos/move-to-trash", response_model=MoveToTrashResponse)
async def move_photos_to_trash(request: MoveToTrashRequest):
    """
    Найти фотографии по текстовому запросу и переместить их в корзину.
    
    Файлы перемещаются в папку trash с сохранением структуры папок.
    Записи из БД НЕ удаляются (согласно требованию).
    
    Пример: {"query": "мусор на улице", "model": "SigLIP", "top_k": 50}
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")
    
    from models.data_models import PhotoIndex
    import os
    import shutil
    
    # КРИТИЧЕСКАЯ ПРОВЕРКА: убедиться что TRASH_DIR существует и замаплен
    # Это предотвращает потерю файлов при неправильной конфигурации
    if not os.path.exists(settings.TRASH_DIR):
        raise HTTPException(
            status_code=500, 
            detail=f"TRASH_DIR не существует или не замаплен: {settings.TRASH_DIR}. "
                   f"Проверьте volume mapping в docker-compose.yml. "
                   f"Файлы НЕ будут перемещены для безопасности!"
        )
    
    if not os.access(settings.TRASH_DIR, os.W_OK):
        raise HTTPException(
            status_code=500,
            detail=f"TRASH_DIR не доступен для записи: {settings.TRASH_DIR}"
        )

    try:
        # Получить embedder для указанной модели
        embedder = get_clip_embedder(request.model)
        
        # Перевести запрос на английский если включено
        translated = None
        if request.translate:
            query = await translate_query(request.query)
            if query != request.query:
                translated = query
        else:
            query = request.query

        # Получить эмбиддинг текста
        text_embedding = embedder.embed_text(query)

        if text_embedding is None:
            raise HTTPException(status_code=400, detail="Ошибка обработки текста")

        # Выполнить поиск через pgvector
        results = search_by_clip_embedding(
            embedding=text_embedding.tolist(),
            top_k=request.top_k,
            threshold=request.similarity_threshold,
            model_name=embedder.model_name
        )

        logger.info(f"Найдено {len(results)} файлов по запросу '{request.query}' (модель: {embedder.model_name})")

        # Переместить найденные файлы в корзину
        moved = 0
        errors = []
        moved_files = []  # Список перемещенных файлов для отчета
        
        for result in results:
            try:
                file_path = result.file_path
                
                # Проверить существование файла
                if not os.path.exists(file_path):
                    errors.append(f"{result.image_id}: файл не существует - {file_path}")
                    continue

                # Использовать тот же подход что и в duplicate_finder
                # Относительный путь от /photos (замапленная папка на хосте)
                trash_dir = settings.TRASH_DIR
                rel = os.path.relpath(file_path, "/photos")
                dest_path = os.path.join(trash_dir, rel)
                dest_dir = os.path.dirname(dest_path)
                
                # КРИТИЧЕСКИ ВАЖНО: Проверить что trash_dir существует и доступен для записи
                # Это предотвращает потерю файлов при неправильном маппинге
                if not os.path.exists(trash_dir):
                    raise Exception(f"TRASH_DIR не существует или не замаплен: {trash_dir}. Файлы НЕ будут перемещены для безопасности!")
                
                if not os.access(trash_dir, os.W_OK):
                    raise Exception(f"TRASH_DIR не доступен для записи: {trash_dir}")
                
                # Создать директории если нужно
                os.makedirs(dest_dir, exist_ok=True)
                
                # Переместить файл (это физическая операция!)
                shutil.move(file_path, dest_path)
                moved += 1
                moved_files.append({
                    'source': file_path,
                    'destination': dest_path,
                    'image_id': result.image_id,
                    'similarity': result.similarity
                })
                logger.info(f"Файл перемещен в корзину: {file_path} -> {dest_path}")
                
            except Exception as e:
                errors.append(f"{result.image_id}: ошибка перемещения - {str(e)}")
                logger.error(f"Ошибка перемещения файла {result.image_id}: {e}")

        # Создать отчет о перемещении
        if moved > 0 or errors:
            from datetime import datetime
            report_path = f"/reports/trash_moved_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            try:
                with open(report_path, 'w', encoding='utf-8') as f:
                    f.write(f"# Отчет о перемещении файлов в корзину\n")
                    f.write(f"# Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"# Запрос: {request.query}\n")
                    if translated:
                        f.write(f"# Переведено: {translated}\n")
                    f.write(f"# Модель: {embedder.model_name}\n")
                    f.write(f"# Порог схожести: {request.similarity_threshold} ({request.similarity_threshold*100:.1f}%)\n")
                    f.write(f"# Top K: {request.top_k}\n")
                    f.write(f"# Найдено: {len(results)}\n")
                    f.write(f"# Перемещено: {moved}\n")
                    f.write(f"# Ошибок: {len(errors)}\n")
                    f.write(f"#\n\n")
                    
                    if moved_files:
                        f.write(f"## Перемещенные файлы ({moved}):\n\n")
                        for item in moved_files:
                            f.write(f"[{item['image_id']}] Similarity: {item['similarity']:.3f}\n")
                            f.write(f"  FROM: {item['source']}\n")
                            f.write(f"  TO:   {item['destination']}\n\n")
                    
                    if errors:
                        f.write(f"\n## Ошибки ({len(errors)}):\n\n")
                        for error in errors:
                            f.write(f"- {error}\n")
                
                logger.info(f"Отчет о перемещении сохранен: {report_path}")
            except Exception as e:
                logger.error(f"Ошибка создания отчета: {e}")

        return MoveToTrashResponse(
            moved=moved,
            found=len(results),
            errors=errors,
            query=request.query,
            translated_query=translated
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка при перемещении файлов в корзину: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Вспомогательные функции с pgvector ====================


# Whitelist of allowed file format values — used to prevent SQL injection in format filters
ALLOWED_FORMATS = frozenset({
    "jpg", "jpeg", "heic", "heif", "png", "nef", "cr2", "arw",
    "dng", "raf", "orf", "rw2", "webp", "bmp", "tiff", "tif",
})


def _build_date_filter_sql(date_from: Optional[str] = None, date_to: Optional[str] = None) -> str:
    """Build SQL date filter clause for photo_date. Validates format to prevent injection."""
    from datetime import datetime as _dt
    parts = []
    if date_from:
        try:
            safe = _dt.strptime(date_from, "%Y-%m-%d").strftime("%Y-%m-%d")
            parts.append(f"AND photo_date >= '{safe}'::date")
        except ValueError:
            pass
    if date_to:
        try:
            safe = _dt.strptime(date_to, "%Y-%m-%d").strftime("%Y-%m-%d")
            parts.append(f"AND photo_date < ('{safe}'::date + interval '1 day')")
        except ValueError:
            pass
    return " ".join(parts)


def _build_format_filter_sql(formats: Optional[List[str]] = None) -> str:
    """Build SQL file_format IN (...) filter. Only allows whitelisted format values."""
    if not formats:
        return ""
    safe = [f.lower().lstrip('.') for f in formats if f.lower().lstrip('.') in ALLOWED_FORMATS]
    if not safe:
        return ""
    fmt_str = ','.join(f"'{f}'" for f in safe)
    return f"AND file_format IN ({fmt_str})"


def _build_geo_filter_sql(geo_filters: Optional[dict] = None) -> str:
    """Build SQL bounding-box geo filter clause.

    album_ids: albums taken at that place. Their photos without coordinates (none, or 0,0 =
    the heap to be placed later) pass too: 399 of the 707 photos of an album named after a
    country had none, and a search in that country lost them (2026-12-31)."""
    if not geo_filters or geo_filters.get('min_lat') is None:
        return ""
    box = (
        f"latitude >= {float(geo_filters['min_lat'])} "
        f"AND latitude <= {float(geo_filters['max_lat'])} "
        f"AND longitude >= {float(geo_filters['min_lon'])} "
        f"AND longitude <= {float(geo_filters['max_lon'])} "
        f"AND latitude IS NOT NULL AND longitude IS NOT NULL"
    )
    album_ids = ','.join(str(int(a)) for a in geo_filters.get('album_ids') or [])
    if not album_ids:
        return f"AND {box}"
    return (
        f"AND (({box}) OR ((latitude IS NULL OR longitude IS NULL OR (latitude = 0 AND longitude = 0)) "
        f"AND image_id IN (SELECT _ap.image_id FROM album_photo _ap WHERE _ap.album_id IN ({album_ids}))))"
    )


def _build_person_filter_sql(person_ids: Optional[List[int]] = None, person_mode: str = "and") -> str:
    """Build SQL person filter. mode='and': ALL persons on same photo; mode='or': ANY of selected persons."""
    if not person_ids:
        return ""
    pids = ','.join(str(int(p)) for p in person_ids)
    if person_mode == "or" or len(person_ids) == 1:
        return f"""AND image_id IN (
            SELECT image_id FROM faces
            WHERE person_id IN ({pids})
        )"""
    count = len(person_ids)
    return f"""AND image_id IN (
        SELECT image_id FROM faces
        WHERE person_id IN ({pids})
        GROUP BY image_id
        HAVING COUNT(DISTINCT person_id) = {count}
    )"""


# Subquery constant for hidden-photo filter (query-time, no is_hidden column).
_HIDDEN_SUBQUERY = ("AND NOT EXISTS (SELECT 1 FROM photo_tag _pt "
                    "JOIN tag _t ON _pt.tag_id = _t.tag_id AND _t.is_system = TRUE "
                    "WHERE _pt.image_id = photo_index.image_id)")


def _build_hidden_filter_sql(include_hidden: bool = False) -> str:
    """Exclude photos that have system tags. Computed at query time from photo_tag."""
    return "" if include_hidden else _HIDDEN_SUBQUERY


def _build_tag_filter_sql(tag_ids: Optional[List[int]] = None) -> str:
    """Filter photos that have ALL specified tags (AND logic). Safe: uses integer cast."""
    if not tag_ids:
        return ""
    tids = ','.join(str(int(t)) for t in tag_ids)
    count = len(tag_ids)
    if count == 1:
        return f"AND image_id IN (SELECT image_id FROM photo_tag WHERE tag_id = {tids})"
    return f"""AND image_id IN (
        SELECT image_id FROM photo_tag
        WHERE tag_id IN ({tids})
        GROUP BY image_id
        HAVING COUNT(DISTINCT tag_id) = {count}
    )"""


def _build_tag_exclude_filter_sql(exclude_tag_ids: Optional[List[int]] = None) -> str:
    """Exclude photos that have ANY of the specified tags (OR exclusion logic). Safe: uses integer cast."""
    if not exclude_tag_ids:
        return ""
    tids = ','.join(str(int(t)) for t in exclude_tag_ids)
    return f"AND image_id NOT IN (SELECT image_id FROM photo_tag WHERE tag_id IN ({tids}))"


def _batch_load_tags(session, image_ids: list) -> dict:
    """Batch-load tags for a list of image IDs. Returns {image_id: [tag_dicts]}."""
    if not image_ids:
        return {}
    from models.data_models import PhotoTag, Tag as TagModel
    rows = session.query(
        PhotoTag.image_id, TagModel.tag_id, TagModel.name,
        TagModel.is_system, TagModel.color
    ).join(TagModel, PhotoTag.tag_id == TagModel.tag_id).filter(
        PhotoTag.image_id.in_(image_ids)
    ).all()
    result: dict = {}
    for row in rows:
        result.setdefault(row.image_id, []).append({
            "tag_id": row.tag_id, "name": row.name,
            "is_system": row.is_system, "color": row.color,
        })
    return result


def _build_order_by_sql(sort_by: Optional[str] = None) -> str:
    """Build ORDER BY clause based on sort_by parameter."""
    SORT_MODES = {
        'id-asc': 'image_id ASC',
        'id-desc': 'image_id DESC',
        'date-asc': 'photo_date ASC NULLS LAST, image_id ASC',
        'date-desc': 'photo_date DESC NULLS LAST, image_id DESC',
    }
    return SORT_MODES.get(sort_by, 'photo_date DESC NULLS LAST, image_id DESC')


def search_by_filters_only(top_k: int, offset: int = 0, formats: Optional[List[str]] = None, person_ids: Optional[List[int]] = None, person_mode: str = "or", date_from: Optional[str] = None, date_to: Optional[str] = None, geo_filters: dict = None, tag_ids: Optional[List[int]] = None, exclude_tag_ids: Optional[List[int]] = None, include_hidden: bool = False, sort_by: Optional[str] = None) -> List[SearchResult]:
    """Поиск фото только по фильтрам (без текстового запроса)"""
    from sqlalchemy import text as sa_text

    session = db_manager.get_session()

    try:
        format_filter = _build_format_filter_sql(formats)
        person_filter = _build_person_filter_sql(person_ids, person_mode)
        date_filter = _build_date_filter_sql(date_from, date_to)
        geo_sql = _build_geo_filter_sql(geo_filters)
        tag_filter = _build_tag_filter_sql(tag_ids)
        tag_exclude_filter = _build_tag_exclude_filter_sql(exclude_tag_ids)
        hidden_filter = _build_hidden_filter_sql(include_hidden)
        order_by = _build_order_by_sql(sort_by)

        query = sa_text(f"""
            SELECT image_id, file_path, file_name, file_format, latitude, longitude, photo_date, exif_data
            FROM photo_index
            WHERE 1=1
              {hidden_filter}
              {format_filter}
              {person_filter}
              {date_filter}
              {geo_sql}
              {tag_filter}
              {tag_exclude_filter}
            ORDER BY {order_by}
            LIMIT :top_k OFFSET :offset
        """)

        result = session.execute(query, {'top_k': top_k, 'offset': offset})

        rows_list = list(result)
        tags_map = _batch_load_tags(session, [r.image_id for r in rows_list])

        results = []
        for row in rows_list:
            exif = row.exif_data if isinstance(row.exif_data, dict) else {}
            results.append(SearchResult(
                image_id=row.image_id,
                file_path=row.file_path,
                file_name=row.file_name,
                similarity=1.0,
                file_format=row.file_format,
                latitude=row.latitude,
                longitude=row.longitude,
                photo_date=row.photo_date.isoformat() if row.photo_date else None,
                rotation=exif.get("UserRotation", 0) or 0,
                tags=tags_map.get(row.image_id, []),
            ))

        return results

    finally:
        session.close()


def search_by_clip_embedding(embedding: List[float], top_k: int, threshold: float, model_name: str, formats: Optional[List[str]] = None, person_ids: Optional[List[int]] = None, person_mode: str = "or", date_from: Optional[str] = None, date_to: Optional[str] = None, geo_filters: dict = None, tag_ids: Optional[List[int]] = None, exclude_tag_ids: Optional[List[int]] = None, include_hidden: bool = False) -> List[SearchResult]:
    """Поиск по CLIP эмбиддингу через pgvector для конкретной модели"""
    from models.data_models import CLIP_MODEL_COLUMNS
    from sqlalchemy import text

    session = db_manager.get_session()

    try:
        embedding_column = CLIP_MODEL_COLUMNS.get(model_name)
        if not embedding_column:
            raise ValueError(f"Неизвестная модель: {model_name}")

        # Without this the HNSW index caps the result at hnsw.ef_search (40) rows
        _set_ef_search(session, top_k)

        embedding_str = '[' + ','.join(map(str, embedding)) + ']'

        format_filter = _build_format_filter_sql(formats)
        person_filter = _build_person_filter_sql(person_ids, person_mode)
        date_filter = _build_date_filter_sql(date_from, date_to)
        geo_sql = _build_geo_filter_sql(geo_filters)
        tag_filter = _build_tag_filter_sql(tag_ids)
        tag_exclude_filter = _build_tag_exclude_filter_sql(exclude_tag_ids)
        hidden_filter = _build_hidden_filter_sql(include_hidden)

        query = text(f"""
            SELECT
                image_id,
                file_path,
                file_name,
                file_format,
                latitude,
                longitude,
                photo_date,
                exif_data,
                1 - ({embedding_column} <=> '{embedding_str}'::vector) as similarity
            FROM photo_index
            WHERE {embedding_column} IS NOT NULL
              AND 1 - ({embedding_column} <=> '{embedding_str}'::vector) >= :threshold
              {hidden_filter}
              {format_filter}
              {person_filter}
              {date_filter}
              {geo_sql}
              {tag_filter}
              {tag_exclude_filter}
            ORDER BY {embedding_column} <=> '{embedding_str}'::vector
            LIMIT :top_k
        """)

        result = session.execute(query, {
            'threshold': threshold,
            'top_k': top_k
        })

        results = []
        for row in result:
            exif = row.exif_data if isinstance(row.exif_data, dict) else {}
            results.append(SearchResult(
                image_id=row.image_id,
                file_path=row.file_path,
                file_name=row.file_name,
                similarity=float(row.similarity),
                file_format=row.file_format,
                latitude=row.latitude,
                longitude=row.longitude,
                photo_date=row.photo_date.isoformat() if row.photo_date else None,
                rotation=exif.get("UserRotation", 0) or 0
            ))

        # Batch-load tags for all results
        if results:
            tags_map = _batch_load_tags(session, [r.image_id for r in results])
            for r in results:
                r.tags = tags_map.get(r.image_id, [])

        return results

    except Exception as e:
        logger.error(f"search_by_clip_embedding error: {e}", exc_info=True)
        return []
    finally:
        session.close()


def fetch_search_results_by_ids(image_ids: List[int], formats: Optional[List[str]] = None, date_from: Optional[str] = None, date_to: Optional[str] = None, geo_filters: dict = None, exclude_tag_ids: Optional[List[int]] = None, include_hidden: bool = False, similarity_map: Optional[Dict[int, float]] = None, vote_map: Optional[Dict[int, tuple]] = None, confidence_map: Optional[Dict[int, float]] = None, repeats: Optional[Dict[int, int]] = None) -> List[SearchResult]:
    """Fetch SearchResult objects for given image_ids, preserving order (RRF rank).
    If similarity_map is provided, uses real normalized similarities instead of rank-based formula."""
    if not image_ids or not db_manager:
        return []

    from sqlalchemy import text as sa_text
    session = db_manager.get_session()
    try:
        ids_str = ','.join(str(int(i)) for i in image_ids)

        format_filter = _build_format_filter_sql(formats)
        date_filter = _build_date_filter_sql(date_from, date_to)
        geo_sql = _build_geo_filter_sql(geo_filters)
        tag_exclude_filter = _build_tag_exclude_filter_sql(exclude_tag_ids)
        hidden_filter = _build_hidden_filter_sql(include_hidden)

        query = sa_text(f"""
            SELECT image_id, file_path, file_name, file_format, latitude, longitude, photo_date, exif_data
            FROM photo_index
            WHERE image_id IN ({ids_str})
            {hidden_filter}
            {format_filter}
            {date_filter}
            {geo_sql}
            {tag_exclude_filter}
        """)

        rows_by_id = {}
        for row in session.execute(query):
            rows_by_id[row.image_id] = row

        tags_map = _batch_load_tags(session, list(rows_by_id.keys()))

        # Build results in RRF rank order with real or rank-based similarity
        results = []
        total = len(image_ids)
        for rank, img_id in enumerate(image_ids):
            row = rows_by_id.get(img_id)
            if not row:
                continue
            if similarity_map and img_id in similarity_map:
                similarity = similarity_map[img_id]
            else:
                # Fallback: rank-based formula when no real similarity available
                similarity = 1.0 - (rank / (total * 2)) if total > 1 else 1.0
            exif = row.exif_data if isinstance(row.exif_data, dict) else {}
            results.append(SearchResult(
                image_id=row.image_id,
                file_path=row.file_path,
                file_name=row.file_name,
                similarity=round(similarity, 4),
                file_format=row.file_format,
                latitude=row.latitude,
                longitude=row.longitude,
                photo_date=row.photo_date.isoformat() if row.photo_date else None,
                rotation=exif.get("UserRotation", 0) or 0,
                tags=tags_map.get(img_id, []),
                votes=(vote_map or {}).get(img_id, (None, None))[0],
                models_run=(vote_map or {}).get(img_id, (None, None))[1],
                confidence=(confidence_map or {}).get(img_id),
                repeat_of=(repeats or {}).get(img_id),
            ))

        return results

    finally:
        session.close()


# pgvector's HNSW index never returns more rows than hnsw.ef_search, whatever the
# LIMIT says — with the default 40 a "top 500" query silently came back with 40.
# Every kNN query below therefore raises it for its own transaction.
def _set_ef_search(session, top_k: int) -> None:
    """Raise hnsw.ef_search for this transaction so LIMIT top_k is actually reachable."""
    from sqlalchemy import text as sa_text
    ef = max(100, min(1000, int(top_k * 1.2)))
    session.execute(sa_text(f"SET LOCAL hnsw.ef_search = {ef}"))
    # The filters (hidden, person, dates...) are applied to what the index returned. Keep
    # reading the index until LIMIT rows pass them: a quarter of the archive is hidden, and
    # a "top 500" used to come back with 80-470 rows. Bounded by hnsw.max_scan_tuples.
    session.execute(sa_text("SET LOCAL hnsw.iterative_scan = strict_order"))


def find_repeats(image_ids: List[int]) -> Dict[int, int]:
    """{photo: the better ranked photo it repeats} for a ranked result list."""
    if len(image_ids) < 2 or not db_manager:
        return {}
    import numpy as np
    from models.data_models import PhotoIndex, CLIP_MODEL_COLUMNS
    from services.search_scoring import group_repeats
    model = "Mistral" if settings.CLIP_MODEL == "Mistral" else "SigLIP"
    vector = getattr(PhotoIndex, CLIP_MODEL_COLUMNS[model])
    session = db_manager.get_session()
    try:
        rows = session.query(PhotoIndex.image_id, PhotoIndex.photo_date, vector).filter(
            PhotoIndex.image_id.in_(image_ids), vector.isnot(None),
            # screenshots of different texts look the same to the model: never fold them
            PhotoIndex.file_format != "png").all()
        return group_repeats(image_ids,
                             {r[0]: np.asarray(r[2], dtype=np.float32) for r in rows},
                             {r[0]: r[1] for r in rows}, model)
    except Exception as e:
        logger.warning(f"Repeats not grouped: {e}")
        return {}
    finally:
        session.close()


# Per-model RRF weights. The models are not equally good at this job — SigLIP is
# multilingual and by far the strongest, ViT-B/32 the weakest — so an unweighted
# vote lets two weak models outrank the best model's top hit.
MODEL_RRF_WEIGHTS = {
    "Mistral": 1.0,
    "SigLIP": 1.0,
    "ViT-L/14": 0.8,
    "ViT-B/16": 0.6,
    "ViT-B/32": 0.5,
}

# How far up its own list a single model must rank a photo for that one vote to
# count on its own. Below this a photo needs a second model to agree.
SOLO_RANK_LIMIT = 10

# Per-model absolute similarity floors. Used ONLY where a false positive writes
# data (admin CLIP -> tag assignment, noise_floors=True); search does not use them.
# SigLIP 0.128 is its own probability 0.1, where about 4 photos of 5 are right.
#
# The note below was measured while SigLIP got wrongly padded text. With the padding
# fixed (2026-12-23) SigLIP does have an absolute score, see match_confidence() and
# services/search_scoring.py; for the three CLIP models the note still holds.
#
# Why search does not (measured 2026-11-19 on 101k photos, ground truth from GPS:
# "photo taken on the coast" for sea queries, PNG for screenshot queries):
#  - The floors were calibrated on long AI-written prompts (5-15 words). A short
#    query scores lower in every model while ranking just as well: "beach" puts
#    43-67% coastal photos in its top 100 (base rate 2.9%), yet its best SigLIP
#    score is 0.112 and only 89 photos clear the 0.10 floor; in the ViT models
#    almost none do. Combined with the similarity slider, "beach" and "seaside"
#    returned nothing at all, and a person filter (small pool, lower best score)
#    emptied almost every query.
#  - No absolute score can tell "no matches" from "weak prompt": meaningless text
#    reaches the same best cosine as real queries in all four models (SigLIP:
#    random words 0.105-0.128 vs "beach" 0.112), and a per-query z-score does not
#    separate them either (nonsense z 3.4-5.4 at rank 10, real queries 3.6-4.3).
# So search depth is controlled by rank (the RRF cutoff), and scores are shown
# relative to the query's own best match.
MODEL_MIN_THRESHOLDS = {
    "Mistral": 0.22,
    "SigLIP": 0.128,
    "ViT-B/32": 0.285,
    "ViT-B/16": 0.30,
    "ViT-L/14": 0.245,
}


def clip_search_image_ids(clip_query: str, top_k: int = 500, threshold: float = 0.01,
                          geo_filters: dict = None, relative_cutoff: float = 0.65,
                          rrf_cutoff: float = 0.35,
                          candidate_ids: List[int] = None,
                          formats: Optional[List[str]] = None,
                          person_ids: Optional[List[int]] = None,
                          person_mode: str = "or",
                          date_from: Optional[str] = None,
                          date_to: Optional[str] = None,
                          tag_ids: Optional[List[int]] = None,
                          exclude_tag_ids: Optional[List[int]] = None,
                          include_hidden: bool = False,
                          models: Optional[List[str]] = None,
                          noise_floors: bool = False,
                          min_confidence: float = DEFAULT_MIN_CONFIDENCE
                          ) -> Tuple[List[int], Dict[int, float], Dict[int, tuple], Dict[int, float]]:
    """
    Multi-model CLIP search using Reciprocal Rank Fusion (RRF).

    models: search with these models (default: _search_models(), Mistral alone or the older
        four). With one model that has an absolute score there is nothing to fuse: the list
        is that model's own, and only min_confidence cuts it.
    noise_floors: also drop results below MODEL_MIN_THRESHOLDS - only for callers
        that write data on a match (see the note at MODEL_MIN_THRESHOLDS).
    min_confidence: drop photos less likely than this to show what was asked. The fused
        rank decides the order, the score of Mistral / SigLIP whether to show at all -
        this is what lets a search answer "nothing found".

    Each model has its own similarity range (SigLIP ~0.06-0.30, ViT-B/32 ~0.18-0.40).
    RRF merges ranked lists without needing score normalization.

    Returns (ranked image_ids, {image_id: score}, {image_id: (votes, models_run)},
    {image_id: confidence}) where score is the photo's RRF score relative to the best one
    in this result (top match = 1.0); confidence is empty if neither Mistral nor SigLIP ran.

    Algorithm:
    1. For each loaded model: get top_k results sorted by similarity
    2. (noise_floors only) discard anything below MODEL_MIN_THRESHOLDS
    3. Per-model adaptive cutoff: keep only results >= best_score * relative_cutoff
    4. RRF score for each photo: sum of weight/(k + rank) across all models where found
       - k=60 (standard RRF constant) prevents top-1 from dominating
       - weight per MODEL_RRF_WEIGHTS: the models differ too much in quality to vote equally
    5. Final cutoff relative to a single-model rank-1 hit (1/(k+1)) * rrf_cutoff —
       NOT relative to the best score in the set, which would demand cross-model consensus

    If candidate_ids is provided, search ONLY among those photos.
    Used when person filter narrows the pool first, then CLIP ranks within it.
    """
    from models.data_models import CLIP_MODEL_COLUMNS
    from sqlalchemy import text as sa_text

    if not db_manager:
        return [], {}, {}, {}

    models = models or _search_models(clip_query)
    session = db_manager.get_session()
    try:
        # Without this the HNSW index caps every model's candidate list at 40 rows
        _set_ef_search(session, top_k)

        rrf_scores = {}  # image_id -> rrf_score
        vote_counts = {}  # image_id -> num models that found it
        best_rank = {}    # image_id -> best rank it reached in any single model
        num_models = 0
        model_stats = []
        judge = None      # (embedder, column, text vector) of the model with an absolute score
        k = 60  # RRF constant

        # Build shared filter SQL once — same for all models
        geo_sql = _build_geo_filter_sql(geo_filters)
        format_sql = _build_format_filter_sql(formats)
        person_sql = _build_person_filter_sql(person_ids, person_mode)
        date_sql = _build_date_filter_sql(date_from, date_to)
        tag_sql = _build_tag_filter_sql(tag_ids)
        tag_exclude_sql = _build_tag_exclude_filter_sql(exclude_tag_ids)
        hidden_sql = _build_hidden_filter_sql(include_hidden)
        candidate_sql = ""
        if candidate_ids:
            cid_list = ",".join(str(int(i)) for i in candidate_ids)
            candidate_sql = f"AND image_id IN ({cid_list})"

        for model_name in models:
            column_name = CLIP_MODEL_COLUMNS[model_name]
            try:
                embedder = get_clip_embedder(model_name)
            except Exception:
                continue

            text_embedding = embedder.embed_text(clip_query)
            if text_embedding is None:
                continue

            embedding_str = '[' + ','.join(map(str, text_embedding)) + ']'
            if embedder.match_confidence(0.0) is not None:
                judge = (embedder, column_name, embedding_str)

            query = sa_text(f"""
                SELECT image_id,
                       1 - ({column_name} <=> '{embedding_str}'::vector) as similarity
                FROM photo_index
                WHERE {column_name} IS NOT NULL
                  AND 1 - ({column_name} <=> '{embedding_str}'::vector) >= :threshold
                  {hidden_sql}
                  {geo_sql}
                  {candidate_sql}
                  {format_sql}
                  {person_sql}
                  {date_sql}
                  {tag_sql}
                  {tag_exclude_sql}
                ORDER BY {column_name} <=> '{embedding_str}'::vector
                LIMIT :top_k
            """)

            raw_results = []
            for row in session.execute(query, {'threshold': threshold, 'top_k': top_k}):
                raw_results.append((row.image_id, float(row.similarity)))

            if not raw_results:
                continue

            num_models += 1

            if noise_floors:
                min_thresh = MODEL_MIN_THRESHOLDS.get(model_name, 0.10)
                raw_results = [(img_id, sim) for img_id, sim in raw_results if sim >= min_thresh]
                if not raw_results:
                    model_stats.append(f"{model_name}: 0 (all below min_thresh={min_thresh:.2f})")
                    continue

            # Per-model adaptive cutoff (stricter when searching within candidate set)
            best_sim = raw_results[0][1]
            effective_cutoff = 0.80 if candidate_ids else relative_cutoff
            if judge and len(models) == 1:
                effective_cutoff = 0.0
            cutoff_sim = best_sim * effective_cutoff
            filtered = [(img_id, sim) for img_id, sim in raw_results if sim >= cutoff_sim]

            # RRF: score = weight / (k + rank), rank starts at 1
            weight = MODEL_RRF_WEIGHTS.get(model_name, 0.5)
            for rank, (img_id, sim) in enumerate(filtered, 1):
                rrf_scores[img_id] = rrf_scores.get(img_id, 0.0) + weight / (k + rank)
                vote_counts[img_id] = vote_counts.get(img_id, 0) + 1
                if rank < best_rank.get(img_id, 1 << 30):
                    best_rank[img_id] = rank

            model_stats.append(f"{model_name}: {len(raw_results)}→{len(filtered)} "
                               f"(best={best_sim:.4f}, cut={cutoff_sim:.4f})")

        if not rrf_scores:
            return [], {}, {}, {}

        # Sort by RRF score descending
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        if judge and len(models) == 1:
            result_ids = [img_id for img_id, _ in ranked][:600]
        elif candidate_ids:
            # When searching within a candidate set (e.g. person's photos),
            # use strict cutoff — small pool means even weak matches get decent RRF scores.
            # Baseline is a single-model rank-1 hit, for the same reason as below.
            min_rrf = (1.0 / (k + 1)) * 0.65
            result_ids = [img_id for img_id, score in ranked if score >= min_rrf]
        else:
            # Two-phase cutoff:
            # 1. Keep anything a SINGLE model ranks near its top. The baseline is
            #    the score of a rank-1 hit found by one model — NOT the best score
            #    in this result set: with 3+ models loaded the best score is a
            #    consensus hit (~3/61), and rrf_cutoff of that (~0.0172) is above
            #    what any single-model rank-1 hit can ever reach (1/61 = 0.0164),
            #    so the strongest model's own top results were all discarded.
            # 2. Hard limit: max 600 results (the noise is cut by confidence below, and
            #    half of a list can be repeats of the same shots)
            single_top = 1.0 / (k + 1)
            min_rrf = single_top * rrf_cutoff
            result_ids = [img_id for img_id, score in ranked if score >= min_rrf]
            # 3. Agreement gate: a photo only one model found, and not near that
            #    model's own top, is dropped.
            #
            #    This trims the tail - measured 2026-11-25 on the Nov 19 harness,
            #    mean precision @50 0.42 -> 0.45 and @100 0.40 -> 0.44, with @10
            #    unchanged, and "screenshot"/"text document" returning 72/75 instead
            #    of a flat 100. It does NOT detect "nothing here matches", which is
            #    what it was written for: with a filter that leaves no matching photo
            #    (connector queries restricted to 2026) the surviving junk still
            #    carries 2-4 votes, because each model contributes its top 500 and in
            #    a small pool those lists overlap anyway. An earlier probe suggested
            #    otherwise only because it compared single-model top-50 lists.
            #    The best-score ratio inside the filter against the whole archive
            #    fails too: "beach" over 2026, which holds no coastal photo at all,
            #    still reaches 0.98-1.00 of the archive-wide best in every model.
            #    So no rank says "no match"; SigLIP's probability below does.
            if num_models >= 2:
                result_ids = [
                    img_id for img_id in result_ids
                    if vote_counts.get(img_id, 0) >= 2
                    or best_rank.get(img_id, 1 << 30) <= SOLO_RANK_LIMIT
                ]
            result_ids = result_ids[:600]

        # Judge every photo by the model with an absolute score, also those only another one proposed
        confidences: Dict[int, float] = {}
        if judge and result_ids:
            embedder, column_name, embedding_str = judge
            rows = session.execute(sa_text(f"""
                SELECT image_id, 1 - ({column_name} <=> '{embedding_str}'::vector) AS similarity
                FROM photo_index
                WHERE image_id = ANY(:ids) AND {column_name} IS NOT NULL
            """), {"ids": result_ids}).fetchall()
            values = embedder.match_confidence([float(r.similarity) for r in rows])
            confidences = {r.image_id: round(float(v), 4) for r, v in zip(rows, values)}
            before = len(result_ids)
            # a photo that model has not indexed yet cannot be judged: keep it
            result_ids = [i for i in result_ids if confidences.get(i, 1.0) >= min_confidence]
            model_stats.append(f"confidence >= {min_confidence:.2f}: {before}→{len(result_ids)}")
            if not result_ids:
                logger.info(f"Multi-model RRF search '{clip_query[:60]}': nothing confident enough. "
                            + " | ".join(model_stats))
                return [], {}, {}, {}

        # Order within this result only. Top match = 1.0; a single-model rank-1 hit next
        # to a 4-model consensus top lands around 0.35.
        best_rrf = rrf_scores[result_ids[0]] if result_ids else 1.0
        result_sim_map = {img_id: round(rrf_scores[img_id] / best_rrf, 4) for img_id in result_ids}
        # How many of the models that ran agree on each photo. This is the honest
        # confidence the relative score cannot give: it is evidence about the photo,
        # not about its place in this particular result list.
        result_votes = {img_id: (vote_counts.get(img_id, 0), num_models) for img_id in result_ids}

        multi_vote = sum(1 for img_id in result_ids if vote_counts.get(img_id, 0) >= 2)
        logger.info(f"Multi-model RRF search '{clip_query[:60]}': "
                     f"{len(rrf_scores)} unique → {len(result_ids)} final "
                     f"({num_models} models, {multi_vote} multi-vote). "
                     + " | ".join(model_stats))
        return result_ids, result_sim_map, result_votes, confidences

    except Exception as e:
        logger.error(f"Multi-model CLIP search error: {e}", exc_info=True)
        return [], {}, {}, {}
    finally:
        session.close()


def clip_search_image_ids_single(clip_query: str, top_k: int = 500, threshold: float = 0.01,
                                  geo_filters: dict = None, relative_cutoff: float = 0.55) -> List[int]:
    """
    Single-model CLIP search using the default model.
    Returns list of image_ids sorted by similarity (descending).

    Uses adaptive threshold: fetches top_k results, then keeps only those
    within `relative_cutoff` of the best match's similarity score.
    E.g. if best=0.12 and cutoff=0.55, keeps results with similarity >= 0.066.
    """
    from models.data_models import CLIP_MODEL_COLUMNS
    from sqlalchemy import text as sa_text

    if not db_manager or not clip_embedder:
        return []

    session = db_manager.get_session()
    try:
        model_name = clip_embedder.model_name
        column_name = CLIP_MODEL_COLUMNS.get(model_name)
        if not column_name:
            return []

        text_embedding = clip_embedder.embed_text(clip_query)
        if text_embedding is None:
            return []

        embedding_str = '[' + ','.join(map(str, text_embedding)) + ']'

        geo_sql = ""
        if geo_filters:
            parts = []
            if geo_filters.get('min_lat') is not None:
                parts.append(f"AND latitude >= {float(geo_filters['min_lat'])}")
                parts.append(f"AND latitude <= {float(geo_filters['max_lat'])}")
                parts.append(f"AND longitude >= {float(geo_filters['min_lon'])}")
                parts.append(f"AND longitude <= {float(geo_filters['max_lon'])}")
                parts.append("AND latitude IS NOT NULL AND longitude IS NOT NULL")
            geo_sql = " ".join(parts)

        query = sa_text(f"""
            SELECT image_id,
                   1 - ({column_name} <=> '{embedding_str}'::vector) as similarity
            FROM photo_index
            WHERE {column_name} IS NOT NULL
              AND 1 - ({column_name} <=> '{embedding_str}'::vector) >= :threshold
              {geo_sql}
            ORDER BY {column_name} <=> '{embedding_str}'::vector
            LIMIT :top_k
        """)

        rows = []
        for row in session.execute(query, {'threshold': threshold, 'top_k': top_k}):
            rows.append((row.image_id, float(row.similarity)))

        if not rows:
            return []

        # Adaptive cutoff: keep only results within relative_cutoff of the best score
        best_sim = rows[0][1]
        min_sim = best_sim * relative_cutoff
        result_ids = [img_id for img_id, sim in rows if sim >= min_sim]

        logger.info(f"CLIP search '{clip_query[:50]}': {len(rows)} raw → {len(result_ids)} after cutoff "
                     f"(best={best_sim:.4f}, min={min_sim:.4f})")
        return result_ids

    except Exception as e:
        logger.error(f"Single-model CLIP search error: {e}", exc_info=True)
        return []
    finally:
        session.close()


# ==================== Переиндексация ====================


# Состояние фоновой переиндексации
_reindex_state = {
    "running": False,
    "started_at": None,
    "finished_at": None,
    "total_files": 0,
    "processed_files": 0,
    "successful": 0,
    "failed": 0,
    "skipped": 0,
    "cleaned": 0,
    "current_batch": 0,
    "total_batches": 0,
    "speed_imgs_per_sec": 0.0,
    "eta_seconds": 0,
    "model": None,
    "error": None,
}


def _run_reindex(model_name: Optional[str] = None, file_list: Optional[List[str]] = None,
                 skip_reload: bool = False):
    """Фоновая задача переиндексации.

    Args:
        model_name: Имя CLIP модели (None = модель по умолчанию).
        file_list:  Готовый список файлов для индексации (передаётся из _run_index_all,
                    чтобы не делать сканирование ФС повторно).
                    Если None — сканируем файловую систему самостоятельно.
        skip_reload: Не перезагружать модели после индексации (используется в _run_index_all,
                     там перезагрузка происходит после всей очереди).
    """
    global active_indexing_service, clip_embedder, clip_embedders
    
    import datetime
    import time
    from services.indexing_lock import IndexingLock
    
    # Захватываем блокировку на весь процесс индексации
    indexing_lock = IndexingLock("clip_indexing")
    if not indexing_lock.acquire(timeout=0):
        logger.warning("Индексация уже запущена другим процессом!")
        _reindex_state["error"] = "Индексация уже запущена другим процессом"
        return
    
    # Запоминаем загруженные модели ДО выгрузки — чтобы восстановить после индексации
    _previously_loaded = list(clip_embedders.keys())
    
    try:
        _reindex_state["running"] = True
        _reindex_state["started_at"] = datetime.datetime.now().isoformat()
        _reindex_state["finished_at"] = None
        _reindex_state["model"] = model_name or settings.CLIP_MODEL
        _reindex_state["error"] = None
        _reindex_state["processed_files"] = 0
        _reindex_state["successful"] = 0
        _reindex_state["failed"] = 0
        _reindex_state["skipped"] = 0
        _reindex_state["current_batch"] = 0
        _reindex_state["total_batches"] = 0

        start_time = time.time()
        from services.indexer import IndexingService

        # Получить или создать clip_embedder для нужной модели
        target_model = model_name or settings.CLIP_MODEL

        # Выгрузить все CLIP модели кроме целевой — освобождает VRAM для батч-индексации
        other_models = [m for m in _previously_loaded if m != target_model]
        if other_models:
            for m in other_models:
                _unload_clip_model(m)
            logger.info(f"Выгружены модели {other_models} перед индексацией, освобождена VRAM")

        # indexing has a GPU copy of its own; the search copy stays on the CPU
        embedder_to_use = _load_index_embedder(target_model)

        indexing_service = IndexingService(model_name=model_name, clip_embedder=embedder_to_use)
        active_indexing_service = indexing_service  # Сохраняем ссылку для /reindex/status

        if file_list is None:
            # Сканируем файловую систему — обнаруживаем как новые файлы (не в БД),
            # так и существующие без эмбеддинга. Медленно через Docker bind mount,
            # но при вызове из _run_index_all это делается один раз на всю очередь.
            logger.info("Сканирование файловой системы для обнаружения новых файлов...")
            file_list = indexing_service.fast_scan_files(settings.PHOTO_STORAGE_PATH)
            logger.info(f"Найдено {len(file_list)} файлов на диске")
        else:
            logger.info(f"Используем предварительно просканированный список: {len(file_list)} файлов")

        _reindex_state["total_files"] = len(file_list)

        if file_list:
            logger.info(f"Ручная переиндексация: найдено {len(file_list)} файлов, запуск индексации...")

            # Передаем все файлы одним вызовом - index_batch сам разобьет на батчи и обновит прогресс
            results = indexing_service.index_batch(file_list)
            
            # Копируем финальную статистику из live progress (не из results, т.к. там нет skipped)
            live_progress = indexing_service.get_progress()
            _reindex_state["total_files"] = live_progress.get("total_files", len(file_list))
            _reindex_state["processed_files"] = live_progress.get("processed_files", 0)
            _reindex_state["successful"] = live_progress.get("successful", 0)
            _reindex_state["failed"] = live_progress.get("failed", 0)
            _reindex_state["skipped"] = live_progress.get("skipped", 0)
            _reindex_state["speed_imgs_per_sec"] = live_progress.get("speed_imgs_per_sec", 0.0)

        status = indexing_service.get_indexing_status()
        logger.info(f"Ручная переиндексация завершена: {status['indexed']}/{status['total']}")

    except Exception as e:
        logger.error(f"Ошибка переиндексации: {e}", exc_info=True)
        _reindex_state["error"] = str(e)
    finally:
        active_indexing_service = None  # Очищаем ссылку
        indexing_service = None
        _free_gpu()
        _reindex_state["running"] = False
        _reindex_state["finished_at"] = datetime.datetime.now().isoformat()
        _reindex_state["eta_seconds"] = 0
        if not skip_reload:
            # Перезагружаем все модели, которые были загружены до индексации
            _reload_clip_models(_previously_loaded)
            logger.info(f"Модели восстановлены после индексации: {list(clip_embedders.keys())}")
        else:
            # В режиме очереди (index-all) перезагрузка будет в конце всей очереди
            _reload_default_clip_model()
        # Освобождаем блокировку в самом конце
        indexing_lock.release()


@app.post("/reindex")
async def reindex(
    background_tasks: BackgroundTasks,
    model: Optional[str] = Query(None, description="CLIP модель (ViT-B/32, ViT-B/16, ViT-L/14, SigLIP). Если не указана - используется модель по умолчанию")
):
    """
    Запуск переиндексации в фоне.
    Проверяйте прогресс через GET /reindex/status или GET /stats.
    
    Args:
        model: CLIP модель для индексации (опционально)
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    # Проверяем состояние или наличие блокировки
    if _reindex_state["running"]:
        raise HTTPException(status_code=409, detail="Переиндексация уже запущена через API")
    if _cache_warm_state["running"]:
        raise HTTPException(status_code=409, detail="Cannot start indexing while cache warm is running")

    from services.indexing_lock import IndexingLock
    lock_check = IndexingLock("clip_indexing")
    if lock_check.is_locked():
        raise HTTPException(status_code=409, detail="Индексация уже запущена другим процессом")

    background_tasks.add_task(_run_reindex, model)

    return {
        "status": "started",
        "model": model or settings.CLIP_MODEL,
        "message": "Переиндексация запущена в фоне. Проверяйте прогресс: GET /reindex/status или GET /stats"
    }


@app.get("/reindex/status")
async def reindex_status():
    """Статус фоновой переиндексации с детальным прогрессом"""
    result = dict(_reindex_state)
    
    # Если индексация идет, получаем live данные из IndexingService
    if _reindex_state["running"] and active_indexing_service:
        try:
            live_progress = active_indexing_service.get_progress()
            # Обновляем данные из live progress
            result["total_files"] = live_progress.get("total_files", result["total_files"])
            result["processed_files"] = live_progress.get("processed_files", result["processed_files"])
            result["successful"] = live_progress.get("successful", result["successful"])
            result["failed"] = live_progress.get("failed", result["failed"])
            result["skipped"] = live_progress.get("skipped", result["skipped"])
            result["current_batch"] = live_progress.get("current_batch", result["current_batch"])
            result["total_batches"] = live_progress.get("total_batches", result["total_batches"])
            result["speed_imgs_per_sec"] = live_progress.get("speed_imgs_per_sec", result["speed_imgs_per_sec"])
            result["eta_seconds"] = live_progress.get("eta_seconds", result["eta_seconds"])
        except Exception as e:
            logger.debug(f"Не удалось получить live progress: {e}")
    
    # Добавляем процент выполнения
    if result["total_files"] > 0:
        result["percentage"] = round((result["processed_files"] / result["total_files"]) * 100, 1)
    else:
        result["percentage"] = 0
    
    # Форматируем ETA в читаемый вид
    if result["eta_seconds"] > 0:
        eta_mins = result["eta_seconds"] // 60
        eta_secs = result["eta_seconds"] % 60
        result["eta_formatted"] = f"{eta_mins}m {eta_secs}s"
    else:
        result["eta_formatted"] = "N/A"

    if db_manager and clip_embedder:
        from models.data_models import PhotoIndex, CLIP_MODEL_COLUMNS
        from sqlalchemy import func
        session = db_manager.get_session()
        try:
            total = session.query(PhotoIndex).count()
            
            # Проверяем наличие эмбеддинга для текущей модели
            embedding_column_name = clip_embedder.get_embedding_column()
            embedding_column = getattr(PhotoIndex, embedding_column_name)
            indexed = session.query(PhotoIndex).filter(embedding_column != None).count()
            
            result["db_stats"] = {
                "total_in_db": total,
                "indexed": indexed,
                "pending": total - indexed,
                "db_percentage": round(indexed / total * 100, 1) if total > 0 else 0,
            }
        finally:
            session.close()

    return result


@app.post("/reindex/stop")
async def stop_reindex():
    """Остановить CLIP индексацию. Текущий батч завершится, прогресс сохранён."""
    if not _reindex_state["running"]:
        raise HTTPException(status_code=409, detail="CLIP reindex is not running")
    if active_indexing_service:
        active_indexing_service.request_stop()
    return {"status": "stopping", "message": "Will stop after current batch completes"}


# ==================== Scan Checkpoint API (for fast_reindex.py) ====================

class ScanCheckpointRequest(BaseModel):
    """Request to save scan checkpoint"""
    drive_letter: str
    last_usn: int
    files_count: int = 0


@app.get("/scan/checkpoint/{drive_letter}")
async def get_scan_checkpoint(drive_letter: str):
    """Get scan checkpoint for a drive"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    session = db_manager.get_session()
    try:
        from models.data_models import ScanCheckpoint

        checkpoint = session.query(ScanCheckpoint).filter_by(drive_letter=drive_letter).first()
        if checkpoint:
            return {
                "drive_letter": checkpoint.drive_letter,
                "last_usn": checkpoint.last_usn,
                "last_scan_time": checkpoint.last_scan_time.isoformat() if checkpoint.last_scan_time else None,
                "files_count": checkpoint.files_count
            }
        return {"drive_letter": drive_letter, "last_usn": 0, "files_count": 0}
    finally:
        session.close()


@app.post("/scan/checkpoint")
async def save_scan_checkpoint(request: ScanCheckpointRequest):
    """Save scan checkpoint for a drive"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    session = db_manager.get_session()
    try:
        from models.data_models import ScanCheckpoint
        from datetime import datetime

        checkpoint = session.query(ScanCheckpoint).filter_by(drive_letter=request.drive_letter).first()
        if checkpoint:
            checkpoint.last_usn = request.last_usn
            checkpoint.last_scan_time = datetime.now()
            checkpoint.files_count = request.files_count
        else:
            checkpoint = ScanCheckpoint(
                drive_letter=request.drive_letter,
                last_usn=request.last_usn,
                files_count=request.files_count
            )
            session.add(checkpoint)

        session.commit()
        return {"status": "saved", "drive_letter": request.drive_letter, "last_usn": request.last_usn}
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.get("/files/index")
async def get_files_index():
    """Get index of all known files (for filename matching in fast_reindex)"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    session = db_manager.get_session()
    try:
        from models.data_models import PhotoIndex

        photos = session.query(PhotoIndex.file_path, PhotoIndex.file_size).all()
        return {
            "files": [{"file_path": p.file_path, "file_size": p.file_size} for p in photos],
            "count": len(photos)
        }
    finally:
        session.close()


@app.post("/cleanup/orphaned")
async def cleanup_orphaned_records(
    file_list: Optional[UploadFile] = File(None, description="Gzipped JSON array of Docker file paths to delete")
):
    """
    Удалить записи из БД для указанных файлов или проверить все файлы.
    
    Если file_list указан - удаляет только эти пути (быстро, используется fast_reindex.py).
    Если file_list = None - проверяет все файлы на диске (медленно).
    
    Args:
        file_list: Gzipped JSON array of Docker paths (/photos/...) - файлы для удаления
    
    Returns:
        {status, checked, missing, deleted}
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    session = db_manager.get_session()
    
    try:
        from models.data_models import PhotoIndex
        
        if file_list is not None:
            # Быстрый режим: удалить только указанные пути (from fast_reindex.py)
            # Read and decompress file list
            try:
                compressed_data = await file_list.read()
                json_data = gzip.decompress(compressed_data)
                file_paths = json.loads(json_data.decode("utf-8"))

                if not isinstance(file_paths, list):
                    raise HTTPException(status_code=400, detail="File list must be a JSON array")

                logger.info(f"Received {len(file_paths)} orphaned paths for deletion (compressed: {len(compressed_data)} bytes)")

            except gzip.BadGzipFile:
                raise HTTPException(status_code=400, detail="Invalid gzip file")
            except json.JSONDecodeError as e:
                raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")
            
            logger.info(f"Удаление {len(file_paths)} orphaned записей по списку...")
            
            deleted = 0
            # Удаляем батчами по 500
            for i in range(0, len(file_paths), 500):
                batch_paths = file_paths[i:i+500]
                result = session.query(PhotoIndex).filter(PhotoIndex.file_path.in_(batch_paths)).delete(synchronize_session=False)
                deleted += result
                
                if (i + 500) % 5000 == 0:
                    logger.info(f"Удалено {deleted}/{len(file_paths)}")
            
            session.commit()
            logger.info(f"Удалено {deleted} orphaned записей")
            
            return {
                "status": "completed",
                "checked": 0,
                "missing": len(file_paths),
                "deleted": deleted
            }
        else:
            # Медленный режим: проверить все файлы через IndexingService
            from services.indexer import IndexingService
            
            indexing_service = IndexingService(model_name=None, clip_embedder=clip_embedder)
            
            logger.info("Запуск полной проверки orphaned записей...")
            stats = indexing_service.cleanup_missing_files(check_only=False)
            logger.info(f"Cleanup завершен: проверено {stats['checked']}, удалено {stats['deleted']} orphaned записей")
            
            return {
                "status": "completed",
                "checked": stats.get("checked", 0),
                "missing": stats.get("missing", 0),
                "deleted": stats.get("deleted", 0)
            }
        
    except Exception as e:
        logger.error(f"Ошибка cleanup orphaned: {e}", exc_info=True)
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.post("/reindex/files")
async def reindex_files(
    background_tasks: BackgroundTasks,
    file_list: UploadFile = File(..., description="Gzipped JSON array of file paths"),
    model: Optional[str] = Query(None, description="CLIP model")
):
    """
    Reindex specific files (used by fast_reindex.py script).

    Accepts gzipped JSON array of file paths as multipart upload.
    This allows sending large file lists (100k+) efficiently.

    Example:
        files.json.gz contains: ["/photos/2024/img1.jpg", "/photos/2024/img2.jpg", ...]
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    if _reindex_state["running"]:
        raise HTTPException(status_code=409, detail="Reindexing already in progress")

    from services.indexing_lock import IndexingLock
    lock_check = IndexingLock("clip_indexing")
    if lock_check.is_locked():
        raise HTTPException(status_code=409, detail="Indexing locked by another process")

    # Read and decompress file list
    try:
        compressed_data = await file_list.read()
        json_data = gzip.decompress(compressed_data)
        file_paths = json.loads(json_data.decode("utf-8"))

        if not isinstance(file_paths, list):
            raise HTTPException(status_code=400, detail="File list must be a JSON array")

        logger.info(f"Received {len(file_paths)} files for reindexing (compressed: {len(compressed_data)} bytes)")

    except gzip.BadGzipFile:
        raise HTTPException(status_code=400, detail="Invalid gzip file")
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")

    def _run_files_reindex(file_paths: List[str], model_name: Optional[str]):
        global active_indexing_service, clip_embedder, clip_embedders
        import datetime
        import time
        from services.indexing_lock import IndexingLock

        indexing_lock = IndexingLock("clip_indexing")
        if not indexing_lock.acquire(timeout=0):
            _reindex_state["error"] = "Indexing locked"
            return

        # Запоминаем загруженные модели ДО выгрузки
        _previously_loaded = list(clip_embedders.keys())

        try:
            _reindex_state["running"] = True
            _reindex_state["started_at"] = datetime.datetime.now().isoformat()
            _reindex_state["finished_at"] = None
            _reindex_state["model"] = model_name or settings.CLIP_MODEL
            _reindex_state["error"] = None
            _reindex_state["total_files"] = len(file_paths)

            from services.indexer import IndexingService
            
            # Получить или создать clip_embedder для нужной модели
            target_model = model_name or settings.CLIP_MODEL

            # Выгрузить все CLIP модели кроме целевой — освобождает VRAM для батч-индексации
            other_models = [m for m in _previously_loaded if m != target_model]
            if other_models:
                for m in other_models:
                    _unload_clip_model(m)
                logger.info(f"Выгружены модели {other_models} перед индексацией, освобождена VRAM")

            # indexing has a GPU copy of its own; the search copy stays on the CPU
            embedder_to_use = _load_index_embedder(target_model)

            indexing_service = IndexingService(model_name=model_name, clip_embedder=embedder_to_use)
            active_indexing_service = indexing_service

            # Не делаем cleanup здесь - он уже выполнен в fast_reindex.py через /cleanup/orphaned
            # Cleanup здесь замедлял бы каждую батч-индексацию
            results = indexing_service.index_batch(file_paths)

            live_progress = indexing_service.get_progress()
            _reindex_state["processed_files"] = live_progress.get("processed_files", 0)
            _reindex_state["successful"] = live_progress.get("successful", 0)
            _reindex_state["failed"] = live_progress.get("failed", 0)
            _reindex_state["skipped"] = live_progress.get("skipped", 0)

        except Exception as e:
            logger.error(f"Files reindex error: {e}", exc_info=True)
            _reindex_state["error"] = str(e)
        finally:
            active_indexing_service = None
            indexing_service = None
            _free_gpu()
            _reindex_state["running"] = False
            _reindex_state["finished_at"] = datetime.datetime.now().isoformat()
            _reindex_state["eta_seconds"] = 0
            # Перезагружаем все модели, которые были загружены до индексации
            _reload_clip_models(_previously_loaded)
            logger.info(f"Модели восстановлены после индексации: {list(clip_embedders.keys())}")
            indexing_lock.release()

    background_tasks.add_task(_run_files_reindex, file_paths, model)

    return {
        "status": "started",
        "files_count": len(file_paths),
        "model": model or settings.CLIP_MODEL
    }


# ==================== Поиск дубликатов ====================

class DuplicatesRequest(BaseModel):
    """Запрос на поиск дубликатов"""
    threshold: float = 0.98
    limit: int = 50000
    path_filter: Optional[str] = None  # SQL LIKE: '%/2024/%', '%/DCIM/%'


@app.post("/duplicates")
async def find_duplicates_endpoint(request: DuplicatesRequest):
    """
    Найти дубликаты по косинусному сходству CLIP эмбеддингов.
    Возвращает группы дубликатов и сохраняет отчёт в файл.

    path_filter: фильтр по пути (SQL LIKE), например '%/2024/%'
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    try:
        from services.duplicate_finder import DuplicateFinder

        finder = DuplicateFinder(db_manager.get_session, clip_embedder)
        groups = finder.find_groups(
            threshold=request.threshold,
            limit=request.limit,
            path_filter=request.path_filter
        )

        if not groups:
            return {"status": "ok", "groups": [], "total_groups": 0, "total_duplicates": 0}

        # Сохраняем отчёт
        report_path = "/reports/duplicates.txt"
        stats = finder.save_report(groups, report_path, request.threshold)

        return {
            "status": "ok",
            **stats,
            "report_file": report_path,
            "groups": [
                {
                    "files": [
                        {
                            "action": "KEEP" if j == 0 else "DELETE",
                            "image_id": item['image_id'],
                            "path": item['path'],
                            "size_mb": round(item['size'] / 1024 / 1024, 1)
                        }
                        for j, item in enumerate(group)
                    ]
                }
                for group in groups
            ]
        }

    except Exception as e:
        logger.error(f"Ошибка поиска дубликатов: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/duplicates")
async def delete_duplicates_endpoint(
    threshold: float = Query(1.0, ge=0.9, le=1.0),
    path_filter: Optional[str] = Query(None, description="Фильтр по пути, например */2024/* (используйте * вместо %)")
):
    """
    Найти и удалить дубликаты (в корзину).
    Сначала ищет группы по threshold, затем удаляет все кроме первого в каждой группе.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    # Заменяем * на % для SQL LIKE (удобнее в URL)
    if path_filter:
        path_filter = path_filter.replace("*", "%")

    try:
        from services.duplicate_finder import DuplicateFinder

        finder = DuplicateFinder(db_manager.get_session, clip_embedder)

        # Найти дубликаты
        groups = finder.find_groups(threshold=threshold, path_filter=path_filter)
        if not groups:
            return {"status": "ok", "deleted": 0, "errors": [], "message": "Дубликаты не найдены"}

        # Сохранить отчёт перед удалением
        report_path = "/reports/duplicates_deleted.txt"
        stats = finder.save_report(groups, report_path, threshold)

        # Удалить дубликаты (всё кроме KEEP)
        result = finder.delete_from_report(report_path, dry_run=False)

        # Сформировать детали по группам
        details = []
        for group in groups:
            details.append({
                "keep": group[0]["path"],
                "deleted": [item["path"] for item in group[1:]],
            })

        return {
            "status": "ok",
            **stats,
            "deleted": result["deleted"],
            "errors": result.get("errors", []),
            "groups": details,
        }

    except Exception as e:
        logger.error(f"Ошибка удаления дубликатов: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ==================== pHash Duplicate Detection ====================


class PHashDuplicatesRequest(BaseModel):
    """Запрос на поиск дубликатов по perceptual hash"""
    threshold: int = 0  # Hamming distance: 0=exact, <=6=near-duplicate
    limit: int = 50000
    path_filter: Optional[str] = None
    all_types: bool = False  # True = match across formats, False = same format only


_phash_reindex_state = {
    "running": False,
    "stop_requested": False,
    "total": 0,
    "computed": 0,
    "failed": 0,
    "speed": 0.0,
    "eta_seconds": 0,
    "error": None,
}


@app.post("/duplicates/phash")
async def find_phash_duplicates(request: PHashDuplicatesRequest):
    """
    Найти дубликаты по perceptual hash (Hamming distance).

    threshold: 0 = только точные дубликаты, <=6 = near-duplicates.
    Быстрее и точнее CLIP для настоящих дубликатов (копии, ресайзы, перекодировки).
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    try:
        from services.phash_service import PHashService

        service = PHashService(db_manager.get_session)
        groups = service.find_duplicates(
            threshold=request.threshold,
            limit=request.limit,
            path_filter=request.path_filter,
            same_format_only=not request.all_types
        )

        if not groups:
            return {"status": "ok", "groups": [], "total_groups": 0,
                    "total_duplicates": 0, "threshold": request.threshold}

        report_path = "/reports/duplicates_phash.txt"
        stats = service.save_report(groups, report_path, request.threshold)

        # Enrich with GPS, format, file_name from DB
        all_ids = [item['image_id'] for group in groups for item in group]
        session = db_manager.get_session()
        try:
            rows = session.execute(text(
                "SELECT image_id, file_name, file_format, latitude, longitude "
                "FROM photo_index WHERE image_id = ANY(:ids)"
            ), {"ids": all_ids}).fetchall()
        finally:
            session.close()
        info_map = {r[0]: {"file_name": r[1], "file_format": r[2],
                            "latitude": r[3], "longitude": r[4]} for r in rows}

        return {
            "status": "ok",
            **stats,
            "threshold": request.threshold,
            "report_file": report_path,
            "groups": [
                {
                    "files": [
                        {
                            "action": "KEEP" if j == 0 else "DELETE",
                            "image_id": item['image_id'],
                            "path": item['path'],
                            "file_name": info_map.get(item['image_id'], {}).get("file_name", ""),
                            "file_format": info_map.get(item['image_id'], {}).get("file_format", ""),
                            "size_bytes": item['size'],
                            "latitude": info_map.get(item['image_id'], {}).get("latitude"),
                            "longitude": info_map.get(item['image_id'], {}).get("longitude"),
                        }
                        for j, item in enumerate(group)
                    ]
                }
                for group in groups
            ]
        }

    except Exception as e:
        logger.error(f"pHash duplicate search error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/duplicates/phash")
async def delete_phash_duplicates(request: PHashDuplicatesRequest):
    """
    Найти дубликаты по pHash и удалить (переместить в DUPLICATES_DIR).
    Сначала ищет группы, сохраняет отчёт, затем удаляет все DELETE файлы.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    try:
        from services.phash_service import PHashService
        from services.duplicate_finder import DuplicateFinder

        service = PHashService(db_manager.get_session)
        groups = service.find_duplicates(
            threshold=request.threshold,
            limit=request.limit,
            path_filter=request.path_filter,
            same_format_only=not request.all_types
        )

        if not groups:
            return {"status": "ok", "deleted": 0, "errors": [],
                    "message": "Дубликаты не найдены"}

        # Сохранить отчёт перед удалением
        report_path = "/reports/duplicates_phash_deleted.txt"
        stats = service.save_report(groups, report_path, request.threshold)

        # Удалить дубликаты (всё кроме KEEP) через DuplicateFinder
        finder = DuplicateFinder(db_manager.get_session, clip_embedder)
        result = finder.delete_from_report(report_path, dry_run=False)

        details = []
        for group in groups:
            details.append({
                "keep": group[0]["path"],
                "deleted": [item["path"] for item in group[1:]],
            })

        return {
            "status": "ok",
            **stats,
            "threshold": request.threshold,
            "deleted": result["deleted"],
            "errors": result.get("errors", []),
            "report_file": report_path,
            "groups": details,
        }

    except Exception as e:
        logger.error(f"pHash delete duplicates error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/phash/reindex")
async def reindex_phash(
    background_tasks: BackgroundTasks,
    batch_size: int = Query(500, ge=10, le=5000)
):
    """Вычислить pHash для всех фото без хеша. Фоновая задача."""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    if _phash_reindex_state["running"]:
        raise HTTPException(status_code=409, detail="pHash reindex already running")
    if _cache_warm_state["running"]:
        raise HTTPException(status_code=409, detail="Cannot start pHash indexing while cache warm is running")

    def _run(bs: int):
        try:
            _phash_reindex_state["running"] = True
            _phash_reindex_state["stop_requested"] = False
            _phash_reindex_state["error"] = None
            _phash_reindex_state["computed"] = 0
            _phash_reindex_state["failed"] = 0

            from services.phash_service import PHashService
            service = PHashService(db_manager.get_session)

            def on_progress(computed, failed, total, speed, eta):
                _phash_reindex_state["total"] = total
                _phash_reindex_state["computed"] = computed
                _phash_reindex_state["failed"] = failed
                _phash_reindex_state["speed"] = round(speed, 1)
                _phash_reindex_state["eta_seconds"] = int(eta)

            result = service.reindex(
                batch_size=bs,
                progress_callback=on_progress,
                stop_flag=lambda: _phash_reindex_state["stop_requested"]
            )
            _phash_reindex_state["total"] = result["total"]
            _phash_reindex_state["computed"] = result["computed"]
            _phash_reindex_state["failed"] = result["failed"]

        except Exception as e:
            logger.error(f"pHash reindex error: {e}", exc_info=True)
            _phash_reindex_state["error"] = str(e)
        finally:
            _phash_reindex_state["running"] = False

    background_tasks.add_task(_run, batch_size)
    return {"status": "started", "message": "GET /phash/reindex/status for progress"}


@app.get("/phash/reindex/status")
async def phash_reindex_status():
    """Статус вычисления pHash — читаем прогресс из БД."""
    if not db_manager:
        return dict(_phash_reindex_state)
    from sqlalchemy import text
    session = db_manager.get_session()
    try:
        row = session.execute(text("""
            SELECT
                COUNT(*) FILTER (WHERE phash IS NOT NULL AND phash != '') AS computed,
                COUNT(*) FILTER (WHERE phash IS NULL) AS pending,
                COUNT(*) AS total
            FROM photo_index
        """)).fetchone()
        speed = _phash_reindex_state.get("speed", 0.0)
        eta_sec = _phash_reindex_state.get("eta_seconds", 0)
        if eta_sec > 0:
            eta_mins = eta_sec // 60
            eta_secs = eta_sec % 60
            eta_formatted = f"{eta_mins}m {eta_secs}s"
        else:
            eta_formatted = "N/A"

        return {
            "running": _phash_reindex_state["running"],
            "total": row[2],
            "computed": row[0],
            "pending": row[1],
            "speed_imgs_per_sec": speed,
            "eta_formatted": eta_formatted,
            "error": _phash_reindex_state.get("error"),
        }
    finally:
        session.close()


@app.post("/phash/reindex/stop")
async def stop_phash_reindex():
    """Остановить фоновое вычисление pHash. Прогресс сохранён — можно продолжить позже."""
    if not _phash_reindex_state["running"]:
        raise HTTPException(status_code=409, detail="pHash reindex is not running")
    _phash_reindex_state["stop_requested"] = True
    return {"status": "stopping", "message": "Will stop after current file completes"}


@app.get("/phash/pending")
async def phash_pending(limit: int = Query(5000, ge=1, le=50000)):
    """Получить файлы без pHash (для вычисления на хосте)."""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")
    from sqlalchemy import text
    session = db_manager.get_session()
    try:
        rows = session.execute(text("""
            SELECT image_id, file_path FROM photo_index
            WHERE phash IS NULL
            ORDER BY image_id
            LIMIT :limit
        """), {"limit": limit}).fetchall()
        return {"count": len(rows), "files": [{"id": r[0], "path": r[1]} for r in rows]}
    finally:
        session.close()


@app.post("/phash/update")
async def phash_update(data: dict = Body(...)):
    """
    Обновить pHash для фото (массово, от хост-скрипта).
    Body: {"hashes": {"image_id": "phash_hex", ...}}
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")
    from sqlalchemy import text
    hashes = data.get("hashes", {})
    failed_ids = data.get("failed", [])
    if not hashes and not failed_ids:
        return {"updated": 0, "marked_failed": 0}
    session = db_manager.get_session()
    try:
        count = 0
        # Batch UPDATE via VALUES list — one query instead of N
        if hashes:
            import re
            phash_re = re.compile(r'^[0-9a-fA-F]{0,64}$')
            values_list = []
            for image_id, phash_hex in hashes.items():
                vid = int(image_id)
                vhash = str(phash_hex)
                if not phash_re.match(vhash):
                    continue
                values_list.append((vid, vhash))
            if values_list:
                values_sql = ", ".join(f"({vid}, '{vhash}')" for vid, vhash in values_list)
                session.execute(
                    text(f"UPDATE photo_index SET phash = v.phash FROM (VALUES {values_sql}) AS v(id, phash) WHERE photo_index.image_id = v.id")
                )
            count = len(values_list)
        # Mark failed files with empty string so they're excluded from /phash/pending
        if failed_ids:
            failed_csv = ", ".join(str(int(i)) for i in failed_ids)
            session.execute(
                text(f"UPDATE photo_index SET phash = '' WHERE image_id IN ({failed_csv})")
            )
        session.commit()
        return {"updated": count, "marked_failed": len(failed_ids)}
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


# ==================== Map API ====================


class MapClusterRequest(BaseModel):
    """Запрос на получение кластеров для карты"""
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float
    zoom: int = 5
    date_from: Optional[str] = None  # YYYY-MM-DD
    date_to: Optional[str] = None    # YYYY-MM-DD
    formats: Optional[List[str]] = None  # File formats filter (e.g., ["jpg", "heic"])
    person_ids: Optional[List[int]] = None  # Фильтр по персонам
    person_mode: str = "or"  # "or" = любой из выбранных, "and" = все на одном фото
    clip_query: Optional[str] = None  # Optimized CLIP query (English) for text search filter
    original_query: Optional[str] = None  # Original user query (for display)
    clip_image_ids: Optional[List[int]] = None  # Cached CLIP result IDs (skip re-search)
    tag_ids: Optional[List[int]] = None  # Фильтр по тегам (AND логика)
    exclude_tag_ids: Optional[List[int]] = None  # Исключить фото с этими тегами (OR логика)


class MapCluster(BaseModel):
    """Кластер фотографий на карте"""
    latitude: float
    longitude: float
    count: int
    # Границы кластера для drill-down
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float
    preview_ids: List[int] = []  # Up to 4 image_ids for thumbnail preview


class MapPhotoItem(BaseModel):
    """Фотография для карты"""
    image_id: int
    latitude: float
    longitude: float
    photo_date: Optional[str] = None
    file_format: Optional[str] = None
    file_name: Optional[str] = None
    rotation: int = 0
    tags: Optional[list] = None


@app.get("/map/stats")
async def get_map_stats():
    """Получить статистику по гео-данным"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex
    from sqlalchemy import func

    session = db_manager.get_session()
    try:
        total = session.query(PhotoIndex).count()
        with_gps = session.query(PhotoIndex).filter(
            PhotoIndex.latitude != None,
            PhotoIndex.longitude != None
        ).count()
        with_date = session.query(PhotoIndex).filter(
            PhotoIndex.photo_date != None
        ).count()

        # Диапазон дат
        date_range = session.query(
            func.min(PhotoIndex.photo_date),
            func.max(PhotoIndex.photo_date)
        ).filter(PhotoIndex.photo_date != None).first()

        # Географические границы
        geo_bounds = session.query(
            func.min(PhotoIndex.latitude),
            func.max(PhotoIndex.latitude),
            func.min(PhotoIndex.longitude),
            func.max(PhotoIndex.longitude)
        ).filter(
            PhotoIndex.latitude != None,
            PhotoIndex.longitude != None
        ).first()

        return {
            "total_photos": total,
            "with_gps": with_gps,
            "with_date": with_date,
            "gps_percentage": round(100 * with_gps / total, 1) if total > 0 else 0,
            "date_range": {
                "min": date_range[0].isoformat() if date_range and date_range[0] else None,
                "max": date_range[1].isoformat() if date_range and date_range[1] else None,
            },
            "geo_bounds": {
                "min_lat": geo_bounds[0] if geo_bounds else None,
                "max_lat": geo_bounds[1] if geo_bounds else None,
                "min_lon": geo_bounds[2] if geo_bounds else None,
                "max_lon": geo_bounds[3] if geo_bounds else None,
            }
        }
    finally:
        session.close()


@app.post("/map/clusters")
def get_map_clusters(request: MapClusterRequest, fastapi_request: Request):
    """
    Получить кластеры фотографий для карты.

    Кластеризация выполняется на стороне сервера на основе zoom level.
    При увеличении масштаба кластеры дробятся на более мелкие.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex
    from sqlalchemy import func, and_, text, exists, select
    from datetime import datetime

    session = db_manager.get_session()
    try:
        # Размер ячейки сетки зависит от zoom
        # zoom 1-3: крупные регионы (10 градусов)
        # zoom 4-6: страны (2 градуса)
        # zoom 7-9: регионы (0.5 градуса)
        # zoom 10-12: города (0.1 градуса)
        # zoom 13+: точные координаты (0.01 градуса)
        grid_sizes = {
            1: 30, 2: 20, 3: 10,
            4: 5, 5: 2, 6: 1,
            7: 0.5, 8: 0.2, 9: 0.1,
            10: 0.05, 11: 0.02, 12: 0.01,
            13: 0.005, 14: 0.002, 15: 0.001
        }
        grid_size = grid_sizes.get(request.zoom, 0.001 if request.zoom > 15 else 30)
        is_admin = getattr(fastapi_request.state, "is_admin", True)

        # Базовый фильтр по bounding box
        filters = [
            PhotoIndex.latitude != None,
            PhotoIndex.longitude != None,
            PhotoIndex.latitude >= request.min_lat,
            PhotoIndex.latitude <= request.max_lat,
            PhotoIndex.longitude >= request.min_lon,
            PhotoIndex.longitude <= request.max_lon,
        ]
        if not is_admin:
            from models.data_models import PhotoTag, Tag
            filters.append(~exists(
                select(PhotoTag.image_id).join(Tag, PhotoTag.tag_id == Tag.tag_id)
                .where(PhotoTag.image_id == PhotoIndex.image_id, Tag.is_system == True)
            ))

        # Фильтр по дате
        if request.date_from:
            try:
                date_from = datetime.strptime(request.date_from, "%Y-%m-%d")
                filters.append(PhotoIndex.photo_date >= date_from)
            except ValueError:
                pass

        if request.date_to:
            try:
                date_to = datetime.strptime(request.date_to, "%Y-%m-%d")
                # Включить весь день
                date_to = datetime(date_to.year, date_to.month, date_to.day, 23, 59, 59)
                filters.append(PhotoIndex.photo_date <= date_to)
            except ValueError:
                pass

        # Фильтр по формату файла
        if request.formats:
            format_list = [f.lower() for f in request.formats]
            filters.append(func.lower(PhotoIndex.file_format).in_(format_list))

        # Фильтр по персонам
        if request.person_ids:
            from models.data_models import Face as FaceModel
            if request.person_mode == "and" and len(request.person_ids) > 1:
                # AND: фото где есть ВСЕ выбранные персоны
                pids = ','.join(str(int(p)) for p in request.person_ids)
                and_subq = text(f"""
                    SELECT image_id FROM faces
                    WHERE person_id IN ({pids})
                    GROUP BY image_id
                    HAVING COUNT(DISTINCT person_id) = {len(request.person_ids)}
                """)
                filters.append(PhotoIndex.image_id.in_(and_subq))
            else:
                # OR: фото любого из выбранных
                person_photo_subq = session.query(FaceModel.image_id).filter(
                    FaceModel.person_id.in_(request.person_ids)
                )
                filters.append(PhotoIndex.image_id.in_(person_photo_subq))

        # Фильтр по тегам (AND логика — фото должно содержать все указанные теги)
        if request.tag_ids:
            from models.data_models import PhotoTag as PhotoTagModel
            for tid in request.tag_ids:
                filters.append(
                    PhotoIndex.image_id.in_(
                        session.query(PhotoTagModel.image_id).filter(PhotoTagModel.tag_id == tid)
                    )
                )

        # Исключить фото с любым из этих тегов (OR логика)
        if request.exclude_tag_ids:
            from models.data_models import PhotoTag as PhotoTagExcludeModel
            exc_subq = session.query(PhotoTagExcludeModel.image_id).filter(
                PhotoTagExcludeModel.tag_id.in_(request.exclude_tag_ids)
            )
            filters.append(~PhotoIndex.image_id.in_(exc_subq))

        # Фильтр по CLIP текстовому поиску
        clip_ids = None
        logger.info(f"[CLUSTERS] clip_query={request.clip_query}, clip_image_ids={len(request.clip_image_ids) if request.clip_image_ids else None}, "
                     f"person_ids={request.person_ids}, bounds=[{request.min_lat:.1f}..{request.max_lat:.1f}, {request.min_lon:.1f}..{request.max_lon:.1f}]")
        if request.clip_image_ids:
            # Use cached IDs from previous search (no re-search on scroll/zoom)
            clip_ids = request.clip_image_ids
            filters.append(PhotoIndex.image_id.in_(clip_ids))
        elif request.clip_query:
            # Pass geo bounds to CLIP search when not searching globally
            geo_for_clip = None
            is_global = (request.min_lat <= -80 and request.max_lat >= 80
                         and request.min_lon <= -170 and request.max_lon >= 170)
            if not is_global:
                geo_for_clip = {
                    'min_lat': request.min_lat,
                    'max_lat': request.max_lat,
                    'min_lon': request.min_lon,
                    'max_lon': request.max_lon,
                }
                logger.info(f"[CLUSTERS] CLIP search with geo filter: {geo_for_clip}")

            clip_ids, _, _, _ = clip_search_image_ids(
                request.clip_query, top_k=500, threshold=0.01,
                rrf_cutoff=0.35,
                geo_filters=geo_for_clip,
                # the same filters as below: applied only afterwards, they left whatever
                # happened to be among the best 500 of the whole archive
                formats=request.formats,
                person_ids=request.person_ids, person_mode=request.person_mode,
                date_from=request.date_from, date_to=request.date_to,
                tag_ids=request.tag_ids, exclude_tag_ids=request.exclude_tag_ids,
                include_hidden=is_admin
            )
            if clip_ids:
                filters.append(PhotoIndex.image_id.in_(clip_ids))
            else:
                return {"clusters": [], "total_clusters": 0, "total_photos": 0,
                        "grid_size": grid_size, "zoom": request.zoom, "clip_image_ids": []}

        # Группировка по ячейкам сетки
        # FLOOR(lat / grid_size) * grid_size дает левую границу ячейки
        lat_cell = func.floor(PhotoIndex.latitude / grid_size) * grid_size
        lon_cell = func.floor(PhotoIndex.longitude / grid_size) * grid_size

        query = session.query(
            lat_cell.label('lat_cell'),
            lon_cell.label('lon_cell'),
            func.count(PhotoIndex.image_id).label('count'),
            func.avg(PhotoIndex.latitude).label('avg_lat'),
            func.avg(PhotoIndex.longitude).label('avg_lon')
        ).filter(and_(*filters)).group_by(lat_cell, lon_cell)

        results = query.all()

        # Fetch up to 4 preview image_ids per grid cell in ONE query
        preview_lookup = {}  # (lat_cell, lon_cell) -> [image_id, ...]
        if results:
            # Build dynamic WHERE clause for raw SQL
            where_parts = [
                "latitude IS NOT NULL", "longitude IS NOT NULL",
                "latitude >= :min_lat", "latitude <= :max_lat",
                "longitude >= :min_lon", "longitude <= :max_lon",
            ]
            if not is_admin:
                where_parts.append(
                    "NOT EXISTS (SELECT 1 FROM photo_tag _pt JOIN tag _t ON _pt.tag_id = _t.tag_id AND _t.is_system = TRUE WHERE _pt.image_id = photo_index.image_id)"
                )
            params = {
                "grid_size": grid_size,
                "min_lat": request.min_lat, "max_lat": request.max_lat,
                "min_lon": request.min_lon, "max_lon": request.max_lon,
            }
            if request.date_from:
                where_parts.append("photo_date >= :date_from")
                params["date_from"] = request.date_from
            if request.date_to:
                where_parts.append("photo_date <= :date_to_end")
                params["date_to_end"] = request.date_to + " 23:59:59"
            if request.formats:
                format_list = [f.lower().lstrip('.') for f in request.formats
                               if f.lower().lstrip('.') in ALLOWED_FORMATS]
                if format_list:
                    placeholders = ", ".join(f":fmt_{i}" for i in range(len(format_list)))
                    where_parts.append(f"LOWER(file_format) IN ({placeholders})")
                    for i, fmt in enumerate(format_list):
                        params[f"fmt_{i}"] = fmt
            if request.person_ids:
                pid_placeholders = ", ".join(f":pid_{i}" for i in range(len(request.person_ids)))
                if request.person_mode == "and" and len(request.person_ids) > 1:
                    where_parts.append(f"image_id IN (SELECT image_id FROM faces WHERE person_id IN ({pid_placeholders}) GROUP BY image_id HAVING COUNT(DISTINCT person_id) = {len(request.person_ids)})")
                else:
                    where_parts.append(f"image_id IN (SELECT image_id FROM faces WHERE person_id IN ({pid_placeholders}))")
                for i, pid in enumerate(request.person_ids):
                    params[f"pid_{i}"] = pid
            # Tag filters for preview (match main query)
            if request.tag_ids:
                for tid in request.tag_ids:
                    tid_int = int(tid)
                    where_parts.append(f"image_id IN (SELECT image_id FROM photo_tag WHERE tag_id = {tid_int})")
            if request.exclude_tag_ids:
                exc_ids = ",".join(str(int(t)) for t in request.exclude_tag_ids)
                where_parts.append(f"image_id NOT IN (SELECT image_id FROM photo_tag WHERE tag_id IN ({exc_ids}))")
            if clip_ids:
                # Reuse clip_ids from CLIP search or cached IDs
                clip_id_list = ",".join(str(int(i)) for i in clip_ids[:2000])
                where_parts.append(f"image_id IN ({clip_id_list})")

            where_clause = " AND ".join(where_parts)
            preview_sql = text(f"""
                SELECT image_id, grid_lat, grid_lon FROM (
                    SELECT image_id,
                           FLOOR(latitude / :grid_size) * :grid_size as grid_lat,
                           FLOOR(longitude / :grid_size) * :grid_size as grid_lon,
                           ROW_NUMBER() OVER (
                               PARTITION BY FLOOR(latitude / :grid_size), FLOOR(longitude / :grid_size)
                               ORDER BY image_id
                           ) as rn
                    FROM photo_index
                    WHERE {where_clause}
                ) sub
                WHERE rn = 1
            """)
            from collections import defaultdict
            preview_lookup = defaultdict(list)
            for row in session.execute(preview_sql, params):
                key = (float(row.grid_lat), float(row.grid_lon))
                preview_lookup[key].append(row.image_id)

        clusters = []
        for row in results:
            lat_key = float(row.lat_cell)
            lon_key = float(row.lon_cell)
            clusters.append(MapCluster(
                latitude=float(row.avg_lat),
                longitude=float(row.avg_lon),
                count=row.count,
                min_lat=lat_key,
                max_lat=lat_key + grid_size,
                min_lon=lon_key,
                max_lon=lon_key + grid_size,
                preview_ids=preview_lookup.get((lat_key, lon_key), [])
            ))

        result = {
            "clusters": clusters,
            "total_clusters": len(clusters),
            "total_photos": sum(c.count for c in clusters),
            "grid_size": grid_size,
            "zoom": request.zoom
        }
        # Return CLIP image IDs for frontend caching (only on first search)
        if clip_ids is not None and request.clip_query and not request.clip_image_ids:
            result["clip_image_ids"] = clip_ids
        logger.info(f"[CLUSTERS] → {len(clusters)} clusters, {sum(c.count for c in clusters)} photos"
                     f"{f', clip_ids={len(clip_ids)}' if clip_ids else ''}")
        return result
    finally:
        session.close()


@app.get("/map/photo-location/{image_id}")
def get_photo_location(image_id: int):
    """Lightweight endpoint: returns only lat/lon/file_name for map display. Requires map.view."""
    logger.info(f"[photo-location] id={image_id} — request received")
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")
    from models.data_models import PhotoIndex
    session = db_manager.get_session()
    try:
        photo = session.query(
            PhotoIndex.latitude, PhotoIndex.longitude, PhotoIndex.file_name
        ).filter(PhotoIndex.image_id == image_id).first()
        if not photo:
            logger.warning(f"[photo-location] id={image_id} — not found in DB")
            raise HTTPException(status_code=404, detail="Photo not found")
        logger.info(f"[photo-location] id={image_id} — lat={photo.latitude}, lon={photo.longitude}, file={photo.file_name}")
        return {
            "latitude": photo.latitude,
            "longitude": photo.longitude,
            "file_name": photo.file_name
        }
    finally:
        session.close()


@app.get("/map/photos")
def get_map_photos(
    fastapi_request: Request,
    min_lat: float = Query(..., description="Минимальная широта"),
    max_lat: float = Query(..., description="Максимальная широта"),
    min_lon: float = Query(..., description="Минимальная долгота"),
    max_lon: float = Query(..., description="Максимальная долгота"),
    date_from: Optional[str] = Query(None, description="Дата от (YYYY-MM-DD)"),
    date_to: Optional[str] = Query(None, description="Дата до (YYYY-MM-DD)"),
    formats: Optional[str] = Query(None, description="Форматы файлов через запятую (jpg,heic)"),
    person_ids: Optional[str] = Query(None, description="ID персон через запятую"),
    person_mode: str = Query("or", description="Режим фильтра персон: or/and"),
    clip_query: Optional[str] = Query(None, description="CLIP текстовый поиск"),
    clip_image_ids: Optional[str] = Query(None, description="Cached CLIP image IDs (comma-separated)"),
    tag_ids: Optional[str] = Query(None, description="Фильтр по тегам через запятую (AND логика)"),
    exclude_tag_ids: Optional[str] = Query(None, description="Исключить фото с этими тегами (OR логика)"),
    limit: int = Query(100, ge=1, le=1000, description="Максимальное количество фото"),
    offset: int = Query(0, ge=0, description="Смещение для пагинации")
):
    """
    Получить фотографии в заданном bounding box.
    Используется при клике на кластер для получения списка фото.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex
    from sqlalchemy import and_, func, text, exists, select
    from datetime import datetime

    is_admin = getattr(fastapi_request.state, "is_admin", True)
    session = db_manager.get_session()
    try:
        # Фильтры
        filters = [
            PhotoIndex.latitude != None,
            PhotoIndex.longitude != None,
            PhotoIndex.latitude >= min_lat,
            PhotoIndex.latitude <= max_lat,
            PhotoIndex.longitude >= min_lon,
            PhotoIndex.longitude <= max_lon,
        ]
        if not is_admin:
            from models.data_models import PhotoTag, Tag
            filters.append(~exists(
                select(PhotoTag.image_id).join(Tag, PhotoTag.tag_id == Tag.tag_id)
                .where(PhotoTag.image_id == PhotoIndex.image_id, Tag.is_system == True)
            ))

        # Фильтр по дате
        if date_from:
            try:
                df = datetime.strptime(date_from, "%Y-%m-%d")
                filters.append(PhotoIndex.photo_date >= df)
            except ValueError:
                pass

        if date_to:
            try:
                dt = datetime.strptime(date_to, "%Y-%m-%d")
                dt = datetime(dt.year, dt.month, dt.day, 23, 59, 59)
                filters.append(PhotoIndex.photo_date <= dt)
            except ValueError:
                pass

        # Фильтр по формату файла
        if formats:
            format_list = [f.strip().lower() for f in formats.split(',')]
            filters.append(func.lower(PhotoIndex.file_format).in_(format_list))

        # Фильтр по персонам
        if person_ids:
            from models.data_models import Face as FaceModel
            pid_list = [int(p.strip()) for p in person_ids.split(',') if p.strip()]
            if pid_list:
                if person_mode == "and" and len(pid_list) > 1:
                    pids = ','.join(str(p) for p in pid_list)
                    and_subq = text(f"""
                        SELECT image_id FROM faces
                        WHERE person_id IN ({pids})
                        GROUP BY image_id
                        HAVING COUNT(DISTINCT person_id) = {len(pid_list)}
                    """)
                    filters.append(PhotoIndex.image_id.in_(and_subq))
                else:
                    person_photo_subq = session.query(FaceModel.image_id).filter(
                        FaceModel.person_id.in_(pid_list)
                    )
                    filters.append(PhotoIndex.image_id.in_(person_photo_subq))

        # Фильтр по тегам (AND логика — фото должно содержать все указанные теги)
        if tag_ids:
            from models.data_models import PhotoTag as PhotoTagModel
            tid_list = [int(t.strip()) for t in tag_ids.split(',') if t.strip()]
            for tid in tid_list:
                filters.append(
                    PhotoIndex.image_id.in_(
                        session.query(PhotoTagModel.image_id).filter(PhotoTagModel.tag_id == tid)
                    )
                )

        # Исключить фото с любым из этих тегов (OR логика)
        if exclude_tag_ids:
            from models.data_models import PhotoTag as PhotoTagExcGeo
            etid_list = [int(t.strip()) for t in exclude_tag_ids.split(',') if t.strip()]
            if etid_list:
                exc_subq = session.query(PhotoTagExcGeo.image_id).filter(
                    PhotoTagExcGeo.tag_id.in_(etid_list)
                )
                filters.append(~PhotoIndex.image_id.in_(exc_subq))

        # Фильтр по CLIP текстовому поиску
        clip_match_ids = None
        if clip_image_ids:
            # Use cached IDs from frontend
            clip_match_ids = [int(x.strip()) for x in clip_image_ids.split(',') if x.strip()]
            if clip_match_ids:
                filters.append(PhotoIndex.image_id.in_(clip_match_ids))
        elif clip_query:
            def _ids(value: Optional[str]) -> Optional[List[int]]:
                return [int(x) for x in value.split(',') if x.strip()] if value else None

            clip_match_ids, _, _, _ = clip_search_image_ids(
                clip_query, top_k=500, threshold=0.01,
                rrf_cutoff=0.35,
                geo_filters={'min_lat': min_lat, 'max_lat': max_lat, 'min_lon': min_lon, 'max_lon': max_lon},
                formats=[f.strip() for f in formats.split(',')] if formats else None,
                person_ids=_ids(person_ids), person_mode=person_mode,
                date_from=date_from, date_to=date_to,
                tag_ids=_ids(tag_ids), exclude_tag_ids=_ids(exclude_tag_ids),
                include_hidden=is_admin
            )
            if clip_match_ids:
                filters.append(PhotoIndex.image_id.in_(clip_match_ids))
            else:
                return {"photos": [], "total": 0, "limit": limit, "offset": offset, "has_more": False}

        # Общее количество
        total_query = session.query(func.count(PhotoIndex.image_id)).filter(and_(*filters))
        total = total_query.scalar()

        # Получить фото с пагинацией
        query = session.query(PhotoIndex).filter(and_(*filters))
        if clip_match_ids:
            # Sort by CLIP relevance: preserve RRF rank order
            # First get IDs that exist in current viewport (intersection of clip_match_ids + geo filters)
            visible_ids_set = set(
                row[0] for row in session.query(PhotoIndex.image_id).filter(and_(*filters)).all()
            )
            # Filter clip_match_ids to only those visible, preserving rank order
            ranked_visible = [cid for cid in clip_match_ids if cid in visible_ids_set]
            # Paginate from the ranked visible list
            page_ids = ranked_visible[offset:offset + limit]
            total = len(ranked_visible)  # Override total with filtered count
            if page_ids:
                order_case = text("CASE " + " ".join(
                    f"WHEN image_id = {img_id} THEN {i}" for i, img_id in enumerate(page_ids)
                ) + " END")
                query = session.query(PhotoIndex).filter(
                    and_(*filters, PhotoIndex.image_id.in_(page_ids))
                ).order_by(order_case)
            else:
                query = query.limit(0)
        else:
            query = query.order_by(
                PhotoIndex.photo_date.desc().nullslast(),
                PhotoIndex.image_id.desc()  # deterministic tiebreaker — prevents duplicates across pages
            )
            query = query.offset(offset).limit(limit)

        photo_rows = query.all()
        image_ids = [p.image_id for p in photo_rows]
        tags_map = _batch_load_tags(session, image_ids)

        photos = []
        for photo in photo_rows:
            exif = photo.exif_data if isinstance(photo.exif_data, dict) else {}
            photos.append(MapPhotoItem(
                image_id=photo.image_id,
                latitude=photo.latitude,
                longitude=photo.longitude,
                photo_date=photo.photo_date.isoformat() if photo.photo_date else None,
                file_format=photo.file_format,
                file_name=photo.file_name,
                rotation=exif.get("UserRotation", 0) or 0,
                tags=tags_map.get(photo.image_id) or None,
            ))

        return {
            "photos": photos,
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + limit < total
        }
    finally:
        session.close()


@app.post("/map/search")
async def search_in_area(
    fastapi_request: Request,
    min_lat: float = Query(..., description="Минимальная широта"),
    max_lat: float = Query(..., description="Максимальная широта"),
    min_lon: float = Query(..., description="Минимальная долгота"),
    max_lon: float = Query(..., description="Максимальная долгота"),
    request: TextSearchRequest = Body(...)
):
    """
    Текстовый поиск в пределах географической области.
    Комбинирует CLIP поиск с географической фильтрацией.
    """
    query_text = await translate_query(request.query) if request.translate else request.query
    return await run_in_threadpool(_search_in_area, request, query_text, min_lat, max_lat, min_lon, max_lon,
                                   getattr(fastapi_request.state, 'is_admin', True))


def _search_in_area(request: TextSearchRequest, query_text: str, min_lat: float, max_lat: float,
                    min_lon: float, max_lon: float, include_hidden: bool):
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex, CLIP_MODEL_COLUMNS
    from sqlalchemy import text

    try:
        # Получить embedder
        embedder = get_clip_embedder(request.model)

        translated = query_text if query_text != request.query else None

        # Получить эмбиддинг
        text_embedding = embedder.embed_text(query_text)
        if text_embedding is None:
            raise HTTPException(status_code=400, detail="Ошибка обработки текста")

        # Построить SQL запрос с geo фильтром
        embedding_column = CLIP_MODEL_COLUMNS.get(embedder.model_name)
        embedding_str = '[' + ','.join(map(str, text_embedding.tolist())) + ']'

        threshold = request.similarity_threshold
        top_k = request.top_k

        session = db_manager.get_session()
        try:
            _set_ef_search(session, top_k)
            query = text(f"""
                SELECT
                    image_id,
                    file_path,
                    file_format,
                    latitude,
                    longitude,
                    photo_date,
                    1 - ({embedding_column} <=> '{embedding_str}'::vector) as similarity
                FROM photo_index
                WHERE {embedding_column} IS NOT NULL
                  AND latitude IS NOT NULL
                  AND longitude IS NOT NULL
                  AND latitude >= :min_lat AND latitude <= :max_lat
                  AND longitude >= :min_lon AND longitude <= :max_lon
                  AND 1 - ({embedding_column} <=> '{embedding_str}'::vector) >= :threshold
                  {_build_hidden_filter_sql(include_hidden)}
                  {_build_tag_filter_sql(request.tag_ids)}
                  {_build_tag_exclude_filter_sql(request.exclude_tag_ids)}
                  {_build_person_filter_sql(request.person_ids, request.person_mode)}
                  {_build_date_filter_sql(request.date_from, request.date_to)}
                  {_build_format_filter_sql(request.formats)}
                ORDER BY {embedding_column} <=> '{embedding_str}'::vector
                LIMIT :top_k
            """)

            result = session.execute(query, {
                'min_lat': min_lat,
                'max_lat': max_lat,
                'min_lon': min_lon,
                'max_lon': max_lon,
                'threshold': threshold,
                'top_k': top_k
            })

            results = []
            for row in result:
                results.append({
                    "image_id": row.image_id,
                    "file_path": row.file_path,
                    "similarity": float(row.similarity),
                    "file_format": row.file_format,
                    "latitude": row.latitude,
                    "longitude": row.longitude,
                    "photo_date": row.photo_date.isoformat() if row.photo_date else None
                })

            return {
                "results": results,
                "translated_query": translated,
                "model": embedder.model_name,
                "geo_bounds": {
                    "min_lat": min_lat,
                    "max_lat": max_lat,
                    "min_lon": min_lon,
                    "max_lon": max_lon
                }
            }
        finally:
            session.close()

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка geo-поиска: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Face Detection & Indexing ====================


def get_face_indexer() -> 'FaceIndexingService':
    """Получить или создать FaceIndexingService (lazy initialization)"""
    global face_indexer, face_embedder

    if not HAS_FACE_DETECTOR:
        raise HTTPException(status_code=503, detail="Face detection не доступен")

    with _model_load_lock:
        if face_indexer is None:
            # Создаем face_embedder если еще не создан (переиспользуем между запросами)
            if face_embedder is None:
                from services.face_embedder import FaceEmbedder
                face_embedder = FaceEmbedder(device=settings.SEARCH_DEVICE)
                logger.info(f"Face embedder инициализирован (device={settings.SEARCH_DEVICE})")
        
            # Передаем face_embedder в FaceIndexingService для переиспользования
            face_indexer = FaceIndexingService(
                db_manager.get_session,
                device=settings.SEARCH_DEVICE,
                face_embedder=face_embedder
            )
            logger.info("Face indexer инициализирован (переиспользует face_embedder)")

        return face_indexer


# Состояние фоновой индексации лиц
_face_reindex_state = {
    "running": False,
    "started_at": None,
    "finished_at": None,
    "total": 0,
    "processed": 0,
    "faces_found": 0,
    "error": None,
}


def _run_face_reindex(skip_indexed: bool = True, batch_size: int = 8, min_det_score: float = None):
    """Фоновая задача индексации лиц"""
    from services.indexing_lock import IndexingLock
    global _face_reindex_state, _face_gpu_indexer

    # Захватываем блокировку на весь процесс индексации лиц
    face_lock = IndexingLock("face_indexing")
    if not face_lock.acquire(timeout=0):
        logger.warning("Индексация лиц уже запущена другим процессом!")
        _face_reindex_state["error"] = "Индексация лиц уже запущена другим процессом"
        return

    try:
        _face_reindex_state["running"] = True
        _face_reindex_state["started_at"] = datetime.datetime.now().isoformat()
        _face_reindex_state["finished_at"] = None
        _face_reindex_state["error"] = None

        indexer = _face_gpu_indexer = FaceIndexingService(db_manager.get_session, device=settings.FACE_DEVICE)
        stats = indexer.reindex_all(skip_indexed=skip_indexed, batch_size=batch_size, min_det_score=min_det_score)

        _face_reindex_state["total"] = stats.get("total", 0)
        _face_reindex_state["processed"] = stats.get("processed", 0)
        _face_reindex_state["faces_found"] = stats.get("total_faces", 0)

        logger.info(f"Face indexing completed: {stats}")

    except Exception as e:
        _face_reindex_state["error"] = str(e)
        logger.error(f"Face indexing failed: {e}", exc_info=True)
    finally:
        _face_reindex_state["running"] = False
        _face_reindex_state["finished_at"] = datetime.datetime.now().isoformat()
        indexer = _face_gpu_indexer = None
        _free_gpu()
        # Освобождаем блокировку в самом конце
        face_lock.release()


@app.post("/faces/reindex")
async def reindex_faces(
    background_tasks: BackgroundTasks,
    skip_indexed: bool = Query(True, description="Пропустить уже проиндексированные фото"),
    batch_size: int = Query(8, ge=1, le=64, description="Количество воркеров для параллельной обработки на GPU"),
    min_det_score: float = Query(None, ge=0.05, le=0.95, description="Порог уверенности детекции (по умолчанию — из настроек эмбеддера)")
):
    """
    Запустить индексацию лиц в фоне.
    Проверяйте прогресс через GET /faces/reindex/status.
    """
    if not HAS_FACE_DETECTOR:
        raise HTTPException(status_code=503, detail="Face detection не доступен")

    # Проверяем состояние или наличие блокировки
    if _face_reindex_state["running"]:
        raise HTTPException(status_code=409, detail="Индексация лиц уже запущена через API")
    if _cache_warm_state["running"]:
        raise HTTPException(status_code=409, detail="Cannot start face indexing while cache warm is running")

    from services.indexing_lock import IndexingLock
    lock_check = IndexingLock("face_indexing")
    if lock_check.is_locked():
        raise HTTPException(status_code=409, detail="Индексация лиц уже запущена другим процессом")

    background_tasks.add_task(_run_face_reindex, skip_indexed, batch_size, min_det_score)

    return {
        "status": "started",
        "skip_indexed": skip_indexed,
        "batch_size": batch_size,
        "min_det_score": min_det_score,
        "message": "Индексация лиц запущена. Проверяйте прогресс: GET /faces/reindex/status"
    }


@app.get("/faces/reindex/status")
async def get_face_reindex_status():
    """Статус индексации лиц с детальным прогрессом"""
    result = dict(_face_reindex_state)

    if db_manager and HAS_FACE_DETECTOR:
        try:
            indexer = _face_gpu_indexer or get_face_indexer()
            # Получаем реальное состояние из indexer (обновляется в процессе)
            live_status = indexer.get_indexing_status()
            
            # Обновляем основные поля из live_status если индексация идет
            if live_status.get("running", False):
                result["total"] = live_status.get("total", 0)
                result["processed"] = live_status.get("processed", 0)
                result["with_faces"] = live_status.get("with_faces", 0)
                result["faces_found"] = live_status.get("faces_found", 0)
                result["failed"] = live_status.get("failed", 0)
                result["current_batch"] = live_status.get("current_batch", 0)
                result["total_batches"] = live_status.get("total_batches", 0)
                result["speed_imgs_per_sec"] = live_status.get("speed_imgs_per_sec", 0.0)
                result["eta_seconds"] = live_status.get("eta_seconds", 0)
                result["eta_formatted"] = live_status.get("eta_formatted", "N/A")
                result["percentage"] = live_status.get("percentage", 0)
            
            result["db_stats"] = {
                "total_faces": live_status.get("total_faces_in_db", 0),
                "unassigned_faces": live_status.get("unassigned_faces", 0)
            }
        except Exception as e:
            result["db_stats_error"] = str(e)

    return result


@app.post("/faces/reindex/stop")
async def stop_face_reindex():
    """Остановить индексацию лиц. Текущий батч завершится, прогресс сохранён."""
    if not _face_reindex_state["running"]:
        raise HTTPException(status_code=409, detail="Face reindex is not running")
    try:
        indexer = _face_gpu_indexer or get_face_indexer()
        indexer.request_stop()
    except Exception:
        pass
    return {"status": "stopping", "message": "Will stop after current batch completes"}


@app.post("/photo/{image_id}/faces/reindex")
async def reindex_photo_faces(
    image_id: int,
    threshold: float = Query(0.6, ge=0.3, le=0.95, description="Порог авто-привязки лиц"),
    det_thresh: float = Query(0.45, ge=0.05, le=0.8, description="Порог детекции лиц (ниже = больше лиц)"),
    hd: bool = Query(False, description="HD детекция 1280px (лучше для маленьких/дальних лиц, медленнее)")
):
    """Переиндексировать лица на одном фото:
    1. Удаляет ВСЕ лица для этого фото из таблицы faces (назначенные и нет).
    2. Сбрасывает faces_indexed=0 для этого фото.
    3. Запускает детекцию лиц заново с указанным порогом det_thresh (и опционально 1280px).
    4. Запускает авто-привязку найденных лиц к известным персонам с порогом threshold.
    Синхронный — возвращает результат сразу.
    """
    if not HAS_FACE_DETECTOR:
        raise HTTPException(status_code=503, detail="Face detection не доступен")
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex, Face as FaceModel

    session = db_manager.get_session()
    try:
        photo = session.query(
            PhotoIndex.image_id, PhotoIndex.file_path, PhotoIndex.width, PhotoIndex.height,
            PhotoIndex.exif_data
        ).filter(PhotoIndex.image_id == image_id).first()
        if not photo:
            raise HTTPException(status_code=404, detail=f"Photo {image_id} not found")
        file_path = photo.file_path
        user_rotation = (photo.exif_data or {}).get("UserRotation", 0) if isinstance(photo.exif_data, dict) else 0

        # 1. Delete ALL existing faces for this photo (assigned + unassigned)
        deleted = session.query(FaceModel).filter(FaceModel.image_id == image_id).delete(synchronize_session=False)
        # 2. Reset faces_indexed flag
        session.execute(
            text("UPDATE photo_index SET faces_indexed = 0 WHERE image_id = :id"),
            {"id": image_id}
        )
        session.commit()
        logger.info(f"Photo {image_id}: deleted {deleted} faces, reset faces_indexed")
    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()

    # 3. Re-detect faces with custom detection threshold and optional HD resolution
    try:
        indexer = get_face_indexer()
        det_size = (1280, 1280) if hd else None

        # If user rotation is applied, pre-load the image with rotation so detection
        # sees the same orientation as the user (bboxes stored relative to rotated dims)
        image_data = None
        if user_rotation:
            import numpy as np
            pil_img = load_image_any_format(file_path, fast_mode=False)
            pil_img = _apply_user_rotation(pil_img, user_rotation)
            image_data = np.array(pil_img.convert("RGB"))

        new_face_ids = indexer.index_image(image_id, file_path, min_det_score=det_thresh, det_size=det_size, image_data=image_data)
        logger.info(f"Photo {image_id}: detected {len(new_face_ids)} faces with det_thresh={det_thresh}, hd={hd}")
    except Exception as e:
        logger.error(f"Face detection failed for photo {image_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Face detection failed: {e}")

    # 4. Auto-assign faces to known persons
    try:
        result = indexer.auto_assign_faces_for_photo(image_id, threshold)
    except Exception as e:
        logger.warning(f"Auto-assign failed for photo {image_id}: {e}")
        result = {"assigned": 0, "total_faces": len(new_face_ids), "faces": indexer.get_faces_for_photo(image_id)}

    session2 = db_manager.get_session()
    try:
        photo_dim = session2.query(PhotoIndex.width, PhotoIndex.height).filter(PhotoIndex.image_id == image_id).first()
        # DB stores post-rotation dimensions (get_image_dimensions handles EXIF)
        original_width = photo_dim.width if photo_dim else None
        original_height = photo_dim.height if photo_dim else None
    finally:
        session2.close()

    return {
        "image_id": image_id,
        "deleted_faces": deleted,
        "detected_faces": len(new_face_ids),
        "assigned": result["assigned"],
        "total_faces": result["total_faces"],
        "faces": result["faces"],
        "original_width": original_width,
        "original_height": original_height,
    }


@app.get("/photo/{image_id}/faces")
async def get_photo_faces(image_id: int):
    """Получить все лица на фотографии"""
    if not HAS_FACE_DETECTOR:
        raise HTTPException(status_code=503, detail="Face detection не доступен")

    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    try:
        from models.data_models import PhotoIndex

        indexer = get_face_indexer()
        faces = indexer.get_faces_for_photo(image_id)

        # Получить размер изображения из БД
        # bbox координаты сохранены относительно повернутого изображения (после EXIF rotation)
        # DB stores post-rotation dimensions (get_image_dimensions handles EXIF)
        session = db_manager.get_session()
        try:
            photo = session.query(PhotoIndex.width, PhotoIndex.height).filter(
                PhotoIndex.image_id == image_id
            ).first()
            original_width = photo.width if photo else None
            original_height = photo.height if photo else None
        finally:
            session.close()

        return {
            "image_id": image_id,
            "faces": faces,
            "count": len(faces),
            "original_width": original_width,
            "original_height": original_height
        }

    except Exception as e:
        logger.error(f"Ошибка получения лиц для фото {image_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/photo/{image_id}/faces/auto-assign")
async def auto_assign_photo_faces(
    image_id: int,
    fastapi_request: Request,
    threshold: float = Query(0.6, ge=0.3, le=0.95, description="Минимальное сходство для авто-привязки")
):
    """
    Авто-привязка лиц на фотографии к известным персонам.

    Для каждого неназначенного лица ищет похожие лица среди уже привязанных.
    Если найдено совпадение выше порога - автоматически привязывает.
    """
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR:
        raise HTTPException(status_code=503, detail="Face detection не доступен")

    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    try:
        from models.data_models import PhotoIndex

        indexer = get_face_indexer()
        result = indexer.auto_assign_faces_for_photo(image_id, threshold)

        # Get image size from DB — DB stores post-rotation dimensions
        session = db_manager.get_session()
        try:
            photo = session.query(PhotoIndex.width, PhotoIndex.height).filter(
                PhotoIndex.image_id == image_id
            ).first()
            original_width = photo.width if photo else None
            original_height = photo.height if photo else None
        finally:
            session.close()

        return {
            "image_id": image_id,
            "assigned": result["assigned"],
            "total_faces": result["total_faces"],
            "faces": result["faces"],
            "original_width": original_width,
            "original_height": original_height
        }

    except Exception as e:
        logger.error(f"Ошибка авто-привязки лиц для фото {image_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/faces/{face_id}/thumb")
def get_face_thumbnail(face_id: int):
    """Получить миниатюру лица (обрезка по bbox)"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import Face as FaceModel, PhotoIndex
    import io, os

    session = db_manager.get_session()
    try:
        face = session.query(FaceModel).filter(FaceModel.face_id == face_id).first()
        if not face:
            raise HTTPException(status_code=404, detail="Лицо не найдено")

        photo = session.query(
            PhotoIndex.file_path, PhotoIndex.width, PhotoIndex.height, PhotoIndex.exif_data
        ).filter(
            PhotoIndex.image_id == face.image_id
        ).first()
        if not photo:
            raise HTTPException(status_code=404, detail="Фото не найдено")

        file_path = photo.file_path
        exif = photo.exif_data if isinstance(photo.exif_data, dict) else {}
        photo_rotation = exif.get("UserRotation", 0) or 0

        # Load image and crop face
        # fast_mode may load embedded JPEG (smaller than original for RAW)
        img = load_image_any_format(file_path, fast_mode=True)
        if photo_rotation:
            img = _apply_user_rotation(img, photo_rotation)

        # Scale bbox to loaded image dimensions
        # bbox in DB is relative to post-EXIF-rotation full image size
        # DB already stores post-rotation dimensions (get_image_dimensions handles EXIF)
        # fast_mode may return smaller image for RAW (embedded JPEG) → need scaling
        ref_w = photo.width or img.width
        ref_h = photo.height or img.height
        # Rows indexed before get_image_dimensions() learned EXIF (Feb 5-8 and Mar 18-19 2026, ~3.4k JPEGs from
        # NAS_sorted / Google Photos) still hold the pre-rotation size, while the bbox is in the rotated frame the
        # detector saw - the crop then lands on an elbow, not the face. The loaded image went through the same
        # exif_transpose + UserRotation as detection, so when its orientation disagrees with the stored one the
        # stored pair is swapped. RAW is left out: its fast preview is an embedded JPEG and needs the scaling.
        # Do NOT run /admin/fix-dimensions for this: it swaps every EXIF-rotated photo, the correct HEICs too.
        if (os.path.splitext(file_path)[1].lower() not in RAW_EXTENSIONS
                and ref_w != ref_h and img.width != img.height
                and (ref_w > ref_h) != (img.width > img.height)):
            ref_w, ref_h = ref_h, ref_w
        scale_x = img.width / ref_w if ref_w else 1
        scale_y = img.height / ref_h if ref_h else 1

        bx1 = face.bbox_x1 * scale_x
        by1 = face.bbox_y1 * scale_y
        bx2 = face.bbox_x2 * scale_x
        by2 = face.bbox_y2 * scale_y

        # Add padding around face (20%)
        bbox_w = bx2 - bx1
        bbox_h = by2 - by1
        pad_x = bbox_w * 0.2
        pad_y = bbox_h * 0.2

        x1 = max(0, int(bx1 - pad_x))
        y1 = max(0, int(by1 - pad_y))
        x2 = min(img.width, int(bx2 + pad_x))
        y2 = min(img.height, int(by2 + pad_y))

        face_img = img.crop((x1, y1, x2, y2))
        face_img.thumbnail((160, 160), Image.Resampling.LANCZOS)

        if face_img.mode in ('RGBA', 'P'):
            face_img = face_img.convert('RGB')

        buffer = io.BytesIO()
        face_img.save(buffer, format='JPEG', quality=85)
        buffer.seek(0)

        return Response(
            content=buffer.read(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"}
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка создания миниатюры лица {face_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


# ==================== Face Search ====================


@app.post("/search/face")
def search_by_face(
    file: UploadFile = File(...),
    top_k: int = Query(10, ge=1, le=100),
    similarity_threshold: float = Query(0.5, ge=0, le=1)
):
    """
    Поиск фотографий по загруженному лицу.
    Загрузите фото с лицом - система найдет похожие лица в базе.
    """
    if not HAS_FACE_DETECTOR:
        raise HTTPException(status_code=503, detail="Face detection не доступен")

    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    try:
        import io
        import numpy as np

        # Прочитать загруженный файл
        contents = file.file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        image_array = np.array(image)

        # Получить face embedder
        indexer = get_face_indexer()
        indexer._ensure_embedder()

        # Детектировать лица на загруженном фото
        faces = indexer.face_embedder.detect_faces(image_array)

        if not faces:
            return {
                "results": [],
                "message": "Лицо не обнаружено на загруженном фото"
            }

        # Использовать первое (самое уверенное) лицо
        best_face = max(faces, key=lambda f: f.det_score)

        # Normalize embedding for search
        embedding = best_face.embedding
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        # Поиск похожих лиц
        results = indexer.search_by_face(
            embedding=embedding.tolist(),
            top_k=top_k,
            threshold=similarity_threshold
        )

        return {
            "results": results,
            "detected_faces": len(faces),
            "search_face": {
                "det_score": best_face.det_score,
                "age": best_face.age,
                "gender": best_face.gender
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка поиска по лицу: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search/face/by_id/{face_id}")
def search_by_face_id(
    face_id: int,
    top_k: int = Query(10, ge=1, le=100),
    similarity_threshold: float = Query(0.5, ge=0, le=1)
):
    """
    Найти фотографии с похожими лицами по ID известного лица.
    """
    if not HAS_FACE_DETECTOR:
        raise HTTPException(status_code=503, detail="Face detection не доступен")

    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    try:
        from models.data_models import Face

        session = db_manager.get_session()
        try:
            # Найти лицо по ID
            face = session.query(Face).filter(Face.face_id == face_id).first()
            if not face:
                raise HTTPException(status_code=404, detail="Лицо не найдено")

            embedding = list(face.face_embedding)

        finally:
            session.close()

        # Поиск похожих лиц
        indexer = get_face_indexer()
        results = indexer.search_by_face(
            embedding=embedding,
            top_k=top_k,
            threshold=similarity_threshold
        )

        # Исключить само искомое лицо из результатов
        results = [r for r in results if r["face_id"] != face_id]

        return {
            "results": results,
            "source_face_id": face_id
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка поиска по face_id {face_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Person Management ====================


class PersonCreateRequest(BaseModel):
    """Запрос на создание персоны"""
    name: str
    description: Optional[str] = None
    initial_face_id: Optional[int] = None


class PersonUpdateRequest(BaseModel):
    """Запрос на обновление персоны"""
    name: Optional[str] = None
    description: Optional[str] = None
    cover_face_id: Optional[int] = None
    birth_date: Optional[str] = None  # ISO format YYYY-MM-DD or empty string to clear
    death_date: Optional[str] = None  # ISO format YYYY-MM-DD or empty string to clear
    birth_date_approx: Optional[bool] = None
    death_date_approx: Optional[bool] = None


class PersonRelationRequest(BaseModel):
    """Запрос на создание связи между персонами"""
    person_id_from: int
    person_id_to: int
    relation_type: str  # 'parent' or 'spouse'


class FaceAssignRequest(BaseModel):
    """Запрос на привязку лица к персоне"""
    person_id: Optional[int] = None
    new_person_name: Optional[str] = None


@app.get("/persons")
async def list_persons(
    search: Optional[str] = Query(None, description="Поиск по имени"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0)
):
    """Получить список всех персон"""
    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        persons = person_service.list_persons(search=search, limit=limit, offset=offset)
        return {
            "persons": persons,
            "count": len(persons),
            "limit": limit,
            "offset": offset
        }

    except Exception as e:
        logger.error(f"Ошибка получения списка персон: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persons")
async def create_person(request: PersonCreateRequest, fastapi_request: Request):
    """Создать новую персону. Только для администраторов."""
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        person_id, is_new = person_service.create_person(
            name=request.name,
            description=request.description,
            initial_face_id=request.initial_face_id
        )

        return {
            "person_id": person_id,
            "name": request.name,
            "created_new_person": is_new,
            "message": "Персона создана" if is_new else f"Использована существующая персона '{request.name}'"
        }

    except Exception as e:
        logger.error(f"Ошибка создания персоны: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/persons/family-tree")
async def get_family_tree():
    """Получить все персоны и связи для визуализации родового дерева"""
    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")
    try:
        return person_service.get_family_tree()
    except Exception as e:
        logger.error(f"Ошибка получения дерева: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/persons/{person_id}")
async def get_person(person_id: int):
    """Получить информацию о персоне"""
    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        person = person_service.get_person(person_id)
        if not person:
            raise HTTPException(status_code=404, detail="Персона не найдена")

        return person

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка получения персоны {person_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/persons/{person_id}")
async def update_person(person_id: int, request: PersonUpdateRequest, fastapi_request: Request):
    """Обновить информацию о персоне. Только для администраторов."""
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        from datetime import date as date_type
        birth_date_val = None
        clear_birth_date = False
        if request.birth_date is not None:
            if request.birth_date == '':
                clear_birth_date = True
            else:
                birth_date_val = date_type.fromisoformat(request.birth_date)

        death_date_val = None
        clear_death_date = False
        if request.death_date is not None:
            if request.death_date == '':
                clear_death_date = True
            else:
                death_date_val = date_type.fromisoformat(request.death_date)

        success = person_service.update_person(
            person_id=person_id,
            name=request.name,
            description=request.description,
            cover_face_id=request.cover_face_id,
            birth_date=birth_date_val,
            clear_birth_date=clear_birth_date,
            death_date=death_date_val,
            clear_death_date=clear_death_date,
            birth_date_approx=request.birth_date_approx,
            death_date_approx=request.death_date_approx
        )

        if not success:
            raise HTTPException(status_code=404, detail="Персона не найдена")

        return {"status": "updated", "person_id": person_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка обновления персоны {person_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/persons/{person_id}")
async def delete_person(person_id: int, fastapi_request: Request):
    """Удалить персону (лица становятся неназначенными). Только для администраторов."""
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        success = person_service.delete_person(person_id)
        if not success:
            raise HTTPException(status_code=404, detail="Персона не найдена")

        return {"status": "deleted", "person_id": person_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка удаления персоны {person_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persons/{person_id}/merge/{target_person_id}")
async def merge_persons(person_id: int, target_person_id: int, fastapi_request: Request):
    """Объединить две персоны (перенести все лица в target). Только для администраторов."""
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    if person_id == target_person_id:
        raise HTTPException(status_code=400, detail="Нельзя объединить персону с самой собой")

    try:
        success = person_service.merge_persons(person_id, target_person_id)
        if not success:
            raise HTTPException(status_code=404, detail="Одна из персон не найдена")

        return {
            "status": "merged",
            "source_person_id": person_id,
            "target_person_id": target_person_id
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка объединения персон {person_id} -> {target_person_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/persons/{person_id}/faces")
async def get_person_faces(
    person_id: int,
    limit: int = Query(500, ge=1, le=5000),
):
    """Получить все лица, назначенные персоне (для выбора cover face)"""
    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")
    try:
        from models.data_models import Face, PhotoIndex
        session = db_manager.get_session()
        try:
            faces = session.query(
                Face.face_id, Face.image_id, Face.det_score, PhotoIndex.photo_date
            ).join(
                PhotoIndex, PhotoIndex.image_id == Face.image_id
            ).filter(
                Face.person_id == person_id
            ).order_by(PhotoIndex.photo_date.desc().nullslast(), Face.det_score.desc()).limit(limit).all()
            return {
                "faces": [
                    {"face_id": f[0], "image_id": f[1], "det_score": round(f[2], 3)}
                    for f in faces
                ],
                "total": len(faces)
            }
        finally:
            session.close()
    except Exception as e:
        logger.error(f"Ошибка получения лиц персоны {person_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/persons/{person_id}/photos")
async def get_person_photos(
    person_id: int,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0)
):
    """Получить все фотографии с этой персоной"""
    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        photos = person_service.get_photos_by_person(person_id, limit=limit, offset=offset)
        total = person_service.get_photo_count_by_person(person_id)

        return {
            "photos": photos,
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + limit < total
        }

    except Exception as e:
        logger.error(f"Ошибка получения фото персоны {person_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Person Relations ====================


@app.get("/persons/{person_id}/relations")
async def get_person_relations(person_id: int):
    """Получить все связи персоны"""
    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")
    try:
        return {"relations": person_service.get_relations(person_id)}
    except Exception as e:
        logger.error(f"Ошибка получения связей персоны {person_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persons/relations")
async def add_person_relation(request: PersonRelationRequest, fastapi_request: Request):
    """Добавить связь между персонами. Только для администраторов."""
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        result = person_service.add_relation(
            person_id_from=request.person_id_from,
            person_id_to=request.person_id_to,
            relation_type=request.relation_type
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Ошибка добавления связи: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/persons/relations/{relation_id}")
async def delete_person_relation(relation_id: int, fastapi_request: Request):
    """Удалить связь между персонами. Только для администраторов."""
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        success = person_service.delete_relation(relation_id)
        if not success:
            raise HTTPException(status_code=404, detail="Связь не найдена")
        return {"status": "deleted", "relation_id": relation_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка удаления связи {relation_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Face-Person Assignment ====================


@app.post("/faces/{face_id}/assign")
async def assign_face_to_person(face_id: int, request: FaceAssignRequest, fastapi_request: Request):
    """
    Привязать лицо к персоне.
    Можно указать существующий person_id или создать новую персону через new_person_name.
    Только для администраторов.
    """
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    if not request.person_id and not request.new_person_name:
        raise HTTPException(
            status_code=400,
            detail="Укажите person_id или new_person_name"
        )

    try:
        # Создать новую персону если нужно
        if request.new_person_name:
            person_id, is_new = person_service.create_person(
                name=request.new_person_name,
                initial_face_id=face_id
            )
            return {
                "status": "assigned",
                "face_id": face_id,
                "person_id": person_id,
                "person_name": request.new_person_name,
                "created_new_person": is_new,
                "message": "Создана новая персона" if is_new else f"Привязано к существующей персоне '{request.new_person_name}'"
            }

        # Привязать к существующей персоне
        success = person_service.assign_face_to_person(face_id, request.person_id)
        if not success:
            raise HTTPException(status_code=404, detail="Лицо или персона не найдены")

        return {
            "status": "assigned",
            "face_id": face_id,
            "person_id": request.person_id,
            "created_new_person": False
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка привязки лица {face_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/faces/{face_id}/assign")
async def unassign_face(face_id: int, fastapi_request: Request):
    """Отвязать лицо от персоны. Только для администраторов."""
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        success = person_service.unassign_face(face_id)
        if not success:
            raise HTTPException(status_code=404, detail="Лицо не найдено")

        return {"status": "unassigned", "face_id": face_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка отвязки лица {face_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persons/{person_id}/auto-assign")
async def auto_assign_faces_to_person(
    person_id: int,
    fastapi_request: Request,
    threshold: float = Query(0.6, ge=0.4, le=0.9, description="Порог сходства для авто-привязки")
):
    """
    Автоматически привязать неназначенные лица к персоне на основе сходства.
    Использует среднее значение эмбеддингов существующих лиц персоны.
    Только для администраторов.
    """
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        result = person_service.auto_assign_faces(person_id, threshold=threshold)

        return {
            "status": "ok",
            "person_id": person_id,
            "threshold": threshold,
            **result
        }

    except Exception as e:
        logger.error(f"Ошибка авто-привязки лиц к персоне {person_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persons/maintenance/recalculate-covers")
async def recalculate_person_covers(fastapi_request: Request):
    """
    Пересчитать cover_face_id для всех персон на основе лучшего det_score.

    Это административный метод для исправления cover_face_id, которые
    могли быть установлены на лица с низким качеством.
    """
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    try:
        result = person_service.recalculate_all_cover_faces()
        return {
            "status": "ok",
            **result
        }

    except Exception as e:
        logger.error(f"Ошибка пересчёта cover_faces: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Auto-Assign All Persons ====================

_auto_assign_all_state = {
    "running": False,
    "stop_requested": False,
    "total_persons": 0,
    "processed_persons": 0,
    "total_assigned": 0,
    "total_candidates": 0,
    "current_person": None,
    "error": None,
}


@app.post("/persons/auto-assign-all")
async def auto_assign_all_persons(
    background_tasks: BackgroundTasks,
    fastapi_request: Request,
    threshold: float = Query(0.5, ge=0.3, le=0.95, description="Порог сходства для авто-привязки")
):
    """
    Автоматически привязать неназначенные лица ко всем персонам в БД.
    Фоновая задача — итерирует по всем персонам и вызывает auto_assign_faces для каждой.
    Только для администраторов.
    """
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    if _auto_assign_all_state["running"]:
        raise HTTPException(status_code=409, detail="Auto-assign already running")

    def _run(thresh: float):
        try:
            _auto_assign_all_state["running"] = True
            _auto_assign_all_state["stop_requested"] = False
            _auto_assign_all_state["error"] = None
            _auto_assign_all_state["processed_persons"] = 0
            _auto_assign_all_state["total_assigned"] = 0
            _auto_assign_all_state["total_candidates"] = 0
            _auto_assign_all_state["current_person"] = None

            # Получить всех персон через сырой SQL (быстро, без лишних join)
            session = db_manager.get_session()
            try:
                rows = session.execute(
                    text("SELECT person_id, name FROM person ORDER BY person_id")
                ).fetchall()
                person_list = [(r[0], r[1]) for r in rows]
            finally:
                session.close()

            _auto_assign_all_state["total_persons"] = len(person_list)
            logger.info(f"Auto-assign all: {len(person_list)} персон, threshold={thresh}")

            for person_id, name in person_list:
                if _auto_assign_all_state["stop_requested"]:
                    logger.info("Auto-assign all: остановлен по запросу")
                    break

                _auto_assign_all_state["current_person"] = name
                try:
                    result = person_service.auto_assign_faces(person_id, threshold=thresh)
                    _auto_assign_all_state["total_assigned"] += result.get("assigned", 0)
                    _auto_assign_all_state["total_candidates"] += result.get("candidates", 0)
                except Exception as e:
                    logger.warning(f"Auto-assign failed для персоны {person_id} ({name}): {e}")

                _auto_assign_all_state["processed_persons"] += 1

            _auto_assign_all_state["current_person"] = None
            logger.info(
                f"Auto-assign all завершён: {_auto_assign_all_state['processed_persons']} персон, "
                f"назначено={_auto_assign_all_state['total_assigned']}, "
                f"кандидатов={_auto_assign_all_state['total_candidates']}"
            )

        except Exception as e:
            logger.error(f"Auto-assign all error: {e}", exc_info=True)
            _auto_assign_all_state["error"] = str(e)
        finally:
            _auto_assign_all_state["running"] = False

    background_tasks.add_task(_run, threshold)
    return {"status": "started", "message": "GET /persons/auto-assign-all/status for progress"}


@app.get("/persons/auto-assign-all/status")
async def auto_assign_all_status():
    """Статус фоновой авто-привязки лиц ко всем персонам."""
    state = dict(_auto_assign_all_state)
    total = state.get("total_persons", 0)
    processed = state.get("processed_persons", 0)
    state["percentage"] = round(processed / total * 100, 1) if total > 0 else 0
    return state


@app.post("/persons/auto-assign-all/stop")
async def stop_auto_assign_all(fastapi_request: Request):
    """Остановить авто-привязку лиц (текущий person завершится, остальные отменяются)."""
    if not getattr(fastapi_request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Только для администраторов")

    if not _auto_assign_all_state["running"]:
        raise HTTPException(status_code=409, detail="Auto-assign не запущен")
    _auto_assign_all_state["stop_requested"] = True
    return {"status": "stopping", "message": "Остановится после текущей персоны"}


# ==================== Combined Search (Person + CLIP) ====================


class PersonClipSearchRequest(BaseModel):
    """Запрос комбинированного поиска: персона + CLIP"""
    person_id: int
    query: str
    top_k: int = 20
    translate: bool = True
    model: Optional[str] = None


@app.post("/search/person-clip")
async def search_person_with_clip(request: PersonClipSearchRequest, fastapi_request: Request):
    """
    Комбинированный поиск: найти фотографии с конкретным человеком,
    соответствующие текстовому описанию.

    Пример: {"person_id": 5, "query": "в горах"} - найти фото Ольги в горах
    """
    query_text = await translate_query(request.query) if request.translate else request.query
    return await run_in_threadpool(_search_person_with_clip, request, query_text,
                                   getattr(fastapi_request.state, "is_admin", False))


def _search_person_with_clip(request: PersonClipSearchRequest, query_text: str, include_hidden: bool):
    if not HAS_FACE_DETECTOR or not person_service:
        raise HTTPException(status_code=503, detail="Person service не доступен")

    if not HAS_CLIP:
        raise HTTPException(status_code=503, detail="CLIP не доступен")

    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    try:
        from models.data_models import PhotoIndex, Face, CLIP_MODEL_COLUMNS
        from sqlalchemy import text

        # Получить embedder
        embedder = get_clip_embedder(request.model)

        translated = query_text if query_text != request.query else None

        # Получить CLIP эмбиддинг
        text_embedding = embedder.embed_text(query_text)
        if text_embedding is None:
            raise HTTPException(status_code=400, detail="Ошибка обработки текста")

        # Получить все image_ids с этой персоной
        session = db_manager.get_session()
        try:
            # Найти все фото с персоной
            person_image_ids = session.query(Face.image_id).filter(
                Face.person_id == request.person_id
            ).distinct().all()

            if not person_image_ids:
                return {
                    "results": [],
                    "message": "Фотографии с этой персоной не найдены",
                    "person_id": request.person_id,
                    "model": embedder.model_name
                }

            image_ids = [row[0] for row in person_image_ids]

            # Поиск по CLIP среди этих фото
            embedding_column = CLIP_MODEL_COLUMNS.get(embedder.model_name)
            embedding_str = '[' + ','.join(map(str, text_embedding.tolist())) + ']'

            # SQL с фильтром по image_ids
            image_ids_str = ','.join(map(str, image_ids))
            _set_ef_search(session, request.top_k)

            query = text(f"""
                SELECT
                    image_id,
                    file_path,
                    file_format,
                    photo_date,
                    1 - ({embedding_column} <=> '{embedding_str}'::vector) as similarity
                FROM photo_index
                WHERE {embedding_column} IS NOT NULL
                  AND image_id IN ({image_ids_str})
                  {_build_hidden_filter_sql(include_hidden)}
                ORDER BY {embedding_column} <=> '{embedding_str}'::vector
                LIMIT :top_k
            """)

            result = session.execute(query, {'top_k': request.top_k})

            results = []
            for row in result:
                results.append({
                    "image_id": row.image_id,
                    "file_path": row.file_path,
                    "file_format": row.file_format,
                    "photo_date": row.photo_date.isoformat() if row.photo_date else None,
                    "similarity": float(row.similarity)
                })

            # Получить имя персоны
            person = person_service.get_person(request.person_id)
            person_name = person["name"] if person else None

            return {
                "results": results,
                "person_id": request.person_id,
                "person_name": person_name,
                "translated_query": translated,
                "model": embedder.model_name,
                "photos_with_person": len(image_ids)
            }

        finally:
            session.close()

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка комбинированного поиска: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Face Stats ====================


@app.get("/faces/stats")
async def get_face_stats():
    """Получить статистику по лицам и персонам"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import Face, Person, PhotoIndex
    from sqlalchemy import func

    session = db_manager.get_session()
    try:
        total_faces = session.query(func.count(Face.face_id)).scalar() or 0
        assigned_faces = session.query(func.count(Face.face_id)).filter(
            Face.person_id != None
        ).scalar() or 0
        unassigned_faces = total_faces - assigned_faces

        total_persons = session.query(func.count(Person.person_id)).scalar() or 0

        # Фото с лицами
        photos_with_faces = session.query(func.count(func.distinct(Face.image_id))).scalar() or 0
        total_photos = session.query(func.count(PhotoIndex.image_id)).scalar() or 0

        return {
            "total_faces": total_faces,
            "assigned_faces": assigned_faces,
            "unassigned_faces": unassigned_faces,
            "total_persons": total_persons,
            "photos_with_faces": photos_with_faces,
            "total_photos": total_photos,
            "face_detection_percentage": round(100 * photos_with_faces / total_photos, 1) if total_photos > 0 else 0
        }
    finally:
        session.close()


# ==================== Albums API ====================


def _check_album_access(album: dict, request: Request, write: bool = False) -> None:
    """Проверяет право доступа к альбому. Бросает HTTPException если нет прав."""
    if not album:
        raise HTTPException(status_code=404, detail="Альбом не найден")
    user_id = getattr(request.state, "user_id", 1)
    is_admin = getattr(request.state, "is_admin", True)
    if write:
        if not is_admin and album.get("user_id") != user_id:
            raise HTTPException(status_code=403, detail="Нет прав на изменение этого альбома")
    else:
        # Чтение: свой альбом или публичный или admin
        if not is_admin and album.get("user_id") != user_id and not album.get("is_public"):
            raise HTTPException(status_code=403, detail="Нет доступа к этому альбому")


@app.get("/albums")
async def list_albums(
    request: Request,
    search: Optional[str] = Query(None),
    hidden: bool = Query(False, description="true = только скрытые альбомы"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0)
):
    """Список альбомов пользователя (без скрытых; hidden=true - только скрытые)"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    user_id = getattr(request.state, "user_id", 1)
    is_admin = getattr(request.state, "is_admin", True)
    # Admin видит все альбомы; обычный пользователь — только свои + публичные
    effective_user_id = None if is_admin else user_id

    albums = album_service.list_albums(
        user_id=effective_user_id, search=search, limit=limit, offset=offset, hidden=hidden,
        include_public=not hidden  # a user sees only own hidden albums, not the public ones the admin hid
    )
    return {"albums": albums, "count": len(albums), "limit": limit, "offset": offset,
            "hidden_count": album_service.count_hidden(effective_user_id)}


@app.post("/albums")
async def create_album(
    request_body: AlbumCreateRequest,
    request: Request,
):
    """Создать новый альбом"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    user_id = getattr(request.state, "user_id", 1)
    is_admin = getattr(request.state, "is_admin", True)
    # Обычный пользователь не может создавать публичные альбомы
    is_public = request_body.is_public if is_admin else False

    try:
        album_id = album_service.create_album(
            user_id=user_id,
            title=request_body.title,
            description=request_body.description,
            is_public=is_public
        )
        return {"album_id": album_id, "title": request_body.title, "message": "Альбом создан"}
    except Exception as e:
        logger.error(f"Ошибка создания альбома: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/albums/{album_id}")
async def get_album(album_id: int, request: Request):
    """Получить информацию об альбоме"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    album = album_service.get_album(album_id)
    _check_album_access(album, request, write=False)
    return album


@app.put("/albums/{album_id}")
async def update_album(album_id: int, request_body: AlbumUpdateRequest, request: Request):
    """Обновить альбом"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    album = album_service.get_album(album_id)
    _check_album_access(album, request, write=True)

    is_admin = getattr(request.state, "is_admin", True)
    # Не-admin не может сделать альбом публичным
    is_public = request_body.is_public if is_admin else False

    success = album_service.update_album(
        album_id=album_id,
        title=request_body.title,
        description=request_body.description,
        cover_image_id=request_body.cover_image_id,
        is_public=is_public,
        is_hidden=request_body.is_hidden
    )
    if not success:
        raise HTTPException(status_code=404, detail="Альбом не найден")
    return {"status": "updated", "album_id": album_id}


@app.delete("/albums/{album_id}")
async def delete_album(album_id: int, request: Request):
    """Удалить альбом"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    album = album_service.get_album(album_id)
    _check_album_access(album, request, write=True)

    success = album_service.delete_album(album_id)
    if not success:
        raise HTTPException(status_code=404, detail="Альбом не найден")
    return {"status": "deleted", "album_id": album_id}


@app.get("/albums/{album_id}/photos")
async def get_album_photos(
    album_id: int,
    request: Request,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0)
):
    """Получить фотографии в альбоме"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    # Check album exists and access
    album = album_service.get_album(album_id)
    _check_album_access(album, request, write=False)
    if not album:
        raise HTTPException(status_code=404, detail="Альбом не найден")

    # Публичные альбомы для не-администраторов — скрывать фото с системными тегами
    is_admin = getattr(request.state, "is_admin", True)
    apply_hidden = album.get("is_public", False) and not is_admin

    photos, total = album_service.get_album_photos(album_id, limit, offset, apply_hidden_filter=apply_hidden)
    return {
        "photos": photos,
        "total": total,
        "album_id": album_id,
        "album_title": album["title"],
        "limit": limit,
        "offset": offset
    }


@app.post("/albums/{album_id}/photos")
async def add_photos_to_album(album_id: int, request_body: AlbumAddPhotosRequest, request: Request):
    """Добавить фотографии в альбом"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    album = album_service.get_album(album_id)
    _check_album_access(album, request, write=True)

    try:
        result = album_service.add_photos(album_id, request_body.image_ids)
        return {"album_id": album_id, **result}
    except Exception as e:
        logger.error(f"Ошибка добавления фото в альбом: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/albums/{album_id}/photos")
async def remove_photos_from_album(album_id: int, request_body: AlbumRemovePhotosRequest, request: Request):
    """Удалить фотографии из альбома"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    album = album_service.get_album(album_id)
    _check_album_access(album, request, write=True)

    try:
        removed = album_service.remove_photos(album_id, request_body.image_ids)
        return {"album_id": album_id, "removed": removed}
    except Exception as e:
        logger.error(f"Ошибка удаления фото из альбома: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/albums/{album_id}/cover/{image_id}")
async def set_album_cover(album_id: int, image_id: int, request: Request):
    """Установить обложку альбома"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    album = album_service.get_album(album_id)
    _check_album_access(album, request, write=True)

    success = album_service.set_cover(album_id, image_id)
    if not success:
        raise HTTPException(status_code=404, detail="Альбом или фото не найдены")
    return {"status": "ok", "album_id": album_id, "cover_image_id": image_id}


@app.get("/photo/{image_id}/albums")
async def get_photo_albums(image_id: int):
    """Получить альбомы, содержащие данное фото"""
    if not album_service:
        raise HTTPException(status_code=503, detail="Album service не доступен")

    albums = album_service.get_photo_albums(image_id)
    return {"albums": albums, "image_id": image_id}


# ==================== Google Photos Export API ====================

# state → {user_id, album_id, return_url, created_at}. One-shot, short-lived.
# The OAuth callback identifies the user from here, NOT from the session cookie:
# a flow started on the LAN address finishes on the tunnel domain, where that
# cookie does not exist.
_google_oauth_states: dict = {}
_GOOGLE_STATE_TTL = 600  # seconds


def _cleanup_google_states():
    now = time.time()
    for key in [k for k, v in _google_oauth_states.items() if now - v["created_at"] > _GOOGLE_STATE_TTL]:
        _google_oauth_states.pop(key, None)


def _build_google_auth_url(user_id: int, album_id: Optional[int], return_url: str) -> str:
    """Create a one-shot state and return the Google consent URL."""
    _cleanup_google_states()
    state = secrets.token_urlsafe(32)
    _google_oauth_states[state] = {
        "user_id": user_id,
        "album_id": album_id,
        "return_url": return_url,
        "created_at": time.time(),
    }
    return google_photos_service.build_auth_url(state)


@app.get("/google/status")
async def google_status(request: Request):
    """Есть ли привязанный Google аккаунт у текущего пользователя"""
    if not google_photos_service:
        raise HTTPException(status_code=503, detail="Google export не доступен")
    user_id = getattr(request.state, "user_id", 1)
    status = google_photos_service.get_status(user_id)
    status["configured"] = google_photos_service.is_configured
    return status


@app.post("/google/disconnect")
async def google_disconnect(request: Request):
    """Отвязать Google аккаунт текущего пользователя"""
    if not google_photos_service:
        raise HTTPException(status_code=503, detail="Google export не доступен")
    user_id = getattr(request.state, "user_id", 1)
    google_photos_service.disconnect(user_id)
    return {"status": "ok"}


@app.get("/google/auth/callback")
async def google_auth_callback(request: Request, code: str = None, state: str = None, error: str = None):
    """OAuth callback. Публичный путь: личность берём из state, а не из сессии."""
    if not google_photos_service:
        raise HTTPException(status_code=503, detail="Google export не доступен")

    if error:
        return HTMLResponse(f"<h3>Google отказал в доступе: {error}</h3><p>Можно закрыть вкладку.</p>")

    _cleanup_google_states()
    entry = _google_oauth_states.pop(state, None) if state else None
    if not entry:
        return HTMLResponse(
            "<h3>Ссылка авторизации истекла</h3><p>Вернитесь в альбом и нажмите «Экспорт» ещё раз.</p>",
            status_code=400,
        )

    try:
        tokens = await run_in_threadpool(google_photos_service.exchange_code, code)
        await run_in_threadpool(
            google_photos_service.save_user_token,
            entry["user_id"], tokens["refresh_token"], tokens.get("email"),
        )
    except Exception as e:
        logger.error(f"Google OAuth callback failed: {e}", exc_info=True)
        return HTMLResponse(f"<h3>Не удалось привязать Google аккаунт</h3><pre>{e}</pre>", status_code=500)

    # Back to wherever the user started (may be a LAN address — Google never sees it)
    return_url = entry.get("return_url") or "/albums.html"
    sep = "&" if "?" in return_url else "?"
    return RedirectResponse(url=f"{return_url}{sep}google_connected=1", status_code=302)


@app.post("/albums/{album_id}/export/google")
async def export_album_to_google(
    album_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    return_url: str = Query("/albums.html", description="Куда вернуть пользователя после OAuth"),
):
    """Экспортировать альбом в Google Фото текущего пользователя.

    Если аккаунт не привязан — 409 с auth_url, фронт отправляет туда браузер.
    """
    if not google_photos_service or not album_service:
        raise HTTPException(status_code=503, detail="Google export не доступен")
    if not google_photos_service.is_configured:
        raise HTTPException(status_code=503, detail="Google OAuth не настроен (GOOGLE_CLIENT_ID/SECRET)")

    user_id = getattr(request.state, "user_id", 1)

    album = album_service.get_album(album_id)
    _check_album_access(album, request, write=False)

    state = google_photos_service.get_state(user_id)
    if state.get("running"):
        raise HTTPException(status_code=409, detail="Экспорт уже выполняется")

    # Нет токена → просим авторизацию (сюда же попадём, когда токен протух)
    if not google_photos_service.get_status(user_id).get("connected"):
        return JSONResponse(
            {
                "needs_auth": True,
                "auth_url": _build_google_auth_url(user_id, album_id, return_url),
                "message": "Требуется вход в Google",
            },
            status_code=409,
        )

    # Данные по фото сервис читает сам из photo_index.
    # Без доп. фильтров: что лежит в альбоме, то и уходит (включая скрытые тегами).
    total = google_photos_service.count_album_photos(album_id)
    if not total:
        raise HTTPException(status_code=400, detail="В альбоме нет фотографий для экспорта")

    # Состояние заводим синхронно: фоновая задача стартует уже после ответа,
    # и клиент, опросив статус сразу, иначе увидел бы running=false
    google_photos_service.begin_state(user_id, album_id, total)

    background_tasks.add_task(
        google_photos_service.export_album, user_id, album_id, album["title"]
    )

    return {"status": "started", "album_id": album_id, "total": total}


@app.get("/albums/{album_id}/export/google/status")
async def export_album_to_google_status(album_id: int, request: Request):
    """Прогресс экспорта текущего пользователя + ссылка на Google альбом"""
    if not google_photos_service:
        raise HTTPException(status_code=503, detail="Google export не доступен")

    user_id = getattr(request.state, "user_id", 1)
    state = dict(google_photos_service.get_state(user_id))
    mapping = google_photos_service.get_album_mapping(user_id, album_id)
    if mapping:
        state.setdefault("google_album_url", mapping.get("google_album_url"))
        state["last_export_at"] = mapping.get("last_export_at")

    # Экспорт упал из-за протухшего токена → сразу отдаём ссылку на переавторизацию
    if state.get("error") == "auth_required":
        state["needs_auth"] = True
        state["auth_url"] = _build_google_auth_url(user_id, album_id, "/albums.html")

    return state


@app.post("/albums/{album_id}/export/google/stop")
async def export_album_to_google_stop(album_id: int, request: Request):
    """Остановить экспорт (текущая пачка досылается)"""
    if not google_photos_service:
        raise HTTPException(status_code=503, detail="Google export не доступен")
    user_id = getattr(request.state, "user_id", 1)
    google_photos_service.request_stop(user_id)
    return {"status": "stopping"}


# ==================== Geo Assignment API ====================


class GeoAssignRequest(BaseModel):
    """Запрос на привязку координат к фото"""
    image_ids: Optional[List[int]] = None  # Конкретные ID фото
    folder: Optional[str] = None  # Или папка целиком (все фото без GPS)
    formats: Optional[List[str]] = None  # Фильтр по форматам (при привязке по папке)
    # Filters of the geo page: they narrow the folder, or stand alone (then at least one of
    # tag_ids / album_id / zero must be given). Ignored with image_ids.
    tag_ids: Optional[List[int]] = None  # the photo has ALL of them
    exclude_tag_ids: Optional[List[int]] = None  # the photo has NONE of them
    album_id: Optional[int] = None  # 0 = in no album
    zero: Optional[bool] = None  # True = only the 0,0 heap, False = only without any coordinates
    latitude: float
    longitude: float


def _parse_id_list(value: Optional[str]) -> List[int]:
    """'3,5' -> [3, 5]; 400 on anything else."""
    try:
        return [int(v) for v in (value or "").split(",") if v.strip()]
    except ValueError:
        raise HTTPException(status_code=400, detail="Ожидается список id через запятую")


def _geo_missing_conditions(folder: Optional[str] = None, formats: Optional[List[str]] = None,
                            tag_ids: Optional[List[int]] = None, exclude_tag_ids: Optional[List[int]] = None,
                            album_id: Optional[int] = None, zero: Optional[bool] = None) -> list:
    """Conditions for photos without GPS (NULL or 0) under the filters of the geo page.

    One place for the lists AND for /geo/assign: what is assigned must be exactly what is shown.
    """
    from models.data_models import PhotoIndex, PhotoTag, AlbumPhoto
    from sqlalchemy import or_, func, select

    conditions = [or_(
        PhotoIndex.latitude == None,  # noqa: E711
        PhotoIndex.longitude == None,  # noqa: E711
        PhotoIndex.latitude == 0,
        PhotoIndex.longitude == 0
    )]
    if zero is True:
        conditions += [PhotoIndex.latitude == 0, PhotoIndex.longitude == 0]
    elif zero is False:
        conditions.append(or_(PhotoIndex.latitude == None, PhotoIndex.longitude == None))  # noqa: E711

    if folder:
        # The folder itself, not its subfolders. autoescape: "_" of a folder name is no wildcard
        prefix = folder.replace("\\", "/").rstrip("/") + "/"
        conditions.append(PhotoIndex.file_path.startswith(prefix, autoescape=True))
        conditions.append(func.strpos(func.substr(PhotoIndex.file_path, len(prefix) + 1), "/") == 0)

    format_set = {f.strip().lower() for f in formats or [] if f.strip()}
    if format_set:
        if "jpg" in format_set:
            format_set.add("jpeg")
        if "heic" in format_set:
            format_set.add("heif")
        conditions.append(func.lower(PhotoIndex.file_format).in_(sorted(format_set)))

    for tag_id in tag_ids or []:
        conditions.append(PhotoIndex.image_id.in_(select(PhotoTag.image_id).where(PhotoTag.tag_id == tag_id)))
    if exclude_tag_ids:
        conditions.append(PhotoIndex.image_id.not_in(
            select(PhotoTag.image_id).where(PhotoTag.tag_id.in_(exclude_tag_ids))))

    if album_id == 0:
        conditions.append(PhotoIndex.image_id.not_in(select(AlbumPhoto.image_id)))
    elif album_id is not None:
        conditions.append(PhotoIndex.image_id.in_(
            select(AlbumPhoto.image_id).where(AlbumPhoto.album_id == album_id)))
    return conditions


@app.get("/geo/stats")
async def get_geo_stats():
    """Получить статистику по фото без GPS"""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex
    from sqlalchemy import or_

    session = db_manager.get_session()
    try:
        total = session.query(PhotoIndex).count()
        # Фото без GPS: latitude/longitude = NULL или = 0
        without_gps = session.query(PhotoIndex).filter(
            or_(
                PhotoIndex.latitude == None,
                PhotoIndex.longitude == None,
                PhotoIndex.latitude == 0,
                PhotoIndex.longitude == 0
            )
        ).count()
        with_gps = total - without_gps

        return {
            "total_photos": total,
            "with_gps": with_gps,
            "without_gps": without_gps,
            "gps_percentage": round(100 * with_gps / total, 1) if total > 0 else 0
        }
    finally:
        session.close()


@app.get("/geo/folders")
def get_folders_without_gps(
    formats: Optional[str] = Query(None, description="Фильтр по форматам (через запятую: jpg,heic,nef)"),
    tag_ids: Optional[str] = Query(None, description="Теги через запятую: у фото есть все"),
    exclude_tag_ids: Optional[str] = Query(None, description="Теги через запятую: у фото нет ни одного"),
    album_id: Optional[int] = Query(None, ge=0, description="Альбом; 0 = фото вне альбомов"),
    zero: Optional[bool] = Query(None, description="true = только 0,0; false = только без координат")
):
    """
    Получить список папок с фото без GPS.
    Возвращает только конечные папки (без вложенных).
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex

    conditions = _geo_missing_conditions(None, (formats or "").split(","), _parse_id_list(tag_ids),
                                         _parse_id_list(exclude_tag_ids), album_id, zero)
    session = db_manager.get_session()
    try:
        # Собрать уникальные папки и подсчитать файлы
        folder_counts = {}
        for (file_path,) in session.query(PhotoIndex.file_path).filter(*conditions):
            # Нормализуем путь (Windows/Linux)
            folder = os.path.dirname(file_path).replace("\\", "/")
            folder_counts[folder] = folder_counts.get(folder, 0) + 1

        # Сортировать по пути
        folders = [
            {"path": path, "count": count}
            for path, count in sorted(folder_counts.items())
        ]

        return {
            "folders": folders,
            "total_folders": len(folders),
            "total_photos": sum(f["count"] for f in folders)
        }
    finally:
        session.close()


@app.get("/geo/albums")
def get_albums_without_gps(
    formats: Optional[str] = Query(None, description="Фильтр по форматам (через запятую: jpg,heic,nef)"),
    tag_ids: Optional[str] = Query(None, description="Теги через запятую: у фото есть все"),
    exclude_tag_ids: Optional[str] = Query(None, description="Теги через запятую: у фото нет ни одного"),
    zero: Optional[bool] = Query(None, description="true = только 0,0; false = только без координат")
):
    """Альбомы, в которых есть фото без GPS, больше всего - первыми; плюс число таких фото вне альбомов."""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex, Album, AlbumPhoto
    from sqlalchemy import func

    args = ((formats or "").split(","), _parse_id_list(tag_ids), _parse_id_list(exclude_tag_ids))
    session = db_manager.get_session()
    try:
        count = func.count(PhotoIndex.image_id)
        rows = session.query(Album.album_id, Album.title, count).join(
            AlbumPhoto, AlbumPhoto.album_id == Album.album_id
        ).join(PhotoIndex, PhotoIndex.image_id == AlbumPhoto.image_id).filter(
            Album.is_hidden == False,  # noqa: E712
            *_geo_missing_conditions(None, *args, None, zero)
        ).group_by(Album.album_id, Album.title).order_by(count.desc(), Album.title).all()
        no_album = session.query(count).filter(*_geo_missing_conditions(None, *args, 0, zero)).scalar()
        return {
            "albums": [{"album_id": r[0], "title": r[1], "count": r[2]} for r in rows],
            "without_album": no_album
        }
    finally:
        session.close()


@app.get("/geo/photos")
def get_photos_without_gps(
    folder: Optional[str] = Query(None, description="Фильтр по папке"),
    formats: Optional[str] = Query(None, description="Фильтр по форматам (через запятую: jpg,heic,nef)"),
    tag_ids: Optional[str] = Query(None, description="Теги через запятую: у фото есть все"),
    exclude_tag_ids: Optional[str] = Query(None, description="Теги через запятую: у фото нет ни одного"),
    album_id: Optional[int] = Query(None, ge=0, description="Альбом; 0 = фото вне альбомов"),
    zero: Optional[bool] = Query(None, description="true = только 0,0; false = только без координат"),
    limit: int = Query(200, ge=1, le=1000, description="Максимальное количество фото"),
    offset: int = Query(0, ge=0, description="Смещение для пагинации")
):
    """
    Получить фото без GPS, опционально фильтруя по папке, формату, тегам и альбому.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex

    conditions = _geo_missing_conditions(folder, (formats or "").split(","), _parse_id_list(tag_ids),
                                         _parse_id_list(exclude_tag_ids), album_id, zero)
    session = db_manager.get_session()
    try:
        query = session.query(PhotoIndex.image_id, PhotoIndex.file_path, PhotoIndex.file_name, PhotoIndex.file_format,
                              PhotoIndex.file_size, PhotoIndex.photo_date).filter(*conditions)
        total = query.count()

        # image_id breaks ties: many photos share a date, the pages must not overlap
        photos = query.order_by(PhotoIndex.photo_date.asc().nullslast(), PhotoIndex.image_id
                                ).offset(offset).limit(limit).all()

        return {
            "photos": [{
                "image_id": photo.image_id,
                "file_path": photo.file_path,
                "file_name": photo.file_name,
                "file_format": photo.file_format,
                "file_size": photo.file_size,
                "photo_date": photo.photo_date.isoformat() if photo.photo_date else None
            } for photo in photos],
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + limit < total,
            "folder": folder
        }
    finally:
        session.close()


async def _geocode_place(query: str) -> Optional[dict]:
    """Geocode a place name via Nominatim (OSM) + Gemini fallback.

    Returns {"latitude": float, "longitude": float, "source": str, "display": str} or None.
    Used by /geo/geocode endpoint and AI assistant post-processing.
    """
    # --- Nominatim (OpenStreetMap) geocoding — precise for addresses ---
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            nom_resp = await client.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "json", "limit": 1, "accept-language": "ru"},
                headers={"User-Agent": "SmartPhotoIndexing/1.0"}
            )
            if nom_resp.status_code == 200:
                results = nom_resp.json()
                if results and len(results) > 0:
                    lat = round(float(results[0]["lat"]), 6)
                    lon = round(float(results[0]["lon"]), 6)
                    display = results[0].get("display_name", f"{lat}, {lon}")
                    if len(display) > 80:
                        display = display[:77] + "..."
                    return {"latitude": lat, "longitude": lon, "source": "nominatim", "display": display}
    except Exception as e:
        logger.warning(f"Nominatim geocoding failed for '{query}': {e}")

    # --- Claude AI fallback (for ambiguous/informal queries) ---
    if settings.ANTHROPIC_API_KEY:
        try:
            client = _get_anthropic_client()
            response = await client.messages.create(
                model=settings.ANTHROPIC_MODEL,
                max_tokens=1024,
                system=(
                    "You return GPS coordinates for a place. "
                    "Reply ONLY with JSON: {\"lat\": NUMBER, \"lon\": NUMBER, \"name\": \"SHORT DESCRIPTION\"} "
                    "and nothing else."
                ),
                messages=[{"role": "user", "content": f"GPS coordinates for: {query}"}],
                output_config={"effort": "low"},
            )
            raw = _claude_text(response)
            logger.info(f"Claude geocode raw response: {raw[:300]}")
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            start = raw.find("{")
            end = raw.rfind("}")
            if start >= 0 and end > start:
                parsed = json.loads(raw[start:end + 1])
                lat = parsed.get("lat") or parsed.get("latitude")
                lon = parsed.get("lon") or parsed.get("longitude")
                if lat is not None and lon is not None:
                    lat, lon = round(float(lat), 6), round(float(lon), 6)
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        display = parsed.get("name") or parsed.get("message") or f"{lat}, {lon}"
                        return {"latitude": lat, "longitude": lon, "source": "claude", "display": display}
        except Exception as e:
            logger.warning(f"Claude geocoding failed for '{query}': {e}")

    return None


async def _refine_bounds_with_geocode(actions: list) -> list:
    """Post-process AI actions: refine set_bounds with precise geocoding.

    If a set_bounds action has a geocode_query field, geocode it and recenter
    the bounding box on the precise coordinates (keeping the AI's bbox size).
    """
    for action in actions:
        if action.get("type") != "set_bounds" or "geocode_query" not in action:
            continue
        query = action["geocode_query"]
        result = await _geocode_place(query)
        if result:
            # Keep bbox size from AI, recenter on precise point
            old_center_lat = (action["min_lat"] + action["max_lat"]) / 2
            old_center_lon = (action["min_lon"] + action["max_lon"]) / 2
            half_lat = (action["max_lat"] - action["min_lat"]) / 2
            half_lon = (action["max_lon"] - action["min_lon"]) / 2

            new_lat = result["latitude"]
            new_lon = result["longitude"]

            action["min_lat"] = round(new_lat - half_lat, 6)
            action["max_lat"] = round(new_lat + half_lat, 6)
            action["min_lon"] = round(new_lon - half_lon, 6)
            action["max_lon"] = round(new_lon + half_lon, 6)

            logger.info(f"Geocode refined set_bounds for '{query}': "
                        f"center ({old_center_lat:.4f},{old_center_lon:.4f}) → "
                        f"({new_lat:.6f},{new_lon:.6f}) [source: {result['source']}]")
        else:
            logger.warning(f"Geocode failed for '{query}', using AI's approximate bounds")
        # Remove geocode_query from action (not needed by frontend)
        action.pop("geocode_query", None)
    return actions


class GeocodeRequest(BaseModel):
    """Запрос на геокодирование текстовой строки в координаты"""
    query: str  # Адрес, название места, DMS координаты и т.д.

@app.post("/geo/geocode")
async def geocode_location(request: GeocodeRequest):
    """
    Парсинг координат или геокодирование через Nominatim/Gemini.
    Поддерживает форматы:
    - Десятичные: 50.061947, 19.936856
    - DMS: 49°48'36.0"N 19°03'39.9"E
    - Google Maps URL (с координатами)
    - Текстовый адрес/место → Nominatim (OSM) → Gemini fallback
    """
    import re

    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Пустой запрос")

    # --- 1. Try decimal: "50.061947, 19.936856" or "50.061947 19.936856" ---
    decimal_match = re.match(
        r'^([+-]?\d+\.?\d*)\s*[,;\s]\s*([+-]?\d+\.?\d*)$', query
    )
    if decimal_match:
        lat = float(decimal_match.group(1))
        lon = float(decimal_match.group(2))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return {"latitude": lat, "longitude": lon, "source": "decimal", "display": f"{lat}, {lon}"}

    # --- 2. Try DMS: 49°48'36.0"N 19°03'39.9"E ---
    def parse_dms(s):
        """Parse DMS string to decimal degrees."""
        pattern = r"""(\d+)\s*[°]\s*(\d+)\s*[′']\s*([\d.]+)\s*[″"]\s*([NSns])"""
        pattern2 = r"""(\d+)\s*[°]\s*(\d+)\s*[′']\s*([\d.]+)\s*[″"]\s*([EWew])"""
        lat_m = re.search(pattern, s)
        lon_m = re.search(pattern2, s)
        if lat_m and lon_m:
            lat = int(lat_m.group(1)) + int(lat_m.group(2)) / 60 + float(lat_m.group(3)) / 3600
            if lat_m.group(4).upper() == 'S':
                lat = -lat
            lon = int(lon_m.group(1)) + int(lon_m.group(2)) / 60 + float(lon_m.group(3)) / 3600
            if lon_m.group(4).upper() == 'W':
                lon = -lon
            return lat, lon
        return None

    dms_result = parse_dms(query)
    if dms_result:
        lat, lon = dms_result
        return {"latitude": round(lat, 6), "longitude": round(lon, 6), "source": "dms", "display": f"{round(lat, 6)}, {round(lon, 6)}"}

    # --- 3. Try to extract coords from Google Maps URL ---
    url_match = re.search(r'@([+-]?\d+\.\d+),([+-]?\d+\.\d+)', query)
    if url_match:
        lat = float(url_match.group(1))
        lon = float(url_match.group(2))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return {"latitude": lat, "longitude": lon, "source": "url", "display": f"{lat}, {lon}"}

    # --- 4+5. Nominatim + Gemini fallback (reuse shared helper) ---
    result = await _geocode_place(query)
    if result:
        return result

    raise HTTPException(status_code=422, detail=f"Не удалось определить координаты для: {query}")


@app.post("/geo/assign")
def assign_geo_coordinates(request: GeoAssignRequest):
    """
    Привязать GPS координаты к выбранным фото.
    Можно указать:
    - image_ids: конкретные ID фото
    - folder: путь к папке (обновит все фото без GPS в этой папке)
    - tag_ids / album_id / zero: фото без GPS под фильтром, во всех папках или вместе с folder
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    # exclude_tag_ids or formats alone would mean nearly the whole library: not enough to assign by.
    # An empty image_ids list is a mistake of the caller, never "everything under the filter".
    by_filter = request.image_ids is None and (
        request.folder or request.tag_ids or request.album_id is not None or request.zero is not None)
    if not request.image_ids and not by_filter:
        raise HTTPException(status_code=400, detail="Укажите image_ids, folder, tag_ids, album_id или zero")

    from models.data_models import PhotoIndex

    session = db_manager.get_session()
    try:
        if request.image_ids:
            # Привязка по конкретным ID
            updated = session.query(PhotoIndex).filter(
                PhotoIndex.image_id.in_(request.image_ids)
            ).update(
                {
                    PhotoIndex.latitude: request.latitude,
                    PhotoIndex.longitude: request.longitude
                },
                synchronize_session=False
            )
        else:
            # Привязка по папке и фильтрам - все фото без GPS, которые показывает страница
            query = session.query(PhotoIndex).filter(*_geo_missing_conditions(
                request.folder, request.formats, request.tag_ids, request.exclude_tag_ids,
                request.album_id, request.zero))

            updated = query.update(
                {
                    PhotoIndex.latitude: request.latitude,
                    PhotoIndex.longitude: request.longitude
                },
                synchronize_session=False
            )

        session.commit()

        logger.info(f"Assigned GPS ({request.latitude}, {request.longitude}) to {updated} photos")

        return {
            "success": True,
            "updated": updated,
            "latitude": request.latitude,
            "longitude": request.longitude
        }
    except Exception as e:
        session.rollback()
        logger.error(f"Error assigning GPS: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


# ==================== Static Files (Web UI) ====================

# Путь к статическим файлам
static_path = Path(__file__).parent / "static"

# ==================== Admin: Index All Queue ====================

_index_all_state = {
    "running": False,
    "stop_requested": False,
    "current_task": None,       # "clip:SigLIP", "faces", "phash", "cache_warm"
    "queue": [],                # remaining tasks
    "completed": [],            # done tasks
    "failed": [],               # tasks that ended with an error: {"task", "error"}
    "started_at": None,
    "finished_at": None,
    "error": None,
}


def _run_index_all(models: List[str], include_faces: bool, include_phash: bool,
                    include_cache_warm: bool = False, cache_warm_heavy_only: bool = True):
    """Последовательное выполнение всех задач индексации"""
    global _index_all_state

    # Строим очередь задач
    queue = []
    for model in models:
        queue.append(f"clip:{model}")
    if include_faces:
        queue.append("faces")
    if include_phash:
        queue.append("phash")
    if include_cache_warm:
        queue.append("cache_warm")

    _index_all_state.update({
        "running": True,
        "stop_requested": False,
        "current_task": None,
        "queue": list(queue),
        "completed": [],
        "failed": [],
        "started_at": datetime.datetime.now().isoformat(),
        "finished_at": None,
        "error": None,
    })

    # Запоминаем загруженные модели ДО индексации — восстановим после всей очереди
    _previously_loaded = list(clip_embedders.keys())

    # Если очередь содержит CLIP задачи — сканируем файловую систему ОДИН РАЗ
    # и передаём готовый список каждой модели. Так избегаем N медленных сканирований
    # при N моделях в очереди.
    clip_tasks = [t for t in queue if t.startswith("clip:")]
    discovered_files: Optional[List[str]] = None
    if clip_tasks:
        try:
            from services.indexer import IndexingService as _IS
            _tmp = _IS(clip_embedder=clip_embedder or next(iter(clip_embedders.values()), None))
            logger.info("Index All: сканирование файловой системы (один раз)...")
            discovered_files = _tmp.fast_scan_files(settings.PHOTO_STORAGE_PATH)
            logger.info(f"Index All: обнаружено {len(discovered_files)} файлов на диске")
        except Exception as _e:
            logger.warning(f"Index All: сканирование не удалось, продолжаю без списка файлов: {_e}")
            discovered_files = None

    try:
        for task in list(queue):
            if _index_all_state["stop_requested"]:
                logger.info("Index All stopped by user")
                break

            _index_all_state["current_task"] = task
            if task in _index_all_state["queue"]:
                _index_all_state["queue"].remove(task)

            logger.info(f"Index All: starting task '{task}'")

            error = None
            try:
                if task.startswith("clip:"):
                    model_name = task.split(":", 1)[1]
                    # skip_reload=True — не перезагружать модели между задачами очереди
                    _run_reindex(model_name, file_list=discovered_files, skip_reload=True)
                    error = _reindex_state["error"]     # it reports there, it does not raise
                elif task == "faces":
                    _run_face_reindex(skip_indexed=True, batch_size=8)
                    error = _face_reindex_state["error"]
                elif task == "phash":
                    # pHash - вызываем синхронно
                    from services.phash_service import PHashService
                    _phash_reindex_state["running"] = True
                    _phash_reindex_state["stop_requested"] = False
                    _phash_reindex_state["error"] = None
                    _phash_reindex_state["computed"] = 0
                    _phash_reindex_state["failed"] = 0

                    def on_progress(computed, failed, total, speed, eta):
                        _phash_reindex_state["computed"] = computed
                        _phash_reindex_state["failed"] = failed
                        _phash_reindex_state["total"] = total
                        _phash_reindex_state["speed"] = round(speed, 1)
                        _phash_reindex_state["eta_seconds"] = int(eta)

                    try:
                        result = PHashService(db_manager.get_session).reindex(
                            batch_size=500,
                            progress_callback=on_progress,
                            stop_flag=lambda: _index_all_state["stop_requested"] or _phash_reindex_state["stop_requested"]
                        )
                        _phash_reindex_state["total"] = result.get("total", 0)
                        _phash_reindex_state["computed"] = result.get("computed", 0)
                    except Exception as e:
                        _phash_reindex_state["error"] = str(e)
                        raise
                    finally:
                        # left True, it blocked every later run until a restart
                        _phash_reindex_state["running"] = False
                elif task == "cache_warm":
                    # Cache warm - вызываем синхронно
                    from models.data_models import PhotoIndex
                    with db_manager.get_session() as session:
                        query = session.query(PhotoIndex.image_id, PhotoIndex.file_path)
                        if cache_warm_heavy_only:
                            query = query.filter(PhotoIndex.file_format.in_(list(HEAVY_FORMATS)))
                        photos = query.order_by(PhotoIndex.image_id).all()
                    if photos:
                        photo_list = [(p.image_id, p.file_path) for p in photos]
                        _cache_warm_state["heavy_only"] = cache_warm_heavy_only
                        _run_cache_warm(photo_list, [200, 400])
                    else:
                        logger.info("Cache warm: no photos to process")
            except Exception as e:
                logger.error(f"Index All: task '{task}' failed: {e}", exc_info=True)
                error = str(e) or type(e).__name__
                # Продолжаем со следующей задачей, не прерываем очередь

            if error:
                _index_all_state["failed"].append({"task": task, "error": str(error)[:300]})
            else:
                _index_all_state["completed"].append(task)

    except Exception as e:
        _index_all_state["error"] = str(e)
        logger.error(f"Index All error: {e}", exc_info=True)
    finally:
        _index_all_state["running"] = False
        _index_all_state["current_task"] = None
        _index_all_state["finished_at"] = datetime.datetime.now().isoformat()

        # Перезагружаем все модели, которые были загружены до индексации
        _reload_clip_models(_previously_loaded)
        logger.info(f"Index All завершена, модели восстановлены: {list(clip_embedders.keys())}")


class IndexAllRequest(BaseModel):
    """Запрос на запуск очереди задач"""
    models: List[str] = ["Mistral"]
    include_faces: bool = True
    include_phash: bool = True
    include_cache_warm: bool = False
    cache_warm_heavy_only: bool = True


@app.post("/admin/index-all")
async def index_all(request: IndexAllRequest, background_tasks: BackgroundTasks):
    """Запустить очередь задач: CLIP модели -> Лица -> pHash -> Кэш"""
    if _index_all_state["running"]:
        raise HTTPException(status_code=409, detail="Queue already running")
    if _reindex_state["running"] or _face_reindex_state["running"] or _phash_reindex_state["running"]:
        raise HTTPException(status_code=409, detail="Another indexing task is already running")
    if _cache_warm_state["running"]:
        raise HTTPException(status_code=409, detail="Cache warm is already running")

    # Валидация моделей
    from models.data_models import CLIP_MODEL_COLUMNS
    for m in request.models:
        if m not in CLIP_MODEL_COLUMNS:
            raise HTTPException(status_code=400, detail=f"Unknown model: {m}. Available: {list(CLIP_MODEL_COLUMNS.keys())}")

    background_tasks.add_task(
        _run_index_all, request.models, request.include_faces,
        request.include_phash, request.include_cache_warm, request.cache_warm_heavy_only
    )

    # Формируем очередь для ответа
    queue = [f"clip:{m}" for m in request.models]
    if request.include_faces:
        queue.append("faces")
    if request.include_phash:
        queue.append("phash")
    if request.include_cache_warm:
        queue.append("cache_warm")

    return {
        "status": "started",
        "queue": queue,
        "message": "Queue started. Check progress: GET /admin/index-all/status"
    }


@app.get("/admin/index-all/status")
async def index_all_status():
    """Статус очереди индексации Index All"""
    result = dict(_index_all_state)

    # Включаем прогресс текущей подзадачи
    current = _index_all_state.get("current_task")
    if current:
        if current.startswith("clip:"):
            sub = dict(_reindex_state)
            if _reindex_state["running"] and active_indexing_service:
                try:
                    live = active_indexing_service.get_progress()
                    sub.update({
                        "total_files": live.get("total_files", sub["total_files"]),
                        "processed_files": live.get("processed_files", sub["processed_files"]),
                        "speed_imgs_per_sec": live.get("speed_imgs_per_sec", sub["speed_imgs_per_sec"]),
                        "eta_seconds": live.get("eta_seconds", sub["eta_seconds"]),
                    })
                except Exception:
                    pass
            if sub.get("total_files", 0) > 0:
                sub["percentage"] = round((sub["processed_files"] / sub["total_files"]) * 100, 1)
            result["sub_progress"] = sub
        elif current == "faces":
            sub = dict(_face_reindex_state)
            if _face_reindex_state["running"]:
                try:
                    indexer = _face_gpu_indexer or get_face_indexer()
                    live = indexer.get_indexing_status()
                    if live.get("running"):
                        sub.update({k: live[k] for k in live if k in sub})
                        sub["percentage"] = live.get("percentage", 0)
                except Exception:
                    pass
            result["sub_progress"] = sub
        elif current == "phash":
            result["sub_progress"] = dict(_phash_reindex_state)
        elif current == "cache_warm":
            sub = dict(_cache_warm_state)
            if sub["total"] > 0:
                sub["percentage"] = round(sub["processed"] / sub["total"] * 100, 1)
            else:
                sub["percentage"] = 0
            result["sub_progress"] = sub

    return result


@app.post("/admin/index-all/stop")
async def stop_index_all():
    """Остановить очередь Index All. Текущая задача завершится, остальные отменяются."""
    if not _index_all_state["running"]:
        raise HTTPException(status_code=409, detail="Index All is not running")

    _index_all_state["stop_requested"] = True

    # Останавливаем текущую подзадачу
    current = _index_all_state.get("current_task")
    if current:
        if current.startswith("clip:") and active_indexing_service:
            active_indexing_service.request_stop()
        elif current == "faces":
            try:
                indexer = _face_gpu_indexer or get_face_indexer()
                indexer.request_stop()
            except Exception:
                pass
        elif current == "phash":
            _phash_reindex_state["stop_requested"] = True
        elif current == "cache_warm":
            _cache_warm_state["stop_requested"] = True

    return {"status": "stopping", "message": "Queue will stop after current task completes"}



# ==================== GPU Stats ====================

@app.get("/admin/gpu/stats")
async def get_gpu_stats():
    """Статистика GPU памяти: всего, занято, свободно, список загруженных моделей с памятью."""
    import subprocess

    result: dict = {
        "cuda_available": False,
        "device_name": None,
        "total_memory_gb": None,
        "used_memory_gb": None,
        "free_memory_gb": None,
        "utilization_pct": None,
        "temperature_c": None,
        "pytorch_allocated_gb": None,
        "pytorch_reserved_gb": None,
        "models": [],
        "face_model": None,
    }

    # PyTorch CUDA info
    try:
        import torch
        if torch.cuda.is_available():
            result["cuda_available"] = True
            result["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            result["total_memory_gb"] = round(props.total_memory / 1024**3, 2)
            result["pytorch_allocated_gb"] = round(torch.cuda.memory_allocated(0) / 1024**3, 2)
            result["pytorch_reserved_gb"] = round(torch.cuda.memory_reserved(0) / 1024**3, 2)
    except Exception:
        pass

    # nvidia-smi for used/free/utilization/temperature
    try:
        smi_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            timeout=5, stderr=subprocess.DEVNULL
        ).decode().strip()
        parts = [p.strip() for p in smi_out.split(",")]
        if len(parts) >= 4:
            result["used_memory_gb"] = round(int(parts[0]) / 1024, 2)
            result["free_memory_gb"] = round(int(parts[1]) / 1024, 2)
            result["utilization_pct"] = int(parts[2])
            result["temperature_c"] = int(parts[3])
    except Exception:
        # Fallback: estimate from PyTorch if nvidia-smi unavailable
        if result["total_memory_gb"] and result["pytorch_allocated_gb"]:
            result["used_memory_gb"] = result["pytorch_allocated_gb"]
            result["free_memory_gb"] = round(result["total_memory_gb"] - result["pytorch_allocated_gb"], 2)

    # Loaded CLIP models with per-model memory
    for model_name, embedder in clip_embedders.items():
        result["models"].append({
            "name": model_name,
            "device": embedder.device,
            "embedding_dim": embedder.embedding_dim,
            "gpu_memory_gb": embedder.gpu_memory_gb,
        })

    # InsightFace model (if loaded)
    if face_embedder is not None:
        result["face_model"] = {
            "name": "InsightFace buffalo_l",
            "loaded": True,
        }

    return result


# ==================== Model Load / Unload Management ====================

@app.get("/admin/models/status")
async def get_models_status():
    """Статус загрузки всех CLIP моделей: loaded/unloaded, память GPU, устройство."""
    from models.data_models import CLIP_MODEL_COLUMNS, CLIP_MODEL_DIMS
    models = []
    for model_name in CLIP_MODEL_COLUMNS:
        embedder = clip_embedders.get(model_name)
        models.append({
            "name": model_name,
            "loaded": embedder is not None,
            "is_default": model_name == settings.CLIP_MODEL,
            "embedding_dim": CLIP_MODEL_DIMS.get(model_name),
            "gpu_memory_gb": embedder.gpu_memory_gb if embedder else None,
            "device": embedder.device if embedder else None,
        })
    return {"models": models}


class ModelActionRequest(BaseModel):
    model: str


@app.post("/admin/models/warm")
async def warm_model(request: ModelActionRequest):
    """Загрузить CLIP модель в память GPU (если ещё не загружена)."""
    global clip_embedder, clip_embedders
    from models.data_models import CLIP_MODEL_COLUMNS
    if request.model not in CLIP_MODEL_COLUMNS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {request.model}")
    if request.model in clip_embedders:
        return {"status": "already_loaded", "model": request.model}
    try:
        embedder = CLIPEmbedder(request.model, settings.SEARCH_DEVICE)
        clip_embedders[request.model] = embedder
        # Restore default reference if this is the default model
        if request.model == settings.CLIP_MODEL:
            clip_embedder = embedder
        return {"status": "loaded", "model": request.model, "gpu_memory_gb": embedder.gpu_memory_gb}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/admin/models/unload")
async def unload_model(request: ModelActionRequest):
    """Выгрузить CLIP модель из памяти GPU."""
    from models.data_models import CLIP_MODEL_COLUMNS
    if request.model not in CLIP_MODEL_COLUMNS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {request.model}")
    unloaded = _unload_clip_model(request.model)
    return {"status": "unloaded" if unloaded else "not_loaded", "model": request.model}


# ==================== Failed Files Management ====================

@app.get("/admin/failed-files")
async def get_failed_files(limit: int = Query(500, ge=1, le=5000)):
    """Список файлов с ошибкой индексации (index_failed=True)."""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    from models.data_models import PhotoIndex

    session = db_manager.get_session()
    try:
        rows = session.query(
            PhotoIndex.image_id, PhotoIndex.file_path, PhotoIndex.fail_reason
        ).filter(PhotoIndex.index_failed == True).order_by(PhotoIndex.file_path).limit(limit).all()

        total = session.query(PhotoIndex).filter(PhotoIndex.index_failed == True).count()

        return {
            "total": total,
            "returned": len(rows),
            "files": [
                {"image_id": r.image_id, "file_path": r.file_path, "fail_reason": r.fail_reason}
                for r in rows
            ]
        }
    finally:
        session.close()


@app.post("/admin/failed-files/reset")
async def reset_failed_files(image_ids: Optional[List[int]] = None):
    """Сбросить флаг index_failed (все или указанные image_ids) — позволяет переиндексировать."""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    from models.data_models import PhotoIndex

    session = db_manager.get_session()
    try:
        q = session.query(PhotoIndex).filter(PhotoIndex.index_failed == True)
        if image_ids:
            q = q.filter(PhotoIndex.image_id.in_(image_ids))
        count = q.count()
        q.update({"index_failed": False, "fail_reason": None}, synchronize_session=False)
        session.commit()
        return {"status": "ok", "reset": count}
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.post("/admin/failed-files/repair")
def repair_failed_files():
    """
    Диагностика и восстановление битых файлов.
    Пытается открыть каждый failed файл с LOAD_TRUNCATED_IMAGES=True.
    Файлы которые читаются — сбрасывает index_failed для переиндексации.
    Возвращает статистику: repaired (можно переиндексировать), still_broken, missing, total.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    import os
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass

    from models.data_models import PhotoIndex

    session = db_manager.get_session()
    try:
        rows = session.query(PhotoIndex).filter(PhotoIndex.index_failed == True).all()
        total = len(rows)
        repaired = 0
        still_broken = 0
        missing = 0
        repaired_files = []
        broken_files = []

        for photo in rows:
            if not os.path.exists(photo.file_path):
                missing += 1
                continue

            ext = os.path.splitext(photo.file_path)[1].lower()
            can_read = False
            error_msg = None

            try:
                if ext in ('.nef', '.cr2', '.arw', '.dng', '.raf', '.orf', '.rw2'):
                    import rawpy
                    with rawpy.imread(photo.file_path) as raw:
                        raw.postprocess(use_camera_wb=True)
                    can_read = True
                else:
                    img = Image.open(photo.file_path)
                    img.load()
                    img.close()
                    can_read = True
            except Exception as e:
                error_msg = f"{type(e).__name__}: {e}"

            if can_read:
                photo.index_failed = False
                photo.fail_reason = None
                repaired += 1
                repaired_files.append(os.path.basename(photo.file_path))
            else:
                photo.fail_reason = error_msg[:512] if error_msg else photo.fail_reason
                still_broken += 1
                broken_files.append({
                    "file": os.path.basename(photo.file_path),
                    "reason": error_msg or "unknown"
                })

        session.commit()
        logger.info(f"Repair failed files: {repaired} repaired, {still_broken} still broken, {missing} missing (total {total})")
        return {
            "total": total,
            "repaired": repaired,
            "still_broken": still_broken,
            "missing": missing,
            "broken_details": broken_files[:50],
        }
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.post("/admin/fix-dimensions")
def fix_exif_dimensions():
    """
    Fix DB dimensions for photos with EXIF orientation 90°/270°.
    DB may store pre-EXIF-rotation dimensions (raw pixel order).
    This finds mismatched records and swaps width/height.
    Returns count of fixed records.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    from models.data_models import PhotoIndex

    session = db_manager.get_session()
    try:
        # Find photos where EXIF orientation contains 90° or 270° rotation
        # and width/height look like they need swapping
        # (portrait photos stored as landscape or vice versa)
        photos = session.query(
            PhotoIndex.image_id, PhotoIndex.width, PhotoIndex.height, PhotoIndex.exif_data, PhotoIndex.file_format
        ).filter(
            PhotoIndex.width.isnot(None),
            PhotoIndex.height.isnot(None),
        ).yield_per(5000).all()

        fixed = 0
        for photo in photos:
            exif = photo.exif_data if isinstance(photo.exif_data, dict) else {}
            corrected_w, corrected_h = _fix_dimensions_for_exif(photo.width, photo.height, exif, file_format=photo.file_format)
            if corrected_w != photo.width or corrected_h != photo.height:
                session.execute(
                    text("UPDATE photo_index SET width = :w, height = :h WHERE image_id = :id"),
                    {"w": corrected_w, "h": corrected_h, "id": photo.image_id}
                )
                fixed += 1

        session.commit()
        logger.info(f"Fixed EXIF dimensions for {fixed} photos")
        return {"status": "ok", "fixed": fixed}
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


# ==================== CLIP Tag Assignment ====================

class ClipTagAssignRequest(BaseModel):
    query: str
    tag_id: int
    model: str = "multi"  # "multi" for RRF, or specific model name
    formats: Optional[List[str]] = None
    top_k: int = 500
    threshold: float = 0.0  # 0 = adaptive (default), >0 = explicit minimum similarity
    exclude_with_faces: bool = False  # Exclude photos that have detected faces
    dry_run: bool = False  # True = preview only (count), False = actually assign


@app.post("/admin/clip-tag-assign")
async def clip_tag_assign(req: ClipTagAssignRequest, request: Request):
    """
    Search photos by CLIP prompt and assign a tag to matches that have NO tags.
    Admin-only endpoint.

    - model="multi" → multi-model RRF search
    - model="SigLIP" etc → single-model search
    - Only photos with zero tags are affected
    - dry_run=True → returns count without assigning
    """
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin only")
    if not db_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    from sqlalchemy import text as sa_text

    # 1. Get matching image IDs via CLIP search
    if req.model == "multi":
        image_ids, _, _, _ = clip_search_image_ids(
            clip_query=req.query,
            top_k=req.top_k,
            threshold=req.threshold if req.threshold > 0 else 0.01,
            formats=req.formats,
            include_hidden=True,
            relative_cutoff=0.0 if req.threshold > 0 else 0.65,
            # Auto-tagging writes data on every match: keep the absolute floors here
            noise_floors=True,
            min_confidence=0.0,
        )
    else:
        # Ensure the specific model is loaded
        try:
            emb = get_clip_embedder(req.model)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Model '{req.model}' not available: {e}")

        from models.data_models import CLIP_MODEL_COLUMNS
        column_name = CLIP_MODEL_COLUMNS.get(req.model)
        if not column_name:
            raise HTTPException(status_code=400, detail=f"Unknown model: {req.model}")

        text_embedding = emb.embed_text(req.query)
        if text_embedding is None:
            raise HTTPException(status_code=400, detail="Failed to embed query")

        embedding_str = '[' + ','.join(map(str, text_embedding)) + ']'

        format_sql = _build_format_filter_sql(req.formats)

        query = sa_text(f"""
            SELECT image_id,
                   1 - ({column_name} <=> '{embedding_str}'::vector) as similarity
            FROM photo_index
            WHERE {column_name} IS NOT NULL
              AND 1 - ({column_name} <=> '{embedding_str}'::vector) >= :threshold
              {format_sql}
            ORDER BY {column_name} <=> '{embedding_str}'::vector
            LIMIT :top_k
        """)

        explicit = req.threshold > 0
        base_threshold = req.threshold if explicit else 0.01

        session = db_manager.get_session()
        try:
            rows = []
            _set_ef_search(session, req.top_k)
            for row in session.execute(query, {'threshold': base_threshold, 'top_k': req.top_k}):
                rows.append((row.image_id, float(row.similarity)))

            if rows:
                if explicit:
                    # Explicit threshold — no adaptive cutoff, use all results above threshold
                    image_ids = [iid for iid, s in rows]
                else:
                    # Adaptive cutoff
                    best_sim = rows[0][1]
                    min_thresh = MODEL_MIN_THRESHOLDS.get(req.model, 0.10)
                    rows = [(iid, s) for iid, s in rows if s >= min_thresh]
                    if rows:
                        best_sim = rows[0][1]
                        cutoff = best_sim * 0.55
                        image_ids = [iid for iid, s in rows if s >= cutoff]
                    else:
                        image_ids = []
            else:
                image_ids = []
        finally:
            session.close()

    if not image_ids:
        return {"status": "ok", "clip_matches": 0, "without_tags": 0, "assigned": 0}

    # 2. Filter: keep only photos that have NO tags at all
    session = db_manager.get_session()
    try:
        img_csv = ','.join(str(int(i)) for i in image_ids)
        faces_sql = "AND image_id NOT IN (SELECT DISTINCT image_id FROM faces)" if req.exclude_with_faces else ""
        no_tag_rows = session.execute(sa_text(f"""
            SELECT image_id FROM photo_index
            WHERE image_id IN ({img_csv})
              AND image_id NOT IN (SELECT DISTINCT image_id FROM photo_tag)
              {faces_sql}
        """)).fetchall()
        no_tag_ids = [r.image_id for r in no_tag_rows]

        clip_matches = len(image_ids)
        without_tags = len(no_tag_ids)

        if req.dry_run or not no_tag_ids:
            return {"status": "ok", "clip_matches": clip_matches, "without_tags": without_tags, "assigned": 0}

        # 3. Validate tag exists
        from models.data_models import Tag
        tag = session.query(Tag).filter(Tag.tag_id == req.tag_id).first()
        if not tag:
            raise HTTPException(status_code=404, detail=f"Tag {req.tag_id} not found")

        # 4. Assign tag
        assigned = _bulk_add_tags(session, no_tag_ids, [req.tag_id])

        session.commit()

        logger.info(f"CLIP tag assign: query='{req.query}', tag='{tag.name}' (id={req.tag_id}), "
                     f"model={req.model}, clip_matches={clip_matches}, "
                     f"without_tags={without_tags}, assigned={assigned}")

        return {
            "status": "ok",
            "clip_matches": clip_matches,
            "without_tags": without_tags,
            "assigned": assigned,
            "tag_name": tag.name,
        }
    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        logger.error(f"CLIP tag assign error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


# ==================== Thumbnail Cache Management ====================

@app.get("/admin/cache/stats")
async def get_cache_stats():
    """Статистика кэша миниатюр (кэшируется в памяти, обновляется раз в 60 сек)."""
    _maybe_refresh_cache_stats()
    total_size = _cache_stats["total_size_bytes"]

    # Human-readable size
    if total_size < 1024:
        size_human = f"{total_size} B"
    elif total_size < 1024 * 1024:
        size_human = f"{total_size / 1024:.1f} KB"
    elif total_size < 1024 * 1024 * 1024:
        size_human = f"{total_size / (1024 * 1024):.1f} MB"
    else:
        size_human = f"{total_size / (1024 * 1024 * 1024):.2f} GB"

    mem = _thumb_mem_cache.stats
    return {
        "file_count": _cache_stats["file_count"],
        "total_size_bytes": total_size,
        "total_size_human": size_human,
        "cache_dir": settings.THUMB_CACHE_DIR,
        "memory_cache": mem
    }


@app.post("/admin/cache/clear")
async def clear_cache():
    """Очистить кэш миниатюр."""
    import os
    cache_dir = settings.THUMB_CACHE_DIR
    if not os.path.exists(cache_dir):
        return {"status": "ok", "deleted": 0}

    deleted = 0
    errors = 0
    try:
        for entry in os.scandir(cache_dir):
            if entry.is_file() and entry.name.endswith('.jpg'):
                try:
                    os.remove(entry.path)
                    deleted += 1
                except OSError:
                    errors += 1
    except OSError as e:
        logger.error(f"Error clearing cache: {e}")

    logger.info(f"Cache cleared: {deleted} files deleted, {errors} errors")
    _cache_stats.update({"file_count": 0, "total_size_bytes": 0, "updated_at": 0})
    _thumb_mem_cache.clear()
    return {"status": "ok", "deleted": deleted, "errors": errors}


# ==================== Cache Warm (pre-generate thumbnails) ====================

HEAVY_FORMATS = {'nef', 'cr2', 'arw', 'dng', 'raf', 'orf', 'rw2', 'heic', 'heif'}

_cache_warm_state = {
    "running": False,
    "stop_requested": False,
    "total": 0,
    "processed": 0,
    "cached": 0,
    "skipped": 0,
    "errors": 0,
    "speed_imgs_per_sec": 0,
    "eta_formatted": "N/A",
    "heavy_only": False,
    "sizes": [],
}

# In-memory cache for cache stats (avoid 30s scandir on 70K+ files via bind mount)
_cache_stats = {"file_count": 0, "total_size_bytes": 0, "updated_at": 0, "scanning": False}


def _scan_cache_stats_sync():
    """Scan cache dir (runs in background thread). Takes ~30s for 70K files via bind mount."""
    import os, time
    _cache_stats["scanning"] = True
    cache_dir = settings.THUMB_CACHE_DIR
    if not os.path.exists(cache_dir):
        _cache_stats.update({"file_count": 0, "total_size_bytes": 0, "updated_at": time.time(), "scanning": False})
        return
    file_count = 0
    total_size = 0
    try:
        for entry in os.scandir(cache_dir):
            if entry.is_file() and entry.name.endswith('.jpg'):
                file_count += 1
                total_size += entry.stat().st_size
    except OSError as e:
        logger.error(f"Error scanning cache dir: {e}")
    _cache_stats.update({"file_count": file_count, "total_size_bytes": total_size,
                         "updated_at": time.time(), "scanning": False})
    logger.info(f"Cache stats scanned: {file_count} files, {total_size / (1024*1024):.1f} MB")


def _maybe_refresh_cache_stats():
    """Trigger background scan if stats are stale (>300s). Never blocks."""
    import time, threading
    if _cache_stats["scanning"]:
        return  # scan already in progress
    if time.time() - _cache_stats["updated_at"] < 300:
        return  # fresh enough (5 min TTL — avoids noisy scans of 80k+ files every 60s)
    threading.Thread(target=_scan_cache_stats_sync, daemon=True).start()


def _run_cache_warm(photo_ids_and_paths: list, sizes: list):
    """Background task: генерация кэша миниатюр для списка фото."""
    import os, time

    state = _cache_warm_state
    cache_dir = settings.THUMB_CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)

    # Pre-filter: scan cache dir once, skip already-cached photos instantly
    existing_files = set()
    try:
        for f in os.listdir(cache_dir):
            if f.endswith('.jpg'):
                existing_files.add(f)
    except OSError:
        pass

    uncached = []
    already_cached = 0
    for image_id, file_path in photo_ids_and_paths:
        if all(f"{image_id}_{size}.jpg" in existing_files for size in sizes):
            already_cached += 1
        else:
            uncached.append((image_id, file_path))

    state.update({
        "running": True,
        "stop_requested": False,
        "total": len(uncached),
        "processed": 0,
        "cached": 0,
        "skipped": already_cached,
        "errors": 0,
        "speed_imgs_per_sec": 0,
        "eta_formatted": "N/A",
        "sizes": sizes,
    })

    logger.info(f"Cache warm: {len(uncached)} to generate, {already_cached} already cached "
                f"(of {len(photo_ids_and_paths)} total)")

    start_time = time.time()

    for image_id, file_path in uncached:
        if state["stop_requested"] or _index_all_state.get("stop_requested", False):
            logger.info(f"Cache warm stopped by user after {state['processed']} files")
            break

        for size in sizes:
            cache_file = os.path.join(cache_dir, f"{image_id}_{size}.jpg")
            if f"{image_id}_{size}.jpg" in existing_files:
                continue  # this size already exists

            try:
                img = load_image_any_format(file_path, fast_mode=True)
                img.thumbnail((size, size), Image.Resampling.LANCZOS)
                if img.mode in ('RGBA', 'P'):
                    img = img.convert('RGB')
                quality = 85 if size >= 300 else 75
                img.save(cache_file, format='JPEG', quality=quality)
                state["cached"] += 1
            except Exception as e:
                logger.debug(f"Cache warm error {image_id} size={size}: {e}")
                state["errors"] += 1

        state["processed"] += 1

        # Throttle: yield I/O so thumbnail/API requests aren't blocked
        time.sleep(0.02)

        # Update speed/ETA every 10 files
        if state["processed"] % 10 == 0:
            elapsed = time.time() - start_time
            if elapsed > 0:
                speed = state["processed"] / elapsed
                state["speed_imgs_per_sec"] = round(speed, 1)
                remaining = state["total"] - state["processed"]
                if speed > 0:
                    eta_sec = int(remaining / speed)
                    if eta_sec >= 3600:
                        state["eta_formatted"] = f"{eta_sec // 3600}h {(eta_sec % 3600) // 60}m"
                    elif eta_sec >= 60:
                        state["eta_formatted"] = f"{eta_sec // 60}m {eta_sec % 60}s"
                    else:
                        state["eta_formatted"] = f"{eta_sec}s"

    elapsed = time.time() - start_time
    logger.info(f"Cache warm done: {state['cached']} new thumbnails, {already_cached} pre-cached, "
                f"{state['errors']} errors in {elapsed:.1f}s")
    state["running"] = False
    _cache_stats["updated_at"] = 0  # force refresh on next stats request


@app.post("/admin/cache/warm")
async def warm_cache(
    background_tasks: BackgroundTasks,
    heavy_only: bool = Query(False, description="Only heavy formats (RAW, HEIC)"),
    sizes: str = Query("400", description="Comma-separated sizes to cache, e.g. 200,400")
):
    """Прогреть кэш: сгенерировать миниатюры для всех (или тяжёлых) фото."""
    if _cache_warm_state["running"]:
        raise HTTPException(status_code=409, detail="Cache warm already running")
    if _index_all_state["running"] or _reindex_state["running"] or _face_reindex_state["running"] or _phash_reindex_state["running"]:
        raise HTTPException(status_code=409, detail="Cannot start cache warm while indexing is running")

    # Parse sizes
    try:
        size_list = [int(s.strip()) for s in sizes.split(',') if s.strip()]
        size_list = [s for s in size_list if 50 <= s <= 800]
        if not size_list:
            size_list = [400]
    except ValueError:
        size_list = [400]

    # Get photos from DB
    with db_manager.get_session() as session:
        from models.data_models import PhotoIndex
        query = session.query(PhotoIndex.image_id, PhotoIndex.file_path)
        if heavy_only:
            query = query.filter(PhotoIndex.file_format.in_(list(HEAVY_FORMATS)))
        photos = query.order_by(PhotoIndex.image_id).all()

    if not photos:
        return {"status": "ok", "message": "No photos to cache", "total": 0}

    photo_list = [(p.image_id, p.file_path) for p in photos]
    _cache_warm_state["heavy_only"] = heavy_only

    background_tasks.add_task(_run_cache_warm, photo_list, size_list)
    return {
        "status": "started",
        "total": len(photo_list),
        "heavy_only": heavy_only,
        "sizes": size_list
    }


@app.get("/admin/cache/warm/status")
async def cache_warm_status():
    """Статус прогрева кэша."""
    state = _cache_warm_state
    pct = 0
    if state["total"] > 0:
        pct = round(state["processed"] / state["total"] * 100, 1)
    return {
        "running": state["running"],
        "total": state["total"],
        "processed": state["processed"],
        "cached": state["cached"],
        "skipped": state["skipped"],
        "errors": state["errors"],
        "percentage": pct,
        "speed_imgs_per_sec": state["speed_imgs_per_sec"],
        "eta_formatted": state["eta_formatted"],
        "heavy_only": state["heavy_only"],
        "sizes": state["sizes"],
    }


@app.post("/admin/cache/warm/stop")
async def stop_cache_warm():
    """Остановить прогрев кэша."""
    if not _cache_warm_state["running"]:
        raise HTTPException(status_code=409, detail="Cache warm not running")
    _cache_warm_state["stop_requested"] = True
    return {"status": "stopping"}


# ==================== AI Assistant ====================

async def _optimize_clip_prompt(user_query: str, clip_model: str = None) -> dict:
    """
    Reusable function: optimize a user's natural language query for CLIP visual search.
    Calls Gemini to transform the query into an effective CLIP prompt.
    Returns: {"clip_prompt": str, "original_query": str}
    """
    if not settings.ANTHROPIC_API_KEY:
        # Fallback: return as-is
        return {"clip_prompt": user_query, "original_query": user_query}

    model_name = clip_model or (clip_embedder.model_name if clip_embedder else settings.CLIP_MODEL)
    is_multilingual = model_name in ("SigLIP", "Mistral")

    system = f"""You are an expert Prompt Engineer for CLIP-based image retrieval systems specializing in {model_name + ' (multilingual)' if is_multilingual else 'CLIP (English)'} embeddings.
Your task: convert the user's query into a highly descriptive, visually-oriented prompt that maximizes cosine similarity in CLIP embeddings.
Style: focus on lighting, textures, composition, colors, specific artistic styles, and scene details. Use concrete visual descriptors, avoid abstract metaphors.

CLIP model in use: {model_name}
{"This model supports Russian and English natively. You can use Russian if the original query is in Russian, but English often gives better results for specific visual concepts." if is_multilingual else "This model only works well with English. You MUST translate to English."}

OPTIMIZATION RULES:
1. Focus on VISUAL elements only — what the camera would capture: objects, scenes, colors, composition, lighting, actions
2. Remove abstract/non-visual concepts (emotions, dates, "my favorite", story context)
3. Remove person names — CLIP doesn't know who "Sasha" is. Replace with visual descriptions: "a person", "a woman", "a child", "two people"
4. Be concise: 5-15 words is optimal for CLIP
5. Use descriptive adjectives: "ancient stone temple ruins" not just "temple"
6. Describe the SCENE, not the request: "sunset over ocean beach with palm trees" not "find me sunset photos"
7. If the query mentions a specific place or landmark, describe its VISUAL APPEARANCE as a photographer would see it:
   - "каменоломня" / "quarry" → "abandoned stone quarry with steep rocky cliff walls and gravel ground"
   - "Эйфелева башня" → "tall iron lattice tower against blue sky"
   - "тропический лес" → "dense green tropical jungle with tall trees and vines"
   Do NOT just translate the place name — describe what it LOOKS LIKE in a photo!
8. Remove place names (city, country) — CLIP cannot match geography. Keep only visual aspects.

EXAMPLES:
"фото Ивана на фоне храма в Камбодже" → "person standing near ancient stone temple ruins in tropical forest"
"дети играют на пляже" → "children playing on sandy beach near ocean waves"
"закат в горах" → "dramatic sunset over mountain peaks with orange sky"
"бабушка с внуками на даче" → "elderly woman with children in garden near wooden house"
"красивый вид с балкона отеля" → "scenic view from hotel balcony overlooking city or sea"
"еда в ресторане" → "food plates on restaurant table"
"котик спит на диване" → "cat sleeping on sofa"
"каменоломня Либан в Кракове" → "abandoned stone quarry with steep rocky cliff walls and gravel ground"
"водопад" → "waterfall with cascading water over wet mossy rocks"
"рынок в Азии" → "crowded outdoor market with colorful stalls and tropical fruits"

Return ONLY the optimized prompt text, nothing else. No quotes, no explanation."""

    try:
        client = _get_anthropic_client()
        response = await client.messages.create(
            model=settings.ANTHROPIC_MODEL,
            max_tokens=1024,  # a CLIP prompt is 5-15 words; the thinking counts too
            system=system,
            messages=[{"role": "user", "content": user_query}],
            output_config={"effort": "low"},
        )
        clip_prompt = _claude_text(response)
        if clip_prompt:
            # Remove quotes if the model wrapped it
            clip_prompt = clip_prompt.strip('"\'')
            logger.info(f"CLIP prompt optimized: '{user_query}' → '{clip_prompt}'")
            return {"clip_prompt": clip_prompt, "original_query": user_query}
    except Exception as e:
        logger.warning(f"CLIP prompt optimization failed, using original: {e}")

    return {"clip_prompt": user_query, "original_query": user_query}


@app.post("/ai/clip-prompt")
async def optimize_clip_prompt(
    query: str = Body(..., embed=True),
    model: Optional[str] = Body(None, embed=True)
):
    """
    Optimize a natural language query for CLIP visual search.
    Reusable endpoint — used by map AI assistant and search page.
    """
    result = await _optimize_clip_prompt(query, model)
    return result


ALLOWED_AI_ACTIONS = {"set_bounds", "set_persons", "set_date_range", "set_formats", "clear_filters", "text_search"}


def _load_persons_for_ai() -> List[dict]:
    """Load persons list for AI assistant context (only those with at least one face)."""
    if not person_service:
        return []
    try:
        persons_data = person_service.list_persons(limit=500)
        return [
            {"person_id": p["person_id"], "name": p["name"]}
            for p in persons_data
            if p.get("face_count", 0) > 0
        ]
    except Exception as e:
        logger.warning(f"Could not load persons for AI context: {e}")
        return []


def _load_tags_for_ai() -> List[dict]:
    """Load all tags for AI assistant context."""
    if not db_manager:
        return []
    try:
        from models.data_models import Tag as TagModel
        session = db_manager.get_session()
        try:
            tags = session.query(TagModel).order_by(TagModel.tag_id).all()
            return [{"tag_id": t.tag_id, "name": t.name, "is_system": t.is_system} for t in tags]
        finally:
            session.close()
    except Exception as e:
        logger.warning(f"Could not load tags for AI context: {e}")
        return []


def _load_albums_for_search(user_id: int, is_admin: Optional[bool] = None) -> Dict[int, str]:
    """{album_id: title} of the albums the user sees in the list: own + public, an admin all; no hidden ones.
    is_admin None = look it up (the assistant may be asked for a Telegram user, not for the caller)."""
    if not db_manager:
        return {}
    session = db_manager.get_session()
    try:
        if is_admin is None:
            is_admin = bool(session.execute(text("SELECT is_admin FROM app_user WHERE user_id = :uid"),
                                            {"uid": user_id}).scalar())
        rows = session.execute(text(
            "SELECT album_id, title FROM album WHERE NOT is_hidden "
            "AND (:adm OR user_id = :uid OR is_public) ORDER BY title"), {"adm": bool(is_admin), "uid": user_id})
        return {r.album_id: " ".join(r.title.split()) for r in rows}
    except Exception as e:
        logger.warning(f"Could not load albums for the search: {e}")
        return {}
    finally:
        session.close()


def _keep_place_of_bounds(actions: list, albums: Dict[int, str]) -> list:
    """set_bounds of the search assistant: album_ids -> place_album_ids (known albums only), and the
    place's name kept as "place" (the geocoding takes geocode_query out)."""
    for action in actions:
        if action.get("type") != "set_bounds":
            continue
        ids = action.pop("album_ids", None)
        ids = ids if isinstance(ids, list) else []
        action["place_album_ids"] = [i for i in ids if isinstance(i, int) and i in albums]
        if action.get("geocode_query"):
            action["place"] = action["geocode_query"]
    return actions


def _resolve_user_id(request: Request, telegram_id: Optional[int] = None) -> int:
    """Resolve user_id: from telegram_id (bot) or from request.state (web)."""
    if telegram_id and db_manager:
        session = db_manager.get_session()
        try:
            row = session.execute(
                text("SELECT user_id FROM app_user WHERE telegram_id = :tid"),
                {"tid": telegram_id}
            ).fetchone()
            if row:
                logger.info(f"Resolved telegram_id={telegram_id} → user_id={row.user_id}")
                return row.user_id
        except Exception as e:
            logger.warning(f"Failed to resolve telegram_id={telegram_id}: {e}")
        finally:
            session.close()
    return getattr(request.state, "user_id", 1)


def _build_user_family_context(user_id: int) -> str:
    """
    Build family context string for the current user.
    Resolves user → person → family relations (children, spouse, parents, siblings).
    Returns empty string if user has no linked person.
    """
    if not db_manager or not person_service:
        return ""
    session = db_manager.get_session()
    try:
        # Get user's person_id
        row = session.execute(
            text("SELECT person_id FROM app_user WHERE user_id = :uid"),
            {"uid": user_id}
        ).fetchone()
        if not row or not row.person_id:
            return ""
        my_person_id = row.person_id

        # Get user's person name
        person_row = session.execute(
            text("SELECT name FROM person WHERE person_id = :pid"),
            {"pid": my_person_id}
        ).fetchone()
        if not person_row:
            return ""
        my_name = person_row.name

        # Load all relations involving this person
        rels = session.execute(
            text("SELECT r.person_id_from, r.person_id_to, r.relation_type, "
                 "p1.name as from_name, p2.name as to_name "
                 "FROM person_relation r "
                 "JOIN person p1 ON r.person_id_from = p1.person_id "
                 "JOIN person p2 ON r.person_id_to = p2.person_id "
                 "WHERE r.person_id_from = :pid OR r.person_id_to = :pid"),
            {"pid": my_person_id}
        ).fetchall()

        children = []     # I am parent of them
        parents = []      # They are parents of me
        spouses = []      # spouse relation

        for r in rels:
            if r.relation_type == "parent":
                if r.person_id_from == my_person_id:
                    # I am parent → they are my child
                    children.append({"id": r.person_id_to, "name": r.to_name})
                else:
                    # They are parent → they are my parent
                    parents.append({"id": r.person_id_from, "name": r.from_name})
            elif r.relation_type == "spouse":
                other_id = r.person_id_to if r.person_id_from == my_person_id else r.person_id_from
                other_name = r.to_name if r.person_id_from == my_person_id else r.from_name
                spouses.append({"id": other_id, "name": other_name})

        # Find siblings (people sharing the same parent, excluding self)
        siblings = []
        if parents:
            parent_ids = [p["id"] for p in parents]
            parent_csv = ", ".join(str(int(pid)) for pid in parent_ids)
            sibling_rows = session.execute(
                text(f"SELECT DISTINCT p.person_id, p.name "
                     f"FROM person_relation r JOIN person p ON r.person_id_to = p.person_id "
                     f"WHERE r.person_id_from IN ({parent_csv}) "
                     f"AND r.relation_type = 'parent' "
                     f"AND r.person_id_to != :me"),
                {"me": my_person_id}
            ).fetchall()
            siblings = [{"id": s.person_id, "name": s.name} for s in sibling_rows]

        # Find grandchildren (children of my children)
        grandchildren = []
        if children:
            child_ids = [c["id"] for c in children]
            child_csv = ", ".join(str(int(cid)) for cid in child_ids)
            gc_rows = session.execute(
                text(f"SELECT DISTINCT p.person_id, p.name "
                     f"FROM person_relation r JOIN person p ON r.person_id_to = p.person_id "
                     f"WHERE r.person_id_from IN ({child_csv}) "
                     f"AND r.relation_type = 'parent'")
            ).fetchall()
            grandchildren = [{"id": g.person_id, "name": g.name} for g in gc_rows]

        if not children and not parents and not spouses and not siblings and not grandchildren:
            return ""

        def _fmt(people):
            return ", ".join(f"{p['name']} (ID {p['id']})" for p in people)

        lines = [f"USER IDENTITY: You are talking to {my_name} (person_id={my_person_id})."]
        lines.append("FAMILY RELATIONS:")
        if spouses:
            lines.append(f"- Spouse: {_fmt(spouses)}")
        if children:
            lines.append(f"- Children: {_fmt(children)}")
        if grandchildren:
            lines.append(f"- Grandchildren: {_fmt(grandchildren)}")
        if parents:
            lines.append(f"- Parents: {_fmt(parents)}")
        if siblings:
            lines.append(f"- Siblings: {_fmt(siblings)}")

        lines.append("")
        lines.append("POSSESSIVE PRONOUN RESOLUTION:")
        lines.append('When the user says "мои дети/дочки/сыновья" → use children IDs above.')
        lines.append('When the user says "моя жена/мой муж" → use spouse IDs above.')
        lines.append('When the user says "мои родители/мама/папа" → use parent IDs above.')
        lines.append('When the user says "мои внуки" → use grandchildren IDs above.')
        lines.append('When the user says "мой брат/сестра" → use sibling IDs above.')
        lines.append(f'When the user says "мои фото/моё фото/покажи меня" → use set_persons with person_id={my_person_id} (the user themselves).')
        lines.append(f'When the user says "мои недавние фото" → use set_persons with person_id={my_person_id} AND set_date_range for recent dates.')

        return "\n".join(lines)
    except Exception as e:
        logger.warning(f"Could not build family context for user {user_id}: {e}")
        return ""
    finally:
        session.close()


@app.get("/ai/context")
async def get_ai_context():
    """Return persons + tags for client-side AI assistant (Puter.js)."""
    persons = _load_persons_for_ai()
    tags = _load_tags_for_ai()
    return {"persons": persons, "tags": tags}


_anthropic_client = None


def _get_anthropic_client():
    """Lazily build one shared AsyncAnthropic client (it pools connections)."""
    global _anthropic_client
    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Claude API не настроен (задайте ANTHROPIC_API_KEY в .env)",
        )
    if _anthropic_client is None:
        from anthropic import AsyncAnthropic
        _anthropic_client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY, timeout=90.0)
    return _anthropic_client


def _claude_text(response) -> str:
    """Return the text block of a Claude response.

    content[0] is not reliably the answer — with thinking enabled the response
    can start with a thinking block, so pick the text block explicitly.
    """
    for block in response.content:
        if block.type == "text":
            return block.text.strip()
    return ""


async def _call_claude_api(
    messages: list,
    system_prompt: str,
    allowed_actions: set,
    request_message: str,
    conversation_history: list,
    max_tokens: int = 2048,
) -> dict:
    """
    Call the Claude API, parse the JSON response, repair truncated JSON.

    messages: [{"role": "user"|"assistant", "content": str | [content blocks]}].
    Returns {"actions": [...], "message": str, "conversation_history": [...]}.
    Raises HTTPException on unrecoverable errors.

    Note: no temperature/top_p — current Claude models reject sampling params.
    Retries on 429/5xx are handled by the SDK itself.
    """
    import anthropic

    client = _get_anthropic_client()

    try:
        response = await client.messages.create(
            model=settings.ANTHROPIC_MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=messages,
            # Low effort: these are short structured-JSON turns, not deep reasoning
            output_config={"effort": "low"},
        )
    except anthropic.RateLimitError:
        raise HTTPException(status_code=429, detail="Claude API перегружен, попробуйте через минуту.")
    except anthropic.AuthenticationError:
        raise HTTPException(status_code=503, detail="Неверный ANTHROPIC_API_KEY")
    except anthropic.APIStatusError as e:
        logger.error(f"Claude API error {e.status_code}: {str(e)[:300]}")
        raise HTTPException(status_code=502, detail=f"Ошибка Claude API: {e.status_code}")
    except anthropic.APIConnectionError:
        raise HTTPException(status_code=504, detail="Claude API не ответил вовремя")

    if response.stop_reason == "refusal":
        logger.warning(f"Claude refused the request: {response.stop_details}")
        raise HTTPException(status_code=400, detail="Запрос отклонён моделью. Попробуйте переформулировать.")

    raw_text = _claude_text(response)
    if not raw_text:
        logger.error(f"Empty Claude response, stop_reason={response.stop_reason}")
        raise HTTPException(status_code=500, detail="AI не вернул ответ. Попробуйте переформулировать запрос.")

    if response.stop_reason == "max_tokens":
        logger.warning(f"Claude hit max_tokens, response may be truncated: {raw_text[:200]}")

    # Strip markdown fences if present
    if raw_text.startswith("```"):
        raw_text = raw_text.split("\n", 1)[1] if "\n" in raw_text else raw_text[3:]
    if raw_text.endswith("```"):
        raw_text = raw_text[:-3]
    raw_text = raw_text.strip()

    def _parse_and_validate(text: str) -> dict:
        data = json.loads(text)
        actions = data.get("actions", [])
        actions = [a for a in actions if a.get("type") in allowed_actions]
        message = data.get("message", "")
        return actions, message

    try:
        actions, message = _parse_and_validate(raw_text)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse Gemini response as JSON: {e}\nRaw: {raw_text[:500]}")
        # Try to repair truncated JSON using a proper nesting stack
        try:
            repaired = raw_text
            # Walk char-by-char tracking open containers, ignoring string content
            stack = []
            in_string = False
            escape_next = False
            for ch in repaired:
                if escape_next:
                    escape_next = False
                    continue
                if in_string:
                    if ch == '\\':
                        escape_next = True
                    elif ch == '"':
                        in_string = False
                    continue
                if ch == '"':
                    in_string = True
                elif ch in ('{', '['):
                    stack.append(ch)
                elif ch in ('}', ']'):
                    if stack:
                        stack.pop()
            # If truncated mid-string, close the string first
            if in_string:
                repaired += '"'
            # Strip trailing comma/whitespace before closing
            stripped = repaired.rstrip()
            if stripped.endswith(','):
                repaired = stripped[:-1]
            # Close open containers in correct reverse order
            repaired += ''.join('}' if ch == '{' else ']' for ch in reversed(stack))
            actions, message = _parse_and_validate(repaired)
            message = message or "AI ответ был обрезан, но основные действия применены."
            logger.info(f"Repaired truncated JSON, extracted {len(actions)} actions")
        except Exception as repair_err:
            logger.error(f"JSON repair also failed: {repair_err}")
            raise HTTPException(status_code=500, detail="AI вернул некорректный ответ. Попробуйте переформулировать запрос.")

    updated_history = list(conversation_history) + [
        {"role": "user", "content": request_message},
        {"role": "assistant", "content": message}
    ]
    logger.info(f"AI assistant: query='{request_message}', actions={json.dumps(actions, ensure_ascii=False)[:500]}, message='{message[:200]}'")
    return {"actions": actions, "message": message, "conversation_history": updated_history}


def _build_ai_system_prompt(persons: List[dict], current_state: dict) -> str:
    """Build system prompt for Gemini with context and action schema."""
    from datetime import date as _date
    today = _date.today().isoformat()

    person_list = "\n".join(
        [f"- ID: {p['person_id']}, Name: {p['name']}" for p in persons]
    ) if persons else "No persons in database."

    return f"""You are a smart map filter assistant for a photo archive application.
The user is looking at a world map of their geotagged photos and wants to filter them using natural language.

TODAY'S DATE: {today}
Use this to resolve relative date references (e.g. "год назад" = one year before today, "прошлым летом" / "прошлой зимой" = the most recent such season that is already over, even if it was this year; "летом прошлого года" = summer of the previous calendar year, "на прошлой неделе" = last 7 days, etc.).

AVAILABLE PERSONS IN DATABASE:
{person_list}

CURRENT MAP STATE:
- Visible area: lat [{current_state.get('min_lat', '?')}, {current_state.get('max_lat', '?')}], lon [{current_state.get('min_lon', '?')}, {current_state.get('max_lon', '?')}]
- Date filters: from {current_state.get('date_from', 'none')} to {current_state.get('date_to', 'none')}
- Format filters: {current_state.get('formats', 'all')}
- Selected person IDs: {current_state.get('person_ids', [])}
- Zoom level: {current_state.get('zoom', '?')}

AVAILABLE FILE FORMATS: jpg, jpeg, heic, heif, png, nef, cr2, arw, dng, raf, orf, rw2

YOUR TASK:
Interpret the user's natural language query and return a JSON object with "actions" array and "message" string.

ACTION TYPES (use only these):
1. set_bounds — move/zoom the map to a location. Provide approximate GPS bounds + geocode_query for precise server-side geocoding.
   {{"type": "set_bounds", "min_lat": float, "max_lat": float, "min_lon": float, "max_lon": float, "geocode_query": "place name"}}
   - geocode_query: REQUIRED when bounds are based on a place name. Use the most geographically specific form (original language OK).
     Examples: "Kamieniołom Liban", "Камбоджа", "Gdańsk", "каменоломня Либан в Кракове"
   - Your coordinates serve as fallback; the system refines them with Nominatim/OSM geocoding.

2. set_persons — filter by person(s). Match names case-insensitively. Use person_ids from the list above.
   {{"type": "set_persons", "person_ids": [int], "mode": "and"|"or"}}
   - Use "and" when the user wants photos with ALL listed persons TOGETHER on the same photo (e.g. "Masha with grandma", "Masha and Ivan together")
   - Use "or" when the user wants photos of ANY of the listed persons (e.g. "photos of Masha or Ivan", "show me the kids")
   - Default: "and" for 2+ persons (most natural interpretation), "or" for single person

3. set_date_range — filter by date. Use YYYY-MM-DD format.
   {{"type": "set_date_range", "date_from": "YYYY-MM-DD", "date_to": "YYYY-MM-DD"}}

4. set_formats — filter file types.
   {{"type": "set_formats", "formats": ["jpg", "heic", ...]}}

5. clear_filters — remove all filters, show everything.
   {{"type": "clear_filters"}}

6. text_search — semantic CLIP/SigLIP visual search. Use when the user describes WHAT is in the photo.
   {{"type": "text_search", "query": "original visual description", "clip_prompt": "optimized English prompt for CLIP"}}
   - "query": the visual description in the user's language (for display to user)
   - "clip_prompt": an EXPERT English prompt optimized for CLIP visual search (5-15 words)
   - clip_prompt MUST describe what the CAMERA SEES — objects, textures, colors, composition, lighting
   - clip_prompt MUST NOT contain place names, person names, dates, or abstract concepts
   - BRAND and PRODUCT MODEL names are NOT in that list — do not strip them reflexively.
     CLIP knows a brand only by how it looks, so keep the brand word AND spell out its visual
     signature: "KTM" -> "orange KTM enduro motorcycle, orange and white bodywork".
     A trim or edition name with no look of its own ("Erzbergrodeo edition", "Pro Max")
     carries nothing for CLIP — drop that part only, keep the object.
   - A name can be a place AND a product at the same time (Erzbergrodeo is a race in Austria
     AND a KTM edition; Sahara is a desert AND a Jeep trim). Decide what the user is after:
     WHERE a photo was taken -> set_bounds; WHAT is in the photo -> describe the OBJECT and
     never the venue around it. When in doubt for a vehicle/gadget/equipment name it is the
     object — do not add set_bounds and do not describe the event scenery.
   - For PLACES: describe their VISUAL APPEARANCE, not their name or function:
     BAD: "quarry in Kraków" or "person in quarry with stone extraction equipment"
     GOOD: "large open pit with layered limestone rock walls and gravel" or "abandoned stone quarry with cliff faces"
     BAD: "Eiffel Tower in Paris"
     GOOD: "tall iron lattice tower against blue sky"
   - Replace person names with visual descriptions (person, woman, child, etc.) but KEEP their visual attributes
   - Use descriptive adjectives: "ancient moss-covered stone ruins" not just "ruins"
   - Can be combined with set_bounds, set_persons, set_formats

RULES:
- Return ONLY valid JSON. No markdown, no explanation outside JSON.
- Multiple actions can be combined in one response.
- NEVER put person names or place names in clip_prompt. They go into set_persons / set_bounds.
- In clip_prompt, replace person names with visual descriptions: "a person", "a man", "a woman", "a child".
- GEOGRAPHIC PLACES — two levels of precision:
  A) CITY / COUNTRY / REGION (e.g. "Камбоджа", "Бельско-Бяла", "Thailand") → set_bounds ONLY. GPS is sufficient.
  B) SPECIFIC POI inside a town (e.g. "каменоломня Либан в Кракове", "Kamieniołom Liban", "озеро в Кракове", "park Konstytucji") → set_bounds (tight, for the town) + text_search with SHORT visual clip_prompt (2–4 words describing what the place LOOKS like).
     The clip_prompt must describe the VISUAL APPEARANCE of the place type, NOT the name.
     Examples of good SHORT clip_prompts:
       quarry/каменоломня/Kamieniołom → "rocky stone quarry pit"
       lake/озеро/jezioro → "lake water shore"
       park/парк → "green park trees"
       waterfall/водопад → "waterfall cascading water"
       zoo/зоопарк → "zoo animals enclosure"
     POI names in ANY language (Russian, Polish, English, etc.) are recognized the same way.
  Examples:
    "фото из Камбоджи" → set_bounds ONLY (country = level A)
    "фото в Бельско-Бяла" → set_bounds ONLY (city = level A)
    "фото Маши в Kamieniołom Liban" → set_bounds(Kraków) + set_persons + text_search("rocky stone quarry pit") (specific POI = level B)
    "фото Маши в каменоломне Либан в Кракове" → set_bounds(Kraków) + set_persons + text_search("rocky stone quarry pit") (specific POI = level B)
    "озеро в Кракове" → set_bounds(Kraków) + text_search("lake water shore") (specific POI = level B)
    "закат на пляже" → text_search ONLY (no specific place)
    "Маша купается в озере в Кракове" → set_bounds + set_persons + text_search("person swimming in lake")
    "рыжий кот в Бельско-Бяла" → set_bounds + text_search("orange cat")
- NEVER put place NAMES in clip_prompt. Only VISUAL APPEARANCE of the place type. "rocky stone quarry pit" — YES. "quarry in Kraków" — NO.
- For locations, use your geographic knowledge for accurate GPS bounding boxes.
- If a person name is not found in the list, return empty person_ids and explain in message.
- Be concise but friendly in your messages (Russian language preferred).
- For "iPhone photos" or similar, use formats ["jpg", "jpeg", "heic", "heif"].
- IMPORTANT: If the user describes a VISUAL SCENE or ACTIVITY, include text_search action.
  Specific POI types (каменоломня, озеро, park, zoo) DO get text_search with a SHORT visual description of the place type.

EXAMPLES:

User: "найди Ивана в Камбодже"
{{"actions": [{{"type": "set_bounds", "min_lat": 10.0, "max_lat": 14.7, "min_lon": 102.3, "max_lon": 107.6, "geocode_query": "Камбоджа"}}, {{"type": "set_persons", "person_ids": [5], "mode": "or"}}], "message": "Показываю фото Ивана в Камбодже"}}

User: "фото Маши в Kamieniołom Liban"
{{"actions": [{{"type": "set_bounds", "min_lat": 50.03, "max_lat": 50.05, "min_lon": 19.94, "max_lon": 19.97, "geocode_query": "Kamieniołom Liban"}}, {{"type": "set_persons", "person_ids": [3], "mode": "or"}}, {{"type": "text_search", "query": "каменоломня", "clip_prompt": "rocky stone quarry pit"}}], "message": "Показываю фото Маши в каменоломне Либан в Кракове"}}

User: "покажи Машу с бабушкой Ниной"
{{"actions": [{{"type": "set_persons", "person_ids": [3, 7], "mode": "and"}}], "message": "Показываю фото где Маша и бабушка Нина вместе"}}

User: "покажи фото детей"
{{"actions": [{{"type": "set_persons", "person_ids": [3, 4], "mode": "or"}}], "message": "Показываю фото любого из детей"}}

User: "фото за лето 2024"
{{"actions": [{{"type": "set_date_range", "date_from": "2024-06-01", "date_to": "2024-08-31"}}], "message": "Фильтрую фото за лето 2024 (июнь-август)"}}

User: "только RAW файлы"
{{"actions": [{{"type": "set_formats", "formats": ["nef", "cr2", "arw", "dng", "raf", "orf", "rw2"]}}], "message": "Показываю только RAW файлы"}}

User: "фото Ивана в Камбодже в синей рубашке на фоне храма"
{{"actions": [{{"type": "set_bounds", "min_lat": 10.0, "max_lat": 14.7, "min_lon": 102.3, "max_lon": 107.6, "geocode_query": "Камбоджа"}}, {{"type": "set_persons", "person_ids": [5], "mode": "or"}}, {{"type": "text_search", "query": "человек в синей рубашке на фоне храма", "clip_prompt": "person in blue shirt standing near ancient stone temple ruins in tropical forest"}}], "message": "Ищу фото Ивана в синей рубашке у храма в Камбодже"}}

User: "закат на пляже"
{{"actions": [{{"type": "text_search", "query": "закат на пляже", "clip_prompt": "dramatic sunset over sandy ocean beach with warm orange sky"}}], "message": "Ищу фото заката на пляже"}}

User: "сбрось всё"
{{"actions": [{{"type": "clear_filters"}}], "message": "Все фильтры сброшены"}}"""


@app.post("/ai/assistant")
async def ai_assistant(request_body: AIAssistantRequest, request: Request):
    """AI assistant — interprets natural language and returns structured filter commands."""
    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(status_code=503, detail="Claude API не настроен (задайте ANTHROPIC_API_KEY в .env)")

    try:
        persons = _load_persons_for_ai()
        system_prompt = _build_ai_system_prompt(persons, request_body.current_state)

        # Inject user family context if available
        user_id = _resolve_user_id(request, request_body.telegram_id)
        family_ctx = _build_user_family_context(user_id)
        if family_ctx:
            system_prompt = system_prompt + "\n\n" + family_ctx

        claude_messages = []
        for msg in request_body.conversation_history:
            role = "user" if msg.get("role") == "user" else "assistant"
            claude_messages.append({"role": role, "content": msg["content"]})
        claude_messages.append({"role": "user", "content": request_body.message})

        result = await _call_claude_api(
            messages=claude_messages,
            system_prompt=system_prompt,
            allowed_actions=ALLOWED_AI_ACTIONS,
            request_message=request_body.message,
            conversation_history=request_body.conversation_history,
            max_tokens=8192,
        )
        # Refine set_bounds with precise geocoding (Nominatim/Gemini)
        if result and "actions" in result:
            result["actions"] = await _refine_bounds_with_geocode(result["actions"])
        return result
    except HTTPException:
        raise
    except httpx.HTTPStatusError as e:
        logger.error(f"Gemini API error: {e.response.status_code} {e.response.text[:300]}")
        if e.response.status_code == 429:
            raise HTTPException(status_code=429, detail="Gemini API перегружен. Попробуйте через минуту.")
        raise HTTPException(status_code=502, detail=f"Ошибка Gemini API: {e.response.status_code}")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Gemini API не ответил вовремя")
    except Exception as e:
        logger.error(f"AI assistant error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ошибка AI ассистента: {str(e)}")


def _build_search_ai_system_prompt(persons: List[dict], current_state: dict, tags: List[dict] = None,
                                   albums: Dict[int, str] = None) -> str:
    """Build system prompt for Gemini search assistant (index.html)."""
    from datetime import date as _date
    today = _date.today().isoformat()

    person_list = "\n".join(
        [f"- ID: {p['person_id']}, Name: {p['name']}" for p in persons]
    ) if persons else "No persons in database."

    tag_list = "\n".join(
        [f"- ID: {t['tag_id']}, Name: {t['name']}{' (system)' if t.get('is_system') else ''}" for t in (tags or [])]
    ) if tags else "No tags in database."

    album_list = "\n".join(f"- ID: {i}, Title: {title}" for i, title in (albums or {}).items()) or "No albums."

    return f"""You are a smart search assistant for a photo archive application.
The user wants to search their photo collection using natural language.
The search uses CLIP/SigLIP visual embeddings — multi-model Reciprocal Rank Fusion across all available models.

TODAY'S DATE: {today}
Use this to resolve relative date references (e.g. "год назад" = one year before today, "прошлым летом" / "прошлой зимой" = the most recent such season that is already over, even if it was this year; "летом прошлого года" = summer of the previous calendar year, "на прошлой неделе" = last 7 days, etc.).

AVAILABLE PERSONS IN DATABASE:
{person_list}

AVAILABLE TAGS IN DATABASE:
{tag_list}

ALBUMS (used only for album_ids of set_bounds):
{album_list}

CURRENT SEARCH STATE:
- Active query: {current_state.get('query', 'none')}
- Geo bounds: {current_state.get('geo_bounds', 'none')}
- Date filters: from {current_state.get('date_from', 'none')} to {current_state.get('date_to', 'none')}
- Format filters: {current_state.get('formats', 'all')}
- Selected person IDs: {current_state.get('person_ids', [])}
- Required tag IDs: {current_state.get('tag_ids', [])}
- Excluded tag IDs: {current_state.get('exclude_tag_ids', [])}

AVAILABLE FILE FORMATS: jpg, jpeg, heic, heif, png, nef, cr2, arw, dng, raf, orf, rw2

YOUR TASK:
Interpret the user's natural language query and return a JSON object with "actions" array and "message" string.

ACTION TYPES (use only these):
1. text_search — semantic CLIP/SigLIP visual search. Use when the user describes WHAT is in the photo.
   {{"type": "text_search", "query": "original visual description", "clip_prompt": "optimized English prompt for CLIP", "tag_ids": [int], "exclude_tag_ids": [int]}}
   - "query": the visual description in the user's language (for display to user)
   - "clip_prompt": an EXPERT English prompt optimized for CLIP visual search (5-15 words)
   - "tag_ids": optional list of tag IDs that photos MUST have (AND logic). Include only when user explicitly wants only photos WITH certain tags.
   - "exclude_tag_ids": optional list of tag IDs to exclude (OR logic — excludes photos with ANY of these tags). Include when user says "excluding", "без тега", "не помеченные как", etc.
   - clip_prompt MUST describe what the CAMERA SEES — objects, textures, colors, composition, lighting
   - clip_prompt MUST NOT contain place names, person names, dates, or abstract concepts
   - BRAND and PRODUCT MODEL names are NOT in that list — do not strip them reflexively.
     CLIP knows a brand only by how it looks, so keep the brand word AND spell out its visual
     signature: "KTM" -> "orange KTM enduro motorcycle, orange and white bodywork".
     A trim or edition name with no look of its own ("Erzbergrodeo edition", "Pro Max")
     carries nothing for CLIP — drop that part only, keep the object.
   - A name can be a place AND a product at the same time (Erzbergrodeo is a race in Austria
     AND a KTM edition; Sahara is a desert AND a Jeep trim). Decide what the user is after:
     WHERE a photo was taken -> set_bounds; WHAT is in the photo -> describe the OBJECT and
     never the venue around it. When in doubt for a vehicle/gadget/equipment name it is the
     object — do not add set_bounds and do not describe the event scenery.
   - For PLACES: describe their VISUAL APPEARANCE, not their name or function:
     BAD: "quarry in Kraków" or "person in quarry with stone extraction equipment"
     GOOD: "large open pit with layered limestone rock walls and gravel" or "abandoned stone quarry with cliff faces"
     BAD: "Eiffel Tower in Paris"
     GOOD: "tall iron lattice tower against blue sky"
   - Replace person names with visual descriptions (person, woman, child, etc.) but KEEP their visual attributes
   - Use descriptive adjectives: "ancient moss-covered stone ruins" not just "ruins"

2. set_bounds — limit search to a geographic area. Provide approximate GPS bounds + geocode_query for precise server-side geocoding.
   {{"type": "set_bounds", "min_lat": float, "max_lat": float, "min_lon": float, "max_lon": float, "geocode_query": "place name", "album_ids": [int]}}
   - geocode_query: REQUIRED when bounds are based on a place name. Use the most geographically specific form (original language OK).
     Examples: "Kamieniołom Liban", "Камбоджа", "Gdańsk", "каменоломня Либан в Кракове"
   - album_ids: many photos have no coordinates and are found only through their album. List EVERY album from
     ALBUMS whose title says it was taken in that place or inside it (asked "Италия": "Италия 2015", "Рим, май").
     Leave out an album of a wider area than asked (asked "Рим": not "Италия 2015") and any title you are not sure of; [] if none.
   - Your coordinates serve as fallback; the system refines them with Nominatim/OSM geocoding.
   - IMPORTANT: When the user mentions a city, country, region, or any geographic location, ALWAYS include set_bounds action.
   - Use approximate bounding box for the place (city: ~0.1-0.3 degrees, country: wider).
   - Examples:
     - "Гданьск" → min_lat: 54.27, max_lat: 54.45, min_lon: 18.43, max_lon: 18.95
     - "Крым" → min_lat: 44.3, max_lat: 46.2, min_lon: 32.5, max_lon: 36.7
     - "Таиланд" → min_lat: 5.6, max_lat: 20.5, min_lon: 97.3, max_lon: 105.7

3. set_persons — filter by person(s). Match names case-insensitively. Use person_ids from the list above.
   {{"type": "set_persons", "person_ids": [int], "mode": "and"|"or"}}
   - Use "and" when the user wants photos with ALL listed persons TOGETHER on the same photo
   - Use "or" when the user wants photos of ANY of the listed persons
   - Default: "and" for 2+ persons, "or" for single person

4. set_date_range — filter by date. Use YYYY-MM-DD format.
   {{"type": "set_date_range", "date_from": "YYYY-MM-DD", "date_to": "YYYY-MM-DD"}}
   - Can use date_from only, date_to only, or both
   - For "лето 2024" use date_from: "2024-06-01", date_to: "2024-08-31"
   - For "день рождения" or specific date events, use a narrow range (e.g. 3-5 days around the date)
   - IMPORTANT: When the user mentions a year or time period, ALWAYS include set_date_range action

5. set_formats — filter file types.
   {{"type": "set_formats", "formats": ["jpg", "heic", ...]}}

6. clear_filters — remove all filters, clear search.
   {{"type": "clear_filters"}}

RULES:
- Return ONLY valid JSON. No markdown, no explanation outside JSON.
- Multiple actions can be combined in one response.
- NEVER put person names or place names in clip_prompt. They go into set_persons / set_bounds.
- In clip_prompt, replace person names with visual descriptions: "a person", "a man", "a woman", "a child".
- GEOGRAPHIC PLACES — two levels of precision:
  A) CITY / COUNTRY / REGION (e.g. "Камбоджа", "Бельско-Бяла", "Thailand") → set_bounds ONLY. GPS is sufficient.
  B) SPECIFIC POI inside a town (e.g. "каменоломня Либан в Кракове", "Kamieniołom Liban", "озеро в Кракове", "park Konstytucji") → set_bounds (tight, for the town) + text_search with SHORT visual clip_prompt (2–4 words describing what the place LOOKS like).
     The clip_prompt must describe the VISUAL APPEARANCE of the place type, NOT the name.
     Examples of good SHORT clip_prompts:
       quarry/каменоломня/Kamieniołom → "rocky stone quarry pit"
       lake/озеро/jezioro → "lake water shore"
       park/парк → "green park trees"
       waterfall/водопад → "waterfall cascading water"
       zoo/зоопарк → "zoo animals enclosure"
     POI names in ANY language (Russian, Polish, English, etc.) are recognized the same way.
  Examples:
    "фото из Камбоджи" → set_bounds ONLY (country = level A)
    "фото в Бельско-Бяла" → set_bounds ONLY (city = level A)
    "фото Маши в Kamieniołom Liban" → set_bounds(Kraków) + set_persons + text_search("rocky stone quarry pit") (specific POI = level B)
    "фото Маши в каменоломне Либан в Кракове" → set_bounds(Kraków) + set_persons + text_search("rocky stone quarry pit") (specific POI = level B)
    "озеро в Кракове" → set_bounds(Kraków) + text_search("lake water shore") (specific POI = level B)
    "закат на пляже" → text_search ONLY (no specific place)
    "Маша купается в озере в Кракове" → set_bounds + set_persons + text_search("person swimming in lake")
    "рыжий кот в Бельско-Бяла" → set_bounds + text_search("orange cat")
- NEVER put place NAMES in clip_prompt. Only VISUAL APPEARANCE of the place type. "rocky stone quarry pit" — YES. "quarry in Kraków" — NO.
- If a person name is not found in the list, return empty person_ids and explain in message.
- If a tag name is not found in the list, explain in message and skip the tag filter.
- Be concise but friendly in your messages (Russian language preferred).
- For "iPhone photos" or similar, use formats ["jpg", "jpeg", "heic", "heif"].
- IMPORTANT: If the user describes a VISUAL SCENE or ACTIVITY, include text_search action.
  Specific POI types (каменоломня, озеро, park, zoo) DO get text_search with a SHORT visual description of the place type.
- IMPORTANT: If the user mentions a year, season, month, or specific date — ALWAYS include set_date_range action.
- IMPORTANT: If the user mentions a city, country, region, or any geographic location — ALWAYS include set_bounds action with geocode_query for precise coordinates.
- IMPORTANT: If the user says "исключая", "без тега", "кроме помеченных", "не [tag]" — add exclude_tag_ids to text_search action.
- IMPORTANT: If the user wants only photos WITH a specific tag — add tag_ids to text_search action.
- Can combine text_search with set_bounds, set_persons, set_date_range, set_formats, tag_ids, and exclude_tag_ids.

EXAMPLES:

User: "найди Ивана в синей рубашке на фоне храма"
{{"actions": [{{"type": "set_persons", "person_ids": [5], "mode": "or"}}, {{"type": "text_search", "query": "человек в синей рубашке на фоне храма", "clip_prompt": "person in blue shirt standing near ancient stone temple ruins in tropical forest"}}], "message": "Ищу фото Ивана в синей рубашке у храма"}}

User: "закат на пляже"
{{"actions": [{{"type": "text_search", "query": "закат на пляже", "clip_prompt": "dramatic sunset over sandy ocean beach with warm orange sky"}}], "message": "Ищу фото заката на пляже"}}

User: "мотоцикл KTM Erzbergrodeo"  (a bike model, NOT the Austrian race — the OBJECT is wanted)
{{"actions": [{{"type": "text_search", "query": "мотоцикл KTM", "clip_prompt": "orange KTM enduro motorcycle with orange and white bodywork"}}], "message": "Ищу фото мотоцикла KTM. Учти: CLIP различает технику только по виду, конкретную спецверсию он не отличит от других оранжевых эндуро."}}

User: "рыжий кот в Бельско-Бяла"
{{"actions": [{{"type": "set_bounds", "min_lat": 54.27, "max_lat": 54.45, "min_lon": 18.43, "max_lon": 18.95, "geocode_query": "Gdańsk"}}, {{"type": "text_search", "query": "рыжий кот", "clip_prompt": "orange ginger cat"}}], "message": "Ищу фото рыжего кота в районе Бельско-Бяла"}}

User: "покажи фото детей"
{{"actions": [{{"type": "set_persons", "person_ids": [3, 4], "mode": "or"}}], "message": "Показываю фото любого из детей"}}

User: "фото за лето 2024"
{{"actions": [{{"type": "set_date_range", "date_from": "2024-06-01", "date_to": "2024-08-31"}}], "message": "Фильтрую фото за лето 2024 (июнь-август)"}}

User: "день рождения Маши 2022"
{{"actions": [{{"type": "set_persons", "person_ids": [3], "mode": "or"}}, {{"type": "set_date_range", "date_from": "2022-01-01", "date_to": "2022-12-31"}}, {{"type": "text_search", "query": "день рождения торт праздник", "clip_prompt": "birthday celebration with cake candles and party decorations"}}], "message": "Ищу фото дня рождения Маши в 2022 году"}}

User: "фото из Камбоджи"
{{"actions": [{{"type": "set_bounds", "min_lat": 10.0, "max_lat": 14.7, "min_lon": 102.3, "max_lon": 107.6, "geocode_query": "Камбоджа"}}], "message": "Показываю фото из Камбоджи"}}

User: "фото Маши в каменоломне Либан в Кракове"
{{"actions": [{{"type": "set_bounds", "min_lat": 50.03, "max_lat": 50.05, "min_lon": 19.94, "max_lon": 19.97, "geocode_query": "каменоломня Либан в Кракове"}}, {{"type": "set_persons", "person_ids": [3], "mode": "or"}}, {{"type": "text_search", "query": "каменоломня", "clip_prompt": "rocky stone quarry pit"}}], "message": "Показываю фото Маши в каменоломне Либан в Кракове"}}

User: "фото Маши в Kamieniołom Liban"
{{"actions": [{{"type": "set_bounds", "min_lat": 50.03, "max_lat": 50.05, "min_lon": 19.94, "max_lon": 19.97, "geocode_query": "Kamieniołom Liban"}}, {{"type": "set_persons", "person_ids": [3], "mode": "or"}}, {{"type": "text_search", "query": "каменоломня", "clip_prompt": "rocky stone quarry pit"}}], "message": "Ищу фото Маши в каменоломне Либан в Кракове"}}

User: "только RAW файлы"
{{"actions": [{{"type": "set_formats", "formats": ["nef", "cr2", "arw", "dng", "raf", "orf", "rw2"]}}], "message": "Показываю только RAW файлы"}}

User: "скриншоты исключая trash"
{{"actions": [{{"type": "text_search", "query": "скриншот интерфейс", "clip_prompt": "screenshot computer interface application window", "exclude_tag_ids": [2]}}], "message": "Ищу скриншоты без тега 'trash'"}}

User: "найди все частные фото" (tag 'private' has ID 1)
{{"actions": [{{"type": "text_search", "query": "все фото", "clip_prompt": "", "tag_ids": [1]}}], "message": "Показываю фото с тегом 'private'"}}

User: "сбрось всё"
{{"actions": [{{"type": "clear_filters"}}], "message": "Все фильтры сброшены"}}"""


@app.post("/ai/search-assistant")
async def ai_search_assistant(request_body: AIAssistantRequest, request: Request):
    """AI assistant for search page — interprets natural language and returns structured search commands."""
    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(status_code=503, detail="Claude API не настроен (задайте ANTHROPIC_API_KEY в .env)")

    try:
        persons = _load_persons_for_ai()
        tags = _load_tags_for_ai()
        user_id = _resolve_user_id(request, request_body.telegram_id)
        albums = _load_albums_for_search(user_id)
        system_prompt = _build_search_ai_system_prompt(persons, request_body.current_state, tags, albums)

        # Inject user family context if available
        family_ctx = _build_user_family_context(user_id)
        if family_ctx:
            system_prompt = system_prompt + "\n\n" + family_ctx

        claude_messages = []
        for msg in request_body.conversation_history:
            role = "user" if msg.get("role") == "user" else "assistant"
            claude_messages.append({"role": role, "content": msg["content"]})
        claude_messages.append({"role": "user", "content": request_body.message})

        result = await _call_claude_api(
            messages=claude_messages,
            system_prompt=system_prompt,
            allowed_actions=ALLOWED_AI_ACTIONS,
            request_message=request_body.message,
            conversation_history=request_body.conversation_history,
            max_tokens=8192,
        )
        # Refine set_bounds with precise geocoding (Nominatim/Gemini)
        if result and "actions" in result:
            _keep_place_of_bounds(result["actions"], albums)
            result["actions"] = await _refine_bounds_with_geocode(result["actions"])
        return result
    except HTTPException:
        raise
    except httpx.HTTPStatusError as e:
        logger.error(f"Gemini API error: {e.response.status_code} {e.response.text[:300]}")
        if e.response.status_code == 429:
            raise HTTPException(status_code=429, detail="Gemini API перегружен. Попробуйте через минуту.")
        raise HTTPException(status_code=502, detail=f"Ошибка Gemini API: {e.response.status_code}")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Gemini API не ответил вовремя")
    except Exception as e:
        logger.error(f"Search AI assistant error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ошибка AI ассистента: {str(e)}")


# ── Photo AI Chat (Vision Q&A) ──────────────────────────────────────────

# ============================================================================
# Фото на документы
# ============================================================================
# The assistant reaches this through a tool call in /ai/photo-chat. Renders are
# kept server-side and handed to the browser as a URL: the preview is never put
# into conversation_history, because re-sending a ~1500-token image on every
# "усиль контраст" turn costs more than it is worth. The trade-off is explicit —
# the user judges the picture, the model steers by parameters and the report.

_doc_service = None
_doc_service_lock = threading.Lock()
_doc_drafts: Dict[str, dict] = {}
_DOC_DRAFT_TTL = 3600  # seconds


def _get_doc_service():
    global _doc_service
    if _doc_service is None:
        with _doc_service_lock:
            if _doc_service is None:
                from services.document_photo_service import DocumentPhotoService
                try:
                    get_face_indexer()  # makes sure face_embedder exists
                except Exception:
                    pass
                app_ = getattr(face_embedder, "app", None) if face_embedder else None
                _doc_service = DocumentPhotoService(face_app=app_)
    return _doc_service


def _doc_prune_drafts():
    now = time.time()
    for token in [t for t, d in _doc_drafts.items() if now - d["at"] > _DOC_DRAFT_TTL]:
        _doc_drafts.pop(token, None)


def _document_tool_def() -> dict:
    from config.document_photo_specs import list_profiles

    profiles = list_profiles()
    lines = "\n".join(f"- {p['profile']}: {p['title']} ({p['output']})" for p in profiles)
    return {
        "name": "prepare_document_photo",
        "description": (
            "Готовит из текущего фото снимок на документы: кроп по стандарту "
            "и мягкая коррекция освещения. Замена фона — отдельный параметр, по "
            "умолчанию выключенный. Пользователь сразу "
            "увидит превью результата — НЕ описывай картинку словами, вместо этого "
            "прокомментируй отчёт и предупреждения.\n\n"
            "Вызывай инструмент повторно с изменёнными параметрами, когда просят "
            "поправить результат («усиль контраст», «выровняй баланс белого», "
            "«светлее»). Параметры предыдущего черновика есть в системном промпте.\n\n"
            f"Доступные профили:\n{lines}"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "profile": {
                    "type": "string",
                    "enum": [p["profile"] for p in profiles],
                    "description": "Стандарт документа. Если пользователь не указал — спроси, не угадывай.",
                },
                "contrast": {
                    "type": "number",
                    "description": "Контраст, -0.3..0.3. 0 = без изменений. Шаг правки обычно 0.05-0.1.",
                },
                "brightness": {
                    "type": "number",
                    "description": "Яркость, -0.3..0.3. 0 = без изменений.",
                },
                "white_balance": {
                    "type": "number",
                    "description": "Сила коррекции баланса белого по коже, 0..1. 0 = выключено, 0.5 — умеренно.",
                },
                "light": {
                    "type": "number",
                    "description": (
                        "Выравнивание освещения лица, 0..0.8. Не передавай при первом вызове — "
                        "сила подберётся по замеру неравномерности света. При правке отталкивайся "
                        "от значения в текущем черновике: усилить = взять БОЛЬШЕ, а не «до максимума». "
                        "В отчёте есть light_unevenness (остаточная неравномерность) и "
                        "light_unevenness_before — по ним видно, помогла правка или нет."
                    ),
                },
                "fix_head_tilt": {
                    "type": "boolean",
                    "description": "Повернуть кадр так, чтобы линия глаз стала горизонтальной.",
                },
                "remove_background": {
                    "type": "boolean",
                    "description": (
                        "Заменить фон на белый. По умолчанию false — фон остаётся как на "
                        "исходном фото. Ставь true ТОЛЬКО если пользователь прямо попросил "
                        "убрать/заменить/отбелить фон, либо если ты предложил это из-за "
                        "плохого фона и пользователь согласился. Волосы сохраняются, но первая "
                        "замена фона занимает около минуты, следующие правки быстрые."
                    ),
                },
            },
            "required": ["profile"],
        },
    }


def _finalize_tool_def() -> dict:
    return {
        "name": "finalize_document_photo",
        "description": (
            "Сохраняет готовое фото на документы в архив или отдаёт его на скачивание. "
            "Вызывай, когда пользователь говорит «сохрани», «сохрани в архив», «скачай», "
            "«скачать». Работает с последним подготовленным черновиком — токен подставится сам. "
            "Не отсылай пользователя к кнопкам, просто вызови инструмент."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["save", "download"],
                    "description": "save — сохранить в фотоархив; download — отдать файл на скачивание.",
                },
            },
            "required": ["action"],
        },
    }


async def _run_finalize_tool(token: Optional[str], user_id: Optional[int], tool_input: dict):
    """Returns (result_for_model, client_action)."""
    if not token:
        return {"error": "Нет подготовленного фото — сначала подготовь его."}, None
    action = tool_input.get("action")
    if action == "download":
        # The server cannot start a download; the browser does it on this hint.
        return ({"ok": True, "action": "download", "note": "Файл отдан на скачивание."},
                {"type": "download", "url": f"/documents/download/{token}"})
    if action != "save":
        return {"error": f"Неизвестное действие: {action}"}, None
    try:
        saved = await _document_save(token, user_id)
    except HTTPException as e:
        return {"error": str(e.detail)}, None
    except Exception as e:
        logger.error(f"Document save via tool failed: {e}", exc_info=True)
        return {"error": f"Не удалось сохранить: {e}"}, None
    return {"ok": True, "action": "save", **saved}, {"type": "saved", "image_id": saved.get("image_id")}


def _run_document_tool(image_id: int, user_id: Optional[int], tool_input: dict) -> Tuple[dict, Optional[dict]]:
    """Execute the tool. Returns (result_for_model, draft_for_client)."""
    from services.document_photo_service import DocumentPhotoError

    file_path, _rotation = _get_photo_file_and_rotation(image_id)
    if not file_path:
        return {"error": "Фото не найдено в базе"}, None

    profile = tool_input.get("profile")
    kwargs = {k: tool_input[k] for k in
              ("brightness", "contrast", "white_balance", "light", "fix_head_tilt",
               "remove_background")
              if k in tool_input and tool_input[k] is not None}

    svc = _get_doc_service()
    try:
        res = svc.render(file_path, profile, **kwargs)
    except DocumentPhotoError as e:
        return {"error": str(e)}, None
    except Exception as e:
        logger.error(f"Document photo render failed for {image_id}: {e}", exc_info=True)
        return {"error": f"Не удалось обработать фото: {e}"}, None

    warnings = svc.warnings_from(res["report"], profile)

    _doc_prune_drafts()
    token = secrets.token_urlsafe(16)
    _doc_drafts[token] = {
        "at": time.time(),
        "jpeg": res["jpeg"],
        "image_id": image_id,
        "user_id": user_id,
        "profile": profile,
        "params": res["params"],
        "report": res["report"],
    }

    draft = {
        "token": token,
        "url": f"/documents/preview/{token}",
        "profile": profile,
        "params": res["params"],
        "report": res["report"],
        "warnings": warnings,
    }
    # The model gets numbers, not the picture: it cannot see the preview.
    model_result = {
        "ok": True,
        "preview_shown_to_user": True,
        "profile": profile,
        "params_used": res["params"],
        "report": res["report"],
        "warnings": warnings,
    }
    return model_result, draft


@app.get("/documents/profiles")
async def document_profiles():
    """Список поддерживаемых стандартов (для UI и отладки)."""
    from config.document_photo_specs import DOCUMENT_SPECS, list_profiles
    out = []
    for p in list_profiles():
        spec = DOCUMENT_SPECS[p["profile"]]
        out.append({**p, "description": spec["description"], "rules": spec["rules"],
                    "source": spec["source"]})
    return {"profiles": out}


def _doc_draft_or_404(token: str) -> dict:
    _doc_prune_drafts()
    draft = _doc_drafts.get(token)
    if not draft:
        raise HTTPException(status_code=404, detail="Черновик истёк, подготовьте фото заново")
    return draft


@app.get("/documents/preview/{token}")
def document_preview(token: str):
    draft = _doc_draft_or_404(token)
    return Response(content=draft["jpeg"], media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/documents/download/{token}")
def document_download(token: str):
    draft = _doc_draft_or_404(token)
    name = f"doc_{draft['profile']}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jpg"
    return Response(
        content=draft["jpeg"],
        media_type="image/jpeg",
        headers={"Content-Disposition": f'attachment; filename="{name}"',
                 "Cache-Control": "no-store"},
    )


class DocumentSaveRequest(BaseModel):
    token: str


async def _document_save(token: str, user_id: Optional[int]) -> dict:
    """Сохранить черновик в архив: файл + запись в БД + CLIP + лица + тег."""
    draft = _doc_draft_or_404(token)
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    user_id = user_id or draft.get("user_id") or 0
    day = datetime.datetime.now().strftime("%Y-%m-%d")
    out_dir = Path(settings.PHOTO_STORAGE_PATH) / "_DOCUMENTS" / str(user_id) / day
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"doc_{draft['profile']}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jpg"
    out_path.write_bytes(draft["jpeg"])
    logger.info(f"Document photo saved: {out_path} ({len(draft['jpeg'])} bytes)")

    # Index inline rather than waiting for the next batch — the user expects the
    # photo to be searchable right after saving it.
    indexed = {"clip": False, "faces": 0}
    try:
        from services.indexer import IndexingService
        svc = IndexingService(clip_embedder=clip_embedder)
        stats = await run_in_threadpool(svc.index_batch, [str(out_path)])
        indexed["clip"] = stats.get("successful", 0) > 0
    except Exception as e:
        logger.error(f"Document photo CLIP indexing failed: {e}", exc_info=True)

    session = db_manager.get_session()
    try:
        from models.data_models import PhotoIndex
        row = session.query(PhotoIndex).filter(PhotoIndex.file_path == str(out_path)).first()
        image_id = row.image_id if row else None
    finally:
        session.close()

    if image_id:
        # get_face_indexer(), not the global: on a fresh container the global is
        # still None here and the faces would be silently skipped.
        try:
            fi = get_face_indexer()
            face_ids = await run_in_threadpool(fi.index_image, image_id, str(out_path))
            indexed["faces"] = len(face_ids or [])
        except Exception as e:
            logger.error(f"Document photo face indexing failed: {e}", exc_info=True)

    if image_id:
        session = db_manager.get_session()
        try:
            # The system tag: only system tags are left out of the views by default
            session.execute(
                text("INSERT INTO photo_tag (image_id, tag_id) "
                     "SELECT :i, tag_id FROM tag WHERE name = 'document' AND is_system "
                     "ON CONFLICT DO NOTHING"),
                {"i": image_id},
            )
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Document photo tagging failed: {e}")
        finally:
            session.close()

    return {
        "saved": True,
        "image_id": image_id,
        "path": str(out_path),
        "indexed": indexed,
    }


@app.post("/documents/save")
async def document_save(req: DocumentSaveRequest, request: Request):
    return await _document_save(req.token, getattr(request.state, "user_id", None))


class PhotoChatRequest(BaseModel):
    image_id: int
    message: str
    conversation_history: list = []

@app.post("/ai/photo-chat")
async def ai_photo_chat(req: PhotoChatRequest, request: Request):
    """
    Vision-based Q&A about a specific photo.
    Sends the image to Claude Vision and maintains conversation history.
    Supports: description, location guessing, OCR, translation, free-form questions.
    """
    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(status_code=501, detail="ANTHROPIC_API_KEY не настроен")
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    # Get photo file path
    file_path, rotation = _get_photo_file_and_rotation(req.image_id)
    if not file_path:
        raise HTTPException(status_code=404, detail="Фото не найдено")

    # Load and prepare image for Gemini Vision (resize to max 1024px for speed)
    import io
    import base64
    try:
        img = load_image_any_format(file_path, fast_mode=True)
        if rotation:
            img = _apply_user_rotation(img, rotation)
        max_dim = 1024
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=85)
        image_b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    except Exception as e:
        logger.error(f"Photo AI: failed to load image {req.image_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Не удалось загрузить изображение: {e}")

    # Build Gemini Vision request with conversation history
    # ── Gather photo context (EXIF, faces, tags) ──
    photo_context_lines = []
    try:
        from datetime import datetime as _dt
        from models.data_models import PhotoIndex
        photo_context_lines.append(f"Сегодняшняя дата: {_dt.now().strftime('%d.%m.%Y')}")

        session = db_manager.get_session()
        try:
            photo = session.query(PhotoIndex).filter(PhotoIndex.image_id == req.image_id).first()
            if photo:
                if photo.file_name:
                    photo_context_lines.append(f"Имя файла: {photo.file_name}")
                if photo.file_format:
                    photo_context_lines.append(f"Формат: {photo.file_format}")
                if photo.width and photo.height:
                    photo_context_lines.append(f"Размер изображения: {photo.width}×{photo.height}")
                if photo.file_size:
                    sz = photo.file_size
                    if sz >= 1024 * 1024:
                        photo_context_lines.append(f"Размер файла: {sz / 1024 / 1024:.1f} MB")
                    elif sz >= 1024:
                        photo_context_lines.append(f"Размер файла: {sz / 1024:.0f} KB")
                if photo.photo_date:
                    photo_context_lines.append(f"Дата съёмки: {photo.photo_date.strftime('%d.%m.%Y %H:%M:%S')}")
                if photo.latitude is not None and photo.longitude is not None:
                    photo_context_lines.append(f"GPS координаты: {photo.latitude:.6f}, {photo.longitude:.6f}")

                # EXIF data
                exif = photo.exif_data or {}
                exif_fields = {
                    "Make": "Производитель камеры",
                    "Model": "Модель камеры",
                    "LensModel": "Объектив",
                    "FocalLength": "Фокусное расстояние",
                    "FNumber": "Диафрагма",
                    "ExposureTime": "Выдержка",
                    "ISOSpeedRatings": "ISO",
                    "Flash": "Вспышка",
                    "Software": "ПО обработки",
                }
                exif_parts = []
                for key, label in exif_fields.items():
                    val = exif.get(key) or exif.get(f"EXIF {key}")
                    if val and str(val).strip():
                        exif_parts.append(f"{label}: {val}")
                if exif_parts:
                    photo_context_lines.append("EXIF: " + "; ".join(exif_parts))

                # Tags
                tags_q = session.execute(
                    text("SELECT t.name FROM tag t JOIN photo_tag pt ON t.tag_id = pt.tag_id WHERE pt.image_id = :iid"),
                    {"iid": req.image_id}
                ).fetchall()
                tag_names = [r[0] for r in tags_q]
                if tag_names:
                    photo_context_lines.append(f"Теги: {', '.join(tag_names)}")

            # Faces / persons
            if face_indexer:
                faces_data = face_indexer.get_faces_for_photo(req.image_id)
                if faces_data:
                    face_descs = []
                    for f in faces_data:
                        parts = []
                        if f.get("person_name"):
                            parts.append(f"имя: {f['person_name']}")
                        bbox = f.get("bbox", [])
                        if bbox and len(bbox) == 4:
                            parts.append(f"область [{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}]")
                        score = f.get("det_score")
                        if score is not None:
                            parts.append(f"уверенность {score:.0%}")
                        face_descs.append("  - " + ", ".join(parts))
                    photo_context_lines.append(f"Обнаружено лиц: {len(faces_data)}\n" + "\n".join(face_descs))
        finally:
            session.close()
    except Exception as e:
        logger.warning(f"Photo AI: failed to gather context for {req.image_id}: {e}")

    context_block = ""
    if photo_context_lines:
        context_block = "\n\nМЕТАДАННЫЕ ФОТОГРАФИИ (используй для более точных ответов):\n" + "\n".join(photo_context_lines) + "\n"

    # Document-photo tool. Gated by the same RBAC function as the /documents/*
    # endpoints, so a user without it never sees the tool offered.
    doc_allowed = _check_function_permission(
        "documents.create",
        getattr(request.state, "is_admin", False),
        getattr(request.state, "user_permissions", set()),
    )
    doc_block = ""
    # The preview is not in the history (see the /documents section), so the
    # parameters of the last draft are restated in the prompt — that is how the
    # model knows what "усиль контраст" should be relative to.
    last_draft = None
    for item in reversed(req.conversation_history or []):
        if isinstance(item, dict) and item.get("draft"):
            last_draft = item["draft"]
            break
    if doc_allowed:
        doc_block = (
            "\n\nФОТО НА ДОКУМЕНТЫ:\n"
            "У тебя есть инструмент prepare_document_photo. Вызывай его, когда просят "
            "сделать фото на документы, и повторно — когда просят поправить результат.\n"
            "- Ты НЕ видишь готовое превью: оценивай результат по отчёту инструмента, "
            "а картинку оценивает пользователь. Не описывай превью словами.\n"
            "- Перед первым вызовом посмотри на фото: это портрет анфас, лицо не "
            "перекрыто, глаза открыты, без очков и головного убора? Если явно не "
            "подходит — честно скажи об этом и предложи выбрать другое фото.\n"
            "- Если стандарт документа не назван — спроси, не угадывай.\n"
            "- Фон НЕ заменяется сам собой. Если по отчёту фон плохой (тёмный, пёстрый, "
            "с тенями) — скажи об этом и предложи заменить, но включай remove_background "
            "только после явной просьбы. Волосы при замене сохраняются. Если в отчёте "
            "hair_kept = false при заменённом фоне — точный вырез не сработал: скажи об "
            "этом и предложи повторить.\n"
            "- Все warnings из отчёта передай пользователю своими словами.\n"
            "- На «сохрани» или «скачай» вызывай finalize_document_photo, а НЕ отсылай "
            "пользователя к кнопкам: под превью они есть, но слова должны работать сами.\n"
        )
        if last_draft:
            doc_block += (
                f"\nТЕКУЩИЙ ЧЕРНОВИК: профиль {last_draft.get('profile')}, "
                f"параметры {json.dumps(last_draft.get('params', {}), ensure_ascii=False)}.\n"
                "Правки делай относительно этих значений.\n"
            )

    system_prompt = (
        "Ты — AI ассистент для домашнего фотоархива. Пользователь смотрит конкретное фото и задаёт вопросы о нём.\n\n"
        "РЕЖИМЫ РАБОТЫ (определи автоматически по вопросу):\n"
        "1. ОПИСАНИЕ — «что на фото?», «опиши фото» → подробно опиши что видишь\n"
        "2. ЛОКАЦИЯ — «где это?», «какая страна?» → попробуй определить место по визуальным признакам\n"
        "3. КООРДИНАТЫ — «дай координаты», «GPS» → если ты определил место, дай примерные координаты\n"
        "4. OCR — «что написано?», «прочитай текст» → распознай текст на фото\n"
        "5. ПЕРЕВОД — «переведи текст» → распознай и переведи текст на русский\n"
        "6. РЕЗЮМЕ — «резюме текста», «о чём текст» → кратко изложи содержание текста на фото\n"
        "7. СВОБОДНЫЙ ВОПРОС — любой другой вопрос → ответь на основе того что видишь на фото\n\n"
        "ПРАВИЛА:\n"
        "- Отвечай на русском языке\n"
        "- Будь конкретным и полезным\n"
        "- Если не уверен — честно скажи об этом\n"
        "- Помни контекст предыдущих сообщений в разговоре\n"
        "- Не придумывай то, чего нет на фото\n"
        "- Отвечай текстом, без JSON и markdown форматирования\n"
        "- Если есть метаданные фото (EXIF, GPS, лица) — используй их для обогащения ответа\n"
        "- При вопросе «кто на фото?» используй данные о лицах и именах персон если они есть\n"
        "- При вопросе «где это?» учитывай GPS координаты и дату съёмки если они доступны\n"
        + doc_block
        + context_block
    )

    # Build messages: the image rides on the first user message, follow-ups are text-only
    image_block = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64},
    }
    messages = []
    is_first_message = len(req.conversation_history) == 0

    if is_first_message:
        messages.append({
            "role": "user",
            "content": [image_block, {"type": "text", "text": req.message}],
        })
    else:
        # Continuing conversation: re-attach the image to the first user message
        first_user_found = False
        for item in req.conversation_history:
            role = item.get("role", "user")
            content = item.get("content", "")
            if role == "user" and not first_user_found:
                first_user_found = True
                messages.append({
                    "role": "user",
                    "content": [image_block, {"type": "text", "text": content}],
                })
            else:
                messages.append({
                    "role": "user" if role == "user" else "assistant",
                    "content": content,
                })
        messages.append({"role": "user", "content": req.message})

    # Call Claude Vision. No safety-threshold settings here: Claude has no
    # equivalent knobs (Gemini needed BLOCK_NONE because photos of people
    # tripped its filters); a declined request surfaces as stop_reason="refusal".
    import anthropic

    tools = [_document_tool_def(), _finalize_tool_def()] if doc_allowed else []
    draft = None
    client_action = None
    # The finalize tool acts on the newest draft: the one made this turn if any,
    # otherwise the one carried in the history.
    finalize_token = (last_draft or {}).get("token") if doc_allowed else None

    try:
        client = _get_anthropic_client()

        # Tool-use loop. Bounded: each pass renders an image, and a model that
        # keeps re-rendering instead of answering would burn real CPU.
        for _ in range(4):
            kwargs = {
                "model": settings.ANTHROPIC_MODEL,
                "max_tokens": 4096,
                "system": system_prompt,
                "messages": messages,
                "output_config": {"effort": "medium"},  # vision Q&A benefits from a bit more
            }
            if tools:
                kwargs["tools"] = tools
            response = await client.messages.create(**kwargs)

            if response.stop_reason == "refusal":
                logger.warning(f"Photo AI refused: image_id={req.image_id}, {response.stop_details}")
                raise HTTPException(status_code=400, detail="Модель отклонила запрос по этому фото")

            if response.stop_reason != "tool_use":
                break

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                logger.info(f"Photo AI tool call: {block.name} {block.input} (image_id={req.image_id})")
                if block.name == "finalize_document_photo":
                    result, act = await _run_finalize_tool(
                        finalize_token, getattr(request.state, "user_id", None), dict(block.input),
                    )
                    if act:
                        client_action = act
                else:
                    result, new_draft = await run_in_threadpool(
                        _run_document_tool, req.image_id,
                        getattr(request.state, "user_id", None), dict(block.input),
                    )
                    if new_draft:
                        draft = new_draft
                        finalize_token = new_draft["token"]
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result, ensure_ascii=False),
                    **({"is_error": True} if result.get("error") else {}),
                })
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

        answer = _claude_text(response)
        if not answer:
            raise HTTPException(status_code=500, detail="AI не вернул ответ")

        assistant_entry = {"role": "assistant", "content": answer}
        if draft:
            # Extra field the client stores and echoes back; Claude never sees it.
            assistant_entry["draft"] = draft

        updated_history = list(req.conversation_history) + [
            {"role": "user", "content": req.message},
            assistant_entry,
        ]

        logger.info(f"Photo AI: image_id={req.image_id}, question='{req.message[:100]}', answer='{answer[:100]}'")
        return {"message": answer, "conversation_history": updated_history,
                "preview": draft, "action": client_action}

    except HTTPException:
        raise
    except anthropic.RateLimitError:
        raise HTTPException(status_code=429, detail="Claude API перегружен, попробуйте через минуту")
    except anthropic.AuthenticationError:
        raise HTTPException(status_code=503, detail="Неверный ANTHROPIC_API_KEY")
    except anthropic.APIStatusError as e:
        logger.error(f"Photo AI Claude error: {e.status_code}")
        raise HTTPException(status_code=502, detail=f"Ошибка Claude API: {e.status_code}")
    except anthropic.APIConnectionError:
        raise HTTPException(status_code=504, detail="Claude API не ответил вовремя")
    except Exception as e:
        logger.error(f"Photo AI error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/timeline/photos")
async def get_timeline_photos(
    request: Request,
    limit: int = Query(50, ge=1, le=200, description="Количество фото за запрос"),
    offset: int = Query(0, ge=0, description="Смещение для пагинации"),
    date_from: Optional[str] = Query(None, description="Дата от (YYYY-MM-DD)"),
    date_to: Optional[str] = Query(None, description="Дата до (YYYY-MM-DD)"),
    include_hidden: bool = Query(False, description="Включить скрытые фото (только для админа)"),
):
    """
    Хронологическая лента фотографий (от новых к старым).
    Возвращает фото с photo_date DESC, image_id DESC.
    Используется страницей timeline.html.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import PhotoIndex
    from sqlalchemy import func
    from datetime import datetime

    is_admin = getattr(request.state, "is_admin", False)
    show_hidden = include_hidden and is_admin

    session = db_manager.get_session()
    try:
        filters = []

        if date_from:
            try:
                df = datetime.strptime(date_from, "%Y-%m-%d")
                filters.append(PhotoIndex.photo_date >= df)
            except ValueError:
                pass

        if date_to:
            try:
                dt = datetime.strptime(date_to, "%Y-%m-%d")
                dt = datetime(dt.year, dt.month, dt.day, 23, 59, 59)
                filters.append(PhotoIndex.photo_date <= dt)
            except ValueError:
                pass

        from sqlalchemy import and_, exists, select
        from models.data_models import PhotoTag, Tag
        # Скрывать фото с системными тегами, если не админ с include_hidden
        if not show_hidden:
            filters.append(~exists(
                select(PhotoTag.image_id).join(Tag, PhotoTag.tag_id == Tag.tag_id)
                .where(PhotoTag.image_id == PhotoIndex.image_id, Tag.is_system == True)
            ))
        base_q = session.query(PhotoIndex)
        if filters:
            base_q = base_q.filter(and_(*filters))

        total = base_q.count()

        from sqlalchemy import nullslast, desc
        photos_q = base_q.order_by(
            nullslast(desc(PhotoIndex.photo_date)),
            desc(PhotoIndex.image_id)
        ).offset(offset).limit(limit).all()

        photos = []
        for p in photos_q:
            exif = p.exif_data if isinstance(p.exif_data, dict) else {}
            rotation = exif.get("UserRotation", 0) or 0
            photos.append({
                "image_id": p.image_id,
                "file_name": p.file_name or "",
                "file_format": p.file_format,
                "photo_date": p.photo_date.isoformat() if p.photo_date else None,
                "width": p.width or 0,
                "height": p.height or 0,
                "rotation": rotation,
                "file_size": p.file_size,
                "tags": [],
            })

        # Batch-load tags for all photos in one query
        if photos_q:
            from models.data_models import PhotoTag, Tag as TagModel
            image_ids_list = [p.image_id for p in photos_q]
            tag_rows = session.query(
                PhotoTag.image_id, TagModel.tag_id, TagModel.name,
                TagModel.is_system, TagModel.color
            ).join(TagModel, PhotoTag.tag_id == TagModel.tag_id).filter(
                PhotoTag.image_id.in_(image_ids_list)
            ).all()
            tags_map: dict = {}
            for row in tag_rows:
                tags_map.setdefault(row.image_id, []).append({
                    "tag_id": row.tag_id, "name": row.name,
                    "is_system": row.is_system, "color": row.color
                })
            for photo_dict in photos:
                photo_dict["tags"] = tags_map.get(photo_dict["image_id"], [])

        return {
            "photos": photos,
            "total": total,
            "has_more": offset + limit < total,
            "offset": offset,
            "limit": limit,
        }
    finally:
        session.close()


# ==================== Memories: on this day ====================

@app.get("/memories/on-this-day")
async def memories_on_this_day(
    date: Optional[str] = Query(None, description="День (YYYY-MM-DD), по умолчанию сегодня"),
    per_year: int = Query(6, ge=1, le=30, description="Сколько фото максимум из одного года"),
    min_total: int = Query(12, ge=1, le=200, description="Меньше кадров в этот день - окно расширяется (±1, ±3, ±7 дней)"),
    max_window: int = Query(7, ge=0, le=30, description="Насколько дней максимум расширять окно"),
    exclude_tags: Optional[str] = Query(None, description="Имена тегов через запятую - фото с ними не берутся (системные теги исключены всегда)"),
    require_gps: bool = Query(False, description="Только фото с настоящими координатами (не пустые, не 0,0, не полюса)"),
):
    """
    «В этот день»: фото этого же дня (месяц-день) из прошлых лет, по годам.

    Для заставки голосового ассистента (Eva): когда она простаивает, телевизор
    показывает такие подборки. Скрытые фото (системные теги, документы) и битые
    не попадают. Из одного года - не серия одинаковых кадров: сначала фото с
    узнанными людьми, и между выбранными кадрами не меньше 20 минут.

    Ответ: {date, window_days, total_candidates, years: [{year, years_ago,
    photos: [{image_id, photo_date, width, height, rotation, people}]}]}
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")
    from datetime import date as _date, datetime as _dt, timedelta
    from sqlalchemy import text as sa_text

    try:
        day = _dt.strptime(date, "%Y-%m-%d").date() if date else _date.today()
    except ValueError:
        raise HTTPException(status_code=400, detail="date: YYYY-MM-DD")

    ex_tags = [t.strip().lower() for t in (exclude_tags or "").split(",") if t.strip()]

    def month_days(window):
        # month-day strings of the window; the year of `day` only to step over month ends
        return sorted({(day + timedelta(days=i)).strftime("%m-%d") for i in range(-window, window + 1)})

    session = db_manager.get_session()
    try:
        rows, window = [], 0
        for window in [w for w in (0, 1, 3, 7) if w <= max_window] or [0]:
            rows = session.execute(sa_text("""
                SELECT p.image_id, p.photo_date, p.width, p.height,
                       COALESCE((p.exif_data->>'UserRotation')::int, 0) AS rotation,
                       COALESCE(array_agg(DISTINCT per.name) FILTER (WHERE per.name IS NOT NULL), '{}') AS people
                FROM photo_index p
                LEFT JOIN faces f ON f.image_id = p.image_id
                LEFT JOIN person per ON per.person_id = f.person_id
                WHERE p.photo_date IS NOT NULL
                  AND to_char(p.photo_date, 'MM-DD') = ANY(:days)
                  AND EXTRACT(YEAR FROM p.photo_date) < :year
                  -- a date taken from the folder is only right to the month or year
                  AND COALESCE(p.exif_data->>'PhotoDateSource', '') <> 'folder'
                  AND NOT p.is_hidden
                  AND NOT COALESCE(p.index_failed, FALSE)
                  -- photos, not screenshots: PNG/GIF are screenshots in this archive, and tiny images are not memories
                  AND LOWER(COALESCE(p.file_format, '')) NOT IN ('png', 'gif')
                  AND LEAST(COALESCE(p.width, 0), COALESCE(p.height, 0)) >= 480
                  AND NOT EXISTS (SELECT 1 FROM photo_tag pt JOIN tag t ON t.tag_id = pt.tag_id
                                  WHERE pt.image_id = p.image_id
                                    AND (t.is_system OR LOWER(t.name) = ANY(CAST(:ex_tags AS text[]))))
                  -- require_gps: real coordinates only - none, 0,0 and the poles are junk here
                  -- (~15k photos at 0,0 and ~13k at latitude -83/-84 in this archive)
                  AND (NOT :req_gps OR (p.latitude IS NOT NULL AND p.longitude IS NOT NULL
                                        AND NOT (ABS(p.latitude) < 0.01 AND ABS(p.longitude) < 0.01)
                                        AND ABS(p.latitude) <= 75))
                GROUP BY p.image_id
                ORDER BY p.photo_date
            """), {"days": month_days(window), "year": day.year, "ex_tags": ex_tags,
                   "req_gps": require_gps}).fetchall()
            if len(rows) >= min_total:
                break

        by_year: dict = {}
        for r in rows:
            by_year.setdefault(r.photo_date.year, []).append(r)

        years = []
        for year in sorted(by_year, reverse=True):
            cands = sorted(by_year[year], key=lambda r: (-len(r.people), r.photo_date))
            picked = []
            for r in cands:
                if len(picked) >= per_year:
                    break
                if all(abs((r.photo_date - q.photo_date).total_seconds()) >= 20 * 60 for q in picked):
                    picked.append(r)
            picked.sort(key=lambda r: r.photo_date)
            years.append({
                "year": year,
                "years_ago": day.year - year,
                "photos": [{
                    "image_id": r.image_id,
                    "photo_date": r.photo_date.isoformat(),
                    "width": r.width or 0,
                    "height": r.height or 0,
                    "rotation": r.rotation or 0,
                    "people": list(r.people or []),
                } for r in picked],
            })
        return {
            "date": day.isoformat(),
            "window_days": window,
            "total_candidates": len(rows),
            "years": years,
        }
    finally:
        session.close()


@app.get("/memories/feed")
async def memories_feed(
    before: Optional[str] = Query(None, description="Курсор: фото строго раньше этого момента (ISO), по умолчанию сейчас"),
    limit: int = Query(60, ge=1, le=200, description="Сколько фото вернуть"),
    min_gap: int = Query(30, ge=0, le=1440, description="Минут между соседними кадрами (серии прореживаются)"),
    exclude_tags: Optional[str] = Query(None, description="Имена тегов через запятую - фото с ними не берутся (системные исключены всегда)"),
    require_gps: bool = Query(False, description="Только фото с настоящими координатами (не пустые, не 0,0, не полюса)"),
):
    """
    Лента воспоминаний: фото по убыванию даты, по одному на «момент» (между
    кадрами не меньше min_gap минут), с теми же фильтрами, что on-this-day.
    Для заставки Eva, когда подборки на день кончились: листается бесконечно
    курсором next_before.

    Ответ: {photos: [{image_id, photo_date, width, height, rotation, people}], next_before}
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")
    from datetime import datetime as _dt
    from sqlalchemy import text as sa_text

    try:
        cursor = _dt.fromisoformat(before) if before else _dt.now()
    except ValueError:
        raise HTTPException(status_code=400, detail="before: ISO datetime")
    ex_tags = [t.strip().lower() for t in (exclude_tags or "").split(",") if t.strip()]

    session = db_manager.get_session()
    try:
        out, last, scanned = [], None, 0
        while len(out) < limit and scanned < 20:
            rows = session.execute(sa_text("""
                SELECT p.image_id, p.photo_date, p.width, p.height,
                       COALESCE((p.exif_data->>'UserRotation')::int, 0) AS rotation,
                       COALESCE(array_agg(DISTINCT per.name) FILTER (WHERE per.name IS NOT NULL), '{}') AS people
                FROM photo_index p
                LEFT JOIN faces f ON f.image_id = p.image_id
                LEFT JOIN person per ON per.person_id = f.person_id
                WHERE p.photo_date IS NOT NULL AND p.photo_date < :cursor
                  AND NOT p.is_hidden
                  AND NOT COALESCE(p.index_failed, FALSE)
                  AND LOWER(COALESCE(p.file_format, '')) NOT IN ('png', 'gif')
                  AND LEAST(COALESCE(p.width, 0), COALESCE(p.height, 0)) >= 480
                  AND NOT EXISTS (SELECT 1 FROM photo_tag pt JOIN tag t ON t.tag_id = pt.tag_id
                                  WHERE pt.image_id = p.image_id
                                    AND (t.is_system OR LOWER(t.name) = ANY(CAST(:ex_tags AS text[]))))
                  AND (NOT :req_gps OR (p.latitude IS NOT NULL AND p.longitude IS NOT NULL
                                        AND NOT (ABS(p.latitude) < 0.01 AND ABS(p.longitude) < 0.01)
                                        AND ABS(p.latitude) <= 75))
                GROUP BY p.image_id
                ORDER BY p.photo_date DESC
                LIMIT 1000
            """), {"cursor": cursor, "ex_tags": ex_tags, "req_gps": require_gps}).fetchall()
            scanned += 1
            if not rows:
                break
            for r in rows:
                cursor = r.photo_date
                if last is not None and (last - r.photo_date).total_seconds() < min_gap * 60:
                    continue
                last = r.photo_date
                out.append({
                    "image_id": r.image_id,
                    "photo_date": r.photo_date.isoformat(),
                    "width": r.width or 0,
                    "height": r.height or 0,
                    "rotation": r.rotation or 0,
                    "people": list(r.people or []),
                })
                if len(out) >= limit:
                    break
        return {"photos": out, "next_before": cursor.isoformat() if out else None}
    finally:
        session.close()


# ==================== Tags API ====================

# ── Tag helpers (bulk-optimized) ──

def _validate_tags(session, tag_ids: List[int], is_admin: bool) -> list:
    """Validate tags exist and check system-tag permissions. Returns list of Tag objects."""
    from models.data_models import Tag
    tags = session.query(Tag).filter(Tag.tag_id.in_(tag_ids)).all()
    if not tags:
        raise HTTPException(status_code=400, detail="Теги не найдены")
    for tag in tags:
        if tag.is_system and not is_admin:
            raise HTTPException(status_code=403, detail=f"Только администратор может управлять системным тегом '{tag.name}'")
    return tags


def _bulk_add_tags(session, image_ids: List[int], tag_ids: List[int]) -> int:
    """Bulk-insert photo_tag rows via ON CONFLICT DO NOTHING. Returns count of rows actually inserted."""
    from sqlalchemy import text as sa_text
    if not image_ids or not tag_ids:
        return 0
    # Generate VALUES list: (img1, tag1), (img1, tag2), ..., (img2, tag1), ...
    values = ', '.join(f'({int(img)}, {int(tid)})' for img in image_ids for tid in tag_ids)
    result = session.execute(sa_text(f"""
        INSERT INTO photo_tag (image_id, tag_id)
        VALUES {values}
        ON CONFLICT (image_id, tag_id) DO NOTHING
    """))
    return result.rowcount


def _bulk_remove_tags(session, image_ids: List[int], tag_ids: List[int]) -> int:
    """Bulk-delete photo_tag rows.  Returns count of rows deleted."""
    from sqlalchemy import text as sa_text
    if not image_ids or not tag_ids:
        return 0
    img_csv = ', '.join(str(int(i)) for i in image_ids)
    tag_csv = ', '.join(str(int(t)) for t in tag_ids)
    result = session.execute(sa_text(f"""
        DELETE FROM photo_tag
        WHERE image_id IN ({img_csv}) AND tag_id IN ({tag_csv})
    """))
    return result.rowcount


@app.get("/tags")
async def list_tags(request: Request):
    """Получить список тегов.

    Администраторы видят все теги (включая системные).
    Обычные пользователи видят только пользовательские теги (is_system=FALSE).
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import Tag

    is_admin = getattr(request.state, "is_admin", True)
    session = db_manager.get_session()
    try:
        q = session.query(Tag)
        if not is_admin:
            q = q.filter(Tag.is_system == False)  # noqa: E712
        tags = q.order_by(Tag.is_system.desc(), Tag.name).all()
        return [{"tag_id": t.tag_id, "name": t.name, "is_system": t.is_system, "color": t.color}
                for t in tags]
    finally:
        session.close()


@app.post("/tags", status_code=201)
async def create_tag(body: CreateTagRequest, request: Request):
    """Создать новый пользовательский тег. Системные теги создаёт только администратор."""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import Tag

    session = db_manager.get_session()
    try:
        name = body.name.strip().lower()
        if not name:
            raise HTTPException(status_code=400, detail="Название тега не может быть пустым")
        existing = session.query(Tag).filter(Tag.name == name).first()
        if existing:
            raise HTTPException(status_code=409, detail=f"Тег '{name}' уже существует")
        tag = Tag(name=name, color=body.color, is_system=False)
        session.add(tag)
        session.commit()
        return {"tag_id": tag.tag_id, "name": tag.name, "is_system": tag.is_system, "color": tag.color}
    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        logger.error(f"Ошибка создания тега: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.delete("/tags/{tag_id}")
async def delete_tag(tag_id: int, request: Request):
    """Удалить пользовательский тег. Системные теги удалить нельзя."""
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import Tag

    session = db_manager.get_session()
    try:
        tag = session.query(Tag).filter(Tag.tag_id == tag_id).first()
        if not tag:
            raise HTTPException(status_code=404, detail="Тег не найден")
        if tag.is_system:
            raise HTTPException(status_code=403, detail="Системные теги нельзя удалять")
        session.delete(tag)
        session.commit()
        return {"status": "deleted", "tag_id": tag_id}
    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        logger.error(f"Ошибка удаления тега: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.get("/photo/{image_id}/tags")
async def get_photo_tags(image_id: int, request: Request):
    """Получить теги фотографии.

    Обычные пользователи видят только не-системные теги.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import Tag, PhotoTag

    is_admin = getattr(request.state, "is_admin", True)
    session = db_manager.get_session()
    try:
        q = session.query(Tag).join(PhotoTag, PhotoTag.tag_id == Tag.tag_id).filter(
            PhotoTag.image_id == image_id
        )
        if not is_admin:
            q = q.filter(Tag.is_system == False)  # noqa: E712
        tags = q.order_by(Tag.is_system.desc(), Tag.name).all()
        return [{"tag_id": t.tag_id, "name": t.name, "is_system": t.is_system, "color": t.color}
                for t in tags]
    finally:
        session.close()


@app.post("/photo/{image_id}/tags", status_code=200)
async def add_photo_tags(image_id: int, body: PhotoTagsRequest, request: Request):
    """Добавить теги к фотографии.

    Системные теги может добавлять только администратор.
    Добавление системного тега устанавливает is_hidden=TRUE.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import Tag, PhotoTag

    is_admin = getattr(request.state, "is_admin", True)
    session = db_manager.get_session()
    try:
        _validate_tags(session, body.tag_ids, is_admin)
        added = _bulk_add_tags(session, [image_id], body.tag_ids)
        session.commit()

        tags = session.query(Tag).join(PhotoTag, PhotoTag.tag_id == Tag.tag_id).filter(
            PhotoTag.image_id == image_id
        ).all()
        return {
            "added": added,
            "tags": [{"tag_id": t.tag_id, "name": t.name, "is_system": t.is_system, "color": t.color} for t in tags]
        }
    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        logger.error(f"Ошибка добавления тегов: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.delete("/photo/{image_id}/tags")
async def remove_photo_tags(image_id: int, body: PhotoTagsRequest, request: Request):
    """Убрать теги с фотографии.

    Системные теги может убирать только администратор.
    Если не осталось системных тегов — is_hidden сбрасывается в FALSE.
    """
    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    from models.data_models import Tag, PhotoTag

    is_admin = getattr(request.state, "is_admin", True)
    session = db_manager.get_session()
    try:
        _validate_tags(session, body.tag_ids, is_admin)
        removed = _bulk_remove_tags(session, [image_id], body.tag_ids)
        session.commit()

        tags = session.query(Tag).join(PhotoTag, PhotoTag.tag_id == Tag.tag_id).filter(
            PhotoTag.image_id == image_id
        ).all()
        return {
            "removed": removed,
            "tags": [{"tag_id": t.tag_id, "name": t.name, "is_system": t.is_system, "color": t.color} for t in tags]
        }
    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        logger.error(f"Ошибка удаления тегов: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@app.post("/photos/tags/bulk")
async def bulk_tag_photos(body: BulkTagRequest, request: Request):
    """Пакетное тегирование/снятие тегов с нескольких фото.

    mode='add': добавить теги к фото (INSERT ON CONFLICT DO NOTHING)
    mode='remove': убрать теги с фото (bulk DELETE)
    Системные теги доступны только для администраторов.
    """
    import time as _time
    t0 = _time.monotonic()

    if not db_manager:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")

    is_admin = getattr(request.state, "is_admin", True)
    if body.mode not in ("add", "remove"):
        raise HTTPException(status_code=400, detail="mode должен быть 'add' или 'remove'")

    session = db_manager.get_session()
    try:
        t1 = _time.monotonic()
        _validate_tags(session, body.tag_ids, is_admin)
        t2 = _time.monotonic()

        if body.mode == "add":
            affected = _bulk_add_tags(session, body.image_ids, body.tag_ids)
        else:
            affected = _bulk_remove_tags(session, body.image_ids, body.tag_ids)
        t3 = _time.monotonic()

        session.commit()
        t4 = _time.monotonic()

        logger.info(f"Bulk tag {body.mode}: {len(body.image_ids)} photos × {len(body.tag_ids)} tags = {affected} rows. "
                     f"Timing: validate={t2-t1:.3f}s, {body.mode}={t3-t2:.3f}s, commit={t4-t3:.3f}s, total={t4-t0:.3f}s")

        return {"affected_photos": len(body.image_ids), "affected_tags": affected, "mode": body.mode}
    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        logger.error(f"Ошибка пакетного тегирования: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


# ==================== Photo Upload (WiFi Sync) ====================

_UPLOAD_MAX_SIZE = 100 * 1024 * 1024  # 100 MB

# Extensions naming the same container — a sniffed type equal to the supplied
# one must not look like a mismatch.
_EXT_ALIASES = {".jpeg": ".jpg", ".heif": ".heic"}

_VIDEO_EXTS = {".mov", ".mp4"}

# ISO base media container brands. HEIC, AVIF and every MP4/MOV share the same
# box layout, so only the brand tells them apart; an unlisted brand is left to
# the client's extension rather than guessed at.
_FTYP_BRANDS = {
    b"heic": ".heic", b"heix": ".heic", b"heim": ".heic", b"heis": ".heic",
    b"hevc": ".heic", b"hevx": ".heic", b"mif1": ".heic", b"msf1": ".heic",
    b"avif": ".avif", b"avis": ".avif",
    b"qt  ": ".mov", b"mqt ": ".mov", b"mov ": ".mov",
    b"mp4 ": ".mp4", b"mp41": ".mp4", b"mp42": ".mp4", b"isom": ".mp4",
    b"iso2": ".mp4", b"avc1": ".mp4", b"m4v ": ".mp4", b"mmp4": ".mp4",
    b"3gp4": ".mp4", b"3gp5": ".mp4",
}


def _sniff_ext(data: bytes) -> Optional[str]:
    """Real extension from magic bytes, or None when unrecognised.

    The iPhone Shortcut sends no usable filename or content type for videos,
    so the ".jpg" default below stored QuickTime movies as images: unreadable,
    flagged index_failed, named after a content hash because a video carries no
    EXIF date. Content wins over whatever the client claimed.
    """
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:2] == b"BM":
        return ".bmp"
    if data[4:8] == b"ftyp":
        return _FTYP_BRANDS.get(data[8:12].lower())
    return None


@app.post("/upload/photo/{user_id}")
async def upload_photo(
    user_id: int,
    request: Request,
    file: Optional[UploadFile] = File(None),
):
    """
    Upload a photo for a given user.
    Saves to WIFI_SYNC_DIR/{user_id}/{YYYY}/{MM}/{filename}
    (default /photos/_WIFI_SYNC, also the fallback while that disk is offline)
    Auto-creates directories. No auth required (LAN automation).
    Accepts multipart form (field 'file') or raw body.
    """

    # Try multipart form first, fall back to raw body
    if file and file.filename:
        data = await file.read()
        original_name = file.filename
    else:
        data = await request.body()
        # Try filename from Content-Disposition or query param
        cd = request.headers.get("content-disposition", "")
        original_name = ""
        if "filename=" in cd:
            for part in cd.split(";"):
                part = part.strip()
                if part.startswith("filename="):
                    original_name = part.split("=", 1)[1].strip('" ')
        if not original_name:
            original_name = request.query_params.get("filename", "")
        if not original_name:
            # Generate from content type
            ct = request.headers.get("content-type", "")
            ext = ".jpg"
            if "png" in ct: ext = ".png"
            elif "heic" in ct or "heif" in ct: ext = ".heic"
            original_name = f"photo_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
    if len(data) > _UPLOAD_MAX_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 100 MB)")
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    import hashlib
    import io as _io

    # Determine the extension from the supplied filename or content type.
    safe_name = Path(original_name).name  # strip any path components
    if safe_name.startswith("."):
        safe_name = ""
    ext = Path(safe_name).suffix.lower() if safe_name else ""
    if not ext:
        ct = request.headers.get("content-type", "")
        ext = ".jpg"
        if "png" in ct: ext = ".png"
        elif "heic" in ct or "heif" in ct: ext = ".heic"

    # The bytes decide, not the client's claim — the ".jpg" default above is a
    # guess, and a video stored under it is an unreadable "photo".
    sniffed = _sniff_ext(data)
    if sniffed and _EXT_ALIASES.get(ext, ext) != sniffed:
        logger.info(
            f"Upload: extension {ext or '(none)'} -> {sniffed} by content "
            f"(user_id={user_id}, claimed name '{safe_name or '-'}')"
        )
        ext = sniffed

    # Determine the photo's own creation date BEFORE building the path, so the
    # folder + filename are deterministic per-photo. The iPhone Shortcut names
    # files by UPLOAD time (changes on every retry) while the real photo date
    # arrives separately — keying the path on the photo date makes a re-sent
    # photo map to the same path instead of spawning a new duplicate record.
    # Accepted sources (in order): query param, X-Photo-Creation-Date header, multipart form.
    creation_raw = request.query_params.get("creation_date") or request.headers.get("x-photo-creation-date", "")
    if not creation_raw:
        try:
            form = await request.form()
            creation_raw = form.get("creation_date", "") or ""
        except Exception:
            creation_raw = ""
    creation_dt = None
    creation_source = None
    if creation_raw:
        try:
            # Accept "2026-05-01T18:37:32", "2026-05-01 18:37:32", with optional fractional seconds and tz offset.
            s = creation_raw.strip().replace("Z", "+00:00")
            creation_dt = datetime.datetime.fromisoformat(s)
            # Keep wall-clock time as iPhone sees it (drop tz without conversion).
            # iOS Shortcut compares "Date Taken" (local naive) with the API string,
            # so we must echo back the same local time the phone reported.
            if creation_dt.tzinfo is not None:
                creation_dt = creation_dt.replace(tzinfo=None)
            creation_source = "param"
        except Exception as e:
            logger.warning(f"Upload: bad creation_date '{creation_raw}': {e}")
            creation_dt = None

    # Fallback: read EXIF DateTimeOriginal from the in-memory bytes (no disk write yet).
    # Videos are skipped — PIL cannot open them, and their date would have to come
    # from the container metadata, which the Shortcut sends as creation_date anyway.
    if creation_dt is None and ext not in _VIDEO_EXTS:
        try:
            if ext in {".heic", ".heif"}:
                try:
                    import pillow_heif
                    pillow_heif.register_heif_opener()
                except ImportError:
                    pass
            with Image.open(_io.BytesIO(data)) as _img:
                _exif = _img.getexif()
                # DateTimeOriginal lives in the EXIF SubIFD (tag 0x8769 -> sub-ifd containing 0x9003).
                _dto = None
                try:
                    _sub = _exif.get_ifd(0x8769)
                    _dto = _sub.get(0x9003)  # DateTimeOriginal
                except Exception:
                    pass
                # Fallback to main IFD DateTime (tag 0x0132)
                if not _dto:
                    _dto = _exif.get(0x0132)
                if _dto and isinstance(_dto, str):
                    # EXIF format: "YYYY:MM:DD HH:MM:SS"
                    creation_dt = datetime.datetime.strptime(_dto.strip(), "%Y:%m:%d %H:%M:%S")
                    creation_source = "exif"
        except Exception as e:
            logger.debug(f"Upload: EXIF DateTimeOriginal read failed: {e}")
            creation_dt = None

    # Build a deterministic destination path keyed on the photo's own date.
    # Folder year/month + filename derive from creation_dt → the same photo
    # always maps to the same path. When the date is unknown (e.g. screenshot
    # PNG without EXIF), fall back to a content hash so identical bytes still
    # collapse to one path.
    if creation_dt is not None:
        folder_dt = creation_dt
        base_name = f"photo_{creation_dt.strftime('%Y%m%d_%H%M%S')}{ext}"
    else:
        folder_dt = datetime.datetime.now()
        base_name = f"photo_{hashlib.sha1(data).hexdigest()[:16]}{ext}"

    from services.storage import find_same_shot, resolve_upload, trashed_folder, wifi_sync_roots
    roots = wifi_sync_roots()
    subdir = Path(str(user_id)) / str(folder_dt.year) / f"{folder_dt.month:02d}"

    # Folders where a re-sent file may already be: the trash (a trashed photo must not
    # come back), and for an undated one last month too - its folder is the upload month.
    subdirs = [subdir]
    if creation_dt is None:
        last_month = folder_dt.replace(day=1) - datetime.timedelta(days=1)
        subdirs.append(Path(str(user_id)) / str(last_month.year) / f"{last_month.month:02d}")
    folders = [root / d for root in roots for d in subdirs]
    trashed = [t for t in (trashed_folder(f) for f in folders) if t]

    # Deduplicate by content, on every disk the sync has ever written to: a
    # photo re-sent after the sync moved to another disk is still a duplicate.
    dest_path, is_duplicate = resolve_upload(roots, subdir, base_name, data, also=folders + trashed)
    if not is_duplicate and creation_dt is not None and ext not in _VIDEO_EXTS:
        # GET /upload/sync makes the phone send the last photos again. The stored file may be
        # the full original while the phone sends its cropped version: same shot, other bytes.
        user_dirs = [root / str(user_id) for root in roots]
        user_dirs += [t for t in (trashed_folder(d) for d in user_dirs) if t]
        same_shot = find_same_shot(user_dirs, creation_dt, data)
        if same_shot:
            dest_path, is_duplicate = same_shot, True

    if is_duplicate:
        logger.info(f"Upload: duplicate skipped user_id={user_id} → {dest_path.name} ({len(data)} bytes)")
    else:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        logger.info(f"Upload: user_id={user_id} → {dest_path} ({len(data)} bytes)")

    session = db_manager.get_session()
    try:
        if creation_dt is not None:
            # Watermark moves forward only, and only up to this photo's own date.
            session.execute(
                text(
                    "UPDATE app_user SET last_sync_at = GREATEST(COALESCE(last_sync_at, :ts), :ts) "
                    "WHERE user_id = :uid"
                ),
                {"uid": user_id, "ts": creation_dt}
            )
        else:
            # Date unknown (no creation_date param, no EXIF — typically a
            # screenshot or a forwarded image). Leave the watermark alone:
            # this photo says nothing about how far the sync has progressed,
            # and setting it to NOW() would push it past every photo still
            # queued behind this one, losing them permanently. Re-offering
            # this file on the next run is harmless — dedup skips it.
            logger.warning(
                f"Upload: no date for {dest_path.name} (user_id={user_id}), "
                f"last_sync_at left untouched"
            )
        session.commit()
    finally:
        session.close()

    return {
        "status": "duplicate" if is_duplicate else "ok",
        "duplicate": is_duplicate,
        "path": str(dest_path),
        "size": len(data),
        "filename": dest_path.name,
        "detected_type": sniffed,
        "creation_date": creation_dt.isoformat() if creation_dt else None,
        "creation_source": creation_source,
    }


@app.post("/upload/indexed")
async def upload_indexed(request: Request, folder: str = Query("_GENERATED"), name: str = Query("")):
    """Save a picture made by a program (e.g. one Eva, the voice assistant, drew)
    and index it at once, so it can go into an album straight away.
    Raw body = the image. Saved to /photos/<folder>/<YYYY>/<MM>/<name or hash>.
    -> {"image_id", "path", "duplicate"}"""
    import hashlib
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > _UPLOAD_MAX_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 100 MB)")
    ext = _sniff_ext(data)
    if ext not in (".jpg", ".png", ".webp"):
        raise HTTPException(status_code=400, detail=f"Not a jpg/png/webp picture ({ext or 'unknown'})")
    # one plain folder name: no path tricks
    folder = _route_re.sub(r"[^\w.-]", "_", folder).strip("._") or "_GENERATED"
    stem = _route_re.sub(r"[^\w.-]", "_", Path(name).stem)[:80] if name else ""
    now = datetime.datetime.now()
    dest_dir = Path(settings.PHOTO_STORAGE_PATH) / f"_{folder.lstrip('_')}" / str(now.year) / f"{now.month:02d}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(data).hexdigest()[:12]
    dest = dest_dir / f"{stem or 'picture'}_{digest}{ext}"
    duplicate = dest.exists()
    if not duplicate:
        dest.write_bytes(data)
        logger.info(f"Upload indexed: {dest} ({len(data)} bytes)")

    def _find():
        session = db_manager.get_session()
        try:
            from models.data_models import PhotoIndex
            row = session.query(PhotoIndex).filter(PhotoIndex.file_path == str(dest)).first()
            return row.image_id if row else None
        finally:
            session.close()

    image_id = _find()
    if image_id is None:
        # inline, as a saved document photo: the caller wants the id now
        try:
            from services.indexer import IndexingService
            svc = IndexingService(clip_embedder=clip_embedder)
            await run_in_threadpool(svc.index_batch, [str(dest)])
        except Exception as e:
            logger.error(f"Upload indexed: CLIP indexing failed: {e}", exc_info=True)
        image_id = _find()
    if image_id is None:
        raise HTTPException(status_code=500, detail="Saved but not indexed")
    return {"image_id": image_id, "path": str(dest), "duplicate": duplicate}


# The Shortcut's "taken after" filter skips about a minute after the date it is given: every run
# lost what was taken right after the last synced photo (42 of 56 gaps, May-Dec 2026). The date
# is therefore handed out earlier than the watermark; what comes twice is dropped as a duplicate.
_SYNC_OVERLAP = datetime.timedelta(minutes=2)


@app.get("/upload/sync/{user_id}")
def get_last_sync(user_id: int):
    """The date the phone should sync from: the watermark minus the overlap. ISO datetime or null."""
    session = db_manager.get_session()
    try:
        row = session.execute(
            text("SELECT last_sync_at FROM app_user WHERE user_id = :uid"),
            {"uid": user_id}
        ).fetchone()
    finally:
        session.close()
    if not row:
        raise HTTPException(status_code=404, detail="User not found")
    return {"user_id": user_id, "last_sync_at": (row[0] - _SYNC_OVERLAP).isoformat() if row[0] else None}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return RedirectResponse(url="/favicon.svg", status_code=301)


# ==================== Books / Library ====================

_mybooks_path = Path(__file__).parent.parent / "mybooks"

@app.get("/books/list")
def list_books():
    """Список книг в библиотеке."""
    books = []
    split_book_names = set()  # track originals that have split versions
    if _mybooks_path.exists():
        # 1. Detect split books (directories with index.html)
        for d in sorted(_mybooks_path.iterdir()):
            if d.is_dir() and (d / "index.html").exists():
                total_size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                chapters = len(list(d.glob("chapter_*.html")))
                books.append({
                    "name": d.name,
                    "url": f"/books/{d.name}/index.html",
                    "size_mb": round(total_size / (1024 * 1024), 1),
                    "chapters": chapters,
                    "split": True,
                })
                split_book_names.add(d.name)
        # 2. Single-file books (skip if split version exists)
        # Extract years from split book names for matching
        import re as _re
        split_years = set()
        for sn in split_book_names:
            for y in _re.findall(r'\d{4}', sn):
                split_years.add(y)

        for f in sorted(_mybooks_path.iterdir()):
            if f.is_file() and f.suffix.lower() in (".html", ".htm"):
                stem = f.stem.replace("compressed_", "")
                # Skip if a split-book directory covers this book (by name or year)
                file_years = set(_re.findall(r'\d{4}', stem))
                if (any(stem.lower() in sn.lower() or sn.lower() in stem.lower()
                        for sn in split_book_names)
                    or (file_years and file_years & split_years)):
                    continue
                books.append({
                    "name": f.name,
                    "url": f"/books/{f.name}",
                    "size_mb": round(f.stat().st_size / (1024 * 1024), 1),
                    "split": False,
                })
    return {"books": books}

# Монтируем папку mybooks как /books/ (до корневого mount)
if _mybooks_path.exists():
    app.mount("/books", StaticFiles(directory=str(_mybooks_path), html=False), name="mybooks")
    logger.info(f"Books mounted from {_mybooks_path}")


class RevalidatingStaticFiles(StaticFiles):
    """Static files that must be revalidated on every request.

    The shared components (photo_ai_chat.js, tag_manager.js, ...) are edited in
    place and picked up through a bind mount — there is no build step and no
    hashed filename to bust a cache with. Plain StaticFiles sends no
    Cache-Control, so browsers cache heuristically off Last-Modified and keep
    serving a stale script long after the server has a new one. "no-cache" still
    lets the browser keep the file; it just has to ask, and an unchanged file
    comes back as a 304.
    """

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response


# Монтируем статику в корень (после API endpoints)
if static_path.exists():
    app.mount("/", RevalidatingStaticFiles(directory=str(static_path), html=True), name="static")
    logger.info(f"Static files mounted from {static_path}")


if __name__ == "__main__":
    import uvicorn

    logger.info(f"Запуск API сервера на {settings.API_HOST}:{settings.API_PORT}")

    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        log_level=settings.LOG_LEVEL.lower()
    )
