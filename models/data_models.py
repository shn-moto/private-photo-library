"""Модели данных для сервиса индексации"""

from datetime import datetime, date
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field
from sqlalchemy import Column, Integer, String, Float, DateTime, Date, JSON, Index, Text, ForeignKey, Boolean, BigInteger, CheckConstraint, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector

Base = declarative_base()

# Размерности эмбиддингов
CLIP_EMBEDDING_DIM = 1152  # SigLIP so400m (legacy, для обратной совместимости)

# Маппинг моделей на колонки БД
CLIP_MODEL_COLUMNS = {
    "Mistral": "clip_embedding_mistral",
    "ViT-B/32": "clip_embedding_vit_b32",
    "ViT-B/16": "clip_embedding_vit_b16",
    "ViT-L/14": "clip_embedding_vit_l14",
    "SigLIP": "clip_embedding_siglip",
}

CLIP_MODEL_DIMS = {
    "Mistral": 1024,
    "ViT-B/32": 512,
    "ViT-B/16": 512,
    "ViT-L/14": 768,
    "SigLIP": 1152,
}

# Face embedding dimensions
FACE_EMBEDDING_DIM = 512  # InsightFace buffalo_l model


# ==================== Pydantic модели ====================


class ImageMetadata(BaseModel):
    """Метаданные об изображении"""
    image_id: Optional[int] = None
    file_path: str
    file_name: str
    file_size: int
    file_format: str  # heic, jpg, png, etc

    # Дата и время
    created_at: datetime = Field(default_factory=datetime.now)
    modified_at: datetime = Field(default_factory=datetime.now)
    photo_date: Optional[datetime] = None  # Дата съемки из EXIF

    # Размеры
    width: int
    height: int

    # CLIP embedding
    clip_embedding: Optional[List[float]] = None

    # Дополнительные метаданные
    exif_data: Optional[Dict[str, Any]] = None


class SearchRequest(BaseModel):
    """Запрос для поиска"""
    query_type: str  # "text", "image", "face"
    query: Union[str, bytes]  # текст или путь/данные изображения
    top_k: int = 10
    similarity_threshold: float = 0.5


# ==================== Face & Person Pydantic Models ====================


class FaceInfo(BaseModel):
    """Информация о лице на фото"""
    face_id: int
    bbox: List[float]  # [x1, y1, x2, y2] в пикселях
    det_score: float
    age: Optional[int] = None
    gender: Optional[int] = None  # 0=female, 1=male
    person_id: Optional[int] = None
    person_name: Optional[str] = None


class PersonCreate(BaseModel):
    """Запрос на создание персоны"""
    name: str
    description: Optional[str] = None
    initial_face_id: Optional[int] = None


class PersonUpdate(BaseModel):
    """Запрос на обновление персоны"""
    name: Optional[str] = None
    description: Optional[str] = None
    cover_face_id: Optional[int] = None


class PersonInfo(BaseModel):
    """Информация о персоне"""
    person_id: int
    name: str
    description: Optional[str] = None
    cover_face_id: Optional[int] = None
    face_count: int = 0
    photo_count: int = 0
    created_at: Optional[datetime] = None


class FaceSearchResult(BaseModel):
    """Результат поиска по лицу"""
    image_id: int
    face_id: int
    file_path: str
    similarity: float
    person_id: Optional[int] = None
    person_name: Optional[str] = None


# ==================== SQLAlchemy модели ====================

class PhotoIndex(Base):
    """Таблица индекса фотографий"""
    __tablename__ = "photo_index"

    image_id = Column(Integer, primary_key=True, autoincrement=True)
    file_path = Column(String(1024), nullable=False, unique=True)
    file_name = Column(String(256), nullable=False)
    file_size = Column(Integer)
    file_format = Column(String(10))

    width = Column(Integer)
    height = Column(Integer)

    # Временные метки
    created_at = Column(DateTime, default=datetime.now)
    modified_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)
    photo_date = Column(DateTime, nullable=True)

    # Геолокация
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)

    # Model-specific embedding колонки
    clip_embedding_vit_b32 = Column(Vector(512), nullable=True)
    clip_embedding_vit_b16 = Column(Vector(512), nullable=True)
    clip_embedding_vit_l14 = Column(Vector(768), nullable=True)
    clip_embedding_siglip = Column(Vector(1152), nullable=True)
    clip_embedding_mistral = Column(Vector(1024), nullable=True)

    # Метаданные
    exif_data = Column(JSONB, nullable=True)
    
    # Флаг индексации лиц (для оптимизации skip_indexed)
    faces_indexed = Column(Integer, nullable=False, server_default='0')
    # 0 = не индексировалось, 1 = индексировано (есть или нет лиц)

    # Perceptual hash для поиска дубликатов (256-bit DCT, hash_size=16, 64-char hex)
    phash = Column(String(64), nullable=True)

    # Флаг ошибки индексации (битые/нечитаемые файлы)
    index_failed = Column(Boolean, nullable=False, server_default='false')
    fail_reason = Column(String(512), nullable=True)

    # Флаг скрытости: TRUE если фото имеет хотя бы один системный тег
    # Обновляется автоматически при добавлении/удалении тегов
    is_hidden = Column(Boolean, nullable=False, server_default='false')

    # Индексы для быстрого поиска
    __table_args__ = (
        Index('idx_photo_index_file_format', 'file_format'),
        Index('idx_photo_index_geo', 'latitude', 'longitude',
              postgresql_where='latitude IS NOT NULL AND longitude IS NOT NULL'),
        Index('idx_photo_index_photo_date', 'photo_date',
              postgresql_where='photo_date IS NOT NULL'),
        Index('idx_photo_index_faces_indexed', 'faces_indexed'),
        Index('idx_photo_index_failed', 'index_failed',
              postgresql_where='index_failed = TRUE'),
    )

    # Relationship to faces
    faces = relationship("Face", back_populates="photo", cascade="all, delete-orphan")


class Person(Base):
    """Таблица персон (людей)"""
    __tablename__ = "person"

    person_id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(256), nullable=False)
    description = Column(Text, nullable=True)
    cover_face_id = Column(Integer, ForeignKey("faces.face_id", ondelete="SET NULL"), nullable=True)
    birth_date = Column(Date, nullable=True)
    death_date = Column(Date, nullable=True)
    birth_date_approx = Column(Boolean, default=False, nullable=False, server_default='false')
    death_date_approx = Column(Boolean, default=False, nullable=False, server_default='false')

    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    # Relationships
    faces = relationship("Face", back_populates="person", foreign_keys="Face.person_id")
    relations_from = relationship("PersonRelation", back_populates="person_from", foreign_keys="PersonRelation.person_id_from")
    relations_to = relationship("PersonRelation", back_populates="person_to", foreign_keys="PersonRelation.person_id_to")

    __table_args__ = (
        Index('idx_person_name', 'name'),
    )


class PersonRelation(Base):
    """Таблица связей между персонами (parent, spouse)"""
    __tablename__ = "person_relation"

    relation_id = Column(Integer, primary_key=True, autoincrement=True)
    person_id_from = Column(Integer, ForeignKey("person.person_id", ondelete="CASCADE"), nullable=False)
    person_id_to = Column(Integer, ForeignKey("person.person_id", ondelete="CASCADE"), nullable=False)
    relation_type = Column(String(32), nullable=False)  # 'parent', 'spouse'
    created_at = Column(DateTime, default=datetime.now)

    # Relationships
    person_from = relationship("Person", back_populates="relations_from", foreign_keys=[person_id_from])
    person_to = relationship("Person", back_populates="relations_to", foreign_keys=[person_id_to])

    __table_args__ = (
        Index('idx_person_relation_from', 'person_id_from'),
        Index('idx_person_relation_to', 'person_id_to'),
        CheckConstraint('person_id_from <> person_id_to', name='chk_no_self_relation'),
        UniqueConstraint('person_id_from', 'person_id_to', 'relation_type', name='uq_person_relation'),
    )


class Face(Base):
    """Таблица обнаруженных лиц на фотографиях"""
    __tablename__ = "faces"

    face_id = Column(Integer, primary_key=True, autoincrement=True)
    image_id = Column(Integer, ForeignKey("photo_index.image_id", ondelete="CASCADE"), nullable=False)
    person_id = Column(Integer, ForeignKey("person.person_id", ondelete="SET NULL"), nullable=True)

    # Bounding box (pixel coordinates)
    bbox_x1 = Column(Float, nullable=False)
    bbox_y1 = Column(Float, nullable=False)
    bbox_x2 = Column(Float, nullable=False)
    bbox_y2 = Column(Float, nullable=False)

    # Detection confidence
    det_score = Column(Float, nullable=False)

    # Facial landmarks (JSON array)
    landmarks = Column(JSONB, nullable=True)

    # Estimated attributes
    age = Column(Integer, nullable=True)
    gender = Column(Integer, nullable=True)  # 0=female, 1=male

    # Face embedding (InsightFace buffalo_l = 512-dim)
    face_embedding = Column(Vector(FACE_EMBEDDING_DIM), nullable=False)

    # Timestamps
    created_at = Column(DateTime, default=datetime.now)

    # Relationships
    photo = relationship("PhotoIndex", back_populates="faces")
    person = relationship("Person", back_populates="faces", foreign_keys=[person_id])

    __table_args__ = (
        Index('idx_faces_image_id', 'image_id'),
        Index('idx_faces_person_id', 'person_id'),
    )


class ScanCheckpoint(Base):
    """Таблица для хранения checkpoint сканирования файловой системы"""
    __tablename__ = "scan_checkpoint"

    id = Column(Integer, primary_key=True, autoincrement=True)
    drive_letter = Column(String(10), nullable=False, unique=True)  # e.g., "H:"
    last_usn = Column(BigInteger, nullable=False, default=0)  # NTFS USN Journal position (64-bit)
    last_scan_time = Column(DateTime, default=datetime.now)
    files_count = Column(Integer, default=0)  # Number of files at last scan

    # Optional: store known files index for fallback
    # (не хранить в БД - слишком большой, загружать из photo_index)

    __table_args__ = (
        Index('idx_scan_checkpoint_drive', 'drive_letter'),
    )


class AppUser(Base):
    """Пользователь приложения (Telegram + web admin)"""
    __tablename__ = "app_user"

    user_id = Column(Integer, primary_key=True, autoincrement=True)
    telegram_id = Column(BigInteger, nullable=True, unique=True)
    username = Column(String(128), nullable=True)
    display_name = Column(String(256), nullable=False)
    is_admin = Column(Boolean, nullable=False, server_default='false')
    person_id = Column(Integer, ForeignKey("person.person_id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    last_seen_at = Column(DateTime, default=datetime.now)
    last_sync_at = Column(DateTime, nullable=True)

    # Google Photos export: each user links their OWN Google account.
    # Only the refresh token is stored; access tokens live 1h and stay in memory.
    google_refresh_token = Column(Text, nullable=True)
    google_email = Column(String(256), nullable=True)
    google_connected_at = Column(DateTime, nullable=True)

    albums = relationship("Album", back_populates="user", cascade="all, delete-orphan")
    person = relationship("Person")


class Album(Base):
    """Альбом фотографий"""
    __tablename__ = "album"

    album_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("app_user.user_id", ondelete="CASCADE"), nullable=False)
    title = Column(String(512), nullable=False)
    description = Column(Text, nullable=True)
    cover_image_id = Column(Integer, ForeignKey("photo_index.image_id", ondelete="SET NULL"), nullable=True)
    is_public = Column(Boolean, nullable=False, server_default='false')
    is_hidden = Column(Boolean, nullable=False, server_default='false')  # kept, but left out of the lists
    sort_order = Column(Integer, nullable=False, server_default='0')
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    user = relationship("AppUser", back_populates="albums")
    photos = relationship("AlbumPhoto", back_populates="album", cascade="all, delete-orphan",
                          order_by="AlbumPhoto.sort_order")

    __table_args__ = (
        Index('idx_album_user_id', 'user_id'),
    )


class AlbumPhoto(Base):
    """Связь альбом-фотография (many-to-many)"""
    __tablename__ = "album_photo"

    album_id = Column(Integer, ForeignKey("album.album_id", ondelete="CASCADE"), primary_key=True)
    image_id = Column(Integer, ForeignKey("photo_index.image_id", ondelete="CASCADE"), primary_key=True)
    sort_order = Column(Integer, nullable=False, server_default='0')
    added_at = Column(DateTime, default=datetime.now)

    album = relationship("Album", back_populates="photos")
    photo = relationship("PhotoIndex")

    __table_args__ = (
        Index('idx_album_photo_image_id', 'image_id'),
    )


class GoogleAlbumExport(Base):
    """Mapping: our album -> album in a specific user's Google Photos library.

    Keyed by (album_id, user_id) because two users can export the same album,
    each into their own Google account.
    """
    __tablename__ = "google_album_export"

    album_id = Column(Integer, ForeignKey("album.album_id", ondelete="CASCADE"), primary_key=True)
    user_id = Column(Integer, ForeignKey("app_user.user_id", ondelete="CASCADE"), primary_key=True)
    google_album_id = Column(String(256), nullable=False)
    google_album_url = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    last_export_at = Column(DateTime, nullable=True)


class GoogleExportItem(Base):
    """Per-photo export state — makes re-export idempotent.

    A repeated export only uploads what is missing instead of duplicating
    media items in Google Photos (Google does not de-duplicate API uploads).
    """
    __tablename__ = "google_export_item"

    album_id = Column(Integer, ForeignKey("album.album_id", ondelete="CASCADE"), primary_key=True)
    user_id = Column(Integer, ForeignKey("app_user.user_id", ondelete="CASCADE"), primary_key=True)
    image_id = Column(Integer, ForeignKey("photo_index.image_id", ondelete="CASCADE"), primary_key=True)
    google_media_id = Column(String(256), nullable=True)
    status = Column(String(16), nullable=False, server_default='ok')  # ok | failed
    error = Column(Text, nullable=True)
    exported_at = Column(DateTime, default=datetime.now)

    __table_args__ = (
        Index('idx_google_export_item_status', 'album_id', 'user_id', 'status'),
    )


class Tag(Base):
    """Теги для фотографий"""
    __tablename__ = "tag"

    tag_id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(64), nullable=False, unique=True)
    # Системные теги (private, trash, document) управляются только администратором
    is_system = Column(Boolean, nullable=False, server_default='false')
    color = Column(String(7), nullable=False, server_default="'#6b7280'")
    created_at = Column(DateTime, default=datetime.now)

    photos = relationship("PhotoTag", back_populates="tag", cascade="all, delete-orphan")

    __table_args__ = (
        Index('idx_tag_name', 'name'),
    )


class PhotoTag(Base):
    """Связь фотография-тег (many-to-many)"""
    __tablename__ = "photo_tag"

    image_id = Column(Integer, ForeignKey("photo_index.image_id", ondelete="CASCADE"), primary_key=True)
    tag_id = Column(Integer, ForeignKey("tag.tag_id", ondelete="CASCADE"), primary_key=True)
    created_at = Column(DateTime, default=datetime.now)

    tag = relationship("Tag", back_populates="photos")

    __table_args__ = (
        Index('idx_photo_tag_image_id', 'image_id'),
        Index('idx_photo_tag_tag_id', 'tag_id'),
    )


class ApiSection(Base):
    """API section (permission group)"""
    __tablename__ = "api_section"

    section_code = Column(String(32), primary_key=True)
    section_name = Column(String(128), nullable=False)
    description = Column(Text, nullable=True)
    is_public = Column(Boolean, nullable=False, server_default='false')
    is_admin_only = Column(Boolean, nullable=False, server_default='false')
    sort_order = Column(Integer, nullable=False, server_default='0')


class UserPermission(Base):
    """User permission: user × API section (legacy, kept for backward compat)"""
    __tablename__ = "user_permission"

    user_id = Column(Integer, ForeignKey("app_user.user_id", ondelete="CASCADE"), primary_key=True)
    section_code = Column(String(32), ForeignKey("api_section.section_code", ondelete="CASCADE"), primary_key=True)


class ApiFunction(Base):
    """API function (individual action within a section)"""
    __tablename__ = "api_function"

    function_code = Column(String(64), primary_key=True)
    section_code = Column(String(32), ForeignKey("api_section.section_code", ondelete="CASCADE"), nullable=False)
    function_name = Column(String(128), nullable=False)
    description = Column(Text, nullable=True)
    sort_order = Column(Integer, nullable=False, server_default='0')


class UserFunctionPermission(Base):
    """User permission: user × API function"""
    __tablename__ = "user_function_permission"

    user_id = Column(Integer, ForeignKey("app_user.user_id", ondelete="CASCADE"), primary_key=True)
    function_code = Column(String(64), ForeignKey("api_function.function_code", ondelete="CASCADE"), primary_key=True)
