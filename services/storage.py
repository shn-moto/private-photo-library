"""Library disks: which extra ones are online, and where the Wi-Fi sync writes."""

import logging
import os
from pathlib import Path
from typing import List, Tuple

from config.settings import settings

logger = logging.getLogger(__name__)


def _is_live(path) -> bool:
    """A mounted disk holds at least its _WIFI_SYNC folder; a bare mount point is empty."""
    try:
        with os.scandir(path) as entries:
            return next(entries, None) is not None
    except OSError:
        return False


def offline_dirs() -> List[str]:
    """Extra disks that are not there right now."""
    return [d for d in settings.EXTRA_STORAGE_DIRS if not _is_live(d)]


def is_under(file_path: str, dirs: List[str]) -> bool:
    return any(file_path.startswith(d.rstrip("/") + "/") for d in dirs)


def wifi_sync_roots() -> List[Path]:
    """Sync folders: the one to write to first, then the others to look for duplicates in."""
    default = Path(settings.PHOTO_STORAGE_PATH) / "_WIFI_SYNC"
    if not settings.WIFI_SYNC_DIR:
        return [default]
    target = Path(settings.WIFI_SYNC_DIR)
    if target == default:
        return [default]
    # The folder is created on the disk by hand and never by us: its absence
    # means the disk is not mounted, and a write would land on the wrong one.
    if target.is_dir() and os.access(target, os.W_OK):
        return [target, default]
    logger.warning(f"Wi-Fi sync folder {target} is offline or read-only, writing to {default}")
    return [default, target]


def resolve_upload(roots: List[Path], subdir: Path, base_name: str, data: bytes) -> Tuple[Path, bool]:
    """Where to store an upload -> (path, already stored there).

    The name is deterministic per photo. Same bytes under it in any root = a
    duplicate. A different photo sharing the timestamp gets a content hash.
    """
    import hashlib
    name = Path(base_name)
    hashed_name = f"{name.stem}_{hashlib.sha1(data).hexdigest()[:8]}{name.suffix}"

    for root in roots:
        plain = root / subdir / base_name
        hashed = root / subdir / hashed_name
        try:
            if plain.exists() and plain.stat().st_size == len(data) and plain.read_bytes() == data:
                return plain, True
            if hashed.exists():
                return hashed, True
        except OSError as e:
            logger.warning(f"Upload: cannot check {plain}: {e}")

    dest = roots[0] / subdir / base_name
    if dest.exists():
        dest = roots[0] / subdir / hashed_name
    return dest, False
