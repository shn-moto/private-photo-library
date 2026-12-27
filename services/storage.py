"""Library disks: which extra ones are online, and where the Wi-Fi sync writes."""

import datetime
import io
import logging
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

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


def trashed_folder(folder: Path) -> Optional[Path]:
    """Where move-to-trash puts the files of this folder."""
    try:
        return Path(settings.TRASH_DIR) / folder.relative_to(settings.PHOTO_STORAGE_PATH)
    except ValueError:
        return None


def shot_key(source) -> Optional[Tuple[datetime.datetime, str]]:
    """(capture time with its milliseconds, camera) of a picture: bytes or a path.

    The phone keeps both when a photo is cropped or edited, so the edited version
    and the original give the same key. None when the milliseconds are not there.
    """
    from PIL import Image
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    try:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as img:
            exif = img.getexif()
            sub = exif.get_ifd(0x8769)
            taken = str(sub.get(0x9003) or "").strip(" \0")      # DateTimeOriginal
            fraction = str(sub.get(0x9291) or "").strip(" \0")   # SubSecTimeOriginal
            if not taken or not fraction.isdigit():
                return None
            moment = datetime.datetime.strptime(taken, "%Y:%m:%d %H:%M:%S")
            moment += datetime.timedelta(seconds=float(f"0.{fraction}"))
            return moment, str(exif.get(0x0110) or "").strip(" \0")
    except Exception as e:
        logger.debug(f"No capture time: {e}")
        return None


def find_same_shot(user_dirs: Sequence[Path], taken: datetime.datetime, data: bytes) -> Optional[Path]:
    """The same shot stored as another version (the original of a cropped photo, or the reverse).

    user_dirs hold <YYYY>/<MM>/photo_<date>_<time>*. The milliseconds tell the frames of a burst apart;
    an edit may round them by one.
    """
    key = shot_key(data)
    if key is None:
        return None
    seconds = [taken + datetime.timedelta(seconds=d) for d in range(-2, 3)]
    stems = tuple(f"photo_{s:%Y%m%d_%H%M%S}" for s in seconds)
    for user_dir in user_dirs:
        for month in sorted({f"{s:%Y/%m}" for s in seconds}):
            try:
                with os.scandir(user_dir / month) as entries:
                    paths = [Path(e.path) for e in entries if e.name.startswith(stems)]
            except OSError:
                continue
            for path in sorted(paths):
                other = shot_key(path)
                if other and other[1] == key[1] and abs((other[0] - key[0]).total_seconds()) < 0.0021:
                    return path
    return None


def resolve_upload(roots: List[Path], subdir: Path, base_name: str, data: bytes,
                   also: Sequence[Path] = ()) -> Tuple[Path, bool]:
    """Where to store an upload -> (path, already stored there).

    The name is deterministic per photo. Same bytes under it in any root = a
    duplicate. A different photo sharing the timestamp gets a content hash.
    `also` = more folders to look for the duplicate in, never written to.
    """
    import hashlib
    name = Path(base_name)
    hashed_name = f"{name.stem}_{hashlib.sha1(data).hexdigest()[:8]}{name.suffix}"

    for folder in [root / subdir for root in roots] + list(also):
        plain = folder / base_name
        hashed = folder / hashed_name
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
