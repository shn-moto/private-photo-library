"""Wi-Fi sync: the overlap handed to the phone, and what counts as a photo sent twice.

Needs an EMPTY throwaway Postgres (pgvector) in GEO_TEST_DATABASE_URL, never the real one:
    GEO_TEST_DATABASE_URL=postgresql://postgres:test@host:5432/postgres python tests/test_wifi_sync.py
"""

import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

DB_URL = os.environ.get("GEO_TEST_DATABASE_URL")
if __name__ != "__main__" and not DB_URL:
    import pytest  # not in the api image
    pytest.skip("GEO_TEST_DATABASE_URL is not set", allow_module_level=True)

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import text

from api import main
from config.settings import settings
from db.database import DatabaseManager


def picture(taken="2026:12:27 13:30:08", ms="120", size=(64, 48), color="red", fmt="JPEG"):
    exif = Image.Exif()
    exif[0x0110] = "iPhone"
    sub = exif.get_ifd(0x8769)
    if taken:
        sub[0x9003] = taken
    if ms:
        sub[0x9291] = ms
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt, exif=exif)
    return buf.getvalue()


def run():
    base = Path(tempfile.mkdtemp())
    storage, trash = base / "photos", base / "trash"
    ssd = storage / "SSD1" / "_WIFI_SYNC"
    ssd.mkdir(parents=True)
    trash.mkdir()
    settings.PHOTO_STORAGE_PATH, settings.WIFI_SYNC_DIR, settings.TRASH_DIR = str(storage), str(ssd), str(trash)

    main.db_manager = DatabaseManager(DB_URL)
    main.db_manager.init_tables()
    s = main.db_manager.get_session()
    assert s.execute(text("SELECT count(*) FROM photo_index")).scalar() == 0, "not a throwaway database"
    s.execute(text("TRUNCATE app_user CASCADE"))
    s.execute(text("INSERT INTO app_user (user_id, display_name) VALUES (1, 't')"))
    s.commit()
    client = TestClient(main.app)  # no startup: no models

    def send(data):
        r = client.post("/upload/photo/1", content=data, headers={"content-type": "image/jpeg"})
        assert r.status_code == 200, r.text
        return r.json()

    def since():
        return client.get("/upload/sync/1").json()["last_sync_at"]

    def watermark():
        s.rollback()
        return str(s.execute(text("SELECT last_sync_at FROM app_user WHERE user_id = 1")).scalar())

    try:
        assert since() is None
        first = send(picture())
        assert first["status"] == "ok"
        assert since() == "2026-12-27T13:28:08" and watermark() == "2026-12-27 13:30:08"

        # five seconds later: the photo the old sync lost is after the date handed out
        assert "2026-12-27T13:30:13" > since()
        assert send(picture("2026:12:27 13:30:13", "500"))["status"] == "ok"

        # sent again: same bytes, then a crop of it, then a crop with the milliseconds off by one
        assert send(picture())["duplicate"]
        crop = send(picture(size=(64, 36)))
        assert crop["duplicate"] and crop["path"] == first["path"]
        assert send(picture(ms="121", size=(64, 36)))["duplicate"]
        assert watermark() == "2026-12-27 13:30:13", "an old photo must not move it back"

        # a burst: the same second, other milliseconds -> kept
        burst = send(picture(ms="450", color="blue"))
        assert burst["status"] == "ok" and burst["path"] != first["path"]
        # no milliseconds at all -> only the bytes decide
        assert send(picture(ms="", color="green"))["status"] == "ok"

        # in the trash: neither the file nor its crop comes back
        there = trash / Path(first["path"]).relative_to(storage)
        there.parent.mkdir(parents=True)
        shutil.move(first["path"], there)
        assert send(picture())["duplicate"]
        assert send(picture(size=(64, 36)))["duplicate"]
        assert not Path(first["path"]).exists()

        # no date: kept once, the watermark stays, last month's folder is looked into
        undated = send(picture(taken="", ms=""))
        assert undated["status"] == "ok" and watermark() == "2026-12-27 13:30:13"
        assert send(picture(taken="", ms=""))["duplicate"]
        path = Path(undated["path"])
        month, year = int(path.parent.name), int(path.parent.parent.name)
        older = path.parent.parent.parent / str(year - (month == 1)) / f"{(month - 2) % 12 + 1:02d}"
        older.mkdir(parents=True, exist_ok=True)
        shutil.move(path, older / path.name)
        assert send(picture(taken="", ms=""))["duplicate"]
    finally:
        s.close()
        shutil.rmtree(base)
    print("ok")


def test_wifi_sync():
    run()


if __name__ == "__main__":
    run()
