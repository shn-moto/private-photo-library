"""Photo dates without EXIF, confidence and grouping of repeats: no DB, no models."""

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from services.photo_date import guess_photo_date
from services.search_scoring import group_repeats, mistral_confidence, siglip_confidence

NOW = datetime(2026, 12, 23, 12, 0)


def test_dates_from_path():
    cases = {
        "/photos/x/IMG_20230415_123456.jpg": (datetime(2023, 4, 15, 12, 34, 56), "filename"),
        "/photos/x/IMG-20230415-WA0001.jpg": (datetime(2023, 4, 15), "filename"),
        "/photos/x/Screenshot 2023-04-15 at 12.34.56.png": (datetime(2023, 4, 15, 12, 34, 56), "filename"),
        "/photos/x/photo_2023-04-15_12-34-56.jpg": (datetime(2023, 4, 15, 12, 34, 56), "filename"),
        "/photos/2019/07 Rome/scan1.jpg": (datetime(2019, 7, 1), "folder"),
        "/photos/2019-07-15 party/a.jpg": (datetime(2019, 7, 15), "folder"),
        "/photos/2020/IMG_E7065(1769442174374).jpg": (datetime(2020, 1, 1), "folder"),
        "/photos/x/IMG_1234.jpg": (NOW, "index_time"),
        "/photos/x/20231345.jpg": (NOW, "index_time"),
        "/photos/x/99991231_000000.jpg": (NOW, "index_time"),
    }
    for path, expected in cases.items():
        assert guess_photo_date(path, NOW) == expected, path


def test_mtime_refines_the_folder(tmp_path):
    folder = tmp_path / "2019"
    folder.mkdir()
    photo = folder / "a.jpg"
    photo.write_bytes(b"x")
    inside, copied = datetime(2019, 6, 2, 10, 0), datetime(2024, 1, 5)
    os.utime(photo, (inside.timestamp(),) * 2)
    assert guess_photo_date(str(photo), NOW) == (inside, "mtime")
    os.utime(photo, (copied.timestamp(),) * 2)
    assert guess_photo_date(str(photo), NOW) == (datetime(2019, 1, 1), "folder")


def test_confidence_grows():
    for values in (siglip_confidence([0.0, 1e-4, 0.003, 0.02, 0.1, 0.9]),
                   mistral_confidence([-0.1, 0.1, 0.15, 0.2, 0.25, 0.9])):
        assert (np.diff(values) >= 0).all() and 0 <= values[0] and values[-1] < 1


def test_repeats():
    def unit(angle):
        return np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
    t = datetime(2024, 5, 1, 12, 0)
    vectors = {1: unit(0), 2: unit(0.3), 3: unit(0.31), 4: unit(1.5), 5: unit(0.1), 6: unit(0.6)}
    dates = {1: t, 2: t + timedelta(seconds=30), 3: t + timedelta(days=9), 4: t, 5: None, 6: t}
    # 2: burst; 3: similar but another day; 4: other scene; 5: copy without a date;
    # 6: close to 3 only in looks, far from 1
    assert group_repeats([1, 2, 3, 4, 5, 6], vectors, dates) == {2: 1, 5: 1}
    assert group_repeats([1], {}, {}) == {}
