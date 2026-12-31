"""Filters of the geo page: the lists and /geo/assign must agree on the photos they mean.

Needs an EMPTY throwaway Postgres (pgvector) in GEO_TEST_DATABASE_URL, never the real one:
    GEO_TEST_DATABASE_URL=postgresql://postgres:test@host:5432/postgres python tests/test_geo_filters.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

DB_URL = os.environ.get("GEO_TEST_DATABASE_URL")
if __name__ != "__main__" and not DB_URL:
    import pytest  # not in the api image
    pytest.skip("GEO_TEST_DATABASE_URL is not set", allow_module_level=True)

from fastapi import HTTPException
from sqlalchemy import text

from api import main
from db.database import DatabaseManager
from models.data_models import AlbumPhoto, PhotoIndex, PhotoTag

# id: (path, format, lat, lon, tags, albums)
PHOTOS = {
    1: ("/photos/a_b/1.jpg", "jpg", None, None, [1], [1]),
    2: ("/photos/a_b/2.jpg", "JPEG", 0, 0, [1, 2], [1]),
    3: ("/photos/a_b/3.nef", "nef", 0, 0, [2], []),
    4: ("/photos/a_b/sub/4.jpg", "jpg", None, None, [3], [2]),   # tag 3 = trash
    5: ("/photos/aXb/5.jpg", "jpg", None, None, [], []),          # "_" is no wildcard
    6: ("/photos/a_b/6.jpg", "jpg", 53.0, 29.0, [1], [1]),        # has a place
}


def setup_function(_=None):
    main.db_manager = DatabaseManager(DB_URL)
    main.db_manager.init_tables()
    s = main.db_manager.get_session()
    count = s.execute(text("SELECT count(*) FROM photo_index")).scalar()
    assert count <= len(PHOTOS), f"{count} photos: not a throwaway database, refusing to clear it"
    s.execute(text("TRUNCATE photo_index, tag, album, app_user CASCADE"))
    s.execute(text("INSERT INTO app_user (user_id, display_name) VALUES (1, 't')"))
    s.execute(text("INSERT INTO tag (tag_id, name, is_system, color) VALUES "
                   "(1,'one',false,'#fff'), (2,'two',false,'#fff'), (3,'trash',true,'#fff')"))
    s.execute(text("INSERT INTO album (album_id, user_id, title) VALUES (1,1,'A'), (2,1,'B')"))
    for i, (path, fmt, lat, lon, _tags, _albums) in PHOTOS.items():
        s.add(PhotoIndex(image_id=i, file_path=path, file_name=path.split("/")[-1], file_format=fmt,
                         file_size=1, latitude=lat, longitude=lon))
    s.flush()
    for i, row in PHOTOS.items():
        s.add_all([PhotoTag(image_id=i, tag_id=t) for t in row[4]])
        s.add_all([AlbumPhoto(image_id=i, album_id=a) for a in row[5]])
    s.commit()
    s.close()


# filters -> photos meant
CASES = [
    ({"folder": "/photos/a_b"}, {1, 2, 3}),
    ({"folder": "\\photos\\a_b\\"}, {1, 2, 3}),
    ({"folder": "/photos/a_b", "formats": ["jpg"]}, {1, 2}),
    ({"tag_ids": [1]}, {1, 2}),
    ({"tag_ids": [1, 2]}, {2}),
    ({"tag_ids": [2], "exclude_tag_ids": [1, 3]}, {3}),
    ({"album_id": 1}, {1, 2}),
    ({"album_id": 0}, {3, 5}),
    ({"album_id": 2, "exclude_tag_ids": [3]}, set()),
    ({"zero": True}, {2, 3}),
    ({"zero": False}, {1, 4, 5}),
    ({"album_id": 1, "zero": True, "folder": "/photos/a_b"}, {2}),
]


def _listed(filters):
    query = {k: ",".join(map(str, v)) if isinstance(v, list) else v for k, v in filters.items()}
    args = dict(formats=None, tag_ids=None, exclude_tag_ids=None, album_id=None, zero=None)
    photos = main.get_photos_without_gps(**{**args, "folder": None, "limit": 1000, "offset": 0, **query})
    if "folder" not in filters:
        assert main.get_folders_without_gps(**{**args, **query})["total_photos"] == photos["total"]
    return {p["image_id"] for p in photos["photos"]}


def _located():
    s = main.db_manager.get_session()
    try:
        return {r[0] for r in s.execute(text("SELECT image_id FROM photo_index WHERE latitude = 10"))}
    finally:
        s.close()


def test_assigned_is_what_was_listed():
    for filters, expected in CASES:
        setup_function()
        assert _listed(filters) == expected, filters
        result = main.assign_geo_coordinates(main.GeoAssignRequest(latitude=10, longitude=20, **filters))
        assert result["updated"] == len(expected) and _located() == expected, filters


def test_assign_refuses_unbounded_requests():
    for body in ({}, {"exclude_tag_ids": [3]}, {"formats": ["jpg"]}, {"tag_ids": []},
                 {"image_ids": [], "album_id": 1}):
        try:
            main.assign_geo_coordinates(main.GeoAssignRequest(latitude=10, longitude=20, **body))
        except HTTPException as e:
            assert e.status_code == 400
        else:
            raise AssertionError(body)
    assert _located() == set()


def test_assign_by_ids_as_before():
    main.assign_geo_coordinates(main.GeoAssignRequest(latitude=10, longitude=20, image_ids=[5, 6]))
    assert _located() == {5, 6}


def test_albums_count_only_photos_without_a_place():
    data = main.get_albums_without_gps(formats=None, tag_ids=None, exclude_tag_ids="3", zero=None)
    assert [(a["title"], a["count"]) for a in data["albums"]] == [("A", 2)]
    assert data["without_album"] == 2


def test_hidden_album_leaves_the_lists_and_comes_back():
    from services.album_service import AlbumService
    service = AlbumService(main.db_manager.get_session)

    def titles(**kw):
        return [a["title"] for a in service.list_albums(**{"user_id": None, **kw})]

    def geo():
        data = main.get_albums_without_gps(formats=None, tag_ids=None, exclude_tag_ids=None, zero=None)
        return [a["title"] for a in data["albums"]], data["without_album"]

    assert geo() == (["A", "B"], 2)
    assert service.update_album(1, is_hidden=True)
    assert titles() == ["B"] and titles(hidden=True) == ["A"] and titles(search="a") == []
    assert service.count_hidden() == service.count_hidden(1) == 1 and service.count_hidden(2) == 0
    assert geo() == (["B"], 2)
    assert service.get_album(1)["photo_count"] == 3     # nothing is lost
    service.update_album(1, title="A2")                 # another edit does not unhide
    assert titles(hidden=True) == ["A2"]
    service.update_album(1, is_hidden=False)
    assert sorted(titles()) == ["A2", "B"] and service.count_hidden() == 0


def test_search_in_a_place_takes_unplaced_photos_of_its_albums():
    def found(**kw):
        return {r.image_id for r in main._search_by_text(
            main.TextSearchRequest(min_lat=50, max_lat=55, min_lon=28, max_lon=30, **kw), False, "", 0.0).results}

    assert found() == {6}
    assert found(place_album_ids=[]) == {6}
    assert found(place_album_ids=[1]) == {1, 2, 6}          # without a place and at 0,0
    assert found(place_album_ids=[2]) == {6}                # 4 is trash
    assert found(place_album_ids=[1], tag_ids=[2]) == {2}   # the other filters still hold
    s = main.db_manager.get_session()
    s.execute(text("UPDATE photo_index SET latitude = 10, longitude = 20 WHERE image_id = 1"))
    s.commit()
    s.close()
    assert found(place_album_ids=[1]) == {2, 6}             # placed elsewhere: the album does not overrule


def test_albums_for_the_search_are_those_the_user_sees():
    s = main.db_manager.get_session()
    s.execute(text("INSERT INTO app_user (user_id, display_name, is_admin) VALUES (2, 'u', false), (3, 'adm', true)"))
    s.execute(text("INSERT INTO album (album_id, user_id, title, is_public, is_hidden) VALUES "
                   "(3, 1, 'P', true, false), (4, 2, 'own', false, false), (5, 2, 'gone', false, true)"))
    s.commit()
    s.close()
    assert set(main._load_albums_for_search(2)) == {3, 4}
    assert set(main._load_albums_for_search(3)) == {1, 2, 3, 4}
    assert set(main._load_albums_for_search(2, is_admin=True)) == {1, 2, 3, 4}


def test_bounds_keep_the_place_and_known_albums():
    actions = [{"type": "set_bounds", "min_lat": 1, "geocode_query": "X", "album_ids": [1, 99, "1", None]},
               {"type": "set_bounds", "min_lat": 1}, {"type": "text_search", "query": "q"}]
    main._keep_place_of_bounds(actions, {1: "A"})
    assert actions[0] == {"type": "set_bounds", "min_lat": 1, "geocode_query": "X", "place": "X", "place_album_ids": [1]}
    assert actions[1]["place_album_ids"] == [] and "place" not in actions[1]
    assert actions[2] == {"type": "text_search", "query": "q"}


if __name__ == "__main__":
    if not DB_URL:
        sys.exit("GEO_TEST_DATABASE_URL is not set")
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            setup_function()
            func()
            print("ok", name)
