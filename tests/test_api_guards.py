"""Rights of the public (tunnel) requests and errors of the indexing queue: no DB, no models.

Run in the api image: python -m pytest tests/test_api_guards.py, or just python tests/test_api_guards.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from starlette.routing import Route

from api import main

ALL_RIGHTS = {code for _, _, code in main._FUNCTION_ROUTES
              if not code.startswith("admin") and code not in ("geo", "indexing", "face_assign",
                                                               "duplicates_clip", "duplicates_phash")}
# Only the framework's own pages may stay unmapped (that is: closed to users)
FRAMEWORK = {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json", "/favicon.ico"}


def _request(method, path, is_admin, rights=frozenset(ALL_RIGHTS)):
    """Status of a tunnel request by a signed-in user; 599 = it got past the guards to the handler."""
    user = {"user_id": 999, "is_admin": is_admin, "display_name": "t", "permissions": set(rights)}
    main._get_session_user_sync = lambda token: user
    main._maybe_update_session = lambda token: None
    client = TestClient(main.app, raise_server_exceptions=False, follow_redirects=False)
    client.cookies.set("session", "x")
    return client.request(method, path, headers={"CF-Ray": "test"})


def test_every_endpoint_is_mapped():
    unmapped = []
    for route in main.app.routes:
        if isinstance(route, Route) and route.path not in FRAMEWORK:
            path = route.path
            for name in route.param_convertors:
                path = path.replace("{%s}" % name, "1")
            for method in route.methods - {"HEAD", "OPTIONS"}:
                if main._get_function_for_request(method, path) == main._UNMAPPED_FUNCTION:
                    unmapped.append(f"{method} {route.path}")
    # known, admin only on purpose: blocked for the tunnel anyway
    unmapped = [u for u in unmapped if u.split()[1] not in ("/files/index", "/admin/fix-dimensions")]
    assert not unmapped, unmapped


def test_users_cannot_do_admin_work():
    for method, path in (("POST", "/photos/move-to-trash"), ("POST", "/reindex"), ("POST", "/reindex/files"),
                         ("POST", "/persons/maintenance/recalculate-covers"),
                         ("POST", "/persons/auto-assign-all"), ("POST", "/persons/auto-assign-all/stop"),
                         ("POST", "/persons/relations"), ("DELETE", "/persons/relations/1"),
                         ("GET", "/openapi.json"), ("POST", "/geo/geocode"), ("POST", "/photos/delete")):
        assert _request(method, path, is_admin=False).status_code in (403, 422), (method, path)
    # 422 = the body was refused before the handler; with a body it must be 403, too
    assert _request("POST", "/photos/move-to-trash", is_admin=True).status_code == 403


def test_users_keep_what_they_had():
    for method, path in (("GET", "/search/similar/1"), ("GET", "/memories/feed"), ("GET", "/faces/stats"),
                         ("GET", "/tag_manager.js"), ("GET", "/index.html"), ("GET", "/favicon.svg"),
                         ("GET", "/"), ("GET", "/timeline.html")):
        assert _request(method, path, is_admin=False).status_code not in (401, 403, 404), (method, path)
    assert _request("GET", "/search/similar/1", False, rights={"map.view"}).status_code == 403


class _NoScan:
    def __init__(self, **kwargs):
        pass

    def fast_scan_files(self, path):
        return []


def _run_queue(monkey):
    """_run_index_all with its parts replaced: {name: value} in api.main."""
    import services.indexer
    import services.phash_service
    before = {name: getattr(main, name) for name in monkey}
    parts = services.indexer.IndexingService, services.phash_service.PHashService

    class BrokenPHash:
        def __init__(self, factory):
            raise RuntimeError("phash is broken")

    class Db:
        get_session = None

    services.indexer.IndexingService, services.phash_service.PHashService = _NoScan, BrokenPHash
    db, main.db_manager = main.db_manager, Db
    try:
        for name, value in monkey.items():
            setattr(main, name, value)
        main._run_index_all(["Mistral"], include_faces=False, include_phash=True)
    finally:
        for name, value in before.items():
            setattr(main, name, value)
        services.indexer.IndexingService, services.phash_service.PHashService = parts
        main.db_manager = db
    return main._index_all_state


def test_queue_reports_failures():
    class NoMemory:
        def __init__(self, *args):
            raise RuntimeError("CUDA out of memory. Tried to allocate 20 MiB")

    state = _run_queue({"CLIPEmbedder": NoMemory, "HAS_CLIP": True, "GPU_WAIT_SECONDS": -1,
                        "_reload_clip_models": lambda names: None, "_reload_default_clip_model": lambda: None})
    failed = {f["task"]: f["error"] for f in state["failed"]}
    assert "out of memory" in failed["clip:Mistral"], state
    assert "phash is broken" in failed["phash"], state
    assert state["completed"] == [] and not state["running"]
    assert not main._phash_reindex_state["running"] and not main._indexing_now()


def test_indexing_waits_for_the_gpu():
    calls = []

    class Second:
        def __init__(self, *args):
            calls.append(args)
            if len(calls) == 1:
                raise RuntimeError("CUDA out of memory")

    before = main.CLIPEmbedder, main.time.sleep, main.HAS_CLIP
    main.CLIPEmbedder, main.HAS_CLIP = Second, True
    main.time.sleep = lambda seconds: None
    try:
        main._index_all_state["stop_requested"] = False
        assert isinstance(main._load_index_embedder("Mistral"), Second) and len(calls) == 2
    finally:
        main.CLIPEmbedder, main.time.sleep, main.HAS_CLIP = before


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
