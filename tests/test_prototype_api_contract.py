import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import prototype.server as prototype_server

DEMO_DIR = Path("prototype/demo_data")
needs_demo_data = pytest.mark.skipif(not (DEMO_DIR / "manifest.json").exists(),
                                     reason="demo data not built (scripts/demo/build_demo_*.py)")


@pytest.fixture
def prototype_api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), prototype_server.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    thread.join()
    server.server_close()


def request(base_url, path, body=None, content_type="application/json"):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = Request(f"{base_url}{path}", data=data, headers={"Content-Type": content_type})
    try:
        with urlopen(req) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


@needs_demo_data
def test_demo_files_are_served_byte_for_byte(prototype_api):
    for name in ("manifest.json", "paper_summary.json", "replay_1.json", "sim_1.json"):
        status, body = request(prototype_api, f"/api/demo/{name}")
        assert status == 200
        assert body == (DEMO_DIR / name).read_bytes()


@pytest.mark.parametrize("name", ["../server.py", "foo.json", "replay_1.txt"])
def test_unknown_demo_files_are_rejected(prototype_api, name):
    status, body = request(prototype_api, f"/api/demo/{name}")
    assert status == 404
    assert "error" in json.loads(body)


@needs_demo_data
def test_replays_and_simulations_are_labelled(prototype_api):
    _, replay = request(prototype_api, "/api/demo/replay_1.json")
    _, sim = request(prototype_api, "/api/demo/sim_1.json")
    replay, sim = json.loads(replay), json.loads(sim)
    assert replay["kind"] == "recorded_replay" and "Recorded EEG replay" in replay["label"]
    assert sim["kind"] == "simulation" and sim["label"].startswith("Simulated EEG")
    assert sim["message"] == "I NEED WATER"
    assert {a["alpha"] for a in sim["characters"][0]["arms"].values()} == {0.0, 0.1, 0.85}


@pytest.mark.parametrize(
    ("body", "content_type", "expected_status"),
    [
        ({"message": "A"}, "text/plain", 415),
        ({"message": "A" * (17 * 1024)}, "application/json", 413),
        ({"message": "   "}, "application/json", 400),
        ({"message": "A" * 41}, "application/json", 400),
    ],
)
def test_simulate_rejects_invalid_requests(prototype_api, body, content_type, expected_status):
    status, payload = request(prototype_api, "/api/demo/simulate", body, content_type)
    assert status == expected_status
    assert "error" in json.loads(payload)


def test_removed_live_replay_endpoints_are_gone(prototype_api):
    for path in ("/api/replay", "/api/simulate"):
        status, _ = request(prototype_api, path, {"session_id": "x"})
        assert status == 404
    status, _ = request(prototype_api, "/api/samples")
    assert status == 404


@pytest.mark.parametrize("name", ["library/../manifest.json", "library/D_01.json", "library/x/../../server.py"])
def test_library_paths_are_strict(prototype_api, name):
    status, _ = request(prototype_api, f"/api/demo/{name}")
    assert status == 404


@needs_demo_data
def test_library_files_are_served_byte_for_byte(prototype_api):
    library = json.loads((DEMO_DIR / "manifest.json").read_text()).get("library", [])
    if not library:
        pytest.skip("library not built")
    status, body = request(prototype_api, f"/api/demo/{library[0]['file']}")
    assert status == 200 and body == (DEMO_DIR / library[0]["file"]).read_bytes()


def test_all_responses_are_not_cached(prototype_api):
    for path in ("/", "/app.js", "/api/health", "/api/demo/nope.json"):
        req = Request(f"{prototype_api}{path}")
        try:
            with urlopen(req) as response:
                headers = response.headers
        except HTTPError as error:
            headers = error.headers
        assert headers.get("Cache-Control") == "no-store", path


@pytest.mark.parametrize(("body", "expected_status"), [({"message": "   "}, 400), ({"message": "A" * 41}, 400)])
def test_simulate_wc_rejects_invalid_requests(prototype_api, body, expected_status):
    status, payload = request(prototype_api, "/api/demo/simulate_wc", body)
    assert status == expected_status
    assert "error" in json.loads(payload)
