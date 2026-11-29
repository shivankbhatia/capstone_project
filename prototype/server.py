#!/usr/bin/env python3
"""Local server for the Neural Type demo.

The browser plays back precomputed sessions; nothing is decoded at presentation
time except optional custom text, which uses the same simulator as the presets.

* ``/api/demo/<file>.json`` and ``/api/demo/library/<run_id>.json``  precomputed data from prototype/demo_data/, served
  byte-for-byte (recorded EEG replays, simulations, manifest, paper summary).
  Build them with scripts/demo/build_demo_replays.py and build_demo_sims.py.
* ``POST /api/demo/simulate``  custom text through scripts/demo/sim_core.py
  (flash scores sampled from recorded Study D distributions, seed 0).
* ``POST /api/demo/timing``  optional timing log (only when DEMO_TIMING_LOG is set).

Run from the repository root:

    .venv/bin/python prototype/server.py

Then open http://127.0.0.1:8000 (add ?present=1 for the auto-playing
presentation).
"""

from __future__ import annotations

import errno
import json
import os
import re
import sys
import threading
from functools import lru_cache
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
PROTOTYPE_DIR = ROOT / "prototype"
DEMO_DIR = PROTOTYPE_DIR / "demo_data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEMO_FILES = re.compile(r"^(manifest|paper_summary|replay_[1-9]|sim_[1-9]|phrase_[1-9]|quick_phrases|sim_wc_[1-9]\d?|word_vocab|word_completion_sanity|library/D_\d{2}_SE\d{3}_[A-Za-z]+_[A-Za-z]+\d+)\.json$")
MAX_REQUEST_BYTES = 16 * 1024
MAX_CUSTOM_CHARS = 40


class DemoService:
    """Serves precomputed demo JSON verbatim; custom text uses the same simulator."""

    def __init__(self) -> None:
        self._sim = None
        self._lock = threading.Lock()

    @staticmethod
    def file_bytes(name: str) -> bytes:
        if not DEMO_FILES.match(name) or not (DEMO_DIR / name).is_file():
            raise ValueError("Unknown demo file.")
        return (DEMO_DIR / name).read_bytes()

    def _simulator(self):
        with self._lock:
            if self._sim is None:
                import numpy as np

                from run_pipeline import load_spelling_matrix
                from scripts.demo import sim_core
                from src.models.llm_predictor import LLMPredictor

                matrix, _, _ = load_spelling_matrix(str(ROOT / "data/processed/grid_layout.json"),
                                                    study_name="StudyD")
                keys = [str(k) for k in np.asarray(matrix).ravel()]
                if keys != json.loads(self.file_bytes("manifest.json"))["grid"]["keys"]:
                    raise RuntimeError("grid mismatch between demo data and the Study D layout")
                llm = LLMPredictor(matrix, local_files_only=True)
                self._sim = (sim_core, keys, lru_cache(maxsize=4096)(llm.predict_next_char),
                             sim_core.load_pools())
            return self._sim

    def _suggester(self):
        with self._lock:
            if getattr(self, "_sugg", None) is None:
                from scripts.demo.word_suggest import WordSuggester
                self._sugg = WordSuggester()
            return self._sugg

    def simulate_wc(self, message: str) -> dict[str, Any]:
        """Custom text through the word-completion simulator (same code and seed policy as the presets)."""
        message = " ".join(str(message).upper().split())
        if not message:
            raise ValueError("Enter a word or short sentence to simulate.")
        if len(message) > MAX_CUSTOM_CHARS:
            raise ValueError(f"Custom text is limited to {MAX_CUSTOM_CHARS} characters.")
        sim_core, keys, prior, pools = self._simulator()
        sg = self._suggester()
        sim_core.text_to_keys(message, keys)   # validates characters
        tracks, metrics = sim_core.simulate_wc(message, keys, prior, sg.suggest, pools, seed=0)
        return sim_core.wc_payload(message, tracks, metrics, 0, "Your text", None, sg.sha256)

    def simulate(self, message: str) -> dict[str, Any]:
        message = " ".join(str(message).upper().split())
        if not message:
            raise ValueError("Enter a word or short sentence to simulate.")
        if len(message) > MAX_CUSTOM_CHARS:
            raise ValueError(f"Custom text is limited to {MAX_CUSTOM_CHARS} characters.")
        sim_core, keys, prior, pools = self._simulator()
        chars = sim_core.simulate(message, keys, prior, pools, seed=0)
        return sim_core.payload(message, chars, 0, "Your text")


DEMO = DemoService()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PROTOTYPE_DIR), **kwargs)

    def _send(self, body: bytes, status: HTTPStatus = HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        # Every response (API and static files) is uncached so a rebuilt demo is never stale.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK):
        return self._send(json.dumps(payload).encode("utf-8"), status)

    def _error(self, status: HTTPStatus, message: str):
        return self._json({"error": message}, status)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/health":
                return self._json({"status": "ready", "demo_data": (DEMO_DIR / "manifest.json").exists()})
            if path.startswith("/api/demo/"):
                return self._send(DEMO.file_bytes(path[len("/api/demo/"):]))
            if path.startswith("/demo_data/") or path.endswith((".md", ".py")):
                return self._error(HTTPStatus.NOT_FOUND, "Not found")
            if path == "/":
                self.path = "/index.html"
            return super().do_GET()
        except ValueError as exc:
            return self._error(HTTPStatus.NOT_FOUND, str(exc))
        except Exception:
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "Unexpected server error.")

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
                return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json.")
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError as exc:
                raise ValueError("Content-Length must be an integer.") from exc
            if length < 0:
                raise ValueError("Content-Length must not be negative.")
            if length > MAX_REQUEST_BYTES:
                return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is too large.")
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("JSON request body must be an object.")
            if path == "/api/demo/simulate":
                return self._json(DEMO.simulate(str(payload.get("message", ""))))
            if path == "/api/demo/simulate_wc":
                return self._json(DEMO.simulate_wc(str(payload.get("message", ""))))
            if path == "/api/demo/timing":
                log = os.environ.get("DEMO_TIMING_LOG")
                if log:
                    with open(log, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(payload, sort_keys=True) + "\n")
                return self._json({"ok": True})
            return self._error(HTTPStatus.NOT_FOUND, "Not found")
        except (ValueError, json.JSONDecodeError) as exc:
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except RuntimeError as exc:
            return self._error(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
        except Exception:
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "Unexpected server error.")

    def log_message(self, format, *args):
        print(f"[demo] {format % args}")


if __name__ == "__main__":
    port_text = os.environ.get("P300_PROTOTYPE_PORT", "8000")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise SystemExit("P300_PROTOTYPE_PORT must be a numeric local port.") from exc
    print(f"Neural Type demo: http://127.0.0.1:{port}  (presentation: /?present=1)")
    try:
        ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(f"Port {port} is already in use. Set P300_PROTOTYPE_PORT to another local port.") from exc
        raise
