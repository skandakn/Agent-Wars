"""Security checks for the local browser arena HTTP surface."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import scripts.web_arena as web_arena
from agentwars.sdk_adapter import _redact_sensitive


@pytest.fixture
def arena_server(monkeypatch):
    calls = []
    monkeypatch.setattr(
        web_arena,
        "run_competition",
        lambda *args: calls.append(args) or {"ok": True},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), web_arena.ArenaHandler)
    server.allow_remote = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _post(url: str, payload: bytes, **headers):
    request = Request(url + "/api/compete", data=payload, method="POST")
    request.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        request.add_header(key.replace("_", "-"), value)
    try:
        with urlopen(request, timeout=2) as response:
            return response.status, json.loads(response.read())
    except HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_compete_rejects_invalid_json_and_out_of_range_values(arena_server):
    url, calls = arena_server
    status, _ = _post(url, b"not-json")
    assert status == 400
    status, _ = _post(url, b'{"game":"missing"}')
    assert status == 400
    status, _ = _post(url, b'{"rounds":999}')
    assert status == 400
    assert calls == []


def test_compete_rejects_cross_origin_and_oversized_body(arena_server):
    url, calls = arena_server
    status, _ = _post(url, b"{}", Origin="http://attacker.invalid")
    assert status == 403
    status, _ = _post(url, b" " * (web_arena._MAX_REQUEST_BYTES + 1))
    assert status == 413
    assert calls == []


def test_compete_accepts_bounded_json(arena_server):
    url, calls = arena_server
    status, body = _post(url, b'{"game":"live5","rounds":1,"games":2}')
    assert status == 200 and body == {"ok": True}
    assert calls == [("live5", "sparring", 1, 2, 0.12)]


def test_sdk_payload_redaction_removes_nested_credentials():
    result = _redact_sensitive(
        {"board": [0, 1], "auth": {"api_token": "do-not-log", "mode": "test"}}
    )
    assert result == {
        "board": [0, 1],
        "auth": {"api_token": "<redacted>", "mode": "test"},
    }
