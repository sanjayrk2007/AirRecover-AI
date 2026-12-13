"""Regression tests for src/api/server.py."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.api.server import AirRecoverHandler


def _start_test_server() -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), AirRecoverHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_recovery_run_maps_budget_to_budget_usd() -> None:
    """POST /api/recovery/run must map `budget` to `RecoveryPipelineConfig.budget_usd`."""
    server, base_url = _start_test_server()
    try:
        req = Request(
            f"{base_url}/api/recovery/run",
            data=json.dumps({"scenario_preset": "baseline", "budget": 42000}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))

        assert payload["scenario_preset"] == "baseline"
        pr = payload["pipeline_result"]
        assert pr["run_metadata"]["budget_usd"] == 42000.0
    finally:
        server.shutdown()
        server.server_close()


def test_recovery_run_null_budget_and_unknown_endpoint() -> None:
    """POST /api/recovery/run handles null budget and unknown paths return 404."""
    server, base_url = _start_test_server()
    try:
        req = Request(
            f"{base_url}/api/recovery/run",
            data=json.dumps({"scenario_preset": "baseline", "budget": None}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["pipeline_result"]["run_metadata"]["budget_usd"] is None

        bad_req = Request(
            f"{base_url}/api/nonexistent",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urlopen(bad_req, timeout=5)
            raise AssertionError("Expected 404 for unknown endpoint")
        except HTTPError as err:
            assert err.code == 404
    finally:
        server.shutdown()
        server.server_close()
