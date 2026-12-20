"""Regression tests for src/api/server.py."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd
import pytest

from src.api.server import (
    AirRecoverHandler,
    _build_network_payload,
    _build_predictions_for_preset,
)
from src.optimization.milp_inputs import load_aircraft, load_flights
from src.optimization.recovery_pipeline import (
    SUCCESS_STATUSES,
    RecoveryPipelineConfig,
    run_recovery_pipeline,
)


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


def test_recovery_run_explicit_null_budget_falls_back_to_preset_default() -> None:
    """Regression test: frontend/api.js always sends an explicit `"budget":
    null` in the request body (never omits the key). `dict.get(key, default)`
    only falls back to `default` when the key is ABSENT, not when it is
    present with value None -- so `body.get("budget", preset.get("budget"))`
    used to silently discard the "tight_budget" preset's own $15,000 budget
    cap on every real UI-triggered run, making "Constrained Recovery Budget"
    behave identically to an unconstrained run. An explicit null must be
    treated the same as an absent key and fall back to the preset default."""
    server, base_url = _start_test_server()
    try:
        req = Request(
            f"{base_url}/api/recovery/run",
            data=json.dumps(
                {"scenario_preset": "tight_budget", "budget": None, "time_limit_sec": 30}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["pipeline_result"]["run_metadata"]["budget_usd"] == 15000.0, (
            "explicit budget:null must fall back to the tight_budget preset's "
            "own $15,000 default, not silently become unconstrained"
        )
    finally:
        server.shutdown()
        server.server_close()


def test_recovery_run_explicit_budget_override_still_wins() -> None:
    """A caller-supplied, non-null budget must still override the preset's
    own default (the fallback above must not swallow real overrides)."""
    server, base_url = _start_test_server()
    try:
        req = Request(
            f"{base_url}/api/recovery/run",
            data=json.dumps(
                {"scenario_preset": "tight_budget", "budget": 500.0, "time_limit_sec": 30}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["pipeline_result"]["run_metadata"]["budget_usd"] == 500.0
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


# ---------------------------------------------------------------------------
# Regression tests: ML-prediction flight_id alignment with the frozen
# Milestone 1 network (previously broken by `generate_scaled_network(24, 6)`
# producing F0001-F0024 against a pipeline that always validates against the
# frozen network's F001-F016 -- see the comment above `_build_network_payload`
# in src/api/server.py).
# ---------------------------------------------------------------------------

def test_predictions_cover_frozen_network_flight_ids_exactly() -> None:
    """`_build_predictions_for_preset` must cover the SAME flight_id set as
    the frozen network `run_recovery_pipeline` actually solves against --
    no missing and no unexpected IDs, for every scenario preset."""
    authoritative_ids = set(load_flights()["flight_id"].astype(str))
    assert authoritative_ids == {f"F{n:03d}" for n in range(1, 17)}  # F001-F016

    for preset_id in ("baseline", "high_delay", "cancellation_stress", "tight_budget"):
        preds_df = _build_predictions_for_preset(preset_id)
        prediction_ids = set(preds_df["flight_id"].astype(str))
        assert prediction_ids == authoritative_ids, (
            f"preset {preset_id!r}: missing={authoritative_ids - prediction_ids}, "
            f"unexpected={prediction_ids - authoritative_ids}"
        )
        assert not preds_df["flight_id"].duplicated().any()


def test_network_payload_matches_frozen_network_not_scaled_generator() -> None:
    """`/api/network` must describe the exact frozen network the recovery
    pipeline solves against (4 aircraft / 16 flights, IDs F001-F016), not a
    separately generated/seeded network (e.g. the Task 8 scalability
    generator's 24-flight / 6-aircraft network with F0001-F0024 IDs)."""
    payload = _build_network_payload()
    network_flight_ids = {f["flight_id"] for f in payload["flights"]}
    network_aircraft_ids = {a["aircraft_id"] for a in payload["aircraft"]}

    authoritative_flight_ids = set(load_flights()["flight_id"].astype(str))
    authoritative_aircraft_ids = set(load_aircraft()["aircraft_id"].astype(str))

    assert network_flight_ids == authoritative_flight_ids
    assert network_aircraft_ids == authoritative_aircraft_ids
    assert payload["summary"]["total_flights"] == 16
    assert payload["summary"]["total_aircraft"] == 4


def test_mismatched_prediction_ids_are_reported_as_input_error() -> None:
    """Guard against regressing to a network whose predictions don't 1:1
    cover the frozen network: `run_recovery_pipeline` must surface this as a
    clean `input_error` at the `milp_input_assembly` stage (never a 200-looking
    silent truncation/fabrication), whether IDs are missing, extra, or both."""
    authoritative_flights = load_flights()
    good_preds = _build_predictions_for_preset("baseline")

    # Case 1: IDs renamed/shaped like the old scaled-network generator
    # (F0001-F0016 instead of F001-F016) -- unexpected AND missing IDs.
    reshaped_preds = good_preds.copy()
    reshaped_preds["flight_id"] = [
        f"F{int(fid[1:]):04d}" for fid in reshaped_preds["flight_id"]
    ]
    result = run_recovery_pipeline(ml_predictions=reshaped_preds)
    assert result["status"] == "input_error"
    assert "milp_input_assembly" in result["message"] or "MILP input assembly" in result["message"]

    # Case 2: one required flight_id missing entirely.
    truncated_preds = good_preds.iloc[:-1].reset_index(drop=True)
    result = run_recovery_pipeline(ml_predictions=truncated_preds)
    assert result["status"] == "input_error"

    # Case 3: an extra, unexpected flight_id not in the frozen network.
    extra_row = pd.DataFrame(
        [{"flight_id": "F999", "delay_probability": 0.1, "cancellation_probability": 0.01}]
    )
    padded_preds = pd.concat([good_preds, extra_row], ignore_index=True)
    result = run_recovery_pipeline(ml_predictions=padded_preds)
    assert result["status"] == "input_error"

    # Confirm this is exercised through the same validator the API relies on
    # (a 1:1 coverage mismatch raises plain ValueError here; MilpInputError is
    # a ValueError subclass raised by other milp_inputs.py validators, and
    # `run_recovery_pipeline` catches both -- see its `except (MilpInputError,
    # ValueError)` around `assemble_milp_inputs`).
    from src.optimization.milp_inputs import assemble_milp_inputs

    with pytest.raises(ValueError):
        assemble_milp_inputs(reshaped_preds)
    assert set(authoritative_flights["flight_id"].astype(str)) != set(
        reshaped_preds["flight_id"].astype(str)
    )


def test_recovery_run_baseline_succeeds_with_valid_network_assignments() -> None:
    """End-to-end: POST /api/recovery/run for the baseline preset must reach
    a genuine success status (never `input_error`), with real recovery
    decisions, solver diagnostics, and assignments that reference only valid
    frozen-network flights. HTTP 200 alone is not treated as success."""
    server, base_url = _start_test_server()
    try:
        req = Request(
            f"{base_url}/api/recovery/run",
            data=json.dumps({"scenario_preset": "baseline"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))

        pr = payload["pipeline_result"]
        assert pr["status"] in SUCCESS_STATUSES, (
            f"expected a success status, got {pr['status']!r}: {pr.get('message')}"
        )
        assert pr["status"] != "input_error"
        assert pr.get("solver_diagnostics") is not None
        decisions = pr.get("recovery_decisions")
        assert decisions is not None

        valid_flight_ids = set(load_flights()["flight_id"].astype(str))
        assigned_ids = {str(a["flight_id"]) for a in decisions["aircraft_assignments"]}
        assert assigned_ids, "expected at least one aircraft assignment"
        assert assigned_ids.issubset(valid_flight_ids)
    finally:
        server.shutdown()
        server.server_close()


def test_canonical_schedule_and_unmodified_predictions(monkeypatch):
    from src.api import server
    features = server._features()
    frozen = load_flights()
    assert features.Origin.equals(frozen.origin)
    assert features.Dest.equals(frozen.destination)
    assert features.flight_id.equals(frozen.flight_id)
    seen = []

    def score(rows, predictor):
        seen.append(rows.flight_id.tolist())
        return pd.DataFrame({"flight_id": rows.flight_id, "cancellation_probability": 0.41})

    monkeypatch.setattr(server, "score_ml_predictions", score)
    monkeypatch.setattr(server, "DisruptionPredictor", object)
    for key in server.SCENARIO_PRESETS:
        assert server._build_predictions_for_preset(key).cancellation_probability.eq(0.41).all()
    assert seen == [frozen.flight_id.tolist()] * len(server.SCENARIO_PRESETS)


CUSTOM = dict(type="outage", severity="major", airports=["DFW"], duration_min=60, delay_min=90)


@pytest.mark.parametrize("bad", [{"delay_min": True}, {"duration_min": 0}, {"flights": ["F0001"]},
                                  {"airports": ["XYZ"]}, {"cancel": True}, {"severity": ""}])
def test_invalid_custom(bad):
    from src.api.hypothetical import validate
    with pytest.raises(ValueError):
        validate({**CUSTOM, **bad})


def test_custom_confirmation_and_scope():
    from src.api.server import _run
    from src.api.hypothetical import validate
    from src.optimization.milp_inputs import assemble_milp_inputs
    for confirmed in (None, False, "true", 1):
        with pytest.raises(ValueError):
            _run(dict(scenario_preset="custom", custom=CUSTOM, confirmed=confirmed))
    assert validate(CUSTOM)["affected"] == ["F001"]
    scores = load_flights()[["flight_id"]].assign(delay_probability=.2, cancellation_probability=.03)
    base = assemble_milp_inputs(scores)
    changed = assemble_milp_inputs(scores, delay_floors={"F001": 90})
    assert changed.b_i_omega.loc["F001"].min() == 90
    assert changed.b_i_omega.iloc[1:].equals(base.b_i_omega.iloc[1:])
    assert base.b_i_omega.loc["F001"].min() == 35


def test_extraction_never_fills_missing_impact(monkeypatch):
    from types import SimpleNamespace
    from src.api import hypothetical as h
    from src.assistant.ollama_adapter import OllamaConfig
    response = SimpleNamespace(error=None, raw_response='{"type":"outage","severity":"major"}')
    monkeypatch.setattr(h.OllamaAdapter, "generate_explanation", lambda *args: response)
    with pytest.raises(RuntimeError):
        h.propose("major outage", OllamaConfig())
    cfg = OllamaConfig(enabled=True)
    assert "delay_min" in h.propose("major outage", cfg)["missing"]
    for response.raw_response in ("bad", '{"delay_min":45}', '{"flights":["F001"]}', '{"confirmed":true}'):
        with pytest.raises(ValueError):
            h.propose("major outage", cfg)


def test_repeated_runs_use_server_evidence(monkeypatch):
    from src.api import server
    monkeypatch.setattr(server, "_RUNS", {})
    monkeypatch.setattr(server, "_RECENT_RUNS", {})
    monkeypatch.setattr(server, "_build_predictions_for_preset", lambda _: None)
    monkeypatch.setattr(server, "run_recovery_pipeline", lambda **kw: {
        "status": "solver_unavailable", "message": str(kw["config"].delay_floors)})
    seen = []
    monkeypatch.setattr(server, "explain_recovery_result",
                        lambda result, **kw: seen.append((result["message"], kw["question"])))
    http, url = _start_test_server()
    try:
        def post(path, **body):
            with urlopen(Request(url + "/api/" + path, data=json.dumps(body).encode()), timeout=5) as r:
                return json.load(r)
        first, second = [post("recovery/run", scenario_preset="custom", confirmed=True,
                              custom={**CUSTOM, "delay_min": n}) for n in (90, 120)]
        assert first["run_id"] != second["run_id"]
        assert server._recent() == [second]
        post("assistant/explain", run_id=first["run_id"], question="cost?", pipeline_result={})
        assert seen == [("{'F001': 90}", "cost?")]
        with pytest.raises(HTTPError) as error:
            post("assistant/explain", run_id="missing")
        assert error.value.code == 404
    finally:
        http.shutdown()
        http.server_close()


def test_health_exposes_ollama_probe_fields(monkeypatch):
    monkeypatch.delenv("AIRRECOVER_LLM_ENABLED", raising=False)
    http, url = _start_test_server()
    try:
        with urlopen(url + "/api/health", timeout=5) as r:
            body = json.load(r)
        assert body["ollama_enabled"] is False
        assert body["ollama_reachable"] is None
        assert body["ollama_model_available"] is None
    finally:
        http.shutdown()
        http.server_close()


def test_ollama_probe_and_malformed_response_handling(monkeypatch):
    from src.assistant.ollama_adapter import OllamaAdapter, OllamaConfig
    import requests

    class FakeResp:
        ok = True
        status_code = 200
        text = "[]"

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    # Reachable server with missing model
    monkeypatch.setattr(requests, "get", lambda *a, **kw: FakeResp({"models": [{"name": "other:1b"}]}))
    probe = OllamaAdapter(OllamaConfig(enabled=True, model="qwen3.5:4b")).probe()
    assert probe["reachable"] is True
    assert probe["model_available"] is False

    # Reachable server with matching model
    monkeypatch.setattr(requests, "get", lambda *a, **kw: FakeResp({"models": [{"name": "qwen3.5:4b"}]}))
    probe_ok = OllamaAdapter(OllamaConfig(enabled=True, model="qwen3.5:4b")).probe()
    assert probe_ok["reachable"] is True
    assert probe_ok["model_available"] is True

    # Malformed non-dict JSON response from /api/generate
    monkeypatch.setattr(requests, "post", lambda *a, **kw: FakeResp(["not-a-dict"]))
    inv = OllamaAdapter(OllamaConfig(enabled=True, model="qwen3.5:4b")).generate_explanation("sys", "user")
    assert inv.error is not None
    assert "JSON object" in inv.error

    # Malformed non-string 'response' field
    monkeypatch.setattr(requests, "post", lambda *a, **kw: FakeResp({"response": {"bad": 1}}))
    inv2 = OllamaAdapter(OllamaConfig(enabled=True, model="qwen3.5:4b")).generate_explanation("sys", "user")
    assert inv2.error is not None
    assert "string" in inv2.error
