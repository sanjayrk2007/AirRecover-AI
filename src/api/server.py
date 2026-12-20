"""Lightweight HTTP API server for AirRecover-AI.

Exposes the existing ML, MILP recovery pipeline, and LLM explanation services
over JSON HTTP endpoints without modifying production ML/MILP behavior.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

from src.assistant.advisory import advise
from src.api.hypothetical import propose, validate
from src.ml.inference import DisruptionPredictor
from src.optimization.recovery_pipeline import score_ml_predictions
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from src.assistant.ollama_adapter import OllamaAdapter, OllamaConfig
from src.assistant.recovery_context import build_recovery_context
from src.assistant.recovery_explanation import explain_recovery_result
from src.optimization.milp_inputs import load_aircraft, load_flights
from src.optimization.recovery_pipeline import (
    RecoveryPipelineConfig,
    run_recovery_pipeline,
)

# `run_recovery_pipeline` -> `assemble_milp_inputs` always loads the frozen,
# approved Milestone 1 operational network via `load_flights()` /
# `load_aircraft()` (data/synthetic/operations/{flights,aircraft}.csv --
# 4 aircraft, 16 flights, IDs F001-F016). That network is NOT configurable
# by callers (see RecoveryPipelineConfig docstring) -- the pipeline ignores
# whatever flights a caller's ML predictions were derived from and always
# validates/solves against this exact frozen network.
#
# The API layer must therefore build `/api/network` and the ML prediction
# inputs from this SAME frozen network, not from
# `generate_scaled_network(...)` (a larger, differently-seeded, differently
# -IDed network used only by the standalone Task 8 scalability scripts).
# Using `generate_scaled_network(24, 6)` here produced flight IDs
# (F0001-F0024, 24 flights) that never matched the frozen network's flight
# IDs (F001-F016, 16 flights) that `assemble_milp_inputs` actually validates
# against, which is the root cause of the `input_error` at
# `milp_input_assembly`: a 1:1 ML-prediction coverage mismatch
# (`scenario_framework.validate_ml_predictions`), not a cosmetic ID-format
# difference and not something a mere rename could fix, since the two
# networks also differ in flight count, routes, and aircraft.

# Standard US hub airport coordinates for geospatial network visualization
AIRPORT_COORDS: dict[str, dict[str, Any]] = {
    "ATL": {"name": "Hartsfield-Jackson Atlanta", "lat": 33.6407, "lon": -84.4277},
    "ORD": {"name": "Chicago O'Hare", "lat": 41.9742, "lon": -87.9073},
    "DFW": {"name": "Dallas/Fort Worth", "lat": 32.8998, "lon": -97.0403},
    "DEN": {"name": "Denver International", "lat": 39.8561, "lon": -104.6737},
    "LAX": {"name": "Los Angeles International", "lat": 33.9416, "lon": -118.4085},
    "JFK": {"name": "John F. Kennedy", "lat": 40.6413, "lon": -73.7781},
    "SFO": {"name": "San Francisco International", "lat": 37.6213, "lon": -122.3790},
    "SEA": {"name": "Seattle-Tacoma", "lat": 47.4502, "lon": -122.3088},
    "MIA": {"name": "Miami International", "lat": 25.7959, "lon": -80.2870},
    "BOS": {"name": "Boston Logan", "lat": 42.3656, "lon": -71.0096},
    "CLT": {"name": "Charlotte Douglas", "lat": 35.2144, "lon": -80.9473},
    "LAS": {"name": "Harry Reid Las Vegas", "lat": 36.0840, "lon": -115.1537},
    "PHX": {"name": "Phoenix Sky Harbor", "lat": 33.4373, "lon": -112.0078},
    "IAH": {"name": "George Bush Intercontinental", "lat": 29.9902, "lon": -95.3368},
    "MSP": {"name": "Minneapolis-Saint Paul", "lat": 44.8848, "lon": -93.2223},
    "DTW": {"name": "Detroit Metropolitan", "lat": 42.2162, "lon": -83.3554},
    "EWR": {"name": "Newark Liberty", "lat": 40.6895, "lon": -74.1745},
    "MCO": {"name": "Orlando International", "lat": 28.4312, "lon": -81.3081},
}

SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "baseline": {
        "id": "baseline",
        "label": "Baseline Operations",
        "description": "Nominal ML disruption probabilities on the Milestone 1 network.",
        "delay_scale": 1.0,
        "cancel_scale": 1.0,
        "budget": None,
    },
    "high_delay": {
        "id": "high_delay",
        "label": "Severe Hub Congestion",
        "description": "Elevated departure delay probabilities across major hubs.",
        "delay_scale": 1.85,
        "cancel_scale": 1.2,
        "budget": None,
    },
    "cancellation_stress": {
        "id": "cancellation_stress",
        "label": "Cancellation Stress",
        "description": "High cancellation risk testing aircraft reassignment and tail swaps.",
        "delay_scale": 1.4,
        "cancel_scale": 2.5,
        "budget": None,
    },
    "tight_budget": {
        "id": "tight_budget",
        "label": "Constrained Recovery Budget",
        "description": "Recovery optimization under a strict operational cost cap.",
        "delay_scale": 1.5,
        "cancel_scale": 1.5,
        "budget": 15000.0,
    },
}

# In-memory cache of the most recent scenario runs for comparison
_RECENT_RUNS: dict[str, dict[str, Any]] = {}


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas types into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return _json_safe(obj.to_dict(orient="records"))
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if pd.isna(obj) if not isinstance(obj, (str, bytes, bool)) else False:
        return None
    return obj


def _build_network_payload() -> dict[str, Any]:
    """Load the frozen, approved Milestone 1 synthetic network (the exact
    network `run_recovery_pipeline` solves against) and enrich airports with
    coordinates for the frontend map."""
    flights_df = load_flights()
    aircraft_df = load_aircraft()
    airports_used = sorted(
        set(flights_df["origin"].astype(str)).union(set(flights_df["destination"].astype(str)))
    )
    airports = []
    for code in airports_used:
        coords = AIRPORT_COORDS[code]
        airports.append({"code": code, **coords})

    flights = _json_safe(flights_df.to_dict(orient="records"))
    aircraft = _json_safe(aircraft_df.to_dict(orient="records"))
    return {
        "airports": airports,
        "flights": flights,
        "aircraft": aircraft,
        "summary": {
            "total_flights": len(flights),
            "total_aircraft": len(aircraft),
            "total_airports": len(airports),
        },
    }


_LOCK = Lock()
_RUNS = {}
SOURCE = ("Model scores on synthetic schedules with UTC hours, approximate great-circle "
          "miles and pooled synthetic demo history. Risk is before scenario adjustments.")


def _features():
    flights = load_flights()
    # Fixture routes differ from the operational network. Use only pooled
    # historical priors, never row position or the fixture's schedule.
    fixture = pd.read_csv(Path(__file__).resolve().parents[2] / "tests/fixtures/sample_or_demo_flights.csv")
    history = fixture.filter(regex="^(origin|route|dest)_").median()
    x = pd.DataFrame([history.to_dict()] * len(flights), index=flights.index)
    x["flight_id"], x["Origin"], x["Dest"] = flights.flight_id, flights.origin, flights.destination
    dep, arr = flights.scheduled_departure_utc, flights.scheduled_arrival_utc
    x["FlightDate"] = dep.dt.strftime("%Y-%m-%d")
    x["day_of_week"], x["day_of_month"], x["month"] = dep.dt.day_of_week, dep.dt.day, dep.dt.month
    x["is_weekend"] = (dep.dt.day_of_week >= 5).astype(int)
    x["scheduled_duration"] = (arr - dep).dt.total_seconds() / 60
    for prefix, times in (("dep", dep), ("arr", arr)):
        angle = times.dt.hour * np.pi / 12
        x[prefix + "_hour_sin"], x[prefix + "_hour_cos"] = np.sin(angle), np.cos(angle)

    def miles(origin, dest):
        a, b = AIRPORT_COORDS[origin], AIRPORT_COORDS[dest]
        lat, lon, lat2, lon2 = np.radians([a["lat"], a["lon"], b["lat"], b["lon"]])
        h = np.sin((lat2-lat)/2)**2 + np.cos(lat)*np.cos(lat2)*np.sin((lon2-lon)/2)**2
        return 7918 * np.arcsin(np.sqrt(h))

    x["distance"] = [miles(o, d) for o, d in zip(x.Origin, x.Dest)]
    return x


def _build_predictions_for_preset(preset_id):
    if preset_id not in SCENARIO_PRESETS:
        raise ValueError("Unknown preset")
    return score_ml_predictions(_features(), DisruptionPredictor())


def _run(body):
    custom = body.get("custom")
    key = body.get("scenario_preset", "baseline")
    if key == "custom":
        if body.get("confirmed") is not True:
            raise ValueError("Explicit confirmation required")
        preview = validate(custom)
        floors = dict.fromkeys(preview["affected"], custom["delay_min"])
        preset = SCENARIO_PRESETS["baseline"]
    elif isinstance(key, str) and key in SCENARIO_PRESETS and body.get("custom") is None:
        preset, floors = SCENARIO_PRESETS[key], {}
    else:
        raise ValueError("Invalid scenario")
    budget = body.get("budget")
    if budget is None:
        budget = preset["budget"]
    limit = body.get("time_limit_sec", 30)
    if type(limit) not in (float, int) or not 0 < limit <= 300:
        raise ValueError("Time limit must be in (0, 300] seconds")
    if budget is not None and (type(budget) not in (float, int) or not 0 <= budget < float("inf")):
        raise ValueError("Invalid budget")
    config = RecoveryPipelineConfig(budget_usd=budget, time_limit_sec=limit,
                                    delay_floors=floors, delay_scale=preset["delay_scale"],
                                    cancel_scale=preset["cancel_scale"])
    try:
        scores = _build_predictions_for_preset(preset["id"])
    except Exception as exc:
        raise RuntimeError("ML unavailable. Check model artifacts, fixture and library versions.") from exc
    result = run_recovery_pipeline(ml_predictions=scores, config=config)
    run_id = uuid4().hex
    result.setdefault("run_metadata", {})["run_id"] = run_id
    if result.get("ml_predictions"):
        result["ml_predictions"]["note"] = SOURCE
    payload = _json_safe({
        "run_id": run_id, "scenario_preset": key,
        "configuration": {**vars(config), "custom": custom},
        "pipeline_result": result, "recovery_context": build_recovery_context(result),
    })
    json.dumps(payload, allow_nan=False)
    with _LOCK:
        _RECENT_RUNS[key] = payload
        _RUNS[payload["run_id"]] = payload
        if len(_RUNS) > 64:
            del _RUNS[next(iter(_RUNS))]
    return payload


def _recent():
    with _LOCK:
        return list(_RECENT_RUNS.values())


class AirRecoverHandler(BaseHTTPRequestHandler):
    """HTTP request handler for AirRecover-AI API."""

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(_json_safe(payload), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/api/health":
                cfg = OllamaConfig.from_env()
                probe = OllamaAdapter(cfg).probe()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "airrecover-ai-api",
                        "ollama_enabled": cfg.enabled,
                        "ollama_model": cfg.model,
                        "ollama_reachable": probe["reachable"],
                        "ollama_model_available": probe["model_available"],
                    },
                )
            elif path == "/api/network":
                self._send_json(HTTPStatus.OK, _build_network_payload())
            elif path == "/api/recovery/scenarios":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "presets": list(SCENARIO_PRESETS.values()) + [{"id": "custom", "label": "Hypothetical delay"}],
                        "recent_runs": _recent(),
                    },
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except RuntimeError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        except Exception:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Backend request failed"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
            if not isinstance(body, dict):
                raise ValueError("Expected JSON object")
            if path == "/api/recovery/run":
                self._send_json(HTTPStatus.OK, _run(body))
            elif path == "/api/assistant/advice":
                self._send_json(HTTPStatus.OK, advise(body, OllamaConfig.from_env()))
            elif path == "/api/assistant/propose":
                self._send_json(HTTPStatus.OK, propose(body.get("description"), OllamaConfig.from_env()))
            elif path == "/api/recovery/preview":
                self._send_json(HTTPStatus.OK, validate(body.get("custom")))
            elif path == "/api/assistant/explain":
                run_id = body.get("run_id")
                question = body.get("question", "")
                if not isinstance(question, str) or len(question) > 2000:
                    raise ValueError("Invalid question")
                with _LOCK:
                    run = _RUNS.get(str(run_id)) or next(
                        (r for r in _RECENT_RUNS.values() if r["run_id"] == run_id), None)
                if not run:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run unavailable. Refresh or rerun."})
                    return
                pipeline_result = run["pipeline_result"]
                context = run["recovery_context"]
                cfg = OllamaConfig.from_env()
                explanation = explain_recovery_result(pipeline_result, config=cfg, question=question)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ollama_enabled": cfg.enabled,
                        "ollama_model": cfg.model,
                        "explanation": explanation,
                        "recovery_context": context,
                    },
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except RuntimeError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        except Exception:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Backend request failed"})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep server logs concise
        pass


def main() -> None:
    port = int(os.environ.get("AIRRECOVER_API_PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), AirRecoverHandler)
    print(f"AirRecover-AI API listening on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
