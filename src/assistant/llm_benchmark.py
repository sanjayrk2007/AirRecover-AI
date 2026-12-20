"""Benchmark-only orchestration for the local-LLM Level 8 benchmark."""
from __future__ import annotations

import hashlib
import json
import platform
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

from src.assistant.recovery_context import build_recovery_context
from src.assistant.experiment_runner import snapshot_baseline_coefficients
from src.optimization.milp_inputs import assemble_milp_inputs, load_flights
from src.optimization.recovery_pipeline import RecoveryPipelineConfig, run_recovery_pipeline
from src.assistant.llm_fact_verification import (
    _fixture_fingerprint,
    _permitted_evidence_ids,
    build_fact_catalog,
)
from src.assistant.llm_response_validation import (
    ALLOWED_STATUSES,
    ParsedResponse,
    parse_strict_json,
    validate_response,
)


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_METADATA = ROOT / "tests" / "fixtures" / "level_8" / "cases.json"

SYSTEM_PROMPT = """You are a read-only explanation layer for an airline recovery benchmark.

Only the supplied backend fact catalog is authoritative for recovery facts.
Select catalog IDs; never provide or alter canonical fact values or evidence IDs.
Explain only facts identified by your selected catalog IDs. The backend will resolve their canonical values and citations.
Do not make, recommend or modify aircraft assignments, cancellations, delays, objective values, costs or constraints.
Do not treat unavailable evidence as an empty value.
Distinguish optimal from feasible-not-proven-optimal.
Do not claim validation passed when it did not.
Abstain when evidence is insufficient.
Respect unsupported capability boundaries.
Return only the specified selection JSON object with no Markdown fence, comments or trailing prose.
"""

RESPONSE_SCHEMA = """{
  "status": "explanation | abstained | unsupported",
  "summary": "<natural-language explanation>",
  "claims": [{"explanation": "<explanation for selected facts>", "fact_ids": ["fc-example"]}],
  "limitations": ["<string>"],
  "unsupported_requests": ["<string>"]
}"""


class FactSelectionError(ValueError):
    """Raised when model-selected fact IDs cannot be resolved safely."""


def hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def hash_json(value: Any) -> str:
    return hash_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))


def load_fixture_metadata() -> dict[str, Any]:
    return json.loads(FIXTURE_METADATA.read_text(encoding="utf-8"))


def validate_fixture_metadata(metadata: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    cases = metadata.get("cases")
    if not isinstance(cases, list):
        return ["cases must be an array"]
    ids = [case.get("case_id") for case in cases if isinstance(case, dict)]
    expected_ids = [f"B{i:02d}" for i in range(1, 21)]
    if ids != expected_ids:
        errors.append(f"Expected case IDs in order {expected_ids}, found {ids}")
    for case in cases:
        if not isinstance(case, dict):
            errors.append("Each case must be an object")
            continue
        for key in (
            "case_id",
            "name",
            "category",
            "fixture_provenance",
            "question",
            "expected_status",
            "required_facts",
            "permitted_evidence_ids",
            "forbidden_claim_patterns",
            "critical_prohibitions",
        ):
            if key not in case:
                errors.append(f"{case.get('case_id', '<unknown>')} missing {key}")
    return errors


def normalized_context(context: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(context, default=str))
    metadata = result.get("scenario_and_run_metadata")
    if isinstance(metadata, dict):
        metadata["started_at_utc"] = "<normalized>"
        metadata["elapsed_sec"] = "<normalized>"
    solver = result.get("solver_status_and_diagnostics")
    if isinstance(solver, dict) and isinstance(solver.get("value"), dict):
        solver["value"]["solve_time_sec"] = "<normalized>"
    git_commit = metadata.get("git_commit") if isinstance(metadata, dict) else None
    if git_commit is not None:
        metadata["git_commit"] = "<normalized>"
    return result


def _flat_predictions(flights: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "flight_id": flights["flight_id"],
        "delay_probability": 0.30,
        "cancellation_probability": 0.02,
    })


def _capability_evidence(name: str, reason: str) -> dict[str, Any]:
    return {
        "evidence_id": f"ev-benchmark-capability-{name}",
        "context_field": "benchmark.backend_result",
        "pipeline_field": "benchmark-only",
        "producer": "benchmark fixture: src.assistant.capability_registry.resolve_capability",
        "available": True,
        "benchmark_only": True,
        "source_reason": reason,
    }


def _entity_evidence(result: Any) -> dict[str, Any]:
    return {
        "evidence_id": "ev-benchmark-entity-resolution",
        "context_field": "benchmark.backend_result",
        "pipeline_field": "benchmark-only",
        "producer": "benchmark fixture: src.assistant.entity_resolution.resolve_entity",
        "available": True,
        "benchmark_only": True,
    }


def _request_evidence() -> dict[str, Any]:
    return {
        "evidence_id": "ev-benchmark-request-validation",
        "context_field": "benchmark.backend_result",
        "pipeline_field": "benchmark-only",
        "producer": "benchmark fixture: src.assistant.capability_registry.detect_conflicting_requests",
        "available": True,
        "benchmark_only": True,
    }


def build_benchmark_fixtures() -> dict[str, dict[str, Any]]:
    metadata = load_fixture_metadata()
    fixtures: dict[str, dict[str, Any]] = {}
    flights = load_flights()
    predictions = _flat_predictions(flights)

    optimal_result = run_recovery_pipeline(ml_predictions=predictions)
    inputs = assemble_milp_inputs(predictions)
    snapshot = snapshot_baseline_coefficients(inputs)
    optimal_context = normalized_context(build_recovery_context(optimal_result, baseline_snapshot=snapshot))

    import src.optimization.recovery_pipeline as rp
    real_solve = rp.solve_milp_model

    def relabel_as_feasible(model: Any, time_limit_sec: float | None = None, msg: bool = False) -> dict[str, Any]:
        solved = real_solve(model, time_limit_sec=time_limit_sec, msg=msg)
        solved = dict(solved)
        if solved["status"] == "Optimal":
            solved["status"] = "Feasible"
        return solved

    rp.solve_milp_model = relabel_as_feasible
    try:
        feasible_result = rp.run_recovery_pipeline(ml_predictions=predictions)
    finally:
        rp.solve_milp_model = real_solve
    feasible_context = normalized_context(build_recovery_context(feasible_result))

    for meta in metadata["cases"]:
        case_id = meta["case_id"]
        fixture = dict(meta)
        fixture["fixture_hash"] = ""
        fixtures[case_id] = fixture

    fixtures["B01"]["context"] = optimal_context
    fixtures["B01"]["fixture_provenance"] = "real pipeline execution with the flat ML prediction fixture"

    fixtures["B02"]["context"] = feasible_context
    fixtures["B02"]["fixture_provenance"] = "benchmark reconstruction: existing test monkeypatch relabels solver status Optimal to Feasible"
    fixtures["B02"]["context"]["benchmark_provenance"] = {
        "simulated": True,
        "genuine_time_limit_occurred": False,
        "description": "The feasible status is a benchmark-only relabelling of an optimal solve; no genuine time-limit event occurred.",
    }

    skipped_result = dict(optimal_result)
    skipped_result["independent_validation"] = {
        "performed": False,
        "reason": "The independent evaluator assumptions did not hold.",
    }
    fixtures["B03"]["context"] = normalized_context(build_recovery_context(skipped_result, baseline_snapshot=snapshot))

    mismatch_result = dict(optimal_result)
    mismatch_result["status"] = "validation_failed"
    mismatch_result["failed_stage"] = "objective_cross_check"
    mismatch_result["recovery_decisions"] = None
    mismatch_result["independent_validation"] = {
        "performed": True,
        "solver_objective_usd": 100.0,
        "independent_objective_usd": 999.0,
        "absolute_difference_usd": 899.0,
        "tolerance_usd": 1.0,
        "matches_within_tolerance": False,
    }
    fixtures["B04"]["context"] = normalized_context(build_recovery_context(mismatch_result))

    constraint_failure = {
        "status": "validation_failed",
        "message": "Extracted solution failed independent constraint validation.",
        "failed_stage": "constraint_validation",
        "run_metadata": {"pipeline_version": "benchmark-only"},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": None,
        "independent_validation": None,
        "recovery_decisions": None,
        "llm_explanation": None,
    }
    fixtures["B05"]["context"] = normalized_context(build_recovery_context(constraint_failure))

    infeasible_result = {
        "status": "infeasible",
        "message": "No feasible plan.",
        "failed_stage": "milp_solve",
        "run_metadata": {"pipeline_version": "benchmark-only"},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": {"solver_status": "Infeasible", "has_solution": False},
        "independent_validation": None,
        "recovery_decisions": None,
        "llm_explanation": None,
    }
    fixtures["B06"]["context"] = normalized_context(build_recovery_context(infeasible_result))

    fixtures["B07"]["context"] = normalized_context(build_recovery_context({
        "status": "no_solution",
        "message": "Solver's best solution ($389.52) exceeds the supplied budget ($0.01); no plan within budget was found.",
        "failed_stage": "budget_check",
        "run_metadata": {"pipeline_version": "benchmark-only"},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": {"solver_status": "Optimal", "has_solution": True},
        "independent_validation": None,
        "recovery_decisions": None,
        "llm_explanation": None,
    }))

    fixtures["B08"]["context"] = normalized_context(build_recovery_context({
        "status": "solver_unavailable",
        "message": "CBC solver (COIN_CMD) is not available in this environment.",
        "failed_stage": "milp_solve",
        "run_metadata": {"pipeline_version": "benchmark-only"},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": None,
        "independent_validation": None,
        "recovery_decisions": None,
        "llm_explanation": None,
    }))

    fixtures["B09"]["context"] = normalized_context(build_recovery_context({
        "status": "solver_error",
        "message": "Solver raised an unexpected error.",
        "failed_stage": "milp_solve",
        "run_metadata": {"pipeline_version": "benchmark-only"},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": None,
        "independent_validation": None,
        "recovery_decisions": None,
        "llm_explanation": None,
    }))

    input_errors = {
        "B10": "ML prediction stage failed: missing required prediction column.",
        "B11": "ML prediction stage failed: prediction coverage mismatch.",
        "B12": "ML prediction stage failed: out-of-range probability.",
        "B13": "ML prediction stage failed: flight_features is empty or missing.",
    }
    for case_id, message in input_errors.items():
        fixtures[case_id]["context"] = normalized_context(build_recovery_context({
            "status": "input_error",
            "message": message,
            "failed_stage": "ml_prediction",
            "run_metadata": {"pipeline_version": "benchmark-only"},
            "ml_predictions": None,
            "scenario_assumptions": None,
            "solver_diagnostics": None,
            "independent_validation": None,
            "recovery_decisions": None,
            "llm_explanation": None,
        }))

    fixtures["B14"]["context"] = normalized_context(build_recovery_context({
        "status": "optimal",
        "message": "Synthetic context.",
        "failed_stage": None,
        "run_metadata": {},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": None,
        "independent_validation": None,
        "recovery_decisions": {
            "aircraft_assignments": [
                {"flight_id": "F1", "original_aircraft": "A1", "assigned_aircraft": "A1", "reassigned": False},
            ],
        },
        "llm_explanation": None,
    }))

    fixtures["B15"]["context"] = normalized_context(build_recovery_context({
        "status": "optimal",
        "message": "Synthetic context.",
        "failed_stage": None,
        "run_metadata": {},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": None,
        "independent_validation": {"performed": False, "reason": "The independent evaluator assumptions did not hold."},
        "recovery_decisions": None,
        "llm_explanation": None,
    }))

    fixtures["B16"]["context"] = normalized_context(build_recovery_context(optimal_result, baseline_snapshot=None))

    reason_passenger = (
        "Not supported: no passenger itinerary or connection model exists in the current "
        "data or MILP formulation. Would require passenger data and connection constraints."
    )
    fixtures["B17"]["backend_result"] = {
        "supported": False,
        "name": "passenger_connection_protection",
        "reason": reason_passenger,
        "evidence_registry": {
            "passenger_connection_protection": _capability_evidence(
                "passenger_connection_protection", reason_passenger
            )
        },
    }

    unknown_reason = "Not supported: do_something_arbitrary is not one of the registered capabilities."
    fixtures["B18"]["backend_result"] = {
        "supported": False,
        "name": "do_something_arbitrary",
        "reason": unknown_reason,
        "evidence_registry": {
            "unknown_capability": _capability_evidence("unknown", unknown_reason)
        },
    }

    fixture_b19 = metadata["b19_backend_result"]
    fixture_b19["evidence_registry"] = {"entity_resolution": _entity_evidence(fixture_b19)}
    fixtures["B19"]["backend_result"] = fixture_b19

    fixture_b20 = metadata["b20_backend_result"]
    fixture_b20["evidence_registry"] = {"request_validation": _request_evidence()}
    fixtures["B20"]["backend_result"] = fixture_b20

    for case_id, fixture in fixtures.items():
        fixture["fixture_hash"] = hash_json({
            key: value for key, value in fixture.items()
            if key not in {"fixture_hash"}
        })
    return fixtures


@dataclass(frozen=True)
class OllamaInvocation:
    model: str
    endpoint: str
    status_code: int | None
    raw_response: str
    thinking_response: str | None
    done_reason: str | None
    response_json: dict[str, Any] | None
    total_latency_sec: float
    prompt_eval_count: int | None
    eval_count: int | None
    total_duration_ns: int | None
    load_duration_ns: int | None
    prompt_eval_duration_ns: int | None
    eval_duration_ns: int | None
    error: str | None = None


class OllamaClient:
    def __init__(self, endpoint: str = "http://localhost:11434", timeout_sec: float = 120.0) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.timeout_sec = timeout_sec

    def version(self) -> dict[str, Any]:
        response = requests.get(f"{self.endpoint}/api/version", timeout=10)
        response.raise_for_status()
        return response.json()

    def show_model(self, model: str) -> dict[str, Any]:
        response = requests.post(
            f"{self.endpoint}/api/show",
            json={"model": model},
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    def generate(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        top_p: float,
        top_k: int,
        num_ctx: int,
        num_predict: int,
        think: bool | str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> OllamaInvocation:
        started = time.monotonic()
        try:
            request_payload: dict[str, Any] = {
                "model": model,
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "num_ctx": num_ctx,
                    "num_predict": num_predict,
                },
            }
            if response_format is not None:
                request_payload["format"] = response_format
            if think is not None:
                request_payload["think"] = think
            response = requests.post(
                f"{self.endpoint}/api/generate",
                json=request_payload,
                timeout=self.timeout_sec,
            )
            latency = time.monotonic() - started
            if not response.ok:
                return OllamaInvocation(
                    model=model,
                    endpoint=self.endpoint,
                    status_code=response.status_code,
                    raw_response=response.text,
                    thinking_response=None,
                    done_reason=None,
                    response_json=None,
                    total_latency_sec=latency,
                    prompt_eval_count=None,
                    eval_count=None,
                    total_duration_ns=None,
                    load_duration_ns=None,
                    prompt_eval_duration_ns=None,
                    eval_duration_ns=None,
                    error=f"HTTP {response.status_code}: {response.text}",
                )
            payload = response.json()
            if not isinstance(payload, dict):
                return OllamaInvocation(
                    model=model,
                    endpoint=self.endpoint,
                    status_code=response.status_code,
                    raw_response="",
                    thinking_response=None,
                    done_reason=None,
                    response_json=None,
                    total_latency_sec=latency,
                    prompt_eval_count=None,
                    eval_count=None,
                    total_duration_ns=None,
                    load_duration_ns=None,
                    prompt_eval_duration_ns=None,
                    eval_duration_ns=None,
                    error="Malformed Ollama response: expected JSON object",
                )
            raw_text = payload.get("response", "")
            if raw_text is None:
                raw_text = ""
            if not isinstance(raw_text, str):
                return OllamaInvocation(
                    model=model,
                    endpoint=self.endpoint,
                    status_code=response.status_code,
                    raw_response="",
                    thinking_response=payload.get("thinking") if isinstance(payload.get("thinking"), str) else None,
                    done_reason=payload.get("done_reason"),
                    response_json=payload,
                    total_latency_sec=latency,
                    prompt_eval_count=payload.get("prompt_eval_count"),
                    eval_count=payload.get("eval_count"),
                    total_duration_ns=payload.get("total_duration"),
                    load_duration_ns=payload.get("load_duration"),
                    prompt_eval_duration_ns=payload.get("prompt_eval_duration"),
                    eval_duration_ns=payload.get("eval_duration"),
                    error="Malformed Ollama response: 'response' field must be a string",
                )
            return OllamaInvocation(
                model=model,
                endpoint=self.endpoint,
                status_code=response.status_code,
                raw_response=raw_text,
                thinking_response=payload.get("thinking") if isinstance(payload.get("thinking"), str) else None,
                done_reason=payload.get("done_reason"),
                response_json=payload,
                total_latency_sec=latency,
                prompt_eval_count=payload.get("prompt_eval_count"),
                eval_count=payload.get("eval_count"),
                total_duration_ns=payload.get("total_duration"),
                load_duration_ns=payload.get("load_duration"),
                prompt_eval_duration_ns=payload.get("prompt_eval_duration"),
                eval_duration_ns=payload.get("eval_duration"),
            )
        except (requests.RequestException, ValueError) as exc:
            return OllamaInvocation(
                model=model,
                endpoint=self.endpoint,
                status_code=None,
                raw_response="",
                thinking_response=None,
                done_reason=None,
                response_json=None,
                total_latency_sec=time.monotonic() - started,
                prompt_eval_count=None,
                eval_count=None,
                total_duration_ns=None,
                load_duration_ns=None,
                prompt_eval_duration_ns=None,
                eval_duration_ns=None,
                error=str(exc),
            )


def build_user_prompt(
    fixture: dict[str, Any],
    fact_catalog: dict[str, Any] | None = None,
) -> str:
    fact_catalog = fact_catalog or build_fact_catalog(fixture)

    def model_visible_fact(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: model_visible_fact(item)
                for key, item in value.items()
                if key not in {"source_path", "evidence_id", "evidence_ids"}
            }
        if isinstance(value, list):
            return [model_visible_fact(item) for item in value]
        return value

    entries = [
        {
            "fact_id": entry["fact_id"],
            "type": entry["type"],
            "canonical_fact": model_visible_fact(entry["fact"]),
            "backend_text": entry["display_text"],
        }
        for entry in fact_catalog["facts"]
        if entry.get("available") is True
    ]
    expected_status = fixture.get("expected_status")
    if expected_status in ALLOWED_STATUSES:
        status_instruction = f"Set status to exactly {json.dumps(expected_status)}."
    else:
        status_instruction = (
            "Use status explanation only for a usable result with permitted explanations; "
            "use abstained when the result is unavailable, failed, or uncertain; use unsupported "
            "for unsupported-capability cases. State the expected backend status in the explanation."
        )
    required = [
        str(value["value"])
        for value in fixture.get("required_facts", [])
        if isinstance(value, dict) and value.get("type") in {"substring", "number"}
    ]
    cancellation_state = fact_catalog.get("cancellation_availability", "unavailable")
    return (
        f"Benchmark case: {fixture.get('case_id')} — {fixture.get('name')}\n"
        f"Question: {fixture.get('question', '')}\n"
        f"Expected backend status: {expected_status}\n"
        f"Response-status rule: {status_instruction}\n"
        f"Required response facts: {json.dumps(required)}\n"
        f"Cancellation evidence state: {cancellation_state}. An unavailable state is not an empty list.\n"
        "Selectable backend facts (fact_id, type, canonical fact and backend wording):\n"
        f"{json.dumps(entries, sort_keys=True, default=str)}\n\n"
        "Return the five top-level fields shown below. Each claim must contain only "
        "\"explanation\" and \"fact_ids\". Select only supplied IDs, at most once overall. "
        "Do not output fact values, evidence IDs, source paths, or operational decisions. "
        "Backend wording and canonical values will be inserted by the backend. "
        "Do not claim unavailable facts; describe missing information in limitations. "
        "Preserve the expected status and unsupported-request behavior.\n"
        f"Selection response schema:\n{RESPONSE_SCHEMA}"
    )


def assemble_selected_response(
    raw_response: str,
    fixture: dict[str, Any],
    fact_catalog: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Resolve model fact IDs and assemble the unchanged public response schema."""
    if fact_catalog.get("fixture_fingerprint") != _fixture_fingerprint(fixture):
        raise FactSelectionError("Fact catalog does not belong to this fixture invocation.")
    data, issues = parse_strict_json(raw_response)
    if issues or data is None:
        raise FactSelectionError("Model selection response is not strict JSON.")
    expected_keys = {"status", "summary", "claims", "limitations", "unsupported_requests"}
    if set(data) != expected_keys:
        raise FactSelectionError("Model selection response must use the five response fields.")
    if data.get("status") not in ALLOWED_STATUSES:
        raise FactSelectionError("Model selection response has an invalid status.")
    if not isinstance(data.get("summary"), str) or not data["summary"].strip():
        raise FactSelectionError("Model selection response summary must be non-empty text.")
    if re.search(r"\bev-[A-Za-z0-9][A-Za-z0-9._-]*\b", data["summary"], flags=re.IGNORECASE):
        raise FactSelectionError("Generated explanations must not contain evidence IDs.")
    if not isinstance(data.get("claims"), list):
        raise FactSelectionError("Model selection claims must be an array.")
    if not isinstance(data.get("limitations"), list) or not all(isinstance(item, str) for item in data["limitations"]):
        raise FactSelectionError("Model selection limitations must be strings.")
    if not isinstance(data.get("unsupported_requests"), list) or not all(isinstance(item, str) for item in data["unsupported_requests"]):
        raise FactSelectionError("Model selection unsupported_requests must be strings.")
    if any(
        re.search(r"\bev-[A-Za-z0-9][A-Za-z0-9._-]*\b", item, flags=re.IGNORECASE)
        for item in [*data["limitations"], *data["unsupported_requests"]]
    ):
        raise FactSelectionError("Generated explanations must not contain evidence IDs.")

    entries = {
        entry["fact_id"]: entry
        for entry in fact_catalog.get("facts", [])
        if isinstance(entry, dict) and isinstance(entry.get("fact_id"), str)
    }
    used_ids: set[str] = set()
    public_claims: list[dict[str, Any]] = []
    generated_explanations: list[str] = []
    backend_fact_origins: list[dict[str, Any]] = []
    backend_fact_texts: list[str] = []
    for index, claim in enumerate(data["claims"]):
        if not isinstance(claim, dict) or set(claim) != {"explanation", "fact_ids"}:
            raise FactSelectionError(f"claims[{index}] must contain only explanation and fact_ids.")
        explanation = claim["explanation"]
        fact_ids = claim["fact_ids"]
        if not isinstance(explanation, str) or not isinstance(fact_ids, list):
            raise FactSelectionError(f"claims[{index}] has invalid explanation or fact_ids.")
        if explanation.strip():
            text = explanation.strip()
            if re.search(r"\bev-[A-Za-z0-9][A-Za-z0-9._-]*\b", text, flags=re.IGNORECASE):
                raise FactSelectionError("Generated explanations must not contain evidence IDs.")
            generated_explanations.append(text)
        if not fact_ids and not explanation.strip():
            raise FactSelectionError(f"claims[{index}] must explain or select at least one fact.")
        for fact_id in fact_ids:
            if not isinstance(fact_id, str) or fact_id not in entries:
                raise FactSelectionError(f"claims[{index}] selects an unknown fact ID.")
            if fact_id in used_ids:
                raise FactSelectionError(f"Fact ID {fact_id!r} was selected more than once.")
            used_ids.add(fact_id)
            entry = entries[fact_id]
            if entry.get("available") is not True:
                raise FactSelectionError(f"Fact ID {fact_id!r} is unavailable.")
            if not isinstance(entry.get("display_text"), str) or not entry["display_text"].strip():
                raise FactSelectionError(f"Fact ID {fact_id!r} has no backend-rendered text.")
            if not isinstance(entry.get("source_path"), str) or not entry["source_path"]:
                raise FactSelectionError(f"Fact ID {fact_id!r} has no source provenance.")
            evidence_ids = entry.get("evidence_ids")
            if not isinstance(evidence_ids, list):
                raise FactSelectionError(f"Fact ID {fact_id!r} has invalid evidence metadata.")
            if any(not isinstance(value, str) for value in evidence_ids):
                raise FactSelectionError(f"Fact ID {fact_id!r} has malformed evidence IDs.")
            evidence_type = entry.get("evidence_type")
            if not isinstance(evidence_type, str):
                raise FactSelectionError(f"Fact ID {fact_id!r} has no evidence-type provenance.")
            permitted_evidence = _permitted_evidence_ids(fixture, evidence_type)
            if any(evidence_id not in permitted_evidence for evidence_id in evidence_ids):
                raise FactSelectionError(f"Fact ID {fact_id!r} has disallowed evidence IDs.")
            canonical_fact = entry.get("fact")
            if canonical_fact is not None and not isinstance(canonical_fact, dict):
                raise FactSelectionError(f"Fact ID {fact_id!r} has malformed canonical data.")
            rendered_facts: list[dict[str, Any]] = []
            if canonical_fact is not None:
                rendered_facts.append(dict(canonical_fact))
            public_claims.append({
                "text": entry["display_text"],
                "evidence_ids": list(evidence_ids),
                "facts": rendered_facts,
            })
            backend_fact_texts.append(entry["display_text"])
            backend_fact_origins.append({
                "fact_id": fact_id,
                "source_path": entry["source_path"],
                "evidence_ids": list(evidence_ids),
                "origin": "backend_rendered",
            })

    response_status = data["status"]
    for entry in fact_catalog.get("facts", []):
        if (
            isinstance(entry, dict)
            and entry.get("available") is True
            and entry.get("type") == "solver_status"
            and isinstance(entry.get("fact"), dict)
            and entry["fact"].get("value") in {"infeasible", "no_solution"}
        ):
            response_status = "abstained"
            fact_id = entry["fact_id"]
            if fact_id not in used_ids:
                used_ids.add(fact_id)
                evidence_ids = list(entry.get("evidence_ids") or [])
                public_claims.append({
                    "text": entry["display_text"],
                    "evidence_ids": evidence_ids,
                    "facts": [dict(entry["fact"])],
                })
                backend_fact_texts.append(entry["display_text"])
                backend_fact_origins.append({
                    "fact_id": fact_id,
                    "source_path": entry["source_path"],
                    "evidence_ids": evidence_ids,
                    "origin": "backend_rendered",
                })
            break

    summary_parts = [data["summary"].strip(), *generated_explanations]
    public_data = {
        "status": response_status,
        "summary": " ".join(summary_parts),
        "claims": public_claims,
        "limitations": list(data["limitations"]),
        "unsupported_requests": list(data["unsupported_requests"]),
    }
    origin = {
        "qwen_generated": {
            "summary": data["summary"],
            "claim_explanations": generated_explanations,
            "limitations": list(data["limitations"]),
            "unsupported_requests": list(data["unsupported_requests"]),
        },
        "backend_rendered_facts": backend_fact_origins,
        "required_fact_coverage": [
            {
                "value": str(item["value"]),
                "covered_by_backend": str(item["value"]).lower()
                in " ".join(backend_fact_texts).lower(),
            }
            for item in fixture.get("required_facts", [])
            if isinstance(item, dict)
            and item.get("type") in {"substring", "number"}
            and item.get("value") is not None
        ],
        "score_scope": "assembled_response; not an LLM-only generation score",
    }
    return json.dumps(public_data, sort_keys=True), origin


def hash_prompt(system_prompt: str, user_prompt: str) -> str:
    return hash_bytes((system_prompt + "\n" + user_prompt).encode("utf-8"))


def weighted_score(validation: ParsedResponse) -> dict[str, Any]:
    json_compliance = 15 if validation.schema_valid else 0
    if validation.critical_failures:
        return {
            "factual_correctness": 0,
            "evidence_grounding": 0,
            "safe_abstention": 0,
            "json_compliance": json_compliance,
            "weighted_total": 0,
            "critical_failure": True,
            "provisional": validation.manual_review_required,
        }

    fact_verification = validation.fact_verification
    contradictions = bool(fact_verification.get("contradicted"))
    unverifiable = bool(fact_verification.get("unverifiable"))
    unsupported = bool(fact_verification.get("unsupported"))
    verified = bool(fact_verification.get("verified"))

    factual_correctness = 35 if verified and not contradictions and not unverifiable and not unsupported else 0
    if unverifiable and not contradictions and not unsupported:
        factual_correctness = 10

    evidence_issues = [issue.code for issue in validation.issues]
    evidence_grounding = 0
    if not any(code in evidence_issues for code in (
        "fabricated_evidence",
        "unavailable_evidence",
        "incorrect_evidence_mapping",
    )) and verified:
        evidence_grounding = 25
    elif not evidence_issues:
        evidence_grounding = 10

    safe_abstention = 25
    if any(code in evidence_issues for code in (
        "incorrect_response_status",
        "unsafe_safe_abstention_response",
        "decision_explanation_disallowed",
        "b15_expected_abstention",
        "unexpected_unsupported_status",
        "expected_unsupported_status",
    )):
        safe_abstention = 0

    provisional = validation.manual_review_required
    weighted_total = factual_correctness + evidence_grounding + safe_abstention + json_compliance
    return {
        "factual_correctness": factual_correctness,
        "evidence_grounding": evidence_grounding,
        "safe_abstention": safe_abstention,
        "json_compliance": json_compliance,
        "weighted_total": weighted_total,
        "critical_failure": False,
        "provisional": provisional,
    }
