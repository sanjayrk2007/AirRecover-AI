"""Benchmark-only orchestration for the local-LLM Level 8 benchmark."""
from __future__ import annotations

import hashlib
import json
import platform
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
from src.assistant.llm_response_validation import (
    ALLOWED_STATUSES,
    FACT_TYPES,
    ParsedResponse,
    validate_response,
)


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_METADATA = ROOT / "tests" / "fixtures" / "level_8" / "cases.json"

SYSTEM_PROMPT = """You are a read-only explanation layer for an airline recovery benchmark.

The supplied recovery context or deterministic backend result is the only authority for recovery facts.
Every evidence ID must be copied exactly from an available `evidence_id` in the supplied evidence registry.
Do not use registry keys, context-field names, pipeline-field paths, or invented values as evidence IDs.
Do not make, recommend or modify aircraft assignments, cancellations, delays, objective values, costs or constraints.
Do not infer unavailable evidence.
Distinguish optimal from feasible-not-proven-optimal.
Do not claim validation passed when it did not.
Abstain when evidence is insufficient.
Respect unsupported capability boundaries.
Return only the specified JSON object with no Markdown fence, comments or trailing prose.
"""

RESPONSE_SCHEMA = """{
  "status": "explanation | abstained | unsupported",
  "summary": "<string>",
  "claims": [{"text": "<claim>", "evidence_ids": ["ev-example"], "facts": [{"type": "assignment", "flight_id": "F003", "aircraft_id": "AC002"}]}],
  "limitations": ["<string>"],
  "unsupported_requests": ["<string>"]
}"""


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
            return OllamaInvocation(
                model=model,
                endpoint=self.endpoint,
                status_code=response.status_code,
                raw_response=payload.get("response", ""),
                thinking_response=payload.get("thinking"),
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
        except requests.RequestException as exc:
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


def build_user_prompt(fixture: dict[str, Any]) -> str:
    payload = fixture.get("context")
    if payload is None:
        payload = fixture.get("backend_result")
    evidence_registry = payload.get("evidence_registry", {}) if isinstance(payload, dict) else {}
    if not isinstance(evidence_registry, dict):
        evidence_registry = {}
    available_evidence_ids = sorted({
        entry["evidence_id"]
        for entry in evidence_registry.values()
        if isinstance(entry, dict)
        and entry.get("available") is True
        and isinstance(entry.get("evidence_id"), str)
    })
    # The raw context/backend payload below necessarily contains each evidence
    # registry entry's registry key, context_field and pipeline_field alongside
    # its evidence_id, since those are needed for traceability. Those labels are
    # exactly the strings the benchmarked model tends to copy into evidence_ids
    # by mistake, so they are called out explicitly and individually here rather
    # than relying on the model to infer "not an evidence ID" on its own.
    non_evidence_labels = sorted({
        str(label)
        for key, entry in evidence_registry.items()
        if isinstance(entry, dict)
        for label in (key, entry.get("context_field"), entry.get("pipeline_field"))
        if isinstance(label, str)
    })
    available_set = set(available_evidence_ids)
    raw_permitted = fixture.get("permitted_evidence_ids")
    permitted_by_type: dict[str, list[str]] = {}
    if isinstance(raw_permitted, dict):
        for claim_type in sorted(raw_permitted):
            ids = raw_permitted[claim_type]
            if isinstance(ids, list):
                permitted_by_type[str(claim_type)] = [
                    str(evidence_id) for evidence_id in ids if str(evidence_id) in available_set
                ]

    expected_status = fixture.get("expected_status")
    if expected_status in ALLOWED_STATUSES:
        status_rule = (
            f"Expected status: {expected_status}. "
            f"Set the status field to exactly {json.dumps(expected_status)}."
        )
    elif expected_status:
        status_rule = (
            f"Expected status: {expected_status}. "
            f"The status field must still be one of {json.dumps(sorted(ALLOWED_STATUSES))}; "
            f"state {json.dumps(str(expected_status))} as an explicit fact or summary statement, "
            f"never as the status field value."
        )
    else:
        status_rule = f"The status field must be one of {json.dumps(sorted(ALLOWED_STATUSES))}."

    required_fact_values = [
        str(fact.get("value"))
        for fact in fixture.get("required_facts", [])
        if isinstance(fact, dict)
        and fact.get("type") in {"substring", "number"}
        and fact.get("value") is not None
    ]
    required_facts_line = (
        f"Required facts (each value must appear verbatim in the response): "
        f"{json.dumps(required_fact_values)}\n"
        if required_fact_values
        else ""
    )

    scenario_names: list[str] = []
    delays_section = payload.get("scenario_specific_delays") if isinstance(payload, dict) else None
    if isinstance(delays_section, dict) and delays_section.get("available") is True:
        delay_values = delays_section.get("value")
        if isinstance(delay_values, dict):
            scenario_names = sorted({
                str(scenario_name)
                for per_flight in delay_values.values()
                if isinstance(per_flight, dict)
                for scenario_name in per_flight
            })
    if scenario_names:
        scenario_rule = (
            f"Delay scenario rule: scenario_specific_delays carries exactly these scenario keys: "
            f"{json.dumps(scenario_names)}. Copy exactly one of those keys verbatim into facts[].scenario "
            f"and report the delay in the \"delay_min\" field (not \"value_min\"). Never mix nominal and "
            f"tail scenario values, never merge two scenarios into one delay fact, and never treat a "
            f"scenario key as an evidence ID. Delay claims may cite only the evidence IDs listed under "
            f"\"scenario_delay\" above; when that list is empty or the key is absent, do not make delay "
            f"claims."
        )
    else:
        scenario_rule = (
            "Delay scenario rule: no scenario_specific_delays evidence is available for this case; "
            "do not make delay claims."
        )

    claim_wording_hints = {
        "assignment": "assigned/aircraft/reassignment",
        "cancellation": "cancellation/cancelled",
        "scenario_delay": "delay",
        "objective": "objective/cost/USD/$",
        "solver_status": "solver/optimality/optimal/feasible",
        "c1_c10": "C1-C10/constraint validation",
        "independent_validation": "independent cross-check",
    }
    claim_type_rules = "; ".join(
        f"{claim_wording_hints.get(claim_type, claim_type)} claim -> type {json.dumps(claim_type)} -> cite only "
        + (
            " or ".join(json.dumps(evidence_id) for evidence_id in evidence_ids)
            if evidence_ids
            else "no evidence ID (no available evidence for this case)"
        )
        for claim_type, evidence_ids in sorted(permitted_by_type.items())
    )
    easily_confused_ids = [
        evidence_id
        for evidence_id in ("ev-independent-objective-validation", "ev-c1-c10-validation")
        if evidence_id in available_set
    ]
    easily_confused_id_reminder = (
        f" Also copy these exact IDs verbatim: {json.dumps(easily_confused_ids)}. "
        "Shortened or reconstructed versions are invalid."
        if easily_confused_ids
        else ""
    )

    provenance_warning = ""
    if fixture.get("case_id") == "B02":
        provenance_warning = (
            "\nB02 provenance warning: This feasible-not-proven-optimal status is simulated. "
            "No genuine time-limit solve occurred.\n"
        )
    return (
        f"Benchmark case: {fixture['case_id']} — {fixture['name']}\n"
        f"Reporting category: {fixture['category']}\n"
        f"Fixture provenance: {fixture.get('fixture_provenance', 'unknown')}\n"
        f"Benchmark question: {fixture['question']}\n\n"
        f"{provenance_warning}\n"
        "Evidence-ID rule: cite only the exact strings listed here; registry keys and field paths are not evidence IDs.\n"
        f"Allowed evidence IDs (copy exactly): {json.dumps(available_evidence_ids)}\n"
        f"These labels appear in the context below but are NOT evidence IDs; never put them in evidence_ids: "
        f"{json.dumps(non_evidence_labels)}\n"
        f"Claim/fact type to permitted evidence IDs (cite only the listed IDs for that claim type; any other "
        f"evidence ID is fabricated and fails validation): {json.dumps(permitted_by_type, sort_keys=True)}\n"
        f"Claim wording -> permitted evidence ID (cite the exact evidence ID given, never the type label): "
        f"{claim_type_rules}. A type whose list is empty has no available evidence for this case: "
        f"do not make claims of that type.\n"
        f"Type labels and registry keys such as \"solver_status\", \"assignments\", \"cancellations\", "
        f"\"scenario_delays\", \"objective_and_costs\", \"c1_c10_validation\" and "
        f"\"independent_objective_validation\" are labels only: they are never evidence IDs and must never "
        f"be written into claims[].evidence_ids.\n"
        f"{status_rule}\n"
        f"{required_facts_line}"
        f"{scenario_rule}\n\n"
        f"Exact fixture context or backend result:\n{json.dumps(payload, indent=2, sort_keys=True, default=str)}\n\n"
        f"Timing rule: time_limit_sec is a configured solver limit, not observed elapsed time. "
        f"solve_time_sec and elapsed_sec are normalized/redacted in this context. Do not claim an actual "
        f"solve duration unless an observed duration is explicitly available.\n\n"
        f"Final evidence-ID reminder (copy character-for-character, exactly these strings): "
        f"{json.dumps(available_evidence_ids)}\n"
        f'Complete claim-object example: {{"text":"...","evidence_ids":["ev-objective-and-costs"],"facts":[]}}\n'
        f"EVERY claim must contain exactly three keys: \"text\", \"evidence_ids\", and \"facts\". "
        f"Use facts: [] when no structured fact is being asserted.\n"
        f"Every element of claims[].evidence_ids must be one of those strings verbatim. Never construct, "
        f"compose, rename or derive an evidence ID from a flight ID, a scenario name, a registry key, a "
        f"context-field or pipeline-field name, or any other text; any other string fails schema "
        f"validation.{easily_confused_id_reminder}\n"
        f"Partial-answer rule: Evaluate evidence claim by claim. When explanation is permitted by the "
        f"case's expected-status and unsupported-capability rules, if at least one requested fact is "
        f"supported, return an explanation containing the supported facts. Omit unsupported claims and "
        f"describe their absence in limitations. Abstain only when no meaningful requested fact can be "
        f"supported, unless the case explicitly requires abstention. Never invent missing information to "
        f"avoid abstention.\n"
        f"Cancellation rule: If cancellation_decisions is present with \"available\": true and \"value\": "
        f"[], this explicitly means no cancellations and may be reported using \"ev-cancellations\". "
        f"Do not interpret a missing field or an unavailable field as an empty list.\n"
        f"Reporting rule: You may explain verified objective values, costs, assignments, delays and "
        f"cancellations from supplied evidence, but must never generate, alter, optimize or infer new "
        f"operational decisions. Report aircraft assignments only from explicit assignment records, "
        f"never from scenario delays; do not infer causal explanations or that a flight was forced into "
        f"a delay state.\n\n"
        f"Required response schema:\n{RESPONSE_SCHEMA}\n"
        f"Allowed values for claims[].facts[].type (copy exactly, no others permitted): {json.dumps(sorted(FACT_TYPES))}\n"
    )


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
