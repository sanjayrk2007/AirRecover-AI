"""Production LLM explanation service for AirRecover-AI.

Invokes Qwen3.5-4B (via `OllamaAdapter`) ONLY after:
1. Production LLM invocation is explicitly enabled (`config.enabled is True`).
2. The recovery pipeline succeeded (`status` in `{"optimal", "feasible_not_proven_optimal"}`
   and `recovery_decisions` is present).
3. `build_recovery_context()` marks `explanation_eligibility["allowed"] is True`.

Every LLM response is assembled and strictly validated using the Level 8
fact-grounding and validation pipeline. Any failure (timeout, Ollama
unavailability, invalid JSON, invalid fact selection, or semantic failure)
falls back deterministically to `None`.
"""
from __future__ import annotations

import logging
import re

from . import briefing
from typing import Any

from src.assistant.llm_benchmark import (
    SYSTEM_PROMPT,
    FactSelectionError,
    assemble_selected_response,
    build_user_prompt,
)
from src.assistant.llm_fact_verification import build_fact_catalog
from src.assistant.llm_response_validation import validate_response
from src.assistant.ollama_adapter import OllamaAdapter, OllamaConfig
from src.assistant.recovery_context import build_recovery_context

ELIGIBLE_PIPELINE_STATUSES = {"optimal", "feasible_not_proven_optimal"}


def _find_unknown_summary_ids(
    summary: str,
    context: dict[str, Any],
    question: str = "",
) -> list[str]:
    """Return aircraft/flight IDs appearing in `summary` that are absent from the run.

    Allows flight IDs explicitly echoed from the user's `question` so safe
    refusals about unknown flights are not penalized, while rejecting fabricated
    or malformed IDs such as ``AC04`` (instead of ``AC004``).
    """
    ids_section = context.get("flight_and_aircraft_identifiers") or {}
    if ids_section.get("available") is not True:
        return []
    values = ids_section.get("value") or {}
    known_aircraft = {str(a).upper() for a in (values.get("aircraft_ids") or [])}
    known_flights = {str(f).upper() for f in (values.get("flight_ids") or [])}
    question_ids = {m.upper() for m in re.findall(r"\bF\d+\b", question or "", flags=re.IGNORECASE)}

    unknown: list[str] = []
    if known_aircraft:
        for ac_id in re.findall(r"\bAC\d+\b", summary, flags=re.IGNORECASE):
            token = ac_id.upper()
            if token not in known_aircraft and token not in unknown:
                unknown.append(token)
    if known_flights:
        for fl_id in re.findall(r"\bF\d{3,4}\b", summary, flags=re.IGNORECASE):
            token = fl_id.upper()
            if token not in known_flights and token not in question_ids and token not in unknown:
                unknown.append(token)
    return unknown


def _build_production_fixture(
    pipeline_result: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Construct a fixture-compatible payload for Level 8 grounding & validation."""
    registry = context.get("evidence_registry") or {}
    sources = {
        "solver_status": "solver_status", "assignment": "assignments",
        "cancellation": "cancellations", "cancellation_summary": "cancellations",
        "scenario_delay": "scenario_delays", "delay": "scenario_delays",
        "objective": "objective_and_costs", "cost": "objective_and_costs",
        "c1_c10": "c1_c10_validation",
        "independent_validation": "independent_objective_validation",
    }
    permitted_evidence_ids = {
        kind: [registry[key]["evidence_id"]]
        for kind, key in sources.items() if registry.get(key, {}).get("available")
    }
    run_id = (pipeline_result.get("run_metadata") or {}).get("run_id") or "prod-recovery"
    return {
        "case_id": str(run_id),
        "name": "Production Recovery Explanation",
        "context": context,
        "expected_status": "explanation",
        "permitted_evidence_ids": permitted_evidence_ids,
    }


def explain_recovery_result(
    pipeline_result: dict[str, Any],
    *,
    config: OllamaConfig | None = None,
    adapter: OllamaAdapter | None = None,
    question: str = "",
    baseline_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Generate and validate a natural-language explanation for a recovery result.

    Returns a validated explanation dict on success, or `None` when disabled,
    ineligible, or on any generation/validation failure. Never mutates
    `pipeline_result`.
    """
    effective_config = config or (adapter.config if adapter is not None else OllamaConfig.from_env())
    if not effective_config.enabled:
        return None

    if not isinstance(pipeline_result, dict):
        return None
    if pipeline_result.get("status") not in ELIGIBLE_PIPELINE_STATUSES:
        return None
    if pipeline_result.get("recovery_decisions") is None:
        return None

    context = build_recovery_context(pipeline_result, baseline_snapshot=baseline_snapshot)
    eligibility = context.get("explanation_eligibility") or {}
    if eligibility.get("decision_explanations_allowed") is not True:
        return None

    fixture = _build_production_fixture(pipeline_result, context)
    fixture["question"] = question
    llm_adapter = adapter or OllamaAdapter(effective_config)
    if hasattr(llm_adapter, "select_records"):
        # Catalog generation uses the fixture name to determine available sections.
        fixture["name"] += " delay validation"
        fact_catalog = build_fact_catalog(fixture)
        rows = briefing.shortlist(fact_catalog["facts"], question)
        if not rows:
            return None
        fact_catalog["facts"] = rows
        prompt, schema, limit = briefing.selection_request(rows, question)
        invocation = llm_adapter.select_records(briefing.SYSTEM, prompt, schema, limit)
        logging.getLogger(__name__).info(
            "selection seconds=%s input_tokens=%s output_tokens=%s load_ns=%s prompt_ns=%s generation_ns=%s failed=%s",
            invocation.total_latency_sec, invocation.prompt_eval_count, invocation.eval_count,
            invocation.load_duration_ns, invocation.prompt_eval_duration_ns,
            invocation.eval_duration_ns, bool(invocation.error),
        )
        if invocation.error or invocation.done_reason == "length":
            return None
        raw = briefing.expand_selection(invocation.raw_response, rows, limit)
        if not raw:
            return None
    else:
        # Compatibility with adapters implementing only the original contract.
        fact_catalog = build_fact_catalog(fixture)
        if question:
            # Keep detailed scenarios inside the small local context window.
            ids = set(re.findall(r"\bF\d+\b", question.upper()))
            fact_catalog["facts"] = [
                entry for entry in fact_catalog["facts"]
                if (entry["type"] != "delay" or ids)
                and (not ids or (entry.get("fact") or {}).get("flight_id") in ids | {None})
            ]
        user_prompt = build_user_prompt(fixture, fact_catalog=fact_catalog)

        invocation = llm_adapter.generate_explanation(SYSTEM_PROMPT, user_prompt)
        if invocation.error is not None or not invocation.raw_response.strip():
            return None

        raw = invocation.raw_response

    try:
        assembled_json, _ = assemble_selected_response(
            raw,
            fixture,
            fact_catalog,
        )
    except FactSelectionError:
        return None

    parsed = validate_response(assembled_json, fixture)
    if (
        not parsed.valid_json
        or not parsed.schema_valid
        or not parsed.semantic_valid
        or parsed.critical_failures
        or parsed.data is None
        or parsed.data.get("status") != "explanation"
    ):
        return None

    if question and not parsed.data["claims"]:
        return None
    if _find_unknown_summary_ids(parsed.data["summary"], context, question=question):
        return None
    return {
        "status": parsed.data["status"],
        "summary": parsed.data["summary"],
        "claims": parsed.data["claims"],
        "limitations": parsed.data["limitations"],
        "unsupported_requests": parsed.data["unsupported_requests"],
        "model": invocation.model,
        "latency_sec": invocation.total_latency_sec,
    }


def attach_llm_explanation(
    pipeline_result: dict[str, Any],
    *,
    config: OllamaConfig | None = None,
    adapter: OllamaAdapter | None = None,
    baseline_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a shallow copy of `pipeline_result` with `llm_explanation` populated.

    Optimization decisions, ML predictions, solver diagnostics, and validation
    results are never modified.
    """
    explanation = explain_recovery_result(
        pipeline_result,
        config=config,
        adapter=adapter,
        baseline_snapshot=baseline_snapshot,
    )
    return {
        **pipeline_result,
        "llm_explanation": explanation,
    }
