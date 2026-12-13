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

from typing import Any

from src.assistant.llm_benchmark import (
    SYSTEM_PROMPT,
    FactSelectionError,
    assemble_selected_response,
    build_user_prompt,
)
from src.assistant.llm_fact_verification import build_fact_catalog
from src.assistant.llm_response_validation import FACT_TYPES, validate_response
from src.assistant.ollama_adapter import OllamaAdapter, OllamaConfig
from src.assistant.recovery_context import build_recovery_context

ELIGIBLE_PIPELINE_STATUSES = {"optimal", "feasible_not_proven_optimal"}


def _build_production_fixture(
    pipeline_result: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Construct a fixture-compatible payload for Level 8 grounding & validation."""
    registry = context.get("evidence_registry") or {}
    available_ids = sorted(
        str(entry["evidence_id"])
        for entry in registry.values()
        if isinstance(entry, dict)
        and entry.get("available") is True
        and entry.get("evidence_id")
    )
    permitted_evidence_ids = {fact_type: list(available_ids) for fact_type in FACT_TYPES}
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
    fact_catalog = build_fact_catalog(fixture)
    user_prompt = build_user_prompt(fixture, fact_catalog=fact_catalog)

    llm_adapter = adapter or OllamaAdapter(effective_config)
    invocation = llm_adapter.generate_explanation(SYSTEM_PROMPT, user_prompt)
    if invocation.error is not None or not invocation.raw_response.strip():
        return None

    try:
        assembled_json, _ = assemble_selected_response(
            invocation.raw_response,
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
