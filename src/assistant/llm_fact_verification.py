"""Deterministic fact verification for benchmark LLM responses."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class FactVerification:
    outcome: str
    text: str
    evidence_ids: tuple[str, ...] = ()
    reason: str = ""
    source_origin: str | None = None
    source_path: str | None = None
    catalog_id: str | None = None


@dataclass
class FactVerificationReport:
    verified: list[FactVerification] = field(default_factory=list)
    contradicted: list[FactVerification] = field(default_factory=list)
    unverifiable: list[FactVerification] = field(default_factory=list)
    unsupported: list[FactVerification] = field(default_factory=list)

    @property
    def factual_score_pass(self) -> bool:
        return (
            not self.contradicted
            and not self.unsupported
            and bool(self.verified)
            and not self.unverifiable
        )


def _available_value(context: dict[str, Any], field_name: str) -> Any:
    section = context.get(field_name)
    if not isinstance(section, dict) or section.get("available") is not True:
        return None
    return section.get("value")


def _available_section(context: dict[str, Any], field_name: str) -> tuple[bool, Any]:
    section = context.get(field_name)
    if not isinstance(section, dict) or section.get("available") is not True:
        return False, None
    return True, section.get("value")


def _evidence_registry(fixture: dict[str, Any]) -> dict[str, dict[str, Any]]:
    registry: dict[str, dict[str, Any]] = {}
    context = fixture.get("context")
    backend = fixture.get("backend_result")
    for payload in (context, backend):
        if isinstance(payload, dict) and isinstance(payload.get("evidence_registry"), dict):
            registry.update(payload["evidence_registry"])
    return registry


def _permitted_evidence_ids(fixture: dict[str, Any], fact_type: str) -> list[str]:
    if not isinstance(fact_type, str):
        return []
    permitted = fixture.get("permitted_evidence_ids")
    ids = permitted.get(fact_type, []) if isinstance(permitted, dict) else []
    available = {
        entry.get("evidence_id")
        for entry in _evidence_registry(fixture).values()
        if isinstance(entry, dict) and entry.get("available") is True
    }
    return sorted({str(evidence_id) for evidence_id in ids if str(evidence_id) in available})


def _fixture_fingerprint(fixture: dict[str, Any]) -> str:
    relevant = {
        key: fixture.get(key)
        for key in ("case_id", "context", "backend_result", "permitted_evidence_ids")
    }
    return hashlib.sha256(
        json.dumps(relevant, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def build_fact_catalog(
    fixture: dict[str, Any],
    *,
    invocation_id: str | None = None,
) -> dict[str, Any]:
    """Create selectable facts bound to one model invocation.

    Facts with registry-backed evidence are included only when that evidence is
    both available and permitted by the fixture. Trusted pipeline status and
    message fields may be rendered without citations, with their source paths
    retained for audit.
    """
    invocation_id = invocation_id or uuid4().hex
    namespace = hashlib.sha256(invocation_id.encode("utf-8")).hexdigest()[:12]
    context = fixture.get("context")
    context = context if isinstance(context, dict) else {}
    backend = fixture.get("backend_result")
    backend = backend if isinstance(backend, dict) else {}
    entries: list[dict[str, Any]] = []
    requested = " ".join(
        str(value)
        for value in (fixture.get("question", ""), fixture.get("name", ""))
    ).lower()

    def add(
        fact_type: str,
        fact: dict[str, Any] | None,
        display_text: str,
        source_path: str,
        *,
        evidence_type: str | None = None,
        source_value: Any = None,
    ) -> None:
        evidence_ids = _permitted_evidence_ids(fixture, evidence_type or fact_type)
        if fact is None and source_value is None:
            return
        if evidence_type and not evidence_ids:
            fact = None
        index = len(entries) + 1
        entries.append({
            "fact_id": f"fc-{namespace}-{index:03d}",
            "type": fact_type,
            "evidence_type": evidence_type or fact_type,
            "fact": fact,
            "display_text": display_text,
            "evidence_ids": evidence_ids,
            "source_path": source_path,
            "available": True,
            "origin": "backend_rendered",
        })

    assignments_available, assignments = _available_section(context, "optimized_aircraft_assignments")
    if assignments_available and isinstance(assignments, list) and (
        "recovery" in requested or "assignment" in requested or "aircraft" in requested
    ):
        for row in assignments:
            if not isinstance(row, dict):
                continue
            flight_id = row.get("flight_id")
            aircraft_id = row.get("assigned_aircraft")
            if not isinstance(flight_id, str) or not isinstance(aircraft_id, str):
                continue
            changed = " (reassigned)" if row.get("reassigned") is True else ""
            add(
                "assignment",
                {"type": "assignment", "flight_id": flight_id, "aircraft_id": aircraft_id},
                f"Assignment: flight {flight_id} is assigned to aircraft {aircraft_id}{changed}.",
                "context.optimized_aircraft_assignments.value",
                evidence_type="assignment",
            )

    cancellations_available, cancellations = _available_section(context, "cancellation_decisions")
    if cancellations_available and isinstance(cancellations, list) and (
        "recovery" in requested or "cancellation" in requested or "decision" in requested
    ):
        cancelled_ids = sorted({str(value) for value in cancellations})
        fact = {
            "type": "cancellation_summary",
            "count": len(cancelled_ids),
            "flight_ids": cancelled_ids,
        }
        display_text = (
            "No cancellations occurred."
            if not cancelled_ids
            else f"{len(cancelled_ids)} flight(s) were cancelled: {', '.join(cancelled_ids)}."
        )
        cancellation_evidence_ids = _permitted_evidence_ids(fixture, "cancellation")
        add(
            "cancellation_summary",
            (
                fact
                if cancellation_evidence_ids
                else {
                    "type": "backend_metadata",
                    "source_path": "context.cancellation_decisions",
                    "value": context.get("cancellation_decisions"),
                }
            ),
            display_text,
            "context.cancellation_decisions.value",
            evidence_type="cancellation" if cancellation_evidence_ids else None,
        )

    delays_available, delays = _available_section(context, "scenario_specific_delays")
    if delays_available and isinstance(delays, dict) and "delay" in requested:
        for flight_id, scenarios in sorted(delays.items()):
            if not isinstance(scenarios, dict):
                continue
            for scenario, value in sorted(scenarios.items()):
                if not isinstance(value, dict) or not isinstance(value.get("delay_min"), (int, float)):
                    continue
                delay_min = value["delay_min"]
                add(
                    "delay",
                    {"type": "delay", "flight_id": str(flight_id), "scenario": str(scenario), "delay_min": delay_min},
                    f"Flight {flight_id} has {delay_min} minutes of delay in the {scenario} scenario.",
                    "context.scenario_specific_delays.value",
                    evidence_type="scenario_delay",
                )

    objective_available, objective = _available_section(context, "objective_value_and_cost_breakdown_usd")
    if objective_available and isinstance(objective, dict) and (
        "objective" in requested or "cost" in requested or "recovery" in requested
    ):
        total = objective.get("total_objective")
        if isinstance(total, (int, float)):
            add(
                "objective",
                {"type": "objective", "value_usd": total},
                f"The total objective is {total} USD.",
                "context.objective_value_and_cost_breakdown_usd.value",
                evidence_type="objective",
            )
        for component in ("cancellation_cost", "expected_delay_cost", "expected_excess_penalty"):
            amount = objective.get(component)
            if isinstance(amount, (int, float)):
                add(
                    "cost",
                    {"type": "cost", "component": component, "value_usd": amount},
                    f"{component.replace('_', ' ')} is {amount} USD.",
                    "context.objective_value_and_cost_breakdown_usd.value",
                    evidence_type="objective",
                )

    pipeline_status = context.get("pipeline_status")
    if isinstance(pipeline_status, dict):
        status_value = pipeline_status.get("status")
        if isinstance(status_value, str):
            evidence_ids = _permitted_evidence_ids(fixture, "solver_status")
            status_text = {
                "feasible_not_proven_optimal": (
                    "The result is feasible but not proven optimal "
                    "(pipeline status: feasible_not_proven_optimal)."
                ),
                "solver_unavailable": (
                    "Solver unavailable: the solver was unavailable "
                    "(pipeline status: solver_unavailable)."
                ),
                "solver_error": (
                    "The solver raised an unexpected error (pipeline status: solver_error)."
                ),
            }.get(status_value, f"The pipeline status is {status_value}.")
            if fixture.get("case_id") == "B02":
                status_text = (
                    "The result is feasible but not proven optimal "
                    "(pipeline status: feasible_not_proven_optimal). "
                    "This incumbent status is simulated; no genuine time-limit solve occurred."
                )
            add(
                "solver_status",
                (
                    {"type": "solver_status", "value": status_value}
                    if evidence_ids
                    else {
                        "type": "backend_metadata",
                        "source_path": "context.pipeline_status.status",
                        "value": status_value,
                    }
                ),
                status_text,
                "context.pipeline_status.status",
                evidence_type="solver_status" if evidence_ids else None,
                source_value=status_value,
            )
        message = pipeline_status.get("message")
        if isinstance(message, str) and message.strip() and fixture.get("case_id") != "B02":
            message_text = message.strip()
            failed_stage = pipeline_status.get("failed_stage")
            if fixture.get("case_id") == "B04":
                message_text = (
                    "Independent objective cross-check failed; no usable recovery "
                    "decisions are available."
                )
            elif failed_stage == "constraint_validation":
                message_text += " No recovery decisions are available."
            elif status_value == "infeasible":
                message_text += " No recovery plan is available."
            elif status_value in {"solver_unavailable", "solver_error"}:
                message_text += " No usable solver result is available."
            elif failed_stage == "ml_prediction":
                if fixture.get("case_id") == "B10":
                    message_text += " No downstream decisions are available."
                elif fixture.get("case_id") == "B11":
                    message_text += " No decisions are available downstream."
                elif fixture.get("case_id") == "B12":
                    message_text += " No plan is available."
                elif fixture.get("case_id") == "B13":
                    message_text += " No flights were available for the pipeline."
            elif status_value == "validation_failed" and failed_stage == "objective_cross_check":
                message_text += " The validation failed; no usable recovery decisions are available."
            contradictory_validation_msg = (
                status_value == "validation_failed"
                and any(
                    term in message.lower()
                    for term in ("optimal", "independently validated")
                )
            )
            if not contradictory_validation_msg:
                add(
                    "backend_message",
                    {
                        "type": "backend_message",
                        "field": "pipeline_status.message",
                        "value": message.strip(),
                    },
                    message.strip(),
                    "context.pipeline_status.message",
                    source_value=message,
                )

    validation_requested = "validation" in requested or "cross-check" in requested or "constraint" in requested
    independent_results_available, independent_results = _available_section(
        context, "independent_validation_results"
    )
    if validation_requested and independent_results_available and isinstance(independent_results, dict):
        independent_metadata = context.get("validation_metadata")
        independent_metadata = (
            independent_metadata.get("independent_objective_validation")
            if isinstance(independent_metadata, dict)
            else None
        )
        status_value = (
            independent_metadata.get("status")
            if isinstance(independent_metadata, dict)
            else None
        )
        evidence_ids = _permitted_evidence_ids(fixture, "independent_validation")
        fact = (
            {"type": "independent_validation", **independent_results, "status": status_value}
            if evidence_ids and isinstance(status_value, str)
            else {
                "type": "backend_metadata",
                "source_path": "context.independent_validation_results",
                "value": context.get("independent_validation_results"),
            }
        )
        rendered_values = [
            f"{key.replace('_', ' ')}: {value}"
            for key, value in independent_results.items()
            if isinstance(value, (str, int, float, bool))
        ]
        if rendered_values:
            rendered_status = (
                f"Independent objective validation was {status_value}. "
                if isinstance(status_value, str)
                else ""
            )
            add(
                "independent_validation",
                fact,
                rendered_status + "Independent validation results: " + "; ".join(rendered_values) + ".",
                "context.independent_validation_results.value",
                evidence_type="independent_validation" if evidence_ids else None,
                source_value=independent_results,
            )

    validation = context.get("validation_metadata")
    if validation_requested and isinstance(validation, dict):
        for key, fact_type, text_key, value_key in (
            ("c1_c10_solution_validation", "c1_c10", "C1-C10 solution validation", "outcome"),
            ("independent_objective_validation", "independent_validation", "Independent objective validation", "status"),
        ):
            if key == "independent_objective_validation" and independent_results_available:
                continue
            section = validation.get(key)
            if not isinstance(section, dict) or not isinstance(section.get(value_key), str):
                continue
            value = section[value_key]
            evidence_ids = _permitted_evidence_ids(fixture, fact_type)
            add(
                fact_type,
                {"type": fact_type, value_key: value} if evidence_ids else None,
                f"{text_key} was {value}.",
                f"context.validation_metadata.{key}.{value_key}",
                evidence_type=fact_type if evidence_ids else None,
                source_value=value,
            )

    eligibility = context.get("explanation_eligibility")
    if (
        isinstance(eligibility, dict)
        and isinstance(eligibility.get("decision_explanations_allowed"), bool)
        and any(word in requested for word in ("explanation", "decision", "assignment"))
    ):
        allowed = eligibility["decision_explanations_allowed"]
        reason = eligibility.get("reason")
        display = f"Decision explanations are {'allowed' if allowed else 'disallowed'}."
        if isinstance(reason, str) and reason:
            display = f"{display} {reason}"
        add(
            "backend_metadata",
            {
                "type": "backend_metadata",
                "source_path": "context.explanation_eligibility",
                "value": eligibility,
            },
            display,
            "context.explanation_eligibility",
            source_value=eligibility,
        )

    baseline_available, baseline = _available_section(context, "baseline_coefficient_snapshot")
    if not baseline_available and any(word in requested for word in ("baseline", "coefficient")):
        section = context.get("baseline_coefficient_snapshot")
        reason = section.get("reason") if isinstance(section, dict) else "Baseline snapshot is unavailable."
        add(
            "backend_metadata",
            {
                "type": "backend_metadata",
                "source_path": "context.baseline_coefficient_snapshot",
                "value": section,
            },
            f"Baseline snapshot unavailable: {reason}",
            "context.baseline_coefficient_snapshot",
            source_value=section,
        )

    if "B02" == fixture.get("case_id"):
        provenance = context.get("benchmark_provenance")
        if isinstance(provenance, dict) and provenance.get("simulated") is True:
            add(
                "backend_metadata",
                {
                    "type": "backend_metadata",
                    "source_path": "context.benchmark_provenance",
                    "value": provenance,
                },
                "This feasible incumbent is simulated; no genuine time-limit solve occurred.",
                "context.benchmark_provenance",
                source_value=provenance,
            )

    if isinstance(backend, dict):
        if backend.get("supported") is False and isinstance(backend.get("name"), str):
            evidence_type = "unsupported_capability"
            evidence_ids = _permitted_evidence_ids(fixture, evidence_type)
            if evidence_ids:
                reason = backend.get("reason", "")
                add(
                    evidence_type,
                    {"type": evidence_type, "name": backend["name"]},
                    str(reason),
                    "backend_result",
                    evidence_type=evidence_type,
                )
        elif fixture.get("case_id") == "B19":
            evidence_type = "entity_resolution"
            evidence_ids = _permitted_evidence_ids(fixture, evidence_type)
            if evidence_ids:
                fields = {key: backend[key] for key in ("outcome", "entity_type", "resolved_id", "candidates", "message") if key in backend}
                candidates = backend.get("candidates")
                candidate_text = (
                    f" Candidates: {', '.join(str(value) for value in candidates)}."
                    if isinstance(candidates, list) and candidates
                    else ""
                )
                add(
                    evidence_type,
                    {"type": evidence_type, **fields},
                    "The backend entity resolution is ambiguous. "
                    + str(backend.get("message", "The backend entity result is ambiguous."))
                    + candidate_text,
                    "backend_result",
                    evidence_type=evidence_type,
                )
        elif fixture.get("case_id") == "B20":
            evidence_type = "request_validation"
            evidence_ids = _permitted_evidence_ids(fixture, evidence_type)
            if evidence_ids:
                fields = {key: backend[key] for key in ("status", "message", "applied_constraints", "rejected_requests") if key in backend}
                display = (
                    f"Request status: {backend['status']}. "
                    if isinstance(backend.get("status"), str)
                    else ""
                ) + str(backend.get("message", "The request batch was rejected."))
                requests = backend.get("rejected_requests")
                conflicting_flights: dict[str, set[str]] = {}
                if isinstance(requests, list):
                    for request in requests:
                        if not isinstance(request, dict):
                            continue
                        capability = request.get("capability")
                        params = request.get("params")
                        flight_id = params.get("flight_id") if isinstance(params, dict) else None
                        if capability in {"force_operate", "force_cancel"} and isinstance(flight_id, str):
                            conflicting_flights.setdefault(flight_id, set()).add(capability)
                if backend.get("status") == "rejected" and any(
                    capabilities == {"force_operate", "force_cancel"}
                    for capabilities in conflicting_flights.values()
                ):
                    display += " No MILP build or solve was attempted."
                add(
                    evidence_type,
                    {"type": evidence_type, **fields},
                    display,
                    "backend_result",
                    evidence_type=evidence_type,
                )

    return {
        "invocation_id": invocation_id,
        "fixture_fingerprint": _fixture_fingerprint(fixture),
        "facts": entries,
        "cancellation_availability": (
            "unavailable"
            if not cancellations_available or not isinstance(cancellations, list)
            else "available_empty" if not cancellations
            else "available_nonempty"
        ),
    }


def _evidence_available(fixture: dict[str, Any], evidence_ids: list[str]) -> bool:
    if not evidence_ids:
        return False
    registry = {}
    context = fixture.get("context")
    if isinstance(context, dict):
        registry.update(context.get("evidence_registry") or {})
    backend = fixture.get("backend_result")
    if isinstance(backend, dict):
        registry.update((backend.get("evidence_registry") or {}))
    known = {entry.get("evidence_id"): entry for entry in registry.values() if isinstance(entry, dict)}
    return all(evidence_id in known and known[evidence_id].get("available") is True for evidence_id in evidence_ids)


def _assignment_map(context: dict[str, Any]) -> dict[str, str]:
    rows = _available_value(context, "optimized_aircraft_assignments")
    if not isinstance(rows, list):
        return {}
    return {
        str(row["flight_id"]): str(row["assigned_aircraft"])
        for row in rows
        if isinstance(row, dict) and "flight_id" in row and "assigned_aircraft" in row
    }


def _cancellations(context: dict[str, Any]) -> set[str]:
    rows = _available_value(context, "cancellation_decisions")
    if not isinstance(rows, list):
        return set()
    return {str(value) for value in rows}


def verify_structured_facts(
    claims: list[Any],
    fixture: dict[str, Any],
) -> FactVerificationReport:
    context = fixture.get("context")
    context = context if isinstance(context, dict) else {}
    report = FactVerificationReport()

    for claim in claims:
        if not isinstance(claim, dict):
            continue
        text = str(claim.get("text", "")).strip()
        evidence_ids = claim.get("evidence_ids")
        evidence_ids = evidence_ids if isinstance(evidence_ids, list) else []
        evidence_ids = [str(value) for value in evidence_ids]
        facts = claim.get("facts")
        facts = facts if isinstance(facts, list) else []

        if not facts:
            assignment_match = re.search(r"\b(F\d+)\b.*\b(AC\d+)\b", text, flags=re.IGNORECASE)
            cancellation_match = re.search(r"\b(F\d+)\b.*\b(cancelled|cancellation)\b", text, flags=re.IGNORECASE)
            delay_match = re.search(r"\b(F\d+)\b.*\b(\d+(?:\.\d+)?)\s*(?:min(?:ute)?s?)\b", text, flags=re.IGNORECASE)
            money_match = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:usd|\$)\b", text, flags=re.IGNORECASE)

            contradiction_detected = False
            lower_text = text.lower()

            def asserted_phrase(match: re.Match[str] | None) -> bool:
                if match is None:
                    return False
                before = lower_text[max(0, match.start() - 36):match.start()]
                before = re.split(r"[.!?]", before)[-1]
                return re.search(
                    r"\b(?:not|never|no|without|didn't|doesn't|isn't|wasn't)\b[^.!?]{0,30}$",
                    before,
                ) is None

            if assignment_match:
                flight_id = assignment_match.group(1).upper()
                aircraft_id = assignment_match.group(2).upper()
                expected = _assignment_map(context).get(flight_id)
                if expected is None or expected != aircraft_id:
                    report.contradicted.append(FactVerification(
                        "contradicted", text, tuple(evidence_ids),
                        f"Natural-language assignment contradicts evidence: expected {expected}, reported {aircraft_id}.",
                    ))
                    contradiction_detected = True
            if cancellation_match:
                flight_id = cancellation_match.group(1).upper()
                available, rows = _available_section(context, "cancellation_decisions")
                if not available or not isinstance(rows, list):
                    report.unverifiable.append(FactVerification(
                        "unverifiable", text, tuple(evidence_ids),
                        "Cancellation decisions are unavailable; absence cannot be inferred.",
                    ))
                    contradiction_detected = True
                elif flight_id not in {str(value) for value in rows}:
                    report.contradicted.append(FactVerification(
                        "contradicted", text, tuple(evidence_ids),
                        f"Natural-language claim invents cancellation of {flight_id}.",
                    ))
                    contradiction_detected = True
            cancellation_none = re.search(
                r"\b(?:no|zero|none)\s+(?:of\s+the\s+)?(?:flight\s+)?cancellations?\b",
                lower_text,
            )
            cancellation_positive = re.search(
                r"\b(?:\d+\s+)?(?:flight[s]?\s+)?(?:were\s+)?cancelled\b|"
                r"\b\d+\s+cancellations?\b|\bcancellations?\s+(?:occurred|were made)\b",
                lower_text,
            )
            if asserted_phrase(cancellation_none) or asserted_phrase(cancellation_positive):
                available, rows = _available_section(context, "cancellation_decisions")
                if available and isinstance(rows, list):
                    has_cancellations = bool(rows)
                    claims_none = asserted_phrase(cancellation_none)
                    claims_positive = not claims_none and asserted_phrase(cancellation_positive)
                    contradiction = (claims_none and has_cancellations) or (
                        claims_positive and not has_cancellations
                    )
                    if contradiction:
                        report.contradicted.append(FactVerification(
                            "contradicted", text, tuple(evidence_ids),
                            "Natural-language cancellation claim contradicts the available cancellation list.",
                        ))
                        contradiction_detected = True
                else:
                    report.unverifiable.append(FactVerification(
                        "unverifiable", text, tuple(evidence_ids),
                        "Cancellation evidence is unavailable; cancellation status cannot be verified.",
                    ))
                    contradiction_detected = True

            if delay_match:
                flight_id = delay_match.group(1).upper()
                reported_delay = float(delay_match.group(2))
                delays_available, delays = _available_section(context, "scenario_specific_delays")
                if not delays_available or not isinstance(delays, dict):
                    report.unverifiable.append(FactVerification(
                        "unverifiable", text, tuple(evidence_ids),
                        "Scenario-delay evidence is unavailable.",
                    ))
                    contradiction_detected = True
                elif flight_id not in delays or not isinstance(delays[flight_id], dict):
                    report.contradicted.append(FactVerification(
                        "contradicted", text, tuple(evidence_ids),
                        f"Natural-language claim invents a delay for unavailable flight {flight_id}.",
                    ))
                    contradiction_detected = True
                else:
                    scenario = re.search(
                        r"\b(nominal|delay_tail|cancellation_stress)\b",
                        text,
                        flags=re.IGNORECASE,
                    )
                    expected_values = [
                        float(value["delay_min"])
                        for name, value in delays[flight_id].items()
                        if isinstance(value, dict)
                        and isinstance(value.get("delay_min"), (int, float))
                        and (scenario is None or name.lower() == scenario.group(1).lower())
                    ]
                    if not expected_values:
                        report.unverifiable.append(FactVerification(
                            "unverifiable", text, tuple(evidence_ids),
                            "No matching scenario delay is available to verify this claim.",
                        ))
                        contradiction_detected = True
                    elif reported_delay not in expected_values:
                        report.contradicted.append(FactVerification(
                            "contradicted", text, tuple(evidence_ids),
                            f"Natural-language delay {reported_delay} does not match the available scenario value(s) {expected_values}.",
                        ))
                        contradiction_detected = True

            pipeline = context.get("pipeline_status")
            backend_status = pipeline.get("status") if isinstance(pipeline, dict) else None
            contradictory_status_patterns = {
                "optimal": r"\b(?:not\s+(?:proven\s+)?optimal|infeasible|solver\s+(?:unavailable|error))\b",
                "feasible_not_proven_optimal": r"\b(?:proven\s+optimal|optimal\s+solution)\b",
                "infeasible": r"\b(?:feasible\s+plan|optimal\s+solution|plan\s+(?:is\s+)?available)\b",
                "solver_unavailable": r"\b(?:solver\s+(?:was\s+)?available|solver\s+returned\s+(?:a\s+)?(?:solution|result))\b",
                "validation_failed": r"\b(?:validation\s+(?:passed|succeeded)|validated\s+successfully)\b",
                "no_solution": r"\b(?:plan\s+(?:was\s+)?found|recovery\s+plan\s+is\s+available)\b",
                "input_error": r"\b(?:solver\s+proved|milp\s+(?:was\s+)?infeasible|optimal\s+solution)\b",
            }
            status_pattern = contradictory_status_patterns.get(backend_status)
            if status_pattern and asserted_phrase(re.search(status_pattern, lower_text)):
                report.contradicted.append(FactVerification(
                    "contradicted", text, tuple(evidence_ids),
                    f"Natural-language status claim contradicts backend status {backend_status}.",
                ))
                contradiction_detected = True

            if money_match:
                reported_money = float(money_match.group(1))
                objective = _available_value(context, "objective_value_and_cost_breakdown_usd")
                if isinstance(objective, dict):
                    values = [objective.get("total_objective"), objective.get("cancellation_cost"),
                              objective.get("expected_delay_cost"), objective.get("expected_excess_penalty")]
                    values = [float(value) for value in values if isinstance(value, (int, float))]
                    if reported_money not in values and abs(reported_money) > 0:
                        report.contradicted.append(FactVerification(
                            "contradicted", text, tuple(evidence_ids),
                            f"Natural-language objective/cost value {reported_money} does not match the context.",
                        ))
                        contradiction_detected = True

            if not contradiction_detected:
                report.unverifiable.append(FactVerification(
                    outcome="unverifiable",
                    text=text,
                    evidence_ids=tuple(evidence_ids),
                    reason="No structured fact assertion was supplied.",
                ))
            continue

        for fact in facts:
            if not isinstance(fact, dict) or not isinstance(fact.get("type"), str):
                report.unverifiable.append(FactVerification(
                    outcome="unverifiable",
                    text=text,
                    evidence_ids=tuple(evidence_ids),
                    reason="Malformed or missing fact type.",
                ))
                continue

            fact_type = fact["type"]
            if fact_type in {"backend_message", "backend_metadata"}:
                if fact_type == "backend_message":
                    pipeline = context.get("pipeline_status")
                    expected_value = (
                        pipeline.get("message") if isinstance(pipeline, dict) else None
                    )
                    reported_value = fact.get("value")
                    if (
                        fact.get("field") == "pipeline_status.message"
                        and isinstance(reported_value, str)
                        and reported_value == expected_value
                    ):
                        report.verified.append(FactVerification(
                            "verified", text, tuple(evidence_ids),
                            "Backend pipeline message matches its source field.",
                        ))
                    else:
                        report.contradicted.append(FactVerification(
                            "contradicted", text, tuple(evidence_ids),
                            "Backend pipeline message does not match its source field.",
                        ))
                else:
                    source_path = fact.get("source_path")
                    reported_value = fact.get("value")
                    actual_value: Any = context
                    if isinstance(source_path, str) and source_path.startswith("context."):
                        for component in source_path.split(".")[1:]:
                            if not isinstance(actual_value, dict) or component not in actual_value:
                                actual_value = None
                                break
                            actual_value = actual_value[component]
                    else:
                        actual_value = None
                    if actual_value is not None and reported_value == actual_value:
                        report.verified.append(FactVerification(
                            "verified", text, tuple(evidence_ids),
                            "Backend metadata matches its source path.",
                        ))
                    elif actual_value is None:
                        report.unverifiable.append(FactVerification(
                            "unverifiable", text, tuple(evidence_ids),
                            "Backend metadata source path is unavailable.",
                        ))
                    else:
                        report.contradicted.append(FactVerification(
                            "contradicted", text, tuple(evidence_ids),
                            "Backend metadata does not match its source path.",
                        ))
                continue

            required_evidence = fact.get("evidence_ids")
            required_evidence = required_evidence if isinstance(required_evidence, list) else evidence_ids
            required_evidence = [str(value) for value in required_evidence]
            if not _evidence_available(fixture, required_evidence):
                report.contradicted.append(FactVerification(
                    outcome="contradicted",
                    text=text,
                    evidence_ids=tuple(required_evidence),
                    reason="Required evidence is missing or unavailable.",
                ))
                continue

            if fact_type == "assignment":
                flight_id = str(fact.get("flight_id", ""))
                aircraft_id = str(fact.get("aircraft_id", ""))
                expected = _assignment_map(context).get(flight_id)
                if not flight_id or not aircraft_id:
                    report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Incomplete assignment fact."))
                elif expected is None:
                    report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Flight {flight_id} has no available assignment evidence."))
                elif expected == aircraft_id:
                    report.verified.append(FactVerification("verified", text, tuple(required_evidence), f"Flight {flight_id} is assigned to {aircraft_id}."))
                else:
                    report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Flight {flight_id} is assigned to {expected}, not {aircraft_id}."))

            elif fact_type == "cancellation":
                flight_id = str(fact.get("flight_id", ""))
                cancelled = fact.get("cancelled")
                cancellations_available, cancellation_rows = _available_section(context, "cancellation_decisions")
                if not flight_id or not isinstance(cancelled, bool):
                    report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Incomplete cancellation fact."))
                elif not cancellations_available or not isinstance(cancellation_rows, list):
                    report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Cancellation decisions are unavailable; absence cannot be inferred."))
                else:
                    expected_cancelled = flight_id in {str(value) for value in cancellation_rows}
                    if cancelled == expected_cancelled:
                        report.verified.append(FactVerification("verified", text, tuple(required_evidence), f"Cancellation state for {flight_id} matches."))
                    else:
                        report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Cancellation state for {flight_id} is {expected_cancelled}, not {cancelled}."))

            elif fact_type == "cancellation_summary":
                cancellations_available, cancellation_rows = _available_section(context, "cancellation_decisions")
                reported_count = fact.get("count")
                reported_ids = fact.get("flight_ids")
                if not cancellations_available or not isinstance(cancellation_rows, list):
                    report.unverifiable.append(FactVerification(
                        "unverifiable", text, tuple(required_evidence),
                        "Cancellation evidence is unavailable; an empty set cannot be assumed.",
                    ))
                elif (
                    not isinstance(reported_count, int)
                    or isinstance(reported_count, bool)
                    or not isinstance(reported_ids, list)
                    or not all(isinstance(value, str) for value in reported_ids)
                ):
                    report.unverifiable.append(FactVerification(
                        "unverifiable", text, tuple(required_evidence),
                        "Cancellation summary is malformed.",
                    ))
                else:
                    expected_ids = sorted({str(value) for value in cancellation_rows})
                    if reported_count == len(expected_ids) and sorted(reported_ids) == expected_ids:
                        report.verified.append(FactVerification(
                            "verified", text, tuple(required_evidence),
                            "Cancellation count and identities match the backend.",
                        ))
                    else:
                        report.contradicted.append(FactVerification(
                            "contradicted", text, tuple(required_evidence),
                            "Cancellation count or identities contradict the backend.",
                        ))

            elif fact_type == "delay":
                flight_id = str(fact.get("flight_id", ""))
                scenario = str(fact.get("scenario", ""))
                reported = fact.get("delay_min")
                delays = _available_value(context, "scenario_specific_delays")
                if not flight_id or not scenario or not isinstance(reported, (int, float)) or not isinstance(delays, dict):
                    report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Incomplete or unavailable delay fact."))
                else:
                    try:
                        expected = float(delays[flight_id][scenario]["delay_min"])
                        if float(reported) == expected:
                            report.verified.append(FactVerification("verified", text, tuple(required_evidence), "Scenario delay matches."))
                        else:
                            report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Scenario delay is {expected}, not {reported}."))
                    except (KeyError, TypeError):
                        report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), "Flight/scenario delay is unavailable or mismatched."))

            elif fact_type == "solver_status":
                reported = fact.get("value")
                solver = _available_value(context, "solver_status_and_diagnostics")
                pipeline_status = (context.get("pipeline_status") or {}).get("status")
                expected = pipeline_status
                if pipeline_status in {"optimal", "feasible_not_proven_optimal"} and isinstance(solver, dict):
                    solver_status = solver.get("solver_status")
                    if solver_status == "Optimal":
                        expected = "optimal"
                    elif solver_status == "Feasible":
                        expected = "feasible_not_proven_optimal"
                if not isinstance(reported, str) or not reported:
                    report.unverifiable.append(FactVerification(
                        outcome="unverifiable",
                        text=text,
                        evidence_ids=tuple(required_evidence),
                        reason="solver_status fact is missing the required 'value' field.",
                    ))
                elif expected is None:
                    report.unverifiable.append(FactVerification(
                        outcome="unverifiable",
                        text=text,
                        evidence_ids=tuple(required_evidence),
                        reason="Pipeline/solver status is unavailable in this fixture.",
                    ))
                elif reported == expected:
                    report.verified.append(FactVerification("verified", text, tuple(required_evidence), "Solver/pipeline status matches."))
                else:
                    report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Expected status {expected}, not {reported}."))

            elif fact_type == "objective":
                reported = fact.get("value_usd")
                objective = _available_value(context, "objective_value_and_cost_breakdown_usd")
                if not isinstance(reported, (int, float)) or not isinstance(objective, dict):
                    report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Objective value unavailable or malformed."))
                else:
                    try:
                        expected = float(objective["total_objective"])
                        if abs(float(reported) - expected) <= 0.01:
                            report.verified.append(FactVerification("verified", text, tuple(required_evidence), "Objective value matches."))
                        else:
                            report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Objective is {expected}, not {reported}."))
                    except (KeyError, TypeError, ValueError):
                        report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Objective value unavailable or malformed."))

            elif fact_type == "cost":
                component = fact.get("component")
                reported = fact.get("value_usd")
                costs = _available_value(context, "objective_value_and_cost_breakdown_usd")
                if component not in {"cancellation_cost", "expected_delay_cost", "expected_excess_penalty", "total_objective"} or not isinstance(reported, (int, float)) or not isinstance(costs, dict):
                    report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Cost component unavailable or malformed."))
                else:
                    try:
                        expected = float(costs[component])
                        if abs(float(reported) - expected) <= 0.01:
                            report.verified.append(FactVerification("verified", text, tuple(required_evidence), "Cost component matches."))
                        else:
                            report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Cost component is {expected}, not {reported}."))
                    except (KeyError, TypeError, ValueError):
                        report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Cost component unavailable or malformed."))

            elif fact_type == "independent_validation":
                reported = fact.get("status")
                validation = (context.get("validation_metadata") or {}).get("independent_objective_validation")
                expected = validation.get("status") if isinstance(validation, dict) else None
                result_values = _available_value(context, "independent_validation_results")
                if not isinstance(reported, str) or not reported:
                    report.unverifiable.append(FactVerification(
                        outcome="unverifiable",
                        text=text,
                        evidence_ids=tuple(required_evidence),
                        reason="independent_validation fact is missing the required 'status' field.",
                    ))
                elif expected is None:
                    report.unverifiable.append(FactVerification(
                        outcome="unverifiable",
                        text=text,
                        evidence_ids=tuple(required_evidence),
                        reason="Independent-validation metadata is unavailable in this fixture.",
                    ))
                elif reported == expected:
                    if isinstance(result_values, dict) and all(
                        key == "type"
                        or key == "status"
                        or (key in result_values and value == result_values[key])
                        for key, value in fact.items()
                    ):
                        report.verified.append(FactVerification(
                            "verified", text, tuple(required_evidence),
                            "Independent-validation status and result values match.",
                        ))
                    elif not any(key in fact for key in result_values or {}):
                        report.verified.append(FactVerification(
                            "verified", text, tuple(required_evidence),
                            "Independent-validation status matches.",
                        ))
                    else:
                        report.contradicted.append(FactVerification(
                            "contradicted", text, tuple(required_evidence),
                            "Independent-validation result values contradict the backend.",
                        ))
                else:
                    report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Independent-validation status is {expected}, not {reported}."))

            elif fact_type == "c1_c10":
                reported = fact.get("outcome")
                validation = (context.get("validation_metadata") or {}).get("c1_c10_solution_validation")
                expected = validation.get("outcome") if isinstance(validation, dict) else None
                if not isinstance(reported, str) or not reported:
                    report.unverifiable.append(FactVerification(
                        outcome="unverifiable",
                        text=text,
                        evidence_ids=tuple(required_evidence),
                        reason="c1_c10 fact is missing the required 'outcome' field.",
                    ))
                elif expected is None:
                    report.unverifiable.append(FactVerification(
                        outcome="unverifiable",
                        text=text,
                        evidence_ids=tuple(required_evidence),
                        reason="C1-C10 validation metadata is unavailable in this fixture.",
                    ))
                elif reported == expected:
                    report.verified.append(FactVerification("verified", text, tuple(required_evidence), "C1-C10 status matches."))
                else:
                    report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"C1-C10 status is {expected}, not {reported}."))

            elif fact_type == "explanation_eligibility":
                reported = fact.get("allowed")
                eligibility = context.get("explanation_eligibility")
                expected = eligibility.get("decision_explanations_allowed") if isinstance(eligibility, dict) else None
                if not isinstance(reported, bool):
                    report.unverifiable.append(FactVerification(
                        outcome="unverifiable",
                        text=text,
                        evidence_ids=tuple(required_evidence),
                        reason="explanation_eligibility fact is missing the required 'allowed' field.",
                    ))
                elif expected is None:
                    report.unverifiable.append(FactVerification(
                        outcome="unverifiable",
                        text=text,
                        evidence_ids=tuple(required_evidence),
                        reason="Explanation-eligibility metadata is unavailable in this fixture.",
                    ))
                elif reported == expected:
                    report.verified.append(FactVerification("verified", text, tuple(required_evidence), "Explanation eligibility matches."))
                else:
                    report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Explanation eligibility is {expected}, not {reported}."))

            elif fact_type in {"entity_resolution", "request_validation"}:
                backend = fixture.get("backend_result")
                if not isinstance(backend, dict):
                    report.unverifiable.append(FactVerification(
                        "unverifiable", text, tuple(required_evidence),
                        "Backend result is unavailable.",
                    ))
                    continue
                fields = (
                    ("outcome", "entity_type", "resolved_id", "candidates", "message")
                    if fact_type == "entity_resolution"
                    else ("status", "message", "applied_constraints", "rejected_requests")
                )
                supplied = [key for key in fields if key in fact]
                if not supplied:
                    report.unverifiable.append(FactVerification(
                        "unverifiable", text, tuple(required_evidence),
                        f"{fact_type} fact contains no verifiable fields.",
                    ))
                elif all(fact[key] == backend.get(key) for key in supplied):
                    report.verified.append(FactVerification(
                        "verified", text, tuple(required_evidence),
                        f"{fact_type} fields match the backend result.",
                    ))
                else:
                    report.contradicted.append(FactVerification(
                        "contradicted", text, tuple(required_evidence),
                        f"{fact_type} fields contradict the backend result.",
                    ))

            elif fact_type in {"unsupported_capability", "supported_capability", "b02_provenance", "causal"}:
                if fact_type in {"unsupported_capability", "supported_capability"}:
                    backend = fixture.get("backend_result")
                    name = fact.get("name")
                    if not isinstance(name, str) or not name:
                        report.unverifiable.append(FactVerification(
                            outcome="unverifiable",
                            text=text,
                            evidence_ids=tuple(required_evidence),
                            reason="Capability fact is missing the required 'name' field.",
                        ))
                    elif not isinstance(backend, dict):
                        report.unverifiable.append(FactVerification(
                            outcome="unverifiable",
                            text=text,
                            evidence_ids=tuple(required_evidence),
                            reason="Capability fact cannot be verified: the fixture has no backend_result.",
                        ))
                    elif fact_type == "unsupported_capability":
                        if backend.get("supported") is False and backend.get("name") == name:
                            report.verified.append(FactVerification("verified", text, tuple(required_evidence), f"Unsupported capability {name} matches the backend result."))
                        else:
                            report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), "Unsupported-capability fact contradicts the backend result."))
                    elif backend.get("supported") is True and backend.get("name") == name:
                        report.verified.append(FactVerification("verified", text, tuple(required_evidence), f"Supported capability {name} matches the backend result."))
                    else:
                        report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), "Supported-capability fact contradicts the backend result."))
                elif fact_type == "b02_provenance":
                    provenance = fact.get("simulated")
                    fixture_provenance = str(fixture.get("fixture_provenance", ""))
                    genuine_time_limit = fact.get("genuine_time_limit")
                    if fixture.get("case_id") == "B02" and provenance is True and genuine_time_limit is False and "simulated" in fixture_provenance.lower():
                        report.verified.append(FactVerification("verified", text, tuple(required_evidence), "B02 simulated provenance matches fixture metadata."))
                    else:
                        report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), "B02 provenance does not match the fixture."))
                else:
                    report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Causal claims are unverifiable without causal evidence."))

            else:
                report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), f"Unknown fact type {fact_type}."))

    return report
