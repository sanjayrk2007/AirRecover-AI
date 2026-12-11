"""Deterministic fact verification for benchmark LLM responses."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any


@dataclass(frozen=True)
class FactVerification:
    outcome: str
    text: str
    evidence_ids: tuple[str, ...] = ()
    reason: str = ""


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
                expected_cancelled = flight_id in _cancellations(context)
                if not expected_cancelled:
                    report.contradicted.append(FactVerification(
                        "contradicted", text, tuple(evidence_ids),
                        f"Natural-language claim invents cancellation of {flight_id}.",
                    ))
                    contradiction_detected = True
            if delay_match:
                flight_id = delay_match.group(1).upper()
                reported_delay = float(delay_match.group(2))
                delays = _available_value(context, "scenario_specific_delays")
                if not isinstance(delays, dict) or flight_id not in delays:
                    report.contradicted.append(FactVerification(
                        "contradicted", text, tuple(evidence_ids),
                        f"Natural-language claim invents a delay for unavailable flight {flight_id}.",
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
                expected_cancelled = flight_id in _cancellations(context)
                if not flight_id or not isinstance(cancelled, bool):
                    report.unverifiable.append(FactVerification("unverifiable", text, tuple(required_evidence), "Incomplete cancellation fact."))
                elif cancelled == expected_cancelled:
                    report.verified.append(FactVerification("verified", text, tuple(required_evidence), f"Cancellation state for {flight_id} matches."))
                else:
                    report.contradicted.append(FactVerification("contradicted", text, tuple(required_evidence), f"Cancellation state for {flight_id} is {expected_cancelled}, not {cancelled}."))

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
                    report.verified.append(FactVerification("verified", text, tuple(required_evidence), "Independent-validation status matches."))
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
