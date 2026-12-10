"""Recovery Context Builder (requirement A).

Builds ONE structured, JSON-serializable "recovery context" from the
existing `src.optimization.recovery_pipeline.run_recovery_pipeline()` output
dict. This module adds no new optimization logic and performs no additional
solving -- it is purely a re-shaping / labeling layer, built on top of a
pipeline run that has already happened.

The context explicitly distinguishes:
  - FACTS          -- static flight/aircraft identifiers and original
                       (pre-recovery) aircraft assignments, taken directly
                       from the operational network.
  - PREDICTIONS     -- ML delay/cancellation probabilities and their
                       confidence warnings, carried through unmodified.
  - DECISIONS       -- the MILP's optimized assignments, cancellations and
                       scenario-specific delays.
  - DIAGNOSTICS     -- solver status and independent validation outcome.
  - CAPABILITIES    -- what the assistant backend can and cannot do next.

Anything the pipeline result does not contain (e.g. `recovery_decisions`
when the run was infeasible) is reported as an explicit, labeled
"unavailable" entry -- never fabricated or silently omitted.
"""
from __future__ import annotations

from typing import Any

from src.assistant.capability_registry import MILP_CONSTRAINT_REFERENCE, list_capabilities

CONTEXT_VERSION = "recovery_context_v1"


def _unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason}


def _available(value: Any) -> dict[str, Any]:
    return {"available": True, "value": value}


def build_recovery_context(
    pipeline_result: dict[str, Any],
    *,
    baseline_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the structured recovery context from one
    `run_recovery_pipeline()` result dict (requirement A).

    Parameters
    ----------
    pipeline_result : the dict returned by
        `src.optimization.recovery_pipeline.run_recovery_pipeline`.
    baseline_snapshot : optional output of
        `src.assistant.experiment_runner.snapshot_baseline_coefficients`,
        included verbatim for downstream counterfactual/sensitivity work
        when available.
    """
    status = pipeline_result["status"]
    decisions = pipeline_result.get("recovery_decisions")
    ml_section = pipeline_result.get("ml_predictions")
    scenario_section = pipeline_result.get("scenario_assumptions")
    solver_section = pipeline_result.get("solver_diagnostics")
    validation_section = pipeline_result.get("independent_validation")
    failed_stage = pipeline_result.get("failed_stage")

    reason = (
        f"No recovery_decisions available: pipeline status was {status!r} "
        f"(failed_stage={failed_stage!r}); the solver "
        "produced no plan to report decisions for."
    )

    aircraft_assignments = decisions.get("aircraft_assignments") if decisions is not None else None
    if aircraft_assignments is not None:
        original_assignments = _available([
            {"flight_id": a["flight_id"], "original_aircraft": a["original_aircraft"]}
            for a in aircraft_assignments
        ])
        optimized_assignments = _available([
            {
                "flight_id": a["flight_id"],
                "assigned_aircraft": a["assigned_aircraft"],
                "reassigned": a["reassigned"],
            }
            for a in aircraft_assignments
        ])
        flight_aircraft_ids = _available({
            "flight_ids": sorted(a["flight_id"] for a in aircraft_assignments),
            "aircraft_ids": sorted({a["assigned_aircraft"] for a in aircraft_assignments if a["assigned_aircraft"]}
                                    | {a["original_aircraft"] for a in aircraft_assignments}),
        })
    else:
        original_assignments = _unavailable(reason)
        optimized_assignments = _unavailable(reason)
        flight_aircraft_ids = _unavailable(reason)

    if decisions is not None and decisions.get("cancellations") is not None:
        cancellation_decisions = _available(decisions["cancellations"])
    else:
        cancellation_decisions = _unavailable(reason)

    if decisions is not None and decisions.get("delays_by_flight_by_scenario") is not None:
        scenario_delays = _available(decisions["delays_by_flight_by_scenario"])
    else:
        scenario_delays = _unavailable(reason)

    if decisions is not None and decisions.get("cost_breakdown_usd") is not None:
        cost_breakdown = _available(decisions["cost_breakdown_usd"])
    else:
        cost_breakdown = _unavailable(reason)

    if ml_section is not None:
        predictions_section: dict[str, Any] = _available({
            "flights_scored": ml_section["flights_scored"],
            "predictions": ml_section["predictions"],
            "confidence_warnings": ml_section["distinct_warnings"],
        })
    else:
        predictions_section = _unavailable(
            "ML prediction stage did not complete; no delay/cancellation probabilities available."
        )

    evidence_registry: dict[str, dict[str, Any]] = {
        "solver_status": {
            "evidence_id": "ev-solver-status",
            "context_field": "solver_status_and_diagnostics",
            "pipeline_field": "solver_diagnostics",
            "producer": "src.optimization.recovery_pipeline.run_recovery_pipeline",
            "available": (
                isinstance(solver_section, dict)
                and "solver_status" in solver_section
            ),
        },
        "assignments": {
            "evidence_id": "ev-assignments",
            "context_field": "optimized_aircraft_assignments",
            "pipeline_field": "recovery_decisions.aircraft_assignments",
            "producer": "src.optimization.milp_model.extract_and_validate_solution",
            "available": (
                aircraft_assignments is not None
                and optimized_assignments.get("available") is True
            ),
        },
        "cancellations": {
            "evidence_id": "ev-cancellations",
            "context_field": "cancellation_decisions",
            "pipeline_field": "recovery_decisions.cancellations",
            "producer": "src.optimization.recovery_pipeline._recovery_decisions_section",
            "available": (
                decisions is not None
                and decisions.get("cancellations") is not None
                and cancellation_decisions.get("available") is True
            ),
        },
        "scenario_delays": {
            "evidence_id": "ev-scenario-delays",
            "context_field": "scenario_specific_delays",
            "pipeline_field": "recovery_decisions.delays_by_flight_by_scenario",
            "producer": "src.optimization.recovery_pipeline._recovery_decisions_section",
            "available": (
                decisions is not None
                and decisions.get("delays_by_flight_by_scenario") is not None
                and scenario_delays.get("available") is True
            ),
        },
        "objective_and_costs": {
            "evidence_id": "ev-objective-and-costs",
            "context_field": "objective_value_and_cost_breakdown_usd",
            "pipeline_field": "recovery_decisions.cost_breakdown_usd",
            "producer": "src.optimization.recovery_pipeline._recovery_decisions_section",
            "available": (
                decisions is not None
                and decisions.get("cost_breakdown_usd") is not None
                and cost_breakdown.get("available") is True
            ),
        },
    }

    c1_c10_evidence_id = "ev-c1-c10-validation"
    if (
        status in ("optimal", "feasible_not_proven_optimal")
        and failed_stage is None
        and decisions is not None
        and aircraft_assignments is not None
    ):
        c1_c10_outcome = "passed"
        c1_c10_stage = "constraint_validation"
        c1_c10_source = "recovery_decisions"
        c1_c10_reason = (
            "Successful recovery_decisions are treated as evidence that "
            "extract_and_validate_solution() completed C1-C10 validation, "
            "based on the pipeline's execution order: extraction and "
            "validation occur before recovery_decisions are populated. "
            "The context builder did not directly observe a separate "
            "C1-C10 validation record."
        )
    elif status == "validation_failed" and failed_stage == "constraint_validation":
        c1_c10_outcome = "failed"
        c1_c10_stage = "constraint_validation"
        c1_c10_source = "failed_stage"
        c1_c10_reason = (
            "The pipeline reported C1-C10 constraint or extracted-objective "
            "validation failure; no recovery decisions are available."
        )
    elif status == "validation_failed" and failed_stage == "objective_cross_check":
        c1_c10_outcome = "passed"
        c1_c10_stage = "constraint_validation"
        c1_c10_source = "pipeline_execution"
        c1_c10_reason = (
            "The pipeline reached independent objective cross-checking, after "
            "C1-C10 extraction and solution validation completed successfully."
        )
    elif status == "no_solution" and failed_stage == "budget_check":
        c1_c10_outcome = "passed"
        c1_c10_stage = "constraint_validation"
        c1_c10_source = "pipeline_execution"
        c1_c10_reason = (
            "C1-C10 extraction and solution validation completed before the "
            "validated solution was rejected by the budget check."
        )
    else:
        c1_c10_outcome = "not_performed"
        c1_c10_stage = "not_reached"
        c1_c10_source = "failed_stage"
        c1_c10_reason = (
            "C1-C10 solution extraction and validation did not complete "
            "because no verified usable incumbent was returned."
        )

    independent_evidence_id = "ev-independent-objective-validation"
    if validation_section is not None:
        performed = validation_section.get("performed")
        matches = validation_section.get("matches_within_tolerance")
        if performed is True:
            if matches is True:
                independent_outcome = "passed"
            elif matches is False:
                independent_outcome = "failed"
            else:
                independent_outcome = "not_reported"
            independent_reason = validation_section.get(
                "reason",
                "Independent objective validation was performed.",
            )
        elif performed is False:
            independent_outcome = "skipped"
            independent_reason = validation_section.get(
                "reason",
                "Independent objective validation was skipped.",
            )
        else:
            independent_outcome = "not_reported"
            independent_reason = validation_section.get(
                "reason",
                "Independent objective validation status was not reported.",
            )
    elif status == "validation_failed" and failed_stage == "objective_cross_check":
        performed = True
        matches = False
        independent_outcome = "failed"
        independent_reason = pipeline_result.get(
            "message",
            "Independent objective cross-check failed.",
        )
    else:
        performed = False
        matches = None
        independent_outcome = "not_performed"
        independent_reason = (
            "Independent objective validation was not performed for this "
            "pipeline outcome."
        )

    evidence_registry.update({
        "c1_c10_validation": {
            "evidence_id": c1_c10_evidence_id,
            "context_field": "validation_metadata.c1_c10_solution_validation",
            "pipeline_field": "recovery_decisions / failed_stage",
            "producer": "src.optimization.milp_model.extract_and_validate_solution",
            "available": c1_c10_outcome in ("passed", "failed"),
        },
        "independent_objective_validation": {
            "evidence_id": independent_evidence_id,
            "context_field": "validation_metadata.independent_objective_validation",
            "pipeline_field": "independent_validation",
            "producer": "src.optimization.recovery_pipeline._independent_validation",
            "available": (
                independent_outcome in ("passed", "failed", "skipped")
                and (
                    isinstance(validation_section, dict)
                    or (
                        status == "validation_failed"
                        and failed_stage == "objective_cross_check"
                    )
                )
            ),
        },
    })

    if status in ("optimal", "feasible_not_proven_optimal") and decisions is not None and c1_c10_outcome == "passed":
        decision_explanations_allowed = True
        if status == "optimal":
            eligibility_reason = (
                "Verified optimal pipeline result with successful C1-C10 "
                "solution validation."
            )
        else:
            eligibility_reason = (
                "Verified feasible incumbent with successful C1-C10 solution "
                "validation, but optimality is not proven."
            )
        solution_class = status
    else:
        decision_explanations_allowed = False
        solution_class = status if status in ("optimal", "feasible_not_proven_optimal") else None
        eligibility_reason = (
            "Decision explanations require a usable optimal or "
            "feasible-not-proven-optimal pipeline result with successful "
            "C1-C10 solution validation."
        )

    context: dict[str, Any] = {
        "context_version": CONTEXT_VERSION,
        "scenario_and_run_metadata": pipeline_result.get("run_metadata"),
        "pipeline_status": {
            "status": status,
            "message": pipeline_result.get("message"),
            "failed_stage": failed_stage,
        },
        "explanation_eligibility": {
            "decision_explanations_allowed": decision_explanations_allowed,
            "solution_class": solution_class,
            "reason": eligibility_reason,
            "evidence_ids": [
                entry["evidence_id"]
                for key in (
                    "assignments",
                    "cancellations",
                    "scenario_delays",
                    "objective_and_costs",
                )
                if (entry := evidence_registry[key])["available"] is True
            ] if decision_explanations_allowed else [],
        },
        "validation_metadata": {
            "c1_c10_solution_validation": {
                "outcome": c1_c10_outcome,
                "stage": c1_c10_stage,
                "source": c1_c10_source,
                "evidence_id": c1_c10_evidence_id,
                "reason": c1_c10_reason,
            },
            "independent_objective_validation": {
                "status": independent_outcome,
                "performed": performed,
                "matches_within_tolerance": matches,
                "evidence_id": independent_evidence_id,
                "reason": independent_reason,
            },
        },
        "evidence_registry": evidence_registry,
        "flight_and_aircraft_identifiers": flight_aircraft_ids,
        "ml_predictions_and_confidence": predictions_section,
        "original_aircraft_assignments": original_assignments,
        "optimized_aircraft_assignments": optimized_assignments,
        "cancellation_decisions": cancellation_decisions,
        "scenario_specific_delays": scenario_delays,
        "solver_status_and_diagnostics": (
            _available(solver_section) if solver_section is not None
            else _unavailable("Solver was never reached (failure occurred at an earlier pipeline stage).")
        ),
        "independent_validation_results": (
            _available(validation_section) if validation_section is not None
            else _unavailable("No validated incumbent exists; independent validation was not performed.")
        ),
        "objective_value_and_cost_breakdown_usd": cost_breakdown,
        "scenario_assumptions": (
            _available(scenario_section) if scenario_section is not None
            else _unavailable("Scenario assumptions were not computed (failure before MILP input assembly).")
        ),
        "baseline_coefficient_snapshot": (
            _available(baseline_snapshot) if baseline_snapshot is not None
            else _unavailable("No baseline coefficient snapshot was supplied for this context.")
        ),
        "model_constraints": MILP_CONSTRAINT_REFERENCE,
        "supported_capabilities": list_capabilities(),
        # Reserved for a separate downstream step, same contract as recovery_pipeline's own field:
        # this context never generates narrative explanation itself.
        "llm_explanation": None,
    }
    return context
