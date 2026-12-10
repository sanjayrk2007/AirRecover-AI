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

    if decisions is not None:
        original_assignments = _available([
            {"flight_id": a["flight_id"], "original_aircraft": a["original_aircraft"]}
            for a in decisions["aircraft_assignments"]
        ])
        optimized_assignments = _available([
            {
                "flight_id": a["flight_id"],
                "assigned_aircraft": a["assigned_aircraft"],
                "reassigned": a["reassigned"],
            }
            for a in decisions["aircraft_assignments"]
        ])
        cancellation_decisions = _available(decisions["cancellations"])
        scenario_delays = _available(decisions["delays_by_flight_by_scenario"])
        cost_breakdown = _available(decisions["cost_breakdown_usd"])
        flight_aircraft_ids = _available({
            "flight_ids": sorted(a["flight_id"] for a in decisions["aircraft_assignments"]),
            "aircraft_ids": sorted({a["assigned_aircraft"] for a in decisions["aircraft_assignments"] if a["assigned_aircraft"]}
                                    | {a["original_aircraft"] for a in decisions["aircraft_assignments"]}),
        })
    else:
        reason = (
            f"No recovery_decisions available: pipeline status was {status!r} "
            f"(failed_stage={pipeline_result.get('failed_stage')!r}); the solver "
            "produced no plan to report decisions for."
        )
        original_assignments = _unavailable(reason)
        optimized_assignments = _unavailable(reason)
        cancellation_decisions = _unavailable(reason)
        scenario_delays = _unavailable(reason)
        cost_breakdown = _unavailable(reason)
        flight_aircraft_ids = _unavailable(reason)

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

    context: dict[str, Any] = {
        "context_version": CONTEXT_VERSION,
        "scenario_and_run_metadata": pipeline_result.get("run_metadata"),
        "pipeline_status": {
            "status": status,
            "message": pipeline_result.get("message"),
            "failed_stage": pipeline_result.get("failed_stage"),
        },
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
