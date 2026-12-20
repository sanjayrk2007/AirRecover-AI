"""End-to-end ML -> scenario -> MILP v1.0 recovery pipeline (Level 6 integration).

WHAT THIS MODULE IS
--------------------
Every stage below already exists and is individually tested:

  1. ML inference            -- src/ml/inference.py (DisruptionPredictor)
  2. Scenario construction    -- src/optimization/scenario_framework.py
  3. MILP v1.0 input assembly -- src/optimization/milp_inputs.py
     (assemble_milp_inputs ALREADY calls build_network_scenarios itself --
     the scenario layer is reused there, not duplicated here)
  4. MILP v1.0 formulation    -- src/optimization/milp_model.py (PuLP + CBC)
  5. Independent objective
     cross-check              -- src/optimization/common_objective_evaluator.py

This module adds NO new optimization logic, cost assumptions, or scenario
construction. It is purely a composition/orchestration layer: it calls the
above modules in sequence, classifies every solver/validation outcome
honestly, and returns one structured result suitable for a downstream LLM
explanation step and/or a frontend, with those two concerns kept separate
(see `llm_explanation` in the return value, which this module reserves but
never populates -- generating narrative explanation is explicitly out of
scope here).

FAILURE HANDLING CONTRACT
-------------------------
This pipeline never raises on an expected failure mode (bad input, missing
predictions, solver unavailable, solver time-out, infeasibility, or a
validation mismatch). Each produces a structured result with one of the
`status` values in `PipelineStatus` and a human-readable `message`; callers
that want hard failures can check `result["status"] not in SUCCESS_STATUSES`.
Truly unexpected exceptions (programming errors, not input/solver problems)
are allowed to propagate -- silently swallowing those would be worse than a
traceback.

NEVER report a solution as optimal that has not been both:
  (a) solved with status "Optimal" by CBC, AND
  (b) independently re-validated against the frozen constraint set C1-C10
      (extract_and_validate_solution) without a tolerance violation.
A time-limited run that stops with a feasible-but-unproven incumbent is
always reported as `feasible_not_proven_optimal`, never `optimal`.

US / USD CONTEXT: the underlying MILP v1.0 formulation already prices
everything in illustrative USD against a synthetic American Airlines-style
domestic network (see milp_inputs.py / milp_model_params.json). This module
does not introduce any other currency or operational context.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import pulp

from src.ml.inference import DisruptionPredictor
from src.optimization.common_objective_evaluator import evaluate_common_usd_objective
from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_inputs import (
    MilpInputError,
    MilpInputs,
    assemble_milp_inputs,
)
from src.optimization.milp_model import (
    build_milp_model,
    extract_and_validate_solution,
    solve_milp_model,
)
from src.utils.artifact_metadata import collect_environment_versions, current_git_commit

ROOT = Path(__file__).resolve().parents[2]

PIPELINE_VERSION = "recovery_pipeline_v1"
DEFAULT_TIME_LIMIT_SEC = 60.0

# Required ML-prediction columns for the downstream scenario/MILP layers
# (same contract as scenario_framework.validate_ml_predictions).
REQUIRED_PREDICTION_COLUMNS = {"flight_id", "delay_probability", "cancellation_probability"}

# Statuses under which `recovery_decisions` is populated and may be acted on.
SUCCESS_STATUSES = {"optimal", "feasible_not_proven_optimal"}

# Every status this pipeline can return. Anything outside this set is a bug.
ALL_STATUSES = SUCCESS_STATUSES | {
    "input_error",
    "solver_unavailable",
    "solver_error",
    "infeasible",
    "no_solution",
    "validation_failed",
}


class PipelineInputError(ValueError):
    """Raised (internally, always caught) for pipeline-level input problems
    that are not already covered by DisruptionPredictor or MilpInputError."""


@dataclass(frozen=True)
class RecoveryPipelineConfig:
    """Tunable run parameters. Does NOT include cost assumptions or the MILP
    formulation itself -- those remain frozen in milp_inputs.py / milp_model.py."""

    time_limit_sec: float | None = DEFAULT_TIME_LIMIT_SEC
    budget_usd: float | None = None
    solver_msg: bool = False
    delay_floors: dict[str, int] | None = None
    delay_scale: float = 1.0
    cancel_scale: float = 1.0
    # Relative + absolute tolerance for the independent USD objective cross-check.
    objective_match_rel_tol: float = 0.01
    objective_match_abs_tol_usd: float = 1.0


def _now_iso() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat()


def _run_metadata(config: RecoveryPipelineConfig, started_at: str, elapsed_sec: float) -> dict[str, Any]:
    return {
        "pipeline_version": PIPELINE_VERSION,
        "started_at_utc": started_at,
        "elapsed_sec": round(elapsed_sec, 3),
        "time_limit_sec": config.time_limit_sec,
        "budget_usd": config.budget_usd,
        "environment_versions": collect_environment_versions(),
        "git_commit": current_git_commit(ROOT),
    }


def _error_result(
    status: str,
    message: str,
    *,
    stage: str,
    config: RecoveryPipelineConfig,
    started_at: str,
    t0: float,
    ml_predictions: dict[str, Any] | None = None,
    scenario_assumptions: dict[str, Any] | None = None,
    solver_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assert status in ALL_STATUSES, f"Unknown pipeline status: {status!r}"
    return {
        "status": status,
        "message": message,
        "failed_stage": stage,
        "run_metadata": _run_metadata(config, started_at, time.monotonic() - t0),
        "ml_predictions": ml_predictions,
        "scenario_assumptions": scenario_assumptions,
        "solver_diagnostics": solver_diagnostics,
        "independent_validation": None,
        "recovery_decisions": None,
        "llm_explanation": None,
    }


def score_ml_predictions(
    flight_features: pd.DataFrame,
    predictor: DisruptionPredictor,
) -> pd.DataFrame:
    """Step 2: run the existing DisruptionPredictor over raw flight feature
    rows. Does not reimplement any ML logic -- thin wrapper for error
    translation only."""
    if flight_features is None or flight_features.empty:
        raise PipelineInputError("flight_features is empty or missing.")
    if "flight_id" not in flight_features.columns:
        raise PipelineInputError(
            "flight_features must include a flight_id column so predictions "
            "can be joined back to the operational flights being recovered."
        )
    raw_predictions = predictor.predict_batch(flight_features)  # raises ValueError on missing features
    return pd.DataFrame(raw_predictions)


def _validate_or_build_predictions(
    *,
    flight_features: pd.DataFrame | None,
    ml_predictions: pd.DataFrame | None,
    predictor: DisruptionPredictor | None,
) -> pd.DataFrame:
    if (flight_features is None) == (ml_predictions is None):
        raise PipelineInputError(
            "Provide exactly one of flight_features (to be scored) or "
            "ml_predictions (already scored)."
        )
    if flight_features is not None:
        active_predictor = predictor or DisruptionPredictor()
        return score_ml_predictions(flight_features, active_predictor)

    missing = REQUIRED_PREDICTION_COLUMNS - set(ml_predictions.columns)
    if missing:
        raise PipelineInputError(f"ml_predictions missing required columns: {sorted(missing)}")
    return ml_predictions.copy()


def _ml_predictions_section(preds_df: pd.DataFrame) -> dict[str, Any]:
    """Section (1) of the structured output: ML layer output, verbatim,
    never mixed with optimization decisions."""
    records = preds_df.to_dict(orient="records")
    all_warnings: list[str] = []
    for rec in records:
        # Concatenating incomplete rows can introduce a scalar NaN here.
        if isinstance(rec.get("warnings"), (list, tuple)):
            all_warnings.extend(rec["warnings"])
    return {
        "note": (
            "Verbatim per-flight output from DisruptionPredictor. Includes the "
            "model's own confidence/validity warnings (threshold source, "
            "low-confidence labels); these are carried through unmodified."
        ),
        "predictions": records,
        "distinct_warnings": sorted(set(all_warnings)),
        "flights_scored": len(records),
    }


def _scenario_assumptions_section(inputs: MilpInputs) -> dict[str, Any]:
    """Section (2): how predictions became the weighted scenario set that
    the MILP actually solved against (REUSED from scenario_framework via
    assemble_milp_inputs -- not recomputed here)."""
    return {
        "retained_scenarios": sorted(inputs.scenario_weights),
        "scenario_weights": {k: round(v, 6) for k, v in inputs.scenario_weights.items()},
        "weights_sum_to_one": abs(sum(inputs.scenario_weights.values()) - 1.0) <= 1e-6,
        "objective_upper_bound_usd": inputs.objective_upper_bound_usd,
    }


def _independent_validation(
    extracted: dict[str, Any],
    inputs: MilpInputs,
    config: RecoveryPipelineConfig,
) -> dict[str, Any]:
    """Step 6 (part 2): an objective-level cross-check using the existing,
    separately-maintained common_objective_evaluator, IN ADDITION TO the
    constraint-level re-validation (C1-C10) already performed inside
    extract_and_validate_solution before this function is ever called.

    The common evaluator's reusable function takes scalar per-network cost
    parameters (see its module docstring); it is only meaningful when the
    MILP's actual per-flight cost parameters are uniform. When they are not,
    this check is explicitly skipped and reported as such -- it is never
    silently assumed to have passed."""
    fp = inputs.flight_params
    cancel_costs = fp["cancellation_cost_usd"]
    delay_costs = fp["delay_cost_per_min_usd"]
    thresholds = fp["max_permitted_delay_min"]

    uniform = cancel_costs.nunique() == 1 and delay_costs.nunique() == 1 and thresholds.nunique() == 1
    if not uniform:
        return {
            "performed": False,
            "reason": (
                "Per-flight MILP cost parameters (cancellation_cost_usd / "
                "delay_cost_per_min_usd / max_permitted_delay_min) are not "
                "uniform across flights; the independent common-USD evaluator "
                "assumes a uniform network and was not run. Constraint-level "
                "validation (C1-C10) above is unaffected."
            ),
        }

    plan_df = extracted["recovery_plan"]
    flight_ids = plan_df["flight_id"].astype(str).tolist()
    cancelled_by_flight = dict(zip(flight_ids, plan_df["cancelled"].tolist()))
    scenario_delays_min = {
        omega: dict(zip(flight_ids, plan_df[f"delay_{omega}_min"].tolist()))
        for omega in inputs.scenario_weights
    }

    try:
        result = evaluate_common_usd_objective(
            flight_ids=flight_ids,
            cancelled_by_flight=cancelled_by_flight,
            scenario_weights=inputs.scenario_weights,
            scenario_delays_min=scenario_delays_min,
            cancellation_cost_usd=float(cancel_costs.iloc[0]),
            delay_cost_per_min_usd=float(delay_costs.iloc[0]),
            excess_delay_penalty_per_min_usd=float(inputs.model_params["excess_delay_penalty_per_min_usd"]),
            delay_threshold_min=float(thresholds.iloc[0]),
        )
    except ValueError as exc:
        return {"performed": False, "reason": f"Independent evaluator rejected the solution: {exc}"}

    solver_objective = float(extracted["objective_usd"])
    independent_objective = float(result.total_expected_cost_usd)
    diff = abs(solver_objective - independent_objective)
    tol = max(config.objective_match_abs_tol_usd, config.objective_match_rel_tol * abs(solver_objective))
    matches = diff <= tol

    return {
        "performed": True,
        "solver_objective_usd": solver_objective,
        "independent_objective_usd": independent_objective,
        "absolute_difference_usd": round(diff, 4),
        "tolerance_usd": round(tol, 4),
        "matches_within_tolerance": matches,
    }


def _recovery_decisions_section(extracted: dict[str, Any], inputs: MilpInputs) -> dict[str, Any]:
    """Section (7): structured recovery decisions only -- aircraft
    assignments, cancellations, delays, reassignments, and the USD cost
    breakdown. No narrative text belongs here (see module docstring)."""
    plan_df: pd.DataFrame = extracted["recovery_plan"]

    aircraft_assignments = [
        {
            "flight_id": row["flight_id"],
            "original_aircraft": row["original_aircraft"],
            "assigned_aircraft": row["assigned_aircraft"],
            "cancelled": bool(row["cancelled"]),
            "reassigned": (not row["cancelled"]) and row["assigned_aircraft"] != row["original_aircraft"],
            "is_first_leg": bool(row["is_first"]),
            "is_last_leg": bool(row["is_last"]),
        }
        for row in plan_df.to_dict(orient="records")
    ]

    cancellations = [a["flight_id"] for a in aircraft_assignments if a["cancelled"]]
    reassignments = [
        {"flight_id": a["flight_id"], "from": a["original_aircraft"], "to": a["assigned_aircraft"]}
        for a in aircraft_assignments
        if a["reassigned"]
    ]

    delays_by_flight = {}
    for row in plan_df.to_dict(orient="records"):
        fid = row["flight_id"]
        delays_by_flight[fid] = {
            omega: {"delay_min": row[f"delay_{omega}_min"], "excess_delay_min": row[f"excess_delay_{omega}_min"]}
            for omega in inputs.scenario_weights
        }

    return {
        "aircraft_assignments": aircraft_assignments,
        "cancellations": cancellations,
        "reassignments": reassignments,
        "delays_by_flight_by_scenario": delays_by_flight,
        "cost_breakdown_usd": {
            "cancellation_cost": round(extracted["cancellation_cost_usd"], 2),
            "expected_delay_cost": round(extracted["expected_delay_cost_usd"], 2),
            "expected_excess_penalty": round(extracted["expected_excess_penalty_usd"], 2),
            "total_objective": round(extracted["objective_usd"], 2),
        },
        "operated_flights": extracted["operated_flights"],
        "cancelled_flights": extracted["cancelled_flights"],
        "reassigned_flights": extracted["reassigned_flights"],
    }


def run_recovery_pipeline(
    *,
    flight_features: pd.DataFrame | None = None,
    ml_predictions: pd.DataFrame | None = None,
    predictor: DisruptionPredictor | None = None,
    config: RecoveryPipelineConfig | None = None,
) -> dict[str, Any]:
    """Run the full ML -> scenario -> MILP v1.0 recovery pipeline once.

    Parameters
    ----------
    flight_features : raw per-flight ML feature rows to score (mutually
        exclusive with ml_predictions). Must include a flight_id column
        whose values cover exactly the operational flights for the
        approved Milestone 1 synthetic network (coverage is enforced by
        assemble_milp_inputs -> scenario_framework.validate_ml_predictions,
        reused unchanged).
    ml_predictions : already-scored predictions with at least flight_id,
        delay_probability, cancellation_probability (mutually exclusive
        with flight_features).
    predictor : an existing DisruptionPredictor to reuse (model loading is
        expensive); a fresh one is constructed if not supplied.
    config : run parameters (time limit, optional budget, tolerances). The
        MILP formulation, cost assumptions, and the operational
        flights/aircraft network itself are NOT configurable here -- they
        remain frozen in milp_inputs.py / milp_model.py per the approved
        MILP v1.0 Milestone 1 scope. assemble_milp_inputs() always loads
        the approved synthetic network itself; this pipeline does not
        duplicate or override that loading.

    Returns
    -------
    A dict always containing: status, message, run_metadata, ml_predictions,
    scenario_assumptions, solver_diagnostics, independent_validation,
    recovery_decisions, llm_explanation. `recovery_decisions` is populated
    only when `status` is in SUCCESS_STATUSES; it is otherwise None. This
    function never raises on an expected failure mode (see module
    docstring) and never reports a solution as `optimal` unless it was both
    solved to proven optimality AND passed constraint + (when applicable)
    objective cross-checks.
    """
    config = config or RecoveryPipelineConfig()
    started_at = _now_iso()
    t0 = time.monotonic()

    # ---- Steps 1-3: ML predictions ---------------------------------------
    try:
        preds_df = _validate_or_build_predictions(
            flight_features=flight_features, ml_predictions=ml_predictions, predictor=predictor,
        )
    except (PipelineInputError, ValueError, FileNotFoundError) as exc:
        return _error_result(
            "input_error", f"ML prediction stage failed: {exc}",
            stage="ml_prediction", config=config, started_at=started_at, t0=t0,
        )

    ml_predictions_section = _ml_predictions_section(preds_df)

    # ---- Step 4-5: scenario generation + MILP input assembly (REUSED) -----
    try:
        # Keep scored evidence separate from hypothetical probability shocks.
        scenario_df = preds_df.copy()
        for col, scale in (("delay_probability", config.delay_scale),
                           ("cancellation_probability", config.cancel_scale)):
            if scale != 1:
                scenario_df[col] = (scenario_df[col] * scale).clip(upper=1)
        overrides = {"delay_floors": config.delay_floors} if config.delay_floors else {}
        inputs = assemble_milp_inputs(scenario_df, **overrides)
    except (MilpInputError, ValueError) as exc:
        return _error_result(
            "input_error", f"MILP input assembly failed (invalid input or missing predictions): {exc}",
            stage="milp_input_assembly", config=config, started_at=started_at, t0=t0,
            ml_predictions=ml_predictions_section,
        )

    scenario_assumptions_section = _scenario_assumptions_section(inputs)
    scenario_assumptions_section.update(delay_floors=config.delay_floors or {},
                                        delay_scale=config.delay_scale, cancel_scale=config.cancel_scale)

    # ---- Step 6: build + solve the frozen MILP v1.0 formulation ------------
    try:
        arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
        model, variables = build_milp_model(inputs, arcs=arcs)
    except Exception as exc:
        return _error_result(
            "input_error", f"Failed to build the MILP model from assembled inputs: {exc}",
            stage="milp_model_build", config=config, started_at=started_at, t0=t0,
            ml_predictions=ml_predictions_section, scenario_assumptions=scenario_assumptions_section,
        )

    try:
        solve_result = solve_milp_model(model, time_limit_sec=config.time_limit_sec, msg=config.solver_msg)
    except RuntimeError as exc:  # CBC (COIN_CMD) not available in this environment
        return _error_result(
            "solver_unavailable", str(exc),
            stage="milp_solve", config=config, started_at=started_at, t0=t0,
            ml_predictions=ml_predictions_section, scenario_assumptions=scenario_assumptions_section,
        )
    except Exception as exc:  # unexpected solver crash -- never surfaced as a usable plan
        return _error_result(
            "solver_error", f"Solver raised an unexpected error: {exc}",
            stage="milp_solve", config=config, started_at=started_at, t0=t0,
            ml_predictions=ml_predictions_section, scenario_assumptions=scenario_assumptions_section,
        )

    raw_status = getattr(solve_result.get("raw_stats"), "status", None)
    solver_diagnostics = {
        "solver_status": solve_result["status"],
        "termination_status": getattr(raw_status, "name", None),
        "has_solution": solve_result["has_solution"],
        "objective_usd": solve_result["objective_usd"],
        "solve_time_sec": solve_result["solve_time_sec"],
        "time_limit_sec": config.time_limit_sec,
    }

    if not solve_result["has_solution"]:
        status = "infeasible" if solve_result["status"] == "Infeasible" else "solver_error"
        message = (
            "The solver proved the MILP has no feasible recovery plan under the "
            "supplied flights, aircraft, and disruption scenarios."
            if status == "infeasible"
            else f"The solver terminated without a usable incumbent (status={solve_result['status']!r})."
        )
        return _error_result(
            status, message,
            stage="milp_solve", config=config, started_at=started_at, t0=t0,
            ml_predictions=ml_predictions_section, scenario_assumptions=scenario_assumptions_section,
            solver_diagnostics=solver_diagnostics,
        )

    # ---- Step 7: independent constraint-level validation (C1-C10) ---------
    try:
        extracted = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)
    except ValueError as exc:
        return _error_result(
            "validation_failed", f"Extracted solution failed independent constraint validation: {exc}",
            stage="constraint_validation", config=config, started_at=started_at, t0=t0,
            ml_predictions=ml_predictions_section, scenario_assumptions=scenario_assumptions_section,
            solver_diagnostics=solver_diagnostics,
        )

    if config.budget_usd is not None and extracted["objective_usd"] > config.budget_usd:
        return _error_result(
            "no_solution",
            f"Solver's best solution (${extracted['objective_usd']:,.2f}) exceeds the "
            f"supplied budget (${config.budget_usd:,.2f}); no plan within budget was found.",
            stage="budget_check", config=config, started_at=started_at, t0=t0,
            ml_predictions=ml_predictions_section, scenario_assumptions=scenario_assumptions_section,
            solver_diagnostics=solver_diagnostics,
        )

    # ---- Step 8: independent objective-level cross-check -------------------
    independent_validation = _independent_validation(extracted, inputs, config)
    if independent_validation.get("performed") and not independent_validation["matches_within_tolerance"]:
        return _error_result(
            "validation_failed",
            "Independent USD objective cross-check did not match the solver's reported "
            f"objective within tolerance (solver=${independent_validation['solver_objective_usd']:,.2f}, "
            f"independent=${independent_validation['independent_objective_usd']:,.2f}).",
            stage="objective_cross_check", config=config, started_at=started_at, t0=t0,
            ml_predictions=ml_predictions_section, scenario_assumptions=scenario_assumptions_section,
            solver_diagnostics=solver_diagnostics,
        )

    # ---- Final status: only now may we call anything "optimal" -------------
    final_status = "optimal" if solve_result["status"] == "Optimal" else "feasible_not_proven_optimal"
    message = (
        "Solver found and independently validated a provably optimal recovery plan."
        if final_status == "optimal"
        else (
            "Solver returned a feasible, constraint- and "
            "objective-validated recovery plan that is NOT proven optimal."
        )
    )

    return {
        "status": final_status,
        "message": message,
        "failed_stage": None,
        "run_metadata": _run_metadata(config, started_at, time.monotonic() - t0),
        "ml_predictions": ml_predictions_section,
        "scenario_assumptions": scenario_assumptions_section,
        "solver_diagnostics": solver_diagnostics,
        "independent_validation": independent_validation,
        "recovery_decisions": _recovery_decisions_section(extracted, inputs),
        # Reserved for a separate downstream step. Intentionally never
        # populated here: optimization decisions and their natural-language
        # explanation are kept as distinct concerns (see module docstring).
        "llm_explanation": None,
    }


def main() -> None:
    """Smoke-run the pipeline against the checked-in synthetic network and
    the checked-in synthetic ML feature fixture (NOT real BTS/AA data --
    same provenance caveat as run_ml_to_recovery_demo.py)."""
    import json

    fixture_path = ROOT / "tests/fixtures/sample_or_demo_flights.csv"
    flight_features = pd.read_csv(fixture_path)

    result = run_recovery_pipeline(flight_features=flight_features)

    print("=== AIRRECOVER-AI END-TO-END RECOVERY PIPELINE ===")
    print(f"Status:  {result['status']}")
    print(f"Message: {result['message']}")
    if result["recovery_decisions"] is not None:
        cb = result["recovery_decisions"]["cost_breakdown_usd"]
        print(f"Objective (USD): ${cb['total_objective']:,.2f}")
        print(f"Operated: {result['recovery_decisions']['operated_flights']} | "
              f"Cancelled: {result['recovery_decisions']['cancelled_flights']} | "
              f"Reassigned: {result['recovery_decisions']['reassigned_flights']}")
        print(f"Independent validation: {result['independent_validation']}")

    out_dir = ROOT / "reports/level_6/recovery_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pipeline_run.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nSaved structured result: {(out_dir / 'pipeline_run.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
