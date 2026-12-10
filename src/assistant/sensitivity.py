"""Penalty rebuild execution (set_cancellation_penalty / set_delay_penalty),
independent cancellation-penalty sensitivity analysis (requirement E) and
sensitivity stability analysis (requirement H).

REBUILD REQUIREMENT (see capability_registry.EXECUTION_KIND_REBUILD): the
Big-M bounds used in the frozen MILP formulation (D_iw_max, see
milp_inputs.compute_objective_delay_upper_bounds) are DERIVED FROM the
cancellation-cost objective coefficient. Changing a penalty coefficient
therefore requires fresh input assembly and a fresh `build_milp_model()` for
every penalty setting -- never an additive constraint and never an edit to the
objective of an already-built model.

ISOLATION: every rebuild loads FRESH copies of the flights / aircraft /
parameter data, applies the ABSOLUTE penalty coefficient(s) to the copied
flight parameters, and assembles through
`milp_inputs.assemble_milp_inputs_from_data(...)` with those explicit inputs.
No module-level loader is patched, so there is no global state to mutate and
no lock is needed: concurrent rebuilds cannot contaminate each other or the
original `MilpInputs`.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.assistant.capability_registry import validate_penalty_value
from src.assistant.plan_comparison import evaluate_against_baseline
from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_inputs import (
    MilpInputError,
    MilpInputs,
    assemble_milp_inputs_from_data,
    load_aircraft,
    load_flights,
    load_milp_aircraft_params,
    load_milp_flight_params,
    load_milp_model_params,
)
from src.optimization.milp_model import (
    build_milp_model,
    extract_and_validate_solution,
    solve_milp_model,
)

PENALTY_INCREASE_FRACTIONS = (0.10, 0.20, 0.30, 0.40, 0.50)

_PENALTY_CAPABILITY_TO_COLUMN = {
    "set_cancellation_penalty": ("cancellation_cost_usd", "cancellation_cost_usd"),
    "set_delay_penalty": ("delay_cost_per_min_usd", "delay_cost_per_min_usd"),
}


def _load_fresh_base_data() -> dict[str, Any]:
    """Fresh, independent copies of the five MILP input sources."""
    return {
        "flights": load_flights().copy(deep=True),
        "aircraft": load_aircraft().copy(deep=True),
        "flight_params": load_milp_flight_params().copy(deep=True),
        "aircraft_params": load_milp_aircraft_params().copy(deep=True),
        "model_params": dict(load_milp_model_params()),
    }


def assemble_inputs_with_penalty_overrides(
    ml_predictions: pd.DataFrame,
    *,
    cancellation_cost_usd: float | None = None,
    delay_cost_per_min_usd: float | None = None,
) -> MilpInputs:
    """Assemble fresh MilpInputs with ABSOLUTE (uniform) penalty coefficients
    applied to freshly loaded flight parameters. Penalties are validated
    strictly (finite, non-negative, real numeric; no bool/str/NaN/inf).
    Raises ValueError for an invalid override and MilpInputError if the
    resulting parameters violate the frozen input validation (e.g. a zero
    cancellation cost, or a delay cost not below the excess-delay penalty)."""
    if cancellation_cost_usd is None and delay_cost_per_min_usd is None:
        raise ValueError("At least one penalty override is required.")

    overrides: dict[str, float] = {}
    for key, value in (
        ("cancellation_cost_usd", cancellation_cost_usd),
        ("delay_cost_per_min_usd", delay_cost_per_min_usd),
    ):
        if value is None:
            continue
        normalized, err = validate_penalty_value(key, value)
        if err is not None:
            raise ValueError(err)
        overrides[key] = normalized

    data = _load_fresh_base_data()
    for column, value in overrides.items():
        data["flight_params"][column] = value

    inputs = assemble_milp_inputs_from_data(ml_predictions, **data)

    for column, value in overrides.items():
        if not (inputs.flight_params[column] == value).all():
            raise RuntimeError(f"Penalty override for {column!r} was not applied to the assembled inputs.")
    return inputs


def assemble_inputs_with_cancellation_penalty(
    ml_predictions: pd.DataFrame, cancellation_cost_usd: float
) -> MilpInputs:
    """Convenience wrapper: absolute cancellation-cost override only."""
    return assemble_inputs_with_penalty_overrides(ml_predictions, cancellation_cost_usd=cancellation_cost_usd)


def _rejected_record(message: str, overrides: dict[str, float | None]) -> dict[str, Any]:
    return {
        "status": "rejected",
        "message": message,
        "applied_overrides": {k: v for k, v in overrides.items() if v is not None},
        "solver_status": None,
        "has_solution": False,
        "extracted": None,
    }


def run_penalty_rebuild(
    ml_predictions: pd.DataFrame,
    *,
    cancellation_cost_usd: float | None = None,
    delay_cost_per_min_usd: float | None = None,
    baseline_snapshot: dict[str, Any] | None = None,
    time_limit_sec: float | None = 60.0,
    model_name: str = "AirRecover_penalty_rebuild",
) -> dict[str, Any]:
    """Dedicated rebuild path for set_cancellation_penalty /
    set_delay_penalty. Applies the ABSOLUTE coefficient(s), then: fresh input
    assembly -> fresh arcs and model -> solve -> status check -> extraction
    with the frozen C1-C10 / objective validation
    (`extract_and_validate_solution`). If a uniform `baseline_snapshot` is
    supplied, also reports the plan's cost under the ORIGINAL baseline
    coefficients, separately from this run's own objective.

    Never implemented as an additive constraint. An invalid penalty value, or
    inputs that fail the frozen input validation, return status "rejected"
    with no model build or solve."""
    overrides = {
        "cancellation_cost_usd": cancellation_cost_usd,
        "delay_cost_per_min_usd": delay_cost_per_min_usd,
    }
    if cancellation_cost_usd is None and delay_cost_per_min_usd is None:
        return _rejected_record("At least one penalty override is required.", overrides)

    try:
        inputs = assemble_inputs_with_penalty_overrides(
            ml_predictions,
            cancellation_cost_usd=cancellation_cost_usd,
            delay_cost_per_min_usd=delay_cost_per_min_usd,
        )
    except (ValueError, MilpInputError) as exc:  # MilpInputError is a ValueError subclass
        return _rejected_record(f"Penalty override rejected before solving: {exc}", overrides)

    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs, name=model_name)

    record: dict[str, Any] = {
        "applied_overrides": {k: v for k, v in overrides.items() if v is not None},
        "cancellation_cost_usd": float(inputs.flight_params["cancellation_cost_usd"].iloc[0]),
        "delay_cost_per_min_usd": float(inputs.flight_params["delay_cost_per_min_usd"].iloc[0]),
    }
    try:
        solve_result = solve_milp_model(model, time_limit_sec=time_limit_sec, msg=False)
    except RuntimeError as exc:
        record.update(
            status="no_solution", message=f"Solver unavailable: {exc}",
            solver_status=None, has_solution=False, extracted=None,
        )
        return record

    record["solver_status"] = solve_result["status"]
    record["has_solution"] = solve_result["has_solution"]

    if not solve_result["has_solution"]:
        infeasible = solve_result["status"] == "Infeasible"
        record["status"] = "infeasible" if infeasible else "no_solution"
        record["message"] = (
            "Infeasible under this penalty setting."
            if infeasible
            else f"No usable incumbent (status={solve_result['status']!r})."
        )
        record["extracted"] = None
        return record

    # Independent C1-C10 + objective validation; raises ValueError (never swallowed)
    # if the incumbent is not a valid plan.
    extracted = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)
    plan_rows = extracted["recovery_plan"].to_dict(orient="records")

    record["status"] = "optimal" if solve_result["status"] == "Optimal" else "feasible_not_proven_optimal"
    record["message"] = (
        "Solved to proven optimality under the requested penalty setting."
        if record["status"] == "optimal"
        else "Time limit reached with a feasible, validated incumbent; optimality is NOT proven."
    )
    record["extracted"] = extracted
    record["own_objective_usd"] = extracted["objective_usd"]
    record["cancelled_flights"] = extracted["cancelled_flights"]
    record["reassigned_flights"] = extracted["reassigned_flights"]
    record["cancellations"] = sorted(r["flight_id"] for r in plan_rows if r["cancelled"])
    record["assignments"] = {r["flight_id"]: r["assigned_aircraft"] for r in plan_rows if not r["cancelled"]}

    if baseline_snapshot is not None and baseline_snapshot.get("uniform_network"):
        common_eval = evaluate_against_baseline(extracted["recovery_plan"], baseline_snapshot)
        record["common_baseline_cost_usd"] = round(common_eval.total_expected_cost_usd, 4)
    else:
        record["common_baseline_cost_usd"] = None
    return record


def run_penalty_requests(
    ml_predictions: pd.DataFrame,
    raw_requests: list[dict[str, Any]],
    *,
    baseline_snapshot: dict[str, Any] | None = None,
    time_limit_sec: float | None = 60.0,
) -> dict[str, Any]:
    """Execute a batch of set_cancellation_penalty / set_delay_penalty
    requests ({"capability": ..., "params": {...}}) through ONE rebuild.
    All-or-nothing: if any request is malformed, not a penalty capability,
    duplicated, or has an invalid value, the whole batch is rejected and
    nothing is assembled, built or solved. Empty batches are rejected too."""
    errors: list[str] = []
    overrides: dict[str, float] = {}

    if not isinstance(raw_requests, (list, tuple)) or not raw_requests:
        errors.append("No penalty requests were supplied.")
    else:
        for raw in raw_requests:
            if not isinstance(raw, dict):
                errors.append(f"Each request must be a dict; got {type(raw).__name__}.")
                continue
            capability, params = raw.get("capability"), raw.get("params", {})
            if not isinstance(capability, str) or capability not in _PENALTY_CAPABILITY_TO_COLUMN:
                errors.append(f"{capability!r} is not a penalty capability (set_cancellation_penalty / set_delay_penalty).")
                continue
            if not isinstance(params, dict):
                errors.append(f"params for {capability!r} must be a dict; got {type(params).__name__}.")
                continue
            param_name, column = _PENALTY_CAPABILITY_TO_COLUMN[capability]
            if param_name not in params:
                errors.append(f"Missing required parameter(s) for {capability!r}: ['{param_name}'].")
                continue
            if column in overrides:
                errors.append(f"Duplicate request for {capability!r}.")
                continue
            value, err = validate_penalty_value(param_name, params[param_name])
            if err is not None:
                errors.append(err)
                continue
            overrides[column] = value

    if errors:
        return {
            "status": "rejected",
            "message": "The entire penalty request batch was rejected because one or more requests were invalid.",
            "errors": errors,
            "solver_status": None,
            "has_solution": False,
            "extracted": None,
        }

    return run_penalty_rebuild(
        ml_predictions,
        cancellation_cost_usd=overrides.get("cancellation_cost_usd"),
        delay_cost_per_min_usd=overrides.get("delay_cost_per_min_usd"),
        baseline_snapshot=baseline_snapshot,
        time_limit_sec=time_limit_sec,
    )


def run_penalty_experiment(
    ml_predictions: pd.DataFrame,
    *,
    base_cancellation_cost_usd: float,
    fraction_increase: float,
    baseline_snapshot: dict[str, Any] | None = None,
    time_limit_sec: float | None = 60.0,
) -> dict[str, Any]:
    """Run ONE independent sensitivity experiment at the ABSOLUTE cancellation
    penalty base_cancellation_cost_usd * (1 + fraction_increase) through the
    dedicated rebuild path: fresh assembly, fresh model, independent solve and
    C1-C10 / objective validation, plus (if a uniform baseline snapshot is
    supplied) the common-baseline cost under the ORIGINAL coefficients,
    reported separately from this run's own objective (requirement F)."""
    penalty = round(base_cancellation_cost_usd * (1.0 + fraction_increase), 6)
    record = run_penalty_rebuild(
        ml_predictions,
        cancellation_cost_usd=penalty,
        baseline_snapshot=baseline_snapshot,
        time_limit_sec=time_limit_sec,
        model_name=f"AirRecover_sensitivity_+{int(round(fraction_increase * 100))}pct",
    )
    record["fraction_increase"] = fraction_increase
    record["cancellation_cost_usd"] = penalty
    return record


def run_cancellation_penalty_sensitivity(
    ml_predictions: pd.DataFrame,
    *,
    base_cancellation_cost_usd: float,
    baseline_snapshot: dict[str, Any] | None = None,
    fractions: tuple[float, ...] = PENALTY_INCREASE_FRACTIONS,
    time_limit_sec: float | None = 60.0,
) -> list[dict[str, Any]]:
    """Requirement E: run the five (by default +10%..+50%) cancellation-
    penalty experiments, each independently assembled, built, solved, and
    validated from the SAME original scenario / ML predictions. Returns one
    record per fraction, in the order given."""
    return [
        run_penalty_experiment(
            ml_predictions,
            base_cancellation_cost_usd=base_cancellation_cost_usd,
            fraction_increase=f,
            baseline_snapshot=baseline_snapshot,
            time_limit_sec=time_limit_sec,
        )
        for f in fractions
    ]


def _is_successful(record: dict[str, Any]) -> bool:
    return (
        record.get("extracted") is not None
        and "assignments" in record
        and "cancellations" in record
    )


def analyze_sensitivity_stability(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Requirement H: analyze the ordered sensitivity records (lowest to
    highest penalty). Only ADJACENT pairs of the ORIGINAL record list are
    compared; failed runs are NOT filtered out beforehand, so a failed run
    breaks the comparison chain (the pairs on either side of it are reported
    as not comparable). Stabilization is reported only when the trailing
    adjacent comparisons, ending at the last tested level, are all successful
    and show no decision change -- never because objectives merely rose, and
    never by bridging across a failed run."""
    n = len(records)
    consecutive_changes: list[dict[str, Any]] = []
    for prev, curr in zip(records, records[1:]):
        entry: dict[str, Any] = {
            "from_fraction": prev.get("fraction_increase"),
            "to_fraction": curr.get("fraction_increase"),
        }
        if not (_is_successful(prev) and _is_successful(curr)):
            failed = [
                str(r.get("fraction_increase")) for r in (prev, curr) if not _is_successful(r)
            ]
            entry.update(
                comparable=False,
                changed=None,
                reason=f"No successful solution at fraction_increase={', '.join(failed)}; "
                       "adjacent comparison unavailable.",
            )
        else:
            assignment_diff = {
                fid for fid in set(prev["assignments"]) & set(curr["assignments"])
                if prev["assignments"][fid] != curr["assignments"][fid]
            }
            newly_cancelled = set(curr["cancellations"]) - set(prev["cancellations"])
            newly_uncancelled = set(prev["cancellations"]) - set(curr["cancellations"])
            entry.update(
                comparable=True,
                reassignment_changes=sorted(assignment_diff),
                newly_cancelled=sorted(newly_cancelled),
                newly_uncancelled=sorted(newly_uncancelled),
                changed=bool(assignment_diff or newly_cancelled or newly_uncancelled),
            )
        consecutive_changes.append(entry)

    comparable = [c for c in consecutive_changes if c["comparable"]]
    interrupted = [c for c in consecutive_changes if not c["comparable"]]
    if not comparable:
        return {
            "stability_version": "sensitivity_stability_v1",
            "sufficient_data": False,
            "reason": f"No two ADJACENT penalty levels both produced a solution ({n} runs, "
                      f"{sum(_is_successful(r) for r in records)} successful); "
                      "cannot assess stability across consecutive penalty levels.",
            "consecutive_changes": consecutive_changes,
        }

    any_changes = any(c["changed"] for c in comparable)

    # Walk back from the top of the tested range over the trailing run of
    # comparable, unchanged adjacent pairs. A change OR an interrupted
    # (failed-run) comparison ends the run.
    stabilized_from_fraction = None
    trailing_comparisons = 0
    for c in reversed(consecutive_changes):
        if not c["comparable"] or c["changed"]:
            break
        stabilized_from_fraction = c["from_fraction"]
        trailing_comparisons += 1

    last = consecutive_changes[-1]
    if stabilized_from_fraction is not None:
        conclusion = (
            f"Decisions did not change across {trailing_comparisons} uninterrupted successful adjacent "
            f"comparison(s) from fraction_increase={stabilized_from_fraction} through "
            f"{last['to_fraction']} (top of the tested range)."
        )
    elif not last["comparable"]:
        conclusion = (
            "Stability could not be established: the final adjacent comparison is unavailable because "
            "a run failed, so no uninterrupted successful comparisons reach the top of the tested range."
        )
    else:
        conclusion = (
            "Decisions changed between the two highest tested penalty levels; "
            "no stable pattern emerged within the tested range."
        )

    return {
        "stability_version": "sensitivity_stability_v1",
        "sufficient_data": True,
        "consecutive_changes": consecutive_changes,
        "decisions_changed_at_least_once": any_changes,
        "interrupted_comparisons": len(interrupted),
        "stabilized_from_fraction": stabilized_from_fraction,
        "conclusion": conclusion,
    }