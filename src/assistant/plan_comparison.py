"""Fair common-baseline cost evaluation (requirement F) and recovery plan
comparison (requirement G).

Two experiments built under DIFFERENT objective coefficients (e.g. two
cancellation-penalty sensitivity runs) must never have their raw solver
objectives compared as if they were the same cost function -- requirement F.
This module evaluates every plan's resulting decisions under the exact
original baseline coefficient snapshot (experiment_runner.snapshot_baseline_coefficients)
via the existing, independently-maintained `evaluate_common_usd_objective`,
and reports that common-reference cost SEPARATELY from each plan's own
objective.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.optimization.common_objective_evaluator import evaluate_common_usd_objective


def evaluate_against_baseline(
    plan_df: pd.DataFrame,
    baseline_snapshot: dict[str, Any],
):
    """Requirement F: evaluate ONE plan's resulting decisions under the
    EXACT original baseline coefficients (never evaluator defaults -- the
    snapshot's own uniform_* values are used, and this is refused outright
    if the baseline network was not uniform, since the independent
    evaluator is only meaningful for a uniform per-network cost).

    Scenario weights ALWAYS come from `baseline_snapshot["scenario_weights"]`;
    there is deliberately no caller-supplied weights parameter, so a
    comparison can never silently use a different scenario distribution
    than the original run."""
    if not baseline_snapshot.get("uniform_network"):
        raise ValueError(
            "Common-baseline evaluation requires a uniform per-flight cost network "
            "(see baseline_snapshot['uniform_network']); the original run's cost "
            "parameters were not uniform, so this evaluation was not performed."
        )
    scenario_weights = baseline_snapshot.get("scenario_weights")
    if not scenario_weights:
        raise ValueError("baseline_snapshot is missing a non-empty 'scenario_weights' mapping.")
    missing_cols = [f"delay_{omega}_min" for omega in scenario_weights if f"delay_{omega}_min" not in plan_df.columns]
    if missing_cols:
        raise ValueError(
            f"Plan is missing scenario delay column(s) required by the baseline snapshot's scenarios: {missing_cols}."
        )

    flight_ids = plan_df["flight_id"].astype(str).tolist()
    cancelled_by_flight = dict(zip(flight_ids, plan_df["cancelled"].astype(bool).tolist()))
    scenario_delays_min = {
        omega: dict(zip(flight_ids, plan_df[f"delay_{omega}_min"].tolist()))
        for omega in scenario_weights
    }
    return evaluate_common_usd_objective(
        flight_ids=flight_ids,
        cancelled_by_flight=cancelled_by_flight,
        scenario_weights=dict(scenario_weights),
        scenario_delays_min=scenario_delays_min,
        cancellation_cost_usd=baseline_snapshot["uniform_cancellation_cost_usd"],
        delay_cost_per_min_usd=baseline_snapshot["uniform_delay_cost_per_min_usd"],
        excess_delay_penalty_per_min_usd=baseline_snapshot["excess_delay_penalty_per_min_usd"],
        delay_threshold_min=baseline_snapshot["uniform_max_permitted_delay_min"],
    )


def _plan_index(extracted: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["flight_id"]: row for row in extracted["recovery_plan"].to_dict(orient="records")}


def compare_recovery_plans(
    extracted_a: dict[str, Any],
    extracted_b: dict[str, Any],
    *,
    scenario_weights: dict[str, float],
    baseline_snapshot: dict[str, Any] | None = None,
    label_a: str = "plan_a",
    label_b: str = "plan_b",
) -> dict[str, Any]:
    """Requirement G: structured comparison of two recovery plans (each the
    `extracted` output of extract_and_validate_solution). Reports what
    changed and what stayed the same across assignments, cancellations,
    scenario-specific delays, solver status, each plan's own objective, and
    (when a uniform baseline snapshot is supplied) the common-baseline cost
    for each. Never reports passenger-connection differences -- no
    passenger itinerary is modeled.

    `scenario_weights` is used ONLY to decide which scenario-delay columns to
    diff between the two plans. The common-baseline cost always uses
    `baseline_snapshot["scenario_weights"]`, never this argument."""
    plan_a = _plan_index(extracted_a)
    plan_b = _plan_index(extracted_b)
    all_flights = sorted(set(plan_a) | set(plan_b))

    assignment_changes = []
    cancellation_changes = []
    delay_changes = []
    for fid in all_flights:
        a = plan_a.get(fid)
        b = plan_b.get(fid)
        if a is None or b is None:
            continue  # should not happen for two runs over the same network; skip defensively

        if bool(a["cancelled"]) != bool(b["cancelled"]):
            cancellation_changes.append({
                "flight_id": fid, f"{label_a}_cancelled": bool(a["cancelled"]), f"{label_b}_cancelled": bool(b["cancelled"]),
            })
        elif a["assigned_aircraft"] != b["assigned_aircraft"]:
            assignment_changes.append({
                "flight_id": fid, f"{label_a}_aircraft": a["assigned_aircraft"], f"{label_b}_aircraft": b["assigned_aircraft"],
            })

        for omega in scenario_weights:
            key = f"delay_{omega}_min"
            if abs(float(a.get(key, 0.0)) - float(b.get(key, 0.0))) > 1e-6:
                delay_changes.append({
                    "flight_id": fid, "scenario": omega,
                    f"{label_a}_delay_min": a.get(key), f"{label_b}_delay_min": b.get(key),
                })

    unchanged_flights = [
        fid for fid in all_flights
        if fid not in {c["flight_id"] for c in assignment_changes}
        and fid not in {c["flight_id"] for c in cancellation_changes}
        and fid not in {d["flight_id"] for d in delay_changes}
    ]

    result: dict[str, Any] = {
        "comparison_version": "plan_comparison_v1",
        "solver_status": {label_a: extracted_a["solver_status"], label_b: extracted_b["solver_status"]},
        "own_objective_usd": {label_a: extracted_a["objective_usd"], label_b: extracted_b["objective_usd"]},
        "assignment_changes": assignment_changes,
        "cancellation_changes": cancellation_changes,
        "scenario_delay_changes": delay_changes,
        "unchanged_flights": unchanged_flights,
        "note": (
            "Passenger connections are not modeled in the current MILP; this comparison "
            "never reports passenger-connection impact."
        ),
    }

    if baseline_snapshot is not None:
        try:
            eval_a = evaluate_against_baseline(extracted_a["recovery_plan"], baseline_snapshot)
            eval_b = evaluate_against_baseline(extracted_b["recovery_plan"], baseline_snapshot)
            result["common_baseline_cost_usd"] = {
                label_a: round(eval_a.total_expected_cost_usd, 4),
                label_b: round(eval_b.total_expected_cost_usd, 4),
            }
        except ValueError as exc:
            result["common_baseline_cost_usd"] = None
            result["common_baseline_cost_skip_reason"] = str(exc)

    return result
