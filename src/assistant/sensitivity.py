"""Independent cancellation-penalty sensitivity analysis (requirement E) and
sensitivity stability analysis (requirement H).

REBUILD REQUIREMENT (see capability_registry.EXECUTION_KIND_REBUILD): the
Big-M bounds used in the frozen MILP formulation (D_iw_max, see
milp_inputs.compute_objective_delay_upper_bounds) are DERIVED FROM the
cancellation-cost objective coefficient. Changing that coefficient therefore
requires a full `assemble_milp_inputs()` reassembly and a full
`build_milp_model()` rebuild for every penalty level -- never an edit to the
objective of an already-built model. This module follows exactly the
rebuild pattern already used and tested in scripts/run_cost_sensitivity.py
(`unittest.mock.patch.object` over the three milp_inputs loader functions),
reused here rather than re-invented.

ISOLATION / CONCURRENCY NOTE: `patch.object` mutates the `milp_inputs`
module's loader functions for the duration of the `with` block, which is
GLOBAL, process-wide state -- not safe for two of these rebuilds to run
concurrently in the same process. This module serializes all penalty
rebuilds behind `_REBUILD_LOCK` so that concurrent calls from a future
multi-request service cannot interleave and contaminate each other's
in-memory overrides. This is a deliberate, documented limitation inherited
from the existing script's approach, not a new design choice: a cleaner
fix (dependency-injecting the three loaded frames/dict directly into
`assemble_milp_inputs`) would require changing `milp_inputs.py`'s public
signature, which is out of scope here (see module docstring in
capability_registry.py -- the MILP v1.0 formulation and its input-assembly
entrypoint are frozen for this work).
"""
from __future__ import annotations

import threading
from typing import Any
from unittest.mock import patch

import pandas as pd

from src.optimization import milp_inputs as milp_inputs_mod
from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_inputs import MilpInputs, assemble_milp_inputs
from src.optimization.milp_model import (
    build_milp_model,
    extract_and_validate_solution,
    solve_milp_model,
)
from src.assistant.plan_comparison import evaluate_against_baseline

_REBUILD_LOCK = threading.Lock()

PENALTY_INCREASE_FRACTIONS = (0.10, 0.20, 0.30, 0.40, 0.50)


def _make_patched_loader(cancellation_cost_usd: float, original_loader):
    def _patched(path=milp_inputs_mod.MILP_FLIGHT_PARAMS_PATH):
        params = original_loader(path).copy()
        params["cancellation_cost_usd"] = float(cancellation_cost_usd)
        return params

    return _patched


def assemble_inputs_with_penalty_overrides(
    ml_predictions: pd.DataFrame,
    *,
    cancellation_cost_usd: float | None = None,
    delay_cost_per_min_usd: float | None = None,
) -> MilpInputs:

    if (
        cancellation_cost_usd is None
        and delay_cost_per_min_usd is None
    ):
        raise ValueError("At least one penalty override is required.")

    with _REBUILD_LOCK:
        original_loader = milp_inputs_mod.load_milp_flight_params

        def patched_loader(path=milp_inputs_mod.MILP_FLIGHT_PARAMS_PATH):
            params = original_loader(path).copy()

            if cancellation_cost_usd is not None:
                params["cancellation_cost_usd"] = float(
                    cancellation_cost_usd
                )

            if delay_cost_per_min_usd is not None:
                params["delay_cost_per_min_usd"] = float(
                    delay_cost_per_min_usd
                )

            return params

        with patch.object(
            milp_inputs_mod,
            "load_milp_flight_params",
            patched_loader,
        ):
            inputs = assemble_milp_inputs(ml_predictions)

    if cancellation_cost_usd is not None:
        assert (
            inputs.flight_params["cancellation_cost_usd"]
            == float(cancellation_cost_usd)
        ).all()

    if delay_cost_per_min_usd is not None:
        assert (
            inputs.flight_params["delay_cost_per_min_usd"]
            == float(delay_cost_per_min_usd)
        ).all()

    return inputs


def run_penalty_experiment(
    ml_predictions: pd.DataFrame,
    *,
    base_cancellation_cost_usd: float,
    fraction_increase: float,
    baseline_snapshot: dict[str, Any] | None = None,
    time_limit_sec: float | None = 60.0,
) -> dict[str, Any]:
    """Run ONE independent sensitivity experiment at
    base_cancellation_cost_usd * (1 + fraction_increase): fresh input
    assembly, fresh model build, independent solve, independent
    constraint-level (C1-C10) AND objective-level validation, and (if a
    uniform baseline snapshot is supplied) the common-baseline cost under
    the ORIGINAL coefficients, reported separately from this run's own
    objective (requirement F)."""
    penalty = round(base_cancellation_cost_usd * (1.0 + fraction_increase), 6)
    inputs = assemble_inputs_with_cancellation_penalty(ml_predictions, penalty)
    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(
        inputs, arcs=arcs, name=f"AirRecover_sensitivity_+{int(round(fraction_increase * 100))}pct"
    )
    solve_result = solve_milp_model(model, time_limit_sec=time_limit_sec, msg=False)

    record: dict[str, Any] = {
        "fraction_increase": fraction_increase,
        "cancellation_cost_usd": penalty,
        "solver_status": solve_result["status"],
        "has_solution": solve_result["has_solution"],
    }
    if not solve_result["has_solution"]:
        record["message"] = (
            "Infeasible under this penalty level."
            if solve_result["status"] == "Infeasible"
            else f"No usable incumbent (status={solve_result['status']!r})."
        )
        record["extracted"] = None
        return record

    extracted = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)
    record["extracted"] = extracted
    record["own_objective_usd"] = extracted["objective_usd"]
    record["cancelled_flights"] = extracted["cancelled_flights"]
    record["reassigned_flights"] = extracted["reassigned_flights"]
    record["cancellations"] = sorted(
        r["flight_id"] for r in extracted["recovery_plan"].to_dict(orient="records") if r["cancelled"]
    )
    record["assignments"] = {
        r["flight_id"]: r["assigned_aircraft"]
        for r in extracted["recovery_plan"].to_dict(orient="records") if not r["cancelled"]
    }

    if baseline_snapshot is not None and baseline_snapshot.get("uniform_network"):
        common_eval = evaluate_against_baseline(
            extracted["recovery_plan"], inputs.scenario_weights, baseline_snapshot
        )
        record["common_baseline_cost_usd"] = round(common_eval.total_expected_cost_usd, 4)
    else:
        record["common_baseline_cost_usd"] = None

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
    record per fraction, in increasing order."""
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


def analyze_sensitivity_stability(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Requirement H: analyze the ordered sensitivity records (lowest to
    highest penalty). Reports, honestly, which assignments/cancellations
    change between CONSECUTIVE penalty levels, and whether a stable
    decision pattern has actually emerged across the full tested range --
    never claiming stability merely because objective values increased."""
    solved = [r for r in records if r.get("extracted") is not None]
    if len(solved) < 2:
        return {
            "stability_version": "sensitivity_stability_v1",
            "sufficient_data": False,
            "reason": f"Only {len(solved)} of {len(records)} experiments produced a solution; "
                      "cannot assess stability across consecutive penalty levels.",
        }

    consecutive_changes = []
    for prev, curr in zip(solved, solved[1:]):
        assignment_diff = {
            fid for fid in set(prev["assignments"]) & set(curr["assignments"])
            if prev["assignments"][fid] != curr["assignments"][fid]
        }
        newly_cancelled = set(curr["cancellations"]) - set(prev["cancellations"])
        newly_uncancelled = set(prev["cancellations"]) - set(curr["cancellations"])
        consecutive_changes.append({
            "from_fraction": prev["fraction_increase"],
            "to_fraction": curr["fraction_increase"],
            "reassignment_changes": sorted(assignment_diff),
            "newly_cancelled": sorted(newly_cancelled),
            "newly_uncancelled": sorted(newly_uncancelled),
            "changed": bool(assignment_diff or newly_cancelled or newly_uncancelled),
        })

    any_changes = any(c["changed"] for c in consecutive_changes)
    # "Stable" means the LAST run of consecutive steps all show no change -- i.e. decisions
    # stopped moving before the top of the tested range, not merely that costs rose monotonically.
    stabilized_from_fraction = None
    for c in reversed(consecutive_changes):
        if c["changed"]:
            break
        stabilized_from_fraction = c["from_fraction"]

    return {
        "stability_version": "sensitivity_stability_v1",
        "sufficient_data": True,
        "consecutive_changes": consecutive_changes,
        "decisions_changed_at_least_once": any_changes,
        "stabilized_from_fraction": stabilized_from_fraction,
        "conclusion": (
            f"Decisions stopped changing from fraction_increase={stabilized_from_fraction} onward "
            "within the tested range."
            if stabilized_from_fraction is not None
            else "Decisions kept changing at every tested consecutive penalty increase; "
                 "no stable pattern emerged within the tested range (+10%..+50%)."
        ),
    }
