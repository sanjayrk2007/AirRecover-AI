"""Isolated counterfactual experiment runner (requirement C) and exact
baseline objective-coefficient snapshot (requirement D).

Every experiment here:
  1. starts from the SAME `MilpInputs` object produced by one
     `assemble_milp_inputs()` call (the original scenario/data);
  2. builds a BRAND NEW PuLP model + variable dict via
     `src.optimization.milp_model.build_milp_model` -- never reuses or
     mutates a model from a previous experiment or from the original run;
  3. adds the validated additive restrictions as extra linear constraints
     over the EXISTING x[i,k] / y[i] decision variables (no new variables,
     no change to the objective, no change to C1-C11);
  4. solves with the existing `solve_milp_model` and re-validates with the
     existing `extract_and_validate_solution`;
  5. never mutates `inputs` itself (a plain dataclass of DataFrames --
     nothing here writes to it), so the ORIGINAL recovery result some
     caller already computed from the same `inputs` is never touched.

Objective-coefficient changes (set_cancellation_penalty / set_delay_penalty)
are explicitly NOT handled here -- see capability_registry's
EXECUTION_KIND_REBUILD and sensitivity.run_penalty_rebuild, which
reassemble MilpInputs from scratch instead of adding a constraint to this
runner's already-built model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pulp

from src.assistant.capability_registry import (
    EXECUTION_KIND_ADDITIVE,
    CAPABILITIES,
    detect_conflicting_requests,
    validate_request,
)
from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_inputs import MilpInputs
from src.optimization.milp_model import (
    build_milp_model,
    extract_and_validate_solution,
    solve_milp_model,
)

DEFAULT_TIME_LIMIT_SEC = 60.0


@dataclass(frozen=True)
class CounterfactualRequest:
    """One validated additive restriction, ready to apply to a fresh model."""

    capability: str
    params: dict[str, Any]


@dataclass(frozen=True)
class CounterfactualResult:
    status: str  # "optimal" | "feasible_not_proven_optimal" | "infeasible" | "no_solution" | "rejected"
    message: str
    applied_constraints: tuple[str, ...]
    rejected_requests: tuple[dict[str, Any], ...]
    extracted: dict[str, Any] | None  # output of extract_and_validate_solution, or None
    solve_diagnostics: dict[str, Any] | None


def snapshot_baseline_coefficients(inputs: MilpInputs) -> dict[str, Any]:
    """Requirement D: capture the EXACT objective coefficients the original
    recovery run actually used, read straight from the assembled MilpInputs
    -- never hardcoded defaults. Preserve this dict and reuse it, unmodified,
    for every later counterfactual/sensitivity experiment's common-baseline
    evaluation (requirement F)."""
    fp = inputs.flight_params.set_index("flight_id")
    cancel = fp["cancellation_cost_usd"]
    delay = fp["delay_cost_per_min_usd"]
    threshold = fp["max_permitted_delay_min"]
    excess = float(inputs.model_params["excess_delay_penalty_per_min_usd"])

    uniform = bool(cancel.nunique() == 1 and delay.nunique() == 1 and threshold.nunique() == 1)

    return {
        "snapshot_version": "baseline_coefficient_snapshot_v1",
        "per_flight_cancellation_cost_usd": {k: float(v) for k, v in cancel.items()},
        "per_flight_delay_cost_per_min_usd": {k: float(v) for k, v in delay.items()},
        "per_flight_max_permitted_delay_min": {k: float(v) for k, v in threshold.items()},
        "excess_delay_penalty_per_min_usd": excess,
        "scenario_weights": dict(inputs.scenario_weights),
        "objective_upper_bound_usd": float(inputs.objective_upper_bound_usd),
        "uniform_network": uniform,
        # Convenience scalars, only meaningful (and only populated) when uniform_network is True --
        # this is exactly the precondition the independent common-USD evaluator requires.
        "uniform_cancellation_cost_usd": float(cancel.iloc[0]) if uniform else None,
        "uniform_delay_cost_per_min_usd": float(delay.iloc[0]) if uniform else None,
        "uniform_max_permitted_delay_min": float(threshold.iloc[0]) if uniform else None,
    }


def _build_requests(raw_requests: list[dict[str, Any]], inputs: MilpInputs) -> tuple[
    list[CounterfactualRequest], list[dict[str, Any]]
]:
    """Validate every raw request against the real network. Returns
    (accepted, rejected) -- rejected entries carry their reason(s) and are
    never silently dropped."""
    accepted: list[CounterfactualRequest] = []
    rejected: list[dict[str, Any]] = []
    if not isinstance(raw_requests, (list, tuple)):
        rejected.append({
            "capability": None, "params": {},
            "errors": ["raw_requests must be a list of {'capability': ..., 'params': {...}} dicts."],
        })
        return [], rejected

    for raw in raw_requests:
        if not isinstance(raw, dict):
            rejected.append({
                "capability": None, "params": {},
                "errors": [f"Each request must be a dict; got {type(raw).__name__}."],
            })
            continue
        capability = raw.get("capability")
        params = raw.get("params", {})
        if not isinstance(params, dict):
            rejected.append({
                "capability": capability, "params": params,
                "errors": [f"params must be a dict; got {type(params).__name__}."],
            })
            continue
        if (
            not isinstance(capability, str)
            or capability not in CAPABILITIES
            or CAPABILITIES[capability].execution_kind != EXECUTION_KIND_ADDITIVE
        ):
            rejected.append({
                "capability": capability, "params": params,
                "errors": [
                    f"{capability!r} is not a valid additive-constraint capability for "
                    "run_counterfactual(); penalty capabilities must go through "
                    "sensitivity.run_penalty_requests(), see capability_registry.resolve_capability()."
                ],
            })
            continue
        result = validate_request(capability, params, inputs)
        if not result.ok:
            rejected.append({"capability": capability, "params": params, "errors": list(result.errors)})
            continue
        accepted.append(CounterfactualRequest(capability=capability, params=result.normalized_params))

    if accepted:
        conflicts = detect_conflicting_requests(
            [{"capability": r.capability, "params": r.params} for r in accepted]
        )
        if conflicts:
            rejected.extend({"capability": "conflict", "params": {}, "errors": [c]} for c in conflicts)
            accepted = []  # a conflicting batch is rejected as a whole, before any solving is attempted

    return accepted, rejected


def _apply_additive_constraints(
    model: pulp.LpProblem, variables: dict, requests: list[CounterfactualRequest]
) -> list[str]:
    """Add one linear constraint per accepted request, over the EXISTING
    x[i,k] / y[i] variables only. Returns the list of constraint names
    added, for an honest audit trail of what was actually imposed."""
    x = variables["x"]
    y = variables["y"]
    names: list[str] = []

    for idx, req in enumerate(requests):
        p = req.params
        if req.capability == "force_operate":
            name = f"cf_force_operate_{p['flight_id']}_{idx}"
            model += (y[p["flight_id"]] == 0, name)
            names.append(name)

        elif req.capability == "force_cancel":
            name = f"cf_force_cancel_{p['flight_id']}_{idx}"
            model += (y[p["flight_id"]] == 1, name)
            names.append(name)

        elif req.capability == "retain_original_aircraft":
            fid, ac = p["flight_id"], p["original_aircraft"]
            name = f"cf_retain_original_{fid}_{idx}"
            model += (x[fid, ac] == 1, name)
            names.append(name)

        elif req.capability == "require_aircraft":
            fid, ac = p["flight_id"], p["aircraft_id"]
            name = f"cf_require_aircraft_{fid}_{ac}_{idx}"
            model += (x[fid, ac] == 1, name)
            names.append(name)

        elif req.capability == "prohibit_assignment":
            fid, ac = p["flight_id"], p["aircraft_id"]
            if p.get("already_impossible_no_op"):
                continue  # pair not in the compatibility matrix: no variable, nothing to add
            name = f"cf_prohibit_{fid}_{ac}_{idx}"
            model += (x[fid, ac] == 0, name)
            names.append(name)

        elif req.capability == "max_cancellations":
            name = f"cf_max_cancellations_{idx}"
            model += (pulp.lpSum(y[i] for i in y) <= int(p["max_count"]), name)
            names.append(name)

        else:  # pragma: no cover -- guarded by _build_requests's execution_kind check
            raise AssertionError(f"Unhandled additive capability: {req.capability!r}")

    return names


def run_counterfactual(
    inputs: MilpInputs,
    raw_requests: list[dict[str, Any]],
    *,
    time_limit_sec: float | None = DEFAULT_TIME_LIMIT_SEC,
) -> CounterfactualResult:
    """Run ONE isolated counterfactual experiment against `inputs` (the same
    MilpInputs the original recovery run used), applying `raw_requests` as
    additive constraints to a FRESH model. Never mutates `inputs`, never
    reuses a model across calls, and never reports an invalid/unvalidated
    solution as a successful recovery plan."""
    accepted, rejected = _build_requests(raw_requests, inputs)
    # All-or-nothing execution: every requested operation must be valid.
    if rejected:
        return CounterfactualResult(
            status="rejected",
            message=(
                "The entire request batch was rejected because "
                "one or more requested restrictions were invalid."
            ),
            applied_constraints=(),
            rejected_requests=tuple(rejected),
            extracted=None,
            solve_diagnostics=None,
        )

    if not accepted:
        return CounterfactualResult(
            status="rejected",
            message="No counterfactual restrictions were supplied.",
            applied_constraints=(),
            rejected_requests=(),
            extracted=None,
            solve_diagnostics=None,
        )

    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs, name="AirRecover_counterfactual")
    applied = _apply_additive_constraints(model, variables, accepted)

    try:
        solve_result = solve_milp_model(model, time_limit_sec=time_limit_sec, msg=False)
    except RuntimeError as exc:
        return CounterfactualResult(
            status="no_solution", message=f"Solver unavailable: {exc}",
            applied_constraints=tuple(applied), rejected_requests=tuple(rejected),
            extracted=None, solve_diagnostics=None,
        )

    diagnostics = {
        "solver_status": solve_result["status"],
        "has_solution": solve_result["has_solution"],
        "objective_usd": solve_result["objective_usd"],
        "solve_time_sec": solve_result["solve_time_sec"],
    }

    if not solve_result["has_solution"]:
        status = "infeasible" if solve_result["status"] == "Infeasible" else "no_solution"
        message = (
            "No feasible recovery plan exists under the requested restrictions "
            "(solver proved infeasibility) -- reported honestly, not relaxed."
            if status == "infeasible"
            else f"Solver terminated without a usable incumbent (status={solve_result['status']!r})."
        )
        return CounterfactualResult(
            status=status, message=message,
            applied_constraints=tuple(applied), rejected_requests=tuple(rejected),
            extracted=None, solve_diagnostics=diagnostics,
        )

    extracted = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)
    final_status = "optimal" if solve_result["status"] == "Optimal" else "feasible_not_proven_optimal"
    message = (
        "Counterfactual solved to proven optimality under the requested restrictions."
        if final_status == "optimal"
        else "Counterfactual reached its time limit with a feasible, validated incumbent; "
             "optimality is NOT proven."
    )
    return CounterfactualResult(
        status=final_status, message=message,
        applied_constraints=tuple(applied), rejected_requests=tuple(rejected),
        extracted=extracted, solve_diagnostics=diagnostics,
    )
