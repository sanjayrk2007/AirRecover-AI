"""Tests for src.assistant.experiment_runner (requirements C, D; testing
checklist #9 force-operate, #10 force-cancel, #11 original-aircraft
retention, #12 prohibited assignment, #13 hard max cancellation, #14
infeasible counterfactual handling, #15 original solution immutability,
#16 independent experiment isolation, #2 correct coefficient snapshot)."""
from __future__ import annotations

import copy

import pandas as pd
import pytest

from src.assistant.experiment_runner import run_counterfactual, snapshot_baseline_coefficients
from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_inputs import assemble_milp_inputs, load_flights
from src.optimization.milp_model import build_milp_model, extract_and_validate_solution, solve_milp_model


@pytest.fixture(scope="module")
def flights():
    return load_flights()


@pytest.fixture(scope="module")
def ml_predictions(flights):
    return pd.DataFrame({
        "flight_id": flights["flight_id"], "delay_probability": 0.3, "cancellation_probability": 0.02,
    })


@pytest.fixture(scope="module")
def inputs(ml_predictions):
    return assemble_milp_inputs(ml_predictions)


@pytest.fixture(scope="module")
def baseline_extracted(inputs):
    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs)
    solve_result = solve_milp_model(model, time_limit_sec=30.0)
    assert solve_result["status"] == "Optimal"
    return extract_and_validate_solution(model, variables, inputs, arcs, solve_result)


# ---- #2: exact baseline coefficient snapshot ------------------------------

def test_snapshot_reads_exact_values_from_assembled_inputs(inputs):
    snap = snapshot_baseline_coefficients(inputs)
    fp = inputs.flight_params.set_index("flight_id")
    for fid, row in fp.iterrows():
        assert snap["per_flight_cancellation_cost_usd"][fid] == float(row["cancellation_cost_usd"])
        assert snap["per_flight_delay_cost_per_min_usd"][fid] == float(row["delay_cost_per_min_usd"])
    assert snap["excess_delay_penalty_per_min_usd"] == float(inputs.model_params["excess_delay_penalty_per_min_usd"])
    assert snap["uniform_network"] is True
    assert snap["uniform_cancellation_cost_usd"] == 600.0  # from milp_flight_params.csv, not a hardcoded default


# ---- #9: force-operate ----------------------------------------------------

def test_force_operate_results_in_an_uncancelled_flight(inputs):
    result = run_counterfactual(inputs, [{"capability": "force_operate", "params": {"flight_id": "F003"}}])
    assert result.status in ("optimal", "feasible_not_proven_optimal")
    plan = result.extracted["recovery_plan"]
    row = plan[plan["flight_id"] == "F003"].iloc[0]
    assert bool(row["cancelled"]) is False


# ---- #10: force-cancel -----------------------------------------------------

def test_force_cancel_results_in_a_cancelled_flight(inputs):
    result = run_counterfactual(inputs, [{"capability": "force_cancel", "params": {"flight_id": "F003"}}])
    assert result.status in ("optimal", "feasible_not_proven_optimal")
    plan = result.extracted["recovery_plan"]
    row = plan[plan["flight_id"] == "F003"].iloc[0]
    assert bool(row["cancelled"]) is True


# ---- #11: original-aircraft retention --------------------------------------

def test_retain_original_aircraft_keeps_original_assignment(inputs):
    result = run_counterfactual(
        inputs, [{"capability": "retain_original_aircraft", "params": {"flight_id": "F001"}}]
    )
    assert result.status in ("optimal", "feasible_not_proven_optimal")
    plan = result.extracted["recovery_plan"]
    row = plan[plan["flight_id"] == "F001"].iloc[0]
    assert row["assigned_aircraft"] == row["original_aircraft"] == "AC001"


# ---- #12: prohibited assignment --------------------------------------------

def test_prohibited_assignment_is_never_used(inputs):
    result = run_counterfactual(
        inputs, [{"capability": "prohibit_assignment", "params": {"flight_id": "F001", "aircraft_id": "AC003"}}]
    )
    assert result.status in ("optimal", "feasible_not_proven_optimal")
    plan = result.extracted["recovery_plan"]
    row = plan[plan["flight_id"] == "F001"].iloc[0]
    assert row["assigned_aircraft"] != "AC003"


def test_prohibiting_an_already_incompatible_pair_is_a_no_op_not_an_error(inputs):
    # F001 requires A320; AC002 is a B737 -- already impossible under C2.
    result = run_counterfactual(
        inputs, [{"capability": "prohibit_assignment", "params": {"flight_id": "F001", "aircraft_id": "AC002"}}]
    )
    assert result.status in ("optimal", "feasible_not_proven_optimal")
    # No constraint should have been added for an already-impossible pair.
    assert not any("AC002" in name for name in result.applied_constraints)


# ---- #13: hard max cancellation constraint ----------------------------------

def test_max_cancellations_hard_constraint_is_respected(inputs):
    result = run_counterfactual(inputs, [{"capability": "max_cancellations", "params": {"max_count": 1}}])
    assert result.status in ("optimal", "feasible_not_proven_optimal")
    plan = result.extracted["recovery_plan"]
    assert int(plan["cancelled"].sum()) <= 1


# ---- #14: infeasible counterfactual handling --------------------------------

def test_conflicting_force_cancel_and_zero_max_cancellations_is_infeasible(inputs):
    result = run_counterfactual(
        inputs,
        [
            {"capability": "force_cancel", "params": {"flight_id": "F003"}},
            {"capability": "max_cancellations", "params": {"max_count": 0}},
        ],
    )
    assert result.status == "infeasible"
    assert result.extracted is None
    assert "infeasib" in result.message.lower()


def test_invalid_requests_are_rejected_before_solving(inputs):
    result = run_counterfactual(inputs, [{"capability": "force_operate", "params": {"flight_id": "F999"}}])
    assert result.status == "rejected"
    assert result.extracted is None
    assert result.rejected_requests


# ---- #15: original solution immutability ------------------------------------

def test_running_counterfactuals_does_not_mutate_inputs_or_baseline_plan(inputs, baseline_extracted):
    inputs_snapshot = {
        "flights": inputs.flights.copy(deep=True),
        "flight_params": inputs.flight_params.copy(deep=True),
        "model_params": copy.deepcopy(inputs.model_params),
        "compatibility_matrix": inputs.compatibility_matrix.copy(deep=True),
    }
    baseline_plan_before = baseline_extracted["recovery_plan"].copy(deep=True)

    run_counterfactual(inputs, [{"capability": "force_cancel", "params": {"flight_id": "F003"}}])
    run_counterfactual(inputs, [{"capability": "max_cancellations", "params": {"max_count": 0}}])

    pd.testing.assert_frame_equal(inputs.flights, inputs_snapshot["flights"])
    pd.testing.assert_frame_equal(inputs.flight_params, inputs_snapshot["flight_params"])
    assert inputs.model_params == inputs_snapshot["model_params"]
    pd.testing.assert_frame_equal(inputs.compatibility_matrix, inputs_snapshot["compatibility_matrix"])
    pd.testing.assert_frame_equal(baseline_extracted["recovery_plan"], baseline_plan_before)


# ---- #16: independent experiment isolation ----------------------------------

def test_two_counterfactuals_from_the_same_inputs_do_not_interfere(inputs):
    result_a = run_counterfactual(inputs, [{"capability": "force_cancel", "params": {"flight_id": "F003"}}])
    result_b = run_counterfactual(inputs, [{"capability": "force_operate", "params": {"flight_id": "F003"}}])

    plan_a = result_a.extracted["recovery_plan"]
    plan_b = result_b.extracted["recovery_plan"]
    assert bool(plan_a[plan_a["flight_id"] == "F003"].iloc[0]["cancelled"]) is True
    assert bool(plan_b[plan_b["flight_id"] == "F003"].iloc[0]["cancelled"]) is False
