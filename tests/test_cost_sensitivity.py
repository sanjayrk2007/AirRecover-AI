"""Focused tests for Task 7: Cost Sensitivity Analysis (7A, 7B, 7C)."""

from __future__ import annotations

import pytest

import scripts.run_cost_sensitivity as run_cost_sensitivity_module
from scripts.run_cost_sensitivity import (
    BASELINE_CANCELLATION_COST_USD,
    BASELINE_DELAY_COST_PER_MIN_USD,
    BASELINE_EXCESS_PENALTY_PER_MIN_USD,
    EXPERIMENTS,
    assemble_cost_configuration,
    run_case,
    run_experiment,
)


# ---------------------------------------------------------------------------
# Parameter variation: each experiment changes exactly one cost coefficient
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("experiment_id", ["7A", "7B", "7C"])
def test_cost_override_isolates_single_parameter(experiment_id):
    """Overriding one cost coefficient must leave the other two, and every
    non-cost flight/model parameter, exactly at the production-default
    baseline -- for every value in that experiment's grid."""
    spec = EXPERIMENTS[experiment_id]
    varied_param = spec["varied_param"]
    baseline = {
        "cancellation_cost_usd": BASELINE_CANCELLATION_COST_USD,
        "delay_cost_per_min_usd": BASELINE_DELAY_COST_PER_MIN_USD,
        "excess_delay_penalty_per_min_usd": BASELINE_EXCESS_PENALTY_PER_MIN_USD,
    }

    for value in spec["values"]:
        costs = dict(baseline)
        costs[varied_param] = float(value)

        inputs, _ = assemble_cost_configuration(
            costs["cancellation_cost_usd"],
            costs["delay_cost_per_min_usd"],
            costs["excess_delay_penalty_per_min_usd"],
        )

        assert (inputs.flight_params["cancellation_cost_usd"] == costs["cancellation_cost_usd"]).all()
        assert (inputs.flight_params["delay_cost_per_min_usd"] == costs["delay_cost_per_min_usd"]).all()
        assert inputs.model_params["excess_delay_penalty_per_min_usd"] == costs["excess_delay_penalty_per_min_usd"]

        # Non-cost fields untouched.
        assert (inputs.flight_params["max_permitted_delay_min"] == 60).all()
        assert inputs.model_params["currency"] == "USD"

        # Exactly the varied parameter differs from baseline (unless the grid
        # value happens to equal the baseline value, e.g. the middle point).
        for param_name, param_value in costs.items():
            is_baseline_value = param_value == baseline[param_name]
            is_varied = param_name == varied_param
            if not is_varied:
                assert is_baseline_value, (
                    f"{experiment_id}: non-varied parameter {param_name!r} drifted from baseline."
                )


# ---------------------------------------------------------------------------
# Scenario consistency: cost changes must never affect scenario generation
# ---------------------------------------------------------------------------

def test_scenario_consistency_across_cost_configurations():
    """Scenario identities, weights (p_omega), and b_i_omega must be
    identical regardless of which cost configuration is assembled, since
    neither the flight schedule nor the ML predictions depend on cost."""
    low_inputs, _ = assemble_cost_configuration(300.0, 0.60, 3.00)
    high_inputs, _ = assemble_cost_configuration(1200.0, 2.40, 12.00)

    assert low_inputs.scenario_weights.keys() == high_inputs.scenario_weights.keys()
    for name in low_inputs.scenario_weights:
        assert low_inputs.scenario_weights[name] == pytest.approx(high_inputs.scenario_weights[name])

    assert list(low_inputs.b_i_omega.columns) == list(high_inputs.b_i_omega.columns)
    assert low_inputs.b_i_omega.equals(high_inputs.b_i_omega)

    # Operational inputs (post F001 override) are also identical.
    assert low_inputs.flights["initial_delay_minutes"].tolist() == (
        high_inputs.flights["initial_delay_minutes"].tolist()
    )


# ---------------------------------------------------------------------------
# Objective reconciliation against the common USD evaluator
# ---------------------------------------------------------------------------

def test_objective_reconciliation_against_common_evaluator():
    """run_case() must not raise (it raises AssertionError internally on
    any MILP-vs-common-evaluator mismatch), and the two independently
    computed objective values must agree to within the stated tolerance."""
    result = run_case("TEST", "baseline", 600.0, 1.20, 6.00)

    objective_from_milp = result["solution"]["objective_usd"]
    objective_from_evaluator = result["evaluation"].total_expected_cost_usd

    assert objective_from_milp == pytest.approx(objective_from_evaluator, abs=1e-2)
    assert result["comparison_row"]["solver_status"] == "Optimal"


# ---------------------------------------------------------------------------
# Output correctness
# ---------------------------------------------------------------------------

def test_output_correctness_of_a_single_configuration():
    result = run_case("TEST", "baseline", 600.0, 1.20, 6.00)
    plan_df = result["plan_df"]

    assert len(plan_df) == len(result["solution"]["recovery_plan"])
    assert {"experiment", "condition", "cancellation_cost_usd",
            "delay_cost_per_min_usd", "excess_delay_penalty_per_min_usd",
            "flight_id", "cancelled"}.issubset(plan_df.columns)

    row = result["comparison_row"]
    assert row["operated_flights"] + row["cancelled_flights"] == len(plan_df)
    assert row["operated_flights"] == int((~plan_df["cancelled"]).sum())
    assert row["cancelled_flights"] == int(plan_df["cancelled"].sum())


# ---------------------------------------------------------------------------
# Monotonicity: raising a cost coefficient must weakly discourage the
# quantity it prices, holding the other two coefficients fixed. This is a
# property of exact MILP optima (an exchange argument between two optimal
# solutions at different cost levels), not an empirical heuristic.
#
# run_experiment() also writes comparison/plan CSVs to its module-level
# OUTPUT_DIR (reports/level_4/cost_sensitivity/, tracked in Git). These
# tests only assert on the returned DataFrame, so OUTPUT_DIR is redirected
# to a pytest tmp_path for the duration of each test -- otherwise every
# test run silently overwrites the committed Task 7 experimental results
# with a fresh (and, across CBC versions/environments, not necessarily
# identical) MILP re-solve.
# ---------------------------------------------------------------------------

def test_7a_cancellations_non_increasing_in_cancellation_cost(monkeypatch, tmp_path):
    monkeypatch.setattr(run_cost_sensitivity_module, "OUTPUT_DIR", tmp_path)
    comparison_df = run_experiment("7A")
    sorted_df = comparison_df.sort_values("cancellation_cost_usd")
    cancelled = sorted_df["cancelled_flights"].tolist()
    assert all(cancelled[i] >= cancelled[i + 1] for i in range(len(cancelled) - 1)), (
        f"Cancellations must be non-increasing as cancellation cost rises, got {cancelled}."
    )
    assert (sorted_df["solver_status"] == "Optimal").all()


def test_7b_expected_delay_non_increasing_in_delay_cost(monkeypatch, tmp_path):
    monkeypatch.setattr(run_cost_sensitivity_module, "OUTPUT_DIR", tmp_path)
    comparison_df = run_experiment("7B")
    sorted_df = comparison_df.sort_values("delay_cost_per_min_usd")
    delay = sorted_df["expected_total_delay_min"].tolist()
    assert all(delay[i] >= delay[i + 1] - 1e-6 for i in range(len(delay) - 1)), (
        f"Expected total delay must be non-increasing as delay cost rises, got {delay}."
    )
    assert (sorted_df["solver_status"] == "Optimal").all()


def test_7c_expected_excess_delay_non_increasing_in_excess_penalty(monkeypatch, tmp_path):
    monkeypatch.setattr(run_cost_sensitivity_module, "OUTPUT_DIR", tmp_path)
    comparison_df = run_experiment("7C")
    sorted_df = comparison_df.sort_values("excess_delay_penalty_per_min_usd")
    excess = sorted_df["expected_excess_delay_min"].tolist()
    assert all(excess[i] >= excess[i + 1] - 1e-6 for i in range(len(excess) - 1)), (
        f"Expected excess delay must be non-increasing as the excess penalty rises, got {excess}."
    )
    assert (sorted_df["solver_status"] == "Optimal").all()
