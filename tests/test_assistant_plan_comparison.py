"""Tests for src.assistant.plan_comparison (requirements F, G; testing
checklist #19 recovery plan comparison)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.assistant.experiment_runner import run_counterfactual, snapshot_baseline_coefficients
from src.assistant.plan_comparison import compare_recovery_plans, evaluate_against_baseline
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
def baseline_snapshot(inputs):
    return snapshot_baseline_coefficients(inputs)


@pytest.fixture(scope="module")
def baseline_extracted(inputs):
    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs)
    solve_result = solve_milp_model(model, time_limit_sec=30.0)
    return extract_and_validate_solution(model, variables, inputs, arcs, solve_result)


def test_identical_plan_compared_to_itself_shows_no_changes(inputs, baseline_extracted, baseline_snapshot):
    comparison = compare_recovery_plans(
        baseline_extracted, baseline_extracted,
        scenario_weights=inputs.scenario_weights, baseline_snapshot=baseline_snapshot,
        label_a="baseline", label_b="baseline_copy",
    )
    assert comparison["assignment_changes"] == []
    assert comparison["cancellation_changes"] == []
    assert comparison["scenario_delay_changes"] == []
    assert len(comparison["unchanged_flights"]) == len(inputs.flights)


def test_force_cancel_plan_shows_a_cancellation_change(inputs, baseline_extracted, baseline_snapshot):
    cf = run_counterfactual(inputs, [{"capability": "force_cancel", "params": {"flight_id": "F003"}}])
    comparison = compare_recovery_plans(
        baseline_extracted, cf.extracted,
        scenario_weights=inputs.scenario_weights, baseline_snapshot=baseline_snapshot,
        label_a="baseline", label_b="force_cancel_F003",
    )
    changed = {c["flight_id"] for c in comparison["cancellation_changes"]}
    assert "F003" in changed
    assert comparison["cancellation_changes"][0]["force_cancel_F003_cancelled"] is True


def test_comparison_never_mentions_passenger_connections(inputs, baseline_extracted):
    comparison = compare_recovery_plans(
        baseline_extracted, baseline_extracted, scenario_weights=inputs.scenario_weights,
    )
    assert "passenger" in comparison["note"].lower()
    assert "connection" not in {k.lower() for k in comparison}  # no such key anywhere in the structure


def test_own_objective_and_common_baseline_cost_both_present(inputs, baseline_extracted, baseline_snapshot):
    cf = run_counterfactual(inputs, [{"capability": "force_operate", "params": {"flight_id": "F003"}}])
    comparison = compare_recovery_plans(
        baseline_extracted, cf.extracted,
        scenario_weights=inputs.scenario_weights, baseline_snapshot=baseline_snapshot,
        label_a="baseline", label_b="force_operate",
    )
    assert set(comparison["own_objective_usd"]) == {"baseline", "force_operate"}
    assert set(comparison["common_baseline_cost_usd"]) == {"baseline", "force_operate"}


def test_evaluate_against_baseline_rejects_non_uniform_network(baseline_snapshot, baseline_extracted, inputs):
    bad_snapshot = dict(baseline_snapshot)
    bad_snapshot["uniform_network"] = False
    with pytest.raises(ValueError, match="uniform"):
        evaluate_against_baseline(baseline_extracted["recovery_plan"], inputs.scenario_weights, bad_snapshot)


def test_comparison_without_baseline_snapshot_omits_common_cost(inputs, baseline_extracted):
    comparison = compare_recovery_plans(
        baseline_extracted, baseline_extracted, scenario_weights=inputs.scenario_weights,
    )
    assert "common_baseline_cost_usd" not in comparison
